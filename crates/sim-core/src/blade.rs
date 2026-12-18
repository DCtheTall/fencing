//! N-segment elastic blade chain with forte-to-foible stiffness gradient
//! and PD wrist torque controller.
//!
//! The blade is a chain of `N` rigid segments joined by `N` elastic hinges (hinge `j` sits at
//! normalized position `xi_j = j / N` along the blade, `0` = guard, `1` = tip). `N` is configurable
//! through [`BladeParams::segments`] (`1..=MAX_BLADE_SEGMENTS`, default `4`).
//!
//! # Calibration & the 4-segment reference blade
//!
//! The default `N = 4` blade uses the original hand-calibrated per-hinge tables bit-for-bit, so every
//! existing `.replay.json` still verifies and the `epee_v0` / `epee_v1` bots see exactly the physics
//! they were tuned against.
//!
//! For any other `N`, every per-hinge coefficient is evaluated from a continuous analytic profile
//! (see [`profile`]) derived from tapered-beam theory and least-squares fitted to the 4-segment
//! tables, then rescaled by `N` so the *global* blade response (static tip deflection, natural
//! frequency, total whip, total bend capacity, contact leverage) is preserved while the *curvature
//! resolution* along the blade increases.

use crate::fencer::{BoneInstance, BLADE_LEN};
use crate::math::{clamp, lerp, sin_cos_det, Fnv1a64, Vec3};

/// Default (reference / legacy) number of blade segments.
pub const DEFAULT_BLADE_SEGMENTS: usize = 4;
/// Minimum configurable number of blade segments.
pub const MIN_BLADE_SEGMENTS: usize = 1;
/// Maximum configurable number of blade segments (fixed-capacity arrays keep `BladeState: Copy`).
pub const MAX_BLADE_SEGMENTS: usize = 32;
/// Node capacity (`MAX_BLADE_SEGMENTS + 1`).
pub const MAX_BLADE_NODES: usize = MAX_BLADE_SEGMENTS + 1;

/// Segment count of the default reference blade (kept for API compatibility).
pub const BLADE_SEGMENTS: usize = DEFAULT_BLADE_SEGMENTS;
/// Node count of the default reference blade (kept for API compatibility).
pub const BLADE_NODES: usize = BLADE_SEGMENTS + 1;
/// Segment length of the default reference blade (`0.22 m`).
pub const SEG_LEN: f64 = BLADE_LEN / (BLADE_SEGMENTS as f64);
pub const GUARD_RADIUS: f64 = 0.068;
/// Larger Épée bell-guard base rim radius (meters) reflecting Épée's wider hand-protecting cup vs. Foil.
pub const EPEE_GUARD_RIM_RADIUS: f64 = 0.086;

/// Capsule radii for each of the 4 reference blade segments (forte -> foible).
pub const BLADE_SEG_RADII: [f64; BLADE_SEGMENTS] = [0.011, 0.0085, 0.0065, 0.0045];

/// Anatomical wrist/forearm aim limits (radians).
/// Default Épée upward pitch & yaw wrist limit (`~49°`, point-first stiffer blade; legacy reference).
pub const MAX_WRIST_PITCH: f64 = 0.85;
/// Biological Épée downward pitch limit (`~32°`, ulnar deviation + subtle index-finger play so handle never clips fingers).
pub const MAX_WRIST_PITCH_DOWN_EPEE: f64 = 0.56;
/// Default Foil upward pitch & yaw wrist limit (`~57°`, wider than Épée for flicks & angulated parries).
pub const MAX_WRIST_ROM_FOIL: f64 = 1.00;
/// Biological Foil downward pitch limit (`~35.5°`, ulnar deviation + index-finger play).
pub const MAX_WRIST_PITCH_DOWN_FOIL: f64 = 0.62;
/// Extended upward wrist pitch limit for Sabre en-garde & overhead cuts (`~83°`).
pub const MAX_WRIST_PITCH_SABRE: f64 = 1.45;
/// Biological Sabre downward wrist pitch limit (`~45°`, downward cut snap without rotating handle through fingers).
pub const MAX_WRIST_PITCH_DOWN_SABRE: f64 = 0.78;
/// Legacy/Épée lateral wrist yaw limit (`~49°`).
pub const MAX_WRIST_YAW: f64 = 0.85;
/// FIE regulation blade reference length (`110 cm`) and maximum legal resting arc height (`1.0 cm`).
pub const FIE_BLADE_ARC_REF_LEN: f64 = 1.10;
pub const MAX_FIE_REST_ARC_CM: f64 = 1.0;

/// Default Sabre lateral wrist yaw limit for wide flank/cheek whips & horizontal Quinte (`~74°`).
pub const MAX_WRIST_YAW_SABRE: f64 = 1.30;
/// Default Épée wrist range-of-motion limit (`~49°`).
pub const MAX_WRIST_ROM_EPEE: f64 = 0.85;

/// Biological 3D wrist ROM clamp: enforces per-axis limits `[-max_pitch_down, +max_pitch_up]`
/// and `[-max_yaw, +max_yaw]`, AND clamps the true 3D angle `theta = acos(cos(pitch) * cos(yaw))`
/// to the biological wrist cone so combined diagonal pitch+yaw cannot exceed anatomical limits
/// in real-world physics coordinates.
#[inline]
pub fn clamp_wrist_ellipse(
    pitch: f64,
    yaw: f64,
    max_pitch_up: f64,
    max_pitch_down: f64,
    max_yaw: f64,
) -> (f64, f64) {
    let mut p = clamp(pitch, -max_pitch_down, max_pitch_up);
    let mut y = clamp(yaw, -max_yaw, max_yaw);
    // Biological 3D cone ceiling: upward pitch allows up to max_pitch_up (e.g. Sabre 83°),
    // downward/neutral pitch caps combined 3D diagonal angle at max(1.12, max_pitch_down + 0.13) (~64–68°).
    let max_cone = if p >= 0.0 {
        max_pitch_up.max(max_yaw).max(1.12).min(1.45)
    } else {
        (max_pitch_down + 0.13).clamp(1.12, 1.18)
    };
    let cos_theta = sin_cos_det(p).1 * sin_cos_det(y).1;
    let min_cos = sin_cos_det(max_cone).1;
    if cos_theta < min_cos {
        // Deterministic 20-iteration bisection (pure IEEE-754 + sin_cos_det, zero libm calls)
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        for _ in 0..20 {
            let mid = 0.5 * (lo + hi);
            if sin_cos_det(p * mid).1 * sin_cos_det(y * mid).1 >= min_cos {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        p *= lo;
        y *= lo;
    }
    (p, y)
}

/// Progressive per-segment elastic bend limits (forte stiff -> foible flexible; total <= ~58 deg)
/// and angular velocity clamp keeping 480 Hz integration unconditionally stable without hair-pin folds.
const MAX_SEG_BEND: [f64; BLADE_SEGMENTS] = [0.14, 0.22, 0.30, 0.36];
const MAX_OMEGA: f64 = 36.0;

/// Reference 4-segment effective distal moments of inertia per hinge (decreasing toward tip).
const SEG_INERTIA: [f64; BLADE_SEGMENTS] = [0.032, 0.017, 0.0085, 0.0038];
/// Reference 4-segment inertial lag weights: whip propagates down the decreasing-stiffness chain.
const WHIP_WEIGHT: [f64; BLADE_SEGMENTS] = [0.22, 0.42, 0.68, 0.95];
/// Reference 4-segment contact compliance per hinge (forte resists, foible flexes).
const CONTACT_COMPLIANCE: [f64; BLADE_SEGMENTS] = [0.18, 0.38, 0.68, 1.0];
/// Reference 4-segment tip-button region: last `14 %` of the tip segment (`~3.1 cm`).
const TIP_BUTTON_U: f64 = 0.86;
/// Physical tip-button length (m) preserved for every `N` (`0.14 * 0.22 m`).
const TIP_BUTTON_LEN: f64 = (1.0 - TIP_BUTTON_U) * SEG_LEN;

/// Clamps a requested segment count to `MIN_BLADE_SEGMENTS..=MAX_BLADE_SEGMENTS`.
#[inline]
pub fn clamp_blade_segments(n: usize) -> usize {
    n.clamp(MIN_BLADE_SEGMENTS, MAX_BLADE_SEGMENTS)
}

/// Continuous forte-to-foible blade profiles used for any segment count other than the
/// 4-segment reference blade.
///
/// All functions take the normalized position `xi` along the blade (`0` = guard, `1` = tip) and use
/// only IEEE-754 correctly-rounded operations (`+ - * / sqrt`) so results are bit-identical across
/// native, WASM and Python targets (no `powf` / `exp` / `ln`).
///
/// ## Physical model
///
/// An épée blade is a triangular (V-channel) section that tapers from a `24 mm` forte toward the
/// point. Modelling the section as geometrically similar with linear scale `h(xi)`:
///
/// * bending stiffness `EI ∝ h^4` (second moment of area of a similar section),
/// * mass per length `λ ∝ h^2`.
///
/// The taper is `h(xi) = 1 - a * xi^(11/8)`: nearly parallel through the forte and narrowing
/// progressively through the foible. The exponent `11/8 = 1.375` is the log-space least-squares fit
/// to the reference 4-segment stiffness table (free fit: `1.3732`), and `a` is solved from the
/// user-tunable `foible_stiffness_ratio` `r` so that `rho(0.75) = r` exactly:
///
/// ```text
/// rho(xi) = EI(xi) / EI(0) = (1 - a * xi^(11/8))^4,   a = (1 - r^(1/4)) / 0.75^(11/8)
/// ```
///
/// Reference fit (`r = 0.12`): legacy `[1, 0.666, 0.349, 0.120]` vs model `[1, 0.683, 0.341, 0.120]`.
///
/// The per-hinge "inertia" of this decoupled hinge chain is a *modal* inertia: in a continuous blade
/// every section vibrates at the same first-mode frequency `ω₁`, which the hinge chain reproduces
/// when `k_j / I_j = ω₁²` for every hinge, i.e. `I(xi) = I0 * rho_ref(xi)`. A free power-law fit of
/// the legacy table (`I ∝ rho^p`) gives `p = 0.977 ≈ 1`, confirming the law, with
/// `I0 = 0.02815 kg·m²` (`ω₁ ≈ 12.55 Hz` at `forte_stiffness = 175`). `rho_ref` uses the reference
/// taper (`r = 0.12`): mass distribution is geometry, while `foible_stiffness_ratio` is a tunable.
///
/// The remaining auxiliary tuning tables are smooth least-squares fits of the reference values.
pub mod profile {
    use crate::math::clamp;

    /// Normalized position of the reference foible hinge (`hinge 3 of 4`).
    pub const XI_FOIBLE: f64 = 0.75;
    /// Reference foible stiffness ratio used for the (geometric) mass distribution.
    pub const REFERENCE_FOIBLE_RATIO: f64 = 0.12;
    /// Modal inertia at the forte (`kg·m²`), fitted to the reference 4-segment table.
    pub const MODAL_INERTIA_FORTE: f64 = 0.028_15;
    /// Lower bound on section scale `h` (keeps extreme slider values from collapsing the tip).
    pub const MIN_SECTION_SCALE: f64 = 0.05;

    /// `x^(11/8) = x * x^(1/4) * x^(1/8)` using only `sqrt` (deterministic across targets).
    #[inline]
    pub fn pow_11_8(x: f64) -> f64 {
        let x = x.max(0.0);
        let q = x.sqrt().sqrt();
        let e = q.sqrt();
        x * q * e
    }

    /// `x^(19/8) = x * x^(11/8)`.
    #[inline]
    pub fn pow_19_8(x: f64) -> f64 {
        x.max(0.0) * pow_11_8(x)
    }

    /// Linear section scale `h(xi) = 1 - a * xi^(11/8)` with `a` pinned by `rho(0.75) = r`.
    #[inline]
    pub fn section_scale(xi: f64, foible_ratio: f64) -> f64 {
        let r = clamp(foible_ratio, 0.01, 1.0);
        let a = (1.0 - r.sqrt().sqrt()) / pow_11_8(XI_FOIBLE);
        (1.0 - a * pow_11_8(clamp(xi, 0.0, 1.0))).max(MIN_SECTION_SCALE)
    }

    /// Relative bending stiffness `rho(xi) = EI(xi) / EI(0) = h(xi)^4`.
    #[inline]
    pub fn stiffness_ratio(xi: f64, foible_ratio: f64) -> f64 {
        let h = section_scale(xi, foible_ratio);
        let h2 = h * h;
        h2 * h2
    }

    /// Modal (first-mode, constant-frequency) inertia `I(xi) = I0 * rho_ref(xi)`.
    #[inline]
    pub fn modal_inertia(xi: f64) -> f64 {
        MODAL_INERTIA_FORTE * stiffness_ratio(xi, REFERENCE_FOIBLE_RATIO)
    }

    /// Inertial whip lag weight (fit of `[0.22, 0.42, 0.68, 0.95]`).
    #[inline]
    pub fn whip_weight(xi: f64) -> f64 {
        0.20 + 0.98 * xi
    }

    /// Contact impulse compliance per hinge (fit of `[0.18, 0.38, 0.68, 1.0]`).
    #[inline]
    pub fn contact_compliance(xi: f64) -> f64 {
        0.146 + 1.104 * xi
    }

    /// Per-unit-length elastic bend capacity (rad per reference segment; fit of
    /// `[0.14, 0.22, 0.30, 0.36]`). Multiply by `4 / N` for an `N`-segment hinge.
    #[inline]
    pub fn bend_capacity(xi: f64) -> f64 {
        0.144 + 0.296 * xi
    }

    /// Transverse contact flex term at contact position `xi` (fit `0.486 + 12.37 * xi^(19/8)` of
    /// `[0.5, 1.8, 4.5, 9.5]` at segment centers; the steep growth mirrors cantilever compliance).
    #[inline]
    pub fn contact_flex(xi: f64) -> f64 {
        0.486 + 12.37 * pow_19_8(clamp(xi, 0.0, 1.0))
    }

    /// Capsule radius at segment-center position `xi` (fit of `[0.011, 0.0085, 0.0065, 0.0045]`).
    #[inline]
    pub fn segment_radius(xi: f64) -> f64 {
        (0.011_93 - 0.0086 * xi).max(0.003)
    }
}

/// Tunable elastic blade & PD wrist parameters (editable live in the Phase 2 Blade Sandbox).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BladeParams {
    /// Wrist PD proportional gain (N*m / rad).
    pub wrist_kp: f64,
    /// Wrist PD derivative damping (N*m*s / rad).
    pub wrist_kd: f64,
    /// Maximum anatomical wrist torque cap (N*m).
    pub max_wrist_torque: f64,
    /// Base angular spring stiffness at the forte (segment 0, N*m / rad, reference 4-segment scale).
    pub forte_stiffness: f64,
    /// Stiffness ratio at the foible (`xi = 0.75`, reference segment 3) relative to forte (`0.05..0.50`).
    pub foible_stiffness_ratio: f64,
    /// Angular damping scale for elastic blade oscillation decay.
    pub blade_damping: f64,
    /// Inertial whip coupling strength (controls flick bend amplitude).
    pub whip_coupling: f64,
    /// Tunable upward wrist pitch range-of-motion limit (radians, `0.25..=1.55`).
    pub max_wrist_pitch_up: f64,
    /// Tunable downward wrist pitch range-of-motion limit (radians, `0.25..=1.45`).
    pub max_wrist_pitch_down: f64,
    /// Tunable lateral wrist yaw range-of-motion limit (radians, `0.25..=1.50`).
    pub max_wrist_yaw: f64,
    /// FIE-legal resting blade arc height in cm (110 cm reference blade; `0.0..=1.0` downward
    /// for Épée/Foil, `-1.0..=1.0` left/right for Sabre; default `0.0` = straight).
    pub rest_arc_cm: f64,
    /// Number of elastic blade segments (`1..=MAX_BLADE_SEGMENTS`, default `4`).
    ///
    /// Structural: changing it requires rebuilding the blades (see `MatchState::set_blade_segments`).
    pub segments: usize,
}

impl Default for BladeParams {
    fn default() -> Self {
        Self {
            wrist_kp: 28.0,
            wrist_kd: 2.2,
            max_wrist_torque: 14.0,
            forte_stiffness: 175.0,
            foible_stiffness_ratio: 0.12,
            blade_damping: 0.30,
            whip_coupling: 1.8,
            max_wrist_pitch_up: MAX_WRIST_PITCH,
            max_wrist_pitch_down: MAX_WRIST_PITCH_DOWN_EPEE,
            max_wrist_yaw: MAX_WRIST_YAW,
            rest_arc_cm: 0.0,
            segments: DEFAULT_BLADE_SEGMENTS,
        }
    }
}

/// Four FIE-legal blade firmness presets (FIE Book 3 Material Rules:
/// Foil m.8: 5.5–9.5 cm, Épée m.16: 4.5–7.0 cm, Sabre m.23: 4.0–7.0 cm under 200 g load).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum BladeFirmness {
    Flexible = 0,
    #[default]
    Medium = 1,
    Firm = 2,
    ExtraFirm = 3,
}

impl BladeFirmness {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "flexible" | "soft" | "s" => Some(Self::Flexible),
            "medium" | "med" | "m" => Some(Self::Medium),
            "firm" | "stiff" | "d" => Some(Self::Firm),
            "extra_firm" | "extrafirm" | "x-firm" | "xfirm" | "xd" => Some(Self::ExtraFirm),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Flexible => "flexible",
            Self::Medium => "medium",
            Self::Firm => "firm",
            Self::ExtraFirm => "extra_firm",
        }
    }
}

impl BladeParams {
    /// Applies one of the 4 FIE-legal blade firmness presets calibrated for `weapon`.
    pub fn apply_firmness(&mut self, weapon: crate::Weapon, firmness: BladeFirmness) {
        let (forte, foible, damp, whip) = match (weapon, firmness) {
            (crate::Weapon::Foil, BladeFirmness::Flexible) => (106.0, 0.072, 0.22, 2.60),
            (crate::Weapon::Foil, BladeFirmness::Medium) => (132.0, 0.10, 0.27, 2.05),
            (crate::Weapon::Foil, BladeFirmness::Firm) => (152.0, 0.12, 0.30, 1.80),
            (crate::Weapon::Foil, BladeFirmness::ExtraFirm) => (174.0, 0.15, 0.34, 1.55),
            (crate::Weapon::Epee, BladeFirmness::Flexible) => (140.0, 0.09, 0.25, 2.28),
            (crate::Weapon::Epee, BladeFirmness::Medium) => (175.0, 0.12, 0.30, 1.80),
            (crate::Weapon::Epee, BladeFirmness::Firm) => (205.0, 0.15, 0.34, 1.52),
            (crate::Weapon::Epee, BladeFirmness::ExtraFirm) => (235.0, 0.18, 0.38, 1.28),
            (crate::Weapon::Sabre, BladeFirmness::Flexible) => (138.0, 0.09, 0.25, 2.20),
            (crate::Weapon::Sabre, BladeFirmness::Medium) => (168.0, 0.12, 0.29, 1.85),
            (crate::Weapon::Sabre, BladeFirmness::Firm) => (202.0, 0.15, 0.33, 1.55),
            (crate::Weapon::Sabre, BladeFirmness::ExtraFirm) => (242.0, 0.19, 0.37, 1.25),
        };
        self.forte_stiffness = forte;
        self.foible_stiffness_ratio = foible;
        self.blade_damping = damp;
        self.whip_coupling = whip;
    }

    /// Returns default blade parameters with weapon-calibrated wrist range of motion:
    /// Sabre (`1.45 / 0.78 / 1.30 rad`) > Foil (`1.00 / 0.62 / 1.00 rad`) > Épée (`0.85 / 0.56 / 0.85 rad`).
    pub fn for_weapon(weapon: crate::Weapon) -> Self {
        let mut p = Self::default();
        p.apply_weapon_rom(weapon);
        p
    }

    /// Sets the wrist range-of-motion limits to the canonical defaults for `weapon`
    /// while preserving all other blade tuning parameters and segment count.
    pub fn apply_weapon_rom(&mut self, weapon: crate::Weapon) {
        match weapon {
            crate::Weapon::Sabre => {
                self.max_wrist_pitch_up = MAX_WRIST_PITCH_SABRE;
                self.max_wrist_pitch_down = MAX_WRIST_PITCH_DOWN_SABRE;
                self.max_wrist_yaw = MAX_WRIST_YAW_SABRE;
            }
            crate::Weapon::Foil => {
                self.max_wrist_pitch_up = MAX_WRIST_ROM_FOIL;
                self.max_wrist_pitch_down = MAX_WRIST_PITCH_DOWN_FOIL;
                self.max_wrist_yaw = MAX_WRIST_ROM_FOIL;
                self.rest_arc_cm = clamp(self.rest_arc_cm, 0.0, MAX_FIE_REST_ARC_CM);
            }
            crate::Weapon::Epee => {
                self.max_wrist_pitch_up = MAX_WRIST_ROM_EPEE;
                self.max_wrist_pitch_down = MAX_WRIST_PITCH_DOWN_EPEE;
                self.max_wrist_yaw = MAX_WRIST_ROM_EPEE;
                self.rest_arc_cm = clamp(self.rest_arc_cm, 0.0, MAX_FIE_REST_ARC_CM);
            }
        }
    }

    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_f64(self.wrist_kp);
        h.write_f64(self.wrist_kd);
        h.write_f64(self.max_wrist_torque);
        h.write_f64(self.forte_stiffness);
        h.write_f64(self.foible_stiffness_ratio);
        h.write_f64(self.blade_damping);
        h.write_f64(self.whip_coupling);
        // Only non-default segment counts enter the hash so all pre-existing 4-segment replay
        // hashes remain valid.
        if self.segments != DEFAULT_BLADE_SEGMENTS {
            h.write_u32(self.segments as u32);
        }
        if self.max_wrist_pitch_up != MAX_WRIST_PITCH
            || self.max_wrist_pitch_down != MAX_WRIST_PITCH_DOWN_EPEE
            || self.max_wrist_yaw != MAX_WRIST_YAW
        {
            h.write_f64(self.max_wrist_pitch_up);
            h.write_f64(self.max_wrist_pitch_down);
            h.write_f64(self.max_wrist_yaw);
        }
        if self.rest_arc_cm != 0.0 {
            h.write_f64(self.rest_arc_cm);
        }
    }

    /// Returns reference 4-segment angular spring stiffness `k_i` for segment `i`
    /// (`0` = forte, `3` = foible).
    #[inline]
    pub fn segment_stiffness(&self, seg: usize) -> f64 {
        let ratio = match seg {
            0 => 1.0,
            1 => lerp(1.0, self.foible_stiffness_ratio, 0.38),
            2 => lerp(1.0, self.foible_stiffness_ratio, 0.74),
            _ => self.foible_stiffness_ratio,
        };
        self.forte_stiffness * ratio
    }

    /// Returns hinge `seg` angular spring stiffness for an `n`-segment blade.
    ///
    /// `n = 4` returns the reference table. Otherwise `k_j = k_forte * rho(j / n) * (n / 4)`: a
    /// lumped hinge represents `EI / Δℓ` with `Δℓ = L / n`, so hinges stiffen as they shorten and the
    /// summed static deflection of the blade is independent of `n`.
    #[inline]
    pub fn hinge_stiffness(&self, seg: usize, n: usize) -> f64 {
        if n == DEFAULT_BLADE_SEGMENTS {
            return self.segment_stiffness(seg);
        }
        let xi = (seg as f64) / (n as f64);
        let scale = (n as f64) / (DEFAULT_BLADE_SEGMENTS as f64);
        self.forte_stiffness * profile::stiffness_ratio(xi, self.foible_stiffness_ratio) * scale
    }
}

/// Per-hinge integration coefficients.
#[derive(Clone, Copy, Debug)]
struct Hinge {
    /// Angular spring stiffness (N*m / rad).
    k_base: f64,
    /// Effective distal inertia used for the inertial whip torque.
    inertia: f64,
    /// Dynamic inertia dividing hinge torques (`inertia * n / 4`; equals `inertia` for `n = 4`).
    dyn_inertia: f64,
    whip_weight: f64,
    max_bend: f64,
    max_omega: f64,
    contact_compliance: f64,
}

/// Physical state of one fencer's N-segment elastic blade and PD wrist joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BladeState {
    /// Active number of blade segments (`1..=MAX_BLADE_SEGMENTS`).
    pub segments: usize,
    /// Current wrist pitch & yaw orientation (radians) driven by PD torque controller.
    pub root_pitch: f64,
    pub root_yaw: f64,
    /// Wrist angular velocities (rad/s).
    pub root_omega_pitch: f64,
    pub root_omega_yaw: f64,
    /// Previous wrist angular velocities (for inertial flick coupling).
    pub prev_omega_pitch: f64,
    pub prev_omega_yaw: f64,

    /// Per-segment elastic bend angles relative to parent segment (radians; `[..segments]` active).
    pub bend_pitch: [f64; MAX_BLADE_SEGMENTS],
    pub bend_yaw: [f64; MAX_BLADE_SEGMENTS],
    /// Per-segment elastic bend angular velocities (rad/s).
    pub bend_vel_pitch: [f64; MAX_BLADE_SEGMENTS],
    pub bend_vel_yaw: [f64; MAX_BLADE_SEGMENTS],

    /// World-space node positions (0 = guard/wrist, `segments` = tip) at start and end of sub-step.
    pub prev_nodes: [Vec3; MAX_BLADE_NODES],
    pub nodes: [Vec3; MAX_BLADE_NODES],
    /// Previous wrist world position for linear-acceleration whip coupling and arm-drive force.
    pub prev_wrist_pos: Vec3,
    pub prev_wrist_vel: Vec3,
    /// Damped 3D wrist deflection offset caused by heavy opponent arm-drive / bind forces.
    pub arm_deflection: Vec3,
    pub arm_deflection_vel: Vec3,
    /// Temporary handler wrist-control suppression (`0.0..=1.0`) when overpowered in a bind
    /// by an opponent with superior forte leverage and/or balance. Decays smoothly on separation.
    pub bind_loss: f64,

    /// Telemetry for HUD & AI observations.
    pub torque_saturation: f64,
    pub tip_vel: Vec3,
    pub tip_speed: f64,
    /// Largest single-hinge bend magnitude (rad). Scales roughly with `4 / N`.
    pub max_bend_angle: f64,
    /// Total guard-to-tip bend magnitude (rad), comparable across segment counts.
    pub total_bend_angle: f64,
    /// Lateral Z-reflection sign (`+1.0` right-handed, `-1.0` left-handed).
    pub handedness: f64,
}

impl BladeState {
    /// Creates a default 4-segment reference blade.
    pub fn new(facing: f64, wrist_pos: Vec3, initial_pitch: f64) -> Self {
        Self::with_segments(facing, wrist_pos, initial_pitch, DEFAULT_BLADE_SEGMENTS)
    }

    /// Creates an `segments`-segment blade (clamped to `1..=MAX_BLADE_SEGMENTS`).
    pub fn with_segments(
        facing: f64,
        wrist_pos: Vec3,
        initial_pitch: f64,
        segments: usize,
    ) -> Self {
        let mut b = Self {
            segments: clamp_blade_segments(segments),
            root_pitch: initial_pitch,
            root_yaw: 0.0,
            root_omega_pitch: 0.0,
            root_omega_yaw: 0.0,
            prev_omega_pitch: 0.0,
            prev_omega_yaw: 0.0,
            bend_pitch: [0.0; MAX_BLADE_SEGMENTS],
            bend_yaw: [0.0; MAX_BLADE_SEGMENTS],
            bend_vel_pitch: [0.0; MAX_BLADE_SEGMENTS],
            bend_vel_yaw: [0.0; MAX_BLADE_SEGMENTS],
            prev_nodes: [wrist_pos; MAX_BLADE_NODES],
            nodes: [wrist_pos; MAX_BLADE_NODES],
            prev_wrist_pos: wrist_pos,
            prev_wrist_vel: Vec3::ZERO,
            arm_deflection: Vec3::ZERO,
            arm_deflection_vel: Vec3::ZERO,
            bind_loss: 0.0,
            torque_saturation: 0.0,
            tip_vel: Vec3::ZERO,
            tip_speed: 0.0,
            max_bend_angle: 0.0,
            total_bend_angle: 0.0,
            handedness: 1.0,
        };
        b.rebuild_nodes(facing, wrist_pos);
        b.prev_nodes = b.nodes;
        b
    }

    /// Active segment count.
    #[inline]
    pub fn segment_count(&self) -> usize {
        self.segments
    }

    /// Length of each segment (`BLADE_LEN / N`).
    #[inline]
    pub fn seg_len(&self) -> f64 {
        BLADE_LEN / (self.segments as f64)
    }

    /// Collision/render capsule radius of segment `i` (forte -> foible taper).
    #[inline]
    pub fn seg_radius(&self, i: usize) -> f64 {
        if self.segments == DEFAULT_BLADE_SEGMENTS {
            BLADE_SEG_RADII[i.min(BLADE_SEGMENTS - 1)]
        } else {
            profile::segment_radius(((i as f64) + 0.5) / (self.segments as f64))
        }
    }

    /// Minimum normalized position along the tip segment that counts as the tip button.
    /// Preserves the physical `~3.1 cm` button length for every segment count.
    #[inline]
    pub fn tip_button_u(&self) -> f64 {
        if self.segments == DEFAULT_BLADE_SEGMENTS {
            TIP_BUTTON_U
        } else {
            (1.0 - TIP_BUTTON_LEN / self.seg_len()).max(0.0)
        }
    }

    /// World-space point at normalized blade position `frac` (`0` = guard, `1` = tip), linearly
    /// interpolated along the node polyline. Exact node positions are returned when `frac * N` is
    /// integral (e.g. `k / 4` on a 4-segment blade).
    pub fn sample_point(&self, frac: f64) -> Vec3 {
        let n = self.segments;
        let s = clamp(frac, 0.0, 1.0) * (n as f64);
        let i = (s as usize).min(n);
        let t = s - (i as f64);
        if i >= n || t <= 0.0 {
            self.nodes[i]
        } else {
            self.nodes[i].lerp(self.nodes[i + 1], t)
        }
    }

    /// Per-hinge integration coefficients. The 4-segment reference blade uses its calibrated tables
    /// verbatim; every other `N` evaluates the analytic [`profile`] at `xi = j / N`.
    #[inline]
    fn hinge(&self, i: usize, params: &BladeParams) -> Hinge {
        let n = self.segments;
        if n == DEFAULT_BLADE_SEGMENTS {
            let inertia = SEG_INERTIA[i];
            return Hinge {
                k_base: params.segment_stiffness(i),
                inertia,
                dyn_inertia: inertia,
                whip_weight: WHIP_WEIGHT[i],
                max_bend: MAX_SEG_BEND[i],
                max_omega: MAX_OMEGA,
                contact_compliance: CONTACT_COMPLIANCE[i],
            };
        }
        let nf = n as f64;
        let xi = (i as f64) / nf;
        // Ratio of reference segment length to this segment length.
        let scale = nf / (DEFAULT_BLADE_SEGMENTS as f64);
        let inv_scale = (DEFAULT_BLADE_SEGMENTS as f64) / nf;
        let inertia = profile::modal_inertia(xi);
        Hinge {
            k_base: params.hinge_stiffness(i, n),
            inertia,
            // Each of the N hinges carries 4/N of the reference blade's modal participation, so
            // k/I (natural frequency) and c/sqrt(kI) (damping ratio) match the reference blade.
            dyn_inertia: inertia * scale,
            whip_weight: profile::whip_weight(xi),
            // Bend capacity and hinge rate limits are per unit length: shorter hinges get 4/N of it,
            // preserving total bend capacity (~58 deg) and peak tip angular rate.
            max_bend: profile::bend_capacity(xi) * inv_scale,
            max_omega: MAX_OMEGA * inv_scale,
            contact_compliance: profile::contact_compliance(xi),
        }
    }

    /// Advances wrist PD torque controller and N-segment elastic chain by one `480 Hz` sub-step.
    pub fn step_substep(
        &mut self,
        facing: f64,
        wrist_pos: Vec3,
        target_pitch: f64,
        target_yaw: f64,
        params: &BladeParams,
        dt: f64,
    ) {
        self.step_substep_for_weapon(
            facing,
            wrist_pos,
            target_pitch,
            target_yaw,
            params,
            dt,
            false,
        );
    }

    /// Weapon-aware 480 Hz blade substep (`is_sabre = true` enables upright pitch ceiling and
    /// Sabre sideways-flex / edge-stiff anisotropic stiffness & damping).
    #[allow(clippy::too_many_arguments)]
    pub fn step_substep_for_weapon(
        &mut self,
        facing: f64,
        wrist_pos: Vec3,
        target_pitch: f64,
        target_yaw: f64,
        params: &BladeParams,
        dt: f64,
        is_sabre: bool,
    ) {
        let max_pitch_up = clamp(params.max_wrist_pitch_up, 0.25, 1.45);
        let max_pitch_down = clamp(params.max_wrist_pitch_down, 0.25, 1.52);
        let max_yaw = clamp(params.max_wrist_yaw, 0.25, 1.30);
        // Save previous node positions for swept-capsule CCD
        self.prev_nodes = self.nodes;

        let (clamped_target_p, clamped_target_y) = clamp_wrist_ellipse(
            target_pitch,
            target_yaw,
            max_pitch_up,
            max_pitch_down,
            max_yaw,
        );

        // Decay bind control suppression smoothly (~0.30 s) once blades separate
        self.bind_loss = (self.bind_loss - 2.5 * dt).max(0.0);
        let ctrl_scale = 1.0 - 0.65 * clamp(self.bind_loss, 0.0, 1.0);

        // 1. PD Wrist Torque Controller: tau = clamp(Kp * ctrl_scale * err - Kd * omega, -tau_max, tau_max)
        // Keeping derivative damping (Kd) intact while scaling restoring gain & torque cap lets an
        // overpowered blade yield smoothly out of the handler's control without chatter.
        let eff_kp = params.wrist_kp * ctrl_scale;
        let raw_tau_p =
            eff_kp * (clamped_target_p - self.root_pitch) - params.wrist_kd * self.root_omega_pitch;
        let raw_tau_y =
            eff_kp * (clamped_target_y - self.root_yaw) - params.wrist_kd * self.root_omega_yaw;
        let tau_max = (params.max_wrist_torque * ctrl_scale).max(1.0);
        let tau_p = clamp(raw_tau_p, -tau_max, tau_max);
        let tau_y = clamp(raw_tau_y, -tau_max, tau_max);

        let tau_mag = (raw_tau_p * raw_tau_p + raw_tau_y * raw_tau_y).sqrt();
        self.torque_saturation = clamp(tau_mag / tau_max, 0.0, 1.0);

        // Effective rotational inertia of the guard + blade about the wrist
        let root_inertia = 0.055;
        let alpha_p = tau_p / root_inertia;
        let alpha_y = tau_y / root_inertia;

        self.prev_omega_pitch = self.root_omega_pitch;
        self.prev_omega_yaw = self.root_omega_yaw;

        self.root_omega_pitch = clamp(self.root_omega_pitch + alpha_p * dt, -MAX_OMEGA, MAX_OMEGA);
        self.root_omega_yaw = clamp(self.root_omega_yaw + alpha_y * dt, -MAX_OMEGA, MAX_OMEGA);

        self.root_pitch += self.root_omega_pitch * dt;
        self.root_yaw += self.root_omega_yaw * dt;

        // Soft anatomical wrist stops (per-axis + biological 3D cone in real-world coordinates)
        let (stop_p, stop_y) = clamp_wrist_ellipse(
            self.root_pitch,
            self.root_yaw,
            max_pitch_up,
            max_pitch_down,
            max_yaw,
        );
        let dp = self.root_pitch - stop_p;
        let dy = self.root_yaw - stop_y;
        let d2 = dp * dp + dy * dy;
        if d2 > 1e-12 {
            self.root_pitch = stop_p;
            self.root_yaw = stop_y;
            let vn = (self.root_omega_pitch * dp + self.root_omega_yaw * dy) / d2;
            if vn > 0.0 {
                self.root_omega_pitch -= 1.15 * vn * dp;
                self.root_omega_yaw -= 1.15 * vn * dy;
            }
        }

        // Wrist linear acceleration (contributes to whip when extending/snapping arm)
        let wrist_vel = (wrist_pos - self.prev_wrist_pos).scale(1.0 / dt);
        let wrist_acc = (wrist_vel - self.prev_wrist_vel).scale(1.0 / dt);
        self.prev_wrist_pos = wrist_pos;
        self.prev_wrist_vel = wrist_vel;

        // Damped spring recovery for linear arm deflection caused by opponent arm-drive binds
        let arm_k = 140.0;
        let arm_c = 22.0;
        let arm_acc = self.arm_deflection.scale(-arm_k) - self.arm_deflection_vel.scale(arm_c);
        self.arm_deflection_vel = self.arm_deflection_vel + arm_acc.scale(dt);
        self.arm_deflection = self.arm_deflection + self.arm_deflection_vel.scale(dt);
        let defl_len = self.arm_deflection.length();
        if defl_len > 0.14 {
            self.arm_deflection = self.arm_deflection.scale(0.14 / defl_len);
        }

        // 2. N-Segment Elastic Chain Integration (forte stiff -> foible whippy)
        let root_alpha_p = (self.root_omega_pitch - self.prev_omega_pitch) / dt;
        let root_alpha_y = (self.root_omega_yaw - self.prev_omega_yaw) / dt;
        let linear_pitch_acc = clamp(wrist_acc.y, -40.0, 40.0) * 0.08;
        let linear_yaw_acc = clamp(wrist_acc.z * facing * self.handedness, -40.0, 40.0) * 0.08;

        let mut max_bend = 0.0_f64;
        let mut sum_pitch = 0.0_f64;
        let mut sum_yaw = 0.0_f64;

        // Per-hinge FIE-legal resting blade arc (sagitta h = L * Phi / 8 -> Phi = 8 * h / 1.10 m):
        // - Point weapons (Épée / Foil): 0.0..=1.0 cm downward arc (-pitch)
        // - Sabre: -1.0..=+1.0 cm lateral arc (left/right yaw)
        let n_f = (self.segments.max(1)) as f64;
        let (rest_p, rest_y) = if is_sabre {
            let arc_cm = clamp(params.rest_arc_cm, -MAX_FIE_REST_ARC_CM, MAX_FIE_REST_ARC_CM);
            let total_rad = (8.0 * (arc_cm * 0.01)) / FIE_BLADE_ARC_REF_LEN;
            (0.0, total_rad / n_f)
        } else {
            let arc_cm = clamp(params.rest_arc_cm, 0.0, MAX_FIE_REST_ARC_CM);
            let total_rad = (8.0 * (arc_cm * 0.01)) / FIE_BLADE_ARC_REF_LEN;
            (-total_rad / n_f, 0.0)
        };

        // Snapshot elastic deviations & velocities for symmetric cross-sectional curvature coupling
        let n = self.segments;
        let mut ep = [0.0_f64; MAX_BLADE_SEGMENTS];
        let mut ey = [0.0_f64; MAX_BLADE_SEGMENTS];
        let mut prev_vp = [0.0_f64; MAX_BLADE_SEGMENTS];
        let mut prev_vy = [0.0_f64; MAX_BLADE_SEGMENTS];
        let mut k_bases = [0.0_f64; MAX_BLADE_SEGMENTS];
        let mut bow_p = 0.0_f64;
        let mut bow_y = 0.0_f64;
        for i in 0..n {
            ep[i] = self.bend_pitch[i] - rest_p;
            ey[i] = self.bend_yaw[i] - rest_y;
            prev_vp[i] = self.bend_vel_pitch[i];
            prev_vy[i] = self.bend_vel_yaw[i];
            k_bases[i] = self.hinge(i, params).k_base;
            bow_p += ep[i];
            bow_y += ey[i];
        }
        let bow_mag = (bow_p * bow_p + bow_y * bow_y).sqrt();
        let (bow_dir_p, bow_dir_y) = if bow_mag > 0.04 {
            (bow_p / bow_mag, bow_y / bow_mag)
        } else {
            (0.0, 0.0)
        };
        let bow_gain = if bow_mag > 0.04 {
            clamp((bow_mag - 0.04) * 3.5, 0.0, 1.8)
        } else {
            0.0
        };

        for i in 0..n {
            let hg = self.hinge(i, params);
            let k_base = k_bases[i];

            let (k_pitch, k_yaw, zeta_pitch, zeta_yaw) = if is_sabre {
                // Sabre flat-ribbon / Y-channel cutting blade cross-section:
                // - Front-and-back (pitch: cutting edge & spine) has the HIGHEST stiffness & damping
                // - Sides (yaw: flat faces) have the WEAKEST stiffness & damping (Sabre bends sideways)
                (
                    k_base * 1.75,
                    k_base * 0.95,
                    (params.blade_damping * 1.55).min(1.15),
                    (params.blade_damping * 0.72).min(1.15),
                )
            } else {
                // Épée / Foil V-channel / rectangular thrusting blade cross-section:
                // - Bending DOWN (negative pitch) offers the least resistance (authentic downward flicks)
                // - Bending UP (positive pitch) offers noticeably more resistance
                // - Bending SIDEWAYS (yaw) offers the highest resistance & damping
                (
                    if ep[i] < 0.0 {
                        k_base * 0.78
                    } else {
                        k_base * 1.22
                    },
                    k_base * 1.65,
                    (params.blade_damping
                        * if prev_vp[i] < 0.0 {
                            0.72
                        } else {
                            1.28
                        })
                    .min(1.15),
                    (params.blade_damping * 1.55).min(1.15),
                )
            };

            // Critical damping = 2 * sqrt(k * I); scale by directional damping ratio
            let c_pitch = 2.0 * (k_pitch * hg.dyn_inertia).sqrt() * zeta_pitch;
            let c_yaw = 2.0 * (k_yaw * hg.dyn_inertia).sqrt() * zeta_yaw;

            // Spring restoring torque toward resting arc `(rest_p, rest_y)` + directional damping
            let spring_p = -k_pitch * ep[i] - c_pitch * prev_vp[i];
            let spring_y = -k_yaw * ey[i] - c_yaw * prev_vy[i];

            // Cross-sectional curvature continuity & inflection strain-gradient straightening torque:
            // Couples adjacent joints across the blade cross-section so smooth C-curves flex naturally
            // while opposite-sign inflections (S-curves / zig-zags) generate strong restoring torque.
            let mut grad_p = 0.0_f64;
            let mut grad_y = 0.0_f64;
            if n > 1 {
                let p_ratio = k_pitch / k_base.max(1e-6);
                let y_ratio = k_yaw / k_base.max(1e-6);
                for &nbr in &[i.wrapping_sub(1), i + 1] {
                    if nbr < n {
                        // Cross-sectional moment transfer across the joint is bounded by the
                        // thinner adjacent section `min(k_i, k_nbr)`, preventing a flexible foible
                        // from over-pulling a stiff forte while strongly resisting inflections.
                        let k_joint = k_base.min(k_bases[nbr]);
                        let diff_p = ep[nbr] - ep[i];
                        let diff_y = ey[nbr] - ey[i];
                        // Smooth, N-invariant inflection strain-gradient factor: zero-crossings during
                        // a clean whip/flick stay silky smooth, while real opposite-sign S-curves &
                        // zig-zags ramp rapidly to full cross-sectional straightening resistance.
                        let opp_p = -ep[i] * ep[nbr];
                        let inflect_p = if opp_p > 0.0 {
                            clamp(opp_p.sqrt() * n_f * 12.0, 0.0, 1.0)
                        } else {
                            0.0
                        };
                        let opp_y = -ey[i] * ey[nbr];
                        let inflect_y = if opp_y > 0.0 {
                            clamp(opp_y.sqrt() * n_f * 12.0, 0.0, 1.0)
                        } else {
                            0.0
                        };
                        let g_p = 0.90 * inflect_p;
                        let g_y = 0.90 * inflect_y;
                        let kp_g = k_joint * p_ratio * g_p;
                        let ky_g = k_joint * y_ratio * g_y;
                        let cp_g = 2.0 * (kp_g * hg.dyn_inertia).sqrt() * 0.35;
                        let cy_g = 2.0 * (ky_g * hg.dyn_inertia).sqrt() * 0.35;
                        grad_p += kp_g * diff_p + cp_g * (prev_vp[nbr] - prev_vp[i]);
                        grad_y += ky_g * diff_y + cy_g * (prev_vy[nbr] - prev_vy[i]);
                    }
                }
            }

            // Bowed-blade straightening torque: when the blade is actively bowed (e.g. coaxial thrust),
            // resist any section bending opposite to the dominant bow direction (anti-S-curve).
            let mut straight_p = 0.0_f64;
            let mut straight_y = 0.0_f64;
            if bow_gain > 0.0 {
                let proj = ep[i] * bow_dir_p + ey[i] * bow_dir_y;
                if proj < 0.0 {
                    straight_p = k_pitch * bow_gain * (-proj) * bow_dir_p;
                    straight_y = k_yaw * bow_gain * (-proj) * bow_dir_y;
                }
                let vel_proj = prev_vp[i] * bow_dir_p + prev_vy[i] * bow_dir_y;
                if proj < 0.0 && vel_proj < 0.0 {
                    let c_str = 0.35 * c_pitch;
                    straight_p += c_str * (-vel_proj) * bow_dir_p;
                    straight_y += c_str * (-vel_proj) * bow_dir_y;
                }
            }

            // Inertial whip reaction from wrist angular & linear acceleration (creates flicks!)
            let whip_p = -(root_alpha_p + linear_pitch_acc)
                * hg.inertia
                * hg.whip_weight
                * params.whip_coupling;
            let whip_y = -(root_alpha_y + linear_yaw_acc)
                * hg.inertia
                * hg.whip_weight
                * params.whip_coupling;

            let seg_alpha_p = (spring_p + grad_p + straight_p + whip_p) / hg.dyn_inertia;
            let seg_alpha_y = (spring_y + grad_y + straight_y + whip_y) / hg.dyn_inertia;

            self.bend_vel_pitch[i] = clamp(
                self.bend_vel_pitch[i] + seg_alpha_p * dt,
                -hg.max_omega,
                hg.max_omega,
            );
            self.bend_vel_yaw[i] = clamp(
                self.bend_vel_yaw[i] + seg_alpha_y * dt,
                -hg.max_omega,
                hg.max_omega,
            );

            self.bend_pitch[i] = clamp(
                self.bend_pitch[i] + self.bend_vel_pitch[i] * dt,
                -hg.max_bend,
                hg.max_bend,
            );
            self.bend_yaw[i] = clamp(
                self.bend_yaw[i] + self.bend_vel_yaw[i] * dt,
                -hg.max_bend,
                hg.max_bend,
            );

            let bend_mag = (self.bend_pitch[i] * self.bend_pitch[i]
                + self.bend_yaw[i] * self.bend_yaw[i])
                .sqrt();
            if bend_mag > max_bend {
                max_bend = bend_mag;
            }
            sum_pitch += self.bend_pitch[i];
            sum_yaw += self.bend_yaw[i];
        }
        self.max_bend_angle = max_bend;
        self.total_bend_angle = (sum_pitch * sum_pitch + sum_yaw * sum_yaw).sqrt();

        // 3. Reconstruct world-space nodes from (wrist + linear arm deflection) + accumulated chain angles
        self.rebuild_nodes(facing, wrist_pos + self.arm_deflection);
        let n = self.segments;
        self.tip_vel = (self.nodes[n] - self.prev_nodes[n]).scale(1.0 / dt);
        self.tip_speed = self.tip_vel.length();
    }

    /// Applies a pure linear arm-drive reaction impulse to the wrist/arm spring (stronger, slower than wrist).
    pub fn apply_arm_linear_impulse(&mut self, impulse: Vec3) {
        // Effective arm mass (~2.8 kg) is much heavier than wrist/blade inertia, so arm moves slower
        // but carries far more mechanical force when driving across a line.
        const ARM_EFFECTIVE_MASS: f64 = 2.8;
        let dv = impulse.scale(1.0 / ARM_EFFECTIVE_MASS);
        self.arm_deflection_vel = self.arm_deflection_vel + dv;
        let speed = self.arm_deflection_vel.length();
        if speed > 3.5 {
            self.arm_deflection_vel = self.arm_deflection_vel.scale(3.5 / speed);
        }
    }

    /// Simulates a padded 800N fencing jacket absorbing blade vibration and kinetic energy on contact,
    /// eliminating high-frequency chatter/flickering when pressing against torso or arms.
    pub fn damp_on_jacket_contact(&mut self, seg_idx: usize, retain: f64) {
        let r = clamp(retain, 0.2, 1.0);
        let root_r = lerp(r, 1.0, 0.35);
        self.root_omega_pitch *= root_r;
        self.root_omega_yaw *= root_r;
        let seg = seg_idx.min(self.segments - 1);
        for j in 0..=seg {
            self.bend_vel_pitch[j] *= r;
            self.bend_vel_yaw[j] *= r;
        }
    }

    /// Applies a coaxial Euler buckling bend across elastic blade hinges `0..=hit_seg` when
    /// the blade thrusts axially into a body capsule (where lateral `r x J` torque is near zero).
    /// Produces a smooth, resolution-independent C-curve bow scaled by `j_axial`.
    pub fn apply_coaxial_buckle(
        &mut self,
        facing: f64,
        hit_seg: usize,
        j_axial: f64,
        surface_normal: Vec3,
    ) {
        if j_axial <= 1e-6 || self.segments == 0 {
            return;
        }
        let n = self.segments;
        let last = hit_seg.min(n - 1);
        let seg_scale = 4.0 / (n as f64);

        // Determine natural buckle direction in the vertical plane (preserve existing bow,
        // otherwise follow the body surface normal's vertical component, defaulting upward).
        let mut cur_pitch_sum = 0.0;
        for i in 0..n {
            cur_pitch_sum += self.bend_pitch[i];
        }
        let pitch_sign = if cur_pitch_sum < -0.03 {
            -1.0
        } else if cur_pitch_sum > 0.03 {
            1.0
        } else if surface_normal.y < -0.08 {
            -1.0
        } else {
            1.0
        };
        // Slight lateral bow if hitting a curved side of a limb/torso
        let lat_bias = clamp(-surface_normal.z * facing * self.handedness, -0.5, 0.5);

        let dummy = BladeParams::default();
        let strength = clamp(j_axial, 0.0, 2.0);
        let mut max_bend = 0.0_f64;
        let mut sum_pitch = 0.0_f64;
        let mut sum_yaw = 0.0_f64;
        for i in 0..n {
            let hg = self.hinge(i, &dummy);
            if i <= last {
                // Smooth first-mode Euler bow weighting along 0..=last (mean ≈ 1.0, peak mid-foible)
                let u = ((i as f64) + 0.5) / ((last as f64) + 1.0);
                let arch_w = 0.65 + 0.55 * sin_cos_det(u * core::f64::consts::PI).0;
                let w = (0.35 + 0.65 * hg.contact_compliance) * arch_w * seg_scale;
                // If this joint was counter-bent opposite to the coaxial bow, straighten it strongly
                // so axial compression forms a clean C-curve instead of an S-curve.
                let oppose_p = if self.bend_pitch[i] * pitch_sign < 0.0 {
                    -0.55 * self.bend_pitch[i]
                } else {
                    0.0
                };
                let d_pitch = pitch_sign * strength * 0.14 * w + oppose_p;
                let d_yaw = lat_bias * strength * 0.08 * w;
                self.bend_pitch[i] = clamp(self.bend_pitch[i] + d_pitch, -hg.max_bend, hg.max_bend);
                self.bend_yaw[i] = clamp(self.bend_yaw[i] + d_yaw, -hg.max_bend, hg.max_bend);
                if self.bend_vel_pitch[i] * pitch_sign < 0.0 {
                    self.bend_vel_pitch[i] *= 0.35;
                }
                self.bend_vel_pitch[i] = clamp(
                    self.bend_vel_pitch[i] + pitch_sign * strength * 3.8 * w,
                    -hg.max_omega,
                    hg.max_omega,
                );
                self.bend_vel_yaw[i] = clamp(
                    self.bend_vel_yaw[i] + lat_bias * strength * 2.2 * w,
                    -hg.max_omega,
                    hg.max_omega,
                );
            }
            let mag = (self.bend_pitch[i] * self.bend_pitch[i]
                + self.bend_yaw[i] * self.bend_yaw[i])
                .sqrt();
            if mag > max_bend {
                max_bend = mag;
            }
            sum_pitch += self.bend_pitch[i];
            sum_yaw += self.bend_yaw[i];
        }
        self.max_bend_angle = max_bend;
        self.total_bend_angle = (sum_pitch * sum_pitch + sum_yaw * sum_yaw).sqrt();
    }

    /// Gently relaxes `bend_pitch` / `bend_yaw` over 6 lightweight iterations so the elastic blade's
    /// tip (`nodes[N]`) stays pinned on `target_pos` (simulating a sticky point-weapon tip seated
    /// in the opponent's jacket/mask dimple) while bowing cleanly into an Euler C-curve when compressed.
    pub fn pin_tip_to(
        &mut self,
        facing: f64,
        wrist_pos: Vec3,
        target_pos: Vec3,
        buckle_normal: Vec3,
    ) {
        let n = self.segments;
        if n == 0 {
            return;
        }
        let right = Vec3::new(0.0, 0.0, facing * self.handedness);
        let dummy = BladeParams::default();

        let mut cur_pitch_sum = 0.0;
        for i in 0..n {
            cur_pitch_sum += self.bend_pitch[i];
        }
        let pitch_sign = if cur_pitch_sum < -0.03 {
            -1.0
        } else if cur_pitch_sum > 0.03 {
            1.0
        } else if buckle_normal.y < -0.08 {
            -1.0
        } else {
            1.0
        };

        let inv_n = 1.0 / (n as f64);
        let half_n = ((n / 2).max(1)) as f64;
        for iter in 0..6 {
            let tip = self.tip();
            let err = target_pos - tip;
            if err.length() < 0.003 && iter > 0 {
                break;
            }
            let cur_chord = (tip - wrist_pos).length();
            let tgt_chord = (target_pos - wrist_pos).length();
            let chord_excess = (cur_chord - tgt_chord).max(0.0);
            let chord_short = (tgt_chord - cur_chord).max(0.0);
            let relax_scale = if chord_short > 0.004 {
                clamp(1.0 - chord_short * 2.5, 0.78, 0.97)
            } else {
                1.0
            };

            let err_p = err.dot(Vec3::Y);
            let err_y = err.dot(right);
            // Proportional Euler C-arch step when compressed: proximal half bows in `pitch_sign`,
            // distal half counter-curves so the tip lands cleanly on `target_pos`.
            let bow_step = if chord_excess > 0.004 {
                pitch_sign * clamp((2.0 * chord_excess / BLADE_LEN).sqrt() * 0.16, 0.0, 0.14)
            } else {
                0.0
            };

            let mut max_bend = 0.0_f64;
            let mut sum_pitch = 0.0_f64;
            let mut sum_yaw = 0.0_f64;
            for i in 0..n {
                let hg = self.hinge(i, &dummy);
                let lever = (tip - self.nodes[i]).length().max(0.18);
                let dp_err = clamp(err_p / lever, -0.30, 0.30) * inv_n * 1.15;
                let dy_err = clamp(err_y / lever, -0.30, 0.30) * inv_n * 1.15;
                let bow_i = if 2 * i < n {
                    bow_step / half_n
                } else {
                    -bow_step / half_n
                };
                self.bend_pitch[i] = clamp(
                    self.bend_pitch[i] * relax_scale + dp_err + bow_i,
                    -hg.max_bend,
                    hg.max_bend,
                );
                self.bend_yaw[i] = clamp(
                    self.bend_yaw[i] * relax_scale + dy_err,
                    -hg.max_bend,
                    hg.max_bend,
                );
                let mag = (self.bend_pitch[i] * self.bend_pitch[i]
                    + self.bend_yaw[i] * self.bend_yaw[i])
                    .sqrt();
                if mag > max_bend {
                    max_bend = mag;
                }
                sum_pitch += self.bend_pitch[i];
                sum_yaw += self.bend_yaw[i];
            }
            self.max_bend_angle = max_bend;
            self.total_bend_angle = (sum_pitch * sum_pitch + sum_yaw * sum_yaw).sqrt();
            self.rebuild_nodes(facing, wrist_pos);
        }

        // If blade elastic bend capacity is saturated under deep lunge compression, allow slight
        // wrist/elbow compliance (`arm_deflection`) so the seated tip stays glued on `target_pos`.
        let residual = target_pos - self.tip();
        let res_len = residual.length();
        if res_len > 0.004 {
            let max_shift = 0.09_f64;
            let shift = if res_len > max_shift {
                residual.scale(max_shift / res_len)
            } else {
                residual
            };
            let old_def = self.arm_deflection;
            let new_def = old_def + shift;
            let def_len = new_def.length();
            self.arm_deflection = if def_len > 0.14 {
                new_def.scale(0.14 / def_len)
            } else {
                new_def
            };
            self.rebuild_nodes(facing, wrist_pos + (self.arm_deflection - old_def));
        }

        // Jacket/mask contact friction damps tip vibration while anchored
        for i in 0..n {
            self.bend_vel_pitch[i] *= 0.68;
            self.bend_vel_yaw[i] *= 0.68;
        }
    }

    /// Unit direction of the blade root (handle/guard axis) in world space.
    #[inline]
    pub fn root_dir(&self, facing: f64) -> Vec3 {
        let fwd = Vec3::new(facing, 0.0, 0.0);
        let up = Vec3::Y;
        let right = Vec3::new(0.0, 0.0, facing * self.handedness);
        let (sp, cp) = sin_cos_det(self.root_pitch);
        let (sy, cy) = sin_cos_det(self.root_yaw);
        (fwd.scale(cp * cy) + up.scale(sp) + right.scale(cp * sy)).normalize_or(fwd)
    }

    /// Reconstructs `self.nodes[0..=N]` from `wrist_pos`, `facing`, and accumulated pitch/yaw angles.
    pub fn rebuild_nodes(&mut self, facing: f64, wrist_pos: Vec3) {
        let fwd = Vec3::new(facing, 0.0, 0.0);
        let up = Vec3::Y;
        let right = Vec3::new(0.0, 0.0, facing * self.handedness);
        let seg_len = self.seg_len();

        self.nodes[0] = wrist_pos;
        let mut acc_pitch = self.root_pitch;
        let mut acc_yaw = self.root_yaw;

        for i in 0..self.segments {
            acc_pitch += self.bend_pitch[i];
            acc_yaw += self.bend_yaw[i];
            let (sp, cp) = sin_cos_det(acc_pitch);
            let (sy, cy) = sin_cos_det(acc_yaw);
            let seg_dir =
                (fwd.scale(cp * cy) + up.scale(sp) + right.scale(cp * sy)).normalize_or(fwd);
            self.nodes[i + 1] = self.nodes[i] + seg_dir.scale(seg_len);
        }
    }

    /// Applies a world-space contact impulse `impulse` at `(seg_idx, u)` along the blade.
    ///
    /// Because torque is `tau = r x F`, contact near the **forte** (`seg_idx = 0`) has a tiny
    /// lever arm against the wrist PD controller, while contact near the **foible** (last segment)
    /// has a long lever arm and low stiffness — producing authentic forte-beats-foible leverage!
    pub fn apply_contact_impulse(&mut self, facing: f64, seg_idx: usize, u: f64, impulse: Vec3) {
        let seg = seg_idx.min(self.segments - 1);
        let local_u = clamp(u, 0.0, 1.0);
        let up = Vec3::Y;
        let right = Vec3::new(0.0, 0.0, facing * self.handedness);
        let seg_len = self.seg_len();

        // Project impulse onto pitch (+up) and yaw (+right) transverse directions
        let j_pitch = impulse.dot(up);
        let j_yaw = impulse.dot(right);

        // Lever arm from wrist pivot to exact contact point
        let lever_wrist = ((seg as f64) + local_u) * seg_len;
        let root_inertia = 0.055;
        let d_root_p = (lever_wrist * j_pitch) / root_inertia;
        let d_root_y = (lever_wrist * j_yaw) / root_inertia;

        self.root_omega_pitch = clamp(self.root_omega_pitch + d_root_p, -MAX_OMEGA, MAX_OMEGA);
        self.root_omega_yaw = clamp(self.root_omega_yaw + d_root_y, -MAX_OMEGA, MAX_OMEGA);

        // Distribute elastic angular impulse into joints `0..=seg` proportionally to distal lever arm.
        // Forte joints resist deformation strongly; foible joints flex easily. The hinge chain only
        // needs inertia/compliance; `BladeParams` is not required (stiffness is not used here).
        let dummy = BladeParams::default();
        for j in 0..=seg {
            let hg = self.hinge(j, &dummy);
            let lever_joint = ((seg - j) as f64 + local_u) * seg_len;
            let inv_i = hg.contact_compliance / hg.dyn_inertia;
            self.bend_vel_pitch[j] = clamp(
                self.bend_vel_pitch[j] + lever_joint * j_pitch * inv_i,
                -hg.max_omega,
                hg.max_omega,
            );
            self.bend_vel_yaw[j] = clamp(
                self.bend_vel_yaw[j] + lever_joint * j_yaw * inv_i,
                -hg.max_omega,
                hg.max_omega,
            );
        }
    }

    /// Computes the exact kinematic transverse inverse mass `J M^{-1} J^T` at `(seg_idx, u)`
    /// matching `apply_contact_impulse` line-for-line.
    ///
    /// Matching the exact impulse Jacobian guarantees that a zero-restitution collision (`e = 0`)
    /// brings the contact point's relative normal velocity to exactly `0.0` with zero super-elastic
    /// bouncing for any blade segment count `N = 1..=32`, while naturally preserving forte-beats-foible
    /// leverage (small `inv_m` near forte, large `inv_m` near foible).
    #[inline]
    pub fn effective_inv_mass(&self, seg_idx: usize, u: f64) -> f64 {
        let seg = seg_idx.min(self.segments - 1);
        let local_u = clamp(u, 0.0, 1.0);
        let seg_len = self.seg_len();
        let lever_wrist = ((seg as f64) + local_u) * seg_len;
        let mut inv_m = (lever_wrist * lever_wrist) / 0.055;
        let dummy = BladeParams::default();
        for j in 0..=seg {
            let hg = self.hinge(j, &dummy);
            let lever_joint = ((seg - j) as f64 + local_u) * seg_len;
            inv_m += (lever_joint * lever_joint) * (hg.contact_compliance / hg.dyn_inertia);
        }
        inv_m.max(0.25)
    }

    /// Emits bell guard + N elastic blade `BoneInstance` segments into `out`.
    pub fn write_bones(&self, team_index: u8, facing: f64, out: &mut Vec<BoneInstance>) {
        let blade_style = if team_index == 0 { 2.0_f32 } else { 12.0_f32 };
        let guard_dir = (self.nodes[1] - self.nodes[0]).normalize_or(Vec3::new(facing, 0.0, 0.0));
        let guard_end = self.nodes[0] + guard_dir.scale(0.045);

        // Bell guard at wrist
        out.push(BoneInstance {
            start: self.nodes[0].to_f32_array(),
            radius: GUARD_RADIUS as f32,
            end: guard_end.to_f32_array(),
            style: blade_style,
        });

        // N tapered elastic blade segments
        for i in 0..self.segments {
            let a = if i == 0 { guard_end } else { self.nodes[i] };
            let b = self.nodes[i + 1];
            out.push(BoneInstance {
                start: a.to_f32_array(),
                radius: self.seg_radius(i) as f32,
                end: b.to_f32_array(),
                style: blade_style,
            });
        }
    }

    #[inline]
    pub fn tip(&self) -> Vec3 {
        self.nodes[self.segments]
    }

    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_f64(self.root_pitch);
        h.write_f64(self.root_yaw);
        h.write_f64(self.root_omega_pitch);
        h.write_f64(self.root_omega_yaw);
        h.write_f64(self.prev_omega_pitch);
        h.write_f64(self.prev_omega_yaw);
        for i in 0..self.segments {
            h.write_f64(self.bend_pitch[i]);
            h.write_f64(self.bend_yaw[i]);
            h.write_f64(self.bend_vel_pitch[i]);
            h.write_f64(self.bend_vel_yaw[i]);
        }
        for n in &self.nodes[..=self.segments] {
            h.write_vec3(*n);
        }
        h.write_vec3(self.prev_wrist_pos);
        h.write_vec3(self.prev_wrist_vel);
        h.write_vec3(self.arm_deflection);
        h.write_vec3(self.arm_deflection_vel);
        h.write_f64(self.bind_loss);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::{ArmCmd, FootworkCmd, GuardLine, InputState};
    use crate::sim::{MatchState, Weapon, SUBSTEP_DT};

    const WRIST: Vec3 = Vec3::new(0.0, 1.2, 0.0);

    fn total_pitch(b: &BladeState) -> f64 {
        b.bend_pitch[..b.segments].iter().sum()
    }

    fn total_yaw(b: &BladeState) -> f64 {
        b.bend_yaw[..b.segments].iter().sum()
    }

    /// Peak guard-to-tip whip bend during the standard "raise then snap down" flick.
    fn flick_peak(n: usize) -> f64 {
        let mut m = MatchState::with_blade_segments(Weapon::Epee, 55, n);
        let input =
            |p: f64| InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, p, 0.0);
        for _ in 0..15 {
            m.step(input(0.85), InputState::default());
        }
        let mut peak = 0.0_f64;
        for _ in 0..18 {
            m.step(input(-0.85), InputState::default());
            peak = peak.max(total_pitch(&m.fencers[0].blade).abs());
        }
        peak
    }

    /// Contact impulse at physical blade position `xi`; returns (peak total yaw bend, peak tip
    /// lateral displacement, settling frequency in Hz from zero crossings of the total bend).
    fn contact_response(n: usize, xi: f64) -> (f64, f64, f64) {
        let params = BladeParams::default();
        let mut b = BladeState::with_segments(1.0, WRIST, 0.0, n);
        let s = xi * n as f64;
        let seg = (s as usize).min(n - 1);
        b.apply_contact_impulse(1.0, seg, s - seg as f64, Vec3::new(0.0, 0.0, 0.35));
        // Hold the wrist rigidly so only the elastic chain responds.
        b.root_omega_pitch = 0.0;
        b.root_omega_yaw = 0.0;
        let (mut peak, mut peak_tip, mut crossings, mut prev) = (0.0_f64, 0.0_f64, 0u32, 0.0_f64);
        let steps = 480;
        for _ in 0..steps {
            b.step_substep(1.0, WRIST, 0.0, 0.0, &params, SUBSTEP_DT);
            b.root_yaw = 0.0;
            b.root_omega_yaw = 0.0;
            b.rebuild_nodes(1.0, WRIST + b.arm_deflection);
            let t = total_yaw(&b);
            peak = peak.max(t.abs());
            peak_tip = peak_tip.max(b.tip().z.abs());
            if prev != 0.0 && t != 0.0 && (t > 0.0) != (prev > 0.0) {
                crossings += 1;
            }
            if t != 0.0 {
                prev = t;
            }
        }
        let secs = steps as f64 * SUBSTEP_DT;
        (peak, peak_tip, crossings as f64 / (2.0 * secs))
    }

    #[test]
    fn deterministic_pow_helpers_match_powf() {
        for &x in &[0.0, 0.05, 0.25, 0.5, 0.75, 0.9, 1.0] {
            assert!((profile::pow_11_8(x) - f64::powf(x, 1.375)).abs() < 1e-12);
            assert!((profile::pow_19_8(x) - f64::powf(x, 2.375)).abs() < 1e-12);
        }
    }

    #[test]
    #[allow(clippy::needless_range_loop)]
    fn analytic_profiles_fit_reference_tables() {
        let p = BladeParams::default();
        for j in 0..4 {
            let xi = j as f64 / 4.0;
            let k_ref = p.segment_stiffness(j);
            let k_fit = p.forte_stiffness * profile::stiffness_ratio(xi, p.foible_stiffness_ratio);
            assert!(
                (k_fit / k_ref - 1.0).abs() < 0.03,
                "stiffness fit hinge {j}: {k_fit:.3} vs {k_ref:.3}"
            );
            let i_fit = profile::modal_inertia(xi);
            assert!(
                (i_fit / SEG_INERTIA[j] - 1.0).abs() < 0.15,
                "inertia fit hinge {j}: {i_fit:.5} vs {:.5}",
                SEG_INERTIA[j]
            );
        }
        // Foible ratio is pinned exactly at xi = 0.75 for any slider value.
        for &r in &[0.05, 0.12, 0.3, 0.5] {
            assert!((profile::stiffness_ratio(0.75, r) - r).abs() < 1e-12);
        }
        // Stiffness and inertia decrease monotonically toward the tip.
        let mut prev = (f64::INFINITY, f64::INFINITY);
        for j in 0..=20 {
            let xi = j as f64 / 20.0;
            let cur = (
                profile::stiffness_ratio(xi, 0.12),
                profile::modal_inertia(xi),
            );
            assert!(cur.0 < prev.0 && cur.1 < prev.1 && cur.0 > 0.0 && cur.1 > 0.0);
            prev = cur;
        }
    }

    #[test]
    fn reference_blade_keeps_legacy_tables() {
        let p = BladeParams::default();
        let b = BladeState::new(1.0, WRIST, 0.0);
        assert_eq!(b.segments, 4);
        for j in 0..4 {
            let hg = b.hinge(j, &p);
            assert_eq!(hg.k_base, p.segment_stiffness(j));
            assert_eq!(hg.inertia, SEG_INERTIA[j]);
            assert_eq!(hg.dyn_inertia, SEG_INERTIA[j]);
            assert_eq!(hg.whip_weight, WHIP_WEIGHT[j]);
            assert_eq!(hg.max_bend, MAX_SEG_BEND[j]);
            assert_eq!(b.seg_radius(j), BLADE_SEG_RADII[j]);
            assert_eq!(b.sample_point(j as f64 / 4.0), b.nodes[j]);
        }
        assert_eq!(b.tip_button_u(), 0.86);
        assert_eq!(b.seg_len(), SEG_LEN);
    }

    #[test]
    fn segment_count_is_clamped_and_geometry_is_consistent() {
        assert_eq!(
            BladeState::with_segments(1.0, WRIST, 0.0, 0).segments,
            MIN_BLADE_SEGMENTS
        );
        assert_eq!(
            BladeState::with_segments(1.0, WRIST, 0.0, 500).segments,
            MAX_BLADE_SEGMENTS
        );
        for n in [1, 2, 7, 10, 32] {
            let b = BladeState::with_segments(1.0, WRIST, 0.0, n);
            let len: f64 = (0..n).map(|i| (b.nodes[i + 1] - b.nodes[i]).length()).sum();
            assert!((len - BLADE_LEN).abs() < 1e-9, "N={n} blade length {len}");
            assert!((b.tip() - b.sample_point(1.0)).length() < 1e-12);
            // Physical tip-button length (~3.1 cm) is preserved.
            let button = (1.0 - b.tip_button_u()) * b.seg_len();
            assert!(button <= TIP_BUTTON_LEN + 1e-12);
            if b.seg_len() >= TIP_BUTTON_LEN {
                assert!((button - TIP_BUTTON_LEN).abs() < 1e-12);
            }
        }
    }

    /// Global blade response must converge as segments are added: more segments resolve the
    /// curvature better, but must not change the blade's overall stiffness, frequency or leverage.
    #[test]
    fn global_response_converges_with_segment_count() {
        let reference = (
            flick_peak(4),
            contact_response(4, 0.85),
            contact_response(4, 0.40),
        );
        println!("N | flick_peak | contact@0.85 peak | tip_z | freq_hz | contact@0.40 peak");
        let mut flicks = Vec::new();
        for n in [2, 3, 4, 5, 6, 8, 10, 16, 32] {
            let f = flick_peak(n);
            let (p, tz, hz) = contact_response(n, 0.85);
            let (p2, _, _) = contact_response(n, 0.40);
            println!("{n:2} | {f:.4} | {p:.4} | {tz:.4} | {hz:.2} | {p2:.4}");
            flicks.push((n, f));
            if n >= 4 {
                let rel = |a: f64, b: f64| (a / b - 1.0).abs();
                assert!(
                    rel(f, reference.0) < 0.25,
                    "N={n} flick {f:.4} vs {:.4}",
                    reference.0
                );
                assert!(rel(p, reference.1 .0) < 0.15, "N={n} foible contact {p:.4}");
                assert!(
                    rel(tz, reference.1 .1) < 0.15,
                    "N={n} tip displacement {tz:.4}"
                );
                assert!(rel(hz, reference.1 .2) < 0.15, "N={n} frequency {hz:.2} Hz");
                assert!(
                    rel(p2, reference.2 .0) < 0.30,
                    "N={n} mid-blade contact {p2:.4}"
                );
            }
        }
        // Successive refinements change the answer less and less (convergence).
        let f = |n: usize| flicks.iter().find(|(m, _)| *m == n).unwrap().1;
        assert!((f(32) - f(16)).abs() < (f(8) - f(4)).abs());
        assert!((f(16) - f(10)).abs() < (f(10) - f(4)).abs());
    }

    #[test]
    fn ten_segment_match_is_deterministic_scores_and_replays() {
        use crate::replay::ReplayLog;
        use crate::sparring::{compute_sparring_input, SparringMode};
        let run = |n: usize| {
            let mut m = MatchState::with_blade_segments(Weapon::Epee, 9, n);
            let mut log = ReplayLog::new(&m);
            for _ in 0..1500 {
                let i1 = compute_sparring_input(&m, 0, SparringMode::AggressiveLunger);
                let i2 = compute_sparring_input(&m, 1, SparringMode::ReactiveGuard);
                log.record_step(&mut m, i1, i2);
            }
            (m, log)
        };
        let (a, log_a) = run(10);
        let (b, _) = run(10);
        let (c, _) = run(4);
        assert_eq!(a.state_hash(), b.state_hash());
        assert_ne!(a.state_hash(), c.state_hash());
        assert!(log_a.verify_from_scratch());
        assert_eq!(log_a.seek(900).fencers[0].blade.segments, 10);
        assert!(
            a.scores[0] + a.scores[1] > 0,
            "10-segment blades must still score touches"
        );
        for f in &a.fencers {
            assert_eq!(f.blade.segments, 10);
            for i in 0..=10 {
                let v = f.blade.nodes[i];
                assert!(v.x.is_finite() && v.y.is_finite() && v.z.is_finite());
            }
        }
    }

    #[test]
    fn ten_segment_forte_still_beats_foible() {
        let params = BladeParams::default();
        let mut forte = BladeState::with_segments(1.0, WRIST, 0.0, 10);
        let mut foible = BladeState::with_segments(-1.0, Vec3::new(1.0, 1.2, 0.0), 0.0, 10);
        let impulse = Vec3::new(0.0, 0.0, 1.5);
        // Same physical positions as the 4-segment test: xi = 0.0625 (forte) vs 0.9375 (foible).
        forte.apply_contact_impulse(1.0, 0, 0.625, -impulse);
        foible.apply_contact_impulse(-1.0, 9, 0.375, impulse);
        for _ in 0..12 {
            forte.step_substep(1.0, WRIST, 0.0, 0.0, &params, SUBSTEP_DT);
            foible.step_substep(
                -1.0,
                Vec3::new(1.0, 1.2, 0.0),
                0.0,
                0.0,
                &params,
                SUBSTEP_DT,
            );
        }
        let d = |b: &BladeState| {
            b.root_yaw.abs()
                + b.bend_yaw[..b.segments]
                    .iter()
                    .map(|v| v.abs())
                    .sum::<f64>()
        };
        assert!(
            d(&foible) > d(&forte) * 3.0,
            "foible {:.3} vs forte {:.3}",
            d(&foible),
            d(&forte)
        );
    }

    #[test]
    fn sixteen_segment_blade_resists_s_curves_and_coaxial_zigzags() {
        let params = BladeParams::default();
        let n = 16;

        // 1. Compare an S-curve (sign inversion at mid-blade) vs a smooth C-curve of equal bend.
        let mut s_blade = BladeState::with_segments(1.0, WRIST, 0.0, n);
        let mut c_blade = BladeState::with_segments(1.0, WRIST, 0.0, n);
        for i in 0..n {
            c_blade.bend_pitch[i] = 0.04;
            s_blade.bend_pitch[i] = if i < n / 2 { 0.04 } else { -0.04 };
        }
        // Count sign-inversion jump at inflection after 6 substeps (~12.5 ms, before quarter-period)
        for _ in 0..6 {
            s_blade.step_substep(1.0, WRIST, 0.0, 0.0, &params, SUBSTEP_DT);
            c_blade.step_substep(1.0, WRIST, 0.0, 0.0, &params, SUBSTEP_DT);
        }
        let s_inflection_jump = (s_blade.bend_pitch[n / 2] - s_blade.bend_pitch[n / 2 - 1]).abs();
        assert!(
            s_inflection_jump < 0.055,
            "S-curve inflection jump should rapidly straighten (got {s_inflection_jump:.4})"
        );
        // C-curve retains smooth single-sign bow
        assert!(c_blade.bend_pitch[..n].iter().all(|&b| b > 0.0));

        // 2. Coaxial buckle on a blade with a slight opposing foible bend straightens into a C-curve.
        let mut bx = BladeState::with_segments(1.0, WRIST, 0.0, n);
        for i in 0..n {
            bx.bend_pitch[i] = if i < n / 2 { 0.025 } else { -0.012 };
        }
        bx.apply_coaxial_buckle(1.0, n - 1, 1.2, Vec3::new(-1.0, 0.2, 0.0));
        for _ in 0..10 {
            bx.step_substep(1.0, WRIST, 0.0, 0.0, &params, SUBSTEP_DT);
        }
        let neg_count = bx.bend_pitch[..n].iter().filter(|&&b| b < -0.002).count();
        assert_eq!(
            neg_count, 0,
            "Coaxial buckling must straighten opposing bends into a clean C-curve (neg={neg_count})"
        );
    }
}
