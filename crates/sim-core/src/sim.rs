//! Fixed-timestep deterministic match state (`60 Hz` outer ticks, `8` sub-steps = `480 Hz`).

use crate::blade::{
    clamp_blade_segments, BladeFirmness, BladeParams, EPEE_GUARD_RIM_RADIUS, GUARD_RADIUS,
    MAX_FIE_REST_ARC_CM,
};
use crate::collision::{
    detect_sabre_cut, detect_tip_hit_with_force, fencer_body_capsules,
    resolve_blade_body_collisions_ex, resolve_blade_collisions_with_guard, resolve_body_collision,
    resolve_sabre_finger_guard_collisions, resolve_self_forearm_collision,
    sabre_finger_guard_segment_handed, tip_blocked_by_bell_guard, EventKind, SimEvent, TargetZone,
    BELL_GUARD_DEPTH, FIE_EPEE_MIN_TIP_FORCE_N, FIE_FOIL_MIN_TIP_FORCE_N,
    SABRE_FINGER_GUARD_RADIUS,
};
use crate::fencer::{
    en_garde_center_root_x, BalanceParams, BoneInstance, FencerState, FencerStats, FormParams,
    PrismVertex, BLADE_LEN, DEFAULT_FENCER_HEIGHT_M, EN_GARDE_REAR_OFFSET, EN_GARDE_X,
    PISTE_HALF_LENGTH,
};
use crate::input::{FootworkCmd, InputState, StanceDepth};
use crate::math::{clamp, splitmix64, Fnv1a64, Vec3};
use crate::rules::epee::{evaluate_epee_lockout, is_valid_epee_target};
use crate::rules::foil::{evaluate_foil_lockout, is_valid_foil_target, FoilRowState};
use crate::rules::sabre::{evaluate_sabre_lockout, is_valid_sabre_target};
use crate::rules::BoutConfig;

pub const TICK_RATE_HZ: u32 = 60;
pub const PHYSICS_SUBSTEPS: u32 = 8;
pub const TICK_DT: f64 = 1.0 / (TICK_RATE_HZ as f64);
pub const SUBSTEP_DT: f64 = TICK_DT / (PHYSICS_SUBSTEPS as f64);

/// Brief replay-clarity pause (45 ticks = 0.75 s) on `HALT_CORPS_A_CORPS`.
pub const CORPS_A_CORPS_PAUSE_TICKS: u32 = 45;
/// Scoring-light pause (60 ticks = 1.0 s) on `TouchScored` before resetting to en garde.
pub const TOUCH_SCORED_PAUSE_TICKS: u32 = 60;

/// Weapon ruleset identifier (Épée MVP, Foil & Sabre in Phase 7).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Weapon {
    #[default]
    Epee = 0,
    Foil = 1,
    Sabre = 2,
}

impl Weapon {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Foil,
            2 => Self::Sabre,
            _ => Self::Epee,
        }
    }
}

/// Current match/bout phase.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum MatchPhase {
    #[default]
    Fence,
    /// Active Épée `40 ms` simultaneous double-touch lockout window.
    Lockout {
        timer: f64,
        p1_hit: Option<TargetZone>,
        p2_hit: Option<TargetZone>,
    },
    /// Touch awarded pause with scoring lights illuminated before resetting to en garde.
    TouchScored {
        remaining_ticks: u32,
        p1_scored: bool,
        p2_scored: bool,
    },
    /// Brief halt pause after `200 ms` corps-à-corps grace window expires without a touch.
    HaltCorpsACorps {
        remaining_ticks: u32,
        halt_mid_x: f64,
    },
    /// Bout finished by score limit or bout clock expiration.
    MatchOver { winner: Option<u8> },
}

impl MatchPhase {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fence => "Fence",
            Self::Lockout { .. } => "LOCKOUT (40ms)",
            Self::TouchScored {
                p1_scored: true,
                p2_scored: true,
                ..
            } => "DOUBLE TOUCH!",
            Self::TouchScored {
                p1_scored: true,
                p2_scored: false,
                ..
            } => "TOUCH LEFT (P1)",
            Self::TouchScored {
                p1_scored: false,
                p2_scored: true,
                ..
            } => "TOUCH RIGHT (P2)",
            Self::TouchScored { .. } => "HALT",
            Self::HaltCorpsACorps { .. } => "HALT (Corps-a-Corps)",
            Self::MatchOver { winner: Some(0) } => "MATCH OVER — P1 WINS",
            Self::MatchOver { winner: Some(1) } => "MATCH OVER — P2 WINS",
            Self::MatchOver { .. } => "MATCH OVER — DRAW",
        }
    }

    pub fn code(self) -> u8 {
        match self {
            Self::Fence => 0,
            Self::Lockout { .. } => 1,
            Self::TouchScored { .. } => 2,
            Self::HaltCorpsACorps { .. } => 3,
            Self::MatchOver { .. } => 4,
        }
    }

    pub fn hash_into(self, h: &mut Fnv1a64) {
        h.write_u8(self.code());
        match self {
            Self::Fence => {}
            Self::Lockout {
                timer,
                p1_hit,
                p2_hit,
            } => {
                h.write_f64(timer);
                h.write_u8(p1_hit.map(|z| z as u8 + 1).unwrap_or(0));
                h.write_u8(p2_hit.map(|z| z as u8 + 1).unwrap_or(0));
            }
            Self::TouchScored {
                remaining_ticks,
                p1_scored,
                p2_scored,
            } => {
                h.write_u32(remaining_ticks);
                h.write_u8(u8::from(p1_scored));
                h.write_u8(u8::from(p2_scored));
            }
            Self::HaltCorpsACorps {
                remaining_ticks,
                halt_mid_x,
            } => {
                h.write_u32(remaining_ticks);
                h.write_f64(halt_mid_x);
            }
            Self::MatchOver { winner } => {
                h.write_u8(winner.map(|w| w + 1).unwrap_or(0));
            }
        }
    }
}

/// Single 480 Hz Right-of-Way transition recorded during a `60 Hz` tick (UI/telemetry only; not hashed).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowTransitionEvent {
    pub owner: crate::rules::foil::RowOwner,
    pub reason: crate::rules::foil::RowReason,
}

/// Self-contained, zero-DOM deterministic simulation state.
/// Sticky point-weapon tip anchor on an opponent body capsule (`TargetZone`).
/// Keeps the scoring/contacting tip seated in the jacket/mask dimple until either coaxial
/// force pulls it away opposite the contact direction or lateral force exceeds the zone threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TipAnchor {
    pub cap_idx: usize,
    pub u_b: f64,
    pub surface_offset: Vec3,
    pub outward_normal: Vec3,
    pub zone: TargetZone,
    /// Lateral tip velocity relative to target at impact (m/s), scaling jacket compression strain tolerance.
    pub impact_v_lat: f64,
}

/// Lateral handle-aim shear strain tolerance parameters (m) for sticky point-weapon anchoring.
/// On soft padded 800N jackets (`Torso`/`Arm`/`Leg`), strain tolerance scales proportionally
/// with initial impact lateral velocity (`base + gain * impact_v_lat`, clamped to `max`),
/// simulating dynamic jacket dimple compression; the hard steel `Mask` has a much smaller baseline & gain.
pub const STICKY_TIP_BASE_LAT_JACKET_M: f64 = 0.11;
pub const STICKY_TIP_VLAT_GAIN_JACKET: f64 = 0.055;
pub const STICKY_TIP_MAX_LAT_JACKET_M: f64 = 0.36;

pub const STICKY_TIP_BASE_LAT_MASK_M: f64 = 0.045;
pub const STICKY_TIP_VLAT_GAIN_MASK: f64 = 0.012;
pub const STICKY_TIP_MAX_LAT_MASK_M: f64 = 0.10;

/// Computes the lateral shear release threshold (m) for an anchored point-weapon tip.
#[inline]
pub fn sticky_tip_lateral_tolerance(zone: TargetZone, impact_v_lat: f64) -> f64 {
    let v = impact_v_lat.max(0.0);
    if zone == TargetZone::Mask {
        clamp(
            STICKY_TIP_BASE_LAT_MASK_M + STICKY_TIP_VLAT_GAIN_MASK * v,
            STICKY_TIP_BASE_LAT_MASK_M,
            STICKY_TIP_MAX_LAT_MASK_M,
        )
    } else {
        clamp(
            STICKY_TIP_BASE_LAT_JACKET_M + STICKY_TIP_VLAT_GAIN_JACKET * v,
            STICKY_TIP_BASE_LAT_JACKET_M,
            STICKY_TIP_MAX_LAT_JACKET_M,
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MatchState {
    pub seed: u64,
    pub rng_state: u64,
    pub weapon: Weapon,
    pub tick: u32,
    pub phase: MatchPhase,
    pub bout_config: BoutConfig,
    pub scores: [u8; 2],
    pub bout_clock_secs: f64,
    /// Active FIE sudden-death priority holder (`None` during regulation, `Some(0)` for P1, `Some(1)` for P2).
    pub priority_fencer: Option<u8>,
    /// Active FIE Foil Right-of-Way state machine (unused / neutral in Épée).
    pub foil_row: FoilRowState,
    pub params: FormParams,
    pub blade_params: BladeParams,
    pub balance_params: BalanceParams,
    pub fencers: [FencerState; 2],
    /// Elapsed time (seconds) inside the `200 ms` corps-à-corps grace window.
    pub corps_a_corps_timer: f64,
    /// True when body capsules overlapped during the current tick.
    pub in_corps_a_corps: bool,
    /// Valid-target scoring lamp state for UI (`[p1_lamp, p2_lamp]`, Red/Green).
    pub scoring_lights: [bool; 2],
    /// Off-target (white) lamp state for UI in Foil (`[p1_white, p2_white]`).
    pub off_target_lights: [bool; 2],
    /// Strongest collision/hit event emitted during the most recent `60 Hz` tick.
    pub tick_event: Option<SimEvent>,
    /// All distinct collision/hit/halt events from the `8` substeps of the most recent tick
    /// (UI/VFX telemetry only — excluded from `state_hash()` so prior replays stay bit-exact).
    pub tick_events: Vec<SimEvent>,
    /// Every 480 Hz Right-of-Way transition across the `8` substeps of the most recent tick
    /// (UI/referee callout telemetry only — excluded from `state_hash()`).
    pub row_events: Vec<RowTransitionEvent>,
    /// Most recent collision/hit/halt event across the match (for HUD inspection).
    pub last_contact_event: Option<SimEvent>,
    /// Per-fencer dominant hand Z-reflection sign (`[+1.0, +1.0]` = right/right; `-1.0` = left-handed).
    pub handedness: [f64; 2],
    /// Per-fencer Épée French grip toggle (`false` = Pistol grip, `true` = French grip; only active in Épée).
    pub french_grip: [bool; 2],
    /// Per-fencer zero-sum weighted 6-stat customization profiles.
    pub fencer_stats: [FencerStats; 2],
    /// Per-fencer physical height in meters (`[1.60, 2.05]`, default `1.80 m`).
    pub fencer_heights: [f64; 2],
    /// Optional per-fencer blade parameter overrides (e.g., distinct FIE firmness presets or resting arcs).
    pub fencer_blade_overrides: [Option<BladeParams>; 2],
    /// Recorded per-fencer FIE blade firmness preset (for replay serialization & weapon switching).
    pub fencer_firmness: [Option<BladeFirmness>; 2],
    /// Half-separation (meters) used when resuming en-garde after a no-score halt (Foil off-target
    /// or corps-à-corps). Defaults to `FIE_HALT_RESUME_HALF_SEP` (`1.75 m` -> `3.50 m` apart, FIE t.22.5);
    /// prior `FNC1` replays omit this field and load with `LEGACY_HALT_RESUME_HALF_SEP` (`1.15 m`).
    pub halt_resume_half_sep: f64,
    /// v7 biomechanical footwork momentum, balestra hop-lunge, and reprise toggle.
    /// Defaults to `true` for new `v7+` matches; legacy replays omitting this field load with `false`.
    pub momentum_enabled: bool,
    /// Close-quarters sword-arm binds & high-shoulder Prime (1) / Quinte (5) infighting retraction.
    /// Defaults to `true` for new matches; legacy replays omitting this field load with `false`.
    pub infighting_enabled: bool,
    /// Slewed infighting pose blends (~62.5 ms) preventing 1-frame arm flicker.
    /// Defaults to `true` for new matches; pre-smooth `v8.1` replays omitting this field load with `false`.
    pub infighting_smooth_enabled: bool,
    /// Feature flag for realistic en-garde & high-line (6/4/3) arm/blade posture (default `false`).
    pub en_garde_v2_enabled: bool,
    /// Feature flag for relaxed modern off-hand arm poses & organic shoulder rotations (default `false`).
    pub offhand_v2_enabled: bool,
    /// v9 persistent bout-scale leg stamina (tiny +1.5% halt breath, tuned burn/regen, steep <35%/<20% penalty).
    /// Defaults to `true` for new matches; pre-v9 replays omitting this field load with `false`.
    pub persistent_stamina: bool,
    /// Lateral leap toggle (`FootworkCmd::Leap`, 2 cm max lift, landing momentum + reversal CoM penalty).
    /// Defaults to `true` for new matches; prior replays omitting this field load with `false`.
    pub leaps_enabled: bool,
    /// Downward coaxial buckle default (`-Vec3::Y`) on straight scoring hits (preserving active flick bend).
    /// Defaults to `true` for new matches; prior replays omitting this field load with `false`.
    pub downward_buckle_enabled: bool,
    /// Elevated flèche stamina cost (`0.090`) and tuned leap cost (`0.025`) under persistent stamina.
    /// Defaults to `true` for new matches; prior replays omitting this field load with `false`.
    pub high_fleche_cost: bool,
    /// Sticky point-weapon tip anchoring on body touches (releases on coaxial pull-away or lateral slip;
    /// smaller lateral threshold on the harder mask than padded jacket).
    /// Defaults to `true` for new matches; prior replays omitting this field load with `false`.
    pub sticky_tip_enabled: bool,
    /// Footwork v2 toggle: flèche 200 ms forward-lean windup + post-flèche defensive/cooldown penalty,
    /// variable-commitment check-balestra, and forward-leap broken-time balestra hop chaining.
    /// Defaults to `true` for new matches; prior replays omitting this field load with `false`.
    pub footwork_v2_enabled: bool,
    /// Keep non-scoring physics & collision detection (body separation, blade-blade/guard,
    /// blade-body deflection, and sticky tip anchoring) active while fencers coast down after Halt.
    /// Defaults to `true` for new matches; prior replays omitting this field load with `false`.
    pub post_halt_physics_enabled: bool,
    /// Allow `FootworkCmd::Fleche` in Épée & Foil (`false` completely disables flèching; Sabre always bans it).
    /// Defaults to `true` for new matches and prior replays omitting this field.
    pub fleche_enabled: bool,
    /// FIE center en-garde front-foot behind `±2.0 m` line + simultaneous no-touch in-place reset
    /// (Foil-off-target style). Defaults to `true` for new matches; prior replays omitting this field load with `false`.
    pub fie_reset_rules_enabled: bool,
    /// Active sticky tip anchors for `[P1, P2]` (point weapons only).
    pub tip_anchors: [Option<TipAnchor>; 2],
}

/// FIE Article t.22.5 compliant halt-resume half-separation (`1.75 m` -> `3.50 m` center-to-center),
/// ensuring extended arms + 0.90 m blades in Point-in-Line (`~3.30 m` combined reach) cannot make contact.
pub const FIE_HALT_RESUME_HALF_SEP: f64 = 1.75;

/// Legacy halt-resume half-separation (`1.15 m` -> `2.30 m`) preserved for bit-exact playback of
/// prior `FNC1` replays recorded before the FIE t.22.5 fix.
pub const LEGACY_HALT_RESUME_HALF_SEP: f64 = 1.15;

impl MatchState {
    pub fn new(weapon: Weapon, seed: u64) -> Self {
        Self::with_params(
            weapon,
            seed,
            FormParams::default(),
            BladeParams::for_weapon(weapon),
            BalanceParams::default(),
            BoutConfig::default(),
        )
    }

    pub fn with_params(
        weapon: Weapon,
        seed: u64,
        params: FormParams,
        blade_params: BladeParams,
        balance_params: BalanceParams,
        bout_config: BoutConfig,
    ) -> Self {
        let rng_state = splitmix64(seed);
        let mut blade_params = blade_params;
        blade_params.segments = clamp_blade_segments(blade_params.segments);
        let mut f0 = FencerState::with_blade_segments(
            1.0,
            en_garde_center_root_x(1.0, DEFAULT_FENCER_HEIGHT_M, StanceDepth::Standard),
            blade_params.segments,
        );
        let mut f1 = FencerState::with_blade_segments(
            -1.0,
            en_garde_center_root_x(-1.0, DEFAULT_FENCER_HEIGHT_M, StanceDepth::Standard),
            blade_params.segments,
        );
        f0.high_fleche_cost = bout_config.high_fleche_cost;
        f1.high_fleche_cost = bout_config.high_fleche_cost;
        f0.fleche_enabled = bout_config.fleche_enabled;
        f1.fleche_enabled = bout_config.fleche_enabled;
        if weapon == Weapon::Sabre {
            f0.set_sabre_en_garde();
            f1.set_sabre_en_garde();
        } else if weapon == Weapon::Foil {
            f0.is_foil = true;
            f1.is_foil = true;
        }
        Self {
            seed,
            rng_state,
            weapon,
            tick: 0,
            phase: MatchPhase::Fence,
            bout_config,
            scores: [0, 0],
            bout_clock_secs: bout_config.bout_duration_secs,
            priority_fencer: None,
            foil_row: FoilRowState::default(),
            params,
            blade_params,
            balance_params,
            fencers: [f0, f1],
            corps_a_corps_timer: 0.0,
            in_corps_a_corps: false,
            scoring_lights: [false, false],
            off_target_lights: [false, false],
            tick_event: None,
            tick_events: Vec::new(),
            row_events: Vec::new(),
            last_contact_event: None,
            handedness: [1.0, 1.0],
            french_grip: [false, false],
            fencer_stats: [FencerStats::default(); 2],
            fencer_heights: [DEFAULT_FENCER_HEIGHT_M; 2],
            fencer_blade_overrides: [None, None],
            fencer_firmness: [None, None],
            halt_resume_half_sep: FIE_HALT_RESUME_HALF_SEP,
            momentum_enabled: true,
            infighting_enabled: true,
            infighting_smooth_enabled: true,
            en_garde_v2_enabled: false,
            offhand_v2_enabled: false,
            persistent_stamina: true,
            leaps_enabled: true,
            downward_buckle_enabled: true,
            high_fleche_cost: bout_config.high_fleche_cost,
            sticky_tip_enabled: true,
            footwork_v2_enabled: true,
            post_halt_physics_enabled: true,
            fleche_enabled: bout_config.fleche_enabled,
            fie_reset_rules_enabled: true,
            tip_anchors: [None, None],
        }
    }

    /// Enables or disables FIE front-foot-behind-en-garde-line starting positions and
    /// Foil-off-target-style in-place resets after simultaneous no-touch halts.
    pub fn set_fie_reset_rules_enabled(&mut self, enabled: bool) {
        if self.fie_reset_rules_enabled == enabled {
            return;
        }
        self.fie_reset_rules_enabled = enabled;
        if self.tick == 0 {
            for i in 0..2 {
                let facing = if i == 0 { 1.0 } else { -1.0 };
                let target_x = if enabled {
                    en_garde_center_root_x(facing, self.fencer_heights[i], self.fencers[i].stance)
                } else {
                    -facing * EN_GARDE_X
                };
                let dx = target_x - self.fencers[i].root_x;
                if dx.abs() > 1e-12 {
                    self.fencers[i].root_x = target_x;
                    self.fencers[i].front_foot_x += dx;
                    self.fencers[i].rear_foot_x += dx;
                    self.fencers[i].solve_skeleton();
                    self.fencers[i].prev_pose = self.fencers[i].pose;
                }
            }
        }
    }

    /// Enables or disables close-quarters sword-arm binds and high-shoulder Prime/Quinte infighting.
    pub fn set_infighting_enabled(&mut self, enabled: bool) {
        self.infighting_enabled = enabled;
        for f in &mut self.fencers {
            f.infighting_enabled = enabled;
        }
    }

    /// Enables or disables slewed infighting pose blends (`false` preserves bit-exact pre-smooth `v8.1` replays).
    pub fn set_infighting_smooth_enabled(&mut self, enabled: bool) {
        self.infighting_smooth_enabled = enabled;
        for f in &mut self.fencers {
            f.infighting_smooth_enabled = enabled;
            if !enabled {
                f.prime_infight_blend = 0.0;
                f.quinte_infight_blend = 0.0;
                f.duck_septime_blend = 0.0;
            }
        }
    }

    /// Enables or disables realistic v2 en-garde & high-line (6/4/3) arm/blade posture.
    pub fn set_en_garde_v2_enabled(&mut self, enabled: bool) {
        self.en_garde_v2_enabled = enabled;
        let is_sabre = self.weapon == Weapon::Sabre;
        let is_foil = self.weapon == Weapon::Foil;
        for f in &mut self.fencers {
            f.en_garde_v2_enabled = enabled;
            f.is_foil = is_foil;
            f.is_sabre = is_sabre;
            if enabled {
                f.apply_en_garde_v2_pose(is_sabre);
            }
        }
    }

    /// Enables or disables relaxed modern v2 off-hand arm poses & movement-coupled shoulder rotations.
    pub fn set_offhand_v2_enabled(&mut self, enabled: bool) {
        self.offhand_v2_enabled = enabled;
        let is_sabre = self.weapon == Weapon::Sabre;
        let is_foil = self.weapon == Weapon::Foil;
        for f in &mut self.fencers {
            f.offhand_v2_enabled = enabled;
            f.is_foil = is_foil;
            f.is_sabre = is_sabre;
            f.solve_skeleton();
            f.prev_pose = f.pose;
        }
    }

    /// Enables or disables v9 persistent bout-scale leg stamina (`false` preserves bit-exact pre-v9 replays).
    pub fn set_persistent_stamina(&mut self, enabled: bool) {
        self.persistent_stamina = enabled;
        for f in &mut self.fencers {
            f.persistent_stamina = enabled;
        }
    }

    /// Enables or disables lateral leaps (`false` preserves bit-exact prior replays).
    pub fn set_leaps_enabled(&mut self, enabled: bool) {
        self.leaps_enabled = enabled;
        for f in &mut self.fencers {
            f.leaps_enabled = enabled;
        }
    }

    /// Enables or disables downward coaxial buckle default on straight hits (`false` preserves prior replays).
    pub fn set_downward_buckle_enabled(&mut self, enabled: bool) {
        self.downward_buckle_enabled = enabled;
    }

    /// Enables or disables elevated flèche stamina cost (`0.090`) and tuned leap cost (`0.025`) under persistent stamina.
    pub fn set_high_fleche_cost(&mut self, enabled: bool) {
        self.high_fleche_cost = enabled;
        self.bout_config.high_fleche_cost = enabled;
        for f in &mut self.fencers {
            f.high_fleche_cost = enabled;
        }
    }

    /// Enables or disables sticky point-weapon tip anchoring (`false` preserves bit-exact prior replays).
    pub fn set_sticky_tip_enabled(&mut self, enabled: bool) {
        self.sticky_tip_enabled = enabled;
        if !enabled {
            self.tip_anchors = [None, None];
        }
    }

    /// Enables or disables footwork v2 (`false` preserves bit-exact prior replays).
    pub fn set_footwork_v2_enabled(&mut self, enabled: bool) {
        self.footwork_v2_enabled = enabled;
        for f in &mut self.fencers {
            f.footwork_v2_enabled = enabled;
            if !enabled {
                f.fleche_recovery_timer = 0.0;
                f.balestra_hop_window = 0.0;
            }
        }
    }

    /// Enables or disables post-halt coast-down physics & collision detection (`false` preserves bit-exact prior replays).
    pub fn set_post_halt_physics_enabled(&mut self, enabled: bool) {
        self.post_halt_physics_enabled = enabled;
    }

    /// Enables or disables flèching (`false` completely blocks `FootworkCmd::Fleche` in all weapons).
    pub fn set_fleche_enabled(&mut self, enabled: bool) {
        self.fleche_enabled = enabled;
        self.bout_config.fleche_enabled = enabled;
        for f in &mut self.fencers {
            f.fleche_enabled = enabled;
        }
    }

    /// Enables or disables v7 footwork momentum, balestra hop-lunges, and reprise chains.
    /// Disabling resets both fencers' `footwork_momentum` to `0.0` for bit-exact v1-v6 replay playback.
    pub fn set_momentum_enabled(&mut self, enabled: bool) {
        self.momentum_enabled = enabled;
        for f in &mut self.fencers {
            f.momentum_enabled = enabled;
            if !enabled {
                f.footwork_momentum = 0.0;
            }
        }
    }

    /// Sets fencer `idx` (`0` = P1, `1` = P2) to left-handed (`true`, Z-reflected) or right-handed (`false`).
    pub fn set_handedness(&mut self, idx: usize, left_handed: bool) {
        if idx < 2 {
            let h = if left_handed { -1.0 } else { 1.0 };
            self.handedness[idx] = h;
            self.fencers[idx].set_handedness(left_handed);
        }
    }

    /// Sets fencer `idx` (`0` = P1, `1` = P2) to French grip (`true`) or Pistol grip (`false`) for Épée.
    pub fn set_french_grip(&mut self, idx: usize, enabled: bool) {
        if idx < 2 {
            self.french_grip[idx] = enabled;
            self.fencers[idx].set_french_grip(enabled && self.weapon == Weapon::Epee);
        }
    }

    /// Returns the effective `BladeParams` for fencer `idx` (per-fencer override if set, else shared `blade_params`).
    #[inline]
    pub fn effective_blade_params(&self, idx: usize) -> &BladeParams {
        if idx < 2 {
            if let Some(ref bp) = self.fencer_blade_overrides[idx] {
                return bp;
            }
        }
        &self.blade_params
    }

    /// Applies an FIE-legal blade firmness preset for fencer `idx` (`0` = P1, `1` = P2).
    pub fn set_fencer_blade_firmness(&mut self, idx: usize, firmness: BladeFirmness) {
        if idx < 2 {
            let mut bp = *self.effective_blade_params(idx);
            bp.apply_firmness(self.weapon, firmness);
            self.fencer_blade_overrides[idx] = Some(bp);
            self.fencer_firmness[idx] = Some(firmness);
        }
    }

    /// Sets the FIE resting blade arc (`cm`) for fencer `idx` (`0..1` Épée/Foil, `-1..+1` Sabre).
    pub fn set_fencer_rest_arc(&mut self, idx: usize, rest_arc_cm: f64) {
        if idx < 2 && rest_arc_cm.is_finite() {
            let mut bp = *self.effective_blade_params(idx);
            let min_arc = if self.weapon == Weapon::Sabre {
                -MAX_FIE_REST_ARC_CM
            } else {
                0.0
            };
            bp.rest_arc_cm = clamp(rest_arc_cm, min_arc, MAX_FIE_REST_ARC_CM);
            self.fencer_blade_overrides[idx] = Some(bp);
        }
    }

    /// Sets and zero-sum-normalizes the 6-stat build for fencer `idx` (`0` = P1, `1` = P2).
    pub fn set_fencer_stats(&mut self, idx: usize, raw: [f64; 6]) -> FencerStats {
        let norm = FencerStats::normalized(raw);
        if idx < 2 {
            self.fencer_stats[idx] = norm;
            self.fencers[idx].stats = norm;
        }
        norm
    }

    /// Sets physical fencer height in meters (`[1.60, 2.05]`, default `1.80 m`) for fencer `idx`.
    pub fn set_fencer_height(&mut self, idx: usize, height_m: f64) -> f64 {
        if idx < 2 {
            let facing = if idx == 0 { 1.0 } else { -1.0 };
            let old_center_x = if self.fie_reset_rules_enabled {
                en_garde_center_root_x(facing, self.fencer_heights[idx], self.fencers[idx].stance)
            } else {
                -facing * EN_GARDE_X
            };
            let at_center_start =
                self.tick == 0 && (self.fencers[idx].root_x - old_center_x).abs() < 0.02;
            let clamped = self.fencers[idx].set_height_m(height_m);
            self.fencer_heights[idx] = clamped;
            if self.fie_reset_rules_enabled && at_center_start {
                let new_x = en_garde_center_root_x(facing, clamped, self.fencers[idx].stance);
                let dx = new_x - self.fencers[idx].root_x;
                if dx.abs() > 1e-12 {
                    self.fencers[idx].root_x = new_x;
                    self.fencers[idx].front_foot_x += dx;
                    self.fencers[idx].rear_foot_x += dx;
                    self.fencers[idx].solve_skeleton();
                    self.fencers[idx].prev_pose = self.fencers[idx].pose;
                }
            }
            clamped
        } else {
            DEFAULT_FENCER_HEIGHT_M
        }
    }

    pub fn reset(&mut self, seed: u64) {
        let weapon = self.weapon;
        let params = self.params;
        let blade_params = self.blade_params;
        let balance_params = self.balance_params;
        let bout_config = self.bout_config;
        let handedness = self.handedness;
        let french_grip = self.french_grip;
        let fencer_stats = self.fencer_stats;
        let fencer_heights = self.fencer_heights;
        let fencer_blade_overrides = self.fencer_blade_overrides;
        let fencer_firmness = self.fencer_firmness;
        let halt_resume_half_sep = self.halt_resume_half_sep;
        let momentum_enabled = self.momentum_enabled;
        let infighting_enabled = self.infighting_enabled;
        let infighting_smooth_enabled = self.infighting_smooth_enabled;
        let en_garde_v2_enabled = self.en_garde_v2_enabled;
        let offhand_v2_enabled = self.offhand_v2_enabled;
        let persistent_stamina = self.persistent_stamina;
        let leaps_enabled = self.leaps_enabled;
        let downward_buckle_enabled = self.downward_buckle_enabled;
        let high_fleche_cost = self.high_fleche_cost;
        let sticky_tip_enabled = self.sticky_tip_enabled;
        let footwork_v2_enabled = self.footwork_v2_enabled;
        let post_halt_physics_enabled = self.post_halt_physics_enabled;
        let fleche_enabled = self.fleche_enabled;
        let fie_reset_rules_enabled = self.fie_reset_rules_enabled;
        *self = Self::with_params(
            weapon,
            seed,
            params,
            blade_params,
            balance_params,
            bout_config,
        );
        self.fencer_blade_overrides = fencer_blade_overrides;
        self.fencer_firmness = fencer_firmness;
        self.halt_resume_half_sep = halt_resume_half_sep;
        self.set_momentum_enabled(momentum_enabled);
        self.set_infighting_enabled(infighting_enabled);
        self.set_infighting_smooth_enabled(infighting_smooth_enabled);
        self.set_en_garde_v2_enabled(en_garde_v2_enabled);
        self.set_offhand_v2_enabled(offhand_v2_enabled);
        self.set_persistent_stamina(persistent_stamina);
        self.set_leaps_enabled(leaps_enabled);
        self.set_downward_buckle_enabled(downward_buckle_enabled);
        self.set_high_fleche_cost(high_fleche_cost);
        self.set_sticky_tip_enabled(sticky_tip_enabled);
        self.set_footwork_v2_enabled(footwork_v2_enabled);
        self.set_post_halt_physics_enabled(post_halt_physics_enabled);
        self.set_fleche_enabled(fleche_enabled);
        self.set_fie_reset_rules_enabled(fie_reset_rules_enabled);
        for i in 0..2 {
            if handedness[i] < 0.0 {
                self.set_handedness(i, true);
            }
            if french_grip[i] {
                self.set_french_grip(i, true);
            }
            if !fencer_stats[i].is_default() {
                self.fencer_stats[i] = fencer_stats[i];
                self.fencers[i].stats = fencer_stats[i];
            }
            if (fencer_heights[i] - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
                self.set_fencer_height(i, fencer_heights[i]);
            }
        }
    }

    /// Creates a default-parameter match whose fencers hold `blade_segments`-segment blades.
    pub fn with_blade_segments(weapon: Weapon, seed: u64, blade_segments: usize) -> Self {
        let blade_params = BladeParams {
            segments: blade_segments,
            ..BladeParams::for_weapon(weapon)
        };
        Self::with_params(
            weapon,
            seed,
            FormParams::default(),
            blade_params,
            BalanceParams::default(),
            BoutConfig::default(),
        )
    }

    /// Switches the active weapon ruleset, updates wrist range-of-motion defaults to match
    /// (`Sabre > Foil > Epee`), and restarts the match from tick 0 with the current seed.
    pub fn set_weapon(&mut self, weapon: Weapon) {
        self.weapon = weapon;
        self.blade_params.apply_weapon_rom(weapon);
        for i in 0..2 {
            if let Some(ref mut bp) = self.fencer_blade_overrides[i] {
                bp.apply_weapon_rom(weapon);
                if let Some(f) = self.fencer_firmness[i] {
                    bp.apply_firmness(weapon, f);
                }
            }
        }
        let seed = self.seed;
        self.reset(seed);
    }

    /// Configured number of elastic blade segments for both fencers.
    #[inline]
    pub fn blade_segments(&self) -> usize {
        self.blade_params.segments
    }

    /// Changes the blade segment count (clamped to `1..=MAX_BLADE_SEGMENTS`) and restarts the
    /// match from tick 0 with the same seed, since the blade state layout changes.
    pub fn set_blade_segments(&mut self, segments: usize) {
        self.blade_params.segments = clamp_blade_segments(segments);
        let seed = self.seed;
        self.reset(seed);
    }

    /// Repositions a fencer cleanly at `x` in en-garde (used by Sandbox target setup).
    pub fn place_fencer(&mut self, idx: usize, x: f64) {
        if idx < 2 {
            let facing = if idx == 0 { 1.0 } else { -1.0 };
            self.fencers[idx] = FencerState::with_blade_segments(facing, x, self.blade_segments());
            if self.handedness[idx] < 0.0 {
                self.fencers[idx].set_handedness(true);
            }
            if self.french_grip[idx] && self.weapon == Weapon::Epee {
                self.fencers[idx].set_french_grip(true);
            }
            self.fencers[idx].stats = self.fencer_stats[idx];
            self.fencers[idx].momentum_enabled = self.momentum_enabled;
            self.fencers[idx].infighting_enabled = self.infighting_enabled;
            self.fencers[idx].infighting_smooth_enabled = self.infighting_smooth_enabled;
            self.fencers[idx].en_garde_v2_enabled = self.en_garde_v2_enabled;
            self.fencers[idx].offhand_v2_enabled = self.offhand_v2_enabled;
            self.fencers[idx].is_foil = self.weapon == Weapon::Foil;
            self.fencers[idx].is_sabre = self.weapon == Weapon::Sabre;
            if self.en_garde_v2_enabled {
                self.fencers[idx].apply_en_garde_v2_pose(self.weapon == Weapon::Sabre);
            } else if self.offhand_v2_enabled {
                self.fencers[idx].solve_skeleton();
                self.fencers[idx].prev_pose = self.fencers[idx].pose;
            }
            self.fencers[idx].persistent_stamina = self.persistent_stamina;
            self.fencers[idx].leaps_enabled = self.leaps_enabled;
            self.fencers[idx].high_fleche_cost = self.high_fleche_cost;
            self.fencers[idx].fleche_enabled = self.fleche_enabled;
            self.fencers[idx].footwork_v2_enabled = self.footwork_v2_enabled;
            if (self.fencer_heights[idx] - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
                self.fencers[idx].set_height_m(self.fencer_heights[idx]);
            }
            self.corps_a_corps_timer = 0.0;
            self.in_corps_a_corps = false;
            self.scoring_lights = [false, false];
            self.off_target_lights = [false, false];
            self.tip_anchors = [None, None];
            self.foil_row.reset();
            self.phase = MatchPhase::Fence;
        }
    }

    /// Resets both fencers to en-garde centered around `mid_x`, clamped safely inside piste bounds
    /// so both fencers always start with both feet on the piste (preserving pre-action stance and
    /// recovering leg stamina by `stamina_recovery`, capped at `1.0`).
    pub fn reset_en_garde_at_with_stamina(&mut self, mid_x: f64, stamina_recovery: f64) {
        let prev_stances = [self.fencers[0].stance, self.fencers[1].stance];
        let prev_stamina = [self.fencers[0].leg_stamina, self.fencers[1].leg_stamina];
        let half_sep = self.halt_resume_half_sep;
        let rear_foot_margin = EN_GARDE_REAR_OFFSET.abs() + 0.18;
        let safe_mid = clamp(
            mid_x,
            -PISTE_HALF_LENGTH + half_sep + rear_foot_margin,
            PISTE_HALF_LENGTH - half_sep - rear_foot_margin,
        );
        let n = self.blade_segments();
        self.fencers[0] = FencerState::with_blade_segments(1.0, safe_mid - half_sep, n);
        self.fencers[1] = FencerState::with_blade_segments(-1.0, safe_mid + half_sep, n);
        if self.weapon == Weapon::Sabre {
            self.fencers[0].set_sabre_en_garde();
            self.fencers[1].set_sabre_en_garde();
        }
        for i in 0..2 {
            if self.handedness[i] < 0.0 {
                self.fencers[i].set_handedness(true);
            }
            if self.french_grip[i] && self.weapon == Weapon::Epee {
                self.fencers[i].set_french_grip(true);
            }
            self.fencers[i].stats = self.fencer_stats[i];
            self.fencers[i].momentum_enabled = self.momentum_enabled;
            self.fencers[i].infighting_enabled = self.infighting_enabled;
            self.fencers[i].infighting_smooth_enabled = self.infighting_smooth_enabled;
            self.fencers[i].en_garde_v2_enabled = self.en_garde_v2_enabled;
            self.fencers[i].offhand_v2_enabled = self.offhand_v2_enabled;
            self.fencers[i].is_foil = self.weapon == Weapon::Foil;
            self.fencers[i].is_sabre = self.weapon == Weapon::Sabre;
            if self.en_garde_v2_enabled {
                self.fencers[i].apply_en_garde_v2_pose(self.weapon == Weapon::Sabre);
            } else if self.offhand_v2_enabled {
                self.fencers[i].solve_skeleton();
                self.fencers[i].prev_pose = self.fencers[i].pose;
            }
            self.fencers[i].persistent_stamina = self.persistent_stamina;
            self.fencers[i].leaps_enabled = self.leaps_enabled;
            self.fencers[i].high_fleche_cost = self.high_fleche_cost;
            self.fencers[i].fleche_enabled = self.fleche_enabled;
            self.fencers[i].footwork_v2_enabled = self.footwork_v2_enabled;
            if (self.fencer_heights[i] - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
                self.fencers[i].set_height_m(self.fencer_heights[i]);
            }
            self.fencers[i].set_pre_action_stance(prev_stances[i]);
            let eff_recovery = if self.persistent_stamina {
                let regen_mult = self.fencers[i].stats.stamina_regen_mult()
                    * crate::math::pow_det(self.fencers[i].height_scale(), -0.45);
                0.015 * regen_mult
            } else {
                stamina_recovery
            };
            self.fencers[i].leg_stamina = (prev_stamina[i] + eff_recovery).min(1.0);
            self.fencers[i].stance_cooldown = 0.0;
        }
        self.corps_a_corps_timer = 0.0;
        self.in_corps_a_corps = false;
        self.scoring_lights = [false, false];
        self.off_target_lights = [false, false];
        self.tip_anchors = [None, None];
        self.foil_row.reset();
        self.phase = MatchPhase::Fence;
    }

    /// Resets both fencers to en-garde centered around `mid_x` with 10% leg stamina recovery between halts.
    pub fn reset_en_garde_at(&mut self, mid_x: f64) {
        self.reset_en_garde_at_with_stamina(mid_x, 0.10);
    }

    /// Resets both fencers to regulation center en-garde lines (`±2.0 m`) with 10% leg stamina
    /// recovery between halts while preserving pre-action stance depth.
    pub fn reset_en_garde_center(&mut self) {
        let prev_stances = [self.fencers[0].stance, self.fencers[1].stance];
        let prev_stamina = [self.fencers[0].leg_stamina, self.fencers[1].leg_stamina];
        let n = self.blade_segments();
        let x0 = if self.fie_reset_rules_enabled {
            en_garde_center_root_x(1.0, self.fencer_heights[0], prev_stances[0])
        } else {
            -EN_GARDE_X
        };
        let x1 = if self.fie_reset_rules_enabled {
            en_garde_center_root_x(-1.0, self.fencer_heights[1], prev_stances[1])
        } else {
            EN_GARDE_X
        };
        self.fencers[0] = FencerState::with_blade_segments(1.0, x0, n);
        self.fencers[1] = FencerState::with_blade_segments(-1.0, x1, n);
        if self.weapon == Weapon::Sabre {
            self.fencers[0].set_sabre_en_garde();
            self.fencers[1].set_sabre_en_garde();
        }
        for i in 0..2 {
            if self.handedness[i] < 0.0 {
                self.fencers[i].set_handedness(true);
            }
            if self.french_grip[i] && self.weapon == Weapon::Epee {
                self.fencers[i].set_french_grip(true);
            }
            self.fencers[i].stats = self.fencer_stats[i];
            self.fencers[i].momentum_enabled = self.momentum_enabled;
            self.fencers[i].infighting_enabled = self.infighting_enabled;
            self.fencers[i].infighting_smooth_enabled = self.infighting_smooth_enabled;
            self.fencers[i].en_garde_v2_enabled = self.en_garde_v2_enabled;
            self.fencers[i].offhand_v2_enabled = self.offhand_v2_enabled;
            self.fencers[i].is_foil = self.weapon == Weapon::Foil;
            self.fencers[i].is_sabre = self.weapon == Weapon::Sabre;
            if self.en_garde_v2_enabled {
                self.fencers[i].apply_en_garde_v2_pose(self.weapon == Weapon::Sabre);
            } else if self.offhand_v2_enabled {
                self.fencers[i].solve_skeleton();
                self.fencers[i].prev_pose = self.fencers[i].pose;
            }
            self.fencers[i].persistent_stamina = self.persistent_stamina;
            self.fencers[i].leaps_enabled = self.leaps_enabled;
            self.fencers[i].high_fleche_cost = self.high_fleche_cost;
            self.fencers[i].fleche_enabled = self.fleche_enabled;
            self.fencers[i].footwork_v2_enabled = self.footwork_v2_enabled;
            if (self.fencer_heights[i] - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
                self.fencers[i].set_height_m(self.fencer_heights[i]);
            }
            self.fencers[i].set_pre_action_stance(prev_stances[i]);
            let eff_recovery = if self.persistent_stamina {
                let regen_mult = self.fencers[i].stats.stamina_regen_mult()
                    * crate::math::pow_det(self.fencers[i].height_scale(), -0.45);
                0.015 * regen_mult
            } else {
                0.10
            };
            self.fencers[i].leg_stamina = (prev_stamina[i] + eff_recovery).min(1.0);
            self.fencers[i].stance_cooldown = 0.0;
        }
        self.corps_a_corps_timer = 0.0;
        self.in_corps_a_corps = false;
        self.scoring_lights = [false, false];
        self.off_target_lights = [false, false];
        self.tip_anchors = [None, None];
        self.foil_row.reset();
        self.phase = MatchPhase::Fence;
    }

    /// Instant micro-episode reset placing P1 at `-distance_m/2` and P2 at `+distance_m/2`
    /// with full stamina and clean `Fence` phase (for high-throughput Stage 1 RL training).
    pub fn reset_at_distance(&mut self, distance_m: f64) {
        let half = (distance_m.clamp(0.55, 11.0)) * 0.5;
        let n = self.blade_segments();
        self.fencers[0] = FencerState::with_blade_segments(1.0, -half, n);
        self.fencers[1] = FencerState::with_blade_segments(-1.0, half, n);
        if self.weapon == Weapon::Sabre {
            self.fencers[0].set_sabre_en_garde();
            self.fencers[1].set_sabre_en_garde();
        }
        for i in 0..2 {
            if self.handedness[i] < 0.0 {
                self.fencers[i].set_handedness(true);
            }
            if self.french_grip[i] && self.weapon == Weapon::Epee {
                self.fencers[i].set_french_grip(true);
            }
            self.fencers[i].stats = self.fencer_stats[i];
            self.fencers[i].momentum_enabled = self.momentum_enabled;
            self.fencers[i].infighting_enabled = self.infighting_enabled;
            self.fencers[i].infighting_smooth_enabled = self.infighting_smooth_enabled;
            self.fencers[i].en_garde_v2_enabled = self.en_garde_v2_enabled;
            self.fencers[i].offhand_v2_enabled = self.offhand_v2_enabled;
            self.fencers[i].is_foil = self.weapon == Weapon::Foil;
            self.fencers[i].is_sabre = self.weapon == Weapon::Sabre;
            if self.en_garde_v2_enabled {
                self.fencers[i].apply_en_garde_v2_pose(self.weapon == Weapon::Sabre);
            } else if self.offhand_v2_enabled {
                self.fencers[i].solve_skeleton();
                self.fencers[i].prev_pose = self.fencers[i].pose;
            }
            self.fencers[i].persistent_stamina = self.persistent_stamina;
            self.fencers[i].leaps_enabled = self.leaps_enabled;
            self.fencers[i].high_fleche_cost = self.high_fleche_cost;
            self.fencers[i].fleche_enabled = self.fleche_enabled;
            self.fencers[i].footwork_v2_enabled = self.footwork_v2_enabled;
            if (self.fencer_heights[i] - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
                self.fencers[i].set_height_m(self.fencer_heights[i]);
            }
            self.fencers[i].leg_stamina = 1.0;
            self.fencers[i].stance_cooldown = 0.0;
        }
        self.corps_a_corps_timer = 0.0;
        self.in_corps_a_corps = false;
        self.scoring_lights = [false, false];
        self.off_target_lights = [false, false];
        self.tip_anchors = [None, None];
        self.scores = [0, 0];
        self.bout_clock_secs = self.bout_config.bout_duration_secs;
        self.foil_row.reset();
        self.phase = MatchPhase::Fence;
    }

    /// Weapon-aware human-readable match phase label for HUDs and rendered overlays.
    pub fn phase_label(&self) -> &'static str {
        match (self.phase, self.priority_fencer) {
            (MatchPhase::Fence, Some(0)) => "PRIORITY (P1)",
            (MatchPhase::Fence, Some(1)) => "PRIORITY (P2)",
            (MatchPhase::Lockout { .. }, _) if self.weapon == Weapon::Foil => "LOCKOUT (300ms)",
            (MatchPhase::Lockout { .. }, _) if self.weapon == Weapon::Sabre => "LOCKOUT (170ms)",
            (
                MatchPhase::TouchScored {
                    p1_scored: false,
                    p2_scored: false,
                    ..
                },
                Some(0),
            ) if !self.off_target_lights[0]
                && !self.off_target_lights[1]
                && !self.scoring_lights[0]
                && !self.scoring_lights[1] =>
            {
                "PRIORITY (P1) — EN GARDE"
            }
            (
                MatchPhase::TouchScored {
                    p1_scored: false,
                    p2_scored: false,
                    ..
                },
                Some(1),
            ) if !self.off_target_lights[0]
                && !self.off_target_lights[1]
                && !self.scoring_lights[0]
                && !self.scoring_lights[1] =>
            {
                "PRIORITY (P2) — EN GARDE"
            }
            (
                MatchPhase::TouchScored {
                    p1_scored: false,
                    p2_scored: false,
                    ..
                },
                _,
            ) if matches!(self.weapon, Weapon::Foil | Weapon::Sabre) => match (
                self.off_target_lights[0],
                self.off_target_lights[1],
                self.scoring_lights[0],
                self.scoring_lights[1],
            ) {
                (true, true, _, _) => "OFF-TARGET (BOTH)",
                (true, false, _, _) => "OFF-TARGET (P1)",
                (false, true, _, _) => "OFF-TARGET (P2)",
                (false, false, true, true) => "SIMULTANEOUS — NO TOUCH",
                _ => "HALT — NO TOUCH",
            },
            _ => self.phase.label(),
        }
    }

    /// Returns the winning fencer index (`Some(0)` for P1, `Some(1)` for P2) once `MatchOver`.
    pub fn winner(&self) -> Option<u8> {
        match self.phase {
            MatchPhase::MatchOver { winner } => winner,
            _ => None,
        }
    }

    /// Assigns random deterministic FIE priority to P1 or P2 and resets the clock to the 1-minute overtime.
    fn assign_priority_holder(&mut self) -> u8 {
        let coin = splitmix64(self.rng_state ^ 0x5052_494F_5249_5459 ^ (self.tick as u64));
        let holder = (coin & 1) as u8;
        self.priority_fencer = Some(holder);
        self.bout_clock_secs = self.bout_config.priority_duration_secs;
        holder
    }

    fn award_touch(&mut self, p1_scored: bool, p2_scored: bool) {
        self.award_touch_with_lamps(
            p1_scored,
            p2_scored,
            [p1_scored, p2_scored],
            [false, false],
        );
    }

    fn award_touch_with_lamps(
        &mut self,
        p1_scored: bool,
        p2_scored: bool,
        valid_lights: [bool; 2],
        off_target_lights: [bool; 2],
    ) {
        self.scoring_lights = valid_lights;
        self.off_target_lights = off_target_lights;
        self.corps_a_corps_timer = 0.0;
        self.in_corps_a_corps = false;

        // Sudden-death Priority Minute: a single touch increments score and wins immediately;
        // a double touch does NOT increment scores (real FIE rule) and continues overtime.
        if self.priority_fencer.is_some() {
            if p1_scored && !p2_scored {
                self.scores[0] = self.scores[0].saturating_add(1);
                self.phase = MatchPhase::MatchOver { winner: Some(0) };
            } else if p2_scored && !p1_scored {
                self.scores[1] = self.scores[1].saturating_add(1);
                self.phase = MatchPhase::MatchOver { winner: Some(1) };
            } else {
                self.phase = MatchPhase::TouchScored {
                    remaining_ticks: TOUCH_SCORED_PAUSE_TICKS,
                    p1_scored,
                    p2_scored,
                };
            }
            return;
        }

        let limit = self.bout_config.score_limit;
        // Real FIE Épée rule: a double touch when both fencers are at (score_limit - 1)
        // does not count; both lamps light, scores stay tied, and fencing continues.
        if p1_scored
            && p2_scored
            && limit > 0
            && self.scores[0] == limit - 1
            && self.scores[1] == limit - 1
        {
            self.phase = MatchPhase::TouchScored {
                remaining_ticks: TOUCH_SCORED_PAUSE_TICKS,
                p1_scored,
                p2_scored,
            };
            return;
        }

        if p1_scored {
            self.scores[0] = self.scores[0].saturating_add(1);
        }
        if p2_scored {
            self.scores[1] = self.scores[1].saturating_add(1);
        }

        if limit > 0 && (self.scores[0] >= limit || self.scores[1] >= limit) {
            if self.scores[0] > self.scores[1] {
                self.phase = MatchPhase::MatchOver { winner: Some(0) };
            } else if self.scores[1] > self.scores[0] {
                self.phase = MatchPhase::MatchOver { winner: Some(1) };
            } else if self.bout_config.priority_duration_secs > 0.0 {
                self.assign_priority_holder();
                self.phase = MatchPhase::TouchScored {
                    remaining_ticks: TOUCH_SCORED_PAUSE_TICKS,
                    p1_scored,
                    p2_scored,
                };
            } else {
                self.phase = MatchPhase::MatchOver { winner: None };
            }
        } else {
            self.phase = MatchPhase::TouchScored {
                remaining_ticks: TOUCH_SCORED_PAUSE_TICKS,
                p1_scored,
                p2_scored,
            };
        }
    }

    /// Steps non-scoring fencer coast-down physics and full collision detection (body separation,
    /// blade-blade & guard CCD, sticky tip anchoring, blade-body deflection, and self-forearm)
    /// during post-halt pause ticks (`TouchScored` / `HaltCorpsACorps`) while preserving leg stamina.
    fn step_post_halt_physics(&mut self, p1_input: InputState, p2_input: InputState) {
        let saved_stamina = [self.fencers[0].leg_stamina, self.fencers[1].leg_stamina];
        let coast0 = InputState {
            footwork: FootworkCmd::Idle,
            arm: crate::input::ArmCmd::Neutral,
            line: p1_input.line,
            wrist_pitch: p1_input.wrist_pitch,
            wrist_yaw: p1_input.wrist_yaw,
            stance: p1_input.stance,
        };
        let coast1 = InputState {
            footwork: FootworkCmd::Idle,
            arm: crate::input::ArmCmd::Neutral,
            line: p2_input.line,
            wrist_pitch: p2_input.wrist_pitch,
            wrist_yaw: p2_input.wrist_yaw,
            stance: p2_input.stance,
        };

        let is_sabre = self.weapon == Weapon::Sabre;
        let sticky_point_weapon = self.sticky_tip_enabled && !is_sabre;
        let guard_radius = if self.weapon == Weapon::Epee {
            EPEE_GUARD_RIM_RADIUS
        } else {
            GUARD_RADIUS
        };
        let guard_depth = if is_sabre { 0.0 } else { BELL_GUARD_DEPTH };
        let buckle_normal = if self.downward_buckle_enabled {
            -Vec3::Y
        } else {
            Vec3::Y
        };
        let infighting_enabled = self.infighting_enabled;

        for sub in 0..PHYSICS_SUBSTEPS {
            let salt0 = splitmix64(self.rng_state ^ ((self.tick as u64) << 8) ^ (sub as u64));
            let salt1 = splitmix64(salt0 ^ 0x55AA_55AA_55AA_55AA);
            let bp0 = *self.effective_blade_params(0);
            let bp1 = *self.effective_blade_params(1);
            self.fencers[0].step_for_weapon(
                coast0,
                &self.params,
                &bp0,
                &self.balance_params,
                salt0,
                SUBSTEP_DT,
                is_sabre,
            );
            self.fencers[1].step_for_weapon(
                coast1,
                &self.params,
                &bp1,
                &self.balance_params,
                salt1,
                SUBSTEP_DT,
                is_sabre,
            );

            // 1. Soft body capsule separation (corps-à-corps)
            {
                let (left, right) = self.fencers.split_at_mut(1);
                let f0 = &mut left[0];
                let f1 = &mut right[0];
                resolve_body_collision(f0, f1);

                // 2. Swept-capsule blade-on-blade & bell-guard CCD
                if resolve_blade_collisions_with_guard(
                    self.tick,
                    SUBSTEP_DT,
                    f0.facing,
                    f0.pose.sword_wrist,
                    f0.parry_mult,
                    &mut f0.blade,
                    f1.facing,
                    f1.pose.sword_wrist,
                    f1.parry_mult,
                    &mut f1.blade,
                    guard_radius,
                    guard_depth,
                )
                .is_some()
                {
                    f0.pose.blade_tip = f0.blade.tip();
                    f1.pose.blade_tip = f1.blade.tip();
                }

                if is_sabre {
                    resolve_sabre_finger_guard_collisions(self.tick, SUBSTEP_DT, f0, f1);
                }
            }

            // 3. Maintain active sticky point-weapon tip anchors (release on coaxial pull-away or lateral shear)
            if sticky_point_weapon {
                for attacker_idx in 0..2 {
                    if let Some(anchor) = self.tip_anchors[attacker_idx] {
                        let def_idx = 1 - attacker_idx;
                        let def_caps = fencer_body_capsules(
                            &self.fencers[def_idx].prev_pose,
                            &self.fencers[def_idx].pose,
                        );
                        let cap = def_caps[anchor.cap_idx.min(def_caps.len() - 1)];
                        let center_curr = cap.curr_a.lerp(cap.curr_b, anchor.u_b);
                        let center_prev = cap.prev_a.lerp(cap.prev_b, anchor.u_b);
                        let anchor_pos = center_curr + anchor.surface_offset;
                        let anchor_vel = (center_curr - center_prev).scale(1.0 / SUBSTEP_DT);

                        let att = &mut self.fencers[attacker_idx];
                        let facing = att.facing;
                        let wrist_pos = att.pose.sword_wrist + att.blade.arm_deflection;
                        let n_out = anchor.outward_normal;
                        let wrist_dist = (anchor_pos - wrist_pos).length();
                        let pull_vel = (att.blade.prev_wrist_vel - anchor_vel).dot(n_out);

                        let aim_dir = att.blade.root_dir(facing);
                        let aim_tip = wrist_pos + aim_dir.scale(wrist_dist.min(BLADE_LEN));
                        let aim_delta = aim_tip - anchor_pos;
                        let lat_shear = (aim_delta - n_out.scale(aim_delta.dot(n_out))).length();

                        let max_lat = sticky_tip_lateral_tolerance(anchor.zone, anchor.impact_v_lat);
                        let coaxial_release = wrist_dist > BLADE_LEN + 0.015
                            || (pull_vel > 0.35 && wrist_dist > BLADE_LEN - 0.12);
                        let lateral_release = lat_shear > max_lat;

                        if coaxial_release || lateral_release {
                            self.tip_anchors[attacker_idx] = None;
                        } else {
                            att.blade
                                .pin_tip_to(facing, wrist_pos, anchor_pos, buckle_normal);
                            att.pose.blade_tip = att.blade.tip();
                        }
                    }
                }
            }

            // 4. Swept blade-side vs. opponent padded body capsules & self-forearm
            let p1_anchored = self.tip_anchors[0].is_some();
            let p2_anchored = self.tip_anchors[1].is_some();
            let (left, right) = self.fencers.split_at_mut(1);
            let f0 = &mut left[0];
            let f1 = &mut right[0];
            if !p1_anchored
                && resolve_blade_body_collisions_ex(
                    self.tick,
                    SUBSTEP_DT,
                    f0.facing,
                    f0.pose.sword_wrist,
                    &mut f0.blade,
                    &f1.prev_pose,
                    &f1.pose,
                    true,
                    infighting_enabled,
                )
                .is_some()
            {
                f0.pose.blade_tip = f0.blade.tip();
            }
            if !p2_anchored
                && resolve_blade_body_collisions_ex(
                    self.tick,
                    SUBSTEP_DT,
                    f1.facing,
                    f1.pose.sword_wrist,
                    &mut f1.blade,
                    &f0.prev_pose,
                    &f0.pose,
                    false,
                    infighting_enabled,
                )
                .is_some()
            {
                f1.pose.blade_tip = f1.blade.tip();
            }
            if infighting_enabled {
                resolve_self_forearm_collision(
                    SUBSTEP_DT,
                    f0.facing,
                    f0.pose.sword_wrist,
                    &mut f0.blade,
                    &f0.prev_pose,
                    &f0.pose,
                );
                f0.pose.blade_tip = f0.blade.tip();
                resolve_self_forearm_collision(
                    SUBSTEP_DT,
                    f1.facing,
                    f1.pose.sword_wrist,
                    &mut f1.blade,
                    &f1.prev_pose,
                    &f1.pose,
                );
                f1.pose.blade_tip = f1.blade.tip();
            }
        }

        // Pause stamina burn/regen during post-halt coast-down
        self.fencers[0].leg_stamina = saved_stamina[0];
        self.fencers[1].leg_stamina = saved_stamina[1];
    }

    /// Advances the match by exactly one `60 Hz` tick (`8` deterministic `480 Hz` sub-steps).
    pub fn step(&mut self, mut p1_input: InputState, mut p2_input: InputState) {
        self.tick_event = None;
        self.tick_events.clear();
        self.row_events.clear();

        // FIE Sabre t.101: Flèche (crossing feet forward) is banned for offense.
        // Also honor explicit `fleche_enabled == false` (e.g. flèche-free RL training).
        if self.weapon == Weapon::Sabre || !self.fleche_enabled {
            if p1_input.footwork == FootworkCmd::Fleche {
                p1_input.footwork = FootworkCmd::Idle;
            }
            if p2_input.footwork == FootworkCmd::Fleche {
                p2_input.footwork = FootworkCmd::Idle;
            }
        }

        // Handle non-active phases (pauses / match over)
        match self.phase {
            MatchPhase::MatchOver { .. } => {
                self.tick = self.tick.wrapping_add(1);
                return;
            }
            MatchPhase::TouchScored {
                remaining_ticks,
                p1_scored,
                p2_scored,
            } => {
                if remaining_ticks <= 1 {
                    // Fencers may choose their stance height before the referee starts the next phrase
                    self.fencers[0].set_pre_action_stance(p1_input.stance);
                    self.fencers[1].set_pre_action_stance(p2_input.stance);
                    let is_foil_off_target = self.weapon == Weapon::Foil
                        && !p1_scored
                        && !p2_scored
                        && (self.off_target_lights[0] || self.off_target_lights[1]);
                    let is_simultaneous_no_touch = self.fie_reset_rules_enabled
                        && !p1_scored
                        && !p2_scored
                        && self.scoring_lights[0]
                        && self.scoring_lights[1];
                    if is_foil_off_target || is_simultaneous_no_touch {
                        let halt_mid_x = 0.5 * (self.fencers[0].root_x + self.fencers[1].root_x);
                        // Foil off-target or simultaneous no-touch: resume at touch location
                        self.reset_en_garde_at_with_stamina(halt_mid_x, 0.10);
                    } else {
                        self.reset_en_garde_center();
                    }
                } else {
                    if self.post_halt_physics_enabled {
                        self.step_post_halt_physics(p1_input, p2_input);
                    } else {
                        self.fencers[0].set_pre_action_stance(p1_input.stance);
                        self.fencers[1].set_pre_action_stance(p2_input.stance);
                    }
                    self.phase = MatchPhase::TouchScored {
                        remaining_ticks: remaining_ticks - 1,
                        p1_scored,
                        p2_scored,
                    };
                }
                self.tick = self.tick.wrapping_add(1);
                return;
            }
            MatchPhase::HaltCorpsACorps {
                remaining_ticks,
                halt_mid_x,
            } => {
                if remaining_ticks <= 1 {
                    self.fencers[0].set_pre_action_stance(p1_input.stance);
                    self.fencers[1].set_pre_action_stance(p2_input.stance);
                    self.reset_en_garde_at_with_stamina(halt_mid_x, 0.10);
                } else {
                    if self.post_halt_physics_enabled {
                        self.step_post_halt_physics(p1_input, p2_input);
                    } else {
                        self.fencers[0].set_pre_action_stance(p1_input.stance);
                        self.fencers[1].set_pre_action_stance(p2_input.stance);
                    }
                    self.phase = MatchPhase::HaltCorpsACorps {
                        remaining_ticks: remaining_ticks - 1,
                        halt_mid_x,
                    };
                }
                self.tick = self.tick.wrapping_add(1);
                return;
            }
            MatchPhase::Fence | MatchPhase::Lockout { .. } => {}
        }

        // Tick bout clock down during active fencing
        if matches!(self.phase, MatchPhase::Fence)
            && (self.bout_config.bout_duration_secs > 0.0 || self.priority_fencer.is_some())
        {
            self.bout_clock_secs = (self.bout_clock_secs - TICK_DT).max(0.0);
            if self.bout_clock_secs <= 0.0 {
                if self.scores[0] > self.scores[1] {
                    self.phase = MatchPhase::MatchOver { winner: Some(0) };
                } else if self.scores[1] > self.scores[0] {
                    self.phase = MatchPhase::MatchOver { winner: Some(1) };
                } else if self.priority_fencer.is_none()
                    && self.bout_config.priority_duration_secs > 0.0
                {
                    // Regulation ended in a tie -> halt briefly (60 ticks = 1.0 s) before
                    // resetting en-garde at center for the 1-minute sudden-death priority period.
                    self.assign_priority_holder();
                    self.scoring_lights = [false, false];
                    self.off_target_lights = [false, false];
                    self.foil_row.reset();
                    self.phase = MatchPhase::TouchScored {
                        remaining_ticks: TOUCH_SCORED_PAUSE_TICKS,
                        p1_scored: false,
                        p2_scored: false,
                    };
                } else {
                    // Priority minute expired while still tied -> priority holder wins.
                    self.phase = MatchPhase::MatchOver {
                        winner: self.priority_fencer,
                    };
                }
                self.tick = self.tick.wrapping_add(1);
                return;
            }
        }

        let mut best_event: Option<SimEvent> = None;
        let mut best_blade_ev: Option<SimEvent> = None;
        let mut p1_hit_ev: Option<SimEvent> = None;
        let mut p2_hit_ev: Option<SimEvent> = None;
        let mut body_deflect_ev: Option<SimEvent> = None;
        let mut corps_ev: Option<SimEvent> = None;
        let mut last_logged_row = (self.foil_row.owner, self.foil_row.reason);
        let mut body_contact_this_tick = false;

        let is_sabre = self.weapon == Weapon::Sabre;
        for sub in 0..PHYSICS_SUBSTEPS {
            let salt0 = splitmix64(self.rng_state ^ ((self.tick as u64) << 8) ^ (sub as u64));
            let salt1 = splitmix64(salt0 ^ 0x55AA_55AA_55AA_55AA);
            let bp0 = *self.effective_blade_params(0);
            let bp1 = *self.effective_blade_params(1);
            self.fencers[0].step_for_weapon(
                p1_input,
                &self.params,
                &bp0,
                &self.balance_params,
                salt0,
                SUBSTEP_DT,
                is_sabre,
            );
            self.fencers[1].step_for_weapon(
                p2_input,
                &self.params,
                &bp1,
                &self.balance_params,
                salt1,
                SUBSTEP_DT,
                is_sabre,
            );

            // 0. Update FIE Foil / Sabre Right-of-Way state machine during active fencing (frozen during lockout)
            if matches!(self.phase, MatchPhase::Fence) {
                match self.weapon {
                    Weapon::Foil => self.foil_row.update(SUBSTEP_DT, &self.fencers),
                    Weapon::Sabre => self.foil_row.update_sabre(SUBSTEP_DT, &self.fencers),
                    Weapon::Epee => {}
                }
                let cur_row = (self.foil_row.owner, self.foil_row.reason);
                if cur_row != last_logged_row {
                    self.row_events.push(RowTransitionEvent {
                        owner: cur_row.0,
                        reason: cur_row.1,
                    });
                    last_logged_row = cur_row;
                }
            }

            let (left, right) = self.fencers.split_at_mut(1);
            let f0 = &mut left[0];
            let f1 = &mut right[0];

            // 1. Soft body capsule separation (corps-à-corps)
            if resolve_body_collision(f0, f1) {
                body_contact_this_tick = true;
            }

            // 2. Swept-capsule blade-on-blade & bell-guard CCD
            let pre_tip0 = f0.blade.tip();
            let pre_tip1 = f1.blade.tip();
            let mut blade_ev_this_substep: Option<SimEvent> = None;
            let mut opp_blade_moved = [0.0f64; 2];
            let guard_radius = if self.weapon == Weapon::Epee {
                EPEE_GUARD_RIM_RADIUS
            } else {
                GUARD_RADIUS
            };
            let guard_depth = if is_sabre { 0.0 } else { BELL_GUARD_DEPTH };
            if let Some(ev) = resolve_blade_collisions_with_guard(
                self.tick,
                SUBSTEP_DT,
                f0.facing,
                f0.pose.sword_wrist,
                f0.parry_mult,
                &mut f0.blade,
                f1.facing,
                f1.pose.sword_wrist,
                f1.parry_mult,
                &mut f1.blade,
                guard_radius,
                guard_depth,
            ) {
                f0.pose.blade_tip = f0.blade.tip();
                f1.pose.blade_tip = f1.blade.tip();
                // opp_blade_moved[0] = how far P1 displaced P2's blade; [1] = how far P2 displaced P1's blade
                opp_blade_moved = [
                    (f1.pose.blade_tip - pre_tip1).length(),
                    (f0.pose.blade_tip - pre_tip0).length(),
                ];
                blade_ev_this_substep = Some(ev);
                if best_event
                    .map(|prev| ev.intensity > prev.intensity)
                    .unwrap_or(true)
                {
                    best_event = Some(ev);
                }
            }

            // 2a. Directional Sabre knuckle-bow / finger-guard collision (stops cuts to the hand
            //     when oriented toward the incoming blade; Foil & Épée have no finger guard).
            if is_sabre {
                if let Some(ev) =
                    resolve_sabre_finger_guard_collisions(self.tick, SUBSTEP_DT, f0, f1)
                {
                    if blade_ev_this_substep
                        .map(|prev| ev.kind == EventKind::GuardBlock || ev.intensity > prev.intensity)
                        .unwrap_or(true)
                    {
                        blade_ev_this_substep = Some(ev);
                    }
                    if best_event
                        .map(|prev| ev.intensity > prev.intensity)
                        .unwrap_or(true)
                    {
                        best_event = Some(ev);
                    }
                }
            }

            // 2b. Blade-contact FIE Foil / Sabre Right-of-Way transition (parry-riposte / beat-attack / PIL break)
            if let Some(ev) = blade_ev_this_substep {
                let replace_blade = match best_blade_ev {
                    None => true,
                    Some(prev) => {
                        let rank = |k: EventKind| -> u8 {
                            match k {
                                EventKind::GuardBlock => 3,
                                EventKind::BladeBeat => 2,
                                _ => 1,
                            }
                        };
                        let r_new = rank(ev.kind);
                        let r_old = rank(prev.kind);
                        r_new > r_old || (r_new == r_old && ev.intensity > prev.intensity)
                    }
                };
                if replace_blade {
                    best_blade_ev = Some(ev);
                }
                if matches!(self.weapon, Weapon::Foil | Weapon::Sabre)
                    && matches!(self.phase, MatchPhase::Fence)
                {
                    self.foil_row
                        .on_blade_contact(ev, &self.fencers, opp_blade_moved);
                    let cur_row = (self.foil_row.owner, self.foil_row.reason);
                    if cur_row != last_logged_row {
                        self.row_events.push(RowTransitionEvent {
                            owner: cur_row.0,
                            reason: cur_row.1,
                        });
                        last_logged_row = cur_row;
                    }
                }
            }

            // 3. Target Hit detection (BEFORE padded jacket pushes blade back out)
            //    - Épée: axial point-on tip switch on full body.
            //    - Foil: axial point-on tip switch (Torso valid, Mask/Arm/Leg off-target).
            //    - Sabre: axial point thrust OR swept edge cut on above-waist target (Mask/Torso/Arm; legs ignored).
            let (left, right) = self.fencers.split_at_mut(1);
            let f0 = &mut left[0];
            let f1 = &mut right[0];
            // FIE Sabre S2000 anti-whip-over: for 120 ms after a clean ParryRiposte deflection,
            // the parried attacker's blade cannot score a phantom whip-over onto the parrier.
            let p1_parried_in_sabre = self.weapon == Weapon::Sabre
                && self.foil_row.owner == crate::rules::foil::RowOwner::P2
                && self.foil_row.reason == crate::rules::foil::RowReason::ParryRiposte
                && self.foil_row.phase_timer < 0.120;
            let p2_parried_in_sabre = self.weapon == Weapon::Sabre
                && self.foil_row.owner == crate::rules::foil::RowOwner::P1
                && self.foil_row.reason == crate::rules::foil::RowReason::ParryRiposte
                && self.foil_row.phase_timer < 0.120;
            // Suppress same-substep Sabre hits on a real parry/beat/guard block (or firm blade
            // contact), while allowing cuts to carry through light grazing blade brushes.
            let parry_or_guard_this_substep = blade_ev_this_substep
                .map(|ev| {
                    matches!(ev.kind, EventKind::BladeBeat | EventKind::GuardBlock)
                        || (ev.kind == EventKind::BladeContact && ev.intensity >= 0.45)
                })
                .unwrap_or(false);
            // Suppress tip hits whenever the attacking tip struck or was blocked by the defender's bell guard
            // (prevents bell-guard contacts from grounding through into the defender's hand/wrist).
            let p1_guard_blocked = tip_blocked_by_bell_guard(
                &f0.blade,
                &f1.blade,
                f1.facing,
                guard_radius,
            ) || blade_ev_this_substep
                .map(|ev| ev.kind == EventKind::GuardBlock && ev.p1_u > 0.0)
                .unwrap_or(false);
            let p2_guard_blocked = tip_blocked_by_bell_guard(
                &f1.blade,
                &f0.blade,
                f0.facing,
                guard_radius,
            ) || blade_ev_this_substep
                .map(|ev| ev.kind == EventKind::GuardBlock && ev.p2_u > 0.0)
                .unwrap_or(false);

            let sabre_cut_allowed_p1 = !parry_or_guard_this_substep && !p1_parried_in_sabre;
            let sabre_cut_allowed_p2 = !parry_or_guard_this_substep && !p2_parried_in_sabre;
            let p1_tip_hit = match self.weapon {
                Weapon::Epee => {
                    if p1_guard_blocked {
                        None
                    } else {
                        detect_tip_hit_with_force(
                            SUBSTEP_DT,
                            &f0.blade,
                            &f1.prev_pose,
                            &f1.pose,
                            FIE_EPEE_MIN_TIP_FORCE_N,
                        )
                        .filter(|h| is_valid_epee_target(h.zone))
                    }
                }
                Weapon::Foil => {
                    if p1_guard_blocked {
                        None
                    } else {
                        detect_tip_hit_with_force(
                            SUBSTEP_DT,
                            &f0.blade,
                            &f1.prev_pose,
                            &f1.pose,
                            FIE_FOIL_MIN_TIP_FORCE_N,
                        )
                    }
                }
                Weapon::Sabre => {
                    if sabre_cut_allowed_p1 {
                        let point = if p1_guard_blocked {
                            None
                        } else {
                            detect_tip_hit_with_force(
                                SUBSTEP_DT,
                                &f0.blade,
                                &f1.prev_pose,
                                &f1.pose,
                                0.0,
                            )
                            .filter(|h| is_valid_sabre_target(h.zone))
                        };
                        point.or_else(|| {
                            detect_sabre_cut(SUBSTEP_DT, &f0.blade, &f1.prev_pose, &f1.pose)
                        })
                    } else {
                        None
                    }
                }
            };
            let p2_tip_hit = match self.weapon {
                Weapon::Epee => {
                    if p2_guard_blocked {
                        None
                    } else {
                        detect_tip_hit_with_force(
                            SUBSTEP_DT,
                            &f1.blade,
                            &f0.prev_pose,
                            &f0.pose,
                            FIE_EPEE_MIN_TIP_FORCE_N,
                        )
                        .filter(|h| is_valid_epee_target(h.zone))
                    }
                }
                Weapon::Foil => {
                    if p2_guard_blocked {
                        None
                    } else {
                        detect_tip_hit_with_force(
                            SUBSTEP_DT,
                            &f1.blade,
                            &f0.prev_pose,
                            &f0.pose,
                            FIE_FOIL_MIN_TIP_FORCE_N,
                        )
                    }
                }
                Weapon::Sabre => {
                    if sabre_cut_allowed_p2 {
                        let point = if p2_guard_blocked {
                            None
                        } else {
                            detect_tip_hit_with_force(
                                SUBSTEP_DT,
                                &f1.blade,
                                &f0.prev_pose,
                                &f0.pose,
                                0.0,
                            )
                            .filter(|h| is_valid_sabre_target(h.zone))
                        };
                        point.or_else(|| {
                            detect_sabre_cut(SUBSTEP_DT, &f1.blade, &f0.prev_pose, &f0.pose)
                        })
                    } else {
                        None
                    }
                }
            };

            let buckle_normal = if self.downward_buckle_enabled {
                -Vec3::Y
            } else {
                Vec3::Y
            };
            let sticky_point_weapon = self.sticky_tip_enabled && self.weapon != Weapon::Sabre;
            let mut just_anchored = [false; 2];
            if let Some(hit) = p1_tip_hit {
                // Coaxial body reaction buckles the scoring blade cleanly on impact
                let tip_seg = self.fencers[0].blade.segments.saturating_sub(1);
                let j_ax = clamp(0.45 + hit.intensity * 0.14, 0.45, 1.35);
                let f0_facing = self.fencers[0].facing;
                let f0_wrist = self.fencers[0].pose.sword_wrist;
                self.fencers[0]
                    .blade
                    .apply_coaxial_buckle(f0_facing, tip_seg, j_ax, buckle_normal);
                let arm_def = self.fencers[0].blade.arm_deflection;
                self.fencers[0]
                    .blade
                    .rebuild_nodes(f0_facing, f0_wrist + arm_def);
                self.fencers[0].pose.blade_tip = self.fencers[0].blade.tip();
                if sticky_point_weapon && self.tip_anchors[0].is_none() {
                    self.tip_anchors[0] = Some(TipAnchor {
                        cap_idx: hit.cap_idx,
                        u_b: hit.u_b,
                        surface_offset: hit.surface_offset,
                        outward_normal: hit.outward_normal,
                        zone: hit.zone,
                        impact_v_lat: hit.impact_v_lat,
                    });
                    just_anchored[0] = true;
                }

                let ev = SimEvent {
                    tick: self.tick,
                    kind: EventKind::TipHit,
                    pos: hit.pos,
                    intensity: hit.intensity + 10.0,
                    p1_u: 1.0,
                    p2_u: 0.0,
                };
                best_event = Some(ev);
                if p1_hit_ev.map(|prev| ev.intensity > prev.intensity).unwrap_or(true) {
                    p1_hit_ev = Some(ev);
                }
            }
            if let Some(hit) = p2_tip_hit {
                let tip_seg = self.fencers[1].blade.segments.saturating_sub(1);
                let j_ax = clamp(0.45 + hit.intensity * 0.14, 0.45, 1.35);
                let f1_facing = self.fencers[1].facing;
                let f1_wrist = self.fencers[1].pose.sword_wrist;
                self.fencers[1]
                    .blade
                    .apply_coaxial_buckle(f1_facing, tip_seg, j_ax, buckle_normal);
                let arm_def = self.fencers[1].blade.arm_deflection;
                self.fencers[1]
                    .blade
                    .rebuild_nodes(f1_facing, f1_wrist + arm_def);
                self.fencers[1].pose.blade_tip = self.fencers[1].blade.tip();
                if sticky_point_weapon && self.tip_anchors[1].is_none() {
                    self.tip_anchors[1] = Some(TipAnchor {
                        cap_idx: hit.cap_idx,
                        u_b: hit.u_b,
                        surface_offset: hit.surface_offset,
                        outward_normal: hit.outward_normal,
                        zone: hit.zone,
                        impact_v_lat: hit.impact_v_lat,
                    });
                    just_anchored[1] = true;
                }

                let ev = SimEvent {
                    tick: self.tick,
                    kind: EventKind::TipHit,
                    pos: hit.pos,
                    intensity: hit.intensity + 10.0,
                    p1_u: 0.0,
                    p2_u: 1.0,
                };
                best_event = Some(ev);
                if p2_hit_ev.map(|prev| ev.intensity > prev.intensity).unwrap_or(true) {
                    p2_hit_ev = Some(ev);
                }
            }

            // 3.25. Sticky point-weapon tip anchoring: keep seated tip pinned on the opponent's
            // body capsule until coaxial pull-away opposite contact direction or lateral handle-aim
            // shear exceeds the zone threshold (smaller on hard wire-mesh Mask than padded jacket).
            if sticky_point_weapon {
                for attacker_idx in 0..2 {
                    if let Some(anchor) = self.tip_anchors[attacker_idx] {
                        let def_idx = 1 - attacker_idx;
                        let def_caps = fencer_body_capsules(
                            &self.fencers[def_idx].prev_pose,
                            &self.fencers[def_idx].pose,
                        );
                        let cap = def_caps[anchor.cap_idx.min(def_caps.len() - 1)];
                        let center_curr = cap.curr_a.lerp(cap.curr_b, anchor.u_b);
                        let center_prev = cap.prev_a.lerp(cap.prev_b, anchor.u_b);
                        let anchor_pos = center_curr + anchor.surface_offset;
                        let anchor_vel = (center_curr - center_prev).scale(1.0 / SUBSTEP_DT);

                        let att = &mut self.fencers[attacker_idx];
                        let facing = att.facing;
                        let wrist_pos = att.pose.sword_wrist + att.blade.arm_deflection;
                        let n_out = anchor.outward_normal;
                        let wrist_dist = (anchor_pos - wrist_pos).length();
                        let pull_vel = (att.blade.prev_wrist_vel - anchor_vel).dot(n_out);

                        // Measure lateral shear from where the handle aims vs. the pinned contact point
                        let aim_dir = att.blade.root_dir(facing);
                        let aim_tip = wrist_pos + aim_dir.scale(wrist_dist.min(BLADE_LEN));
                        let aim_delta = aim_tip - anchor_pos;
                        let lat_shear = (aim_delta - n_out.scale(aim_delta.dot(n_out))).length();

                        let max_lat = sticky_tip_lateral_tolerance(anchor.zone, anchor.impact_v_lat);
                        let coaxial_release = wrist_dist > BLADE_LEN + 0.015
                            || (pull_vel > 0.35 && wrist_dist > BLADE_LEN - 0.12);
                        let lateral_release = lat_shear > max_lat;

                        if !just_anchored[attacker_idx] && (coaxial_release || lateral_release) {
                            self.tip_anchors[attacker_idx] = None;
                        } else {
                            att.blade
                                .pin_tip_to(facing, wrist_pos, anchor_pos, buckle_normal);
                            att.pose.blade_tip = att.blade.tip();
                        }
                    }
                }
            }

            // Update lockout state machine at 480 Hz precision (40 ms Épée / 300 ms Foil)
            let update_foil_lamps = |p1_h: Option<TargetZone>, p2_h: Option<TargetZone>| {
                let p1_v = p1_h.map(is_valid_foil_target).unwrap_or(false);
                let p2_v = p2_h.map(is_valid_foil_target).unwrap_or(false);
                let p1_o = p1_h.is_some() && !p1_v;
                let p2_o = p2_h.is_some() && !p2_v;
                ([p1_v, p2_v], [p1_o, p2_o])
            };

            match self.phase {
                MatchPhase::Fence => {
                    if p1_tip_hit.is_some() || p2_tip_hit.is_some() {
                        let p1_z = p1_tip_hit.map(|h| h.zone);
                        let p2_z = p2_tip_hit.map(|h| h.zone);
                        if self.weapon == Weapon::Foil {
                            let (v_lamps, o_lamps) = update_foil_lamps(p1_z, p2_z);
                            self.scoring_lights = v_lamps;
                            self.off_target_lights = o_lamps;
                            if let Some(outcome) = evaluate_foil_lockout(
                                0.0,
                                p1_z,
                                p2_z,
                                self.foil_row.owner,
                                &self.bout_config,
                            ) {
                                self.award_touch_with_lamps(
                                    outcome.p1_scored,
                                    outcome.p2_scored,
                                    v_lamps,
                                    o_lamps,
                                );
                                break;
                            }
                        } else if self.weapon == Weapon::Sabre {
                            let v_lamps = [p1_z.is_some(), p2_z.is_some()];
                            self.scoring_lights = v_lamps;
                            self.off_target_lights = [false, false];
                            if let Some(outcome) = evaluate_sabre_lockout(
                                0.0,
                                p1_z,
                                p2_z,
                                self.foil_row.owner,
                                &self.bout_config,
                            ) {
                                self.award_touch_with_lamps(
                                    outcome.p1_scored,
                                    outcome.p2_scored,
                                    v_lamps,
                                    [false, false],
                                );
                                break;
                            }
                        } else {
                            self.scoring_lights = [p1_z.is_some(), p2_z.is_some()];
                            self.off_target_lights = [false, false];
                            if let Some(outcome) =
                                evaluate_epee_lockout(0.0, p1_z, p2_z, &self.bout_config)
                            {
                                self.award_touch(outcome.p1_scored, outcome.p2_scored);
                                break;
                            }
                        }
                        self.phase = MatchPhase::Lockout {
                            timer: 0.0,
                            p1_hit: p1_z,
                            p2_hit: p2_z,
                        };
                    }
                }
                MatchPhase::Lockout {
                    mut timer,
                    mut p1_hit,
                    mut p2_hit,
                } => {
                    timer += SUBSTEP_DT;
                    if p1_hit.is_none() {
                        if let Some(h) = p1_tip_hit {
                            p1_hit = Some(h.zone);
                        }
                    }
                    if p2_hit.is_none() {
                        if let Some(h) = p2_tip_hit {
                            p2_hit = Some(h.zone);
                        }
                    }
                    if self.weapon == Weapon::Foil {
                        let (v_lamps, o_lamps) = update_foil_lamps(p1_hit, p2_hit);
                        self.scoring_lights = v_lamps;
                        self.off_target_lights = o_lamps;
                        if let Some(outcome) = evaluate_foil_lockout(
                            timer,
                            p1_hit,
                            p2_hit,
                            self.foil_row.owner,
                            &self.bout_config,
                        ) {
                            self.award_touch_with_lamps(
                                outcome.p1_scored,
                                outcome.p2_scored,
                                v_lamps,
                                o_lamps,
                            );
                            break;
                        }
                    } else if self.weapon == Weapon::Sabre {
                        let v_lamps = [p1_hit.is_some(), p2_hit.is_some()];
                        self.scoring_lights = v_lamps;
                        self.off_target_lights = [false, false];
                        if let Some(outcome) = evaluate_sabre_lockout(
                            timer,
                            p1_hit,
                            p2_hit,
                            self.foil_row.owner,
                            &self.bout_config,
                        ) {
                            self.award_touch_with_lamps(
                                outcome.p1_scored,
                                outcome.p2_scored,
                                v_lamps,
                                [false, false],
                            );
                            break;
                        }
                    } else {
                        self.scoring_lights = [p1_hit.is_some(), p2_hit.is_some()];
                        self.off_target_lights = [false, false];
                        if let Some(outcome) =
                            evaluate_epee_lockout(timer, p1_hit, p2_hit, &self.bout_config)
                        {
                            self.award_touch(outcome.p1_scored, outcome.p2_scored);
                            break;
                        }
                    }
                    self.phase = MatchPhase::Lockout {
                        timer,
                        p1_hit,
                        p2_hit,
                    };
                }
                _ => {}
            }

            // 4. Swept blade-side vs. opponent padded body capsules (skip when tip is sticky-anchored
            // so jacket deflection does not fight the seated point anchor)
            let infighting_enabled = self.infighting_enabled;
            let p1_anchored = self.tip_anchors[0].is_some();
            let p2_anchored = self.tip_anchors[1].is_some();
            let (left, right) = self.fencers.split_at_mut(1);
            let f0 = &mut left[0];
            let f1 = &mut right[0];
            if !p1_anchored {
                if let Some(ev) = resolve_blade_body_collisions_ex(
                    self.tick,
                    SUBSTEP_DT,
                    f0.facing,
                    f0.pose.sword_wrist,
                    &mut f0.blade,
                    &f1.prev_pose,
                    &f1.pose,
                    true,
                    infighting_enabled,
                ) {
                    f0.pose.blade_tip = f0.blade.tip();
                    if body_deflect_ev.map(|prev| ev.intensity > prev.intensity).unwrap_or(true) {
                        body_deflect_ev = Some(ev);
                    }
                    if best_event
                        .map(|prev| ev.intensity > prev.intensity)
                        .unwrap_or(true)
                    {
                        best_event = Some(ev);
                    }
                }
            }
            if !p2_anchored {
                if let Some(ev) = resolve_blade_body_collisions_ex(
                    self.tick,
                    SUBSTEP_DT,
                    f1.facing,
                    f1.pose.sword_wrist,
                    &mut f1.blade,
                    &f0.prev_pose,
                    &f0.pose,
                    false,
                    infighting_enabled,
                ) {
                    f1.pose.blade_tip = f1.blade.tip();
                    if body_deflect_ev.map(|prev| ev.intensity > prev.intensity).unwrap_or(true) {
                        body_deflect_ev = Some(ev);
                    }
                    if best_event
                        .map(|prev| ev.intensity > prev.intensity)
                        .unwrap_or(true)
                    {
                        best_event = Some(ev);
                    }
                }
            }

            if infighting_enabled {
                resolve_self_forearm_collision(
                    SUBSTEP_DT,
                    f0.facing,
                    f0.pose.sword_wrist,
                    &mut f0.blade,
                    &f0.prev_pose,
                    &f0.pose,
                );
                f0.pose.blade_tip = f0.blade.tip();
                resolve_self_forearm_collision(
                    SUBSTEP_DT,
                    f1.facing,
                    f1.pose.sword_wrist,
                    &mut f1.blade,
                    &f1.prev_pose,
                    &f1.pose,
                );
                f1.pose.blade_tip = f1.blade.tip();
            }
        }

        // Check FIE rear piste-boundary violation (stepping off ±7.0 m awards opponent a touch)
        if matches!(self.phase, MatchPhase::Fence) {
            let p1_oob = self.fencers[0].root_x.abs() > PISTE_HALF_LENGTH;
            let p2_oob = self.fencers[1].root_x.abs() > PISTE_HALF_LENGTH;
            if p1_oob && !p2_oob {
                self.award_touch(false, true);
            } else if p2_oob && !p1_oob {
                self.award_touch(true, false);
            } else if p1_oob && p2_oob {
                self.reset_en_garde_center();
            }
        }

        // Update 200 ms corps-à-corps grace timer (only while still in active Fence, not during Lockout/TouchScored)
        if matches!(self.phase, MatchPhase::Fence) {
            let torso_dist = (self.fencers[1].root_x - self.fencers[0].root_x).abs();
            let clinched =
                body_contact_this_tick || (self.corps_a_corps_timer > 0.0 && torso_dist < 0.56);
            self.in_corps_a_corps = clinched;

            if clinched {
                self.corps_a_corps_timer += TICK_DT;
                let grace = self.balance_params.corps_a_corps_grace_secs.max(0.05);
                if self.corps_a_corps_timer >= grace {
                    let mid_x = (self.fencers[0].root_x + self.fencers[1].root_x) * 0.5;
                    self.phase = MatchPhase::HaltCorpsACorps {
                        remaining_ticks: CORPS_A_CORPS_PAUSE_TICKS,
                        halt_mid_x: mid_x,
                    };
                    let ev = SimEvent {
                        tick: self.tick,
                        kind: EventKind::CorpsACorpsHalt,
                        pos: Vec3::new(mid_x, 1.05, 0.0),
                        intensity: 5.0,
                        p1_u: 0.0,
                        p2_u: 0.0,
                    };
                    best_event = Some(ev);
                    corps_ev = Some(ev);
                }
            } else {
                self.corps_a_corps_timer = 0.0;
            }
        }

        if let Some(ev) = best_blade_ev {
            self.tick_events.push(ev);
        }
        if let Some(ev) = p1_hit_ev {
            self.tick_events.push(ev);
        }
        if let Some(ev) = p2_hit_ev {
            self.tick_events.push(ev);
        }
        if let Some(ev) = corps_ev {
            self.tick_events.push(ev);
        }
        if self.tick_events.is_empty() {
            if let Some(ev) = body_deflect_ev {
                self.tick_events.push(ev);
            }
        }

        self.tick_event = best_event;
        if let Some(ev) = best_event {
            self.last_contact_event = Some(ev);
        }
        self.tick = self.tick.wrapping_add(1);
    }

    /// Writes all instanced bone segments for both fencers into `out` (clearing `out` first).
    pub fn write_bones(&self, out: &mut Vec<BoneInstance>) {
        out.clear();
        self.fencers[0].write_bones(0, out);
        self.fencers[1].write_bones(1, out);
        match self.weapon {
            Weapon::Epee => {
                // Larger flared base ring around the Épée bell guard (wider cup than Foil)
                for (team_idx, f) in self.fencers.iter().enumerate() {
                    let bdir = (f.blade.nodes[1] - f.blade.nodes[0])
                        .normalize_or(Vec3::new(f.facing, 0.0, 0.0));
                    let rim_start = f.blade.nodes[0] - bdir.scale(0.008);
                    let rim_end = f.blade.nodes[0] + bdir.scale(0.012);
                    let style = if team_idx == 0 { 2.0_f32 } else { 12.0_f32 };
                    out.push(BoneInstance {
                        start: rim_start.to_f32_array(),
                        radius: EPEE_GUARD_RIM_RADIUS as f32,
                        end: rim_end.to_f32_array(),
                        style,
                    });
                }
            }
            Weapon::Sabre => {
                for (team_idx, f) in self.fencers.iter().enumerate() {
                    let bdir = (f.blade.nodes[1] - f.blade.nodes[0])
                        .normalize_or(Vec3::new(f.facing, 0.0, 0.0));
                    let (ga, gb) = sabre_finger_guard_segment_handed(
                        f.facing,
                        f.handedness,
                        f.pose.sword_wrist,
                        bdir,
                        f.guard_line,
                    );
                    let style = if team_idx == 0 { 2.0_f32 } else { 12.0_f32 };
                    out.push(BoneInstance {
                        start: ga.to_f32_array(),
                        radius: (SABRE_FINGER_GUARD_RADIUS * 0.45) as f32,
                        end: gb.to_f32_array(),
                        style,
                    });
                }
            }
            Weapon::Foil => {}
        }
    }

    /// Writes oriented upside-down trapezoidal torso prism vertices for both fencers (`8` per fencer).
    pub fn write_torso_prisms(&self, out: &mut Vec<PrismVertex>) {
        out.clear();
        self.fencers[0].write_torso_prism(0, out);
        self.fencers[1].write_torso_prism(1, out);
    }

    /// Computes a canonical FNV-1a 64-bit hash over the complete simulation state.
    pub fn state_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u64(self.seed);
        h.write_u64(self.rng_state);
        h.write_u8(self.weapon as u8);
        h.write_u32(self.tick);
        self.phase.hash_into(&mut h);
        self.bout_config.hash_into(&mut h);
        h.write_u8(self.scores[0]);
        h.write_u8(self.scores[1]);
        h.write_f64(self.bout_clock_secs);
        h.write_u8(self.priority_fencer.map(|p| p + 1).unwrap_or(0));
        self.foil_row.hash_into(&mut h);
        self.params.hash_into(&mut h);
        self.blade_params.hash_into(&mut h);
        for (i, ov) in self.fencer_blade_overrides.iter().enumerate() {
            if let Some(bp) = ov {
                h.write_u8((i + 1) as u8);
                bp.hash_into(&mut h);
            }
        }
        self.balance_params.hash_into(&mut h);
        self.fencers[0].hash_into(&mut h);
        self.fencers[1].hash_into(&mut h);
        h.write_f64(self.corps_a_corps_timer);
        h.write_u8(u8::from(self.in_corps_a_corps));
        h.write_u8(u8::from(self.scoring_lights[0]));
        h.write_u8(u8::from(self.scoring_lights[1]));
        h.write_u8(u8::from(self.off_target_lights[0]));
        h.write_u8(u8::from(self.off_target_lights[1]));
        if let Some(ev) = self.tick_event {
            h.write_u8(1);
            ev.hash_into(&mut h);
        } else {
            h.write_u8(0);
        }
        if let Some(ev) = self.last_contact_event {
            h.write_u8(1);
            ev.hash_into(&mut h);
        } else {
            h.write_u8(0);
        }
        if self.handedness[0] < 0.0 || self.handedness[1] < 0.0 {
            h.write_u8(u8::from(self.handedness[0] < 0.0));
            h.write_u8(u8::from(self.handedness[1] < 0.0));
        }
        for (i, anchor) in self.tip_anchors.iter().enumerate() {
            if let Some(a) = anchor {
                h.write_u8((i + 1) as u8);
                h.write_u8(a.cap_idx as u8);
                h.write_f64(a.u_b);
                h.write_f64(a.surface_offset.x);
                h.write_f64(a.surface_offset.y);
                h.write_f64(a.surface_offset.z);
                h.write_f64(a.outward_normal.x);
                h.write_f64(a.outward_normal.y);
                h.write_f64(a.outward_normal.z);
                h.write_u8(a.zone as u8);
                h.write_f64(a.impact_v_lat);
            }
        }
        h.finish()
    }
}
