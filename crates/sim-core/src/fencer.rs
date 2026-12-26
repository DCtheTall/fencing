//! Articulated 3D fencer skeleton, fencing forms, variable-stride footwork state machine,
//! analytic 2-bone IK, and zero-copy `BoneInstance` export.

use crate::blade::{clamp_wrist_ellipse, BladeParams, BladeState, MAX_WRIST_PITCH};
use crate::input::{ArmCmd, FootworkCmd, GuardLine, InputState, StanceDepth};
use crate::math::{
    clamp, lerp, pow_det, sin_cos_det, smooth_noise_1d, smoothstep, solve_two_bone_ik, Fnv1a64,
    SecondOrderSpring, Vec3,
};

/// Regulation fencing piste dimensions (meters).
pub const PISTE_HALF_LENGTH: f64 = 7.0;
pub const PISTE_HALF_WIDTH: f64 = 0.75;
pub const EN_GARDE_X: f64 = 2.0;

// Athletic fencer segment lengths (reference 1.80 m tall athlete)
pub const DEFAULT_FENCER_HEIGHT_M: f64 = 1.80;
pub const MIN_FENCER_HEIGHT_M: f64 = 1.60;
pub const MAX_FENCER_HEIGHT_M: f64 = 2.05;

pub const THIGH_LEN: f64 = 0.44;
pub const SHIN_LEN: f64 = 0.44;
pub const ANKLE_HEIGHT: f64 = 0.07;
pub const FOOT_LEN: f64 = 0.23;
pub const PELVIS_HALF_WIDTH: f64 = 0.11;
pub const TORSO_LEN: f64 = 0.50;
pub const SHOULDER_HALF_WIDTH: f64 = 0.20;
pub const NECK_LEN: f64 = 0.09;
pub const MASK_HEIGHT: f64 = 0.24;
pub const UPPER_ARM_LEN: f64 = 0.31;
pub const FOREARM_LEN: f64 = 0.29;
pub const BLADE_LEN: f64 = 0.88;

/// En-garde stance constants.
pub const EN_GARDE_HIP_Y: f64 = 0.84;
pub const DEEP_STANCE_HIP_Y: f64 = 0.72;
/// Deep parry-riposte duck hip height (paired with forward torso ducking to shrink target space).
pub const DUCK_STANCE_HIP_Y: f64 = 0.64;
pub const HIGH_STANCE_HIP_Y: f64 = 0.92;
pub const EN_GARDE_TORSO_LEAN: f64 = 0.08;
/// Forward torso duck angle (rad, ~25°) in `StanceDepth::Duck` to shrink vertical target space.
pub const DUCK_STANCE_TORSO_LEAN: f64 = 0.44;
pub const STANCE_COOLDOWN_SECS: f64 = 1.0;
pub const STAMINA_PENALTY_THRESHOLD: f64 = 0.35;
/// Extra forward reach (m) when gripping an Épée by a French grip ("posting" on the center/rear of the handle).
pub const FRENCH_GRIP_REACH_BONUS: f64 = 0.055;
/// Slightly reduced PD wrist responsiveness for French grip (less fine point control than orthopedic pistol grip).
pub const FRENCH_GRIP_KP_MULT: f64 = 0.88;
/// Slightly looser wrist damping for French grip.
pub const FRENCH_GRIP_KD_MULT: f64 = 0.92;
/// Slightly reduced maximum wrist torque for binds compared to an orthopedic pistol grip.
pub const FRENCH_GRIP_TORQUE_MULT: f64 = 0.86;

/// Zero-sum stat weights for `[torque, whip, move_speed, dir_speed, stamina_burn_eff, stamina_regen]`.
/// Higher-impact combat stats (`move_speed = 1.30`, `torque = 1.20`) cost more budget than
/// stamina stats (`burn_eff = 0.80`, `regen = 0.70`) to prevent degenerate min-maxing.
pub const FENCER_STAT_WEIGHTS: [f64; 6] = [1.20, 1.00, 1.30, 1.00, 0.80, 0.70];

/// Per-fencer zero-sum weighted 6-stat customization (`each in [-1.0, +1.0]`, `sum(w_i * s_i) == 0`).
///
/// Positive values improve the stat; negative values trade it away to fund other stats:
/// 0. `max_blade_torque`: `[0.80x, 1.20x]` maximum wrist/bind torque
/// 1. `max_whip_force`: `[0.75x, 1.25x]` whip coupling & wrist snap gain
/// 2. `movement_speed`: `[0.84x, 1.16x]` footwork, lunge, recovery & flèche speed
/// 3. `direction_change_speed`: `[0.75x, 1.25x]` direction-reversal agility (inversely scales plant delay)
/// 4. `stamina_burn_eff`: `[1.25x, 0.75x]` stamina burn rate (`+1.0` = 25% less burn)
/// 5. `stamina_regen_rate`: `[0.72x, 1.28x]` idle stamina recovery rate
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FencerStats {
    pub max_blade_torque: f64,
    pub max_whip_force: f64,
    pub movement_speed: f64,
    pub direction_change_speed: f64,
    pub stamina_burn_eff: f64,
    pub stamina_regen_rate: f64,
}

impl FencerStats {
    /// Projects an arbitrary 6-stat request onto `[-1.0, +1.0]^6` satisfying the exact weighted
    /// zero-sum constraint `sum_i FENCER_STAT_WEIGHTS[i] * s[i] == 0`.
    pub fn normalized(raw: [f64; 6]) -> Self {
        let mut s = [0.0_f64; 6];
        for i in 0..6 {
            s[i] = if raw[i].is_finite() {
                clamp(raw[i], -1.0, 1.0)
            } else {
                0.0
            };
        }
        // Active-set weighted projection onto the zero-sum hyperplane inside [-1, 1]^6
        for _ in 0..8 {
            let mut weighted_sum = 0.0;
            for i in 0..6 {
                weighted_sum += FENCER_STAT_WEIGHTS[i] * s[i];
            }
            if weighted_sum.abs() < 1e-12 {
                break;
            }
            let mut denom = 0.0;
            let mut free = [false; 6];
            for i in 0..6 {
                let can_move = if weighted_sum > 0.0 {
                    s[i] > -1.0 + 1e-12
                } else {
                    s[i] < 1.0 - 1e-12
                };
                if can_move {
                    free[i] = true;
                    denom += FENCER_STAT_WEIGHTS[i] * FENCER_STAT_WEIGHTS[i];
                }
            }
            if denom <= 1e-12 {
                break;
            }
            let lambda = weighted_sum / denom;
            for i in 0..6 {
                if free[i] {
                    s[i] = clamp(s[i] - lambda * FENCER_STAT_WEIGHTS[i], -1.0, 1.0);
                }
            }
        }
        Self {
            max_blade_torque: s[0],
            max_whip_force: s[1],
            movement_speed: s[2],
            direction_change_speed: s[3],
            stamina_burn_eff: s[4],
            stamina_regen_rate: s[5],
        }
    }

    #[inline]
    pub fn to_array(self) -> [f64; 6] {
        [
            self.max_blade_torque,
            self.max_whip_force,
            self.movement_speed,
            self.direction_change_speed,
            self.stamina_burn_eff,
            self.stamina_regen_rate,
        ]
    }

    #[inline]
    pub fn weighted_sum(self) -> f64 {
        let a = self.to_array();
        let mut sum = 0.0;
        for i in 0..6 {
            sum += FENCER_STAT_WEIGHTS[i] * a[i];
        }
        sum
    }

    #[inline]
    pub fn is_default(self) -> bool {
        self.to_array().iter().all(|v| v.abs() < 1e-9)
    }

    /// Maximum blade torque multiplier (`0.80x..=1.20x`).
    #[inline]
    pub fn max_blade_torque_mult(self) -> f64 {
        1.0 + 0.20 * self.max_blade_torque
    }

    /// Maximum whip force multiplier (`0.75x..=1.25x`).
    #[inline]
    pub fn max_whip_force_mult(self) -> f64 {
        1.0 + 0.25 * self.max_whip_force
    }

    /// Movement speed multiplier (`0.84x..=1.16x`).
    #[inline]
    pub fn movement_speed_mult(self) -> f64 {
        1.0 + 0.16 * self.movement_speed
    }

    /// Direction-changing speed multiplier (`0.75x..=1.25x`; higher = shorter plant delay).
    #[inline]
    pub fn direction_change_speed_mult(self) -> f64 {
        1.0 + 0.25 * self.direction_change_speed
    }

    /// Leg stamina burn-rate multiplier (`1.25x` at `-1.0` .. `0.75x` at `+1.0`; lower = slower burn).
    #[inline]
    pub fn stamina_burn_mult(self) -> f64 {
        1.0 - 0.25 * self.stamina_burn_eff
    }

    /// Leg stamina regen-rate multiplier (`0.72x..=1.28x`).
    #[inline]
    pub fn stamina_regen_mult(self) -> f64 {
        1.0 + 0.28 * self.stamina_regen_rate
    }

    pub fn hash_into(&self, h: &mut Fnv1a64) {
        if !self.is_default() {
            for v in self.to_array() {
                h.write_f64(v);
            }
        }
    }
}
pub const EN_GARDE_FRONT_OFFSET: f64 = 0.34;
pub const EN_GARDE_REAR_OFFSET: f64 = -0.32;
pub const EN_GARDE_STANCE_WIDTH: f64 = EN_GARDE_FRONT_OFFSET - EN_GARDE_REAR_OFFSET;

/// Computes the center en-garde `root_x` so the fencer's front foot (including toe) sits cleanly
/// behind the regulation `±EN_GARDE_X` (`±2.0 m`) line for any height and stance depth.
pub fn en_garde_center_root_x(facing: f64, height_m: f64, stance: StanceDepth) -> f64 {
    let hs = clamp(height_m, MIN_FENCER_HEIGHT_M, MAX_FENCER_HEIGHT_M) / DEFAULT_FENCER_HEIGHT_M;
    let front_off = match stance {
        StanceDepth::Duck => 0.44,
        StanceDepth::Deep => 0.40,
        StanceDepth::Standard => EN_GARDE_FRONT_OFFSET,
        StanceDepth::High => 0.28,
    };
    let toe_reach = (front_off + FOOT_LEN) * hs + 0.02;
    -facing * (EN_GARDE_X + toe_reach)
}

/// Minimum tap duration (seconds) so quick taps produce a crisp, fast step.
const MIN_STEP_HOLD_SECS: f64 = 0.055;
/// Minimum lunge hold duration (seconds) so quick Space taps produce a crisp half-lunge.
const MIN_LUNGE_HOLD_SECS: f64 = 0.060;
/// Window (seconds) after completing a step where reversing direction triggers a plant delay.
const REVERSAL_MEMORY_SECS: f64 = 0.22;

/// 32-byte aligned instanced bone record shared zero-copy with WebGPU WGSL.
///
/// `style` encodes `(team_offset + part_style)`:
/// - `0.0` / `10.0` = body skeleton (P1 / P2)
/// - `1.0` / `11.0` = sword arm (P1 / P2)
/// - `2.0` / `12.0` = blade & bell guard (P1 / P2)
/// - `3.0` / `13.0` = CoM plumb line / posture marker (P1 / P2)
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct BoneInstance {
    pub start: [f32; 3],
    pub radius: f32,
    pub end: [f32; 3],
    pub style: f32,
}

const _: () = assert!(core::mem::size_of::<BoneInstance>() == 32);

/// 16-byte aligned vertex for oriented wireframe prisms (e.g. upside-down trapezoidal torso).
/// Each torso prism consists of 8 vertices: `0..4` = waist ring (CCW), `4..8` = shoulder ring (CCW).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct PrismVertex {
    pub pos: [f32; 3],
    pub style: f32,
}

const _: () = assert!(core::mem::size_of::<PrismVertex>() == 16);

/// Tunable posture, CoM balance, and swing-penalty parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BalanceParams {
    /// Normalized CoM offset threshold `[0.2..0.9]` before balance penalties engage.
    pub stability_threshold: f64,
    /// Reactive angular momentum injection gain from sweeping blade/arm swings.
    pub swing_momentum_gain: f64,
    /// Recovery rate (1/s) pulling swing-induced CoM shift back to zero.
    pub swing_recovery_rate: f64,
    /// Maximum capability penalty at full off-balance (`0.45` = down to 55% lunge/parry).
    pub max_penalty: f64,
    /// Corps-à-corps grace window (seconds, default 0.200 s = 200 ms).
    pub corps_a_corps_grace_secs: f64,
}

impl Default for BalanceParams {
    fn default() -> Self {
        Self {
            stability_threshold: 0.55,
            swing_momentum_gain: 0.065,
            swing_recovery_rate: 4.0,
            max_penalty: 0.45,
            corps_a_corps_grace_secs: 0.200,
        }
    }
}

impl BalanceParams {
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_f64(self.stability_threshold);
        h.write_f64(self.swing_momentum_gain);
        h.write_f64(self.swing_recovery_rate);
        h.write_f64(self.max_penalty);
        h.write_f64(self.corps_a_corps_grace_secs);
    }
}

/// Tunable footwork & form parameters (editable live in the Phase 1 Form Sandbox).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FormParams {
    /// Step distance (m) for a quick short tap.
    pub min_step_size: f64,
    /// Step distance (m) for a full long-press sweeping step.
    pub max_step_size: f64,
    /// Key-hold duration (s) required to sweep from `min_step_size` to `max_step_size`.
    pub max_step_hold: f64,
    /// Plant-and-push delay (s) when reversing Advance <-> Retreat direction.
    pub direction_change_delay: f64,
    pub lunge_reach: f64,
    pub lunge_duration: f64,
    pub recover_duration: f64,
    pub fleche_speed: f64,
    pub fleche_duration: f64,
}

impl Default for FormParams {
    fn default() -> Self {
        Self {
            min_step_size: 0.18,
            max_step_size: 0.64,
            max_step_hold: 0.26,
            direction_change_delay: 0.065,
            lunge_reach: 0.78,
            lunge_duration: 0.28,
            recover_duration: 0.26,
            fleche_speed: 4.6,
            fleche_duration: 0.44,
        }
    }
}

impl FormParams {
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_f64(self.min_step_size);
        h.write_f64(self.max_step_size);
        h.write_f64(self.max_step_hold);
        h.write_f64(self.direction_change_delay);
        h.write_f64(self.lunge_reach);
        h.write_f64(self.lunge_duration);
        h.write_f64(self.recover_duration);
        h.write_f64(self.fleche_speed);
        h.write_f64(self.fleche_duration);
    }
}

/// Active footwork state of a fencer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FootworkState {
    EnGarde,
    /// Lead foot reaching outward; holding key longer extends into a larger sweeping step.
    StepReach {
        dir: f64,
        elapsed: f64,
        start_root_x: f64,
        start_front_x: f64,
        start_rear_x: f64,
    },
    /// Trailing foot snapping in to restore en-garde stance width.
    StepClose {
        dir: f64,
        progress: f64,
        duration: f64,
        start_root_x: f64,
        target_root_x: f64,
        start_front_x: f64,
        start_rear_x: f64,
        momentum_target: f64,
    },
    /// Weight-transfer plant when reversing Advance <-> Retreat direction.
    Planting {
        remaining: f64,
        next_dir: f64,
    },
    LungeDrive {
        elapsed: f64,
        depth: f64,
        anchor_rear_x: f64,
        start_root_x: f64,
        start_front_x: f64,
        balestra: bool,
    },
    LungeHold {
        hold_time: f64,
        depth: f64,
        anchor_rear_x: f64,
    },
    Recovering {
        progress: f64,
        duration: f64,
        depth: f64,
        start_root_x: f64,
        target_root_x: f64,
        start_front_x: f64,
        start_rear_x: f64,
        start_hip_y: f64,
        start_lean: f64,
        start_yaw: f64,
        reprise_forward: bool,
    },
    Fleche {
        timer: f64,
        stride_phase: f64,
    },
    /// Low-profile lateral leap (max 2 cm vertical lift, locked airborne trajectory, carries landing momentum).
    LeapAir {
        dir: f64,
        vx: f64,
        elapsed: f64,
        duration: f64,
        landing_mom: f64,
    },
}

impl FootworkState {
    pub fn label(self) -> &'static str {
        match self {
            Self::EnGarde => "En Garde",
            Self::StepReach { dir, .. } => {
                if dir > 0.0 {
                    "Advance (Reach)"
                } else {
                    "Retreat (Reach)"
                }
            }
            Self::StepClose { dir, .. } => {
                if dir > 0.0 {
                    "Advance (Close)"
                } else {
                    "Retreat (Close)"
                }
            }
            Self::Planting { .. } => "Direction Plant",
            Self::LungeDrive { balestra, .. } => {
                if balestra {
                    "Balestra Lunge"
                } else {
                    "Lunge"
                }
            }
            Self::LungeHold { .. } => "Lunge (Hold)",
            Self::Recovering {
                reprise_forward, ..
            } => {
                if reprise_forward {
                    "Reprise Recover"
                } else {
                    "Recover"
                }
            }
            Self::Fleche { .. } => "Fleche",
            Self::LeapAir { dir, .. } => {
                if dir > 0.0 {
                    "Leap Forward"
                } else {
                    "Leap Back"
                }
            }
        }
    }

    pub fn code(self) -> u8 {
        match self {
            Self::EnGarde => 0,
            Self::StepReach { .. } => 1,
            Self::StepClose { .. } => 2,
            Self::Planting { .. } => 3,
            Self::LungeDrive { .. } => 4,
            Self::LungeHold { .. } => 5,
            Self::Recovering { .. } => 6,
            Self::Fleche { .. } => 7,
            Self::LeapAir { .. } => 8,
        }
    }

    pub fn hash_into(self, h: &mut Fnv1a64) {
        h.write_u8(self.code());
        match self {
            Self::EnGarde => {}
            Self::StepReach {
                dir,
                elapsed,
                start_root_x,
                start_front_x,
                start_rear_x,
            } => {
                h.write_f64(dir);
                h.write_f64(elapsed);
                h.write_f64(start_root_x);
                h.write_f64(start_front_x);
                h.write_f64(start_rear_x);
            }
            Self::StepClose {
                dir,
                progress,
                duration,
                start_root_x,
                target_root_x,
                start_front_x,
                start_rear_x,
                momentum_target,
            } => {
                h.write_f64(dir);
                h.write_f64(progress);
                h.write_f64(duration);
                h.write_f64(start_root_x);
                h.write_f64(target_root_x);
                h.write_f64(start_front_x);
                h.write_f64(start_rear_x);
                if momentum_target != 0.0 {
                    h.write_f64(momentum_target);
                }
            }
            Self::Planting {
                remaining,
                next_dir,
            } => {
                h.write_f64(remaining);
                h.write_f64(next_dir);
            }
            Self::LungeDrive {
                elapsed,
                depth,
                anchor_rear_x,
                start_root_x,
                start_front_x,
                balestra,
            } => {
                h.write_f64(elapsed);
                h.write_f64(depth);
                h.write_f64(anchor_rear_x);
                h.write_f64(start_root_x);
                h.write_f64(start_front_x);
                if balestra {
                    h.write_u8(1);
                }
            }
            Self::LungeHold {
                hold_time,
                depth,
                anchor_rear_x,
            } => {
                h.write_f64(hold_time);
                h.write_f64(depth);
                h.write_f64(anchor_rear_x);
            }
            Self::Recovering {
                progress,
                duration,
                depth,
                start_root_x,
                target_root_x,
                start_front_x,
                start_rear_x,
                start_hip_y,
                start_lean,
                start_yaw,
                reprise_forward,
            } => {
                h.write_f64(progress);
                h.write_f64(duration);
                h.write_f64(depth);
                h.write_f64(start_root_x);
                h.write_f64(target_root_x);
                h.write_f64(start_front_x);
                h.write_f64(start_rear_x);
                h.write_f64(start_hip_y);
                h.write_f64(start_lean);
                h.write_f64(start_yaw);
                if reprise_forward {
                    h.write_u8(1);
                }
            }
            Self::Fleche {
                timer,
                stride_phase,
            } => {
                h.write_f64(timer);
                h.write_f64(stride_phase);
            }
            Self::LeapAir {
                dir,
                vx,
                elapsed,
                duration,
                landing_mom,
            } => {
                h.write_f64(dir);
                h.write_f64(vx);
                h.write_f64(elapsed);
                h.write_f64(duration);
                h.write_f64(landing_mom);
            }
        }
    }
}

/// Resolved 3D joint positions for a single fencer in world space.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SkeletonPose {
    pub pelvis: Vec3,
    pub chest: Vec3,
    pub neck: Vec3,
    pub head_top: Vec3,
    pub front_hip: Vec3,
    pub front_knee: Vec3,
    pub front_ankle: Vec3,
    pub front_toe: Vec3,
    pub rear_hip: Vec3,
    pub rear_knee: Vec3,
    pub rear_ankle: Vec3,
    pub rear_toe: Vec3,
    pub sword_shoulder: Vec3,
    pub sword_elbow: Vec3,
    pub sword_wrist: Vec3,
    pub off_shoulder: Vec3,
    pub off_elbow: Vec3,
    pub off_hand: Vec3,
    pub blade_tip: Vec3,
    /// Linear body height scale (`height_m / 1.80`); `0.0` defaults to `1.0` for legacy poses.
    pub body_scale: f64,
}

/// Full kinematic state of one fencer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FencerState {
    /// `+1.0` for P1 (left side facing `+X`), `-1.0` for P2 (right side facing `-X`).
    pub facing: f64,
    /// Center-of-hips X coordinate along the piste (meters).
    pub root_x: f64,
    /// Horizontal velocity along the piste (m/s, world `+X` frame).
    pub root_vx: f64,
    /// Lateral Z coordinate on the piste (meters).
    pub root_z: f64,
    /// Hip height above the piste floor (meters).
    pub hip_y: f64,
    /// Torso forward pitch lean (radians, positive leans toward opponent).
    pub torso_lean: f64,
    /// Torso yaw angle from facing direction (radians, ~1.02 rad = 58 deg sideways en garde).
    pub torso_yaw: f64,

    /// World X positions of front and rear ankles.
    pub front_foot_x: f64,
    pub rear_foot_x: f64,
    /// Vertical lift of each foot during stepping/lunging (meters).
    pub front_foot_lift: f64,
    pub rear_foot_lift: f64,

    /// Last completed step direction (`+1.0` advance, `-1.0` retreat, `0.0` none).
    pub last_step_dir: f64,
    /// Remaining time window (s) where an opposite-direction step triggers a plant delay.
    pub reversal_window: f64,

    /// v7 toggle for biomechanical footwork momentum, balestra hop-lunges, and reprise chains.
    /// Defaults to `true` for new v7+ matches; set `false` for bit-exact v1-v6 replay playback.
    pub momentum_enabled: bool,
    /// Toggle for close-quarters sword-arm binds and high-shoulder Prime (1) / Quinte (5) infighting
    /// retraction. Defaults to `true` for new matches; set `false` for bit-exact legacy replays.
    pub infighting_enabled: bool,
    /// Toggle for slewed infighting pose blends (~62.5 ms) that prevent 1-frame arm flicker.
    /// Defaults to `true` for new matches; set `false` for bit-exact pre-smooth `v8.1` replays.
    pub infighting_smooth_enabled: bool,
    /// Feature flag for realistic en-garde & high-line (6/4/3) arm/blade posture (default `false` so existing replays stay bit-exact).
    pub en_garde_v2_enabled: bool,
    /// Feature flag for relaxed modern off-hand arm poses & subtle movement-coupled shoulder rotations
    /// (default `false` so existing replays stay bit-exact).
    pub offhand_v2_enabled: bool,
    /// Weapon flag for Foil-specific posture under `en_garde_v2_enabled` / `offhand_v2_enabled`.
    pub is_foil: bool,
    /// Weapon flag for Sabre-specific off-hand posture under `offhand_v2_enabled`.
    pub is_sabre: bool,
    /// Deterministic phase clock for organic off-hand shoulder rotations under `offhand_v2_enabled`.
    pub off_arm_motion_time: f64,
    /// Smoothed movement energy `[0, 1]` scaling organic off-hand shoulder rotations under `offhand_v2_enabled`.
    pub off_arm_motion_energy: f64,
    /// v9 toggle for persistent bout-scale leg stamina (tiny +1.5% halt breath, slower burn/regen
    /// tuned for 5-touch vs. 15-touch arcs, and steep low-stamina footwork penalty below 35%/20%).
    /// Defaults to `true` for new matches; set `false` for bit-exact pre-v9 replays.
    pub persistent_stamina: bool,
    /// Toggle for lateral defensive/momentum leaps (`FootworkCmd::Leap`, 2 cm max lift, landing momentum + CoM penalty).
    /// Defaults to `true` for new matches; set `false` for bit-exact prior replays.
    pub leaps_enabled: bool,
    /// Toggle for elevated flèche stamina cost (`0.090`) and tuned leap cost (`0.025`) under persistent stamina.
    /// Defaults to `true` for new matches; set `false` for bit-exact v12 replays (`0.048` flèche, `0.030` leap).
    pub high_fleche_cost: bool,
    /// Toggle for allowing `FootworkCmd::Fleche` (`false` completely disables flèching).
    pub fleche_enabled: bool,
    /// Toggle for footwork v2: flèche 200 ms forward-lean windup + post-flèche defensive/cooldown penalty,
    /// variable-commitment check-balestra, and forward-leap broken-time balestra hop chaining.
    /// Defaults to `true` for new matches; set `false` for bit-exact prior replays.
    pub footwork_v2_enabled: bool,
    /// Remaining post-flèche (or mid-flèche parried) defensive/wrist recovery penalty timer (seconds).
    pub fleche_recovery_timer: f64,
    /// Remaining broken-time balestra hop window (seconds) after a forward leap or check-balestra.
    pub balestra_hop_window: f64,
    /// Continuous directional footwork momentum in `[-1.0, +1.0]` (`+1.0` forward march, `-1.0` retreat).
    pub footwork_momentum: f64,
    /// Previous tick's footwork command (used for rising-edge reprise detection).
    pub prev_footwork_cmd: FootworkCmd,

    /// Current footwork state machine.
    pub footwork: FootworkState,
    /// Cooldown before another lunge/fleche can start (seconds).
    pub action_cooldown: f64,

    /// Sword-arm extension ratio in `[0.0, 1.0]` (`0.0` = full torso retraction, `1.0` = straight arm).
    pub arm_extension: f64,
    /// Active guard line.
    pub guard_line: GuardLine,
    /// Smoothed guard line offsets (shoulder-relative vertical & lateral).
    pub line_y: f64,
    pub line_lat: f64,
    /// Smoothed wrist aim pitch/yaw (radians, Phase 1 reference rod; Phase 2 replaces with PD elastic blade).
    pub wrist_pitch: f64,
    pub wrist_yaw: f64,

    /// N-segment elastic blade physics and PD wrist controller.
    pub blade: BladeState,

    /// Mass-weighted 3D Center of Mass in world space (including reactive swing shift).
    pub com_world: Vec3,
    /// Reactive CoM shift induced by rapid sweeping blade/arm angular accelerations.
    pub swing_com_shift: Vec3,
    /// Accumulated destabilizing angular momentum energy from sustained wild swinging.
    pub swing_instability: f64,
    /// Normalized CoM offset relative to base of support (`0.0` = centered, `>= 1.0` = edge/outside).
    pub com_offset_ratio: f64,
    /// Active balance multipliers (`1.0` = fully stable, reduced when off-balance).
    pub lunge_mult: f64,
    pub parry_mult: f64,
    /// Deterministic tip precision jitter (radians) induced when swinging wildly off-balance.
    pub precision_jitter: f64,

    /// Cached world-space skeleton pose at start & end of current sub-step (for swept body CCD).
    pub prev_pose: SkeletonPose,
    pub pose: SkeletonPose,
    /// Dominant hand Z-reflection sign (`+1.0` = right-handed, `-1.0` = left-handed).
    pub handedness: f64,
    /// Discrete stance depth (`High` / `Standard` / `Deep`).
    pub stance: StanceDepth,
    /// Cooldown before reversing stance direction during active fencing (`1.0 s` window).
    pub stance_cooldown: f64,
    /// Direction of the current stance transition (`+1` going higher, `-1` going lower, `0` none).
    /// Continuing in the same direction is allowed within `stance_cooldown`; reversing is blocked.
    pub stance_change_dir: i8,
    /// Leg stamina in `[0.0, 1.0]`: burns during footwork (faster in Deep), recovers while still (fastest in High).
    pub leg_stamina: f64,
    /// True when this fencer is using a French grip Épée (longer reach, slightly softer control & bind torque).
    pub french_grip: bool,
    /// Per-fencer zero-sum weighted 6-stat profile.
    pub stats: FencerStats,
    /// Physical athlete height in meters (`[1.60, 2.05]`, default `1.80 m` so all prior builds remain bit-identical).
    /// Separate from the 60-point zero-sum `FencerStats`; drives allometric biomechanics ($s = H / 1.80$).
    pub height_m: f64,

    /// Organic procedural motion state (deterministic second-order springs, recoil & micro-motion).
    pub anim_time: f64,
    pub prev_root_vx: f64,
    pub hip_y_spring: SecondOrderSpring,
    pub torso_lean_spring: SecondOrderSpring,
    pub torso_yaw_spring: SecondOrderSpring,
    pub off_arm_spring: SecondOrderSpring,
    pub recoil_yaw_spring: SecondOrderSpring,
    pub recoil_shoulder_y_spring: SecondOrderSpring,
    pub head_y_spring: SecondOrderSpring,
    pub prev_arm_deflection: Vec3,
    pub bounce_offset_y: f64,
    /// Smoothed `[0.0, 1.0]` infighting retraction pose blends (slewed with `line_alpha`, ~62.5 ms
    /// time constant) to prevent 1-frame arm/elbow flicker when oscillating across guard lines.
    pub prime_infight_blend: f64,
    pub quinte_infight_blend: f64,
    pub duck_septime_blend: f64,
}

impl FencerState {
    /// Lateral Z-axis sign for this fencer (`+1.0` right / outside for P1 righty, reflected in Z for lefty).
    #[inline]
    pub fn lat_sign(&self) -> f64 {
        self.facing * self.handedness
    }

    /// Allometric linear height scale $s = H / 1.80\text{ m}$ (`1.0` at default `1.80 m`).
    #[inline]
    pub fn height_scale(&self) -> f64 {
        self.height_m / DEFAULT_FENCER_HEIGHT_M
    }

    /// Sets physical fencer height (clamped to `[1.60, 2.05] m`) and immediately updates posture,
    /// skeleton geometry, and blade attachment while keeping FIE weapon dimensions constant.
    pub fn set_height_m(&mut self, height_m: f64) -> f64 {
        let clamped = if height_m.is_finite() {
            clamp(height_m, MIN_FENCER_HEIGHT_M, MAX_FENCER_HEIGHT_M)
        } else {
            DEFAULT_FENCER_HEIGHT_M
        };
        if (self.height_m - clamped).abs() <= 1e-12 {
            return self.height_m;
        }
        self.height_m = clamped;
        let s = self.height_scale();
        self.hip_y = self.stance_hip_y();
        let (front_off, rear_off) = self.stance_foot_offsets();
        self.front_foot_x = clamp_piste_x(self.root_x + self.facing * front_off);
        self.rear_foot_x = clamp_piste_x(self.root_x + self.facing * rear_off);
        self.hip_y_spring.reset(self.hip_y);
        self.head_y_spring
            .reset(self.hip_y + (TORSO_LEN + NECK_LEN) * s);
        self.solve_skeleton();
        let root = self.blade_root_pos();
        self.blade
            .rebuild_nodes(self.facing, root + self.blade.arm_deflection);
        self.blade.prev_nodes = self.blade.nodes;
        self.blade.prev_wrist_pos = root;
        self.blade.prev_wrist_vel = Vec3::ZERO;
        self.pose.blade_tip = self.blade.tip();
        self.prev_pose = self.pose;
        self.update_balance(&BalanceParams::default(), 0.0);
        self.height_m
    }

    #[inline]
    pub fn stance_hip_y(&self) -> f64 {
        let base = match self.stance {
            StanceDepth::Duck => DUCK_STANCE_HIP_Y,
            StanceDepth::Deep => DEEP_STANCE_HIP_Y,
            StanceDepth::Standard => EN_GARDE_HIP_Y,
            StanceDepth::High => HIGH_STANCE_HIP_Y,
        };
        base * self.height_scale()
    }

    /// Base torso forward lean (radians) for the active stance.
    /// `Duck` pitches the torso forward to shrink the target silhouette during a quick parry-riposte.
    #[inline]
    pub fn stance_torso_lean(&self) -> f64 {
        match self.stance {
            StanceDepth::Duck => DUCK_STANCE_TORSO_LEAN,
            StanceDepth::Deep | StanceDepth::Standard | StanceDepth::High => EN_GARDE_TORSO_LEAN,
        }
    }

    #[inline]
    pub fn stance_foot_offsets(&self) -> (f64, f64) {
        let (f, r) = match self.stance {
            StanceDepth::Duck => (0.44, -0.42),
            StanceDepth::Deep => (0.40, -0.38),
            StanceDepth::Standard => (EN_GARDE_FRONT_OFFSET, EN_GARDE_REAR_OFFSET),
            StanceDepth::High => (0.28, -0.26),
        };
        let s = self.height_scale();
        (f * s, r * s)
    }

    /// Fatigue penalty ramp in `[0.0, 1.0]` (`0.0` when `leg_stamina >= 35%`, `1.0` at `0%`).
    #[inline]
    pub fn fatigue_ratio(&self) -> f64 {
        clamp(
            (STAMINA_PENALTY_THRESHOLD - self.leg_stamina) / STAMINA_PENALTY_THRESHOLD,
            0.0,
            1.0,
        )
    }

    /// v9 nonlinear low-stamina fatigue penalty in `[0.0, 1.0]`:
    /// `0.0` at `>= 35%`, `0.30` at `20%`, `0.65` at `10%`, `1.00` at `0%` (scales steeply below `20%`).
    #[inline]
    pub fn v9_fatigue_penalty(&self) -> f64 {
        let mild = clamp((STAMINA_PENALTY_THRESHOLD - self.leg_stamina) / 0.15, 0.0, 1.0);
        let severe = clamp((0.20 - self.leg_stamina) / 0.20, 0.0, 1.0);
        0.30 * mild + 0.70 * severe
    }

    /// Footwork speed multiplier from stance depth, fencer speed stat, and low-stamina penalty.
    /// Note: `Duck` is less for movement and more for a quick parry-riposte duck, so it is slower than `Deep`.
    #[inline]
    pub fn footwork_speed_mult(&self) -> f64 {
        let base = match self.stance {
            StanceDepth::Deep => 1.18,
            StanceDepth::Standard => 1.00,
            StanceDepth::Duck => 0.88,
            StanceDepth::High => 0.86,
        };
        let stamina_mult = if self.persistent_stamina {
            1.0 - 0.62 * self.v9_fatigue_penalty()
        } else {
            1.0 - 0.42 * self.fatigue_ratio()
        };
        base * self.stats.movement_speed_mult() * stamina_mult
    }

    /// Direction-change plant delay multiplier (lower = quicker reversals).
    /// Allometric reversal inertia scales delay by $s^{+1.10}$ (compact `+9.3%` faster, tall `-8.9%` slower).
    #[inline]
    pub fn direction_delay_mult(&self) -> f64 {
        let base = match self.stance {
            StanceDepth::Deep => 0.65,
            StanceDepth::Standard => 1.00,
            StanceDepth::Duck => 1.15,
            StanceDepth::High => 1.28,
        };
        let stamina_delay = if self.persistent_stamina {
            1.0 + 1.15 * self.v9_fatigue_penalty()
        } else {
            1.0 + 0.55 * self.fatigue_ratio()
        };
        (base / self.stats.direction_change_speed_mult())
            * pow_det(self.height_scale(), 1.10)
            * stamina_delay
    }

    /// Balance & blade-control multiplier from stance depth.
    /// `Duck` grants exceptional balance and blade control for parry-riposte actions.
    #[inline]
    pub fn stance_balance_mult(&self) -> f64 {
        match self.stance {
            StanceDepth::Duck => 1.28,
            StanceDepth::Deep => 1.12,
            StanceDepth::Standard => 1.00,
            StanceDepth::High => 0.90,
        }
    }

    /// v7 allometric momentum ramp rate (`s^-0.85`: compact `+7%` snappier, tall `-6%` gradual).
    #[inline]
    pub fn momentum_accel_rate(&self) -> f64 {
        pow_det(self.height_scale(), -0.85)
    }

    /// v7 allometric top-end momentum speed bonus at `|m| = 1.0` (`+35%` at 1.66m, `+40%` at 1.80m, `+45%` at 1.94m).
    #[inline]
    pub fn momentum_max_speed_bonus(&self) -> f64 {
        (1.40 * pow_det(self.height_scale(), 0.45) - 1.0).max(0.10)
    }

    /// v7 directional stride speed multiplier for a step in `dir` (`+1.0` advance / `-1.0` retreat).
    #[inline]
    pub fn momentum_speed_mult(&self, dir: f64) -> f64 {
        if !self.momentum_enabled {
            return 1.0;
        }
        let aligned = (self.footwork_momentum * dir).max(0.0);
        1.0 + self.momentum_max_speed_bonus() * aligned
    }

    /// v7 direction-change plant duration scaled by active momentum inertia.
    #[inline]
    fn effective_plant_delay(&self, base_delay: f64) -> f64 {
        if !self.momentum_enabled {
            return base_delay;
        }
        base_delay * (1.0 + 1.6 * self.footwork_momentum.abs())
    }

    /// Smoothly moves `footwork_momentum` toward `target` at `rate` (units/sec).
    #[inline]
    fn approach_momentum(&mut self, target: f64, rate: f64, dt: f64) {
        let eff_rate = if self.persistent_stamina && target.abs() > self.footwork_momentum.abs() {
            rate * (1.0 - 0.50 * self.v9_fatigue_penalty())
        } else {
            rate
        };
        let diff = target - self.footwork_momentum;
        let max_delta = (eff_rate * dt).max(0.0);
        if diff.abs() <= max_delta {
            self.footwork_momentum = clamp(target, -1.0, 1.0);
        } else {
            self.footwork_momentum = clamp(self.footwork_momentum + diff.signum() * max_delta, -1.0, 1.0);
        }
    }

    /// Available wrist torque multiplier from leg stamina (blade contact never drains stamina).
    #[inline]
    pub fn stamina_torque_mult(&self) -> f64 {
        1.0 - 0.45 * self.fatigue_ratio()
    }

    /// World-space blade root / bell guard attachment point.
    /// French grip Épée shifts the guard forward along the handle axis by `FRENCH_GRIP_REACH_BONUS` (+5.5 cm).
    #[inline]
    pub fn blade_root_pos(&self) -> Vec3 {
        if self.french_grip {
            self.pose.sword_wrist + self.blade.root_dir(self.facing).scale(FRENCH_GRIP_REACH_BONUS)
        } else {
            self.pose.sword_wrist
        }
    }

    /// Enables or disables French grip Épée handling and immediately refreshes blade placement.
    pub fn set_french_grip(&mut self, enabled: bool) {
        if self.french_grip == enabled {
            return;
        }
        self.french_grip = enabled;
        let root = self.blade_root_pos();
        self.blade
            .rebuild_nodes(self.facing, root + self.blade.arm_deflection);
        self.blade.prev_nodes = self.blade.nodes;
        self.blade.prev_wrist_pos = root;
        self.blade.prev_wrist_vel = Vec3::ZERO;
        self.pose.blade_tip = self.blade.tip();
        self.prev_pose = self.pose;
    }

    /// Allows setting stance depth before the referee starts action (zero cooldown, immediate posture update).
    pub fn set_pre_action_stance(&mut self, stance: StanceDepth) {
        if self.stance == stance {
            return;
        }
        self.stance = stance;
        self.stance_change_dir = 0;
        self.hip_y = self.stance_hip_y();
        self.torso_lean = self.stance_torso_lean();
        self.hip_y_spring.reset(self.hip_y);
        self.torso_lean_spring.reset(self.torso_lean);
        self.head_y_spring
            .reset(self.hip_y + (TORSO_LEN + NECK_LEN) * self.height_scale());
        let (f_off, r_off) = self.stance_foot_offsets();
        self.front_foot_x = clamp_piste_x(self.root_x + self.facing * f_off);
        self.rear_foot_x = clamp_piste_x(self.root_x + self.facing * r_off);
        self.solve_skeleton();
        let root = self.blade_root_pos();
        self.blade
            .rebuild_nodes(self.facing, root + self.blade.arm_deflection);
        self.blade.prev_nodes = self.blade.nodes;
        self.blade.prev_wrist_pos = root;
        self.blade.prev_wrist_vel = Vec3::ZERO;
        self.pose.blade_tip = self.blade.tip();
        self.prev_pose = self.pose;
    }

    /// Sets this fencer's dominant hand (`false` = right-handed `+1.0`, `true` = left-handed `-1.0`)
    /// and immediately mirrors skeleton and blade geometry across Z = 0.
    pub fn set_handedness(&mut self, left_handed: bool) {
        let h = if left_handed { -1.0 } else { 1.0 };
        self.handedness = h;
        self.blade.handedness = h;
        self.solve_skeleton();
        let root = self.blade_root_pos();
        self.blade
            .rebuild_nodes(self.facing, root + self.blade.arm_deflection);
        self.blade.prev_nodes = self.blade.nodes;
        self.blade.prev_wrist_pos = root;
        self.blade.prev_wrist_vel = Vec3::ZERO;
        self.pose.blade_tip = self.blade.tip();
        self.prev_pose = self.pose;
    }
    /// Creates a fencer in en-garde with the default 4-segment reference blade.
    pub fn new(facing: f64, start_x: f64) -> Self {
        Self::with_blade_segments(facing, start_x, crate::blade::DEFAULT_BLADE_SEGMENTS)
    }

    /// Creates a fencer in en-garde holding an `blade_segments`-segment elastic blade.
    pub fn with_blade_segments(facing: f64, start_x: f64, blade_segments: usize) -> Self {
        let (line_y, line_lat) = guard_line_offsets(GuardLine::Sixte);
        let mut f = Self {
            facing,
            handedness: 1.0,
            stance: StanceDepth::Standard,
            stance_cooldown: 0.0,
            stance_change_dir: 0,
            leg_stamina: 1.0,
            french_grip: false,
            stats: FencerStats::default(),
            height_m: DEFAULT_FENCER_HEIGHT_M,
            root_x: start_x,
            root_vx: 0.0,
            root_z: 0.0,
            hip_y: EN_GARDE_HIP_Y,
            torso_lean: 0.08,
            torso_yaw: 1.02,
            front_foot_x: start_x + facing * EN_GARDE_FRONT_OFFSET,
            rear_foot_x: start_x + facing * EN_GARDE_REAR_OFFSET,
            front_foot_lift: 0.0,
            rear_foot_lift: 0.0,
            last_step_dir: 0.0,
            reversal_window: 0.0,
            momentum_enabled: true,
            infighting_enabled: true,
            infighting_smooth_enabled: true,
            en_garde_v2_enabled: false,
            offhand_v2_enabled: false,
            is_foil: false,
            is_sabre: false,
            off_arm_motion_time: 0.0,
            off_arm_motion_energy: 0.0,
            persistent_stamina: true,
            leaps_enabled: true,
            high_fleche_cost: true,
            fleche_enabled: false,
            footwork_v2_enabled: true,
            fleche_recovery_timer: 0.0,
            balestra_hop_window: 0.0,
            footwork_momentum: 0.0,
            prev_footwork_cmd: FootworkCmd::Idle,
            footwork: FootworkState::EnGarde,
            action_cooldown: 0.0,
            arm_extension: 0.42,
            guard_line: GuardLine::Sixte,
            line_y,
            line_lat,
            wrist_pitch: 0.0,
            wrist_yaw: 0.0,
            blade: BladeState::with_segments(facing, Vec3::ZERO, 0.04, blade_segments),
            com_world: Vec3::new(start_x, 0.95, 0.0),
            swing_com_shift: Vec3::ZERO,
            swing_instability: 0.0,
            com_offset_ratio: 0.0,
            lunge_mult: 1.0,
            parry_mult: 1.0,
            precision_jitter: 0.0,
            prev_pose: SkeletonPose::default(),
            pose: SkeletonPose::default(),
            anim_time: 0.0,
            prev_root_vx: 0.0,
            hip_y_spring: SecondOrderSpring::new(EN_GARDE_HIP_Y),
            torso_lean_spring: SecondOrderSpring::new(0.08),
            torso_yaw_spring: SecondOrderSpring::new(1.02),
            off_arm_spring: SecondOrderSpring::new(0.0),
            recoil_yaw_spring: SecondOrderSpring::new(0.0),
            recoil_shoulder_y_spring: SecondOrderSpring::new(0.0),
            head_y_spring: SecondOrderSpring::new(EN_GARDE_HIP_Y + TORSO_LEN + NECK_LEN),
            prev_arm_deflection: Vec3::ZERO,
            bounce_offset_y: 0.0,
            prime_infight_blend: 0.0,
            quinte_infight_blend: 0.0,
            duck_septime_blend: 0.0,
        };
        f.solve_skeleton();
        f.prev_pose = f.pose;
        f.blade = BladeState::with_segments(facing, f.pose.sword_wrist, 0.04, blade_segments);
        f.pose.blade_tip = f.blade.tip();
        f.update_balance(&BalanceParams::default(), 0.0);
        f
    }

    /// Steps fencer kinematics, CoM balance, and elastic blade physics by `dt` (480 Hz sub-step).
    /// Initializes the blade upright (nearly perpendicular to the ground, `~73°`) for Sabre en-garde.
    pub fn set_sabre_en_garde(&mut self) {
        let upright_pitch = 1.28;
        self.wrist_pitch = upright_pitch;
        self.solve_skeleton();
        self.blade.root_pitch = upright_pitch;
        self.blade.root_omega_pitch = 0.0;
        self.blade.rebuild_nodes(self.facing, self.pose.sword_wrist);
        self.blade.prev_nodes = self.blade.nodes;
        self.blade.prev_wrist_pos = self.pose.sword_wrist;
        self.blade.prev_wrist_vel = Vec3::ZERO;
        self.pose.blade_tip = self.blade.tip();
        self.prev_pose = self.pose;
    }

    /// Weapon-specific en-garde torso/hip yaw (0 = square to opponent, pi/2 = strict side profile).
    /// Under `en_garde_v2_enabled`:
    /// - Épée: `1.12 rad` (~64° tighter profile for reach & narrow whole-body target)
    /// - Foil: `0.94 rad` (~54° balanced 3/4 stance protecting lamé with free shoulder mobility)
    /// - Sabre: `0.76 rad` (~43.5° open athletic 3/4 stance for explosive linear blitz footwork)
    #[inline]
    fn en_garde_base_yaw(&self, is_sabre: bool) -> f64 {
        if !self.en_garde_v2_enabled {
            return 1.02;
        }
        if is_sabre {
            0.76
        } else if self.is_foil {
            0.94
        } else {
            1.12
        }
    }

    /// Snap-initializes the fencer into the `en_garde_v2` posture so `MatchPhase::Ready`
    /// (before "Fence!") matches the active en-garde stance with zero transition pop.
    pub fn apply_en_garde_v2_pose(&mut self, is_sabre: bool) {
        if !self.en_garde_v2_enabled {
            return;
        }
        // Weapon-specific hip/torso profile & upright stacked spine
        let eg_yaw = self.en_garde_base_yaw(is_sabre);
        let eg_lean = if is_sabre { 0.04 } else { 0.06 };
        self.torso_yaw = eg_yaw;
        self.torso_yaw_spring.reset(eg_yaw);
        self.torso_lean = eg_lean;
        self.torso_lean_spring.reset(eg_lean);
        // Épée holds a slightly longer neutral guard (0.56) to threaten the forearm/hand; Foil & Sabre stay at 0.50.
        self.arm_extension = if !is_sabre && !self.is_foil { 0.56 } else { 0.50 };
        let (ly_raw, llat_raw) = guard_line_offsets(self.guard_line);
        // Tighter outside guard alignment so the bell guard shields the forearm without chicken-winging
        self.line_lat = match self.guard_line {
            GuardLine::Sixte => if self.is_foil { 0.12 } else { 0.13 },
            GuardLine::Tierce => 0.15,
            GuardLine::Quarte => -0.13,
            _ => llat_raw,
        };
        let (pitch, yaw) = if is_sabre {
            self.line_y = ly_raw - 0.29; // Tierce (+0.04) -> -0.25m: forearm parallel to piste at lower-rib height
            (1.18, -0.05)                // Upright (~68°), slightly forward-threatening & angled toward centerline
        } else if self.is_foil {
            self.line_y = ly_raw - 0.23; // Sixte (+0.02) -> -0.21m: low flat forearm
            (0.43, -0.06)                // ~24.6° upward (+7.4° above Épée), point aimed at opponent's centerline
        } else {
            self.line_y = ly_raw - 0.24; // Sixte (+0.02) -> -0.22m: forearm nearly parallel to piste behind bell guard
            (0.30, -0.06)                // ~17.2° upward, point aimed at opponent's centerline
        };
        self.wrist_pitch = pitch;
        self.wrist_yaw = yaw;
        self.solve_skeleton();
        self.blade.root_pitch = pitch;
        self.blade.root_yaw = yaw;
        self.blade.root_omega_pitch = 0.0;
        self.blade.root_omega_yaw = 0.0;
        self.blade.rebuild_nodes(self.facing, self.pose.sword_wrist);
        self.blade.prev_nodes = self.blade.nodes;
        self.blade.prev_wrist_pos = self.pose.sword_wrist;
        self.blade.prev_wrist_vel = Vec3::ZERO;
        self.pose.blade_tip = self.blade.tip();
        self.prev_pose = self.pose;
    }

    pub fn step(
        &mut self,
        input: InputState,
        params: &FormParams,
        blade_params: &BladeParams,
        balance_params: &BalanceParams,
        rng_salt: u64,
        dt: f64,
    ) {
        self.step_for_weapon(
            input,
            params,
            blade_params,
            balance_params,
            rng_salt,
            dt,
            false,
        );
    }

    /// Weapon-aware 480 Hz fencer step (`is_sabre = true` enables upright Sabre en-garde posture).
    #[allow(clippy::too_many_arguments)]
    pub fn step_for_weapon(
        &mut self,
        input: InputState,
        params: &FormParams,
        blade_params: &BladeParams,
        balance_params: &BalanceParams,
        rng_salt: u64,
        dt: f64,
        is_sabre: bool,
    ) {
        self.action_cooldown = (self.action_cooldown - dt).max(0.0);
        self.fleche_recovery_timer = (self.fleche_recovery_timer - dt).max(0.0);
        self.balestra_hop_window = (self.balestra_hop_window - dt).max(0.0);
        self.stance_cooldown = (self.stance_cooldown - dt).max(0.0);
        if self.stance_cooldown <= 0.0 {
            self.stance_change_dir = 0;
        }
        self.reversal_window = (self.reversal_window - dt).max(0.0);
        if self.reversal_window <= 0.0 {
            self.last_step_dir = 0.0;
        }
        self.guard_line = input.line;
        self.prev_pose = self.pose;

        // Stance depth change: disallowed mid-step (only in EnGarde).
        // Rate-limited to once per second for starting/reversing direction, while allowing
        // continuous multi-tier transitions in the same direction (up or down) within that second.
        if input.stance != self.stance && matches!(self.footwork, FootworkState::EnGarde) {
            let req_dir = (input.stance.tier() - self.stance.tier()).signum();
            if self.stance_cooldown <= 0.0 {
                self.stance = input.stance;
                self.stance_cooldown = STANCE_COOLDOWN_SECS;
                self.stance_change_dir = req_dir;
            } else if self.stance_change_dir == req_dir {
                self.stance = input.stance;
            }
        }

        // Leg stamina: slowed bout-scale drain & regen so early overuse carries into late-bout fatigue.
        // Burns while moving (fastest in Duck, then Deep), recovers slowly while standing still
        // (fastest in High; holding the extreme Duck crouch slowly drains stamina even while still).
        // Allometric scaling: stamina burn scales as s^+0.75, regen as s^-0.45.
        // Blade contact and binds never consume leg stamina.
        let hs = self.height_scale();
        let burn_mult = self.stats.stamina_burn_mult() * pow_det(hs, 0.75);
        let regen_mult = self.stats.stamina_regen_mult() * pow_det(hs, -0.45);
        if self.persistent_stamina {
            // v9 Persistent Stamina: tuned for a real 5-touch vs. 15-touch bout arc.
            // - Stationary recovery: +2.0%/s Standard (~1.5-2.5%/s), +5.0%/s High (~4-6%/s),
            //   +0.6%/s Deep, -3.2%/s Duck (all scaled by stamina stat & height allometry).
            // - Active burn: ~6-10% net loss per hard exchange (~1.5-2.5s footwork + lunge),
            //   pushing aggressive fencers below 25-30% by touch 10-12 of a 15-touch bout.
            match self.footwork {
                FootworkState::EnGarde => {
                    let net_rate = match self.stance {
                        StanceDepth::High => 0.050 * regen_mult,
                        StanceDepth::Standard => 0.020 * regen_mult,
                        StanceDepth::Deep => 0.006 * regen_mult,
                        StanceDepth::Duck => -0.032 * burn_mult,
                    };
                    self.leg_stamina = clamp(self.leg_stamina + net_rate * dt, 0.0, 1.0);
                }
                FootworkState::LungeDrive { .. } | FootworkState::Fleche { .. } => {
                    let drain_rate = match self.stance {
                        StanceDepth::Duck => 0.120,
                        StanceDepth::Deep => 0.085,
                        StanceDepth::Standard => 0.052,
                        StanceDepth::High => 0.030,
                    } * burn_mult;
                    self.leg_stamina = (self.leg_stamina - drain_rate * dt).max(0.0);
                }
                _ => {
                    let mut drain_rate = match self.stance {
                        StanceDepth::Duck => 0.080,
                        StanceDepth::Deep => 0.035,
                        StanceDepth::Standard => 0.013,
                        StanceDepth::High => 0.006,
                    } * burn_mult;
                    if self.momentum_enabled && self.footwork_momentum.abs() > 0.50 {
                        let excess = clamp((self.footwork_momentum.abs() - 0.50) / 0.50, 0.0, 1.0);
                        drain_rate *= 1.0 + 0.30 * excess;
                    }
                    self.leg_stamina = (self.leg_stamina - drain_rate * dt).max(0.0);
                }
            }
        } else {
            match self.footwork {
                FootworkState::EnGarde => {
                    let net_rate = match self.stance {
                        StanceDepth::High => 0.065 * regen_mult,
                        StanceDepth::Standard => 0.035 * regen_mult,
                        StanceDepth::Deep => 0.012 * regen_mult,
                        StanceDepth::Duck => -0.055 * burn_mult,
                    };
                    self.leg_stamina = clamp(self.leg_stamina + net_rate * dt, 0.0, 1.0);
                }
                FootworkState::LungeDrive { .. } | FootworkState::Fleche { .. } => {
                    let drain_rate = match self.stance {
                        StanceDepth::Duck => 0.26,
                        StanceDepth::Deep => 0.18,
                        StanceDepth::Standard => 0.10,
                        StanceDepth::High => 0.06,
                    } * burn_mult;
                    self.leg_stamina = (self.leg_stamina - drain_rate * dt).max(0.0);
                }
                _ => {
                    let mut drain_rate = match self.stance {
                        StanceDepth::Duck => 0.22,
                        StanceDepth::Deep => 0.14,
                        StanceDepth::Standard => 0.065,
                        StanceDepth::High => 0.032,
                    } * burn_mult;
                    if self.momentum_enabled && self.footwork_momentum.abs() > 0.50 {
                        let excess = clamp((self.footwork_momentum.abs() - 0.50) / 0.50, 0.0, 1.0);
                        drain_rate *= 1.0 + 0.30 * excess;
                    }
                    self.leg_stamina = (self.leg_stamina - drain_rate * dt).max(0.0);
                }
            }
        }

        // Apply stance depth + low-stamina + allometric height multipliers to effective footwork parameters:
        // - Stride & lunge reach scale as s^1.00
        // - Step cadence scales as s^-0.65 (max_step_hold * s^0.65) -> linear speed = stride/time = s^+0.35
        // - First-step / lunge accel & recovery durations scale as s^+0.85 (compact +7.1% quicker)
        // - Flèche top linear speed scales as s^+0.35
        let min_speed_floor = if self.persistent_stamina { 0.28 } else { 0.35 };
        let speed_mult = self.footwork_speed_mult().max(min_speed_floor);
        let accel_dur_scale = pow_det(hs, 0.85);
        let mut eff_params = *params;
        eff_params.min_step_size = params.min_step_size * hs;
        eff_params.max_step_size = params.max_step_size * hs;
        eff_params.lunge_reach = params.lunge_reach * hs;
        eff_params.direction_change_delay = params.direction_change_delay * self.direction_delay_mult();
        eff_params.max_step_hold = (params.max_step_hold / speed_mult) * pow_det(hs, 0.65);
        eff_params.lunge_duration = (params.lunge_duration / speed_mult) * accel_dur_scale;
        eff_params.recover_duration = (params.recover_duration / speed_mult) * accel_dur_scale;
        eff_params.fleche_speed = params.fleche_speed * speed_mult * pow_det(hs, 0.35);
        let params = &eff_params;
        let base_hip_y = self.stance_hip_y();
        let base_lean = if self.en_garde_v2_enabled && self.stance == StanceDepth::Standard {
            if is_sabre { 0.04 } else { 0.06 }
        } else {
            self.stance_torso_lean()
        };
        let base_yaw_eg = self.en_garde_base_yaw(is_sabre);
        let (stance_front_off, stance_rear_off) = self.stance_foot_offsets();
        let noise_seed: u64 = 0x9E37_79B9_7F4A_7C15;
        self.anim_time += dt;

        // Target pelvis & torso posture produced by footwork state machine, then filtered
        // through second-order spring dynamics for organic weight, anticipation, and settle.
        let mut target_hip_y = base_hip_y;
        let mut target_lean = base_lean;
        let mut target_yaw = base_yaw_eg;

        // 1. Update footwork state machine
        match self.footwork {
            FootworkState::EnGarde => {
                self.step_en_garde(input.footwork, params, dt);
            }
            FootworkState::Planting {
                mut remaining,
                next_dir,
            } => {
                if self.try_start_explosive(input.footwork) {
                    // Immediate lunge/flèche burst out of a plant
                } else {
                    remaining -= dt;
                    if self.momentum_enabled {
                        // Brief braking deceleration slide instead of instantaneous snap to 0
                        let slide_dx = self.root_vx * dt;
                        if slide_dx.abs() > 1e-9 {
                            let next_root = clamp_piste_x(self.root_x + slide_dx);
                            let actual_dx = next_root - self.root_x;
                            self.root_x = next_root;
                            self.front_foot_x = clamp_piste_x(self.front_foot_x + actual_dx);
                            self.rear_foot_x = clamp_piste_x(self.rear_foot_x + actual_dx);
                        }
                        self.root_vx *= clamp(1.0 - 14.0 * dt, 0.0, 1.0);
                        self.footwork_momentum *= clamp(1.0 - 10.0 * dt, 0.0, 1.0);
                    } else {
                        self.root_vx *= clamp(1.0 - 24.0 * dt, 0.0, 1.0);
                    }
                    let settle_alpha = clamp(24.0 * dt, 0.0, 1.0);
                    self.front_foot_lift += (0.0 - self.front_foot_lift) * settle_alpha;
                    self.rear_foot_lift += (0.0 - self.rear_foot_lift) * settle_alpha;
                    // Athletic weight-load knee dip during the direction-change plant
                    target_hip_y = base_hip_y - 0.032;
                    target_lean = base_lean;

                    if remaining <= 0.0 {
                        self.last_step_dir = 0.0;
                        self.reversal_window = 0.0;
                        if self.momentum_enabled {
                            self.footwork_momentum = 0.0;
                        }
                        self.footwork = FootworkState::StepReach {
                            dir: next_dir,
                            elapsed: 0.0,
                            start_root_x: self.root_x,
                            start_front_x: self.front_foot_x,
                            start_rear_x: self.rear_foot_x,
                        };
                    } else {
                        self.footwork = FootworkState::Planting {
                            remaining,
                            next_dir,
                        };
                    }
                }
            }
            FootworkState::StepReach {
                dir,
                mut elapsed,
                start_root_x,
                start_front_x,
                start_rear_x,
            } => {
                if self.try_start_explosive(input.footwork) {
                    // Cancel step cleanly into Lunge / Balestra / Flèche
                } else {
                    let cmd_dir = step_cmd_dir(input.footwork);
                    // Immediate check-step reversal if opposite direction is pressed
                    if cmd_dir != 0.0 && (cmd_dir - dir).abs() > 0.5 {
                        let plant_dur = self.effective_plant_delay(params.direction_change_delay);
                        if plant_dur > 1e-4 {
                            self.footwork = FootworkState::Planting {
                                remaining: plant_dur,
                                next_dir: cmd_dir,
                            };
                        } else {
                            self.footwork = FootworkState::StepReach {
                                dir: cmd_dir,
                                elapsed: 0.0,
                                start_root_x: self.root_x,
                                start_front_x: self.front_foot_x,
                                start_rear_x: self.rear_foot_x,
                            };
                        }
                    } else {
                        let mom_mult = self.momentum_speed_mult(dir);
                        elapsed += dt * mom_mult;
                        let dir_scale = if dir > 0.0 { 1.0 } else { 0.92 };
                        let min_d = params.min_step_size * dir_scale;
                        let max_d = params.max_step_size.max(params.min_step_size) * dir_scale;
                        let max_hold = params.max_step_hold.max(MIN_STEP_HOLD_SECS + 0.04);

                        let hold_t = clamp(
                            (elapsed - MIN_STEP_HOLD_SECS) / (max_hold - MIN_STEP_HOLD_SECS),
                            0.0,
                            1.0,
                        );
                        if self.momentum_enabled {
                            let accel = self.momentum_accel_rate();
                            if hold_t >= 0.35 {
                                let gear_mag = lerp(0.50, 1.00, clamp((hold_t - 0.35) / 0.20, 0.0, 1.0));
                                self.approach_momentum(dir * gear_mag, 1.85 * accel, dt);
                            } else if self.footwork_momentum * dir < 0.50 {
                                // Build toward agile +/-0.50 gear; do not brake mid-reach before hold_t is known
                                self.approach_momentum(dir * 0.50, 1.85 * accel, dt);
                            }
                        }
                        let reach_dist = if elapsed <= MIN_STEP_HOLD_SECS {
                            let tap_t = clamp(elapsed / MIN_STEP_HOLD_SECS, 0.0, 1.0);
                            min_d * smoothstep(tap_t)
                        } else {
                            // Smoothly sweep outward while the key remains held
                            lerp(min_d, max_d, smoothstep(hold_t))
                        };

                        let prev_x = self.root_x;
                        let hip_shift = reach_dist * 0.50;
                        self.root_x = clamp_piste_x(start_root_x + self.facing * dir * hip_shift);
                        self.root_vx = (self.root_x - prev_x) / dt;

                        let lift_p = clamp(elapsed / max_hold, 0.0, 1.0);
                        let (sin_lift, _) = sin_cos_det(lift_p * core::f64::consts::PI);
                        let lift_mod = 1.0
                            + 0.14 * smooth_noise_1d(self.anim_time * 2.9, noise_seed ^ 0x3333)
                            + clamp(self.root_vx.abs() * 0.055, 0.0, 0.16);
                        let lift_h = 0.052 * lift_mod * sin_lift.max(0.0);

                        if dir > 0.0 {
                            self.front_foot_x =
                                clamp_piste_x(start_front_x + self.facing * reach_dist);
                            self.rear_foot_x = start_rear_x;
                            self.front_foot_lift = lift_h;
                            self.rear_foot_lift = 0.0;
                        } else {
                            self.rear_foot_x =
                                clamp_piste_x(start_rear_x - self.facing * reach_dist);
                            self.front_foot_x = start_front_x;
                            self.rear_foot_lift = lift_h;
                            self.front_foot_lift = 0.0;
                        }

                        // Hips drop slightly deeper during long sweeping steps to keep leg reach authentic
                        target_hip_y = lerp(base_hip_y - 0.015 * hs, (base_hip_y - 0.12 * hs).max(0.58 * hs), hold_t);
                        target_lean = base_lean + dir * lerp(0.03, 0.09, hold_t);
                        target_yaw = base_yaw_eg;

                        let still_holding = (cmd_dir - dir).abs() < 0.5 && cmd_dir != 0.0;
                        let finished_reach = (elapsed >= MIN_STEP_HOLD_SECS && !still_holding)
                            || elapsed >= max_hold;

                        if finished_reach {
                            let target_root =
                                clamp_piste_x(start_root_x + self.facing * dir * reach_dist);
                            let close_dur = lerp(0.08, 0.16, hold_t) * accel_dur_scale;
                            let momentum_target = if self.momentum_enabled {
                                let gear_mag = if hold_t < 0.35 {
                                    0.50
                                } else if hold_t >= 0.55 {
                                    1.00
                                } else {
                                    lerp(0.50, 1.00, (hold_t - 0.35) / 0.20)
                                };
                                dir * gear_mag
                            } else {
                                0.0
                            };
                            self.footwork = FootworkState::StepClose {
                                dir,
                                progress: 0.0,
                                duration: close_dur,
                                start_root_x: self.root_x,
                                target_root_x: target_root,
                                start_front_x: self.front_foot_x,
                                start_rear_x: self.rear_foot_x,
                                momentum_target,
                            };
                        } else {
                            self.footwork = FootworkState::StepReach {
                                dir,
                                elapsed,
                                start_root_x,
                                start_front_x,
                                start_rear_x,
                            };
                        }
                    }
                }
            }
            FootworkState::StepClose {
                dir,
                mut progress,
                duration,
                start_root_x,
                target_root_x,
                start_front_x,
                start_rear_x,
                momentum_target,
            } => {
                if self.try_start_explosive(input.footwork) {
                    // Cancel close cleanly into Lunge / Balestra / Flèche
                } else {
                    let cmd_dir = step_cmd_dir(input.footwork);
                    if cmd_dir != 0.0 && (cmd_dir - dir).abs() > 0.5 {
                        let plant_dur = self.effective_plant_delay(params.direction_change_delay);
                        if plant_dur > 1e-4 {
                            self.footwork = FootworkState::Planting {
                                remaining: plant_dur,
                                next_dir: cmd_dir,
                            };
                        } else {
                            self.footwork = FootworkState::StepReach {
                                dir: cmd_dir,
                                elapsed: 0.0,
                                start_root_x: self.root_x,
                                start_front_x: self.front_foot_x,
                                start_rear_x: self.rear_foot_x,
                            };
                        }
                    } else {
                        let mom_mult = self.momentum_speed_mult(dir);
                        if self.momentum_enabled {
                            let accel = self.momentum_accel_rate();
                            // Active gather/brake bleeds excess momentum quickly when a short step follows sweeping strides
                            let is_gathering = (self.footwork_momentum * dir) > (momentum_target * dir) + 1e-4;
                            let rate = if is_gathering { 2.8 * accel } else { 1.85 * accel };
                            self.approach_momentum(momentum_target, rate, dt);
                        }
                        progress += (dt * mom_mult) / duration.max(0.05);
                        let p = clamp(progress, 0.0, 1.0);
                        let s = smoothstep(p);

                        let prev_x = self.root_x;
                        self.root_x = lerp(start_root_x, target_root_x, s);
                        self.root_vx = (self.root_x - prev_x) / dt;

                        let end_front =
                            clamp_piste_x(target_root_x + self.facing * stance_front_off);
                        let end_rear =
                            clamp_piste_x(target_root_x + self.facing * stance_rear_off);
                        self.front_foot_x = lerp(start_front_x, end_front, s);
                        self.rear_foot_x = lerp(start_rear_x, end_rear, s);

                        let (sin_lift, _) = sin_cos_det(p * core::f64::consts::PI);
                        let trail_mod = 1.0
                            + 0.14 * smooth_noise_1d(self.anim_time * 3.3, noise_seed ^ 0x5555)
                            + clamp(self.root_vx.abs() * 0.05, 0.0, 0.15);
                        let trail_lift = 0.038 * trail_mod * sin_lift.max(0.0);
                        if dir > 0.0 {
                            self.front_foot_lift = 0.0;
                            self.rear_foot_lift = trail_lift;
                        } else {
                            self.front_foot_lift = trail_lift;
                            self.rear_foot_lift = 0.0;
                        }

                        target_hip_y = base_hip_y;
                        target_lean = base_lean;
                        target_yaw = base_yaw_eg;

                        if progress >= 1.0 {
                            self.front_foot_lift = 0.0;
                            self.rear_foot_lift = 0.0;
                            self.root_vx = 0.0;
                            self.last_step_dir = dir;
                            self.reversal_window = REVERSAL_MEMORY_SECS;
                            self.footwork = FootworkState::EnGarde;
                        } else {
                            self.footwork = FootworkState::StepClose {
                                dir,
                                progress,
                                duration,
                                start_root_x,
                                target_root_x,
                                start_front_x,
                                start_rear_x,
                                momentum_target,
                            };
                        }
                    }
                }
            }
            FootworkState::LungeDrive {
                mut elapsed,
                depth: _,
                anchor_rear_x,
                start_root_x,
                start_front_x,
                balestra,
            } => {
                // Balestra hop-lunge: +12% initial drive speed, +10% reach, slight vertical hip hop
                let drive_speed_scale = if balestra { 1.12 } else { 1.0 };
                let reach_scale = if balestra { 1.10 } else { 1.0 };
                let max_dur = (params.lunge_duration / drive_speed_scale)
                    .max(MIN_LUNGE_HOLD_SECS + 0.05);
                elapsed += dt;
                if self.momentum_enabled {
                    self.footwork_momentum *= clamp(1.0 - 2.0 * dt, 0.0, 1.0);
                }
                let p = clamp(elapsed / max_dur, 0.0, 1.0);
                // Cubic ease-out gives snappy burst on tap and deeper forward-CoM commitment on hold
                let depth = 1.0 - (1.0 - p) * (1.0 - p) * (1.0 - p);

                // Foot spread caps at a realistic athletic stride (~72% of lunge_reach * lunge_mult);
                // off-balance CoM degrades lunge reach & drive acceleration.
                let effective_lunge_reach = params.lunge_reach * self.lunge_mult * reach_scale;
                let foot_progress = clamp(depth / 0.75, 0.0, 1.0);
                let foot_spread = effective_lunge_reach * 0.72 * smoothstep(foot_progress);
                self.front_foot_x = clamp_piste_x(start_front_x + self.facing * foot_spread);

                // Rear foot stays planted on a standard lunge, or hops forward ~12 cm during the
                // initial 35% hop phase of a Balestra before planting to anchor the lunge drive.
                let (rear_planted_x, balestra_hop) = if balestra {
                    let hop_p = clamp(p / 0.35, 0.0, 1.0);
                    let hop_x = clamp_piste_x(anchor_rear_x + self.facing * (0.12 * hs) * smoothstep(hop_p));
                    let hop_lift = if p < 0.35 {
                        let (sin_hop, _) = sin_cos_det(hop_p * core::f64::consts::PI);
                        sin_hop.max(0.0)
                    } else {
                        0.0
                    };
                    (hop_x, hop_lift)
                } else {
                    (anchor_rear_x, 0.0)
                };
                self.rear_foot_x = rear_planted_x;
                self.rear_foot_lift = 0.045 * hs * balestra_hop;
                let desired_hip_travel = effective_lunge_reach * 0.78 * depth;
                let max_root_from_rear = 0.76 * hs * reach_scale;
                let max_root_x = rear_planted_x + self.facing * max_root_from_rear;
                // Allow hips/CoM to drive close over the front foot on deep lunges for sharper front-knee bend
                let front_cap_x = self.front_foot_x - self.facing * (0.06 * hs);
                let unclamped_target_root = start_root_x + self.facing * desired_hip_travel;
                let target_root = if self.facing > 0.0 {
                    clamp_piste_x(unclamped_target_root.min(max_root_x).min(front_cap_x))
                } else {
                    clamp_piste_x(unclamped_target_root.max(max_root_x).max(front_cap_x))
                };

                let prev_x = self.root_x;
                self.root_x = target_root;
                self.root_vx = (self.root_x - prev_x) / dt;

                let (sin_lift, _) = sin_cos_det(foot_progress * core::f64::consts::PI);
                self.front_foot_lift = (0.08 * hs * sin_lift.max(0.0)) + 0.03 * hs * balestra_hop;

                // Deep lunges sink pelvis into a deep front-loaded squat (0.84 m -> 0.46 m * hs) with forward CoM lean
                let d_smooth = smoothstep(depth);
                target_hip_y = lerp(base_hip_y, 0.46 * hs, d_smooth) + 0.065 * hs * balestra_hop;
                target_lean = lerp(base_lean, base_lean.max(0.36), d_smooth);
                target_yaw = lerp(base_yaw_eg, (base_yaw_eg + 0.08).min(1.22), d_smooth);

                let still_holding = input.footwork == FootworkCmd::Lunge;
                let check_balestra_abort =
                    self.footwork_v2_enabled && balestra && !still_holding && elapsed >= 0.055 && p < 0.40;
                let finished_drive =
                    (elapsed >= MIN_LUNGE_HOLD_SECS && !still_holding) || elapsed >= max_dur;

                if check_balestra_abort {
                    // Short check-balestra: crisp hop-stop into EnGarde without committing to
                    // LungeHold, preserving forward momentum & a brief hop window to draw a
                    // parry/counter or fire a second-intention lunge/retreat.
                    self.footwork = FootworkState::EnGarde;
                    self.root_vx = 0.0;
                    self.front_foot_lift = 0.0;
                    self.rear_foot_lift = 0.0;
                    self.action_cooldown = 0.06;
                    if self.momentum_enabled {
                        self.footwork_momentum = self.footwork_momentum.max(0.55);
                    }
                    self.balestra_hop_window = 0.20;
                } else if finished_drive {
                    self.footwork = FootworkState::LungeHold {
                        hold_time: 0.0,
                        depth,
                        anchor_rear_x: rear_planted_x,
                    };
                    self.root_vx = 0.0;
                    self.front_foot_lift = 0.0;
                    self.rear_foot_lift = 0.0;
                } else {
                    self.footwork = FootworkState::LungeDrive {
                        elapsed,
                        depth,
                        anchor_rear_x,
                        start_root_x,
                        start_front_x,
                        balestra,
                    };
                }
            }
            FootworkState::LungeHold {
                mut hold_time,
                depth,
                anchor_rear_x,
            } => {
                hold_time += dt;
                self.root_vx = 0.0;
                if self.momentum_enabled {
                    self.footwork_momentum *= clamp(1.0 - 5.0 * dt, 0.0, 1.0);
                    if self.footwork_momentum.abs() < 1e-4 {
                        self.footwork_momentum = 0.0;
                    }
                }
                let d_smooth = smoothstep(depth);
                target_hip_y = lerp(base_hip_y, 0.46 * hs, d_smooth);
                target_lean = lerp(base_lean, base_lean.max(0.36), d_smooth);
                target_yaw = lerp(base_yaw_eg, (base_yaw_eg + 0.08).min(1.22), d_smooth);
                self.front_foot_lift = 0.0;
                self.rear_foot_lift = 0.0;

                // v7 Reprise: pressing Lunge (fresh rising edge or Advance -> Lunge) pulls rear foot
                // forward to the front foot and immediately chains a second lunge.
                let wants_reprise = self.momentum_enabled
                    && input.footwork == FootworkCmd::Lunge
                    && self.prev_footwork_cmd != FootworkCmd::Lunge;

                // Shallow lunges bounce back faster; deep front-loaded lunges commit longer
                let auto_hold = lerp(0.16, 0.42, depth) * accel_dur_scale;
                let wants_recover = wants_reprise
                    || matches!(input.footwork, FootworkCmd::Recover | FootworkCmd::Retreat)
                    || hold_time >= auto_hold;

                if wants_recover {
                    let target_root = if wants_reprise {
                        // Forward recovery: pull rear foot up behind front foot
                        clamp_piste_x(self.front_foot_x - self.facing * stance_front_off)
                    } else if input.footwork == FootworkCmd::Advance {
                        clamp_piste_x(self.root_x + self.facing * (0.16 * hs))
                    } else {
                        clamp_piste_x(anchor_rear_x - self.facing * (EN_GARDE_REAR_OFFSET * hs))
                    };
                    // Deeper forward-CoM lunges require heavier front-leg drive to recover (0.55x -> 1.65x)
                    let recover_dur = if wants_reprise {
                        (params.recover_duration * 0.65).max(0.08)
                    } else {
                        (params.recover_duration * lerp(0.55, 1.65, depth)).max(0.10)
                    };
                    self.footwork = FootworkState::Recovering {
                        progress: 0.0,
                        duration: recover_dur,
                        depth,
                        start_root_x: self.root_x,
                        target_root_x: target_root,
                        start_front_x: self.front_foot_x,
                        start_rear_x: self.rear_foot_x,
                        start_hip_y: self.hip_y,
                        start_lean: self.torso_lean,
                        start_yaw: self.torso_yaw,
                        reprise_forward: wants_reprise,
                    };
                } else {
                    self.footwork = FootworkState::LungeHold {
                        hold_time,
                        depth,
                        anchor_rear_x,
                    };
                }
            }
            FootworkState::Recovering {
                mut progress,
                duration,
                depth,
                start_root_x,
                target_root_x,
                start_front_x,
                start_rear_x,
                start_hip_y,
                start_lean,
                start_yaw,
                reprise_forward,
            } => {
                // v7 Reprise from early LungeRecover: pressing Lunge converts into forward recovery -> chained lunge
                let trigger_mid_reprise = self.momentum_enabled
                    && !reprise_forward
                    && progress < 0.55
                    && input.footwork == FootworkCmd::Lunge
                    && self.prev_footwork_cmd != FootworkCmd::Lunge;
                if trigger_mid_reprise {
                    let forward_target =
                        clamp_piste_x(self.front_foot_x - self.facing * stance_front_off);
                    let reprise_dur = (params.recover_duration * 0.60).max(0.08);
                    self.footwork = FootworkState::Recovering {
                        progress: 0.0,
                        duration: reprise_dur,
                        depth,
                        start_root_x: self.root_x,
                        target_root_x: forward_target,
                        start_front_x: self.front_foot_x,
                        start_rear_x: self.rear_foot_x,
                        start_hip_y: self.hip_y,
                        start_lean: self.torso_lean,
                        start_yaw: self.torso_yaw,
                        reprise_forward: true,
                    };
                } else {
                    progress += dt / duration.max(0.08);
                    let p = clamp(progress, 0.0, 1.0);
                    // Deeper lunges have a heavier front-leg push-off (slower ease-in before front foot lifts)
                    let base_s = smoothstep(p);
                    let heavy_push_s = p * p * (2.0 - p);
                    let s = if reprise_forward {
                        base_s
                    } else {
                        lerp(base_s, heavy_push_s, smoothstep(depth))
                    };

                    let prev_x = self.root_x;
                    self.root_x = lerp(start_root_x, target_root_x, s);
                    self.root_vx = (self.root_x - prev_x) / dt;

                    let end_front = clamp_piste_x(target_root_x + self.facing * stance_front_off);
                    let end_rear = clamp_piste_x(target_root_x + self.facing * stance_rear_off);

                    if reprise_forward {
                        // Forward recovery: front foot anchors while rear foot snaps forward
                        self.front_foot_x = lerp(start_front_x, end_front, s);
                        self.rear_foot_x = lerp(start_rear_x, end_rear, s);
                        let (sin_lift, _) = sin_cos_det(p * core::f64::consts::PI);
                        self.front_foot_lift = 0.0;
                        self.rear_foot_lift = 0.055 * hs * sin_lift.max(0.0);
                    } else {
                        // Front foot stays planted longer pushing CoM backward on deep lunges before pulling back
                        let foot_pull_start = lerp(0.05, 0.32, depth);
                        let foot_p = clamp((p - foot_pull_start) / (1.0 - foot_pull_start), 0.0, 1.0);
                        let foot_s = smoothstep(foot_p);
                        self.front_foot_x = lerp(start_front_x, end_front, foot_s);
                        self.rear_foot_x = lerp(start_rear_x, end_rear, s);
                        let (sin_lift, _) = sin_cos_det(foot_p * core::f64::consts::PI);
                        self.front_foot_lift = 0.05 * sin_lift.max(0.0);
                        self.rear_foot_lift = 0.0;
                    }

                    target_hip_y = lerp(start_hip_y, base_hip_y, s);
                    target_lean = lerp(start_lean, base_lean, s);
                    target_yaw = lerp(start_yaw, base_yaw_eg, s);

                    if progress >= 1.0 {
                        self.front_foot_lift = 0.0;
                        self.rear_foot_lift = 0.0;
                        if reprise_forward && self.momentum_enabled {
                            // Immediately chain into the second lunge (reprise)
                            let reprise_cost = if self.persistent_stamina { 0.024 } else { 0.055 };
                            self.leg_stamina = (self.leg_stamina - reprise_cost * burn_mult).max(0.0);
                            self.action_cooldown = 0.0;
                            self.footwork = FootworkState::LungeDrive {
                                elapsed: 0.0,
                                depth: 0.0,
                                anchor_rear_x: self.rear_foot_x,
                                start_root_x: self.root_x,
                                start_front_x: self.front_foot_x,
                                balestra: false,
                            };
                        } else {
                            self.footwork = FootworkState::EnGarde;
                            self.root_vx = 0.0;
                            self.action_cooldown = lerp(0.06, 0.16, depth);
                        }
                    } else {
                        self.footwork = FootworkState::Recovering {
                            progress,
                            duration,
                            depth,
                            start_root_x,
                            target_root_x,
                            start_front_x,
                            start_rear_x,
                            start_hip_y,
                            start_lean,
                            start_yaw,
                            reprise_forward,
                        };
                    }
                }
            }
            FootworkState::Fleche {
                mut timer,
                mut stride_phase,
            } => {
                timer += dt;
                let burst_dur = params.fleche_duration.max(0.18);
                if self.footwork_v2_enabled {
                    const FLECHE_WINDUP_SECS: f64 = 0.200;
                    const FLECHE_RECOVERY_SECS: f64 = 0.45;
                    const FLECHE_V2_COOLDOWN_SECS: f64 = 0.58;
                    // Sweet-spot 3.80 m/s peak burst (vs legacy 4.60 m/s) so balestra wins quick entry
                    // while flèche still covers ~1.5–1.7 m over 0.44 s as a real Épée weapon.
                    const FLECHE_V2_SPEED_SCALE: f64 = 3.8 / 4.6;
                    let v2_fleche_speed = params.fleche_speed * FLECHE_V2_SPEED_SCALE;
                    let dur = burst_dur + FLECHE_WINDUP_SECS;

                    if timer < FLECHE_WINDUP_SECS {
                        // 200 ms forward-lean telegraph before explosive crossover burst.
                        let u_w = clamp(timer / FLECHE_WINDUP_SECS, 0.0, 1.0);
                        let speed_env = lerp(0.15, 0.45, smoothstep(u_w));
                        let fleche_carry = if self.momentum_enabled {
                            1.0 + 0.08 * self.footwork_momentum.max(0.0)
                        } else {
                            1.0
                        };
                        self.root_vx =
                            self.facing * v2_fleche_speed * fleche_carry * speed_env;
                        self.root_x = clamp_piste_x(self.root_x + self.root_vx * dt);
                        self.front_foot_x =
                            clamp_piste_x(self.root_x + self.facing * (0.18 * hs));
                        self.rear_foot_x =
                            clamp_piste_x(self.root_x - self.facing * (0.38 * hs));
                        self.front_foot_lift = 0.0;
                        self.rear_foot_lift = 0.05 * hs * u_w;
                        target_hip_y = (base_hip_y - 0.07 * hs * u_w).max(0.50 * hs);
                        target_lean = lerp(base_lean, 0.62, u_w);
                        target_yaw = lerp(base_yaw_eg, 0.78, u_w);
                    } else {
                        let p_burst = clamp((timer - FLECHE_WINDUP_SECS) / burst_dur, 0.0, 1.0);
                        let speed_env = if p_burst < 0.78 {
                            1.0
                        } else {
                            lerp(1.0, 0.25, (p_burst - 0.78) / 0.22)
                        };
                        let fleche_carry = if self.momentum_enabled {
                            let accel = self.momentum_accel_rate();
                            self.approach_momentum(1.0, 2.2 * accel, dt);
                            1.0 + 0.08 * self.footwork_momentum.max(0.0)
                        } else {
                            1.0
                        };
                        self.root_vx =
                            self.facing * v2_fleche_speed * fleche_carry * speed_env;
                        self.root_x = clamp_piste_x(self.root_x + self.root_vx * dt);

                        // 2–3 committed bounding strides (2.8 Hz cadence, 0.55 m span) with +20% forward CoM lead
                        stride_phase += dt * 2.8;
                        let (s_wave, c_wave) = sin_cos_det(stride_phase * core::f64::consts::TAU);
                        let com_lead = 0.08 * hs;
                        self.front_foot_x =
                            clamp_piste_x(self.root_x + self.facing * (0.55 * hs * s_wave - com_lead));
                        self.rear_foot_x =
                            clamp_piste_x(self.root_x + self.facing * (-0.55 * hs * s_wave - com_lead));
                        self.front_foot_lift = (0.14 * hs * c_wave).max(0.0);
                        self.rear_foot_lift = (0.14 * hs * (-c_wave)).max(0.0);

                        target_hip_y = lerp(
                            0.84 * hs,
                            0.78 * hs,
                            smoothstep((p_burst * 3.0).min(1.0)),
                        );
                        target_lean = 0.50;
                        target_yaw = 0.72;
                    }

                    // Getting parried/beaten mid-flèche immediately triggers the defensive recovery penalty.
                    if self.blade.bind_loss > 0.25 {
                        self.fleche_recovery_timer =
                            self.fleche_recovery_timer.max(FLECHE_RECOVERY_SECS);
                    }

                    if timer >= dur {
                        self.footwork = FootworkState::EnGarde;
                        self.front_foot_lift = 0.0;
                        self.rear_foot_lift = 0.0;
                        self.action_cooldown = FLECHE_V2_COOLDOWN_SECS;
                        self.fleche_recovery_timer =
                            self.fleche_recovery_timer.max(FLECHE_RECOVERY_SECS);
                    } else {
                        self.footwork = FootworkState::Fleche {
                            timer,
                            stride_phase,
                        };
                    }
                } else {
                    let dur = burst_dur;
                    let p = clamp(timer / dur, 0.0, 1.0);

                    let speed_env = if p < 0.75 {
                        1.0
                    } else {
                        lerp(1.0, 0.25, (p - 0.75) / 0.25)
                    };
                    let fleche_carry = if self.momentum_enabled {
                        let accel = self.momentum_accel_rate();
                        self.approach_momentum(1.0, 2.2 * accel, dt);
                        1.0 + 0.08 * self.footwork_momentum.max(0.0)
                    } else {
                        1.0
                    };
                    self.root_vx = self.facing * params.fleche_speed * fleche_carry * speed_env;
                    self.root_x = clamp_piste_x(self.root_x + self.root_vx * dt);

                    stride_phase += dt * 4.8;
                    let (s_wave, c_wave) = sin_cos_det(stride_phase * core::f64::consts::TAU);
                    self.front_foot_x =
                        clamp_piste_x(self.root_x + self.facing * (0.42 * hs * s_wave));
                    self.rear_foot_x =
                        clamp_piste_x(self.root_x - self.facing * (0.42 * hs * s_wave));
                    self.front_foot_lift = (0.11 * hs * c_wave).max(0.0);
                    self.rear_foot_lift = (0.11 * hs * (-c_wave)).max(0.0);

                    target_hip_y = lerp(0.84 * hs, 0.78 * hs, smoothstep((p * 3.0).min(1.0)));
                    target_lean = 0.38;
                    target_yaw = 0.72;

                    if timer >= dur {
                        self.footwork = FootworkState::EnGarde;
                        self.front_foot_lift = 0.0;
                        self.rear_foot_lift = 0.0;
                        self.action_cooldown = 0.28;
                    } else {
                        self.footwork = FootworkState::Fleche {
                            timer,
                            stride_phase,
                        };
                    }
                }
            }
            FootworkState::LeapAir {
                dir,
                vx,
                mut elapsed,
                duration,
                landing_mom,
            } => {
                // Airborne lateral leap: trajectory & velocity locked mid-air (no direction changes),
                // max 2 cm vertical hip lift, extended advance/retreat leg stride, live arm/blade/parry.
                elapsed += dt;
                let u = clamp(elapsed / duration.max(1e-4), 0.0, 1.0);
                // Quick knee-bend spring dip on takeoff (u in 0..0.30), then subtle 2 cm mid-air lift
                // returning cleanly to the fencer's active stance height.
                let spring_dip = if u < 0.28 {
                    let (dip_sin, _) = sin_cos_det((u / 0.28) * core::f64::consts::PI);
                    0.140 * hs * dip_sin.max(0.0)
                } else {
                    0.0
                };
                let air_u = clamp((u - 0.18) / 0.82, 0.0, 1.0);
                let lift = 4.0 * air_u * (1.0 - air_u) * 0.02;

                // Extended advance (dir > 0) or retreat (dir < 0) stride envelope:
                // lead leg reaches out quickly on push-off, trailing leg extends behind,
                // then both gather cleanly back into en-garde at touchdown (u = 1.0).
                let (lead_sin, _) = sin_cos_det(pow_det(u, 0.72) * core::f64::consts::PI);
                let (trail_sin, _) = sin_cos_det(pow_det(u, 0.85) * core::f64::consts::PI);
                let lead_ext = lead_sin.max(0.0);
                let trail_ext = trail_sin.max(0.0);
                let gather_p = clamp((u - 0.12) / 0.88, 0.0, 1.0);
                let (gather_sin, _) = sin_cos_det(gather_p * core::f64::consts::PI);
                let gather_lift = gather_sin.max(0.0);

                let (front_off, rear_off, front_lift, rear_lift) = if dir > 0.0 {
                    (
                        stance_front_off + 0.34 * hs * lead_ext,
                        stance_rear_off - 0.24 * hs * trail_ext,
                        lift + 0.055 * hs * lead_ext,
                        lift + 0.042 * hs * gather_lift,
                    )
                } else {
                    (
                        stance_front_off + 0.24 * hs * trail_ext,
                        stance_rear_off - 0.34 * hs * lead_ext,
                        lift + 0.042 * hs * gather_lift,
                        lift + 0.055 * hs * lead_ext,
                    )
                };

                self.root_vx = vx;
                self.root_x = clamp_piste_x(self.root_x + vx * dt);
                self.front_foot_x = clamp_piste_x(self.root_x + self.facing * front_off);
                self.rear_foot_x = clamp_piste_x(self.root_x + self.facing * rear_off);
                self.front_foot_lift = front_lift;
                self.rear_foot_lift = rear_lift;

                target_hip_y = (base_hip_y - spring_dip + lift).max(0.50 * hs);
                target_lean = base_lean + if dir > 0.0 { 0.09 } else { -0.05 };
                target_yaw = base_yaw_eg;

                if elapsed >= duration {
                    self.footwork = FootworkState::EnGarde;
                    self.front_foot_x = clamp_piste_x(self.root_x + self.facing * stance_front_off);
                    self.rear_foot_x = clamp_piste_x(self.root_x + self.facing * stance_rear_off);
                    self.front_foot_lift = 0.0;
                    self.rear_foot_lift = 0.0;
                    self.action_cooldown = 0.18;
                    if self.footwork_v2_enabled && dir > 0.0 {
                        // Forward leap acts as a balestra hop: keeps 0.18 s cooldown against
                        // Leap/Fleche spam while opening a 0.24 s broken-time window that lets
                        // Lunge bypass action_cooldown (and normal steps/retreats stay free).
                        self.balestra_hop_window = 0.24;
                    }
                    self.last_step_dir = dir;
                    self.reversal_window = REVERSAL_MEMORY_SECS;
                    if self.momentum_enabled {
                        self.footwork_momentum = dir * landing_mom;
                    }
                } else {
                    self.footwork = FootworkState::LeapAir {
                        dir,
                        vx,
                        elapsed,
                        duration,
                        landing_mom,
                    };
                }
            }
        }
        self.prev_footwork_cmd = input.footwork;

        // 1b. Second-order dynamics for pelvis & torso + stance-width coupling + en-garde bounce + fatigue
        let root_ax = if dt > 1e-6 {
            clamp((self.root_vx - self.prev_root_vx) / dt, -28.0, 28.0)
        } else {
            0.0
        };
        self.prev_root_vx = self.root_vx;

        let tired = clamp((0.60 - self.leg_stamina) / 0.60, 0.0, 1.0);
        let freq_mult = lerp(1.0, 0.80, tired);
        let zeta_mult = lerp(1.0, 0.90, tired);

        // Pelvis naturally drops slightly as foot spread widens during steps and rises during narrow weight transfer
        let cur_width = (self.front_foot_x - self.rear_foot_x).abs();
        let ref_width = (stance_front_off - stance_rear_off).abs();
        let width_drop = match self.footwork {
            FootworkState::LungeDrive { .. }
            | FootworkState::LungeHold { .. }
            | FootworkState::LeapAir { .. } => 0.0,
            _ => clamp((cur_width - ref_width) * 0.055, -0.015, 0.028),
        };

        // Low-amplitude en-garde bounce (pauses cleanly when extending, parrying Quinte, lunging, flèching, or planting)
        let bounce_gate = if input.arm == ArmCmd::Neutral && self.guard_line != GuardLine::Quinte {
            match self.footwork {
                FootworkState::EnGarde => 1.0,
                FootworkState::StepReach { .. } | FootworkState::StepClose { .. } => 0.45,
                _ => 0.0,
            }
        } else {
            0.0
        };
        let stance_bounce_amp = match self.stance {
            StanceDepth::High => 0.005,
            StanceDepth::Standard => 0.009,
            StanceDepth::Deep => 0.012,
            StanceDepth::Duck => 0.004,
        } * lerp(1.0, 0.45, tired);
        let bounce_freq = 2.45 + 0.14 * smooth_noise_1d(self.anim_time * 0.35, noise_seed ^ 0x1111);
        let (s_bounce, _) = sin_cos_det(self.anim_time * core::f64::consts::TAU * bounce_freq);
        let bounce_y = bounce_gate * stance_bounce_amp * s_bounce;
        self.bounce_offset_y += (bounce_y - self.bounce_offset_y) * clamp(14.0 * dt, 0.0, 1.0);

        // Forward acceleration leans torso subtly into motion; braking braces slightly upright
        let lean_accel_bias = clamp((self.facing * root_ax) * 0.0012, -0.018, 0.018);
        // Fast spring during explosive lunge drive so trajectory stays crisp; slower near-critically
        // damped spring during steps, direction changes, and recovery for noticeable physical mass.
        let (hip_f, lean_f, yaw_f) = match self.footwork {
            FootworkState::LungeDrive { .. } | FootworkState::LungeHold { .. } => (24.0, 24.0, 18.0),
            _ => (3.8, 3.4, 4.2),
        };
        self.hip_y = clamp(
            self.hip_y_spring.update(
                dt,
                target_hip_y - width_drop + bounce_y,
                hip_f * freq_mult,
                0.90 * zeta_mult,
                0.0,
            ),
            0.42,
            1.08,
        );
        self.torso_lean = clamp(
            self.torso_lean_spring.update(
                dt,
                target_lean + lean_accel_bias,
                lean_f * freq_mult,
                0.92 * zeta_mult,
                0.0,
            ),
            -0.15,
            0.62,
        );
        self.torso_yaw = clamp(
            self.torso_yaw_spring.update(
                dt,
                target_yaw,
                yaw_f * freq_mult,
                0.90 * zeta_mult,
                0.0,
            ),
            0.45,
            1.45,
        );

        // Off-arm counterbalance spring driven by lunge depth + horizontal torso acceleration
        let base_off_arm = match self.footwork {
            FootworkState::LungeDrive { depth, .. } => smoothstep(depth),
            FootworkState::LungeHold { depth, .. } => smoothstep(depth),
            FootworkState::Recovering {
                progress, depth, ..
            } => smoothstep(depth) * (1.0 - smoothstep(progress)),
            FootworkState::Fleche { .. } => 0.88,
            _ => 0.0,
        };
        let off_arm_target = clamp(base_off_arm + (self.facing * root_ax) * 0.032, -0.35, 1.25);
        self.off_arm_spring
            .update(dt, off_arm_target, 3.2 * freq_mult, 0.72, 0.0);

        if self.offhand_v2_enabled {
            self.is_sabre = is_sabre;
            let speed_norm = clamp(self.prev_root_vx.abs() / 1.4, 0.0, 1.0);
            let accel_norm = clamp(root_ax.abs() / 6.0, 0.0, 1.0);
            let raw_energy = clamp(speed_norm * 0.85 + accel_norm * 0.45, 0.0, 1.0);
            let rate = if raw_energy > self.off_arm_motion_energy {
                9.0
            } else {
                3.5
            };
            self.off_arm_motion_energy +=
                (raw_energy - self.off_arm_motion_energy) * clamp(rate * dt, 0.0, 1.0);
            self.off_arm_motion_time += dt * (0.65 + 1.15 * self.off_arm_motion_energy);
        }

        // Route blade parry/bind impulse into upper-spine yaw & shoulder dip recoil springs
        let defl_delta = self.blade.arm_deflection - self.prev_arm_deflection;
        self.prev_arm_deflection = self.blade.arm_deflection;
        if dt > 1e-6 {
            let lat_imp = clamp((defl_delta.z * self.lat_sign()) * 18.0, -0.55, 0.55);
            let vert_imp = clamp((defl_delta.y - defl_delta.x.abs() * 0.35) * 6.0, -0.22, 0.22);
            self.recoil_yaw_spring.impulse(lat_imp);
            self.recoil_shoulder_y_spring.impulse(vert_imp);
        }
        self.recoil_yaw_spring
            .update(dt, 0.0, 4.2 * freq_mult, 0.72, 0.0);
        self.recoil_shoulder_y_spring
            .update(dt, 0.0, 4.5 * freq_mult, 0.74, 0.0);

        // Soft head vertical stabilization spring so mask tracks level over hip bob
        self.head_y_spring.update(
            dt,
            self.hip_y + (TORSO_LEN + NECK_LEN) * hs,
            3.8 * freq_mult,
            0.90,
            0.0,
        );

        // 2. Update sword arm extension & guard line crisply so tactical parries/binds stay exact
        let neutral_ext = if self.en_garde_v2_enabled {
            if !is_sabre && !self.is_foil { 0.56 } else { 0.50 }
        } else {
            0.42
        };
        let mut target_ext = match input.arm {
            ArmCmd::Extend => 1.0,
            ArmCmd::Retract => 0.0,
            ArmCmd::Neutral => neutral_ext,
        };
        if matches!(
            self.footwork,
            FootworkState::LungeDrive { .. }
                | FootworkState::LungeHold { .. }
                | FootworkState::Fleche { .. }
        ) {
            target_ext = 1.0;
        }
        let ext_rate = if target_ext > self.arm_extension {
            15.0
        } else {
            12.0
        };
        self.arm_extension += (target_ext - self.arm_extension) * clamp(ext_rate * dt, 0.0, 1.0);

        let in_pitch = input.wrist_pitch_f64();
        let sabre_upright = if is_sabre
            && matches!(
                self.guard_line,
                GuardLine::Quarte | GuardLine::Sixte | GuardLine::Tierce
            )
        {
            let ext_factor = clamp((0.82 - self.arm_extension) / 0.32, 0.0, 1.0);
            // Smooth monotonic blend from upright en-garde (in_pitch = 0.0) down to horizontal/low
            // cut (in_pitch <= -0.75), eliminating the abrupt mid-stroke pitch cliff.
            let cut_drop = clamp((in_pitch + 0.75) / 0.75, 0.0, 1.0);
            ext_factor * cut_drop
        } else {
            0.0
        };
        let (target_ly_raw, target_llat_raw) = guard_line_offsets(self.guard_line);
        let is_high_guard_line = matches!(
            self.guard_line,
            GuardLine::Tierce | GuardLine::Quarte | GuardLine::Sixte
        );
        let ext_guard = clamp((0.88 - self.arm_extension) / 0.32, 0.0, 1.0);
        // In `en_garde_v2_enabled`, high lines (6, 4, 3) hold the forearm low & nearly horizontal
        // with compact lateral guard coverage (hiding the forearm behind the bell guard) while
        // leaving low lines (2, 7, 8) and overhead lines (1, 5) untouched.
        let target_ly = if self.en_garde_v2_enabled && is_high_guard_line {
            if is_sabre {
                target_ly_raw - 0.29 * sabre_upright - 0.20 * (1.0 - sabre_upright) * ext_guard
            } else if self.is_foil {
                target_ly_raw - 0.23 * ext_guard
            } else {
                target_ly_raw - 0.24 * ext_guard
            }
        } else {
            // In upright Sabre en-garde, the guard sits slightly lower (lower-chest height) so the
            // vertical blade covers both the torso and head cleanly.
            target_ly_raw - 0.18 * sabre_upright
        };
        let target_llat = if self.en_garde_v2_enabled && is_high_guard_line {
            let compact_lat = match self.guard_line {
                GuardLine::Sixte => if self.is_foil { 0.12 } else { 0.13 },
                GuardLine::Tierce => 0.15,
                GuardLine::Quarte => -0.13,
                _ => target_llat_raw,
            };
            lerp(target_llat_raw, compact_lat, ext_guard)
        } else {
            target_llat_raw
        };
        let line_alpha = clamp(16.0 * dt, 0.0, 1.0);
        self.line_y += (target_ly - self.line_y) * line_alpha;
        self.line_lat += (target_llat - self.line_lat) * line_alpha;

        // Smooth infighting retraction pose blends (~62.5 ms time constant matching line_y/line_lat)
        // so 1-tick guard-line or stance oscillations never cause sudden arm/elbow/wrist snaps.
        // Gated behind `infighting_smooth_enabled` so pre-smooth v8.1 replays stay bit-identical.
        let retract_blend = clamp((0.35 - self.arm_extension) / 0.35, 0.0, 1.0);
        let infight_down_bonus = if self.infighting_smooth_enabled {
            let target_prime_infight = if self.infighting_enabled && self.guard_line == GuardLine::Prime {
                retract_blend
            } else {
                0.0
            };
            let target_quinte_infight = if self.infighting_enabled && self.guard_line == GuardLine::Quinte {
                retract_blend
            } else {
                0.0
            };
            let target_duck_septime = if self.infighting_enabled
                && self.guard_line == GuardLine::Septime
                && self.stance == StanceDepth::Duck
            {
                retract_blend
            } else {
                0.0
            };
            self.prime_infight_blend += (target_prime_infight - self.prime_infight_blend) * line_alpha;
            self.quinte_infight_blend += (target_quinte_infight - self.quinte_infight_blend) * line_alpha;
            self.duck_septime_blend += (target_duck_septime - self.duck_septime_blend) * line_alpha;
            0.51 * self.prime_infight_blend + 0.25 * self.quinte_infight_blend
        } else {
            let infight_retract = if self.infighting_enabled
                && matches!(self.guard_line, GuardLine::Prime | GuardLine::Quinte)
            {
                retract_blend
            } else {
                0.0
            };
            if self.guard_line == GuardLine::Prime {
                0.51 * infight_retract
            } else {
                0.25 * infight_retract
            }
        };

        // Target wrist aim from mouse-torque / bot input + guard-line natural blade bias.
        // In Sabre en-garde (Quarte/Sixte with neutral arm), the blade is held upright (nearly
        // perpendicular to the ground, ~73°) and drops horizontal when extending (e.g. Point-in-Line)
        // or actively swinging downward into a cut. Quinte (5) holds the blade horizontally overhead.
        // Foil en-garde points ~7.5° higher (~24.6°, 0.43 rad) than Épée (~17.2°, 0.30 rad).
        // Sabre stays upright (~68°, 1.18 rad), slightly forward-threatening toward the opponent.
        // Inward yaw bias (-0.06 in Sixte/Tierce, +0.06 in Quarte) keeps the point on the opponent's centerline.
        let base_high_pitch_v2 = if self.is_foil && !is_sabre { 0.43 } else { 0.30 };
        let high_guard_pitch_v2 = lerp(0.06, base_high_pitch_v2, ext_guard);
        let sabre_pitch_v2 = if self.en_garde_v2_enabled { 1.18 } else { 1.28 };
        let (line_pitch_bias, line_yaw_bias) = match self.guard_line {
            GuardLine::Prime => (-0.78, -0.18),
            GuardLine::Seconde => (-0.48, 0.16),
            GuardLine::Tierce => (
                lerp(
                    if self.en_garde_v2_enabled { high_guard_pitch_v2 } else { 0.06 },
                    sabre_pitch_v2,
                    sabre_upright,
                ),
                if self.en_garde_v2_enabled { lerp(0.04, -0.05, ext_guard) } else { 0.08 },
            ),
            GuardLine::Quarte => (
                lerp(
                    if self.en_garde_v2_enabled { high_guard_pitch_v2 } else { 0.04 },
                    sabre_pitch_v2,
                    sabre_upright,
                ),
                if self.en_garde_v2_enabled { lerp(0.0, 0.06, ext_guard) } else { 0.0 },
            ),
            GuardLine::Sixte => (
                lerp(
                    if self.en_garde_v2_enabled { high_guard_pitch_v2 } else { 0.04 },
                    sabre_pitch_v2,
                    sabre_upright,
                ),
                if self.en_garde_v2_enabled { lerp(0.0, -0.06, ext_guard) } else { 0.0 },
            ),
            GuardLine::Quinte => (0.08, if is_sabre { -0.95 } else { -0.85 }),
            GuardLine::Septime | GuardLine::Octave => (-0.14, 0.0),
        };
        let max_pitch_up = clamp(blade_params.max_wrist_pitch_up, 0.25, 1.45);
        let max_pitch_down = clamp(
            clamp(blade_params.max_wrist_pitch_down, 0.25, 1.05) + infight_down_bonus,
            0.25,
            1.52,
        );
        let max_yaw = clamp(blade_params.max_wrist_yaw, 0.25, 1.30);
        // Off-balance wild swinging introduces deterministic tip precision drift
        let jitter_p = if self.precision_jitter > 1e-5 {
            crate::math::deterministic_signed_unit(rng_salt, 0xA1B2_C3D4) * self.precision_jitter
        } else {
            0.0
        };
        let jitter_y = if self.precision_jitter > 1e-5 {
            crate::math::deterministic_signed_unit(rng_salt, 0xE5F6_0718) * self.precision_jitter
        } else {
            0.0
        };
        let pitch_cmd_rad = if in_pitch >= 0.0 {
            in_pitch * max_pitch_up
        } else {
            in_pitch * max_pitch_down
        };
        let target_pitch = pitch_cmd_rad + line_pitch_bias + jitter_p;
        let target_yaw = input.wrist_yaw_f64() * max_yaw + line_yaw_bias + jitter_y;
        let (clamped_p, clamped_y) = clamp_wrist_ellipse(
            target_pitch,
            target_yaw,
            max_pitch_up,
            max_pitch_down,
            max_yaw,
        );
        self.wrist_pitch = clamped_p;
        self.wrist_yaw = clamped_y;

        // 3. Solve full 3D articulated skeleton
        self.solve_skeleton();

        // 4. Step N-segment elastic blade chain & PD wrist torque controller
        //    Deeper stance improves balance/control; low leg stamina reduces available max torque;
        //    French grip trades slightly softer fine control & lower bind torque for extra reach.
        let mut effective_blade_params = *blade_params;
        let stance_bal = self.stance_balance_mult();
        // Allometric blade biomechanics: wrist whip/snap scales as s^-0.40, max blade torque as s^+0.55
        let whip_mult = self.stats.max_whip_force_mult() * pow_det(hs, -0.40);
        effective_blade_params.wrist_kp *= self.parry_mult * stance_bal * lerp(1.0, whip_mult, 0.5);
        effective_blade_params.whip_coupling *= whip_mult;
        effective_blade_params.max_wrist_torque *= self.parry_mult
            * stance_bal
            * self.stamina_torque_mult()
            * self.stats.max_blade_torque_mult()
            * pow_det(hs, 0.55);
        if self.french_grip {
            effective_blade_params.wrist_kp *= FRENCH_GRIP_KP_MULT;
            effective_blade_params.wrist_kd *= FRENCH_GRIP_KD_MULT;
            effective_blade_params.max_wrist_torque *= FRENCH_GRIP_TORQUE_MULT;
        }
        if infight_down_bonus > 0.0 {
            effective_blade_params.max_wrist_pitch_down = max_pitch_down;
        }

        let blade_root = self.blade_root_pos();
        self.blade.step_substep_for_weapon(
            self.facing,
            blade_root,
            self.wrist_pitch,
            self.wrist_yaw,
            &effective_blade_params,
            dt,
            is_sabre,
        );
        self.pose.blade_tip = self.blade.tip();

        // 5. Update mass-weighted CoM, reactive swing angular momentum, and balance degradation
        self.update_balance(balance_params, dt);
    }

    /// Computes mass-weighted 3D CoM, injects reactive angular momentum from sweeping swings,
    /// and evaluates the balance degradation curve relative to the base of support.
    pub fn update_balance(&mut self, balance_params: &BalanceParams, dt: f64) {
        let p = &self.pose;
        // Mass-weighted anatomical CoM (weights sum to 1.0)
        let front_leg_com = p.front_hip.lerp(p.front_ankle, 0.45);
        let rear_leg_com = p.rear_hip.lerp(p.rear_ankle, 0.45);
        let sword_arm_com = p.sword_shoulder.lerp(p.sword_wrist, 0.48);
        let off_arm_com = p.off_shoulder.lerp(p.off_hand, 0.48);
        let head_com = p.neck.lerp(p.head_top, 0.5);

        let raw_com = p.pelvis.scale(0.30)
            + p.chest.scale(0.28)
            + head_com.scale(0.08)
            + front_leg_com.scale(0.12)
            + rear_leg_com.scale(0.12)
            + sword_arm_com.scale(0.06)
            + off_arm_com.scale(0.04);

        let hs = self.height_scale();
        // Allometric CoM balance sensitivity: lower CoM in compact fencers increases stability (s^-0.90)
        let bal_instab_scale = pow_det(hs, 0.90);

        if dt > 0.0 {
            // Reactive angular momentum from sweeping blade/wrist angular accelerations.
            // Compact parries stay below the quiet deadzone; wild sweeping swings shift CoM outward.
            let omega_mag = (self.blade.root_omega_pitch * self.blade.root_omega_pitch
                + self.blade.root_omega_yaw * self.blade.root_omega_yaw)
                .sqrt();
            let alpha_p = (self.blade.root_omega_pitch - self.blade.prev_omega_pitch) / dt;
            let alpha_y = (self.blade.root_omega_yaw - self.blade.prev_omega_yaw) / dt;
            let alpha_mag = (alpha_p * alpha_p + alpha_y * alpha_y).sqrt();

            // Compact parries have brief pulses; wild sustained swinging exceeds deadzone
            let excess_omega = (omega_mag - 4.5).max(0.0);
            let excess_alpha = (alpha_mag - 55.0).max(0.0);
            let gain = balance_params.swing_momentum_gain * bal_instab_scale;

            if excess_omega > 0.0 || excess_alpha > 0.0 {
                let fwd = Vec3::new(self.facing, 0.0, 0.0);
                let right = Vec3::new(0.0, 0.0, self.lat_sign());
                // Pitching violently shifts CoM fore/aft; sweeping yaw shifts CoM laterally
                let dx = fwd.scale(
                    (self.blade.root_omega_pitch.signum() * excess_omega * 0.45
                        + alpha_p.signum() * excess_alpha * 0.03)
                        * gain
                        * dt,
                );
                let dz = right.scale(
                    (self.blade.root_omega_yaw.signum() * excess_omega * 0.65
                        + alpha_y.signum() * excess_alpha * 0.04)
                        * gain
                        * dt,
                );
                self.swing_com_shift = self.swing_com_shift + dx + dz;
                // Accumulate non-cancelling destabilization from rapid wild flailing
                let energy_in = (excess_omega * 0.35 + excess_alpha * 0.025) * gain * 6.0 * dt;
                self.swing_instability = (self.swing_instability + energy_in).min(1.1);
            }

            // Smooth exponential recovery back to zero when blade work settles
            let decay = clamp(
                1.0 - (balance_params.swing_recovery_rate / bal_instab_scale) * dt,
                0.0,
                1.0,
            );
            self.swing_com_shift = self.swing_com_shift.scale(decay);
            self.swing_instability *= decay;
            let shift_len = self.swing_com_shift.length();
            if shift_len > 0.35 {
                self.swing_com_shift = self.swing_com_shift.scale(0.35 / shift_len);
            }
        }

        self.com_world = raw_com + self.swing_com_shift;

        // Base of support: floor segment between front and rear feet
        let bos_min = self.front_foot_x.min(self.rear_foot_x);
        let bos_max = self.front_foot_x.max(self.rear_foot_x);
        let bos_center = (bos_min + bos_max) * 0.5;
        let bos_half = ((bos_max - bos_min) * 0.5).max(0.14 * hs);

        let dx_norm = (self.com_world.x - bos_center) / bos_half;
        let dz_norm = (self.com_world.z - self.root_z) / (0.16 * hs);
        self.com_offset_ratio =
            ((dx_norm * dx_norm + dz_norm * dz_norm).sqrt() + self.swing_instability)
                * bal_instab_scale;

        // Balance degradation curve past stability_threshold
        let thresh = clamp(balance_params.stability_threshold, 0.2, 0.95);
        let excess = clamp((self.com_offset_ratio - thresh) / (1.35 - thresh), 0.0, 1.0);
        let penalty = smoothstep(excess) * clamp(balance_params.max_penalty, 0.0, 0.7);
        self.lunge_mult = 1.0 - penalty;
        self.parry_mult = 1.0 - penalty;
        if self.footwork_v2_enabled && self.fleche_recovery_timer > 0.0 {
            let rec_u = clamp(self.fleche_recovery_timer / 0.45, 0.0, 1.0);
            self.parry_mult *= 1.0 - 0.38 * rec_u;
            self.lunge_mult *= 1.0 - 0.25 * rec_u;
        }
        self.precision_jitter = smoothstep(excess) * 0.12;
    }

    /// Applies a soft horizontal separation shift (for corps-à-corps collision resolution).
    pub fn apply_separation_shift(&mut self, dx: f64) {
        let new_root = clamp_piste_x(self.root_x + dx);
        let actual_dx = new_root - self.root_x;
        if actual_dx.abs() <= 1e-12 {
            return;
        }
        self.root_x = new_root;
        self.front_foot_x = clamp_piste_x(self.front_foot_x + actual_dx);
        self.rear_foot_x = clamp_piste_x(self.rear_foot_x + actual_dx);
        // Shift active footwork anchors so stepping/lunging doesn't pull back into torso overlap
        match &mut self.footwork {
            FootworkState::StepReach {
                start_root_x,
                start_front_x,
                start_rear_x,
                ..
            } => {
                *start_root_x = clamp_piste_x(*start_root_x + actual_dx);
                *start_front_x = clamp_piste_x(*start_front_x + actual_dx);
                *start_rear_x = clamp_piste_x(*start_rear_x + actual_dx);
            }
            FootworkState::StepClose {
                start_root_x,
                target_root_x,
                start_front_x,
                start_rear_x,
                ..
            }
            | FootworkState::Recovering {
                start_root_x,
                target_root_x,
                start_front_x,
                start_rear_x,
                ..
            } => {
                *start_root_x = clamp_piste_x(*start_root_x + actual_dx);
                *target_root_x = clamp_piste_x(*target_root_x + actual_dx);
                *start_front_x = clamp_piste_x(*start_front_x + actual_dx);
                *start_rear_x = clamp_piste_x(*start_rear_x + actual_dx);
            }
            FootworkState::LungeDrive {
                anchor_rear_x,
                start_root_x,
                start_front_x,
                ..
            } => {
                *anchor_rear_x = clamp_piste_x(*anchor_rear_x + actual_dx);
                *start_root_x = clamp_piste_x(*start_root_x + actual_dx);
                *start_front_x = clamp_piste_x(*start_front_x + actual_dx);
            }
            FootworkState::LungeHold { anchor_rear_x, .. } => {
                *anchor_rear_x = clamp_piste_x(*anchor_rear_x + actual_dx);
            }
            FootworkState::EnGarde
            | FootworkState::Planting { .. }
            | FootworkState::Fleche { .. }
            | FootworkState::LeapAir { .. } => {}
        }
        // Damp any velocity pushing further into the opponent
        if self.root_vx * actual_dx < 0.0 {
            self.root_vx = 0.0;
        }
        self.solve_skeleton();
        let root = self.blade_root_pos();
        self.blade.rebuild_nodes(
            self.facing,
            root + self.blade.arm_deflection,
        );
        self.pose.blade_tip = self.blade.tip();
    }

    fn try_start_explosive(&mut self, cmd: FootworkCmd) -> bool {
        let balestra_lunge_bypass =
            cmd == FootworkCmd::Lunge && self.footwork_v2_enabled && self.balestra_hop_window > 0.0;
        if self.action_cooldown > 0.0 && !balestra_lunge_bypass {
            return false;
        }
        let burn_mult = self.stats.stamina_burn_mult() * pow_det(self.height_scale(), 0.75);
        if cmd == FootworkCmd::Lunge {
            let is_balestra = (self.momentum_enabled
                && (self.footwork_momentum >= 0.35
                    || matches!(self.footwork, FootworkState::StepReach { dir, .. } if dir > 0.0)))
                || (self.footwork_v2_enabled && self.balestra_hop_window > 0.0);
            if self.footwork_v2_enabled {
                self.balestra_hop_window = 0.0;
            }
            let base_cost = if self.persistent_stamina {
                if is_balestra { 0.032 } else { 0.024 }
            } else if is_balestra {
                0.068
            } else {
                0.055
            };
            self.leg_stamina = (self.leg_stamina - base_cost * burn_mult).max(0.0);
            self.footwork = FootworkState::LungeDrive {
                elapsed: 0.0,
                depth: 0.0,
                anchor_rear_x: self.rear_foot_x,
                start_root_x: self.root_x,
                start_front_x: self.front_foot_x,
                balestra: is_balestra,
            };
            return true;
        }
        if cmd == FootworkCmd::Fleche && self.fleche_enabled {
            let fleche_cost = if self.persistent_stamina {
                if self.high_fleche_cost { 0.090 } else { 0.048 }
            } else {
                0.095
            };
            self.leg_stamina = (self.leg_stamina - fleche_cost * burn_mult).max(0.0);
            self.footwork = FootworkState::Fleche {
                timer: 0.0,
                stride_phase: 0.0,
            };
            return true;
        }
        if cmd == FootworkCmd::Leap && self.leaps_enabled {
            // Leap keeps direction of active momentum, and leaps BACK (-1.0) from neutral/zero momentum
            // as a defensive reaction to flèches/lunges.
            let dir = if self.momentum_enabled && self.footwork_momentum > 0.15 {
                1.0
            } else {
                -1.0
            };

            // Biomechanical foot-stage coupling: launch impulse & landing momentum depend on where
            // the fencer's feet are in the stride cycle (gathered/closing = coiled spring boost;
            // mid-reach with lead foot airborne = reduced push-off, especially if reversing).
            let (stage_mult, landing_mom) = match self.footwork {
                FootworkState::StepClose {
                    dir: step_dir,
                    progress,
                    ..
                } => {
                    let p = clamp(progress, 0.0, 1.0);
                    if step_dir * dir > 0.0 {
                        (lerp(1.06, 1.18, p), lerp(0.92, 1.00, p))
                    } else {
                        (lerp(0.76, 0.88, p), lerp(0.68, 0.80, p))
                    }
                }
                FootworkState::StepReach {
                    dir: step_dir,
                    elapsed,
                    ..
                } => {
                    let reach_u = clamp(elapsed / 0.24, 0.0, 1.0);
                    if step_dir * dir > 0.0 {
                        (lerp(1.05, 0.88, reach_u), lerp(0.94, 0.84, reach_u))
                    } else {
                        (lerp(0.84, 0.65, reach_u), lerp(0.75, 0.58, reach_u))
                    }
                }
                FootworkState::Planting { next_dir, .. } => {
                    if next_dir * dir > 0.0 {
                        (1.08, 0.95)
                    } else {
                        (0.82, 0.72)
                    }
                }
                _ => (1.0, 0.90),
            };

            let mom_align = if self.momentum_enabled {
                clamp(self.footwork_momentum * dir, -1.0, 1.0)
            } else {
                0.0
            };
            let mom_factor = 1.0 + 0.12 * mom_align;

            let hs = self.height_scale();
            let min_floor = if self.persistent_stamina { 0.28 } else { 0.35 };
            let speed_mult = self.footwork_speed_mult().max(min_floor);
            let duration = clamp((0.19 / speed_mult) * pow_det(hs, 0.65), 0.12, 0.30);
            let leap_speed = 4.15 * speed_mult * pow_det(hs, 0.35) * stage_mult * mom_factor;
            let leap_cost = if self.persistent_stamina {
                if self.high_fleche_cost { 0.025 } else { 0.030 }
            } else {
                0.060
            };
            self.leg_stamina = (self.leg_stamina - leap_cost * burn_mult).max(0.0);
            self.footwork = FootworkState::LeapAir {
                dir,
                vx: self.facing * dir * leap_speed,
                elapsed: 0.0,
                duration,
                landing_mom,
            };
            return true;
        }
        false
    }

    fn step_en_garde(&mut self, cmd: FootworkCmd, params: &FormParams, dt: f64) {
        if self.try_start_explosive(cmd) {
            return;
        }

        let cmd_dir = step_cmd_dir(cmd);
        if cmd_dir != 0.0 {
            let is_step_reversal = self.last_step_dir != 0.0
                && (cmd_dir - self.last_step_dir).abs() > 0.5
                && self.reversal_window > 0.0;
            let is_momentum_reversal = self.momentum_enabled
                && self.footwork_momentum.abs() > 0.15
                && (cmd_dir * self.footwork_momentum) < 0.0;
            let plant_dur = self.effective_plant_delay(params.direction_change_delay);
            if (is_step_reversal || is_momentum_reversal) && plant_dur > 1e-4 {
                // Reversing against high lateral landing momentum causes a visible CoM balance shock
                if self.leaps_enabled && is_momentum_reversal && self.footwork_momentum.abs() > 0.65 {
                    let hs = self.height_scale();
                    let carry_sign = self.facing * self.footwork_momentum.signum();
                    self.swing_com_shift =
                        self.swing_com_shift + Vec3::new(carry_sign * 0.22 * hs, 0.0, 0.0);
                    self.swing_instability = (self.swing_instability + 0.55).min(1.5);
                }
                self.footwork = FootworkState::Planting {
                    remaining: plant_dur,
                    next_dir: cmd_dir,
                };
            } else {
                self.footwork = FootworkState::StepReach {
                    dir: cmd_dir,
                    elapsed: 0.0,
                    start_root_x: self.root_x,
                    start_front_x: self.front_foot_x,
                    start_rear_x: self.rear_foot_x,
                };
            }
            return;
        }

        // Idle settle back to crisp en-garde base matching current stance depth
        if self.momentum_enabled {
            self.footwork_momentum *= clamp(1.0 - 4.5 * dt, 0.0, 1.0);
            if self.footwork_momentum.abs() < 1e-4 {
                self.footwork_momentum = 0.0;
            }
        }
        self.root_vx *= clamp(1.0 - 22.0 * dt, 0.0, 1.0);
        let settle = clamp(14.0 * dt, 0.0, 1.0);
        let (f_off, r_off) = self.stance_foot_offsets();
        let desired_front_x = clamp_piste_x(self.root_x + self.facing * f_off);
        let desired_rear_x = clamp_piste_x(self.root_x + self.facing * r_off);
        self.front_foot_x += (desired_front_x - self.front_foot_x) * settle;
        self.rear_foot_x += (desired_rear_x - self.rear_foot_x) * settle;
        self.front_foot_lift += (0.0 - self.front_foot_lift) * settle;
        self.rear_foot_lift += (0.0 - self.rear_foot_lift) * settle;
    }

    /// Computes exact 3D joint positions via analytic 2-bone IK.
    pub fn solve_skeleton(&mut self) {
        let fwd = Vec3::new(self.facing, 0.0, 0.0);
        let up = Vec3::Y;
        // Lateral axis (`+right` = sword-arm outside; Z-reflected for left-handed fencers)
        let right = Vec3::new(0.0, 0.0, self.lat_sign());

        let hs = self.height_scale();
        let pelvis = Vec3::new(self.root_x, self.hip_y, self.root_z);
        let noise_seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let tired = clamp((0.60 - self.leg_stamina) / 0.60, 0.0, 1.0);
        let breath_freq = lerp(0.42, 0.68, tired);
        let breath_amp = lerp(0.004, 0.015, tired) * hs;
        let (s_breath, _) = sin_cos_det(self.anim_time * core::f64::consts::TAU * breath_freq);
        let breath_lift = breath_amp * s_breath;

        // Torso spine leans slightly toward opponent
        let (sin_lean, cos_lean) = sin_cos_det(self.torso_lean);
        let spine_dir = fwd.scale(sin_lean) + up.scale(cos_lean);
        let base_chest = pelvis + spine_dir.scale(TORSO_LEN * hs);
        let chest = base_chest + up.scale(breath_lift);
        // Soft head stabilization: damp rapid vertical pelvis bob at the neck and keep mask level
        let raw_neck = base_chest + up.scale(NECK_LEN * hs);
        let quinte_blend = clamp((self.line_y - 0.12) / 0.22, 0.0, 1.0);
        let raw_neck_y_delta =
            clamp((self.head_y_spring.y - raw_neck.y) * 0.45, -0.012 * hs, 0.006 * hs);
        let neck_y_delta = if self.infighting_enabled && self.infighting_smooth_enabled {
            raw_neck_y_delta * (1.0 - self.quinte_infight_blend.max(quinte_blend))
        } else if self.guard_line == GuardLine::Quinte {
            0.0
        } else {
            raw_neck_y_delta
        };
        let neck = Vec3::new(raw_neck.x, raw_neck.y + neck_y_delta, raw_neck.z);
        let head_counter_pitch = clamp(-0.35 * (self.torso_lean - EN_GARDE_TORSO_LEAN), -0.18, 0.14);
        let (sh, ch) = sin_cos_det(head_counter_pitch);
        let head_top = neck + (fwd.scale(sh) + up.scale(ch)).scale(MASK_HEIGHT * hs);

        // Deep arm retraction naturally opens the torso slightly so the upper arm clears the ribs;
        // blade parry/bind recoil subtly torques the upper spine visually while keeping the
        // tactical wrist anchor rock-solid on the active guard line.
        let retract_blend = clamp((0.35 - self.arm_extension) / 0.35, 0.0, 1.0);
        let prime_w = if self.infighting_smooth_enabled {
            self.prime_infight_blend
        } else if self.infighting_enabled && self.guard_line == GuardLine::Prime {
            retract_blend
        } else {
            0.0
        };
        let quinte_w = if self.infighting_smooth_enabled {
            self.quinte_infight_blend
        } else if self.infighting_enabled && self.guard_line == GuardLine::Quinte {
            retract_blend
        } else {
            0.0
        };
        let duck_sep_w = if self.infighting_smooth_enabled {
            self.duck_septime_blend
        } else if self.infighting_enabled
            && self.guard_line == GuardLine::Septime
            && self.stance == StanceDepth::Duck
        {
            retract_blend
        } else {
            0.0
        };
        let high_infight_blend = clamp(prime_w + quinte_w, 0.0, 1.0);
        let recoil_yaw = clamp(self.recoil_yaw_spring.y, -0.09, 0.09);
        let recoil_shoulder_y = clamp(self.recoil_shoulder_y_spring.y, -0.022, 0.022) * hs;
        let base_yaw = self.torso_yaw - 0.16 * retract_blend;
        let (sin_byaw, cos_byaw) = sin_cos_det(base_yaw);
        let base_shoulder_axis = fwd.scale(sin_byaw) + right.scale(cos_byaw);
        let effective_yaw = base_yaw + recoil_yaw;
        let (sin_yaw, cos_yaw) = sin_cos_det(effective_yaw);
        let shoulder_axis = fwd.scale(sin_yaw) + right.scale(cos_yaw);

        let front_hip = pelvis + shoulder_axis.scale(PELVIS_HALF_WIDTH * hs);
        let rear_hip = pelvis - shoulder_axis.scale(PELVIS_HALF_WIDTH * hs);
        // Isolate sword hand from leg bounce ("quiet hand, bouncy legs"): keep the weapon point
        // steady on target while the hips and knees bounce organically underneath.
        // In Prime (1) / Quinte (5) infighting retraction, lift and draw the shoulder back so the
        // weapon hand clears the opponent's guard for downward waist/back hits.
        let infight_shoulder_shift =
            up.scale(0.075 * hs * high_infight_blend) + fwd.scale(-0.05 * hs * high_infight_blend);
        let base_sword_shoulder = base_chest
            + base_shoulder_axis.scale(SHOULDER_HALF_WIDTH * hs)
            + fwd.scale(-0.03 * hs * retract_blend)
            - up.scale(self.bounce_offset_y * 0.85)
            + infight_shoulder_shift;
        let sword_shoulder = chest
            + shoulder_axis.scale(SHOULDER_HALF_WIDTH * hs)
            + fwd.scale(-0.03 * hs * retract_blend)
            + up.scale(recoil_shoulder_y + breath_lift * 0.35)
            + infight_shoulder_shift;
        let off_shoulder =
            chest - shoulder_axis.scale(SHOULDER_HALF_WIDTH * hs) + up.scale(breath_lift * 0.35);

        // Desired foot ankle positions
        let front_ankle_target = Vec3::new(
            self.front_foot_x,
            ANKLE_HEIGHT * hs + self.front_foot_lift,
            self.root_z + self.lat_sign() * (0.06 * hs),
        );
        let rear_ankle_target = Vec3::new(
            self.rear_foot_x,
            ANKLE_HEIGHT * hs + self.rear_foot_lift,
            self.root_z - self.lat_sign() * (0.06 * hs),
        );

        // Analytic 2-bone IK for legs with smooth 1D noise micro-variation on knee flare
        let knee_n = 0.055 * smooth_noise_1d(self.anim_time * 1.35, noise_seed ^ 0x7777);
        let front_knee_pole = fwd.scale(0.95) + right.scale(0.25 + knee_n);
        let (front_knee, front_ankle) = solve_two_bone_ik(
            front_hip,
            front_ankle_target,
            THIGH_LEN * hs,
            SHIN_LEN * hs,
            front_knee_pole,
        );

        // Rear knee bends outward along rear foot direction (-right + slightly back)
        let rear_knee_pole = right.scale(-0.85 - knee_n) + fwd.scale(-0.35);
        let (rear_knee, rear_ankle) = solve_two_bone_ik(
            rear_hip,
            rear_ankle_target,
            THIGH_LEN * hs,
            SHIN_LEN * hs,
            rear_knee_pole,
        );

        // Foot toes derived from clamped ankles
        let front_toe = front_ankle
            + fwd.scale(FOOT_LEN * hs)
            + Vec3::new(0.0, -0.04 * hs + self.front_foot_lift * 0.15, 0.0);
        // Rear foot is perpendicular to piste (toes pointing toward chest / -right)
        let rear_toe = rear_ankle
            + right.scale(-FOOT_LEN * hs * 0.92)
            + fwd.scale(FOOT_LEN * hs * 0.18)
            + Vec3::new(0.0, -0.04 * hs, 0.0);

        // Sword arm: allows full anatomical retraction without penetrating the torso.
        // In inside lines (Quarte 4 / Septime 7), drop the elbow down to the fencer's side and
        // cross the forearm cleanly across the front of the chest; in outside lines (Sixte 6 / Octave 8),
        // draw the elbow back & outward clear of the ribs.
        let inside_blend = clamp(-self.line_lat / 0.14, 0.0, 1.0);
        let inside_retract = retract_blend * inside_blend;
        let outside_retract = retract_blend * (1.0 - inside_blend);

        let chest_front = spine_dir
            .cross(shoulder_axis)
            .scale(self.handedness)
            .normalize_or(fwd.scale(0.5) + right.scale(-0.86));

        let upper_arm_len = UPPER_ARM_LEN * hs;
        let forearm_len = FOREARM_LEN * hs;
        let reach = lerp(
            lerp(0.06 * hs, upper_arm_len + forearm_len - 0.015 * hs, self.arm_extension),
            lerp(0.00, 0.14 * hs, self.arm_extension),
            quinte_blend,
        );
        // Base wrist target for normal/extended & outside-line poses.
        // Small mouse swings stay within the wrist deadzone (<= 0.28 rad) keeping the arm stationary;
        // wider mouse swings gently carry the hand/forearm vertically and laterally with the swing.
        let wide_deadzone = 0.28;
        let wide_span = (MAX_WRIST_PITCH - wide_deadzone).max(0.1);
        let wide_p = clamp(
            self.wrist_pitch.signum()
                * ((self.wrist_pitch.abs() - wide_deadzone).max(0.0) / wide_span),
            -1.2,
            1.2,
        );
        let wide_y = clamp(
            self.wrist_yaw.signum()
                * ((self.wrist_yaw.abs() - wide_deadzone).max(0.0) / wide_span),
            -1.2,
            1.2,
        );
        let follow_scale = (1.0 - inside_retract) * (1.0 - 0.75 * quinte_blend) * hs;
        let wide_arm_follow =
            up.scale(wide_p * 0.10 * follow_scale) + right.scale(wide_y * 0.12 * follow_scale);

        let retract_outside_offset = right.scale(-0.04 * hs * outside_retract);
        let base_wrist_target = base_sword_shoulder
            + fwd.scale(reach)
            + up.scale(self.line_y * hs)
            + right.scale(self.line_lat * hs)
            + retract_outside_offset
            + wide_arm_follow;
        // Full inside-line retraction (Quarte 4 / Septime 7) brings the hand directly in front of the
        // chest/abdomen plane so the upper arm tucks straight down alongside the torso.
        let inside_retract_wrist = chest
            + chest_front.scale(0.175 * hs)
            + up.scale(self.line_y * hs)
            + shoulder_axis.scale(-0.02 * hs);
        let mut wrist_target = base_wrist_target.lerp(inside_retract_wrist, inside_retract);
        let total_infight = prime_w + quinte_w + duck_sep_w;
        if !self.infighting_smooth_enabled {
            if high_infight_blend > 0.0 {
                let infight_wrist = if self.guard_line == GuardLine::Quinte {
                    base_sword_shoulder
                        + fwd.scale(-0.14 * hs)
                        + up.scale(0.40 * hs)
                        + right.scale(0.08 * hs)
                } else {
                    base_sword_shoulder
                        + fwd.scale(0.02 * hs)
                        + chest_front.scale(0.15 * hs)
                        + up.scale(0.24 * hs)
                        + right.scale(-0.10 * hs)
                };
                wrist_target = wrist_target.lerp(infight_wrist, high_infight_blend);
            } else if duck_sep_w > 0.0 {
                let duck_septime_wrist = chest
                    + chest_front.scale(0.20 * hs)
                    + fwd.scale(-0.14 * hs)
                    + up.scale(-0.24 * hs);
                wrist_target = wrist_target.lerp(duck_septime_wrist, duck_sep_w);
            }
        } else if total_infight > 1e-6 {
            // Smoothly blend Prime (1), Quinte (5), and Duck + Septime (7) infighting retraction
            // targets using the slewed blend weights so rapid guard-line toggles never flicker.
            let prime_wrist = base_sword_shoulder
                + fwd.scale(0.02 * hs)
                + chest_front.scale(0.15 * hs)
                + up.scale(0.24 * hs)
                + right.scale(-0.10 * hs);
            let quinte_wrist = base_sword_shoulder
                + fwd.scale(-0.14 * hs)
                + up.scale(0.40 * hs)
                + right.scale(0.08 * hs);
            let duck_septime_wrist = chest
                + chest_front.scale(0.20 * hs)
                + fwd.scale(-0.14 * hs)
                + up.scale(-0.24 * hs);
            let blended_infight_wrist = (prime_wrist.scale(prime_w)
                + quinte_wrist.scale(quinte_w)
                + duck_septime_wrist.scale(duck_sep_w))
            .scale(1.0 / total_infight);
            wrist_target = wrist_target.lerp(blended_infight_wrist, clamp(total_infight, 0.0, 1.0));
        }

        let normal_elbow_pole = if self.en_garde_v2_enabled
            && matches!(
                self.guard_line,
                GuardLine::Tierce | GuardLine::Quarte | GuardLine::Sixte
            ) {
            // Float the weapon elbow ~1 fist-width forward & clear of the ribs (relaxed & dropped)
            up.scale(-0.88) + right.scale(0.42) + fwd.scale(0.18)
        } else {
            up.scale(-0.85) + right.scale(0.45) + fwd.scale(-0.20)
        };
        let quinte_elbow_pole = up.scale(-0.15) + right.scale(0.88) + fwd.scale(0.32);
        let outside_retract_pole = fwd.scale(-0.75) + up.scale(-0.55) + right.scale(0.65);
        // Inside-line retraction drops the upper arm straight down outside the torso along shoulder_axis
        let inside_retract_pole = up.scale(-0.92) + shoulder_axis.scale(0.65);
        let retract_elbow_pole = outside_retract_pole.lerp(inside_retract_pole, inside_blend);
        let elbow_n = 0.045 * smooth_noise_1d(self.anim_time * 1.15, noise_seed ^ 0x9999);
        let mut sword_elbow_pole = normal_elbow_pole
            .lerp(retract_elbow_pole, retract_blend)
            .lerp(quinte_elbow_pole, quinte_blend)
            + right.scale(elbow_n + recoil_yaw * 0.6)
            + up.scale(recoil_shoulder_y * 2.5);
        if !self.infighting_smooth_enabled {
            if high_infight_blend > 0.0 {
                let high_infight_pole = up.scale(0.82) + right.scale(0.65) + fwd.scale(-0.45);
                sword_elbow_pole = sword_elbow_pole.lerp(high_infight_pole, high_infight_blend);
            } else if duck_sep_w > 0.0 {
                let duck_septime_pole = up.scale(-0.85) + chest_front.scale(0.50) + fwd.scale(0.15);
                sword_elbow_pole = sword_elbow_pole.lerp(duck_septime_pole, duck_sep_w);
            }
        } else if total_infight > 1e-6 {
            let high_infight_pole = up.scale(0.82) + right.scale(0.65) + fwd.scale(-0.45);
            // Keep upper arm & forearm parallel with the FRONT of the torso (`chest_front`) while drawing back
            let duck_septime_pole = up.scale(-0.85) + chest_front.scale(0.50) + fwd.scale(0.15);
            let high_w = prime_w + quinte_w;
            let blended_pole = (high_infight_pole.scale(high_w)
                + duck_septime_pole.scale(duck_sep_w))
            .scale(1.0 / total_infight);
            sword_elbow_pole = sword_elbow_pole.lerp(blended_pole, clamp(total_infight, 0.0, 1.0));
        }
        let (sword_elbow, sword_wrist) = solve_two_bone_ik(
            sword_shoulder,
            wrist_target,
            upper_arm_len,
            forearm_len,
            sword_elbow_pole,
        );

        // Off-arm (rear balance arm): momentum-coupled second-order counterbalance.
        // Negative drive (retreat/braking) tucks slightly inward; positive drive (advance/lunge)
        // whips backward and downward to conserve angular momentum.
        let off_drive = clamp(self.off_arm_spring.y, -0.35, 1.20);
        let (off_hand_target, off_elbow_pole) = if self.offhand_v2_enabled {
            // Relaxed modern off-hand arm posture per weapon:
            // Upper arm hangs comfortably down & slightly back (not stretched behind the fencer),
            // and the forearm angles naturally toward the open side of the torso (-right) at a
            // relaxed ~95-100 deg bend with 0 deg forearm twist:
            // - Épée: relaxed at lower-chest / upper-waist height
            // - Foil: relaxed slightly lower at waist / lower-rib height
            // - Sabre: relaxed lowest near hip / waist height
            let (eg_f, eg_u, eg_r, tk_f, tk_u, tk_r, lg_f, lg_u, lg_r) = if self.is_sabre {
                (-0.22, -0.24, -0.24, -0.18, -0.27, -0.22, -0.55, -0.18, -0.12)
            } else if self.is_foil {
                (-0.24, -0.18, -0.26, -0.20, -0.21, -0.24, -0.55, -0.14, -0.14)
            } else {
                (-0.26, -0.14, -0.28, -0.22, -0.17, -0.25, -0.56, -0.10, -0.14)
            };
            let off_hand_en_garde = off_shoulder
                + fwd.scale(eg_f * hs)
                + up.scale(eg_u * hs)
                + right.scale(eg_r * hs);
            let off_hand_lunge = off_shoulder
                + fwd.scale(lg_f * hs)
                + up.scale(lg_u * hs)
                + right.scale(lg_r * hs);
            let off_hand_tuck = off_shoulder
                + fwd.scale(tk_f * hs)
                + up.scale(tk_u * hs)
                + right.scale(tk_r * hs);
            let base_target = if off_drive >= 0.0 {
                off_hand_en_garde.lerp(off_hand_lunge, off_drive.min(1.0))
                    + fwd.scale(-0.06 * hs * (off_drive - 1.0).max(0.0))
            } else {
                off_hand_en_garde.lerp(off_hand_tuck, (-off_drive / 0.35).min(1.0))
            };
            let lunge_w = clamp(off_drive, 0.0, 1.0);
            // Pole points down & slightly back so the elbow hangs naturally beside the rear ribs
            // while the forearm angles toward the open torso side (-right) with 0 deg twist.
            let base_pole = (fwd.scale(-0.55) + up.scale(-0.82))
                .lerp(fwd.scale(-0.65) + up.scale(-0.70) + right.scale(-0.25), lunge_w);

            // Deterministic organic multi-harmonic shoulder rotations scaled by footwork movement
            // (tapered softly during full lunge so the counterweight whip stays crisp).
            let t = self.off_arm_motion_time;
            let seed = if self.facing >= 0.0 { 0.0 } else { 3.713 };
            let move_scale = (0.20 + 0.80 * self.off_arm_motion_energy) * (1.0 - 0.55 * lunge_w);
            let sin_d = |a: f64| sin_cos_det(a).0;
            let w_pitch = 0.52 * sin_d(t * 1.47 + seed)
                + 0.31 * sin_d(t * 2.71 + seed * 1.63 + 0.85)
                + 0.17 * sin_d(t * 4.39 + seed * 0.71 + 2.10);
            let w_yaw = 0.50 * sin_d(t * 1.19 + seed * 1.29 + 1.40)
                + 0.32 * sin_d(t * 2.33 + seed * 0.83 + 2.95)
                + 0.18 * sin_d(t * 3.87 + seed * 1.91 + 0.45);
            let w_roll = 0.55 * sin_d(t * 1.03 + seed * 2.11 + 2.30)
                + 0.28 * sin_d(t * 2.11 + seed * 1.17 + 0.60)
                + 0.17 * sin_d(t * 3.53 + seed * 1.43 + 3.80);

            let pitch_rad = w_pitch * 0.095 * move_scale; // up to ~±5.4 deg
            let yaw_rad = w_yaw * 0.105 * move_scale;     // up to ~±6.0 deg
            let roll_rad = w_roll * 0.110 * move_scale;   // up to ~±6.3 deg

            let rot_axis = |v: Vec3, axis: Vec3, ang: f64| -> Vec3 {
                let (s, c) = sin_cos_det(ang);
                v.scale(c) + axis.cross(v).scale(s) + axis.scale(axis.dot(v) * (1.0 - c))
            };

            let mut rel = base_target - off_shoulder;
            let mut pole = base_pole;
            rel = rot_axis(rel, right, pitch_rad);
            rel = rot_axis(rel, up, yaw_rad);
            pole = rot_axis(pole, right, pitch_rad);
            pole = rot_axis(pole, up, yaw_rad);
            let roll_axis = rel.normalize_or(fwd.scale(-1.0));
            pole = rot_axis(pole, roll_axis, roll_rad);

            (off_shoulder + rel, pole)
        } else {
            let off_hand_en_garde =
                off_shoulder + fwd.scale(-0.28 * hs) + up.scale(0.24 * hs) + right.scale(-0.10 * hs);
            let off_hand_lunge =
                off_shoulder + fwd.scale(-0.48 * hs) + up.scale(-0.14 * hs) + right.scale(-0.16 * hs);
            let off_hand_tuck =
                off_shoulder + fwd.scale(-0.18 * hs) + up.scale(0.18 * hs) + right.scale(-0.04 * hs);
            let target = if off_drive >= 0.0 {
                off_hand_en_garde.lerp(off_hand_lunge, off_drive.min(1.0))
                    + fwd.scale(-0.06 * hs * (off_drive - 1.0).max(0.0))
            } else {
                off_hand_en_garde.lerp(off_hand_tuck, (-off_drive / 0.35).min(1.0))
            };
            let pole = fwd.scale(-0.7) + up.scale(-0.6) + right.scale(-0.3);
            (target, pole)
        };
        let (off_elbow, off_hand) = solve_two_bone_ik(
            off_shoulder,
            off_hand_target,
            upper_arm_len,
            forearm_len,
            off_elbow_pole,
        );

        // Phase 1 reference blade rod extending along guard line + wrist aim (FIE constant BLADE_LEN!)
        let (sp, cp) = sin_cos_det(self.wrist_pitch);
        let (sy, cy) = sin_cos_det(self.wrist_yaw);
        let blade_dir =
            (fwd.scale(cp * cy) + up.scale(sp) + right.scale(cp * sy)).normalize_or(fwd);
        let blade_tip = sword_wrist + blade_dir.scale(BLADE_LEN);

        self.pose = SkeletonPose {
            pelvis,
            chest,
            neck,
            head_top,
            front_hip,
            front_knee,
            front_ankle,
            front_toe,
            rear_hip,
            rear_knee,
            rear_ankle,
            rear_toe,
            sword_shoulder,
            sword_elbow,
            sword_wrist,
            off_shoulder,
            off_elbow,
            off_hand,
            blade_tip,
            body_scale: hs,
        };
    }

    /// Emits wireframe `BoneInstance` segments for this fencer into `out`.
    pub fn write_bones(&self, team_index: u8, out: &mut Vec<BoneInstance>) {
        let base_style = if team_index == 0 { 0.0_f32 } else { 10.0_f32 };
        let body = base_style;
        let sword_arm = base_style + 1.0;

        let hs = self.height_scale() as f32;
        let p = &self.pose;
        let push = |out: &mut Vec<BoneInstance>, a: Vec3, b: Vec3, radius: f32, style: f32| {
            out.push(BoneInstance {
                start: a.to_f32_array(),
                radius,
                end: b.to_f32_array(),
                style,
            });
        };

        // Full abdomen/pelvis octagonal prism (bottom half forms the pelvis/lower abdomen;
        // top half is cleanly enclosed & occluded by the upper-chest trapezoidal prism).
        push(out, p.pelvis, p.chest, 0.110 * hs, body);
        push(out, p.chest, p.neck, 0.048 * hs, body);
        push(out, p.neck, p.head_top, 0.095 * hs, body);

        // Front leg & foot
        push(out, p.front_hip, p.front_knee, 0.068 * hs, body);
        push(out, p.front_knee, p.front_ankle, 0.052 * hs, body);
        push(out, p.front_ankle, p.front_toe, 0.036 * hs, body);

        // Rear leg & foot
        push(out, p.rear_hip, p.rear_knee, 0.068 * hs, body);
        push(out, p.rear_knee, p.rear_ankle, 0.052 * hs, body);
        push(out, p.rear_ankle, p.rear_toe, 0.036 * hs, body);

        // Off-arm
        push(out, p.off_shoulder, p.off_elbow, 0.044 * hs, body);
        push(out, p.off_elbow, p.off_hand, 0.036 * hs, body);

        // Sword arm (highlighted — connects to deflected wrist/guard position during heavy binds)
        let active_wrist = self.blade.nodes[0];
        push(out, p.sword_shoulder, p.sword_elbow, 0.046 * hs, sword_arm);
        push(out, p.sword_elbow, active_wrist, 0.038 * hs, sword_arm);

        // Bell guard + N-segment elastic blade chain
        self.blade.write_bones(team_index, self.facing, out);

        // CoM plumb line (vertical from CoM straight to piste floor) + base-of-support floor bracket
        let com_style = base_style + 3.0;
        let com_floor = Vec3::new(self.com_world.x, 0.006, self.com_world.z);
        push(out, self.com_world, com_floor, 0.011, com_style);
        let bos_a = Vec3::new(self.rear_foot_x, 0.008, self.root_z);
        let bos_b = Vec3::new(self.front_foot_x, 0.008, self.root_z);
        push(out, bos_a, bos_b, 0.007, com_style);
    }

    /// Emits 8 vertices forming an anatomically oriented upside-down trapezoidal torso prism
    /// (broad at the shoulders, tapering down to a narrower waist, flattened front-to-back).
    /// Layout: `0..4` = waist ring (CCW), `4..8` = shoulder ring (CCW).
    pub fn write_torso_prism(&self, team_index: u8, out: &mut Vec<PrismVertex>) {
        let style = if team_index == 0 { 0.0_f32 } else { 10.0_f32 };
        let p = &self.pose;

        let spine_dir = (p.chest - p.pelvis).normalize_or(Vec3::Y);
        let shoulder_dir =
            (p.sword_shoulder - p.off_shoulder).normalize_or(Vec3::new(self.facing, 0.0, 0.0));
        // Orthogonal chest front-back normal (preserve outward sign under Z reflection)
        let chest_normal = spine_dir
            .cross(shoulder_dir)
            .scale(self.handedness)
            .normalize_or(Vec3::new(0.0, 0.0, self.lat_sign()));

        // Flush with the widest mid-ring (50% height, radius = 0.110 * 1.08 = 0.1188 m) of the
        // octagonal abdomen prism so the bottom of the trapezoid looks continuous, flaring +20% to chest.
        let hs = self.height_scale();
        let waist_w = 0.1188 * hs;
        let waist_d = 0.1188 * hs;
        let chest_w = 0.1426 * hs;
        let chest_d = 0.105 * hs;

        let abdomen_center = p.pelvis.lerp(p.chest, 0.50);
        let chest_center = p.chest;

        let ring = |center: Vec3, hw: f64, hd: f64| -> [Vec3; 4] {
            [
                center + shoulder_dir.scale(hw) + chest_normal.scale(hd),
                center - shoulder_dir.scale(hw) + chest_normal.scale(hd),
                center - shoulder_dir.scale(hw) - chest_normal.scale(hd),
                center + shoulder_dir.scale(hw) - chest_normal.scale(hd),
            ]
        };

        for v in ring(abdomen_center, waist_w, waist_d) {
            out.push(PrismVertex {
                pos: v.to_f32_array(),
                style,
            });
        }
        for v in ring(chest_center, chest_w, chest_d) {
            out.push(PrismVertex {
                pos: v.to_f32_array(),
                style,
            });
        }
    }

    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_f64(self.facing);
        h.write_f64(self.root_x);
        h.write_f64(self.root_vx);
        h.write_f64(self.root_z);
        h.write_f64(self.hip_y);
        h.write_f64(self.torso_lean);
        h.write_f64(self.torso_yaw);
        h.write_f64(self.front_foot_x);
        h.write_f64(self.rear_foot_x);
        h.write_f64(self.front_foot_lift);
        h.write_f64(self.rear_foot_lift);
        h.write_f64(self.last_step_dir);
        h.write_f64(self.reversal_window);
        self.footwork.hash_into(h);
        h.write_f64(self.action_cooldown);
        h.write_f64(self.arm_extension);
        h.write_u8(self.guard_line as u8);
        h.write_f64(self.line_y);
        h.write_f64(self.line_lat);
        h.write_f64(self.wrist_pitch);
        h.write_f64(self.wrist_yaw);
        self.blade.hash_into(h);
        h.write_vec3(self.com_world);
        h.write_vec3(self.swing_com_shift);
        h.write_f64(self.swing_instability);
        h.write_f64(self.com_offset_ratio);
        h.write_f64(self.lunge_mult);
        h.write_f64(self.parry_mult);
        h.write_f64(self.precision_jitter);
        h.write_vec3(self.pose.sword_wrist);
        h.write_vec3(self.pose.blade_tip);
        h.write_u8(self.stance as u8);
        h.write_f64(self.stance_cooldown);
        h.write_u8(self.stance_change_dir as u8);
        h.write_f64(self.leg_stamina);
        if self.french_grip {
            h.write_u8(1);
        }
        self.stats.hash_into(h);
        if (self.height_m - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
            h.write_f64(self.height_m);
        }
        if self.momentum_enabled {
            h.write_f64(self.footwork_momentum);
            h.write_u8(self.prev_footwork_cmd as u8);
        }
        if self.infighting_enabled && self.infighting_smooth_enabled {
            h.write_f64(self.prime_infight_blend);
            h.write_f64(self.quinte_infight_blend);
            h.write_f64(self.duck_septime_blend);
        }
        if self.fleche_recovery_timer > 0.0 {
            h.write_f64(self.fleche_recovery_timer);
        }
        if self.balestra_hop_window > 0.0 {
            h.write_f64(self.balestra_hop_window);
        }
        if self.offhand_v2_enabled {
            h.write_f64(self.off_arm_motion_time);
            h.write_f64(self.off_arm_motion_energy);
        }
        h.write_f64(self.anim_time);
        h.write_f64(self.hip_y_spring.yd);
        h.write_f64(self.off_arm_spring.y);
        h.write_f64(self.recoil_yaw_spring.y);
    }
}

/// Shoulder-relative `(vertical_y, lateral_right)` offsets for each canonical guard line.
#[inline]
pub fn guard_line_offsets(line: GuardLine) -> (f64, f64) {
    match line {
        GuardLine::Prime => (0.14, -0.22),    // Pronated high-inside sweeping down (1)
        GuardLine::Seconde => (-0.26, 0.22),  // Pronated low-outside flank/belly (2)
        GuardLine::Tierce => (0.04, 0.20),    // Pronated high-outside / Sabre en-garde (3)
        GuardLine::Quarte => (0.02, -0.15),   // High inside (4)
        GuardLine::Quinte => (0.36, 0.12),    // High overhead head parry (5) clearing forehead/Mask
        GuardLine::Sixte => (0.02, 0.16),     // High outside (6)
        GuardLine::Septime => (-0.34, -0.16), // Low inside (7)
        GuardLine::Octave => (-0.34, 0.18),   // Low outside (8)
    }
}

#[inline]
fn step_cmd_dir(cmd: FootworkCmd) -> f64 {
    match cmd {
        FootworkCmd::Advance => 1.0,
        FootworkCmd::Retreat => -1.0,
        _ => 0.0,
    }
}

/// Outer safety clamp beyond the regulation `±7.0 m` piste so fencers can physically step off
/// the rear boundary (triggering a FIE boundary touch penalty in `sim.rs`) without numerical runaway.
const PISTE_OUTER_SAFETY: f64 = PISTE_HALF_LENGTH + 2.0;

#[inline]
fn clamp_piste_x(x: f64) -> f64 {
    clamp(x, -PISTE_OUTER_SAFETY, PISTE_OUTER_SAFETY)
}
