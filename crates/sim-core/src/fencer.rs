//! Articulated 3D fencer skeleton, fencing forms, footwork state machine,
//! analytic 2-bone IK, and zero-copy `BoneInstance` export.

use crate::input::{ArmCmd, FootworkCmd, GuardLine, InputState};
use crate::math::{clamp, lerp, sin_cos_det, smoothstep, solve_two_bone_ik, Fnv1a64, Vec3};

/// Regulation fencing piste dimensions (meters).
pub const PISTE_HALF_LENGTH: f64 = 7.0;
pub const PISTE_HALF_WIDTH: f64 = 0.75;
pub const EN_GARDE_X: f64 = 2.0;

// Athletic fencer segment lengths (~1.78 m tall)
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
pub const EN_GARDE_FRONT_OFFSET: f64 = 0.34;
pub const EN_GARDE_REAR_OFFSET: f64 = -0.32;
pub const EN_GARDE_STANCE_WIDTH: f64 = EN_GARDE_FRONT_OFFSET - EN_GARDE_REAR_OFFSET;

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

/// Tunable footwork & form parameters (editable live in the Phase 1 Form Sandbox).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FormParams {
    pub advance_speed: f64,
    pub retreat_speed: f64,
    pub footwork_accel: f64,
    pub direction_change_accel: f64,
    pub lunge_reach: f64,
    pub lunge_duration: f64,
    pub recover_duration: f64,
    pub fleche_speed: f64,
    pub fleche_duration: f64,
}

impl Default for FormParams {
    fn default() -> Self {
        Self {
            advance_speed: 2.35,
            retreat_speed: 2.15,
            footwork_accel: 18.0,
            direction_change_accel: 30.0,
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
        h.write_f64(self.advance_speed);
        h.write_f64(self.retreat_speed);
        h.write_f64(self.footwork_accel);
        h.write_f64(self.direction_change_accel);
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
    LungeDrive {
        progress: f64,
        anchor_rear_x: f64,
        start_root_x: f64,
        start_front_x: f64,
    },
    LungeHold {
        hold_time: f64,
        anchor_rear_x: f64,
    },
    Recovering {
        progress: f64,
        start_root_x: f64,
        target_root_x: f64,
        start_front_x: f64,
        start_rear_x: f64,
    },
    Fleche {
        timer: f64,
        stride_phase: f64,
    },
}

impl FootworkState {
    pub fn label(self) -> &'static str {
        match self {
            Self::EnGarde => "En Garde",
            Self::LungeDrive { .. } => "Lunge",
            Self::LungeHold { .. } => "Lunge (Hold)",
            Self::Recovering { .. } => "Recover",
            Self::Fleche { .. } => "Fleche",
        }
    }

    pub fn code(self) -> u8 {
        match self {
            Self::EnGarde => 0,
            Self::LungeDrive { .. } => 1,
            Self::LungeHold { .. } => 2,
            Self::Recovering { .. } => 3,
            Self::Fleche { .. } => 4,
        }
    }

    pub fn hash_into(self, h: &mut Fnv1a64) {
        h.write_u8(self.code());
        match self {
            Self::EnGarde => {}
            Self::LungeDrive {
                progress,
                anchor_rear_x,
                start_root_x,
                start_front_x,
            } => {
                h.write_f64(progress);
                h.write_f64(anchor_rear_x);
                h.write_f64(start_root_x);
                h.write_f64(start_front_x);
            }
            Self::LungeHold {
                hold_time,
                anchor_rear_x,
            } => {
                h.write_f64(hold_time);
                h.write_f64(anchor_rear_x);
            }
            Self::Recovering {
                progress,
                start_root_x,
                target_root_x,
                start_front_x,
                start_rear_x,
            } => {
                h.write_f64(progress);
                h.write_f64(start_root_x);
                h.write_f64(target_root_x);
                h.write_f64(start_front_x);
                h.write_f64(start_rear_x);
            }
            Self::Fleche {
                timer,
                stride_phase,
            } => {
                h.write_f64(timer);
                h.write_f64(stride_phase);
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
    /// Torso yaw angle from facing direction (radians, ~1.05 rad = 60 deg sideways en garde).
    pub torso_yaw: f64,

    /// World X positions of front and rear ankles.
    pub front_foot_x: f64,
    pub rear_foot_x: f64,
    /// Vertical lift of each foot during stepping/lunging (meters).
    pub front_foot_lift: f64,
    pub rear_foot_lift: f64,
    /// Continuous stepping cycle phase in `[0, 1)`.
    pub step_phase: f64,
    /// Direction of the current step cycle (`+1.0` advance, `-1.0` retreat, `0.0` settled).
    pub step_dir: f64,

    /// Current footwork state machine.
    pub footwork: FootworkState,
    /// Cooldown before another lunge/fleche can start (seconds).
    pub action_cooldown: f64,

    /// Sword-arm extension ratio in `[0.0, 1.0]`.
    pub arm_extension: f64,
    /// Active guard line.
    pub guard_line: GuardLine,
    /// Smoothed guard line offsets (shoulder-relative vertical & lateral).
    pub line_y: f64,
    pub line_lat: f64,
    /// Smoothed wrist aim pitch/yaw (radians, Phase 1 reference rod; Phase 2 replaces with PD elastic blade).
    pub wrist_pitch: f64,
    pub wrist_yaw: f64,

    /// Cached world-space skeleton pose updated every sub-step.
    pub pose: SkeletonPose,
}

impl FencerState {
    pub fn new(facing: f64, start_x: f64) -> Self {
        let (line_y, line_lat) = guard_line_offsets(GuardLine::Sixte);
        let mut f = Self {
            facing,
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
            step_phase: 0.0,
            step_dir: 0.0,
            footwork: FootworkState::EnGarde,
            action_cooldown: 0.0,
            arm_extension: 0.38,
            guard_line: GuardLine::Sixte,
            line_y,
            line_lat,
            wrist_pitch: 0.0,
            wrist_yaw: 0.0,
            pose: SkeletonPose::default(),
        };
        f.solve_skeleton();
        f
    }

    /// Steps fencer kinematics by `dt` (seconds, called at 480 Hz sub-step).
    pub fn step(&mut self, input: InputState, params: &FormParams, dt: f64) {
        self.action_cooldown = (self.action_cooldown - dt).max(0.0);
        self.guard_line = input.line;

        // 1. Update footwork state machine
        match self.footwork {
            FootworkState::EnGarde => {
                self.step_en_garde(input.footwork, params, dt);
            }
            FootworkState::LungeDrive {
                mut progress,
                anchor_rear_x,
                start_root_x,
                start_front_x,
            } => {
                let dur = params.lunge_duration.max(0.10);
                progress += dt / dur;
                let p = clamp(progress, 0.0, 1.0);
                let ease = 1.0 - (1.0 - p) * (1.0 - p) * (1.0 - p);

                // Keep hip travel within anatomical rear-leg reach (~0.72 m horizontal at hip_y = 0.62 m)
                let desired_hip_travel = params.lunge_reach * 0.55;
                let max_root_from_rear = 0.72;
                let max_root_x = anchor_rear_x + self.facing * max_root_from_rear;
                let unclamped_target_root = start_root_x + self.facing * desired_hip_travel;
                let target_root = if self.facing > 0.0 {
                    clamp_piste_x(unclamped_target_root.min(max_root_x))
                } else {
                    clamp_piste_x(unclamped_target_root.max(max_root_x))
                };

                let prev_x = self.root_x;
                self.root_x = lerp(start_root_x, target_root, ease);
                self.root_vx = (self.root_x - prev_x) / dt;

                // Rear foot stays planted; front foot kicks out cleanly from actual entry position
                self.rear_foot_x = anchor_rear_x;
                self.rear_foot_lift = 0.0;
                let front_target = clamp_piste_x(start_front_x + self.facing * params.lunge_reach);
                self.front_foot_x = lerp(start_front_x, front_target, ease);
                let (sin_lift, _) = sin_cos_det(p * core::f64::consts::PI);
                self.front_foot_lift = 0.085 * sin_lift.max(0.0);

                // Drop hips low into athletic lunge & slight upright lean
                self.hip_y = lerp(EN_GARDE_HIP_Y, 0.62, smoothstep(p));
                self.torso_lean = lerp(0.08, 0.22, smoothstep(p));
                self.torso_yaw = lerp(1.02, 1.12, smoothstep(p));

                if progress >= 1.0 {
                    self.footwork = FootworkState::LungeHold {
                        hold_time: 0.0,
                        anchor_rear_x,
                    };
                    self.root_vx = 0.0;
                    self.front_foot_lift = 0.0;
                } else {
                    self.footwork = FootworkState::LungeDrive {
                        progress,
                        anchor_rear_x,
                        start_root_x,
                        start_front_x,
                    };
                }
            }
            FootworkState::LungeHold {
                mut hold_time,
                anchor_rear_x,
            } => {
                hold_time += dt;
                self.root_vx = 0.0;
                self.hip_y = 0.62;
                self.torso_lean = 0.22;
                self.front_foot_lift = 0.0;
                self.rear_foot_lift = 0.0;

                let wants_recover =
                    matches!(input.footwork, FootworkCmd::Recover | FootworkCmd::Retreat)
                        || hold_time >= 0.42;

                if wants_recover {
                    // Recover back toward rear anchor (or advance-recover if Advance held)
                    let target_root = if input.footwork == FootworkCmd::Advance {
                        clamp_piste_x(self.root_x + self.facing * 0.16)
                    } else {
                        clamp_piste_x(anchor_rear_x - self.facing * EN_GARDE_REAR_OFFSET)
                    };
                    self.footwork = FootworkState::Recovering {
                        progress: 0.0,
                        start_root_x: self.root_x,
                        target_root_x: target_root,
                        start_front_x: self.front_foot_x,
                        start_rear_x: self.rear_foot_x,
                    };
                } else {
                    self.footwork = FootworkState::LungeHold {
                        hold_time,
                        anchor_rear_x,
                    };
                }
            }
            FootworkState::Recovering {
                mut progress,
                start_root_x,
                target_root_x,
                start_front_x,
                start_rear_x,
            } => {
                let dur = params.recover_duration.max(0.10);
                progress += dt / dur;
                let p = clamp(progress, 0.0, 1.0);
                let s = smoothstep(p);

                let prev_x = self.root_x;
                self.root_x = lerp(start_root_x, target_root_x, s);
                self.root_vx = (self.root_x - prev_x) / dt;

                let end_front = clamp_piste_x(target_root_x + self.facing * EN_GARDE_FRONT_OFFSET);
                let end_rear = clamp_piste_x(target_root_x + self.facing * EN_GARDE_REAR_OFFSET);
                self.front_foot_x = lerp(start_front_x, end_front, s);
                self.rear_foot_x = lerp(start_rear_x, end_rear, s);

                let (sin_lift, _) = sin_cos_det(p * core::f64::consts::PI);
                self.front_foot_lift = 0.05 * sin_lift.max(0.0);
                self.rear_foot_lift = 0.0;

                self.hip_y = lerp(0.62, EN_GARDE_HIP_Y, s);
                self.torso_lean = lerp(0.22, 0.08, s);
                self.torso_yaw = lerp(1.12, 1.02, s);

                if progress >= 1.0 {
                    self.footwork = FootworkState::EnGarde;
                    self.root_vx = 0.0;
                    self.front_foot_lift = 0.0;
                    self.step_phase = 0.0;
                    self.step_dir = 0.0;
                    self.action_cooldown = 0.12;
                } else {
                    self.footwork = FootworkState::Recovering {
                        progress,
                        start_root_x,
                        target_root_x,
                        start_front_x,
                        start_rear_x,
                    };
                }
            }
            FootworkState::Fleche {
                mut timer,
                mut stride_phase,
            } => {
                timer += dt;
                let dur = params.fleche_duration.max(0.18);
                let p = clamp(timer / dur, 0.0, 1.0);

                // Explosive burst tapering down in final 25%
                let speed_env = if p < 0.75 {
                    1.0
                } else {
                    lerp(1.0, 0.25, (p - 0.75) / 0.25)
                };
                self.root_vx = self.facing * params.fleche_speed * speed_env;
                self.root_x = clamp_piste_x(self.root_x + self.root_vx * dt);

                // Rapid crossover footwork (rear foot crosses past lead foot)
                stride_phase += dt * 4.8;
                let (s_wave, c_wave) = sin_cos_det(stride_phase * core::f64::consts::TAU);
                self.front_foot_x = clamp_piste_x(self.root_x + self.facing * (0.42 * s_wave));
                self.rear_foot_x = clamp_piste_x(self.root_x - self.facing * (0.42 * s_wave));
                self.front_foot_lift = (0.11 * c_wave).max(0.0);
                self.rear_foot_lift = (0.11 * (-c_wave)).max(0.0);

                self.hip_y = lerp(0.84, 0.78, smoothstep((p * 3.0).min(1.0)));
                self.torso_lean = 0.38;
                self.torso_yaw = 0.72;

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

        // 2. Update sword arm extension & guard line smoothly
        let mut target_ext = match input.arm {
            ArmCmd::Extend => 1.0,
            ArmCmd::Retract => 0.08,
            ArmCmd::Neutral => 0.38,
        };
        // Lunge and flèche authentically drive the sword arm out to full extension
        if matches!(
            self.footwork,
            FootworkState::LungeDrive { .. }
                | FootworkState::LungeHold { .. }
                | FootworkState::Fleche { .. }
        ) {
            target_ext = 1.0;
        }
        let ext_rate = if target_ext > self.arm_extension {
            14.0
        } else {
            10.0
        };
        self.arm_extension += (target_ext - self.arm_extension) * clamp(ext_rate * dt, 0.0, 1.0);

        let (target_ly, target_llat) = guard_line_offsets(self.guard_line);
        let line_alpha = clamp(16.0 * dt, 0.0, 1.0);
        self.line_y += (target_ly - self.line_y) * line_alpha;
        self.line_lat += (target_llat - self.line_lat) * line_alpha;

        // Subtle reference blade tilt from wrist input (full elastic PD blade comes in Phase 2)
        let target_pitch = input.wrist_pitch_f64() * 0.45;
        let target_yaw = input.wrist_yaw_f64() * 0.45;
        let wrist_alpha = clamp(18.0 * dt, 0.0, 1.0);
        self.wrist_pitch += (target_pitch - self.wrist_pitch) * wrist_alpha;
        self.wrist_yaw += (target_yaw - self.wrist_yaw) * wrist_alpha;

        // 3. Solve full 3D articulated skeleton
        self.solve_skeleton();
    }

    fn step_en_garde(&mut self, cmd: FootworkCmd, params: &FormParams, dt: f64) {
        // Trigger lunge or flèche immediately from en garde
        if self.action_cooldown <= 0.0 {
            if cmd == FootworkCmd::Lunge {
                self.footwork = FootworkState::LungeDrive {
                    progress: 0.0,
                    anchor_rear_x: self.rear_foot_x,
                    start_root_x: self.root_x,
                    start_front_x: self.front_foot_x,
                };
                return;
            }
            if cmd == FootworkCmd::Fleche {
                self.footwork = FootworkState::Fleche {
                    timer: 0.0,
                    stride_phase: 0.0,
                };
                return;
            }
        }

        // Local-frame desired velocity (+ = advance toward opponent, - = retreat)
        let desired_local_v = match cmd {
            FootworkCmd::Advance => params.advance_speed,
            FootworkCmd::Retreat => -params.retreat_speed,
            _ => 0.0,
        };
        let desired_vx = desired_local_v * self.facing;

        // Use sharper acceleration when braking or reversing direction for crisp direction changes
        let reversing = (self.root_vx * desired_vx < -0.01)
            || (desired_vx.abs() < 0.01 && self.root_vx.abs() > 0.01);
        let accel = if reversing {
            params.direction_change_accel
        } else {
            params.footwork_accel
        };

        let dv = desired_vx - self.root_vx;
        let max_dv = accel * dt;
        if dv.abs() <= max_dv {
            self.root_vx = desired_vx;
        } else {
            self.root_vx += dv.signum() * max_dv;
        }

        let new_root = clamp_piste_x(self.root_x + self.root_vx * dt);
        if (new_root - self.root_x).abs() < 1e-12 && self.root_vx.abs() > 0.0 {
            self.root_vx = 0.0;
        }
        self.root_x = new_root;

        // 2-phase authentic fencing step cycle (front leads on advance, rear leads on retreat)
        let local_v = self.root_vx * self.facing;
        let speed = local_v.abs();
        let stride_len = 0.44;

        let mut target_front_off = EN_GARDE_FRONT_OFFSET;
        let mut target_rear_off = EN_GARDE_REAR_OFFSET;
        let mut target_front_lift = 0.0;
        let mut target_rear_lift = 0.0;

        if speed > 0.08 {
            let new_dir = if local_v > 0.0 { 1.0 } else { -1.0 };
            if self.step_dir != 0.0 && (new_dir - self.step_dir).abs() > 0.5 {
                // Immediately reset step phase on direction reversal so lead foot initiates cleanly
                self.step_phase = 0.0;
            }
            self.step_dir = new_dir;
            self.step_phase = (self.step_phase + (speed * dt) / stride_len) % 1.0;

            let p = self.step_phase;
            let amp = clamp(speed / params.advance_speed.max(0.5), 0.25, 1.0);
            if new_dir > 0.0 {
                // Advance: 0.0..0.55 front foot reaches forward; 0.55..1.0 rear foot closes up
                if p < 0.55 {
                    let t = p / 0.55;
                    let (s, _) = sin_cos_det(t * core::f64::consts::PI);
                    target_front_off += 0.14 * amp * smoothstep(t);
                    target_rear_off -= 0.05 * amp * smoothstep(t);
                    target_front_lift = 0.048 * amp * s.max(0.0);
                } else {
                    let t = (p - 0.55) / 0.45;
                    let (s, _) = sin_cos_det(t * core::f64::consts::PI);
                    target_front_off += 0.14 * amp * (1.0 - smoothstep(t));
                    target_rear_off -= 0.05 * amp * (1.0 - smoothstep(t));
                    target_rear_lift = 0.036 * amp * s.max(0.0);
                }
            } else {
                // Retreat: 0.0..0.55 rear foot reaches back; 0.55..1.0 front foot pulls back
                if p < 0.55 {
                    let t = p / 0.55;
                    let (s, _) = sin_cos_det(t * core::f64::consts::PI);
                    target_rear_off -= 0.14 * amp * smoothstep(t);
                    target_front_off += 0.05 * amp * smoothstep(t);
                    target_rear_lift = 0.048 * amp * s.max(0.0);
                } else {
                    let t = (p - 0.55) / 0.45;
                    let (s, _) = sin_cos_det(t * core::f64::consts::PI);
                    target_rear_off -= 0.14 * amp * (1.0 - smoothstep(t));
                    target_front_off += 0.05 * amp * (1.0 - smoothstep(t));
                    target_front_lift = 0.036 * amp * s.max(0.0);
                }
            }
        } else {
            self.step_dir = 0.0;
            self.step_phase = 0.0;
        }

        // Smoothly track foot targets so direction changes never pop
        let foot_alpha = clamp(24.0 * dt, 0.0, 1.0);
        let desired_front_x = clamp_piste_x(self.root_x + self.facing * target_front_off);
        let desired_rear_x = clamp_piste_x(self.root_x + self.facing * target_rear_off);
        self.front_foot_x += (desired_front_x - self.front_foot_x) * foot_alpha;
        self.rear_foot_x += (desired_rear_x - self.rear_foot_x) * foot_alpha;
        self.front_foot_lift += (target_front_lift - self.front_foot_lift) * foot_alpha;
        self.rear_foot_lift += (target_rear_lift - self.rear_foot_lift) * foot_alpha;

        // Subtle athletic bounce & lean while moving
        let (bounce_sin, _) = sin_cos_det(self.step_phase * core::f64::consts::TAU);
        let target_hip_y = EN_GARDE_HIP_Y
            - 0.015 * (speed / params.advance_speed.max(0.5)).min(1.0)
            + 0.012 * bounce_sin * (speed / params.advance_speed.max(0.5)).min(1.0);
        let target_lean = 0.08 + clamp(local_v * 0.045, -0.08, 0.12);

        let body_alpha = clamp(16.0 * dt, 0.0, 1.0);
        self.hip_y += (target_hip_y - self.hip_y) * body_alpha;
        self.torso_lean += (target_lean - self.torso_lean) * body_alpha;
        self.torso_yaw += (1.02 - self.torso_yaw) * body_alpha;
    }

    /// Computes exact 3D joint positions via analytic 2-bone IK.
    pub fn solve_skeleton(&mut self) {
        let fwd = Vec3::new(self.facing, 0.0, 0.0);
        let up = Vec3::Y;
        // Right-handed lateral axis (`forward × up = right`)
        let right = Vec3::new(0.0, 0.0, self.facing);

        let pelvis = Vec3::new(self.root_x, self.hip_y, self.root_z);

        // Torso spine leans slightly toward opponent
        let (sin_lean, cos_lean) = sin_cos_det(self.torso_lean);
        let spine_dir = fwd.scale(sin_lean) + up.scale(cos_lean);
        let chest = pelvis + spine_dir.scale(TORSO_LEN);
        let neck = chest + up.scale(NECK_LEN);
        let head_top = neck + up.scale(MASK_HEIGHT);

        // Sideways fencing profile: rotate shoulder/hip line by `torso_yaw`
        // For a right-handed fencer, lead (right) shoulder is forward + slightly right
        let (sin_yaw, cos_yaw) = sin_cos_det(self.torso_yaw);
        let shoulder_axis = fwd.scale(sin_yaw) + right.scale(cos_yaw);

        let front_hip = pelvis + shoulder_axis.scale(PELVIS_HALF_WIDTH);
        let rear_hip = pelvis - shoulder_axis.scale(PELVIS_HALF_WIDTH);
        let sword_shoulder = chest + shoulder_axis.scale(SHOULDER_HALF_WIDTH);
        let off_shoulder = chest - shoulder_axis.scale(SHOULDER_HALF_WIDTH);

        // Desired foot ankle positions
        let front_ankle_target = Vec3::new(
            self.front_foot_x,
            ANKLE_HEIGHT + self.front_foot_lift,
            self.root_z + self.facing * 0.06,
        );
        let rear_ankle_target = Vec3::new(
            self.rear_foot_x,
            ANKLE_HEIGHT + self.rear_foot_lift,
            self.root_z - self.facing * 0.06,
        );

        // Analytic 2-bone IK for legs (keep clamped ankles so thigh/shin never stretch)
        let front_knee_pole = fwd.scale(0.95) + right.scale(0.25);
        let (front_knee, front_ankle) = solve_two_bone_ik(
            front_hip,
            front_ankle_target,
            THIGH_LEN,
            SHIN_LEN,
            front_knee_pole,
        );

        // Rear knee bends outward along rear foot direction (-right + slightly back)
        let rear_knee_pole = right.scale(-0.85) + fwd.scale(-0.35);
        let (rear_knee, rear_ankle) = solve_two_bone_ik(
            rear_hip,
            rear_ankle_target,
            THIGH_LEN,
            SHIN_LEN,
            rear_knee_pole,
        );

        // Foot toes derived from clamped ankles
        let front_toe = front_ankle
            + fwd.scale(FOOT_LEN)
            + Vec3::new(0.0, -0.04 + self.front_foot_lift * 0.15, 0.0);
        // Rear foot is perpendicular to piste (toes pointing toward chest / -right)
        let rear_toe = rear_ankle
            + right.scale(-FOOT_LEN * 0.92)
            + fwd.scale(FOOT_LEN * 0.18)
            + Vec3::new(0.0, -0.04, 0.0);

        // Sword arm target from extension ratio + active guard line
        let reach = lerp(
            0.32,
            UPPER_ARM_LEN + FOREARM_LEN - 0.015,
            self.arm_extension,
        );
        let wrist_target =
            sword_shoulder + fwd.scale(reach) + up.scale(self.line_y) + right.scale(self.line_lat);
        let sword_elbow_pole = up.scale(-0.85) + right.scale(0.45) + fwd.scale(-0.20);
        let (sword_elbow, sword_wrist) = solve_two_bone_ik(
            sword_shoulder,
            wrist_target,
            UPPER_ARM_LEN,
            FOREARM_LEN,
            sword_elbow_pole,
        );

        // Off-arm (rear balance arm): raised scorpion pose in en garde, whips back & down in lunge
        let lunge_blend = match self.footwork {
            FootworkState::LungeDrive { progress, .. } => smoothstep(progress),
            FootworkState::LungeHold { .. } => 1.0,
            FootworkState::Recovering { progress, .. } => 1.0 - smoothstep(progress),
            FootworkState::Fleche { .. } => 0.85,
            FootworkState::EnGarde => 0.0,
        };
        let off_hand_en_garde =
            off_shoulder + fwd.scale(-0.28) + up.scale(0.24) + right.scale(-0.10);
        let off_hand_lunge = off_shoulder + fwd.scale(-0.48) + up.scale(-0.14) + right.scale(-0.16);
        let off_hand_target = off_hand_en_garde.lerp(off_hand_lunge, lunge_blend);
        let off_elbow_pole = fwd.scale(-0.7) + up.scale(-0.6) + right.scale(-0.3);
        let (off_elbow, off_hand) = solve_two_bone_ik(
            off_shoulder,
            off_hand_target,
            UPPER_ARM_LEN,
            FOREARM_LEN,
            off_elbow_pole,
        );

        // Phase 1 reference blade rod extending along guard line + wrist aim
        let (sp, cp) = sin_cos_det(self.wrist_pitch + 0.04);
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
        };
    }

    /// Emits wireframe `BoneInstance` segments for this fencer into `out`.
    pub fn write_bones(&self, team_index: u8, out: &mut Vec<BoneInstance>) {
        let base_style = if team_index == 0 { 0.0_f32 } else { 10.0_f32 };
        let body = base_style;
        let sword_arm = base_style + 1.0;
        let blade = base_style + 2.0;

        let p = &self.pose;
        let push = |out: &mut Vec<BoneInstance>, a: Vec3, b: Vec3, radius: f32, style: f32| {
            out.push(BoneInstance {
                start: a.to_f32_array(),
                radius,
                end: b.to_f32_array(),
                style,
            });
        };

        // Torso, pelvis, shoulders, neck, mask
        push(out, p.pelvis, p.chest, 0.115, body);
        push(out, p.rear_hip, p.front_hip, 0.055, body);
        push(out, p.off_shoulder, p.sword_shoulder, 0.055, body);
        push(out, p.chest, p.neck, 0.048, body);
        push(out, p.neck, p.head_top, 0.095, body);

        // Front leg & foot
        push(out, p.front_hip, p.front_knee, 0.068, body);
        push(out, p.front_knee, p.front_ankle, 0.052, body);
        push(out, p.front_ankle, p.front_toe, 0.036, body);

        // Rear leg & foot
        push(out, p.rear_hip, p.rear_knee, 0.068, body);
        push(out, p.rear_knee, p.rear_ankle, 0.052, body);
        push(out, p.rear_ankle, p.rear_toe, 0.036, body);

        // Off-arm
        push(out, p.off_shoulder, p.off_elbow, 0.044, body);
        push(out, p.off_elbow, p.off_hand, 0.036, body);

        // Sword arm (highlighted)
        push(out, p.sword_shoulder, p.sword_elbow, 0.046, sword_arm);
        push(out, p.sword_elbow, p.sword_wrist, 0.038, sword_arm);

        // Bell guard (short wide cylinder at wrist) + reference blade rod (4 visual segments)
        let blade_vec = p.blade_tip - p.sword_wrist;
        let blade_dir = blade_vec.normalize_or(Vec3::new(self.facing, 0.0, 0.0));
        let guard_end = p.sword_wrist + blade_dir.scale(0.045);
        push(out, p.sword_wrist, guard_end, 0.068, blade);

        // Tapered 4-segment visual blade (prepares exact bone count for Phase 2 elastic chain)
        let radii = [0.011_f32, 0.0085, 0.0065, 0.0045];
        for (i, &r) in radii.iter().enumerate() {
            let t0 = (i as f64) * 0.25;
            let t1 = ((i + 1) as f64) * 0.25;
            let a = guard_end.lerp(p.blade_tip, t0);
            let b = guard_end.lerp(p.blade_tip, t1);
            push(out, a, b, r, blade);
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
        h.write_f64(self.step_phase);
        h.write_f64(self.step_dir);
        self.footwork.hash_into(h);
        h.write_f64(self.action_cooldown);
        h.write_f64(self.arm_extension);
        h.write_u8(self.guard_line as u8);
        h.write_f64(self.line_y);
        h.write_f64(self.line_lat);
        h.write_f64(self.wrist_pitch);
        h.write_f64(self.wrist_yaw);
        h.write_vec3(self.pose.sword_wrist);
        h.write_vec3(self.pose.blade_tip);
    }
}

/// Shoulder-relative `(vertical_y, lateral_right)` offsets for each canonical guard line.
#[inline]
pub fn guard_line_offsets(line: GuardLine) -> (f64, f64) {
    match line {
        GuardLine::Quarte => (0.02, -0.15),   // High inside
        GuardLine::Sixte => (0.02, 0.16),     // High outside
        GuardLine::Septime => (-0.17, -0.14), // Low inside
        GuardLine::Octave => (-0.17, 0.16),   // Low outside
    }
}

#[inline]
fn clamp_piste_x(x: f64) -> f64 {
    clamp(x, -PISTE_HALF_LENGTH + 0.15, PISTE_HALF_LENGTH - 0.15)
}
