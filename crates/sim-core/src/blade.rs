//! 4-segment elastic blade chain with forte-to-foible stiffness gradient
//! and PD wrist torque controller.

use crate::fencer::{BoneInstance, BLADE_LEN};
use crate::math::{clamp, lerp, sin_cos_det, Fnv1a64, Vec3};

pub const BLADE_SEGMENTS: usize = 4;
pub const BLADE_NODES: usize = BLADE_SEGMENTS + 1;
pub const SEG_LEN: f64 = BLADE_LEN / (BLADE_SEGMENTS as f64); // 0.22 m each
pub const GUARD_RADIUS: f64 = 0.068;

/// Capsule radii for each of the 4 blade segments (forte -> foible).
pub const BLADE_SEG_RADII: [f64; BLADE_SEGMENTS] = [0.011, 0.0085, 0.0065, 0.0045];

/// Anatomical wrist/forearm aim limits (radians).
pub const MAX_WRIST_PITCH: f64 = 0.85;
pub const MAX_WRIST_YAW: f64 = 0.85;

/// Progressive per-segment elastic bend limits (forte stiff -> foible flexible; total <= ~58 deg)
/// and angular velocity clamp keeping 480 Hz integration unconditionally stable without hair-pin folds.
const MAX_SEG_BEND: [f64; BLADE_SEGMENTS] = [0.14, 0.22, 0.30, 0.36];
const MAX_OMEGA: f64 = 36.0;

/// Tunable elastic blade & PD wrist parameters (editable live in the Phase 2 Blade Sandbox).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BladeParams {
    /// Wrist PD proportional gain (N*m / rad).
    pub wrist_kp: f64,
    /// Wrist PD derivative damping (N*m*s / rad).
    pub wrist_kd: f64,
    /// Maximum anatomical wrist torque cap (N*m).
    pub max_wrist_torque: f64,
    /// Base angular spring stiffness at the forte (segment 0, N*m / rad).
    pub forte_stiffness: f64,
    /// Stiffness ratio at the foible (segment 3) relative to forte (`0.05..0.50`).
    pub foible_stiffness_ratio: f64,
    /// Angular damping scale for elastic blade oscillation decay.
    pub blade_damping: f64,
    /// Inertial whip coupling strength (controls flick bend amplitude).
    pub whip_coupling: f64,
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
        }
    }
}

impl BladeParams {
    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_f64(self.wrist_kp);
        h.write_f64(self.wrist_kd);
        h.write_f64(self.max_wrist_torque);
        h.write_f64(self.forte_stiffness);
        h.write_f64(self.foible_stiffness_ratio);
        h.write_f64(self.blade_damping);
        h.write_f64(self.whip_coupling);
    }

    /// Returns angular spring stiffness `k_i` for segment `i` (`0` = forte, `3` = foible).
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
}

/// Physical state of one fencer's 4-segment elastic blade and PD wrist joint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BladeState {
    /// Current wrist pitch & yaw orientation (radians) driven by PD torque controller.
    pub root_pitch: f64,
    pub root_yaw: f64,
    /// Wrist angular velocities (rad/s).
    pub root_omega_pitch: f64,
    pub root_omega_yaw: f64,
    /// Previous wrist angular velocities (for inertial flick coupling).
    pub prev_omega_pitch: f64,
    pub prev_omega_yaw: f64,

    /// Per-segment elastic bend angles relative to parent segment (radians).
    pub bend_pitch: [f64; BLADE_SEGMENTS],
    pub bend_yaw: [f64; BLADE_SEGMENTS],
    /// Per-segment elastic bend angular velocities (rad/s).
    pub bend_vel_pitch: [f64; BLADE_SEGMENTS],
    pub bend_vel_yaw: [f64; BLADE_SEGMENTS],

    /// World-space 5 node positions (0 = guard/wrist, 4 = tip) at start and end of sub-step.
    pub prev_nodes: [Vec3; BLADE_NODES],
    pub nodes: [Vec3; BLADE_NODES],
    /// Previous wrist world position for linear-acceleration whip coupling and arm-drive force.
    pub prev_wrist_pos: Vec3,
    pub prev_wrist_vel: Vec3,
    /// Damped 3D wrist deflection offset caused by heavy opponent arm-drive / bind forces.
    pub arm_deflection: Vec3,
    pub arm_deflection_vel: Vec3,

    /// Telemetry for HUD & AI observations.
    pub torque_saturation: f64,
    pub tip_speed: f64,
    pub max_bend_angle: f64,
}

impl BladeState {
    pub fn new(facing: f64, wrist_pos: Vec3, initial_pitch: f64) -> Self {
        let mut b = Self {
            root_pitch: initial_pitch,
            root_yaw: 0.0,
            root_omega_pitch: 0.0,
            root_omega_yaw: 0.0,
            prev_omega_pitch: 0.0,
            prev_omega_yaw: 0.0,
            bend_pitch: [0.0; BLADE_SEGMENTS],
            bend_yaw: [0.0; BLADE_SEGMENTS],
            bend_vel_pitch: [0.0; BLADE_SEGMENTS],
            bend_vel_yaw: [0.0; BLADE_SEGMENTS],
            prev_nodes: [wrist_pos; BLADE_NODES],
            nodes: [wrist_pos; BLADE_NODES],
            prev_wrist_pos: wrist_pos,
            prev_wrist_vel: Vec3::ZERO,
            arm_deflection: Vec3::ZERO,
            arm_deflection_vel: Vec3::ZERO,
            torque_saturation: 0.0,
            tip_speed: 0.0,
            max_bend_angle: 0.0,
        };
        b.rebuild_nodes(facing, wrist_pos);
        b.prev_nodes = b.nodes;
        b
    }

    /// Advances wrist PD torque controller and 4-segment elastic chain by one `480 Hz` sub-step.
    pub fn step_substep(
        &mut self,
        facing: f64,
        wrist_pos: Vec3,
        target_pitch: f64,
        target_yaw: f64,
        params: &BladeParams,
        dt: f64,
    ) {
        // Save previous node positions for swept-capsule CCD
        self.prev_nodes = self.nodes;

        let clamped_target_p = clamp(target_pitch, -MAX_WRIST_PITCH, MAX_WRIST_PITCH);
        let clamped_target_y = clamp(target_yaw, -MAX_WRIST_YAW, MAX_WRIST_YAW);

        // 1. PD Wrist Torque Controller: tau = clamp(Kp * err - Kd * omega, -tau_max, tau_max)
        let raw_tau_p = params.wrist_kp * (clamped_target_p - self.root_pitch)
            - params.wrist_kd * self.root_omega_pitch;
        let raw_tau_y = params.wrist_kp * (clamped_target_y - self.root_yaw)
            - params.wrist_kd * self.root_omega_yaw;
        let tau_max = params.max_wrist_torque.max(1.0);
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

        // Soft anatomical wrist stops
        if self.root_pitch > MAX_WRIST_PITCH {
            self.root_pitch = MAX_WRIST_PITCH;
            if self.root_omega_pitch > 0.0 {
                self.root_omega_pitch *= -0.15;
            }
        } else if self.root_pitch < -MAX_WRIST_PITCH {
            self.root_pitch = -MAX_WRIST_PITCH;
            if self.root_omega_pitch < 0.0 {
                self.root_omega_pitch *= -0.15;
            }
        }
        if self.root_yaw > MAX_WRIST_YAW {
            self.root_yaw = MAX_WRIST_YAW;
            if self.root_omega_yaw > 0.0 {
                self.root_omega_yaw *= -0.15;
            }
        } else if self.root_yaw < -MAX_WRIST_YAW {
            self.root_yaw = -MAX_WRIST_YAW;
            if self.root_omega_yaw < 0.0 {
                self.root_omega_yaw *= -0.15;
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

        // 2. 4-Segment Elastic Chain Integration (forte stiff -> foible whippy)
        // Effective distal moments of inertia per joint (decreasing toward tip)
        const SEG_INERTIA: [f64; BLADE_SEGMENTS] = [0.032, 0.017, 0.0085, 0.0038];
        // Inertial lag weights: whip propagates down the decreasing-stiffness chain
        const WHIP_WEIGHT: [f64; BLADE_SEGMENTS] = [0.22, 0.42, 0.68, 0.95];

        let root_alpha_p = (self.root_omega_pitch - self.prev_omega_pitch) / dt;
        let root_alpha_y = (self.root_omega_yaw - self.prev_omega_yaw) / dt;
        let linear_pitch_acc = clamp(wrist_acc.y, -40.0, 40.0) * 0.08;
        let linear_yaw_acc = clamp(wrist_acc.z * facing, -40.0, 40.0) * 0.08;

        let mut max_bend = 0.0_f64;
        for i in 0..BLADE_SEGMENTS {
            let k_base = params.segment_stiffness(i);
            let inertia = SEG_INERTIA[i];

            // Anisotropic V-channel blade cross-section:
            // - Bending DOWN (negative pitch) offers the least resistance (authentic downward flicks)
            // - Bending UP (positive pitch) offers noticeably more resistance
            // - Bending SIDEWAYS (yaw) offers the highest resistance & damping
            let k_pitch = if self.bend_pitch[i] < 0.0 {
                k_base * 0.78
            } else {
                k_base * 1.22
            };
            let k_yaw = k_base * 1.65;

            let zeta_pitch = (params.blade_damping
                * if self.bend_vel_pitch[i] < 0.0 {
                    0.72
                } else {
                    1.28
                })
            .min(1.15);
            let zeta_yaw = (params.blade_damping * 1.55).min(1.15);

            // Critical damping = 2 * sqrt(k * I); scale by directional damping ratio
            let c_pitch = 2.0 * (k_pitch * inertia).sqrt() * zeta_pitch;
            let c_yaw = 2.0 * (k_yaw * inertia).sqrt() * zeta_yaw;

            // Spring restoring torque + directional damping
            let spring_p = -k_pitch * self.bend_pitch[i] - c_pitch * self.bend_vel_pitch[i];
            let spring_y = -k_yaw * self.bend_yaw[i] - c_yaw * self.bend_vel_yaw[i];

            // Inertial whip reaction from wrist angular & linear acceleration (creates flicks!)
            let whip_p = -(root_alpha_p + linear_pitch_acc)
                * inertia
                * WHIP_WEIGHT[i]
                * params.whip_coupling;
            let whip_y =
                -(root_alpha_y + linear_yaw_acc) * inertia * WHIP_WEIGHT[i] * params.whip_coupling;

            let seg_alpha_p = (spring_p + whip_p) / inertia;
            let seg_alpha_y = (spring_y + whip_y) / inertia;

            self.bend_vel_pitch[i] = clamp(
                self.bend_vel_pitch[i] + seg_alpha_p * dt,
                -MAX_OMEGA,
                MAX_OMEGA,
            );
            self.bend_vel_yaw[i] = clamp(
                self.bend_vel_yaw[i] + seg_alpha_y * dt,
                -MAX_OMEGA,
                MAX_OMEGA,
            );

            self.bend_pitch[i] = clamp(
                self.bend_pitch[i] + self.bend_vel_pitch[i] * dt,
                -MAX_SEG_BEND[i],
                MAX_SEG_BEND[i],
            );
            self.bend_yaw[i] = clamp(
                self.bend_yaw[i] + self.bend_vel_yaw[i] * dt,
                -MAX_SEG_BEND[i],
                MAX_SEG_BEND[i],
            );

            let bend_mag = (self.bend_pitch[i] * self.bend_pitch[i]
                + self.bend_yaw[i] * self.bend_yaw[i])
                .sqrt();
            if bend_mag > max_bend {
                max_bend = bend_mag;
            }
        }
        self.max_bend_angle = max_bend;

        // 3. Reconstruct 5 world-space nodes from (wrist + linear arm deflection) + accumulated chain angles
        self.rebuild_nodes(facing, wrist_pos + self.arm_deflection);
        self.tip_speed =
            (self.nodes[BLADE_SEGMENTS] - self.prev_nodes[BLADE_SEGMENTS]).length() / dt;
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
        let seg = seg_idx.min(BLADE_SEGMENTS - 1);
        for j in 0..=seg {
            self.bend_vel_pitch[j] *= r;
            self.bend_vel_yaw[j] *= r;
        }
    }

    /// Reconstructs `self.nodes[0..=4]` from `wrist_pos`, `facing`, and accumulated pitch/yaw angles.
    pub fn rebuild_nodes(&mut self, facing: f64, wrist_pos: Vec3) {
        let fwd = Vec3::new(facing, 0.0, 0.0);
        let up = Vec3::Y;
        let right = Vec3::new(0.0, 0.0, facing);

        self.nodes[0] = wrist_pos;
        let mut acc_pitch = self.root_pitch;
        let mut acc_yaw = self.root_yaw;

        for i in 0..BLADE_SEGMENTS {
            acc_pitch += self.bend_pitch[i];
            acc_yaw += self.bend_yaw[i];
            let (sp, cp) = sin_cos_det(acc_pitch);
            let (sy, cy) = sin_cos_det(acc_yaw);
            let seg_dir =
                (fwd.scale(cp * cy) + up.scale(sp) + right.scale(cp * sy)).normalize_or(fwd);
            self.nodes[i + 1] = self.nodes[i] + seg_dir.scale(SEG_LEN);
        }
    }

    /// Applies a world-space contact impulse `impulse` at `(seg_idx, u)` along the blade.
    ///
    /// Because torque is `tau = r x F`, contact near the **forte** (`seg_idx = 0`) has a tiny
    /// lever arm against the wrist PD controller, while contact near the **foible** (`seg_idx = 3`)
    /// has a long lever arm and low stiffness — producing authentic forte-beats-foible leverage!
    pub fn apply_contact_impulse(&mut self, facing: f64, seg_idx: usize, u: f64, impulse: Vec3) {
        let seg = seg_idx.min(BLADE_SEGMENTS - 1);
        let local_u = clamp(u, 0.0, 1.0);
        let up = Vec3::Y;
        let right = Vec3::new(0.0, 0.0, facing);

        // Project impulse onto pitch (+up) and yaw (+right) transverse directions
        let j_pitch = impulse.dot(up);
        let j_yaw = impulse.dot(right);

        // Lever arm from wrist pivot to exact contact point
        let lever_wrist = ((seg as f64) + local_u) * SEG_LEN;
        let root_inertia = 0.055;
        let d_root_p = (lever_wrist * j_pitch) / root_inertia;
        let d_root_y = (lever_wrist * j_yaw) / root_inertia;

        self.root_omega_pitch = clamp(self.root_omega_pitch + d_root_p, -MAX_OMEGA, MAX_OMEGA);
        self.root_omega_yaw = clamp(self.root_omega_yaw + d_root_y, -MAX_OMEGA, MAX_OMEGA);

        // Distribute elastic angular impulse into joints `0..=seg` proportionally to distal lever arm
        const SEG_INERTIA: [f64; BLADE_SEGMENTS] = [0.032, 0.017, 0.0085, 0.0038];
        for (j, &inertia) in SEG_INERTIA.iter().enumerate().take(seg + 1) {
            let lever_joint = ((seg - j) as f64 + local_u) * SEG_LEN;
            // Forte joints resist deformation strongly; foible joints flex easily
            let compliance = match j {
                0 => 0.18,
                1 => 0.38,
                2 => 0.68,
                _ => 1.0,
            };
            let inv_i = compliance / inertia;
            self.bend_vel_pitch[j] = clamp(
                self.bend_vel_pitch[j] + lever_joint * j_pitch * inv_i,
                -MAX_OMEGA,
                MAX_OMEGA,
            );
            self.bend_vel_yaw[j] = clamp(
                self.bend_vel_yaw[j] + lever_joint * j_yaw * inv_i,
                -MAX_OMEGA,
                MAX_OMEGA,
            );
        }
    }

    /// Computes effective transverse inverse mass at `(seg_idx, u)` for realistic collision impulses.
    /// Forte contacts have high effective mass (small inv_mass); foible contacts are light (large inv_mass).
    #[inline]
    pub fn effective_inv_mass(&self, seg_idx: usize, u: f64) -> f64 {
        let s = (seg_idx.min(BLADE_SEGMENTS - 1) as f64) + clamp(u, 0.0, 1.0);
        let lever = (s * SEG_LEN).max(0.06);
        // Rotational effective inv_mass = r^2 / I_eff (scaled for forte stiffness vs foible flex)
        let root_term = (lever * lever) / 0.055;
        let flex_term = match seg_idx {
            0 => 0.5,
            1 => 1.8,
            2 => 4.5,
            _ => 9.5,
        };
        0.8 + root_term + flex_term
    }

    /// Emits bell guard + 4 elastic blade `BoneInstance` segments into `out`.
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

        // 4 tapered elastic blade segments
        for (i, &radius) in BLADE_SEG_RADII.iter().enumerate() {
            let a = if i == 0 { guard_end } else { self.nodes[i] };
            let b = self.nodes[i + 1];
            out.push(BoneInstance {
                start: a.to_f32_array(),
                radius: radius as f32,
                end: b.to_f32_array(),
                style: blade_style,
            });
        }
    }

    #[inline]
    pub fn tip(&self) -> Vec3 {
        self.nodes[BLADE_SEGMENTS]
    }

    pub fn hash_into(&self, h: &mut Fnv1a64) {
        h.write_f64(self.root_pitch);
        h.write_f64(self.root_yaw);
        h.write_f64(self.root_omega_pitch);
        h.write_f64(self.root_omega_yaw);
        h.write_f64(self.prev_omega_pitch);
        h.write_f64(self.prev_omega_yaw);
        for i in 0..BLADE_SEGMENTS {
            h.write_f64(self.bend_pitch[i]);
            h.write_f64(self.bend_yaw[i]);
            h.write_f64(self.bend_vel_pitch[i]);
            h.write_f64(self.bend_vel_yaw[i]);
        }
        for n in &self.nodes {
            h.write_vec3(*n);
        }
        h.write_vec3(self.prev_wrist_pos);
        h.write_vec3(self.prev_wrist_vel);
        h.write_vec3(self.arm_deflection);
        h.write_vec3(self.arm_deflection_vel);
    }
}
