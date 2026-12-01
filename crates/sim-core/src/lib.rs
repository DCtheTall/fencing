//! Zero-dependency deterministic 3D sport fencing simulation engine.

pub mod fencer;
pub mod input;
pub mod math;
pub mod replay;
pub mod sim;

pub use fencer::{BoneInstance, FencerState, FootworkState, FormParams, PrismVertex, SkeletonPose};
pub use input::{ArmCmd, FootworkCmd, GuardLine, InputState};
pub use math::{Fnv1a64, Quat, Vec3};
pub use replay::{ReplayFrame, ReplayLog, SNAPSHOT_INTERVAL};
pub use sim::{MatchState, Weapon, PHYSICS_SUBSTEPS, SUBSTEP_DT, TICK_DT, TICK_RATE_HZ};

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_input_stream(ticks: u32) -> Vec<(InputState, InputState)> {
        (0..ticks)
            .map(|t| {
                let p1_fw = match t % 180 {
                    0..=35 => FootworkCmd::Advance,
                    36..=55 => FootworkCmd::Retreat,
                    56..=75 => FootworkCmd::Advance,
                    76..=95 => FootworkCmd::Lunge,
                    96..=120 => FootworkCmd::Recover,
                    121..=145 => FootworkCmd::Retreat,
                    146..=160 => FootworkCmd::Fleche,
                    _ => FootworkCmd::Idle,
                };
                let p1_arm = match (t / 40) % 3 {
                    0 => ArmCmd::Neutral,
                    1 => ArmCmd::Extend,
                    _ => ArmCmd::Retract,
                };
                let p1_line = GuardLine::from_u8(((t / 50) % 4) as u8);
                let p2_fw = match t % 120 {
                    0..=40 => FootworkCmd::Retreat,
                    41..=80 => FootworkCmd::Advance,
                    _ => FootworkCmd::Idle,
                };
                (
                    InputState::new(p1_fw, p1_arm, p1_line, 0.25, -0.15),
                    InputState::new(p2_fw, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0),
                )
            })
            .collect()
    }

    #[test]
    fn deterministic_thousand_tick_hash_equivalence() {
        let stream = sample_input_stream(1000);
        let mut m1 = MatchState::new(Weapon::Epee, 42);
        let mut m2 = MatchState::new(Weapon::Epee, 42);

        for &(i1, i2) in &stream {
            m1.step(i1, i2);
            m2.step(i1, i2);
        }

        assert_eq!(m1.tick, 1000);
        assert_eq!(m1.state_hash(), m2.state_hash());
        assert_eq!(m1, m2);
    }

    #[test]
    fn replay_snapshot_seek_matches_direct_simulation() {
        let stream = sample_input_stream(360);
        let mut state = MatchState::new(Weapon::Epee, 1337);
        let mut log = ReplayLog::new(&state);

        let mut direct_hashes = Vec::with_capacity(361);
        direct_hashes.push(state.state_hash());
        for &(i1, i2) in &stream {
            log.record_step(&mut state, i1, i2);
            direct_hashes.push(state.state_hash());
        }

        assert!(log.verify_from_scratch());
        for target in [0u32, 17, 60, 125, 240, 359, 360] {
            let sought = log.seek(target);
            assert_eq!(
                sought.state_hash(),
                direct_hashes[target as usize],
                "mismatch at tick {target}"
            );
        }
    }

    #[test]
    fn hold_duration_determines_step_size() {
        // Short tap (2 ticks = 33 ms) -> compact fast step
        let mut short_m = MatchState::new(Weapon::Epee, 11);
        let start_x = short_m.fencers[0].root_x;
        for t in 0..25 {
            let cmd = if t < 2 {
                FootworkCmd::Advance
            } else {
                FootworkCmd::Idle
            };
            short_m.step(
                InputState::new(cmd, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0),
                InputState::default(),
            );
        }
        let short_dist = short_m.fencers[0].root_x - start_x;

        // Long hold (16 ticks = 266 ms) -> large sweeping step
        let mut long_m = MatchState::new(Weapon::Epee, 11);
        for t in 0..35 {
            let cmd = if t < 16 {
                FootworkCmd::Advance
            } else {
                FootworkCmd::Idle
            };
            long_m.step(
                InputState::new(cmd, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0),
                InputState::default(),
            );
        }
        let long_dist = long_m.fencers[0].root_x - start_x;

        assert!(
            short_dist > 0.12 && short_dist < 0.28,
            "short tap should be a compact step, got {short_dist:.3} m"
        );
        assert!(
            long_dist > short_dist * 2.2,
            "long hold ({long_dist:.3} m) should be much larger than short tap ({short_dist:.3} m)"
        );
    }

    #[test]
    fn arm_retraction_and_low_lines_reach_anatomical_targets() {
        let mut m = MatchState::new(Weapon::Epee, 22);
        for _ in 0..40 {
            m.step(
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Retract,
                    GuardLine::Sixte,
                    0.0,
                    0.0,
                ),
                InputState::default(),
            );
        }
        let p = &m.fencers[0].pose;
        let fwd_dist = p.sword_wrist.x - p.sword_shoulder.x;
        assert!(
            fwd_dist < 0.12,
            "retracted wrist should pull close to torso, got fwd_dist={fwd_dist:.3} m"
        );

        for _ in 0..40 {
            m.step(
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Neutral,
                    GuardLine::Septime,
                    0.0,
                    0.0,
                ),
                InputState::default(),
            );
        }
        let p_low = &m.fencers[0].pose;
        assert!(
            p_low.sword_wrist.y < p_low.sword_shoulder.y - 0.28,
            "Septime hand should drop low relative to shoulder"
        );

        // Verify retracted sword arm (elbow, forearm midpoint, wrist) stays clear of the torso core in all 4 lines
        for line in [
            GuardLine::Quarte,
            GuardLine::Sixte,
            GuardLine::Septime,
            GuardLine::Octave,
        ] {
            let mut m_line = MatchState::new(Weapon::Epee, 22);
            for _ in 0..45 {
                m_line.step(
                    InputState::new(FootworkCmd::Idle, ArmCmd::Retract, line, 0.0, 0.0),
                    InputState::default(),
                );
            }
            let pose = &m_line.fencers[0].pose;
            let spine_dir = (pose.chest - pose.pelvis).normalize_or(Vec3::Y);
            let forearm_mid = pose.sword_elbow.lerp(pose.sword_wrist, 0.5);
            for (part, pt) in [
                ("elbow", pose.sword_elbow),
                ("forearm_mid", forearm_mid),
                ("wrist", pose.sword_wrist),
            ] {
                let rel = pt - pose.pelvis;
                let proj = rel.dot(spine_dir);
                let perp = rel - spine_dir.scale(proj);
                let radial_dist = perp.length();
                assert!(
                    radial_dist > 0.135,
                    "line {line:?}: retracted {part} penetrated torso (radial_dist={radial_dist:.3} m)"
                );
            }
        }
    }

    #[test]
    fn direction_change_reverses_cleanly_within_piste_bounds() {
        let mut m = MatchState::new(Weapon::Epee, 7);
        let start_x = m.fencers[0].root_x;

        // Advance for 20 ticks
        for _ in 0..20 {
            m.step(
                InputState::new(
                    FootworkCmd::Advance,
                    ArmCmd::Neutral,
                    GuardLine::Sixte,
                    0.0,
                    0.0,
                ),
                InputState::default(),
            );
        }
        let after_adv = m.fencers[0].root_x;
        assert!(after_adv > start_x + 0.25, "should advance forward");

        // Immediately reverse to Retreat for 35 ticks (passes through Plant -> Retreat)
        for _ in 0..35 {
            m.step(
                InputState::new(
                    FootworkCmd::Retreat,
                    ArmCmd::Neutral,
                    GuardLine::Sixte,
                    0.0,
                    0.0,
                ),
                InputState::default(),
            );
        }
        assert!(
            m.fencers[0].root_x < after_adv - 0.2,
            "should reverse cleanly to retreat"
        );
        assert!(m.fencers[0].root_x.abs() <= fencer::PISTE_HALF_LENGTH);
    }

    #[test]
    fn lunge_extends_arm_drops_hips_and_recovers() {
        let mut m = MatchState::new(Weapon::Epee, 9);
        let init_hip_y = m.fencers[0].hip_y;
        let init_rear_foot = m.fencers[0].rear_foot_x;

        // Trigger lunge and step 15 ticks (~0.25s)
        for _ in 0..15 {
            m.step(
                InputState::new(
                    FootworkCmd::Lunge,
                    ArmCmd::Neutral,
                    GuardLine::Sixte,
                    0.0,
                    0.0,
                ),
                InputState::default(),
            );
        }
        assert!(
            m.fencers[0].hip_y < init_hip_y - 0.12,
            "hips should drop in lunge"
        );
        assert!(
            m.fencers[0].arm_extension > 0.85,
            "lunge should drive sword arm out"
        );
        assert!(
            (m.fencers[0].rear_foot_x - init_rear_foot).abs() < 1e-6,
            "rear foot should stay planted during lunge"
        );

        // Step into hold and recover
        for _ in 0..30 {
            m.step(
                InputState::new(
                    FootworkCmd::Recover,
                    ArmCmd::Neutral,
                    GuardLine::Sixte,
                    0.0,
                    0.0,
                ),
                InputState::default(),
            );
        }
        assert_eq!(m.fencers[0].footwork, FootworkState::EnGarde);
        assert!((m.fencers[0].hip_y - fencer::EN_GARDE_HIP_Y).abs() < 0.05);
    }

    #[test]
    fn hold_duration_determines_lunge_depth_and_recovery_time() {
        // Short Space tap (2 ticks) -> shallow half-lunge, fast recovery
        let mut short_m = MatchState::new(Weapon::Epee, 33);
        let init_front = short_m.fencers[0].front_foot_x;
        let mut short_max_reach = 0.0_f64;
        let mut short_min_hip = f64::INFINITY;
        let mut short_recover_ticks = 0u32;
        for t in 0..80 {
            let cmd = if t < 2 {
                FootworkCmd::Lunge
            } else {
                FootworkCmd::Recover
            };
            short_m.step(
                InputState::new(cmd, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0),
                InputState::default(),
            );
            short_max_reach = short_max_reach.max(short_m.fencers[0].front_foot_x - init_front);
            short_min_hip = short_min_hip.min(short_m.fencers[0].hip_y);
            if matches!(
                short_m.fencers[0].footwork,
                FootworkState::Recovering { .. }
            ) {
                short_recover_ticks += 1;
            }
        }

        // Long Space hold (18 ticks) -> full deep lunge, slower recovery
        let mut deep_m = MatchState::new(Weapon::Epee, 33);
        let mut deep_max_reach = 0.0_f64;
        let mut deep_min_hip = f64::INFINITY;
        let mut deep_recover_ticks = 0u32;
        for t in 0..90 {
            let cmd = if t < 18 {
                FootworkCmd::Lunge
            } else {
                FootworkCmd::Recover
            };
            deep_m.step(
                InputState::new(cmd, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0),
                InputState::default(),
            );
            deep_max_reach = deep_max_reach.max(deep_m.fencers[0].front_foot_x - init_front);
            deep_min_hip = deep_min_hip.min(deep_m.fencers[0].hip_y);
            if matches!(deep_m.fencers[0].footwork, FootworkState::Recovering { .. }) {
                deep_recover_ticks += 1;
            }
        }

        assert!(
            deep_max_reach > short_max_reach + 0.08,
            "deep lunge reach ({deep_max_reach:.3} m) should exceed short tap ({short_max_reach:.3} m)"
        );
        assert!(
            deep_min_hip < short_min_hip - 0.05,
            "deep lunge hips ({deep_min_hip:.3} m) should drop lower than short tap ({short_min_hip:.3} m)"
        );
        assert!(
            deep_recover_ticks > short_recover_ticks + 5,
            "deep lunge recovery ({deep_recover_ticks} ticks) must be slower than short tap ({short_recover_ticks} ticks)"
        );
    }

    #[test]
    fn bone_buffer_layout_and_count() {
        let m = MatchState::new(Weapon::Epee, 1);
        let mut bones = Vec::new();
        m.write_bones(&mut bones);
        assert_eq!(core::mem::size_of::<BoneInstance>(), 32);
        assert_eq!(bones.len(), 36); // 18 bones per fencer (bottom half of abdomen/pelvis + limbs)
        for b in &bones {
            assert!(b.radius > 0.0);
            for c in b.start.iter().chain(b.end.iter()) {
                assert!(c.is_finite());
            }
        }

        let mut torso = Vec::new();
        m.write_torso_prisms(&mut torso);
        assert_eq!(core::mem::size_of::<PrismVertex>(), 16);
        assert_eq!(torso.len(), 16); // 8 vertices per fencer
                                     // Verify upside-down trapezoid: chest width is ~20% wider than abdomen prism
        let waist_span = (Vec3::new(
            torso[0].pos[0] as f64,
            torso[0].pos[1] as f64,
            torso[0].pos[2] as f64,
        ) - Vec3::new(
            torso[1].pos[0] as f64,
            torso[1].pos[1] as f64,
            torso[1].pos[2] as f64,
        ))
        .length();
        let chest_span = (Vec3::new(
            torso[4].pos[0] as f64,
            torso[4].pos[1] as f64,
            torso[4].pos[2] as f64,
        ) - Vec3::new(
            torso[5].pos[0] as f64,
            torso[5].pos[1] as f64,
            torso[5].pos[2] as f64,
        ))
        .length();
        assert!(
            chest_span > waist_span * 1.12 && chest_span < waist_span * 1.25,
            "chest ({chest_span:.3} m) should be ~20% wider than waist ({waist_span:.3} m)"
        );
    }

    #[test]
    fn sin_cos_det_accuracy() {
        for i in -200..=200 {
            let x = (i as f64) * 0.05;
            let (s, c) = math::sin_cos_det(x);
            assert!((s - x.sin()).abs() < 1e-9, "sin mismatch at {x}");
            assert!((c - x.cos()).abs() < 1e-9, "cos mismatch at {x}");
        }
    }

    #[test]
    fn bone_lengths_stay_anatomically_constant_across_all_forms() {
        let stream = sample_input_stream(240);
        let mut m = MatchState::new(Weapon::Epee, 99);
        for (tick, &(i1, i2)) in stream.iter().enumerate() {
            m.step(i1, i2);
            let p = &m.fencers[0].pose;
            let check = |name: &str, a: Vec3, b: Vec3, expected: f64| {
                let len = (b - a).length();
                assert!(
                    (len - expected).abs() < 1e-3,
                    "tick {tick}: {name} length {len:.5} != {expected:.5}"
                );
            };
            check("front_thigh", p.front_hip, p.front_knee, fencer::THIGH_LEN);
            check("front_shin", p.front_knee, p.front_ankle, fencer::SHIN_LEN);
            check("rear_thigh", p.rear_hip, p.rear_knee, fencer::THIGH_LEN);
            check("rear_shin", p.rear_knee, p.rear_ankle, fencer::SHIN_LEN);
            check(
                "sword_upper_arm",
                p.sword_shoulder,
                p.sword_elbow,
                fencer::UPPER_ARM_LEN,
            );
            check(
                "sword_forearm",
                p.sword_elbow,
                p.sword_wrist,
                fencer::FOREARM_LEN,
            );
            check(
                "off_upper_arm",
                p.off_shoulder,
                p.off_elbow,
                fencer::UPPER_ARM_LEN,
            );
            check("off_forearm", p.off_elbow, p.off_hand, fencer::FOREARM_LEN);
        }
    }
}
