//! Zero-dependency deterministic 3D sport fencing simulation engine.

pub mod fencer;
pub mod input;
pub mod math;
pub mod replay;
pub mod sim;

pub use fencer::{BoneInstance, FencerState, FootworkState, FormParams, SkeletonPose};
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
    fn direction_change_reverses_cleanly_within_piste_bounds() {
        let mut m = MatchState::new(Weapon::Epee, 7);
        let start_x = m.fencers[0].root_x;

        // Advance for 30 ticks (0.5s)
        for _ in 0..30 {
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
        assert!(after_adv > start_x + 0.5, "should advance forward");
        assert!(m.fencers[0].root_vx > 1.0);

        // Immediately reverse to Retreat for 30 ticks
        for _ in 0..30 {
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
            m.fencers[0].root_vx < -1.0,
            "should reverse cleanly to retreat"
        );
        assert!(m.fencers[0].root_x < after_adv - 0.3);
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
    fn bone_buffer_layout_and_count() {
        let m = MatchState::new(Weapon::Epee, 1);
        let mut bones = Vec::new();
        m.write_bones(&mut bones);
        assert_eq!(core::mem::size_of::<BoneInstance>(), 32);
        assert_eq!(bones.len(), 40); // 20 bones per fencer
        for b in &bones {
            assert!(b.radius > 0.0);
            for c in b.start.iter().chain(b.end.iter()) {
                assert!(c.is_finite());
            }
        }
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
