//! Zero-dependency deterministic 3D sport fencing simulation engine.

pub mod blade;
pub mod collision;
pub mod fencer;
pub mod input;
pub mod math;
pub mod obs;
pub mod replay;
pub mod rules;
pub mod sim;
pub mod sparring;

pub use blade::{
    clamp_blade_segments, BladeFirmness, BladeParams, BladeState, BLADE_NODES, BLADE_SEGMENTS,
    DEFAULT_BLADE_SEGMENTS, MAX_BLADE_NODES, MAX_BLADE_SEGMENTS, MIN_BLADE_SEGMENTS, SEG_LEN,
};
pub use collision::{
    fencer_body_capsules, BodyCapsule, EventKind, SimEvent, TargetZone, TipHit,
    TORSO_CAPSULE_RADIUS,
};
pub use fencer::{
    BalanceParams, BoneInstance, FencerState, FencerStats, FootworkState, FormParams, PrismVertex,
    SkeletonPose, DEFAULT_FENCER_HEIGHT_M, FENCER_STAT_WEIGHTS, MAX_FENCER_HEIGHT_M,
    MIN_FENCER_HEIGHT_M,
};
pub use input::{ArmCmd, FootworkCmd, GuardLine, InputState, StanceDepth};
pub use math::{Fnv1a64, Quat, Vec3};
pub use obs::{write_ego_observation, OBS_BLADE_SAMPLES, OBS_DIM};
pub use replay::{ReplayFrame, ReplayLog, SNAPSHOT_INTERVAL};
pub use rules::foil::{
    evaluate_foil_lockout, is_valid_foil_target, FoilLockoutOutcome, FoilRowState, RowOwner,
    RowReason,
};
pub use rules::sabre::{evaluate_sabre_lockout, is_valid_sabre_target, SabreLockoutOutcome};
pub use rules::BoutConfig;
pub use sim::{
    MatchPhase, MatchState, RowTransitionEvent, Weapon, CORPS_A_CORPS_PAUSE_TICKS,
    PHYSICS_SUBSTEPS, SUBSTEP_DT, TICK_DT, TICK_RATE_HZ, TOUCH_SCORED_PAUSE_TICKS,
};
pub use sparring::{compute_sparring_input, SparringMode};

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
        assert_eq!(bones.len(), 42); // 20 base bones per fencer + 2 Épée wider base guard rings
        let mut foil_bones = Vec::new();
        MatchState::new(Weapon::Foil, 1).write_bones(&mut foil_bones);
        assert_eq!(foil_bones.len(), 40); // Foil uses compact bell guard without Épée rim
        let mut sabre_bones = Vec::new();
        MatchState::new(Weapon::Sabre, 1).write_bones(&mut sabre_bones);
        assert_eq!(sabre_bones.len(), 42); // 20 base bones per fencer + 2 Sabre knuckle-bow finger guards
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

    #[test]
    fn flick_whips_tip_downward_past_wrist_line() {
        let mut m = MatchState::new(Weapon::Epee, 55);
        // Raise blade upward first (15 ticks), then snap wrist rapidly downward (15 ticks)
        for _ in 0..15 {
            m.step(
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Sixte,
                    0.85,
                    0.0,
                ),
                InputState::default(),
            );
        }
        let mut max_downward_whip_bend = 0.0_f64;
        for _ in 0..18 {
            m.step(
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Sixte,
                    -0.85,
                    0.0,
                ),
                InputState::default(),
            );
            // Tip bend relative to root pitch when decelerating/snapping downward
            let total_bend: f64 = m.fencers[0].blade.bend_pitch.iter().sum();
            max_downward_whip_bend = max_downward_whip_bend.max(total_bend.abs());
        }
        assert!(
            max_downward_whip_bend > 0.12,
            "flick should produce measurable elastic tip whip bend, got {max_downward_whip_bend:.4} rad"
        );
    }

    #[test]
    fn forte_beats_foible_deflects_opponent_significantly_more() {
        // Place P1 forte in direct contact range of P2 foible
        let mut m = MatchState::new(Weapon::Epee, 77);
        // Position fencers so P1's forte (near guard) crosses P2's foible (near tip)
        m.place_fencer(0, -0.78);
        m.place_fencer(1, 0.78);

        // Both extend in Sixte; P1 swings sharply inward (yaw -0.9) with forte against P2's foible
        for _ in 0..8 {
            m.step(
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Sixte,
                    0.0,
                    0.4,
                ),
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Sixte,
                    0.0,
                    0.0,
                ),
            );
        }

        // Direct leverage test on BladeState: equal & opposite impulse at P1 forte (seg 0) vs P2 foible (seg 3)
        let mut forte_blade = BladeState::new(1.0, Vec3::new(0.0, 1.2, 0.0), 0.0);
        let mut foible_blade = BladeState::new(-1.0, Vec3::new(1.0, 1.2, 0.0), 0.0);
        let impulse = Vec3::new(0.0, 0.0, 1.5);
        forte_blade.apply_contact_impulse(1.0, 0, 0.25, -impulse);
        foible_blade.apply_contact_impulse(-1.0, 3, 0.75, impulse);

        let params = BladeParams::default();
        for _ in 0..12 {
            forte_blade.step_substep(1.0, Vec3::new(0.0, 1.2, 0.0), 0.0, 0.0, &params, SUBSTEP_DT);
            foible_blade.step_substep(
                -1.0,
                Vec3::new(1.0, 1.2, 0.0),
                0.0,
                0.0,
                &params,
                SUBSTEP_DT,
            );
        }

        let forte_deflection =
            forte_blade.root_yaw.abs() + forte_blade.bend_yaw.iter().map(|v| v.abs()).sum::<f64>();
        let foible_deflection = foible_blade.root_yaw.abs()
            + foible_blade.bend_yaw.iter().map(|v| v.abs()).sum::<f64>();

        assert!(
            foible_deflection > forte_deflection * 3.0,
            "foible deflection ({foible_deflection:.3} rad) must vastly exceed forte deflection ({forte_deflection:.3} rad)"
        );
    }

    #[test]
    fn swept_ccd_prevents_high_velocity_blade_tunneling() {
        // Two crossing segments sweeping past each other at high speed in a single sub-step
        // Segment A sweeps along +Z from z = -0.35 to z = +0.35 at x = 0.0..0.22, y = 1.2
        // Segment B stays at x = 0.11, y = 1.0..1.4, z = 0.0
        let hit = collision::swept_segment_capsule_ccd(
            Vec3::new(0.0, 1.2, -0.35),
            Vec3::new(0.22, 1.2, -0.35),
            Vec3::new(0.0, 1.2, 0.35),
            Vec3::new(0.22, 1.2, 0.35),
            Vec3::new(0.11, 1.0, 0.0),
            Vec3::new(0.11, 1.4, 0.0),
            Vec3::new(0.11, 1.0, 0.0),
            Vec3::new(0.11, 1.4, 0.0),
            0.02,
        );
        assert!(
            hit.is_some(),
            "high-velocity swept crossing blades must not tunnel"
        );
        let h = hit.unwrap();
        assert!(
            (h.toi - 0.5).abs() < 0.05,
            "expected toi ~0.5, got {}",
            h.toi
        );
    }

    #[test]
    fn arm_linear_drive_overpowers_wrist_only_defense() {
        // Place two blades in close crossing range; P1 drives its arm linearly across from Sixte -> Quarte
        // while P2 holds its arm still and only resists via wrist PD torque.
        let mut m = MatchState::new(Weapon::Epee, 88);
        m.place_fencer(0, -1.05);
        m.place_fencer(1, 1.05);

        // Settle both extended in Sixte/Quarte crossing range
        for _ in 0..20 {
            m.step(
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Sixte,
                    0.0,
                    0.0,
                ),
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Quarte,
                    0.0,
                    0.0,
                ),
            );
        }

        // Now P1 drives arm linearly across into Quarte while P2 holds arm still
        let mut contact_seen = false;
        let mut max_p2_arm_deflection = 0.0_f64;
        for _ in 0..25 {
            m.step(
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Quarte,
                    0.0,
                    0.0,
                ),
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Quarte,
                    0.0,
                    0.0,
                ),
            );
            if m.tick_event.is_some() {
                contact_seen = true;
            }
            max_p2_arm_deflection =
                max_p2_arm_deflection.max(m.fencers[1].blade.arm_deflection.length());
        }
        assert!(
            contact_seen,
            "arm sweep across crossing line should register blade contact"
        );
        assert!(
            max_p2_arm_deflection > 0.002,
            "strong linear arm drive should measurably push opponent's blade/arm, got {max_p2_arm_deflection:.5} m"
        );
    }

    #[test]
    fn anisotropic_blade_bending_resistance() {
        // Apply identical transverse impulses at the foible in 3 directions:
        // downward (-Y), upward (+Y), and sideways (+Z).
        // Real fencing blades flex most easily downward, less upward, and least sideways.
        let params = BladeParams::default();
        let wrist = Vec3::new(0.0, 1.2, 0.0);

        let measure_peak_bend = |impulse: Vec3, is_yaw: bool| -> f64 {
            let mut b = BladeState::new(1.0, wrist, 0.0);
            b.apply_contact_impulse(1.0, 3, 0.8, impulse);
            let mut peak = 0.0_f64;
            for _ in 0..40 {
                b.step_substep(1.0, wrist, 0.0, 0.0, &params, SUBSTEP_DT);
                let sum: f64 = if is_yaw {
                    b.bend_yaw.iter().map(|v| v.abs()).sum()
                } else {
                    b.bend_pitch.iter().map(|v| v.abs()).sum()
                };
                peak = peak.max(sum);
            }
            peak
        };

        let down_bend = measure_peak_bend(Vec3::new(0.0, -0.35, 0.0), false);
        let up_bend = measure_peak_bend(Vec3::new(0.0, 0.35, 0.0), false);
        let side_bend = measure_peak_bend(Vec3::new(0.0, 0.0, 0.35), true);

        assert!(
            down_bend > up_bend * 1.15,
            "downward bend ({down_bend:.4}) should exceed upward bend ({up_bend:.4})"
        );
        assert!(
            up_bend > side_bend * 1.05,
            "upward bend ({up_bend:.4}) should exceed sideways bend ({side_bend:.4})"
        );
    }

    #[test]
    fn wild_swinging_degrades_balance_compared_to_compact_parry() {
        // Compact parry: small controlled wrist shift
        let mut compact = MatchState::new(Weapon::Epee, 101);
        for t in 0..45 {
            let yaw = if t % 20 < 10 { 0.18 } else { -0.18 };
            compact.step(
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Neutral,
                    GuardLine::Sixte,
                    0.0,
                    yaw,
                ),
                InputState::default(),
            );
        }
        let compact_lunge_mult = compact.fencers[0].lunge_mult;

        // Wild swinging: rapid full-range flailing every 6 ticks
        let mut wild = MatchState::new(Weapon::Epee, 101);
        let mut min_wild_lunge_mult = 1.0_f64;
        for t in 0..45 {
            let sign = if (t / 6) % 2 == 0 { 1.0 } else { -1.0 };
            wild.step(
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Sixte,
                    sign * 0.95,
                    sign * 0.95,
                ),
                InputState::default(),
            );
            min_wild_lunge_mult = min_wild_lunge_mult.min(wild.fencers[0].lunge_mult);
        }

        assert!(
            compact_lunge_mult > 0.95,
            "compact blade work should preserve balance, got lunge_mult={compact_lunge_mult:.3}"
        );
        assert!(
            min_wild_lunge_mult < compact_lunge_mult - 0.09,
            "wild swinging should degrade lunge_mult ({min_wild_lunge_mult:.3}) vs compact ({compact_lunge_mult:.3})"
        );
    }

    #[test]
    fn corps_a_corps_separates_bodies_and_halts_after_200ms_grace() {
        let mut m = MatchState::new(Weapon::Epee, 202);
        m.place_fencer(0, -0.35);
        m.place_fencer(1, 0.35);

        let mut saw_halt = false;
        let mut reset_sep = 0.0_f64;
        let mut min_torso_sep = f64::INFINITY;
        for _ in 0..90 {
            let was_halt = matches!(m.phase, MatchPhase::HaltCorpsACorps { .. });
            m.step(
                InputState::new(
                    FootworkCmd::Advance,
                    ArmCmd::Neutral,
                    GuardLine::Sixte,
                    0.0,
                    0.0,
                ),
                InputState::new(
                    FootworkCmd::Advance,
                    ArmCmd::Neutral,
                    GuardLine::Sixte,
                    0.0,
                    0.0,
                ),
            );
            let sep = (m.fencers[1].root_x - m.fencers[0].root_x).abs();
            min_torso_sep = min_torso_sep.min(sep);
            if matches!(m.phase, MatchPhase::HaltCorpsACorps { .. }) {
                saw_halt = true;
            } else if was_halt {
                reset_sep = sep;
            }
        }

        assert!(
            min_torso_sep > 0.25,
            "soft separation must prevent fencers from clipping through each other, min_sep={min_torso_sep:.3}"
        );
        assert!(
            saw_halt,
            "sustained corps-a-corps past 200 ms must trigger HaltCorpsACorps"
        );
        assert!(
            reset_sep > 2.0,
            "fencers should reset to en-garde separation after corps-a-corps halt, got {reset_sep:.3}"
        );
        assert!(m.fencers[0].root_x.abs() < fencer::PISTE_HALF_LENGTH);
        assert!(m.fencers[1].root_x.abs() < fencer::PISTE_HALF_LENGTH);
    }

    #[test]
    fn blade_deflects_off_opponent_body_instead_of_phasing_through() {
        // Place P1 close enough to P2 that sweeping the blade across P2's torso/arms triggers BodyDeflect
        let mut m = MatchState::new(Weapon::Epee, 303);
        m.place_fencer(0, -0.58);
        m.place_fencer(1, 0.58);

        let mut saw_body_deflect = false;
        let mut max_deflect_bend = 0.0_f64;
        for t in 0..30 {
            let yaw = if t < 10 { 0.7 } else { -0.7 };
            m.step(
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Sixte,
                    0.0,
                    yaw,
                ),
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Retract,
                    GuardLine::Octave,
                    -0.5,
                    0.5,
                ),
            );
            if let Some(ev) = m.tick_event {
                if ev.kind == EventKind::BodyDeflect {
                    saw_body_deflect = true;
                }
            }
            max_deflect_bend = max_deflect_bend.max(m.fencers[0].blade.max_bend_angle);
        }

        assert!(
            saw_body_deflect,
            "blade sweeping across opponent's torso/arm must trigger BodyDeflect collision"
        );
        assert!(
            max_deflect_bend > 0.05,
            "blade should deflect elastically off opponent's body, got max_bend={max_deflect_bend:.4} rad"
        );
    }

    #[test]
    fn epee_single_touch_awards_point_and_resets() {
        let mut m = MatchState::new(Weapon::Epee, 404);
        m.place_fencer(0, -1.05);
        m.place_fencer(1, 1.05);

        // P1 extends & lunges in Sixte angled toward P2's chest while P2 stays retracted
        for _ in 0..45 {
            m.step(
                InputState::new(
                    FootworkCmd::Lunge,
                    ArmCmd::Extend,
                    GuardLine::Sixte,
                    0.0,
                    -0.35,
                ),
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Retract,
                    GuardLine::Octave,
                    -0.4,
                    0.5,
                ),
            );
        }

        assert_eq!(m.scores[0], 1, "P1 lunge should score a single Épée touch");
        assert_eq!(m.scores[1], 0, "P2 should not score");
    }

    #[test]
    fn side_swipe_without_forward_force_does_not_score_touch() {
        // Place P1 at stationary blade-tip distance and whip the wrist purely sideways across P2's torso
        // with no forward extension/footwork driving the tip down.
        let mut m = MatchState::new(Weapon::Epee, 405);
        m.place_fencer(0, -0.78);
        m.place_fencer(1, 0.78);

        for t in 0..45 {
            let yaw = if t < 15 {
                0.85
            } else if t < 30 {
                -0.85
            } else {
                0.85
            };
            m.step(
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Neutral,
                    GuardLine::Sixte,
                    0.0,
                    yaw,
                ),
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Retract,
                    GuardLine::Octave,
                    -0.4,
                    0.5,
                ),
            );
        }

        assert_eq!(
            m.scores[0], 0,
            "pure lateral side-swipe without forward axial force must not register a tip touch"
        );
    }

    #[test]
    fn epee_40ms_double_touch_and_late_lockout() {
        // 1. Simultaneous double touch (both lunge symmetrically -> hits arrive within 40 ms)
        let mut dbl = MatchState::new(Weapon::Epee, 505);
        dbl.place_fencer(0, -1.10);
        dbl.place_fencer(1, 1.10);
        for _ in 0..45 {
            dbl.step(
                InputState::new(
                    FootworkCmd::Lunge,
                    ArmCmd::Extend,
                    GuardLine::Quarte,
                    0.0,
                    0.0,
                ),
                InputState::new(
                    FootworkCmd::Lunge,
                    ArmCmd::Extend,
                    GuardLine::Quarte,
                    0.0,
                    0.0,
                ),
            );
        }
        assert_eq!(
            dbl.scores,
            [1, 1],
            "symmetric simultaneous lunges must award a double touch"
        );

        // 2. Late touch (> 40 ms after first hit) must be locked out
        let cfg = BoutConfig::default();
        let locked_out =
            rules::epee::evaluate_epee_lockout(0.041, Some(TargetZone::Torso), None, &cfg);
        assert_eq!(
            locked_out,
            Some(rules::epee::EpeeLockoutOutcome {
                p1_scored: true,
                p2_scored: false
            })
        );
        // Within 40 ms window, single hit should still be waiting for possible double touch
        assert_eq!(
            rules::epee::evaluate_epee_lockout(0.025, Some(TargetZone::Torso), None, &cfg),
            None
        );
    }

    #[test]
    fn epee_sparring_bots_run_deterministically() {
        let mut m1 = MatchState::new(Weapon::Epee, 606);
        let mut m2 = MatchState::new(Weapon::Epee, 606);
        for _ in 0..180 {
            let i1_a = compute_sparring_input(&m1, 0, SparringMode::AggressiveLunger);
            let i2_a = compute_sparring_input(&m1, 1, SparringMode::ReactiveGuard);
            m1.step(i1_a, i2_a);

            let i1_b = compute_sparring_input(&m2, 0, SparringMode::AggressiveLunger);
            let i2_b = compute_sparring_input(&m2, 1, SparringMode::ReactiveGuard);
            m2.step(i1_b, i2_b);
        }
        assert_eq!(m1.state_hash(), m2.state_hash());
    }

    #[test]
    fn priority_minute_tiebreaker_handles_expiration_sudden_death_and_double_touch() {
        // 1. Tied regulation expiration enters 60s priority with deterministic random holder (both sides reachable across seeds)
        let mut saw_p1_prio = false;
        let mut saw_p2_prio = false;
        for seed in 1u64..=32 {
            let mut m = MatchState::new(Weapon::Epee, seed);
            m.bout_config.bout_duration_secs = 0.5;
            m.bout_clock_secs = 0.5;
            for _ in 0..35 {
                m.step(InputState::default(), InputState::default());
            }
            assert!(
                matches!(
                    m.phase,
                    MatchPhase::TouchScored {
                        p1_scored: false,
                        p2_scored: false,
                        ..
                    }
                ),
                "tied regulation expiry must pause in En-Garde halt before Priority Minute"
            );
            // Finish the 60-tick (1.0 s) En-Garde pause and verify clean reset to ±2.0 m Fence
            for _ in 0..65 {
                m.step(InputState::default(), InputState::default());
            }
            assert!(
                matches!(m.phase, MatchPhase::Fence),
                "after Priority En-Garde halt, match must resume in Fence, not MatchOver"
            );
            let exp_p1 = fencer::en_garde_center_root_x(1.0, fencer::DEFAULT_FENCER_HEIGHT_M, StanceDepth::Standard);
            let exp_p2 = fencer::en_garde_center_root_x(-1.0, fencer::DEFAULT_FENCER_HEIGHT_M, StanceDepth::Standard);
            assert!(
                (m.fencers[0].root_x - exp_p1).abs() < 0.05
                    && (m.fencers[1].root_x - exp_p2).abs() < 0.05,
                "fencers must reset behind ±2.0 m en-garde lines for Priority Minute"
            );
            assert!(
                m.bout_clock_secs > 59.0 && m.bout_clock_secs <= 60.0,
                "priority clock must reset to 60 s, got {:.2}",
                m.bout_clock_secs
            );
            match m.priority_fencer {
                Some(0) => saw_p1_prio = true,
                Some(1) => saw_p2_prio = true,
                other => panic!("expected Some(0) or Some(1) priority, got {other:?}"),
            }
        }
        assert!(
            saw_p1_prio && saw_p2_prio,
            "priority coin flip should cover both P1 and P2 across seeds"
        );

        // 2. Priority clock expiration while still tied awards win to priority holder
        let mut m_exp = MatchState::new(Weapon::Epee, 77);
        m_exp.bout_config.bout_duration_secs = 0.2;
        m_exp.bout_config.priority_duration_secs = 1.0;
        m_exp.bout_clock_secs = 0.2;
        for _ in 0..20 {
            m_exp.step(InputState::default(), InputState::default());
        }
        let holder = m_exp.priority_fencer.expect("must be in priority");
        for _ in 0..130 {
            m_exp.step(InputState::default(), InputState::default());
        }
        assert_eq!(
            m_exp.phase,
            MatchPhase::MatchOver {
                winner: Some(holder)
            },
            "priority holder must win when priority minute expires tied"
        );

        // 3. Single touch during Priority Minute wins immediately (sudden death)
        let mut m_sd = MatchState::new(Weapon::Epee, 88);
        m_sd.bout_config.bout_duration_secs = 0.1;
        m_sd.bout_clock_secs = 0.1;
        for _ in 0..75 {
            m_sd.step(InputState::default(), InputState::default());
        }
        assert!(m_sd.priority_fencer.is_some());
        m_sd.place_fencer(0, -1.05);
        m_sd.place_fencer(1, 1.05);
        for _ in 0..45 {
            m_sd.step(
                InputState::new(
                    FootworkCmd::Lunge,
                    ArmCmd::Extend,
                    GuardLine::Sixte,
                    0.0,
                    -0.35,
                ),
                InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Retract,
                    GuardLine::Octave,
                    -0.4,
                    0.5,
                ),
            );
        }
        assert_eq!(
            m_sd.phase,
            MatchPhase::MatchOver { winner: Some(0) },
            "single touch in priority minute must win immediately"
        );

        // 4. Double touch during Priority Minute keeps the bout alive (score stays tied)
        let mut m_dbl = MatchState::new(Weapon::Epee, 99);
        m_dbl.bout_config.bout_duration_secs = 0.1;
        m_dbl.bout_clock_secs = 0.1;
        for _ in 0..10 {
            m_dbl.step(InputState::default(), InputState::default());
        }
        assert!(m_dbl.priority_fencer.is_some());
        m_dbl.place_fencer(0, -1.10);
        m_dbl.place_fencer(1, 1.10);
        for _ in 0..45 {
            m_dbl.step(
                InputState::new(
                    FootworkCmd::Lunge,
                    ArmCmd::Extend,
                    GuardLine::Quarte,
                    0.0,
                    0.0,
                ),
                InputState::new(
                    FootworkCmd::Lunge,
                    ArmCmd::Extend,
                    GuardLine::Quarte,
                    0.0,
                    0.0,
                ),
            );
        }
        assert_eq!(
            m_dbl.scores,
            [0, 0],
            "double touch in priority minute must NOT increment scores"
        );
        assert!(
            !matches!(m_dbl.phase, MatchPhase::MatchOver { .. }),
            "double touch in priority minute must NOT end the match"
        );

        // 5. Regulation double touch at (score_limit - 1) does NOT increment scores (stays 4-4)
        let mut m_44 = MatchState::new(Weapon::Epee, 101);
        m_44.bout_config.score_limit = 5;
        m_44.scores = [4, 4];
        m_44.place_fencer(0, -1.10);
        m_44.place_fencer(1, 1.10);
        for _ in 0..45 {
            m_44.step(
                InputState::new(
                    FootworkCmd::Lunge,
                    ArmCmd::Extend,
                    GuardLine::Quarte,
                    0.0,
                    0.0,
                ),
                InputState::new(
                    FootworkCmd::Lunge,
                    ArmCmd::Extend,
                    GuardLine::Quarte,
                    0.0,
                    0.0,
                ),
            );
        }
        assert_eq!(
            m_44.scores,
            [4, 4],
            "regulation double touch at 4-4 must NOT count (scores stay 4-4)"
        );
        assert!(
            !matches!(m_44.phase, MatchPhase::MatchOver { .. }),
            "regulation double touch at 4-4 must NOT end the bout"
        );
    }

    #[test]
    fn blade_bind_slides_smoothly_without_violent_bouncing() {
        for segs in [4usize, 10usize] {
            let bp = BladeParams {
                segments: segs,
                ..Default::default()
            };
            let mut m = MatchState::with_params(
                Weapon::Epee,
                707,
                FormParams::default(),
                bp,
                BalanceParams::default(),
                BoutConfig::default(),
            );
            m.place_fencer(0, -1.05);
            m.place_fencer(1, 1.05);

            // Engage in Quarte then bind smoothly across into Sixte while P2 holds extended Quarte
            let mut max_tip_speed = 0.0_f64;
            let mut yaw_reversals = 0u32;
            let mut prev_yaw_vel = 0.0_f64;
            for t in 0..75 {
                let p1_line = if t < 20 {
                    GuardLine::Quarte
                } else {
                    GuardLine::Sixte
                };
                m.step(
                    InputState::new(FootworkCmd::Idle, ArmCmd::Extend, p1_line, 0.0, 0.0),
                    InputState::new(
                        FootworkCmd::Idle,
                        ArmCmd::Extend,
                        GuardLine::Quarte,
                        0.0,
                        0.0,
                    ),
                );
                if t >= 25 {
                    max_tip_speed = max_tip_speed
                        .max(m.fencers[0].blade.tip_speed)
                        .max(m.fencers[1].blade.tip_speed);
                    let yv = m.fencers[1].blade.root_omega_yaw;
                    if prev_yaw_vel.abs() > 1.5
                        && yv.abs() > 1.5
                        && prev_yaw_vel.signum() != yv.signum()
                    {
                        yaw_reversals += 1;
                    }
                    prev_yaw_vel = yv;
                }
            }
            assert!(
                max_tip_speed < 10.0,
                "N={segs}: blade bind should slide smoothly without violent bounce spikes, got max_tip_speed={max_tip_speed:.2} m/s"
            );
            assert!(
                yaw_reversals <= 6,
                "N={segs}: blade bind should not chatter rapidly back and forth, got yaw_reversals={yaw_reversals}"
            );
        }
    }

    #[test]
    fn retreating_off_piste_awards_touch_to_opponent() {
        let mut m = MatchState::new(Weapon::Epee, 808);
        m.place_fencer(0, -6.65);
        m.place_fencer(1, -2.0);

        // P1 retreats straight off the rear piste boundary (-7.0 m)
        for _ in 0..40 {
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
        assert_eq!(
            m.scores,
            [0, 1],
            "stepping off the rear piste boundary must award a touch to the opponent"
        );

        // After the 60-tick TouchScored pause, fencers should reset cleanly to center en-garde
        for _ in 0..70 {
            m.step(InputState::default(), InputState::default());
        }
        assert!(matches!(m.phase, MatchPhase::Fence));
        assert!(m.fencers[0].pose.front_toe.x < -fencer::EN_GARDE_X && m.fencers[0].root_x.abs() < 3.0);
    }

    #[test]
    fn foil_valid_torso_vs_off_target_and_300ms_lockout() {
        let cfg = BoutConfig::default();
        assert!((cfg.foil_lockout_secs - 0.300).abs() < 1e-9);
        assert!(is_valid_foil_target(TargetZone::Torso));
        assert!(!is_valid_foil_target(TargetZone::Arm));
        assert!(!is_valid_foil_target(TargetZone::Leg));
        assert!(!is_valid_foil_target(TargetZone::Mask));

        // 1. Single valid torso hit waits for 300ms lockout then awards point
        assert_eq!(
            evaluate_foil_lockout(0.150, Some(TargetZone::Torso), None, RowOwner::P1, &cfg),
            None
        );
        let single_valid =
            evaluate_foil_lockout(0.301, Some(TargetZone::Torso), None, RowOwner::P1, &cfg)
                .unwrap();
        assert!(single_valid.p1_scored && !single_valid.p2_scored);
        assert!(!single_valid.p1_off_target && !single_valid.p2_off_target);

        // 2. Single off-target (arm/mask/leg) lights white lamp and awards NO point
        let single_off =
            evaluate_foil_lockout(0.301, Some(TargetZone::Arm), None, RowOwner::P1, &cfg).unwrap();
        assert!(!single_off.p1_scored && !single_off.p2_scored);
        assert!(single_off.p1_off_target && !single_off.p2_off_target);

        // 3. Both hit valid within 300ms -> RoW holder scores
        let both_valid_p1 = evaluate_foil_lockout(
            0.120,
            Some(TargetZone::Torso),
            Some(TargetZone::Torso),
            RowOwner::P1,
            &cfg,
        )
        .unwrap();
        assert!(both_valid_p1.p1_scored && !both_valid_p1.p2_scored);

        // 4. FIE t.89: RoW holder hits OFF-TARGET while defender hits VALID -> NO touch awarded
        let row_off_def_valid = evaluate_foil_lockout(
            0.120,
            Some(TargetZone::Arm),
            Some(TargetZone::Torso),
            RowOwner::P1,
            &cfg,
        )
        .unwrap();
        assert!(!row_off_def_valid.p1_scored && !row_off_def_valid.p2_scored);
        assert!(row_off_def_valid.p1_off_target && !row_off_def_valid.p2_off_target);

        // 5. Simultaneous valid-valid with RowOwner::None -> NO touch awarded
        let simul = evaluate_foil_lockout(
            0.050,
            Some(TargetZone::Torso),
            Some(TargetZone::Torso),
            RowOwner::None,
            &cfg,
        )
        .unwrap();
        assert!(!simul.p1_scored && !simul.p2_scored && simul.simultaneous_no_touch);
    }

    #[test]
    fn foil_attack_initiation_simultaneous_and_attack_no() {
        // 1. P1 initiates an extending advance + lunge while P2 stays neutral -> P1 owns Attack RoW
        let mut m = MatchState::with_blade_segments(Weapon::Foil, 701, 10);
        let p1_atk = InputState::new(
            FootworkCmd::Advance,
            ArmCmd::Extend,
            GuardLine::Sixte,
            0.0,
            0.0,
        );
        for _ in 0..18 {
            m.step(p1_atk, InputState::default());
        }
        assert_eq!(m.foil_row.owner, RowOwner::P1);
        assert_eq!(m.foil_row.reason, RowReason::Attack);

        // Ego-centric observation slot [43] reports +1.0 for P1 and -1.0 for P2
        let mut obs0 = [0.0f32; OBS_DIM];
        let mut obs1 = [0.0f32; OBS_DIM];
        write_ego_observation(&m, 0, &mut obs0);
        write_ego_observation(&m, 1, &mut obs1);
        assert_eq!(obs0[42], 1.0); // Weapon::Foil
        assert_eq!(obs0[43], 1.0);
        assert_eq!(obs1[43], -1.0);

        // 2. P1 retreats -> Attack-No drops RoW, P2 advancing with extended arm takes over!
        let p1_ret = InputState::new(
            FootworkCmd::Retreat,
            ArmCmd::Neutral,
            GuardLine::Sixte,
            0.0,
            0.0,
        );
        let p2_atk = InputState::new(
            FootworkCmd::Advance,
            ArmCmd::Extend,
            GuardLine::Sixte,
            0.0,
            0.0,
        );
        for _ in 0..25 {
            m.step(p1_ret, p2_atk);
        }
        assert_eq!(
            m.foil_row.owner,
            RowOwner::P2,
            "once P1 retreats (Attack-No), P2's forward extending attack must take RoW"
        );
        assert_eq!(m.foil_row.reason, RowReason::Attack);

        // 3. Simultaneous initiation within 80ms -> RowOwner::None
        let mut ms = MatchState::with_blade_segments(Weapon::Foil, 702, 10);
        for _ in 0..15 {
            ms.step(p1_atk, p2_atk);
        }
        assert_eq!(
            ms.foil_row.owner,
            RowOwner::None,
            "simultaneous attacks initiated together must leave RoW neutral"
        );
        write_ego_observation(&ms, 0, &mut obs0);
        assert_eq!(obs0[43], 0.0);
    }

    #[test]
    fn foil_point_in_line_and_beat_attack() {
        let mut m = MatchState::with_blade_segments(Weapon::Foil, 703, 10);
        let p1_pil = InputState::new(
            FootworkCmd::Idle,
            ArmCmd::Extend,
            GuardLine::Sixte,
            0.0,
            0.0,
        );
        // Hold Point-in-Line for > 0.25s (30 ticks = 0.50s)
        for _ in 0..30 {
            m.step(p1_pil, InputState::default());
        }
        assert_eq!(m.foil_row.owner, RowOwner::P1);
        assert_eq!(m.foil_row.reason, RowReason::PointInLine);

        // P2 launches an attack WITHOUT beating P1's blade -> P1 keeps Point-in-Line priority!
        let p2_atk = InputState::new(
            FootworkCmd::Advance,
            ArmCmd::Extend,
            GuardLine::Sixte,
            0.0,
            0.0,
        );
        for _ in 0..12 {
            m.step(p1_pil, p2_atk);
        }
        assert_eq!(m.foil_row.owner, RowOwner::P1);
        assert_eq!(m.foil_row.reason, RowReason::PointInLine);

        // P2 executes a blade beat on P1's Point-in-Line -> Point-in-Line broken, P2 gains BeatAttack!
        let beat_ev = SimEvent {
            tick: m.tick,
            kind: EventKind::BladeBeat,
            pos: Vec3::ZERO,
            intensity: 2.0,
            p1_u: 0.70,
            p2_u: 0.35,
        };
        m.foil_row.on_blade_contact(beat_ev, &m.fencers, [0.01, 0.08]);
        assert_eq!(m.foil_row.owner, RowOwner::P2);
        assert_eq!(m.foil_row.reason, RowReason::BeatAttack);
    }

    #[test]
    fn foil_ambiguous_blade_contact_forte_and_displacement_tiebreaker() {
        let m = MatchState::with_blade_segments(Weapon::Foil, 704, 10);

        // 1. Ambiguous neutral contact: P1 closer to forte (u=0.40 vs 0.55) -> P1 wins RoW
        let mut row1 = FoilRowState::default();
        let ev_forte = SimEvent {
            tick: 10,
            kind: EventKind::BladeContact,
            pos: Vec3::ZERO,
            intensity: 1.5,
            p1_u: 0.40,
            p2_u: 0.55,
        };
        row1.on_blade_contact(ev_forte, &m.fencers, [0.02, 0.02]);
        assert_eq!(row1.owner, RowOwner::P1);
        assert_eq!(row1.reason, RowReason::BeatAttack);

        // 2. Equal u (0.50 vs 0.50): P2 displaced P1's blade more (0.06m vs 0.01m) -> P2 wins RoW!
        let mut row2 = FoilRowState::default();
        let ev_equal = SimEvent {
            tick: 10,
            kind: EventKind::BladeContact,
            pos: Vec3::ZERO,
            intensity: 1.5,
            p1_u: 0.50,
            p2_u: 0.50,
        };
        row2.on_blade_contact(ev_equal, &m.fencers, [0.01, 0.06]);
        assert_eq!(row2.owner, RowOwner::P2);
        assert_eq!(row2.reason, RowReason::BeatAttack);

        // 3. Active P1 attacker with equal u (0.50 vs 0.50), but P2 displaced P1's blade more -> P2 ParryRiposte!
        let mut row3 = FoilRowState {
            owner: RowOwner::P1,
            reason: RowReason::Attack,
            ..FoilRowState::default()
        };
        row3.on_blade_contact(ev_equal, &m.fencers, [0.01, 0.06]);
        assert_eq!(row3.owner, RowOwner::P2);
        assert_eq!(row3.reason, RowReason::ParryRiposte);
    }

    #[test]
    fn parry_diverts_attack_without_bouncing_through_and_enables_riposte_all_weapons() {
        // Test across ALL THREE weapons (Épée, Foil, Sabre) and BOTH 4-segment and 10-segment blades!
        for weapon in [Weapon::Epee, Weapon::Foil, Weapon::Sabre] {
            for segs in [4usize, 10usize] {
                // --- Control run: P1 lunges straight at P2's upper torso (chest level) ---
                let mut ctrl = MatchState::with_blade_segments(weapon, 705, segs);
                ctrl.place_fencer(0, -1.20);
                ctrl.place_fencer(1, 1.20);

                let mut ctrl_tip_z = Vec::with_capacity(40);
                for t in 0..85usize {
                    let p1_in = if t < 4 {
                        InputState::new(
                            FootworkCmd::Idle,
                            ArmCmd::Extend,
                            GuardLine::Quarte,
                            -0.06,
                            0.06,
                        )
                    } else if t < 24 {
                        InputState::new(
                            FootworkCmd::Lunge,
                            ArmCmd::Extend,
                            GuardLine::Quarte,
                            -0.06,
                            0.06,
                        )
                    } else {
                        InputState::new(
                            FootworkCmd::Recover,
                            ArmCmd::Neutral,
                            GuardLine::Quarte,
                            -0.06,
                            0.06,
                        )
                    };
                    // P2 holds blade out of the way in Octave (low outside) and does NOT parry
                    let p2_idle = InputState::new(
                        FootworkCmd::Idle,
                        ArmCmd::Neutral,
                        GuardLine::Octave,
                        -0.35,
                        0.30,
                    );
                    ctrl.step(p1_in, p2_idle);
                    if t < 40 {
                        ctrl_tip_z.push(ctrl.fencers[0].blade.tip().z);
                    }
                }
                assert_eq!(
                    ctrl.scores, [1, 0],
                    "{weapon:?} N={segs}: control unparried lunge must cleanly score a valid Torso touch for P1 (off_target={:?}, phase={:?})",
                    ctrl.off_target_lights, ctrl.phase
                );

                // --- Parry-Riposte run: identical P1 lunge, P2 closes Quarte parry then ripostes ---
                let mut parry = MatchState::with_blade_segments(weapon, 705, segs);
                parry.place_fencer(0, -1.20);
                parry.place_fencer(1, 1.20);

                let mut p2_gained_parry_row = false;
                let mut max_diversion_z = 0.0f64;
                let mut parry_contact_ticks = 0u32;
                for t in 0..115 {
                    let p1_in = if t < 4 {
                        InputState::new(
                            FootworkCmd::Idle,
                            ArmCmd::Extend,
                            GuardLine::Quarte,
                            -0.06,
                            0.06,
                        )
                    } else if t < 24 {
                        InputState::new(
                            FootworkCmd::Lunge,
                            ArmCmd::Extend,
                            GuardLine::Quarte,
                            -0.06,
                            0.06,
                        )
                    } else {
                        InputState::new(
                            FootworkCmd::Recover,
                            ArmCmd::Neutral,
                            GuardLine::Quarte,
                            -0.06,
                            0.06,
                        )
                    };

                    // P2 meets P1's chest-level attack by closing a real Quarte parry (carrying P1's
                    // blade smoothly off-line and keeping the line closed), then delivers a direct
                    // riposte aimed cleanly at P1's torso!
                    let p2_in = if t < 20 {
                        InputState::new(
                            FootworkCmd::Idle,
                            ArmCmd::Neutral,
                            GuardLine::Quarte,
                            match weapon {
                                Weapon::Sabre => -0.76,
                                Weapon::Foil => -0.23,
                                Weapon::Epee => -0.21,
                            },
                            if weapon == Weapon::Sabre { -0.20 } else { -0.30 },
                        )
                    } else {
                        let g = parry.fencers[1].blade.nodes[0];
                        let tgt = parry.fencers[0]
                            .pose
                            .pelvis
                            .lerp(parry.fencers[0].pose.chest, 0.35);
                        let dx = (g.x - tgt.x).max(0.25);
                        let dy = tgt.y - g.y;
                        let dz = -(tgt.z - g.z);
                        let pitch_rad = dy.atan2(dx) - 0.04;
                        let pitch_scale = if pitch_rad >= 0.0 {
                            parry.blade_params.max_wrist_pitch_up
                        } else {
                            parry.blade_params.max_wrist_pitch_down
                        };
                        let pitch = if weapon == Weapon::Sabre && t < 24 {
                            0.25
                        } else if weapon == Weapon::Sabre {
                            -0.22
                        } else {
                            (pitch_rad / pitch_scale).clamp(-0.9, 0.9)
                        };
                        let yaw = (dz.atan2(dx) / parry.blade_params.max_wrist_yaw).clamp(-0.6, 0.6);
                        let fw = if weapon == Weapon::Sabre {
                            if t < 34 {
                                FootworkCmd::Lunge
                            } else {
                                FootworkCmd::Advance
                            }
                        } else if dx > 1.15 {
                            FootworkCmd::Advance
                        } else {
                            FootworkCmd::Idle
                        };
                        let riposte_line = if weapon == Weapon::Sabre {
                            GuardLine::Sixte
                        } else {
                            GuardLine::Quarte
                        };
                        InputState::new(fw, ArmCmd::Extend, riposte_line, pitch, yaw)
                    };

                    parry.step(p1_in, p2_in);
                    if let Some(ev) = parry.tick_event {
                        if matches!(
                            ev.kind,
                            EventKind::BladeContact | EventKind::BladeBeat | EventKind::GuardBlock
                        ) {
                            parry_contact_ticks += 1;
                        }
                    }
                    if parry.foil_row.owner == RowOwner::P2
                        && parry.foil_row.reason == RowReason::ParryRiposte
                    {
                        p2_gained_parry_row = true;
                    }
                    if let Some(&cz) = ctrl_tip_z.get(t) {
                        if (8..30).contains(&t) {
                            let dz = (parry.fencers[0].blade.tip().z - cz).abs();
                            if dz > max_diversion_z {
                                max_diversion_z = dz;
                            }
                        }
                    }
                }

                assert!(
                    parry_contact_ticks > 0,
                    "{weapon:?} N={segs}: P2's parry must make blade contact"
                );
                if matches!(weapon, Weapon::Foil | Weapon::Sabre) {
                    assert!(
                        p2_gained_parry_row,
                        "{weapon:?} N={segs}: P2's parry must transfer Right-of-Way to P2 (ParryRiposte)"
                    );
                }
                let min_div = if weapon == Weapon::Sabre { 0.10 } else { 0.12 };
                assert!(
                    max_diversion_z > min_div,
                    "{weapon:?} N={segs}: parry must genuinely divert P1's blade trajectory laterally off target (got max_diversion_z={max_diversion_z:.3} m, scores={:?})",
                    parry.scores
                );
                assert_eq!(
                    parry.scores[0], 0,
                    "{weapon:?} N={segs}: P1's parried attack must NOT bounce through or score on P2's torso (scores={:?})",
                    parry.scores
                );
                assert_eq!(
                    parry.scores[1], 1,
                    "{weapon:?} N={segs}: P2's riposte after parry must score a valid Torso touch (scores={:?}, off_target={:?}, phase={:?})",
                    parry.scores, parry.off_target_lights, parry.phase
                );
            }
        }
    }

    #[test]
    fn bind_control_depends_on_forte_leverage_and_fencer_balance() {
        // 1. Forte vs Foible: P1's forte binds P2's foible (Quarte -> Sixte vs extended Quarte)
        for segs in [4usize, 10usize] {
            let mut m = MatchState::with_blade_segments(Weapon::Foil, 811, segs);
            m.place_fencer(0, -1.05);
            m.place_fencer(1, 1.05);
            let mut max_p1_loss = 0.0f64;
            let mut max_p2_loss = 0.0f64;
            for t in 0..60 {
                let p1_line = if t < 15 {
                    GuardLine::Quarte
                } else {
                    GuardLine::Sixte
                };
                // P1 uses ArmCmd::Neutral (forte at contact, pitch=+0.08 to match extended height)
                // vs P2 ArmCmd::Extend (foible at contact).
                m.step(
                    InputState::new(FootworkCmd::Idle, ArmCmd::Neutral, p1_line, 0.08, 0.0),
                    InputState::new(
                        FootworkCmd::Idle,
                        ArmCmd::Extend,
                        GuardLine::Quarte,
                        0.0,
                        0.0,
                    ),
                );
                max_p1_loss = max_p1_loss.max(m.fencers[0].blade.bind_loss);
                max_p2_loss = max_p2_loss.max(m.fencers[1].blade.bind_loss);
            }
            assert!(
                max_p2_loss > 0.04 && max_p2_loss > max_p1_loss * 1.5,
                "N={segs}: forte must win bind control over foible (max_p1_loss={max_p1_loss:.3}, max_p2_loss={max_p2_loss:.3})"
            );
        }

        // 2. Pure balance tie-breaker at equal leverage (identical opposing blades, P1 balanced vs P2 off-balance)
        let mut m_eq = MatchState::with_blade_segments(Weapon::Foil, 812, 10);
        m_eq.place_fencer(0, -1.05);
        m_eq.place_fencer(1, 1.05);
        for _ in 0..18 {
            m_eq.step(
                InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Quarte, 0.0, 0.0),
                InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Quarte, 0.0, 0.0),
            );
        }
        let mut max_p1_loss = 0.0f64;
        let mut max_p2_loss = 0.0f64;
        for t in 0..30 {
            let (left, right) = m_eq.fencers.split_at_mut(1);
            let f0 = &mut left[0];
            let f1 = &mut right[0];
            f0.blade.step_substep(
                f0.facing,
                f0.pose.sword_wrist,
                0.0,
                0.28,
                &m_eq.blade_params,
                SUBSTEP_DT,
            );
            f1.blade.step_substep(
                f1.facing,
                f1.pose.sword_wrist,
                0.0,
                0.28,
                &m_eq.blade_params,
                SUBSTEP_DT,
            );
            collision::resolve_blade_collisions(
                t,
                SUBSTEP_DT,
                f0.facing,
                f0.pose.sword_wrist,
                1.0, // P1 balanced
                &mut f0.blade,
                f1.facing,
                f1.pose.sword_wrist,
                0.40, // P2 off-balance
                &mut f1.blade,
            );
            max_p1_loss = max_p1_loss.max(f0.blade.bind_loss);
            max_p2_loss = max_p2_loss.max(f1.blade.bind_loss);
        }
        assert!(
            max_p2_loss > 0.05 && max_p2_loss > max_p1_loss * 2.0,
            "balanced fencer must overpower off-balance fencer in an equal-leverage bind (max_p1_loss={max_p1_loss:.3}, max_p2_loss={max_p2_loss:.3})"
        );
    }

    #[test]
    fn foil_active_parry_stops_walking_march_and_preserves_forte_beat() {
        let mut m = MatchState::new(Weapon::Foil, 801);
        m.fencers[0].footwork = fencer::FootworkState::StepReach {
            dir: 1.0,
            elapsed: 0.1,
            start_root_x: -2.0,
            start_front_x: -1.65,
            start_rear_x: -2.35,
        };
        m.fencers[0].arm_extension = 0.95;
        m.fencers[0].blade.root_omega_yaw = 0.5;
        m.fencers[1].blade.root_omega_yaw = 4.0; // Defender actively sweeps across line

        let mut row = FoilRowState {
            owner: RowOwner::P1,
            reason: RowReason::Attack,
            ..FoilRowState::default()
        };

        // Middle-on-middle active parry sweep against walking march -> defender wins ParryRiposte
        let ev_mid = SimEvent {
            tick: 10,
            kind: EventKind::BladeContact,
            pos: math::Vec3::ZERO,
            p1_u: 0.45,
            p2_u: 0.48, // slightly further from forte (within 0.06), but active sweep
            intensity: 0.60,
        };
        row.on_blade_contact(ev_mid, &m.fencers, [0.0, 0.0]);
        assert_eq!(row.owner, RowOwner::P2);
        assert_eq!(row.reason, RowReason::ParryRiposte);

        // Attacker forte-on-foible beat (a_u + 0.02 < d_u) must STILL win BeatAttack
        let mut row_beat = FoilRowState {
            owner: RowOwner::P1,
            reason: RowReason::Attack,
            ..FoilRowState::default()
        };
        let ev_beat = SimEvent {
            tick: 11,
            kind: EventKind::BladeBeat,
            pos: math::Vec3::ZERO,
            p1_u: 0.35,
            p2_u: 0.65,
            intensity: 0.90,
        };
        row_beat.on_blade_contact(ev_beat, &m.fencers, [0.02, 0.0]);
        assert_eq!(row_beat.owner, RowOwner::P1);
        assert_eq!(row_beat.reason, RowReason::BeatAttack);
    }

    #[test]
    fn foil_point_in_line_establishes_out_of_measure_against_march_but_not_in_measure() {
        // Out of measure (4.0 m apart): P2 marches on tick 0 while P1 holds clean Point-in-Line.
        // P1 must establish Point-in-Line once hold >= 0.150 s.
        let mut m_far = MatchState::new(Weapon::Foil, 802);
        let p1_pil = InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, 0.0, 0.0);
        let p2_march = InputState::new(
            FootworkCmd::Advance,
            ArmCmd::Extend,
            GuardLine::Sixte,
            0.0,
            0.0,
        );
        let mut saw_p1_pil = false;
        for _ in 0..25 {
            m_far.step(p1_pil, p2_march);
            if m_far.foil_row.owner == RowOwner::P1
                && m_far.foil_row.reason == RowReason::PointInLine
            {
                saw_p1_pil = true;
                break;
            }
        }
        assert!(
            saw_p1_pil,
            "P1 holding clean Point-in-Line at >= 2.80 m must establish PiL even vs tick-1 march (owner={:?}, reason={:?})",
            m_far.foil_row.owner, m_far.foil_row.reason
        );

        // Inside measure (2.2 m apart): P2 already owns Attack; P1 extending late must NOT steal PiL.
        let mut m_near = MatchState::new(Weapon::Foil, 803);
        m_near.place_fencer(0, -1.10);
        m_near.place_fencer(1, 1.10);
        let p1_idle = InputState::new(FootworkCmd::Idle, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0);
        for _ in 0..4 {
            m_near.step(p1_idle, p2_march);
        }
        assert_eq!(m_near.foil_row.owner, RowOwner::P2);
        assert_eq!(m_near.foil_row.reason, RowReason::Attack);

        for _ in 0..15 {
            m_near.step(p1_pil, p2_march);
            assert!(
                !(m_near.foil_row.owner == RowOwner::P1
                    && m_near.foil_row.reason == RowReason::PointInLine),
                "P1 must not establish late Point-in-Line inside 2.80 m against an active attack"
            );
        }
    }

    #[test]
    fn observation_exposes_row_reason_and_bind_loss() {
        let mut m = MatchState::new(Weapon::Foil, 804);
        m.foil_row.owner = RowOwner::P1;
        m.foil_row.reason = RowReason::ParryRiposte;
        m.fencers[0].blade.bind_loss = 0.25;
        m.fencers[1].blade.bind_loss = 0.70;

        let mut obs0 = [0.0f32; OBS_DIM];
        let mut obs1 = [0.0f32; OBS_DIM];
        write_ego_observation(&m, 0, &mut obs0);
        write_ego_observation(&m, 1, &mut obs1);

        assert_eq!(OBS_DIM, 71);
        assert!((obs0[66] - (m.bout_config.score_limit as f32 / 15.0)).abs() < 1e-5);
        assert!((obs0[48] - 0.8).abs() < 1e-5, "ParryRiposte = 4/5 = 0.8");
        assert!((obs1[48] - 0.8).abs() < 1e-5);
        assert!((obs0[49] - 0.25).abs() < 1e-5);
        assert!((obs0[50] - 0.70).abs() < 1e-5);
        assert!((obs1[49] - 0.70).abs() < 1e-5);
        assert!((obs1[50] - 0.25).abs() < 1e-5);

        // Blade tip 3D velocity vectors (obs[55..58] self, obs[58..61] opp) in ego frame
        let flick = InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, -0.8, 0.4);
        let idle = InputState::default();
        for _ in 0..8 {
            m.step(flick, idle);
        }
        write_ego_observation(&m, 0, &mut obs0);
        write_ego_observation(&m, 1, &mut obs1);
        let self_v_mag = (obs0[55] * obs0[55] + obs0[56] * obs0[56] + obs0[57] * obs0[57]).sqrt();
        assert!(self_v_mag > 0.05, "P1 tip velocity must be nonzero during flick (got {self_v_mag:.4})");
        // P1's ego self tip vel matches P2's ego opp tip vel (with x & z sign mirrored by facing)
        assert!((obs0[55] + obs1[58]).abs() < 1e-5);
        assert!((obs0[56] - obs1[59]).abs() < 1e-5);
        assert!((obs0[57] + obs1[60]).abs() < 1e-5);
        // Opponent sword-hand position relative to self guard (obs[61..64]): positive x ahead of P1
        assert!(obs0[61] > 0.5, "opponent sword hand must be ahead of P1 guard (got {:.3})", obs0[61]);
        assert!(obs1[61] > 0.5, "opponent sword hand must be ahead of P2 guard (got {:.3})", obs1[61]);
    }

    #[test]
    fn sabre_bans_offensive_fleche_and_enforces_above_waist_target_and_170ms_lockout() {
        // 1. Flèche is banned for offense in Sabre (FIE t.101)
        let mut m = MatchState::new(Weapon::Sabre, 901);
        let fleche_in = InputState::new(
            FootworkCmd::Fleche,
            ArmCmd::Extend,
            GuardLine::Sixte,
            0.0,
            0.0,
        );
        let idle = InputState::default();
        for _ in 0..30 {
            m.step(fleche_in, idle);
            assert!(
                !matches!(m.fencers[0].footwork, FootworkState::Fleche { .. }),
                "Sabre must ban offensive flèche (FIE t.101)"
            );
        }

        // 2. Above-waist target mask: Mask, Torso, Arm valid; Leg ignored
        assert!(is_valid_sabre_target(TargetZone::Mask));
        assert!(is_valid_sabre_target(TargetZone::Torso));
        assert!(is_valid_sabre_target(TargetZone::Arm));
        assert!(!is_valid_sabre_target(TargetZone::Leg));

        // 3. 170 ms lockout + FIE RoW resolution
        let cfg = BoutConfig::default();
        assert!((cfg.sabre_lockout_secs - 0.170).abs() < 1e-9);
        assert!(evaluate_sabre_lockout(
            0.100,
            Some(TargetZone::Mask),
            None,
            RowOwner::P1,
            &cfg
        )
        .is_none());
        let single = evaluate_sabre_lockout(
            0.171,
            Some(TargetZone::Mask),
            None,
            RowOwner::None,
            &cfg,
        )
        .unwrap();
        assert!(single.p1_scored && !single.p2_scored && !single.simultaneous_no_touch);

        let row_win = evaluate_sabre_lockout(
            0.080,
            Some(TargetZone::Arm),
            Some(TargetZone::Torso),
            RowOwner::P2,
            &cfg,
        )
        .unwrap();
        assert!(!row_win.p1_scored && row_win.p2_scored);

        let sim_no_touch = evaluate_sabre_lockout(
            0.080,
            Some(TargetZone::Mask),
            Some(TargetZone::Mask),
            RowOwner::None,
            &cfg,
        )
        .unwrap();
        assert!(!sim_no_touch.p1_scored && !sim_no_touch.p2_scored && sim_no_touch.simultaneous_no_touch);
    }

    #[test]
    fn sabre_quinte_5_line_blocks_downward_head_cut_and_grants_parry_riposte() {
        for segs in [4usize, 10usize] {
            // --- Control run: P1 raises blade overhead out of reach, then advances and cuts
            // downward onto P2's head (Mask) while P2 stays low in Octave ---
            let mut ctrl = MatchState::with_blade_segments(Weapon::Sabre, 905, segs);
            ctrl.place_fencer(0, -1.02);
            ctrl.place_fencer(1, 1.02);

            for t in 0..75 {
                let p1_in = if t < 12 {
                    // Wind up high overhead while out of reach
                    InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Quarte, 0.95, 0.04)
                } else if t < 22 {
                    // Step into head-cut measure with blade raised high
                    InputState::new(
                        FootworkCmd::Advance,
                        ArmCmd::Extend,
                        GuardLine::Quarte,
                        0.85,
                        0.04,
                    )
                } else {
                    // Fast downward vertical head cut onto P2's Mask
                    InputState::new(
                        FootworkCmd::Idle,
                        ArmCmd::Extend,
                        GuardLine::Quarte,
                        -0.65,
                        0.04,
                    )
                };
                let p2_low = InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Neutral,
                    GuardLine::Octave,
                    -0.45,
                    0.35,
                );
                ctrl.step(p1_in, p2_low);
            }
            assert_eq!(
                ctrl.scores, [1, 0],
                "Sabre N={segs}: unblocked downward head cut must cleanly score on Mask (phase={:?})",
                ctrl.phase
            );

            // --- Quinte (5) parry run: identical downward head cut, P2 raises GuardLine::Quinte (5) ---
            let mut block = MatchState::with_blade_segments(Weapon::Sabre, 905, segs);
            block.place_fencer(0, -1.02);
            block.place_fencer(1, 1.02);

            let mut quinte_contact = false;
            let mut p2_gained_parry_row = false;
            for t in 0..105 {
                let p1_in = if t < 12 {
                    InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Quarte, 0.95, 0.04)
                } else if t < 22 {
                    InputState::new(
                        FootworkCmd::Advance,
                        ArmCmd::Extend,
                        GuardLine::Quarte,
                        0.85,
                        0.04,
                    )
                } else if t < 30 {
                    InputState::new(
                        FootworkCmd::Idle,
                        ArmCmd::Extend,
                        GuardLine::Quarte,
                        -0.65,
                        0.04,
                    )
                } else {
                    InputState::new(
                        FootworkCmd::Idle,
                        ArmCmd::Neutral,
                        GuardLine::Octave,
                        -0.40,
                        0.30,
                    )
                };
                // P2 stays low in Octave while P1 winds up (t < 15), then snaps up Quinte (5)
                // (t = 15..34) to block P1's downward head cut, then immediately ripostes (t >= 34)!
                let p2_in = if t < 15 {
                    InputState::new(
                        FootworkCmd::Idle,
                        ArmCmd::Neutral,
                        GuardLine::Octave,
                        -0.45,
                        0.35,
                    )
                } else if t < 34 {
                    InputState::new(
                        FootworkCmd::Idle,
                        ArmCmd::Neutral,
                        GuardLine::Quinte,
                        0.0,
                        0.0,
                    )
                } else {
                    InputState::new(
                        FootworkCmd::Lunge,
                        ArmCmd::Extend,
                        GuardLine::Quarte,
                        -0.14,
                        0.0,
                    )
                };
                block.step(p1_in, p2_in);
                if let Some(ev) = block.tick_event {
                    if matches!(
                        ev.kind,
                        EventKind::BladeContact | EventKind::BladeBeat | EventKind::GuardBlock
                    ) {
                        quinte_contact = true;
                    }
                }
                if block.foil_row.owner == RowOwner::P2
                    && block.foil_row.reason == RowReason::ParryRiposte
                {
                    p2_gained_parry_row = true;
                }
            }
            assert!(
                quinte_contact,
                "Sabre N={segs}: Quinte (5) overhead bar must intercept P1's downward head cut"
            );
            assert_eq!(
                block.scores[0], 0,
                "Sabre N={segs}: Quinte (5) must block P1's downward head cut without letting it hit the Mask"
            );
            assert!(
                p2_gained_parry_row,
                "Sabre N={segs}: Quinte (5) block must grant P2 ParryRiposte priority"
            );
            assert_eq!(
                block.scores[1], 1,
                "Sabre N={segs}: P2 must be able to riposte and score after blocking with Quinte (5)"
            );
        }
    }

    #[test]
    fn sabre_en_garde_holds_blade_upright_and_lowers_for_point_in_line() {
        let mut m = MatchState::new(Weapon::Sabre, 910);
        let idle = InputState::default();
        // Tick 0 and steady-state en-garde: blade held nearly perpendicular to the ground
        assert!(
            m.fencers[0].blade.root_pitch >= 1.15,
            "Sabre must start upright in en-garde (got {:.2} rad)",
            m.fencers[0].blade.root_pitch
        );
        for _ in 0..20 {
            m.step(idle, idle);
        }
        let wrist = m.fencers[0].pose.sword_wrist;
        let tip = m.fencers[0].blade.tip();
        assert!(
            m.fencers[0].blade.root_pitch >= 1.15 && (tip.y - wrist.y) >= 0.78,
            "Sabre en-garde must keep blade nearly perpendicular to ground (pitch={:.2}, dy={:.2})",
            m.fencers[0].blade.root_pitch,
            tip.y - wrist.y
        );

        // Extending into Point-in-Line smoothly lowers the blade horizontal and establishes PiL
        let pil = InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, 0.0, 0.0);
        for _ in 0..25 {
            m.step(pil, idle);
        }
        assert!(
            m.fencers[0].blade.root_pitch.abs() <= 0.25,
            "Sabre Point-in-Line must drop blade horizontal (got pitch={:.2})",
            m.fencers[0].blade.root_pitch
        );
        assert_eq!(m.foil_row.owner, RowOwner::P1);
        assert_eq!(m.foil_row.reason, RowReason::PointInLine);

        // Contrast: Foil & Épée remain horizontal in en-garde
        let mut m_foil = MatchState::new(Weapon::Foil, 910);
        for _ in 0..15 {
            m_foil.step(idle, idle);
        }
        assert!(m_foil.fencers[0].blade.root_pitch.abs() <= 0.20);
    }

    #[test]
    fn sabre_finger_guard_stops_hand_cut_when_oriented_correctly_and_exposes_when_turned_away() {
        for segs in [4usize, 10usize] {
            // P1 & P2 at wrist-cut measure (sep = 2.04 m): P1 whips an outside-in cut (from world -Z
            // toward world +Z) directly onto the outside (world -Z) of P2's extended wrist/hand.
            let aim_hand_cut = |m: &MatchState, t: usize| -> InputState {
                let g = m.fencers[0].pose.sword_wrist;
                let hand = m.fencers[1]
                    .pose
                    .sword_wrist
                    .lerp(m.fencers[1].pose.sword_elbow, 0.30);
                let dx = (hand.x - g.x).max(0.25);
                let dy = hand.y - g.y;
                let dz = hand.z - g.z;
                let base_pitch = (dy.atan2(dx) / blade::MAX_WRIST_PITCH).clamp(-0.85, 0.85);
                let base_yaw = (dz.atan2(dx) / blade::MAX_WRIST_YAW).clamp(-0.85, 0.85);
                if t < 16 {
                    // Extend from upright Sabre en-garde and wind up outside (world -Z)
                    InputState::new(
                        FootworkCmd::Idle,
                        ArmCmd::Extend,
                        GuardLine::Quarte,
                        base_pitch,
                        (base_yaw - 0.50).clamp(-0.95, 0.95),
                    )
                } else {
                    // Whip inward directly across the outside of P2's hand/wrist
                    InputState::new(
                        FootworkCmd::Idle,
                        ArmCmd::Extend,
                        GuardLine::Quarte,
                        base_pitch,
                        (base_yaw + 0.35).clamp(-0.95, 0.95),
                    )
                }
            };

            // 1. Wrong guard orientation: P2 turns knuckle-bow AWAY into Quarte (shield faces inside
            //    world +Z, leaving the outside world -Z of P2's hand/wrist exposed) -> P1 cuts hand and scores!
            let mut exposed = MatchState::with_blade_segments(Weapon::Sabre, 915, segs);
            exposed.place_fencer(0, -1.02);
            exposed.place_fencer(1, 1.02);
            for t in 0..65 {
                let p1_in = aim_hand_cut(&exposed, t);
                // P2 points blade down-inside so only the finger-guard orientation decides the hand cut
                let p2_exposed = InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Quarte,
                    -0.45,
                    -0.60,
                );
                exposed.step(p1_in, p2_exposed);
            }
            assert_eq!(
                exposed.scores, [1, 0],
                "Sabre N={segs}: when P2 turns the finger guard away (Quarte), outside cut to hand/arm must score (phase={:?})",
                exposed.phase
            );

            // 2. Correct guard orientation: P2 orients knuckle-bow into Sixte (shield faces outside
            //    world -Z directly into P1's incoming outside-in hand cut) -> finger guard stops it!
            let mut guarded = MatchState::with_blade_segments(Weapon::Sabre, 915, segs);
            guarded.place_fencer(0, -1.02);
            guarded.place_fencer(1, 1.02);
            let mut finger_guard_blocked = false;
            let mut p2_got_parry = false;
            for t in 0..65 {
                let p1_in = aim_hand_cut(&guarded, t);
                let p2_guarded = InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Sixte,
                    -0.45,
                    -0.60,
                );
                guarded.step(p1_in, p2_guarded);
                if let Some(ev) = guarded.tick_event {
                    if ev.kind == EventKind::GuardBlock {
                        finger_guard_blocked = true;
                    }
                }
                if guarded.foil_row.owner == RowOwner::P2
                    && guarded.foil_row.reason == RowReason::ParryRiposte
                {
                    p2_got_parry = true;
                }
            }
            assert!(
                finger_guard_blocked,
                "Sabre N={segs}: properly oriented Sixte finger guard must register GuardBlock on hand cut"
            );
            assert_eq!(
                guarded.scores[0], 0,
                "Sabre N={segs}: properly oriented Sabre finger guard must stop the cut to the hand"
            );
            assert!(
                p2_got_parry,
                "Sabre N={segs}: Sabre finger-guard block must grant P2 ParryRiposte priority"
            );
        }
    }

    #[test]
    fn sabre_finger_guard_follows_blade_orientation_not_forearm() {
        let wrist = Vec3::new(0.0, 1.30, 0.10);
        for bdir in [
            Vec3::new(0.25, 0.96, 0.0).normalize_or(Vec3::Y), // upright Sabre en-garde
            Vec3::new(1.0, 0.0, 0.0),                         // horizontal Point-in-Line
            Vec3::new(0.75, -0.55, 0.35).normalize_or(Vec3::X), // diagonal cut
        ] {
            let (ga, gb) = collision::sabre_finger_guard_segment(1.0, wrist, bdir, GuardLine::Sixte);
            let guard_axis = (ga - gb).normalize_or(Vec3::X);
            assert!(
                guard_axis.dot(bdir) > 0.999,
                "Sabre finger guard must stay parallel to blade_dir (dot={:.4})",
                guard_axis.dot(bdir)
            );
            let mid_offset = (ga + gb).scale(0.5) - wrist;
            let perp = mid_offset - bdir.scale(mid_offset.dot(bdir));
            assert!(
                (perp.length() - 0.056).abs() < 1e-4,
                "Sabre finger guard offset must be strictly orthogonal to blade_dir"
            );
        }
    }

    #[test]
    fn sabre_anisotropic_blade_bends_sideways_more_than_up_and_down() {
        let params = BladeParams::default();
        let wrist = Vec3::new(0.0, 1.25, 0.0);
        let run_impulse = |imp: Vec3| -> f64 {
            let mut b = BladeState::new(1.0, wrist, 0.0);
            b.apply_contact_impulse(1.0, 3, 0.85, imp);
            let mut max_def = 0.0f64;
            for _ in 0..80 {
                b.step_substep_for_weapon(1.0, wrist, 0.0, 0.0, &params, SUBSTEP_DT, true);
                let pitch_bend: f64 = b.bend_pitch[..b.segments].iter().map(|v| v.abs()).sum();
                let yaw_bend: f64 = b.bend_yaw[..b.segments].iter().map(|v| v.abs()).sum();
                max_def = max_def.max(pitch_bend.max(yaw_bend));
            }
            max_def
        };

        let side_bend = run_impulse(Vec3::new(0.0, 0.0, 0.45));
        let up_bend = run_impulse(Vec3::new(0.0, 0.45, 0.0));
        let down_bend = run_impulse(Vec3::new(0.0, -0.45, 0.0));

        assert!(
            side_bend > up_bend * 1.20 && side_bend > down_bend * 1.20,
            "Sabre blade must bend sideways significantly more than up or down (side={side_bend:.4}, up={up_bend:.4}, down={down_bend:.4})"
        );
    }

    #[test]
    fn per_weapon_tunable_wrist_rom_sabre_exceeds_foil_exceeds_epee() {
        let sabre_bp = BladeParams::for_weapon(Weapon::Sabre);
        let foil_bp = BladeParams::for_weapon(Weapon::Foil);
        let epee_bp = BladeParams::for_weapon(Weapon::Epee);

        assert!(sabre_bp.max_wrist_pitch_up > foil_bp.max_wrist_pitch_up);
        assert!(foil_bp.max_wrist_pitch_up > epee_bp.max_wrist_pitch_up);
        assert!(sabre_bp.max_wrist_pitch_down > foil_bp.max_wrist_pitch_down);
        assert!(foil_bp.max_wrist_pitch_down > epee_bp.max_wrist_pitch_down);
        assert!(sabre_bp.max_wrist_yaw > foil_bp.max_wrist_yaw);
        assert!(foil_bp.max_wrist_yaw > epee_bp.max_wrist_yaw);

        // Extended full upward pitch and full lateral yaw: Sabre > Foil > Epee
        let measure_extended = |weapon: Weapon, pitch: f64, yaw: f64| -> (f64, f64) {
            let mut m = MatchState::with_blade_segments(weapon, 9911, 10);
            let inp = InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, pitch, yaw);
            for _ in 0..45 {
                m.step(inp, InputState::default());
            }
            (m.fencers[0].blade.root_pitch, m.fencers[0].blade.root_yaw)
        };

        let (sabre_up, _) = measure_extended(Weapon::Sabre, 1.0, 0.0);
        let (foil_up, _) = measure_extended(Weapon::Foil, 1.0, 0.0);
        let (epee_up, _) = measure_extended(Weapon::Epee, 1.0, 0.0);
        assert!(
            sabre_up > 1.30 && sabre_up > foil_up + 0.30 && foil_up > epee_up + 0.10,
            "Extended upward pitch must satisfy Sabre ({sabre_up:.3}) > Foil ({foil_up:.3}) > Epee ({epee_up:.3})"
        );

        let (_, sabre_yaw) = measure_extended(Weapon::Sabre, 0.0, 1.0);
        let (_, foil_yaw) = measure_extended(Weapon::Foil, 0.0, 1.0);
        let (_, epee_yaw) = measure_extended(Weapon::Epee, 0.0, 1.0);
        assert!(
            sabre_yaw > 1.15 && sabre_yaw > foil_yaw + 0.20 && foil_yaw > epee_yaw + 0.10,
            "Lateral yaw must satisfy Sabre ({sabre_yaw:.3}) > Foil ({foil_yaw:.3}) > Epee ({epee_yaw:.3})"
        );

        // Custom tunable ROM cap is respected
        let mut custom = MatchState::with_blade_segments(Weapon::Sabre, 9912, 10);
        custom.blade_params.max_wrist_pitch_up = 0.50;
        custom.blade_params.max_wrist_yaw = 0.50;
        for _ in 0..45 {
            custom.step(
                InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, 1.0, 1.0),
                InputState::default(),
            );
        }
        assert!(
            custom.fencers[0].blade.root_pitch <= 0.505 && custom.fencers[0].blade.root_yaw <= 0.505,
            "Custom ROM clamp must cap root_pitch ({:.3}) and root_yaw ({:.3}) at 0.50 rad",
            custom.fencers[0].blade.root_pitch,
            custom.fencers[0].blade.root_yaw
        );

        // set_weapon automatically updates canonical ROM
        let mut switched = MatchState::new(Weapon::Epee, 9913);
        assert_eq!(switched.blade_params.max_wrist_yaw, epee_bp.max_wrist_yaw);
        switched.set_weapon(Weapon::Sabre);
        assert_eq!(switched.blade_params.max_wrist_yaw, sabre_bp.max_wrist_yaw);
        assert_eq!(switched.blade_params.max_wrist_pitch_up, sabre_bp.max_wrist_pitch_up);

        // Smooth monotonic Sabre neutral Quarte pitch sweep (no abrupt cliff)
        let mut prev_pitch = f64::INFINITY;
        for &cmd in &[0.0, -0.25, -0.50, -0.75, -1.0] {
            let mut m = MatchState::with_blade_segments(Weapon::Sabre, 9914, 10);
            for _ in 0..15 {
                m.step(
                    InputState::new(FootworkCmd::Idle, ArmCmd::Neutral, GuardLine::Quarte, cmd, 0.0),
                    InputState::default(),
                );
            }
            let cur = m.fencers[0].wrist_pitch;
            assert!(
                cur < prev_pitch - 0.15,
                "Sabre neutral Quarte wrist_pitch must decrease smoothly: cmd={cmd:.2} cur={cur:.3} prev={prev_pitch:.3}"
            );
            prev_pitch = cur;
        }
    }

    fn assert_point_weapon_tip_blocked_by_bell_guard(weapon: Weapon) {
        let mut m = MatchState::with_blade_segments(weapon, 9920 + weapon as u64, 8);
        let guard_r = if weapon == Weapon::Epee {
            blade::EPEE_GUARD_RIM_RADIUS
        } else {
            blade::GUARD_RADIUS
        };

        // Position P1 (Quarte) and P2 (Sixte) on the same lateral line at en-garde measure so P1's
        // extended advance drives dead-center into P2's bell guard cup. P2 angles their blade outward
        // (+0.55 yaw) so P1's tip hits P2's bell guard head-on rather than engaging P2's blade first.
        m.place_fencer(0, -1.18);
        m.place_fencer(1, 1.18);

        let p2_guard_in = InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, 0.0, 0.65);
        for _ in 0..15 {
            m.step(
                InputState::new(FootworkCmd::Idle, ArmCmd::Neutral, GuardLine::Quarte, 0.0, 0.0),
                p2_guard_in,
            );
        }

        let mut guard_blocks = 0u32;
        let mut max_penetration_past_guard = f64::NEG_INFINITY;

        // Drive P1 straight into P2's bell guard via full arm extension + forward advance,
        // closed-loop steering P1's tip directly onto P2's bell guard center.
        let mut aim_pitch = 0.0f64;
        let mut aim_yaw = 0.0f64;
        for tick in 0..60 {
            let p1_foot = if tick < 22 {
                FootworkCmd::Advance
            } else {
                FootworkCmd::Idle
            };
            let p1_tip = m.fencers[0].blade.tip();
            let p2_guard = m.fencers[1].blade.nodes[0];
            let err = p2_guard - p1_tip;
            aim_pitch = (aim_pitch + err.y * 1.4).clamp(-1.0, 1.0);
            aim_yaw = (aim_yaw + err.z * 1.4).clamp(-1.0, 1.0);

            let p1_in = InputState::new(p1_foot, ArmCmd::Extend, GuardLine::Quarte, aim_pitch, aim_yaw);
            m.step(p1_in, p2_guard_in);
            if let Some(ev) = m.tick_event {
                if ev.kind == EventKind::GuardBlock {
                    guard_blocks += 1;
                }
            }

            // Verify P1's blade tip never passes behind P2's bell guard cup when radially aligned with the guard
            let tip = m.fencers[0].blade.tip();
            let g_back = m.fencers[1].blade.nodes[0];
            let radial = ((tip.y - g_back.y).powi(2) + (tip.z - g_back.z).powi(2)).sqrt();
            if radial < guard_r * 0.90 {
                max_penetration_past_guard = max_penetration_past_guard.max(tip.x - g_back.x);
            }

            assert_eq!(
                m.scores,
                [0, 0],
                "{weapon:?}: hitting the opponent's bell guard must never score a touch (tick={tick})"
            );
            assert_eq!(
                m.phase,
                MatchPhase::Fence,
                "{weapon:?}: hitting the opponent's bell guard must never halt the bout or trigger off-target (tick={tick}, radial={radial:.4}, guard_blocks={guard_blocks})"
            );
        }

        assert!(
            guard_blocks > 0,
            "{weapon:?}: straight thrust into opponent's bell guard must register GuardBlock events"
        );
        assert!(
            max_penetration_past_guard <= 0.015,
            "{weapon:?}: tip must not pass through the bell guard into the hand (max tip.x - guard.x = {max_penetration_past_guard:.4} m)"
        );
    }

    #[test]
    fn epee_tip_cannot_penetrate_bell_guard_or_score_on_guard() {
        assert_point_weapon_tip_blocked_by_bell_guard(Weapon::Epee);
    }

    #[test]
    fn foil_tip_cannot_penetrate_bell_guard_or_score_on_guard() {
        assert_point_weapon_tip_blocked_by_bell_guard(Weapon::Foil);
    }

    #[test]
    fn foil_off_target_en_garde_centers_at_touch_and_clamps_feet_on_piste() {
        let idle = InputState::default();

        // 1. Off-target in Foil away from center (+2.8 m): resumes en garde centered at +2.8 m.
        let mut m = MatchState::new(Weapon::Foil, 101);
        m.place_fencer(0, 2.0);
        m.place_fencer(1, 3.6);
        m.off_target_lights = [true, false];
        m.phase = MatchPhase::TouchScored {
            remaining_ticks: 1,
            p1_scored: false,
            p2_scored: false,
        };
        m.step(idle, idle);
        assert_eq!(m.phase, MatchPhase::Fence);
        let mid_after = 0.5 * (m.fencers[0].root_x + m.fencers[1].root_x);
        let sep_after = (m.fencers[1].root_x - m.fencers[0].root_x).abs();
        assert!(
            (mid_after - 2.8).abs() < 1e-6,
            "Foil off-target must resume en garde centered where the touch occurred (got mid={mid_after:.4})"
        );
        assert!(
            sep_after >= 3.49,
            "FIE t.22.5: Foil off-target resume distance must prevent extended Point-in-Line tip contact (got sep={sep_after:.4} m)"
        );
        for f in &m.fencers {
            assert!(f.front_foot_x.abs() <= fencer::PISTE_HALF_LENGTH);
            assert!(f.rear_foot_x.abs() <= fencer::PISTE_HALF_LENGTH);
        }

        // 2. Off-target near right end-line (+6.0 m): clamped so P2's rear foot stays strictly on piste.
        m.place_fencer(0, 5.4);
        m.place_fencer(1, 6.6);
        m.off_target_lights = [false, true];
        m.phase = MatchPhase::TouchScored {
            remaining_ticks: 1,
            p1_scored: false,
            p2_scored: false,
        };
        m.step(idle, idle);
        assert_eq!(m.phase, MatchPhase::Fence);
        assert!(
            0.5 * (m.fencers[0].root_x + m.fencers[1].root_x) > 4.0,
            "clamped off-target restart should stay near the right end of the piste"
        );
        for f in &m.fencers {
            assert!(
                f.front_foot_x.abs() <= fencer::PISTE_HALF_LENGTH,
                "front_foot_x={} must be inside piste",
                f.front_foot_x
            );
            assert!(
                f.rear_foot_x.abs() <= fencer::PISTE_HALF_LENGTH,
                "rear_foot_x={} must be inside piste",
                f.rear_foot_x
            );
        }

        // 3. Off-target near left end-line (-6.0 m): clamped so P1's rear foot stays strictly on piste.
        m.place_fencer(0, -6.6);
        m.place_fencer(1, -5.4);
        m.off_target_lights = [true, false];
        m.phase = MatchPhase::TouchScored {
            remaining_ticks: 1,
            p1_scored: false,
            p2_scored: false,
        };
        m.step(idle, idle);
        assert_eq!(m.phase, MatchPhase::Fence);
        assert!(
            0.5 * (m.fencers[0].root_x + m.fencers[1].root_x) < -4.0,
            "clamped off-target restart should stay near the left end of the piste"
        );
        for f in &m.fencers {
            assert!(f.front_foot_x.abs() <= fencer::PISTE_HALF_LENGTH);
            assert!(f.rear_foot_x.abs() <= fencer::PISTE_HALF_LENGTH);
        }

        // 4. Valid Foil scoring touch still resets to regulation center en-garde lines (±2.0 m).
        m.place_fencer(0, 2.0);
        m.place_fencer(1, 3.6);
        m.scoring_lights = [true, false];
        m.off_target_lights = [false, false];
        m.phase = MatchPhase::TouchScored {
            remaining_ticks: 1,
            p1_scored: true,
            p2_scored: false,
        };
        m.step(idle, idle);
        let exp_p1 = fencer::en_garde_center_root_x(1.0, fencer::DEFAULT_FENCER_HEIGHT_M, StanceDepth::Standard);
        let exp_p2 = fencer::en_garde_center_root_x(-1.0, fencer::DEFAULT_FENCER_HEIGHT_M, StanceDepth::Standard);
        assert!((m.fencers[0].root_x - exp_p1).abs() < 1e-6);
        assert!((m.fencers[1].root_x - exp_p2).abs() < 1e-6);
    }

    #[test]
    fn biological_wrist_cone_clamps_real_world_blade_direction_all_weapons() {
        for weapon in [Weapon::Epee, Weapon::Foil, Weapon::Sabre] {
            let max_up_cone = match weapon {
                Weapon::Sabre => 1.455,
                Weapon::Foil => 1.155,
                Weapon::Epee => 1.125,
            };
            let max_down_cone = 1.185;
            for (p_in, y_in) in [(1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)] {
                let mut m = MatchState::with_blade_segments(weapon, 777, 10);
                let inp = InputState::new(
                    FootworkCmd::Idle,
                    ArmCmd::Extend,
                    GuardLine::Sixte,
                    p_in,
                    y_in,
                );
                for _ in 0..45 {
                    m.step(inp, InputState::default());
                }
                let b = &m.fencers[0].blade;
                let cos_theta = (b.root_pitch.cos() * b.root_yaw.cos()).clamp(-1.0, 1.0);
                let theta = cos_theta.acos();
                let limit = if b.root_pitch >= 0.0 {
                    max_up_cone
                } else {
                    max_down_cone
                };
                assert!(
                    theta <= limit + 1e-3,
                    "{weapon:?} diagonal ({p_in}, {y_in}) exceeded biological 3D cone: theta={theta:.3} > {limit:.3} (pitch={:.3}, yaw={:.3})",
                    b.root_pitch,
                    b.root_yaw
                );
            }
        }
    }

    #[test]
    fn blade_resting_arc_curves_downward_for_point_weapons_and_laterally_for_sabre() {
        let expected_rad = (8.0 * 0.01) / blade::FIE_BLADE_ARC_REF_LEN; // ~0.07273 rad (1 cm on 110 cm blade)
        for weapon in [Weapon::Epee, Weapon::Foil] {
            let mut m = MatchState::with_blade_segments(weapon, 505, 10);
            m.blade_params.rest_arc_cm = 1.0;
            for _ in 0..40 {
                m.step(InputState::default(), InputState::default());
            }
            let b = &m.fencers[0].blade;
            let sum_p: f64 = b.bend_pitch[..b.segments].iter().sum();
            let sum_y: f64 = b.bend_yaw[..b.segments].iter().sum();
            assert!(
                (sum_p + expected_rad).abs() < 0.005 && sum_y.abs() < 0.005,
                "{weapon:?}: 1 cm resting arc must curve downward by -{expected_rad:.4} rad (got pitch={sum_p:.4}, yaw={sum_y:.4})"
            );
        }

        // Sabre supports both left (-1.0 cm) and right (+1.0 cm) lateral resting arc
        for sign in [-1.0_f64, 1.0_f64] {
            let mut m = MatchState::with_blade_segments(Weapon::Sabre, 506, 10);
            m.blade_params.rest_arc_cm = sign * 1.0;
            for _ in 0..40 {
                m.step(InputState::default(), InputState::default());
            }
            let b = &m.fencers[0].blade;
            let sum_p: f64 = b.bend_pitch[..b.segments].iter().sum();
            let sum_y: f64 = b.bend_yaw[..b.segments].iter().sum();
            assert!(
                (sum_y - sign * expected_rad).abs() < 0.005 && sum_p.abs() < 0.005,
                "Sabre sign={sign}: 1 cm resting arc must curve laterally by {:.4} rad (got pitch={sum_p:.4}, yaw={sum_y:.4})",
                sign * expected_rad
            );
        }
    }

    #[test]
    fn handedness_z_reflection_symmetry_and_opposite_handed_matchup() {
        // 1. Mutual Z-reflection symmetry: Left-vs-Left must be identical to Right-vs-Right
        //    (same scores, same X/Y, exact negated Z, identical ego-centric observations).
        for weapon in [Weapon::Epee, Weapon::Foil, Weapon::Sabre] {
            let mut rr = MatchState::with_blade_segments(weapon, 4242, 10);
            let mut ll = MatchState::with_blade_segments(weapon, 4242, 10);
            ll.set_handedness(0, true);
            ll.set_handedness(1, true);

            let mut obs_rr = [0.0_f32; obs::OBS_DIM];
            let mut obs_ll = [0.0_f32; obs::OBS_DIM];

            for t in 0..180 {
                let p1 = InputState::new(
                    if t % 30 < 12 {
                        FootworkCmd::Advance
                    } else if t % 30 < 18 {
                        FootworkCmd::Lunge
                    } else {
                        FootworkCmd::Recover
                    },
                    if t % 20 < 10 {
                        ArmCmd::Extend
                    } else {
                        ArmCmd::Neutral
                    },
                    if (t / 25) % 2 == 0 {
                        GuardLine::Quarte
                    } else {
                        GuardLine::Sixte
                    },
                    0.25 * ((t as f64) * 0.1).sin(),
                    0.35 * ((t as f64) * 0.13).cos(),
                );
                let p2 = InputState::new(
                    if t % 40 < 15 {
                        FootworkCmd::Advance
                    } else {
                        FootworkCmd::Retreat
                    },
                    ArmCmd::Neutral,
                    GuardLine::Sixte,
                    -0.15,
                    0.20,
                );
                rr.step(p1, p2);
                ll.step(p1, p2);

                assert_eq!(rr.scores, ll.scores, "{weapon:?} tick {t}: L-vs-L scores must match R-vs-R");
                assert_eq!(rr.phase, ll.phase, "{weapon:?} tick {t}: L-vs-L phase must match R-vs-R");

                for i in 0..2 {
                    let tip_r = rr.fencers[i].blade.tip();
                    let tip_l = ll.fencers[i].blade.tip();
                    assert!(
                        (tip_r.x - tip_l.x).abs() < 1e-9,
                        "{weapon:?} tick {t} fencer {i}: tip_r={tip_r:?} vs tip_l={tip_l:?}"
                    );
                    assert!((tip_r.y - tip_l.y).abs() < 1e-9);
                    assert!((tip_r.z + tip_l.z).abs() < 1e-9, "{weapon:?} tick {t}: Z must negate exactly");

                    obs::write_ego_observation(&rr, i, &mut obs_rr);
                    obs::write_ego_observation(&ll, i, &mut obs_ll);
                    for k in 0..obs::OBS_DIM {
                        assert!(
                            (obs_rr[k] - obs_ll[k]).abs() < 1e-5,
                            "{weapon:?} tick {t} fencer {i} obs[{k}] mismatch: R-R={} vs L-L={}",
                            obs_rr[k],
                            obs_ll[k]
                        );
                    }
                    assert_eq!(obs_rr[51], 1.0);
                    assert_eq!(obs_ll[51], 1.0);
                }
            }
        }

        // 2. Opposite-handed matchup (P1 Right vs P2 Left): both sword shoulders sit on the SAME Z side (+Z)
        //    and obs[51] reports -1.0 (different-handed).
        let mut rl = MatchState::with_blade_segments(Weapon::Epee, 4243, 10);
        rl.set_handedness(1, true);
        assert!(rl.fencers[0].pose.sword_shoulder.z > 0.0);
        assert!(rl.fencers[1].pose.sword_shoulder.z > 0.0);
        let mut obs0 = [0.0_f32; obs::OBS_DIM];
        let mut obs1 = [0.0_f32; obs::OBS_DIM];
        obs::write_ego_observation(&rl, 0, &mut obs0);
        obs::write_ego_observation(&rl, 1, &mut obs1);
        assert_eq!(obs0[51], -1.0);
        assert_eq!(obs1[51], -1.0);
    }

    #[test]
    fn stance_depth_cooldown_mid_step_lock_and_leg_stamina_mechanics() {
        let idle_std = InputState::default();

        // 1. Mid-step stance change is blocked; 1-second cooldown prevents stance jitter.
        let mut m = MatchState::new(Weapon::Epee, 901);
        let step_deep = InputState::new(
            FootworkCmd::Advance,
            ArmCmd::Neutral,
            GuardLine::Sixte,
            0.0,
            0.0,
        )
        .with_stance(StanceDepth::Deep);
        // Tick 0: starts from EnGarde -> enters Deep and starts Advance
        m.step(step_deep, idle_std);
        assert_eq!(m.fencers[0].stance, StanceDepth::Deep);
        assert!(m.fencers[0].stance_cooldown > 0.9);
        // Immediate attempt to switch to High while mid-step & on cooldown must be ignored
        let step_high = InputState::new(
            FootworkCmd::Advance,
            ArmCmd::Neutral,
            GuardLine::Sixte,
            0.0,
            0.0,
        )
        .with_stance(StanceDepth::High);
        m.step(step_high, idle_std);
        assert_eq!(m.fencers[0].stance, StanceDepth::Deep);

        // Even after returning to EnGarde, reversing direction (Deep -> High) during the 1s cooldown is blocked
        for _ in 0..20 {
            m.step(idle_std.with_stance(StanceDepth::High), idle_std);
        }
        assert_eq!(m.fencers[0].stance, StanceDepth::Deep);
        // Continuing in the SAME downward direction (Deep -> Duck) within that 1s window IS allowed!
        m.step(idle_std.with_stance(StanceDepth::Duck), idle_std);
        assert_eq!(
            m.fencers[0].stance,
            StanceDepth::Duck,
            "Continuous same-direction stance transition (Standard -> Deep -> Duck) must be allowed within 1s"
        );
        // Reversing upward (Duck -> High) is still blocked until the original 1s cooldown expires
        m.step(idle_std.with_stance(StanceDepth::High), idle_std);
        assert_eq!(m.fencers[0].stance, StanceDepth::Duck);
        // After > 1.0s total (65+ ticks) in EnGarde, switching upward to High succeeds
        for _ in 0..45 {
            m.step(idle_std.with_stance(StanceDepth::High), idle_std);
        }
        assert_eq!(m.fencers[0].stance, StanceDepth::High);

        // 2. Deep burns stamina faster than High while moving, and recovers slower while still.
        let mut deep_m = MatchState::new(Weapon::Epee, 902);
        deep_m.fencers[0].set_pre_action_stance(StanceDepth::Deep);
        let mut high_m = MatchState::new(Weapon::Epee, 902);
        high_m.fencers[0].set_pre_action_stance(StanceDepth::High);
        assert!(deep_m.fencers[0].footwork_speed_mult() > high_m.fencers[0].footwork_speed_mult());
        assert!(deep_m.fencers[0].direction_delay_mult() < high_m.fencers[0].direction_delay_mult());
        assert!(deep_m.fencers[0].stance_balance_mult() > high_m.fencers[0].stance_balance_mult());

        let adv_deep = InputState::new(FootworkCmd::Advance, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0)
            .with_stance(StanceDepth::Deep);
        let adv_high = InputState::new(FootworkCmd::Advance, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0)
            .with_stance(StanceDepth::High);
        for _ in 0..90 {
            deep_m.step(adv_deep, idle_std);
            high_m.step(adv_high, idle_std);
        }
        let deep_after_move = deep_m.fencers[0].leg_stamina;
        let high_after_move = high_m.fencers[0].leg_stamina;
        assert!(
            deep_after_move < high_after_move - 0.04,
            "Deep squat must burn stamina faster while moving (deep={deep_after_move:.3}, high={high_after_move:.3})"
        );

        // Recover while standing still: High recovers faster than Deep
        deep_m.fencers[0].leg_stamina = 0.20;
        high_m.fencers[0].leg_stamina = 0.20;
        assert!(deep_m.fencers[0].stamina_torque_mult() < 0.85, "Low stamina (<35%) must reduce max wrist torque");
        for _ in 0..90 {
            deep_m.step(idle_std.with_stance(StanceDepth::Deep), idle_std);
            high_m.step(idle_std.with_stance(StanceDepth::High), idle_std);
        }
        assert!(
            high_m.fencers[0].leg_stamina > deep_m.fencers[0].leg_stamina + 0.04,
            "High stance must recover stamina faster while still"
        );

        // 3. Pre-action stance selection + legacy stamina resets (+10% when persistent_stamina=false)
        let mut foil = MatchState::new(Weapon::Foil, 903);
        foil.set_persistent_stamina(false);
        foil.fencers[0].leg_stamina = 0.20;
        foil.off_target_lights = [true, false];
        foil.phase = MatchPhase::TouchScored {
            remaining_ticks: 2,
            p1_scored: false,
            p2_scored: false,
        };
        // Choose Deep stance before referee restarts action
        foil.step(idle_std.with_stance(StanceDepth::Deep), idle_std.with_stance(StanceDepth::High));
        assert_eq!(foil.fencers[0].stance, StanceDepth::Deep);
        assert_eq!(foil.fencers[1].stance, StanceDepth::High);
        foil.step(idle_std.with_stance(StanceDepth::Deep), idle_std.with_stance(StanceDepth::High));
        assert_eq!(foil.phase, MatchPhase::Fence);
        assert_eq!(foil.fencers[0].stance, StanceDepth::Deep);
        assert_eq!(foil.fencers[1].stance, StanceDepth::High);
        assert!(
            (foil.fencers[0].leg_stamina - 0.30).abs() < 1e-6,
            "Foil off-target must recover 10% stamina (0.20 -> 0.30, got {:.3})",
            foil.fencers[0].leg_stamina
        );

        // Valid touch halt also recovers 10% stamina while preserving pre-action stance
        foil.fencers[0].leg_stamina = 0.15;
        foil.off_target_lights = [false, false];
        foil.scoring_lights = [true, false];
        foil.phase = MatchPhase::TouchScored {
            remaining_ticks: 1,
            p1_scored: true,
            p2_scored: false,
        };
        foil.step(idle_std.with_stance(StanceDepth::Deep), idle_std);
        assert!((foil.fencers[0].leg_stamina - 0.25).abs() < 1e-6);
        assert_eq!(foil.fencers[0].stance, StanceDepth::Deep);

        // 4. Observations expose my_stance, my_leg_stamina, opp_stance (and hide opp stamina)
        let mut obs0 = [0.0_f32; obs::OBS_DIM];
        obs::write_ego_observation(&foil, 0, &mut obs0);
        assert_eq!(obs0[52], 0.5); // P1 Deep
        assert!((obs0[53] - 0.25).abs() < 1e-5); // P1 25% stamina after +10% halt recovery
        assert_eq!(obs0[54], 0.0); // P2 Standard

        // 5. 4th tier (Duck): shrinks torso/head height, exceptional balance, slower than Deep,
        //    and burns stamina faster than Deep (quick parry-riposte crouch, not a movement stance).
        let mut duck_m = MatchState::new(Weapon::Epee, 904);
        let std_head_y = duck_m.fencers[0].pose.head_top.y;
        let std_chest_y = duck_m.fencers[0].pose.chest.y;
        duck_m.fencers[0].set_pre_action_stance(StanceDepth::Duck);
        let mut deep_cmp = MatchState::new(Weapon::Epee, 904);
        deep_cmp.fencers[0].set_pre_action_stance(StanceDepth::Deep);

        assert!(
            duck_m.fencers[0].pose.chest.y < deep_cmp.fencers[0].pose.chest.y - 0.08,
            "Duck must lower chest well below Deep (duck={:.3}, deep={:.3}, std={std_chest_y:.3})",
            duck_m.fencers[0].pose.chest.y,
            deep_cmp.fencers[0].pose.chest.y
        );
        assert!(
            duck_m.fencers[0].pose.head_top.y < std_head_y - 0.20,
            "Duck must shrink overall target height significantly"
        );
        assert!(duck_m.fencers[0].torso_lean > 0.40, "Duck must pitch torso forward");
        assert!(
            duck_m.fencers[0].stance_balance_mult() > deep_cmp.fencers[0].stance_balance_mult(),
            "Duck must offer stronger balance/blade control than Deep"
        );
        assert!(
            duck_m.fencers[0].footwork_speed_mult() < deep_cmp.fencers[0].footwork_speed_mult(),
            "Duck must NOT offer as fast movement as Deep"
        );

        let adv_duck = InputState::new(FootworkCmd::Advance, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0)
            .with_stance(StanceDepth::Duck);
        for _ in 0..60 {
            duck_m.step(adv_duck, idle_std);
            deep_cmp.step(adv_deep, idle_std);
        }
        assert!(
            duck_m.fencers[0].leg_stamina < deep_cmp.fencers[0].leg_stamina - 0.02,
            "Duck must burn stamina faster than Deep (duck={:.3}, deep={:.3})",
            duck_m.fencers[0].leg_stamina,
            deep_cmp.fencers[0].leg_stamina
        );
        obs::write_ego_observation(&duck_m, 0, &mut obs0);
        assert_eq!(obs0[52], 1.0); // P1 Duck
    }

    #[test]
    fn french_grip_epee_has_longer_reach_and_softer_bind_control() {
        // 1. Reach comparison: identical extended Épée fencers, P1 with French grip vs Pistol grip
        let mut pistol = MatchState::new(Weapon::Epee, 950);
        let mut french = MatchState::new(Weapon::Epee, 950);
        french.set_french_grip(0, true);

        let ext = InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, 0.0, 0.0);
        let idle = InputState::default();
        for _ in 0..20 {
            pistol.step(ext, idle);
            french.step(ext, idle);
        }
        let reach_diff = french.fencers[0].blade.tip().x - pistol.fencers[0].blade.tip().x;
        assert!(
            reach_diff > 0.045 && reach_diff < 0.070,
            "French grip Épée must have ~5.5 cm longer reach than Pistol grip (got {reach_diff:.4} m)"
        );

        // 2. Scoring distance test: position opponent just outside Pistol grip extended reach,
        //    so French grip scores while Pistol grip falls short.
        let p1_tip_pistol_x = pistol.fencers[0].blade.tip().x - pistol.fencers[0].root_x;
        let opp_x = -1.0 + p1_tip_pistol_x + 0.22; // ~2.5 cm past pistol reach on P2's front torso
        let mut score_pistol = MatchState::new(Weapon::Epee, 951);
        let mut score_french = MatchState::new(Weapon::Epee, 951);
        score_french.set_french_grip(0, true);
        score_pistol.place_fencer(0, -1.0);
        score_pistol.place_fencer(1, opp_x);
        score_french.place_fencer(0, -1.0);
        score_french.place_fencer(1, opp_x);
        let aim_torso = InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Quarte, -0.05, 0.0);
        let p2_retract = InputState::new(FootworkCmd::Idle, ArmCmd::Retract, GuardLine::Sixte, 0.0, 0.0);
        for _ in 0..25 {
            score_pistol.step(aim_torso, p2_retract);
            score_french.step(aim_torso, p2_retract);
        }
        assert_eq!(score_pistol.scores[0], 0, "Pistol grip should fall short at this distance");
        assert_eq!(score_french.scores[0], 1, "French grip extra reach should land the touch");

        // 3. Control / responsiveness comparison: rapid wrist flick settles slightly slower on French grip
        let mut ctrl_pistol = MatchState::new(Weapon::Epee, 952);
        let mut ctrl_french = MatchState::new(Weapon::Epee, 952);
        ctrl_french.set_french_grip(0, true);
        let snap_up = InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, 0.9, 0.0);
        for _ in 0..4 {
            ctrl_pistol.step(snap_up, idle);
            ctrl_french.step(snap_up, idle);
        }
        assert!(
            ctrl_french.fencers[0].blade.root_pitch < ctrl_pistol.fencers[0].blade.root_pitch,
            "French grip must have slightly softer wrist acceleration/control than Pistol grip"
        );
    }

    #[test]
    fn fie_minimum_coaxial_tip_force_distinguishes_foil_500g_and_epee_750g() {
        use crate::collision::{
            detect_tip_hit_with_force, FIE_EPEE_MIN_TIP_FORCE_N, FIE_FOIL_MIN_TIP_FORCE_N,
        };
        let dt = 1.0 / 480.0;
        let mut defender = FencerState::new(-1.0, 0.5);
        defender.solve_skeleton();
        let target_pt = defender.pose.pelvis.lerp(defender.pose.chest, 0.5);

        // Helper: build a blade whose tip moves straight into the defender's torso at `v_x` m/s
        // with `pen` meters of penetration into the torso capsule.
        let make_blade = |v_x: f64, pen: f64| -> BladeState {
            let mut b = BladeState::new(1.0, Vec3::ZERO, 0.0);
            let n = b.segments;
            let hit_x = target_pt.x - (0.145 + 0.014) + pen;
            let tip_curr = Vec3::new(hit_x, target_pt.y, target_pt.z);
            let tip_prev = Vec3::new(hit_x - v_x * dt, target_pt.y, target_pt.z);
            for i in 0..=n {
                let back = ((n - i) as f64) * b.seg_len();
                b.nodes[i] = Vec3::new(tip_curr.x - back, tip_curr.y, tip_curr.z);
                b.prev_nodes[i] = Vec3::new(tip_prev.x - back, tip_prev.y, tip_prev.z);
            }
            b.prev_wrist_vel = Vec3::new(v_x, 0.0, 0.0);
            b
        };

        // 1. Light tap (~3.1 N): fails both Foil (4.905 N) and Épée (7.358 N)
        let light = make_blade(0.30, 0.002);
        assert!(detect_tip_hit_with_force(dt, &light, &defender.pose, &defender.pose, FIE_FOIL_MIN_TIP_FORCE_N).is_none());
        assert!(detect_tip_hit_with_force(dt, &light, &defender.pose, &defender.pose, FIE_EPEE_MIN_TIP_FORCE_N).is_none());

        // 2. Medium thrust (~6.4 N): depresses Foil 500 g switch, NOT Épée 750 g switch!
        let medium = make_blade(0.62, 0.001);
        assert!(
            detect_tip_hit_with_force(dt, &medium, &defender.pose, &defender.pose, FIE_FOIL_MIN_TIP_FORCE_N).is_some(),
            "6.2 N coaxial thrust must depress 500 g Foil tip switch"
        );
        assert!(
            detect_tip_hit_with_force(dt, &medium, &defender.pose, &defender.pose, FIE_EPEE_MIN_TIP_FORCE_N).is_none(),
            "6.2 N coaxial thrust must NOT depress 750 g Épée tip switch"
        );

        // 3. Firm thrust (~9.5 N): depresses both Foil and Épée switches!
        let firm = make_blade(0.92, 0.002);
        assert!(detect_tip_hit_with_force(dt, &firm, &defender.pose, &defender.pose, FIE_FOIL_MIN_TIP_FORCE_N).is_some());
        assert!(detect_tip_hit_with_force(dt, &firm, &defender.pose, &defender.pose, FIE_EPEE_MIN_TIP_FORCE_N).is_some());
    }

    #[test]
    fn fencer_zero_sum_stats_enforce_budget_and_affect_physics() {
        // 1. Adversarial all-+1.0 input must project to exact zero-sum inside [-1, 1]
        let maxed = FencerStats::normalized([1.0; 6]);
        assert!(maxed.weighted_sum().abs() < 1e-9, "weighted sum must be 0, got {}", maxed.weighted_sum());
        for v in maxed.to_array() {
            assert!((-1.0 - 1e-9..=1.0 + 1e-9).contains(&v));
        }

        // 2. Speedster build (+speed, +dir_speed, -torque, -whip, -stamina) vs Tank/Endurance build
        let mut fast_m = MatchState::new(Weapon::Epee, 970);
        let mut tank_m = MatchState::new(Weapon::Epee, 970);
        let fast_s = fast_m.set_fencer_stats(0, [-0.8, -0.5, 1.0, 0.8, -0.6, -0.5]);
        let tank_s = tank_m.set_fencer_stats(0, [1.0, 0.5, -0.9, -0.6, 0.9, 0.8]);
        assert!(fast_s.weighted_sum().abs() < 1e-9);
        assert!(tank_s.weighted_sum().abs() < 1e-9);
        assert!(fast_m.fencers[0].footwork_speed_mult() > tank_m.fencers[0].footwork_speed_mult());
        assert!(fast_m.fencers[0].direction_delay_mult() < tank_m.fencers[0].direction_delay_mult());
        assert!(tank_s.max_blade_torque_mult() > fast_s.max_blade_torque_mult());
        assert!(tank_s.stamina_burn_mult() < fast_s.stamina_burn_mult());
        assert!(tank_s.stamina_regen_mult() > fast_s.stamina_regen_mult());

        // 3. Stamina burn & regen difference in live simulation (60 ticks = 1.0 s before speedster crosses 4m gap)
        let adv = InputState::new(FootworkCmd::Advance, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0);
        let idle = InputState::default();
        for _ in 0..60 {
            fast_m.step(adv, idle);
            tank_m.step(adv, idle);
        }
        assert!(
            fast_m.fencers[0].leg_stamina < tank_m.fencers[0].leg_stamina - 0.003,
            "Lower stamina efficiency must burn more stamina during footwork"
        );
        // Reset to en-garde center at 0.40 stamina so neither hits the 1.0 ceiling or grazes P2 during the regen check
        fast_m.reset_en_garde_center();
        tank_m.reset_en_garde_center();
        fast_m.fencers[0].leg_stamina = 0.40;
        tank_m.fencers[0].leg_stamina = 0.40;
        for _ in 0..180 {
            fast_m.step(idle, idle);
            tank_m.step(idle, idle);
        }
        assert!(
            tank_m.fencers[0].leg_stamina > fast_m.fencers[0].leg_stamina + 0.015,
            "Higher regen stat must recover stamina faster (tank={:.4} scores={:?}, fast={:.4} scores={:?})",
            tank_m.fencers[0].leg_stamina,
            tank_m.scores,
            fast_m.fencers[0].leg_stamina,
            fast_m.scores
        );
    }

    #[test]
    fn v6_height_biomechanics_allometric_scaling_and_constant_weapons() {
        let mut std_m = MatchState::new(Weapon::Epee, 601);
        let mut short_m = MatchState::new(Weapon::Epee, 601);
        let mut tall_m = MatchState::new(Weapon::Epee, 601);

        // 1. Default height is 1.80 m and produces identical hash when set explicitly to 1.80 m
        assert!((std_m.fencers[0].height_m - DEFAULT_FENCER_HEIGHT_M).abs() < 1e-12);
        let h_before = std_m.state_hash();
        std_m.set_fencer_height(0, 1.80);
        assert_eq!(h_before, std_m.state_hash());

        // Set Compact (1.66 m, s = 0.9222) and Tall (1.96 m, s = 1.0889)
        assert!((short_m.set_fencer_height(0, 1.66) - 1.66).abs() < 1e-9);
        assert!((tall_m.set_fencer_height(0, 1.96) - 1.96).abs() < 1e-9);

        // 2. Observations expose normalized heights at obs[67..69]
        let mut obs_s = [0.0_f32; OBS_DIM];
        let mut obs_t = [0.0_f32; OBS_DIM];
        write_ego_observation(&short_m, 0, &mut obs_s);
        write_ego_observation(&tall_m, 0, &mut obs_t);
        assert!((obs_s[67] - ((1.66 - 1.80) / 0.20) as f32).abs() < 1e-4);
        assert!(obs_s[68].abs() < 1e-4);
        assert!((obs_t[67] - ((1.96 - 1.80) / 0.20) as f32).abs() < 1e-4);

        // 3. Limb scale s^1.00 while FIE blade length stays strictly constant
        let s_short = 1.66 / 1.80;
        let s_tall = 1.96 / 1.80;
        let torso_std = (std_m.fencers[0].pose.chest - std_m.fencers[0].pose.pelvis).length();
        let torso_short = (short_m.fencers[0].pose.chest - short_m.fencers[0].pose.pelvis).length();
        let torso_tall = (tall_m.fencers[0].pose.chest - tall_m.fencers[0].pose.pelvis).length();
        assert!((torso_short / torso_std - s_short).abs() < 1e-3);
        assert!((torso_tall / torso_std - s_tall).abs() < 1e-3);

        let blade_len = |m: &MatchState| {
            let b = &m.fencers[0].blade;
            (b.tip() - b.nodes[0]).length()
        };
        assert!((blade_len(&short_m) - blade_len(&std_m)).abs() < 1e-3);
        assert!((blade_len(&tall_m) - blade_len(&std_m)).abs() < 1e-3);

        // 4. Hitbox surface area scales as exact s^2.00
        let capsule_area = |m: &MatchState| -> f64 {
            let caps = fencer_body_capsules(&m.fencers[0].prev_pose, &m.fencers[0].pose);
            caps.iter()
                .map(|c| {
                    let l = (c.curr_b - c.curr_a).length();
                    2.0 * core::f64::consts::PI * c.radius * l
                        + 4.0 * core::f64::consts::PI * c.radius * c.radius
                })
                .sum()
        };
        let area_std = capsule_area(&std_m);
        let area_short = capsule_area(&short_m);
        let area_tall = capsule_area(&tall_m);
        assert!((area_short / area_std - s_short * s_short).abs() < 0.015);
        assert!((area_tall / area_std - s_tall * s_tall).abs() < 0.015);

        // 5. Direction-change delay scales as s^+1.10 (compact quicker, tall slower) & pow_det matches powf
        for &b in &[0.85_f64, s_short, 1.0, s_tall, 1.15] {
            for &e in &[-1.10_f64, -0.45, 0.35, 0.75, 1.10] {
                assert!((crate::math::pow_det(b, e) - b.powf(e)).abs() < 1e-13);
            }
        }
        assert!(
            (short_m.fencers[0].direction_delay_mult() / std_m.fencers[0].direction_delay_mult()
                - s_short.powf(1.10))
            .abs()
                < 1e-6
        );
        assert!(
            (tall_m.fencers[0].direction_delay_mult() / std_m.fencers[0].direction_delay_mult()
                - s_tall.powf(1.10))
            .abs()
                < 1e-6
        );

        // 6. Stamina burn (s^+0.75) & regen (s^-0.45): compact burns less and recovers faster
        let adv = InputState::new(FootworkCmd::Advance, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0);
        let idle = InputState::default();
        for _ in 0..90 {
            short_m.step(adv, idle);
            tall_m.step(adv, idle);
        }
        assert!(
            short_m.fencers[0].leg_stamina > tall_m.fencers[0].leg_stamina + 0.002,
            "Compact fencer must burn less stamina than tall fencer"
        );
        short_m.reset_en_garde_center();
        tall_m.reset_en_garde_center();
        short_m.fencers[0].leg_stamina = 0.50;
        tall_m.fencers[0].leg_stamina = 0.50;
        for _ in 0..120 {
            short_m.step(idle, idle);
            tall_m.step(idle, idle);
        }
        assert!(
            short_m.fencers[0].leg_stamina > tall_m.fencers[0].leg_stamina + 0.002,
            "Compact fencer must regenerate stamina faster than tall fencer"
        );

        // 7. Balance stability (s^-0.90): under identical wild swinging, compact stays stabler than tall
        short_m.reset_en_garde_center();
        tall_m.reset_en_garde_center();
        for t in 0..45 {
            let yaw = if (t / 4) % 2 == 0 { 1.0 } else { -1.0 };
            let swing = InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, 0.0, yaw);
            short_m.step(swing, idle);
            tall_m.step(swing, idle);
        }
        assert!(
            short_m.fencers[0].com_offset_ratio < tall_m.fencers[0].com_offset_ratio,
            "Compact fencer must have lower CoM instability than tall fencer under wild swings"
        );
    }

    #[test]
    fn v7_momentum_two_gear_stride_allometry_and_active_gather() {
        // 1. Allometric height calibration matches v7 spec table (1.66m vs 1.80m vs 1.94m)
        let mut short_m = MatchState::new(Weapon::Epee, 7001);
        let mut ref_m = MatchState::new(Weapon::Epee, 7001);
        let mut tall_m = MatchState::new(Weapon::Epee, 7001);
        short_m.set_fencer_height(0, 1.66);
        ref_m.set_fencer_height(0, 1.80);
        tall_m.set_fencer_height(0, 1.94);

        assert!(
            (short_m.fencers[0].momentum_accel_rate() - 1.071).abs() < 0.015,
            "1.66m accel rate ~1.07x, got {}",
            short_m.fencers[0].momentum_accel_rate()
        );
        assert!(
            (tall_m.fencers[0].momentum_accel_rate() - 0.938).abs() < 0.015,
            "1.94m accel rate ~0.94x, got {}",
            tall_m.fencers[0].momentum_accel_rate()
        );
        assert!(
            (short_m.fencers[0].momentum_max_speed_bonus() - 0.35).abs() < 0.01,
            "1.66m full gear bonus ~+35%, got {}",
            short_m.fencers[0].momentum_max_speed_bonus()
        );
        assert!(
            (ref_m.fencers[0].momentum_max_speed_bonus() - 0.40).abs() < 0.005,
            "1.80m full gear bonus +40%, got {}",
            ref_m.fencers[0].momentum_max_speed_bonus()
        );
        assert!(
            (tall_m.fencers[0].momentum_max_speed_bonus() - 0.448).abs() < 0.01,
            "1.94m full gear bonus ~+45%, got {}",
            tall_m.fencers[0].momentum_max_speed_bonus()
        );

        // 2. Two-gear stride coupling: short choppy taps cap around 0.50; long sweeping strides reach >0.85
        let mut choppy_m = MatchState::new(Weapon::Epee, 7002);
        let mut sweep_m = MatchState::new(Weapon::Epee, 7002);
        choppy_m.place_fencer(0, -5.0);
        choppy_m.place_fencer(1, 5.0);
        sweep_m.place_fencer(0, -5.0);
        sweep_m.place_fencer(1, 5.0);

        let adv = InputState::new(FootworkCmd::Advance, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0);
        let ret = InputState::new(FootworkCmd::Retreat, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0);
        let idle = InputState::default();

        // Choppy taps: 3 ticks Advance (50 ms) then Idle until EnGarde, repeated
        for _ in 0..90 {
            let cmd = match choppy_m.fencers[0].footwork {
                FootworkState::EnGarde => adv,
                FootworkState::StepReach { elapsed, .. } if elapsed < 0.05 => adv,
                _ => idle,
            };
            choppy_m.step(cmd, idle);
            sweep_m.step(adv, idle);
        }
        let choppy_mom = choppy_m.fencers[0].footwork_momentum;
        let sweep_mom = sweep_m.fencers[0].footwork_momentum;
        assert!(
            choppy_mom > 0.25 && choppy_mom <= 0.52,
            "Choppy taps must cap around 0.50 gear, got {choppy_mom:.3}"
        );
        assert!(
            sweep_mom > 0.80,
            "Held sweeping strides must build momentum toward 1.0, got {sweep_mom:.3}"
        );
        assert!(
            sweep_m.fencers[0].root_x > choppy_m.fencers[0].root_x + 0.4,
            "Sweeping strides must travel further than choppy taps"
        );

        // 3. Active gather/brake: a short choppy step after full march bleeds momentum down toward 0.50
        let pre_gather_mom = sweep_m.fencers[0].footwork_momentum;
        // Wait for current StepReach/StepClose to finish to EnGarde, then execute 2 short choppy gather steps
        for _ in 0..45 {
            let cmd = match sweep_m.fencers[0].footwork {
                FootworkState::EnGarde => adv,
                FootworkState::StepReach { elapsed, .. } if elapsed < 0.04 => adv,
                _ => idle,
            };
            sweep_m.step(cmd, idle);
        }
        assert!(
            sweep_m.fencers[0].footwork_momentum < pre_gather_mom - 0.12
                && sweep_m.fencers[0].footwork_momentum >= 0.45,
            "Short choppy gather steps must bleed excess momentum toward 0.50 (before={pre_gather_mom:.3}, after={:.3})",
            sweep_m.fencers[0].footwork_momentum
        );

        // 4. Reversal plant scales with momentum + includes braking slide
        let mut hi_m = MatchState::new(Weapon::Epee, 7003);
        let mut lo_m = MatchState::new(Weapon::Epee, 7003);
        hi_m.place_fencer(0, -5.0);
        hi_m.place_fencer(1, 5.0);
        lo_m.place_fencer(0, -5.0);
        lo_m.place_fencer(1, 5.0);
        for _ in 0..75 {
            hi_m.step(adv, idle);
        }
        lo_m.step(adv, idle);
        // Trigger reversal on both
        hi_m.step(ret, idle);
        lo_m.step(ret, idle);
        let hi_plant = match hi_m.fencers[0].footwork {
            FootworkState::Planting { remaining, .. } => remaining,
            other => panic!("Expected high-momentum reversal to enter Planting, got {other:?}"),
        };
        let lo_plant = match lo_m.fencers[0].footwork {
            FootworkState::Planting { remaining, .. } => remaining,
            other => panic!("Expected low-momentum reversal to enter Planting, got {other:?}"),
        };
        assert!(
            hi_plant > lo_plant * 1.8,
            "High-momentum reversal plant ({hi_plant:.4}s) must be much longer than low-momentum ({lo_plant:.4}s)"
        );

        // 5. Observations expose my_momentum (obs[69]) and opp_momentum (obs[70])
        let mut obs0 = [0.0_f32; OBS_DIM];
        let mut obs1 = [0.0_f32; OBS_DIM];
        write_ego_observation(&hi_m, 0, &mut obs0);
        write_ego_observation(&hi_m, 1, &mut obs1);
        assert!((obs0[69] as f64 - hi_m.fencers[0].footwork_momentum).abs() < 1e-5);
        assert!((obs1[70] as f64 - hi_m.fencers[0].footwork_momentum).abs() < 1e-5);

        // 6. Idle EnGarde decays momentum smoothly back toward 0.0
        for _ in 0..90 {
            sweep_m.step(idle, idle);
        }
        assert!(
            sweep_m.fencers[0].footwork_momentum.abs() < 0.05,
            "Idle EnGarde must decay momentum toward 0, got {:.4}",
            sweep_m.fencers[0].footwork_momentum
        );
    }

    #[test]
    fn v7_balestra_hop_lunge_and_reprise_chain() {
        let adv = InputState::new(FootworkCmd::Advance, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0);
        let lunge = InputState::new(FootworkCmd::Lunge, ArmCmd::Extend, GuardLine::Sixte, 0.0, 0.0);
        let idle = InputState::default();

        // 1. Balestra hop-lunge from forward StepReach: +10% reach, +12% speed, vertical hop
        let mut std_m = MatchState::new(Weapon::Epee, 7010);
        let mut bal_m = MatchState::new(Weapon::Epee, 7010);
        std_m.place_fencer(0, -5.0);
        std_m.place_fencer(1, 5.0);
        bal_m.place_fencer(0, -5.0);
        bal_m.place_fencer(1, 5.0);

        // Put bal_m into forward StepReach, then lunge both
        for _ in 0..3 {
            bal_m.step(adv, idle);
        }
        let bal_start_x = bal_m.fencers[0].root_x;
        let std_start_x = std_m.fencers[0].root_x;

        let mut saw_balestra_state = false;
        let mut saw_rear_hop = false;
        for _ in 0..20 {
            std_m.step(lunge, idle);
            bal_m.step(lunge, idle);
            if matches!(
                bal_m.fencers[0].footwork,
                FootworkState::LungeDrive { balestra: true, .. }
            ) {
                saw_balestra_state = true;
            }
            if bal_m.fencers[0].rear_foot_lift > 0.01 {
                saw_rear_hop = true;
            }
        }
        assert!(saw_balestra_state, "Lunge from forward StepReach must trigger Balestra Lunge");
        assert!(saw_rear_hop, "Balestra Lunge must lift rear foot during hop phase");
        let std_travel = std_m.fencers[0].root_x - std_start_x;
        let bal_travel = bal_m.fencers[0].root_x - bal_start_x;
        assert!(
            bal_travel > std_travel * 1.05,
            "Balestra lunge travel ({bal_travel:.3}m) must exceed standard lunge ({std_travel:.3}m)"
        );

        // 2. Reprise: fresh Lunge press during LungeHold pulls rear foot forward and chains 2nd lunge
        let mut rep_m = MatchState::new(Weapon::Epee, 7011);
        rep_m.place_fencer(0, -5.0);
        rep_m.place_fencer(1, 5.0);
        // Execute initial lunge until LungeHold
        for _ in 0..25 {
            rep_m.step(lunge, idle);
            if matches!(rep_m.fencers[0].footwork, FootworkState::LungeHold { .. }) {
                break;
            }
        }
        assert!(matches!(rep_m.fencers[0].footwork, FootworkState::LungeHold { .. }));
        let first_lunge_x = rep_m.fencers[0].root_x;

        // Release Lunge for 1 tick (or send Advance), then press Lunge again to trigger Reprise
        rep_m.step(adv, idle);
        rep_m.step(lunge, idle);
        assert!(
            matches!(
                rep_m.fencers[0].footwork,
                FootworkState::Recovering { reprise_forward: true, .. }
            ),
            "Fresh Lunge in LungeHold must enter forward reprise recovery, got {:?}",
            rep_m.fencers[0].footwork
        );

        let mut chained_second_lunge = false;
        for _ in 0..40 {
            rep_m.step(lunge, idle);
            if matches!(rep_m.fencers[0].footwork, FootworkState::LungeDrive { .. }) {
                chained_second_lunge = true;
            }
        }
        assert!(chained_second_lunge, "Forward reprise recovery must immediately chain into a 2nd LungeDrive");
        assert!(
            rep_m.fencers[0].root_x > first_lunge_x + 0.35,
            "Chained reprise must advance significantly past first lunge ({first_lunge_x:.3} -> {:.3})",
            rep_m.fencers[0].root_x
        );

        // 3. Legacy compatibility: momentum_enabled == false bypasses momentum, balestra, and reprise
        let mut legacy_m = MatchState::new(Weapon::Epee, 7012);
        legacy_m.set_momentum_enabled(false);
        legacy_m.place_fencer(0, -5.0);
        legacy_m.place_fencer(1, 5.0);
        for _ in 0..45 {
            legacy_m.step(adv, idle);
        }
        assert_eq!(legacy_m.fencers[0].footwork_momentum, 0.0);
        legacy_m.step(lunge, idle);
        assert!(
            matches!(
                legacy_m.fencers[0].footwork,
                FootworkState::LungeDrive { balestra: false, .. }
            ),
            "Legacy mode must not trigger balestra"
        );
    }

    #[test]
    fn infighting_sword_arm_bind_and_prime_quinte_retraction() {
        // 1. Prime (1) & Quinte (5) deep high-shoulder retraction vs legacy mode
        for line in [GuardLine::Prime, GuardLine::Quinte] {
            let mut inf_m = MatchState::new(Weapon::Foil, 8001);
            let mut leg_m = MatchState::new(Weapon::Foil, 8001);
            leg_m.set_infighting_enabled(false);
            let retract_cmd = InputState::new(FootworkCmd::Idle, ArmCmd::Retract, line, -1.0, 0.0);
            let idle = InputState::default();
            for _ in 0..35 {
                inf_m.step(retract_cmd, idle);
                leg_m.step(retract_cmd, idle);
            }
            let inf_p = &inf_m.fencers[0].pose;
            let leg_p = &leg_m.fencers[0].pose;
            assert!(
                inf_p.sword_shoulder.y > leg_p.sword_shoulder.y + 0.04,
                "Infighting {line:?} must lift sword shoulder (inf={:.3}, leg={:.3})",
                inf_p.sword_shoulder.y,
                leg_p.sword_shoulder.y
            );
            if line == GuardLine::Quinte {
                assert!(
                    inf_p.sword_wrist.x < leg_p.sword_wrist.x - 0.06,
                    "Infighting Quinte must retract wrist deeper behind shoulder (inf={:.3}, leg={:.3})",
                    inf_p.sword_wrist.x,
                    leg_p.sword_wrist.x
                );
            } else {
                // Prime keeps the forearm/wrist toward the fencer's front to clear the mask while lifting high
                assert!(
                    inf_p.sword_wrist.y > leg_p.sword_wrist.y + 0.06,
                    "Infighting Prime must elevate wrist high in front of mask (inf={:.3}, leg={:.3})",
                    inf_p.sword_wrist.y,
                    leg_p.sword_wrist.y
                );
                let mask_mid = inf_p.neck.lerp(inf_p.head_top, 0.5);
                let mask_clear = (inf_p.sword_wrist - mask_mid).length();
                assert!(
                    mask_clear > 0.22,
                    "Infighting Prime wrist must clear the mask cleanly (dist={mask_clear:.3}m)"
                );
            }
            assert!(
                inf_m.fencers[0].wrist_pitch < leg_m.fencers[0].wrist_pitch - 0.10,
                "Infighting {line:?} must allow steeper downward wrist pitch (inf={:.3}, leg={:.3})",
                inf_m.fencers[0].wrist_pitch,
                leg_m.fencers[0].wrist_pitch
            );
            // Constant anatomical bone lengths must be preserved
            let upper_len = (inf_p.sword_elbow - inf_p.sword_shoulder).length();
            let fore_len = (inf_p.sword_wrist - inf_p.sword_elbow).length();
            let leg_upper = (leg_p.sword_elbow - leg_p.sword_shoulder).length();
            let leg_fore = (leg_p.sword_wrist - leg_p.sword_elbow).length();
            assert!((upper_len - leg_upper).abs() < 1e-3, "Upper arm length must stay constant ({upper_len:.4} vs {leg_upper:.4})");
            assert!((fore_len - leg_fore).abs() < 1e-3, "Forearm length must stay constant ({fore_len:.4} vs {leg_fore:.4})");
        }

        // 2. Close-quarters sword-arm bind suppresses opponent's blade torque (`bind_loss`)
        //    Place fencers at infighting distance (0.85 m) so P2's blade passes P1's guard and
        //    contacts P1's sword forearm as P1 sweeps Quarte -> Sixte.
        let mut inf_m = MatchState::new(Weapon::Foil, 8002);
        let mut leg_m = MatchState::new(Weapon::Foil, 8002);
        leg_m.set_infighting_enabled(false);
        inf_m.place_fencer(0, -0.45);
        inf_m.place_fencer(1, 0.45);
        leg_m.place_fencer(0, -0.45);
        leg_m.place_fencer(1, 0.45);

        let p2_ext = InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, 0.0, -0.25);
        let p1_q = InputState::new(FootworkCmd::Idle, ArmCmd::Neutral, GuardLine::Quarte, 0.0, 0.35);
        let p1_s = InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Sixte, 0.0, 0.35);
        let mut max_inf_bind_loss = 0.0_f64;
        let mut max_leg_bind_loss = 0.0_f64;
        for t in 0..30 {
            let p1_cmd = if t < 6 { p1_q } else { p1_s };
            inf_m.step(p1_cmd, p2_ext);
            leg_m.step(p1_cmd, p2_ext);
            max_inf_bind_loss = max_inf_bind_loss.max(inf_m.fencers[1].blade.bind_loss);
            max_leg_bind_loss = max_leg_bind_loss.max(leg_m.fencers[1].blade.bind_loss);
        }
        // Also verify direct sword-arm capsule contact in resolve_blade_body_collisions_ex
        let mut blade_inf = inf_m.fencers[1].blade.clone();
        let mut blade_leg = inf_m.fencers[1].blade.clone();
        blade_inf.bind_loss = 0.0;
        blade_leg.bind_loss = 0.0;
        let p1_pose = inf_m.fencers[0].pose;
        let arm_mid = p1_pose.sword_elbow.lerp(p1_pose.sword_wrist, 0.5);
        // Position attacker blade horizontally passing directly through defender's sword forearm
        let wrist_pos = arm_mid + Vec3::new(0.42, 0.0, 0.0);
        blade_inf.rebuild_nodes(-1.0, wrist_pos);
        blade_inf.prev_nodes = blade_inf.nodes;
        blade_leg.rebuild_nodes(-1.0, wrist_pos);
        blade_leg.prev_nodes = blade_leg.nodes;
        let mut prev_pose = p1_pose;
        prev_pose.sword_elbow = prev_pose.sword_elbow + Vec3::new(0.0, 0.0, -0.02);
        prev_pose.sword_wrist = prev_pose.sword_wrist + Vec3::new(0.0, 0.0, -0.02);
        for _ in 0..16 {
            collision::resolve_blade_body_collisions_ex(
                1,
                1.0 / 480.0,
                -1.0,
                wrist_pos,
                &mut blade_inf,
                &prev_pose,
                &p1_pose,
                false,
                true,
            );
            collision::resolve_blade_body_collisions_ex(
                1,
                1.0 / 480.0,
                -1.0,
                wrist_pos,
                &mut blade_leg,
                &prev_pose,
                &p1_pose,
                false,
                false,
            );
        }
        assert!(
            blade_inf.bind_loss > 0.15,
            "Sword-arm bind must suppress opponent blade torque via bind_loss (got {:.3})",
            blade_inf.bind_loss
        );
        assert_eq!(
            blade_leg.bind_loss, 0.0,
            "Legacy mode (infighting_enabled=false) must leave bind_loss unchanged"
        );
        assert!(
            max_inf_bind_loss >= max_leg_bind_loss,
            "Live infighting bind_loss ({max_inf_bind_loss:.3}) must be >= legacy ({max_leg_bind_loss:.3})"
        );

        // 3. Septime (7) retracts deeper ONLY when in Duck stance (and matches legacy when disabled)
        let mut duck_inf = MatchState::new(Weapon::Foil, 8003);
        let mut duck_leg = MatchState::new(Weapon::Foil, 8003);
        duck_leg.set_infighting_enabled(false);
        let duck_sep = InputState::new(FootworkCmd::Idle, ArmCmd::Retract, GuardLine::Septime, 0.0, 0.0)
            .with_stance(StanceDepth::Duck);
        let idle = InputState::default();
        for _ in 0..35 {
            duck_inf.step(duck_sep, idle);
            duck_leg.step(duck_sep, idle);
        }
        assert!(
            duck_inf.fencers[0].pose.sword_wrist.x < duck_leg.fencers[0].pose.sword_wrist.x - 0.08,
            "Ducking Septime (7) must retract deeper when infighting_enabled=true (inf={:.3}, leg={:.3})",
            duck_inf.fencers[0].pose.sword_wrist.x,
            duck_leg.fencers[0].pose.sword_wrist.x
        );
    }

    #[test]
    fn infighting_blends_prevent_one_frame_arm_flicker() {
        let mut m = MatchState::new(Weapon::Foil, 8010);
        let idle = InputState::default();
        let prime_ret = InputState::new(FootworkCmd::Idle, ArmCmd::Retract, GuardLine::Prime, 0.0, 0.0);
        let quinte_ret = InputState::new(FootworkCmd::Idle, ArmCmd::Retract, GuardLine::Quinte, 0.0, 0.0);
        let quarte_ret = InputState::new(FootworkCmd::Idle, ArmCmd::Retract, GuardLine::Quarte, 0.0, 0.0);
        let duck_sep = InputState::new(FootworkCmd::Idle, ArmCmd::Retract, GuardLine::Septime, 0.0, 0.0)
            .with_stance(StanceDepth::Duck);

        // Settle into retracted Prime first
        for _ in 0..45 {
            m.step(prime_ret, idle);
        }
        assert!(
            m.fencers[0].prime_infight_blend > 0.95,
            "Held retracted Prime must converge prime_infight_blend -> 1.0 (got {:.3})",
            m.fencers[0].prime_infight_blend
        );

        // Rapidly oscillate across Prime / Quarte / Quinte / Duck-Septime on alternating ticks:
        // single-tick shoulder-relative wrist & elbow jumps must stay bounded by the ~62.5 ms slew
        // (previously jumped ~0.45-0.55 m in a single tick on hard enum switches).
        let seq = [quarte_ret, prime_ret, quinte_ret, prime_ret, duck_sep, quarte_ret];
        let mut max_wrist_jump = 0.0_f64;
        let mut max_elbow_jump = 0.0_f64;
        let mut prev_wrist_rel = m.fencers[0].pose.sword_wrist - m.fencers[0].pose.sword_shoulder;
        let mut prev_elbow_rel = m.fencers[0].pose.sword_elbow - m.fencers[0].pose.sword_shoulder;
        for &cmd in &seq {
            m.step(cmd, idle);
            let wr = m.fencers[0].pose.sword_wrist - m.fencers[0].pose.sword_shoulder;
            let er = m.fencers[0].pose.sword_elbow - m.fencers[0].pose.sword_shoulder;
            max_wrist_jump = max_wrist_jump.max((wr - prev_wrist_rel).length());
            max_elbow_jump = max_elbow_jump.max((er - prev_elbow_rel).length());
            prev_wrist_rel = wr;
            prev_elbow_rel = er;
        }
        assert!(
            max_wrist_jump < 0.18 && max_elbow_jump < 0.18,
            "1-tick infighting line oscillation must stay smooth (max_wrist_jump={max_wrist_jump:.3}m, max_elbow_jump={max_elbow_jump:.3}m)"
        );

        // Resetting on touch must zero all 3 infighting blends cleanly
        m.reset_en_garde_center();
        assert_eq!(m.fencers[0].prime_infight_blend, 0.0);
        assert_eq!(m.fencers[0].quinte_infight_blend, 0.0);
        assert_eq!(m.fencers[0].duck_septime_blend, 0.0);
    }

    #[test]
    fn v9_persistent_stamina_arc_and_fatigue_penalty() {
        let idle = InputState::default();
        let adv_std = InputState::new(FootworkCmd::Advance, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0);
        let lunge_std = InputState::new(FootworkCmd::Lunge, ArmCmd::Extend, GuardLine::Sixte, 0.0, 0.0);

        // 1. Touch/halt reset gives tiny +1.5% breath (NOT +10%) when persistent_stamina=true
        let mut m = MatchState::new(Weapon::Foil, 9001);
        assert!(m.persistent_stamina);
        m.fencers[0].leg_stamina = 0.40;
        m.reset_en_garde_center();
        assert!(
            (m.fencers[0].leg_stamina - 0.415).abs() < 1e-6,
            "v9 touch reset must give tiny +1.5% natural breath (got {:.4})",
            m.fencers[0].leg_stamina
        );

        // 2. Hard exchange arc: 10 hard exchanges (~1.5s back-and-forth footwork + lunge + touch reset)
        //    drain aggressive fencer below 30% stamina (6-10% net loss per hard exchange).
        let ret_std = InputState::new(FootworkCmd::Retreat, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0);
        let mut bout = MatchState::new(Weapon::Epee, 9002);
        let mut prev_stam = bout.fencers[0].leg_stamina;
        for _exchange in 0..10 {
            for _ in 0..45 {
                bout.step(ret_std, idle);
            }
            for _ in 0..45 {
                bout.step(adv_std, idle);
            }
            for _ in 0..22 {
                bout.step(lunge_std, idle);
            }
            bout.reset_en_garde_center();
            let loss = prev_stam - bout.fencers[0].leg_stamina;
            assert!(
                loss > 0.04 && loss < 0.10,
                "Net stamina loss per hard exchange should be ~4-9% (got {:.3})",
                loss
            );
            prev_stam = bout.fencers[0].leg_stamina;
        }
        assert!(
            bout.fencers[0].leg_stamina < 0.55,
            "Aggressive fencer must show clear fatigue (<55% stamina) by touch 10 (got {:.3})",
            bout.fencers[0].leg_stamina
        );

        // 3. Stationary recovery rates: ~2.0%/s Standard, ~5.0%/s High
        let mut rec_std = MatchState::new(Weapon::Epee, 9003);
        let mut rec_high = MatchState::new(Weapon::Epee, 9003);
        rec_std.fencers[0].leg_stamina = 0.25;
        rec_high.fencers[0].set_pre_action_stance(StanceDepth::High);
        rec_high.fencers[0].leg_stamina = 0.25;
        for _ in 0..60 {
            rec_std.step(idle, idle);
            rec_high.step(idle.with_stance(StanceDepth::High), idle);
        }
        let gain_std = rec_std.fencers[0].leg_stamina - 0.25;
        let gain_high = rec_high.fencers[0].leg_stamina - 0.25;
        assert!(
            (0.015..=0.025).contains(&gain_std),
            "Stationary Standard recovery must be 1.5-2.5%/s (got {:.4})",
            gain_std
        );
        assert!(
            (0.040..=0.060).contains(&gain_high),
            "Stationary High recovery must be 4.0-6.0%/s (got {:.4})",
            gain_high
        );

        // 4. Steep low-stamina footwork penalty (<35%, much steeper <20%) vs legacy
        let mut v9_f = MatchState::new(Weapon::Epee, 9004);
        let mut leg_f = MatchState::new(Weapon::Epee, 9004);
        leg_f.set_persistent_stamina(false);
        v9_f.fencers[0].leg_stamina = 0.10;
        leg_f.fencers[0].leg_stamina = 0.10;
        assert!(
            v9_f.fencers[0].footwork_speed_mult() < leg_f.fencers[0].footwork_speed_mult() - 0.08,
            "v9 gassed (<20%) footwork speed ({:.3}) must be significantly slower than legacy ({:.3})",
            v9_f.fencers[0].footwork_speed_mult(),
            leg_f.fencers[0].footwork_speed_mult()
        );
        assert!(
            v9_f.fencers[0].direction_delay_mult() > leg_f.fencers[0].direction_delay_mult() + 0.25,
            "v9 gassed (<20%) reversal delay ({:.3}) must be significantly heavier than legacy ({:.3})",
            v9_f.fencers[0].direction_delay_mult(),
            leg_f.fencers[0].direction_delay_mult()
        );
    }

    #[test]
    fn lateral_leap_kinematics_momentum_and_com_penalty() {
        let idle = InputState::default();
        let leap = InputState::new(FootworkCmd::Leap, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0);
        let adv = InputState::new(FootworkCmd::Advance, ArmCmd::Neutral, GuardLine::Sixte, 0.0, 0.0);

        // 1. Neutral leap goes backward (-1.0), max lift <= 2 cm, mid-air direction locked, lands with -0.90 momentum
        let mut m = MatchState::new(Weapon::Epee, 9501);
        let start_x = m.fencers[0].root_x;
        let base_hip_y = m.fencers[0].hip_y;
        m.step(leap, idle);
        assert!(
            matches!(m.fencers[0].footwork, FootworkState::LeapAir { dir, .. } if dir < 0.0),
            "Neutral leap must launch backward (got {:?})",
            m.fencers[0].footwork
        );

        let mut max_lift = 0.0f64;
        let mut landed = false;
        let mut pre_instab = m.fencers[0].swing_instability;
        for _ in 0..40 {
            // Attempt to reverse mid-air with Advance — must be ignored until touchdown
            m.step(adv, idle);
            max_lift = max_lift.max(m.fencers[0].hip_y - base_hip_y);
            if matches!(m.fencers[0].footwork, FootworkState::LeapAir { .. }) {
                pre_instab = m.fencers[0].swing_instability;
                assert!(
                    m.fencers[0].root_vx < -1.0,
                    "Mid-air velocity must stay locked backward despite Advance input (got vx={:.3})",
                    m.fencers[0].root_vx
                );
            } else {
                landed = true;
                break;
            }
        }
        assert!(landed, "Leap must land within 40 ticks");
        assert!(
            m.fencers[0].root_x < start_x - 0.55,
            "Neutral backward leap must travel noticeably backward (dx={:.3})",
            m.fencers[0].root_x - start_x
        );
        assert!(
            max_lift > 0.005 && max_lift <= 0.0205,
            "Leap vertical lift must be subtle and capped at 2 cm (got {:.4} m)",
            max_lift
        );
        assert!(
            m.fencers[0].footwork_momentum <= -0.80,
            "Landing from backward leap must preserve heavy backward momentum (got {:.3})",
            m.fencers[0].footwork_momentum
        );

        // 2. Immediately moving against landing momentum triggers Planting + heavy CoM shock
        let mut saw_plant = matches!(m.fencers[0].footwork, FootworkState::Planting { .. });
        let mut max_instab = m.fencers[0].swing_instability;
        for _ in 0..20 {
            m.step(adv, idle);
            if matches!(m.fencers[0].footwork, FootworkState::Planting { .. }) {
                saw_plant = true;
            }
            max_instab = max_instab.max(m.fencers[0].swing_instability);
        }
        assert!(saw_plant, "Advancing against backward leap landing momentum must trigger Planting");
        assert!(
            max_instab > pre_instab + 0.35,
            "Reversing against leap landing momentum must apply CoM instability shock (pre={pre_instab:.3}, max={max_instab:.3})"
        );

        // 3. Forward-momentum leap keeps forward direction (+1.0)
        let mut mf = MatchState::new(Weapon::Epee, 9502);
        mf.place_fencer(0, -3.0);
        mf.place_fencer(1, 3.0);
        for _ in 0..18 {
            mf.step(adv, idle);
        }
        assert!(
            mf.fencers[0].footwork_momentum > 0.15,
            "Advancing must build positive momentum before leap (got {:.3})",
            mf.fencers[0].footwork_momentum
        );
        let pre_fwd_x = mf.fencers[0].root_x;
        mf.step(leap, idle);
        assert!(
            matches!(mf.fencers[0].footwork, FootworkState::LeapAir { dir, .. } if dir > 0.0),
            "Leap with forward momentum must launch forward (got {:?})",
            mf.fencers[0].footwork
        );
        for _ in 0..40 {
            mf.step(idle, idle);
            if !matches!(mf.fencers[0].footwork, FootworkState::LeapAir { .. }) {
                break;
            }
        }
        assert!(
            mf.fencers[0].root_x > pre_fwd_x + 0.55,
            "Forward leap must travel forward (dx={:.3})",
            mf.fencers[0].root_x - pre_fwd_x
        );
        assert!(
            mf.fencers[0].footwork_momentum >= 0.80,
            "Landing from forward leap must preserve forward momentum (got {:.3})",
            mf.fencers[0].footwork_momentum
        );

        // 3b. Footwork-stage impact: leaping during StepClose (coiled gather) has higher impulse
        //     and landing momentum than leaping late in StepReach (over-extended lead foot).
        let mut m_close = MatchState::new(Weapon::Epee, 9504);
        m_close.place_fencer(0, -3.0);
        m_close.place_fencer(1, 3.0);
        m_close.fencers[0].footwork_momentum = 0.50;
        m_close.fencers[0].footwork = FootworkState::StepClose {
            dir: 1.0,
            progress: 0.80,
            duration: 0.12,
            start_root_x: -3.0,
            target_root_x: -2.8,
            start_front_x: -2.7,
            start_rear_x: -3.3,
            momentum_target: 0.50,
        };
        m_close.step(leap, idle);
        let vx_close = m_close.fencers[0].root_vx;

        let mut m_reach = MatchState::new(Weapon::Epee, 9504);
        m_reach.place_fencer(0, -3.0);
        m_reach.place_fencer(1, 3.0);
        m_reach.fencers[0].footwork_momentum = 0.50;
        m_reach.fencers[0].footwork = FootworkState::StepReach {
            dir: 1.0,
            elapsed: 0.22,
            start_root_x: -3.0,
            start_front_x: -2.7,
            start_rear_x: -3.3,
        };
        m_reach.step(leap, idle);
        let vx_reach = m_reach.fencers[0].root_vx;
        assert!(
            vx_close > vx_reach + 0.6,
            "Leaping from coiled StepClose ({vx_close:.2} m/s) must be faster than late StepReach ({vx_reach:.2} m/s)"
        );

        // 4. Backward-compatibility gate: leaps_enabled = false ignores FootworkCmd::Leap
        let mut leg = MatchState::new(Weapon::Epee, 9503);
        leg.set_leaps_enabled(false);
        let leg_x = leg.fencers[0].root_x;
        for _ in 0..10 {
            leg.step(leap, idle);
        }
        assert!(
            !matches!(leg.fencers[0].footwork, FootworkState::LeapAir { .. }),
            "leaps_enabled=false must not enter LeapAir"
        );
        assert!(
            (leg.fencers[0].root_x - leg_x).abs() < 1e-6,
            "leaps_enabled=false must ignore Leap displacement"
        );
    }

    #[test]
    fn downward_buckle_flag_controls_hit_bend_direction() {
        let run_straight_hit = |downward: bool| -> f64 {
            let mut m = MatchState::with_blade_segments(Weapon::Epee, 9601, 8);
            m.set_downward_buckle_enabled(downward);
            m.set_sticky_tip_enabled(false);
            m.place_fencer(0, -1.05);
            m.place_fencer(1, 1.05);
            let lunge = InputState::new(
                FootworkCmd::Lunge,
                ArmCmd::Extend,
                GuardLine::Sixte,
                0.0,
                -0.35,
            );
            let idle = InputState::new(
                FootworkCmd::Idle,
                ArmCmd::Retract,
                GuardLine::Octave,
                -0.4,
                0.5,
            );
            for _ in 0..60 {
                m.step(lunge, idle);
                if m.scoring_lights[0] {
                    return m.fencers[0].blade.bend_pitch[..m.fencers[0].blade.segments]
                        .iter()
                        .sum();
                }
            }
            panic!("Expected straight lunge to score a hit");
        };

        let new_pitch = run_straight_hit(true);
        let legacy_pitch = run_straight_hit(false);
        assert!(
            new_pitch < -0.05,
            "downward_buckle_enabled=true must bend straight hit downward, got {new_pitch:.4}"
        );
        assert!(
            legacy_pitch > 0.05,
            "downward_buckle_enabled=false must preserve legacy upward hit buckle, got {legacy_pitch:.4}"
        );
    }

    #[test]
    fn high_fleche_cost_flag_adjusts_fleche_and_leap_stamina() {
        let idle = InputState::default();
        let fleche = InputState {
            footwork: FootworkCmd::Fleche,
            ..InputState::default()
        };
        let leap = InputState {
            footwork: FootworkCmd::Leap,
            ..InputState::default()
        };

        let measure_drop = |high_cost: bool, cmd: InputState| -> f64 {
            let mut m = MatchState::new(Weapon::Epee, 9701);
            m.set_persistent_stamina(true);
            m.set_fleche_enabled(true);
            m.set_high_fleche_cost(high_cost);
            let before = m.fencers[0].leg_stamina;
            m.step(cmd, idle);
            before - m.fencers[0].leg_stamina
        };

        let fleche_new = measure_drop(true, fleche);
        let fleche_old = measure_drop(false, fleche);
        assert!(
            (fleche_new - fleche_old - (0.090 - 0.048)).abs() < 1e-4,
            "Expected high_fleche_cost flèche delta ~0.042, got new={fleche_new:.5} old={fleche_old:.5}"
        );

        let leap_new = measure_drop(true, leap);
        let leap_old = measure_drop(false, leap);
        assert!(
            (leap_old - leap_new - (0.030 - 0.025)).abs() < 1e-4,
            "Expected high_fleche_cost leap savings ~0.005, got new={leap_new:.5} old={leap_old:.5}"
        );
    }

    #[test]
    fn sticky_tip_anchors_on_point_hit_and_releases_on_pullaway_or_lateral_slip() {
        use crate::sim::sticky_tip_lateral_tolerance;

        let jacket_slow = sticky_tip_lateral_tolerance(TargetZone::Torso, 0.5);
        let jacket_fast = sticky_tip_lateral_tolerance(TargetZone::Torso, 3.0);
        let mask_fast = sticky_tip_lateral_tolerance(TargetZone::Mask, 3.0);
        assert!(
            jacket_fast > jacket_slow + 0.08,
            "Soft jacket strain tolerance must scale up with impact lateral velocity (slow={jacket_slow:.3}, fast={jacket_fast:.3})"
        );
        assert!(
            mask_fast < jacket_fast * 0.45,
            "Hard mask lateral release threshold ({mask_fast:.3}) must stay significantly smaller than padded jacket ({jacket_fast:.3})"
        );

        let lunge = InputState::new(
            FootworkCmd::Lunge,
            ArmCmd::Extend,
            GuardLine::Sixte,
            0.0,
            -0.35,
        );
        let idle = InputState::new(
            FootworkCmd::Idle,
            ArmCmd::Retract,
            GuardLine::Octave,
            -0.4,
            0.5,
        );

        // 1. Foil chest touch latches sticky tip anchor and holds tip near contact point during lockout
        let mut m = MatchState::with_blade_segments(Weapon::Foil, 9801, 8);
        m.place_fencer(0, -1.05);
        m.place_fencer(1, 1.05);
        let mut anchored = false;
        for _ in 0..60 {
            m.step(lunge, idle);
            if m.tip_anchors[0].is_some() {
                anchored = true;
                break;
            }
        }
        assert!(anchored, "Expected Foil point touch to latch sticky tip anchor");
        let anchor = m.tip_anchors[0].unwrap();
        let def_caps = fencer_body_capsules(&m.fencers[1].prev_pose, &m.fencers[1].pose);
        let cap = def_caps[anchor.cap_idx];
        let anchor_pos = cap.curr_a.lerp(cap.curr_b, anchor.u_b) + anchor.surface_offset;
        let tip_err = (m.fencers[0].blade.tip() - anchor_pos).length();
        assert!(
            tip_err < 0.04,
            "Sticky tip should stay seated near anchor point on impact, got err={tip_err:.4} m"
        );

        // 2. Retreating + retracting pulls coaxially away opposite contact direction and releases anchor
        let pull_away = InputState::new(
            FootworkCmd::Retreat,
            ArmCmd::Retract,
            GuardLine::Sixte,
            0.0,
            0.0,
        );
        let mut released_coax = false;
        for _ in 0..16 {
            m.step(pull_away, idle);
            if m.tip_anchors[0].is_none() {
                released_coax = true;
                break;
            }
        }
        assert!(
            released_coax,
            "Coaxial pull-away (retreat + retract) must release sticky tip anchor"
        );

        // 3. Mask vs Jacket lateral slip: same lateral sweep slips off Mask sooner than padded Jacket
        let mut m_jacket = MatchState::with_blade_segments(Weapon::Foil, 9802, 8);
        m_jacket.place_fencer(0, -1.05);
        m_jacket.place_fencer(1, 1.05);
        for _ in 0..60 {
            m_jacket.step(lunge, idle);
            if m_jacket.tip_anchors[0].is_some() {
                break;
            }
        }
        let mut m_mask = m_jacket.clone();
        if let Some(ref mut a) = m_mask.tip_anchors[0] {
            a.zone = TargetZone::Mask;
        }
        let hard_lateral = InputState::new(
            FootworkCmd::Idle,
            ArmCmd::Extend,
            GuardLine::Quarte,
            0.35,
            0.95,
        );
        let mut jacket_hold_ticks = 0u32;
        let mut mask_hold_ticks = 0u32;
        for _ in 0..14 {
            if m_jacket.tip_anchors[0].is_some() {
                m_jacket.step(hard_lateral, idle);
                if m_jacket.tip_anchors[0].is_some() {
                    jacket_hold_ticks += 1;
                }
            }
            if m_mask.tip_anchors[0].is_some() {
                m_mask.step(hard_lateral, idle);
                if m_mask.tip_anchors[0].is_some() {
                    mask_hold_ticks += 1;
                }
            }
        }
        assert!(
            mask_hold_ticks <= jacket_hold_ticks,
            "Mask anchor ({mask_hold_ticks} ticks) must release no later than padded jacket ({jacket_hold_ticks} ticks)"
        );

        // 4. Backward-compatibility gate: sticky_tip_enabled=false never creates anchors
        let mut leg = MatchState::with_blade_segments(Weapon::Foil, 9801, 8);
        leg.set_sticky_tip_enabled(false);
        leg.place_fencer(0, -1.05);
        leg.place_fencer(1, 1.05);
        for _ in 0..60 {
            leg.step(lunge, idle);
            assert!(
                leg.tip_anchors[0].is_none() && leg.tip_anchors[1].is_none(),
                "sticky_tip_enabled=false must never latch tip anchors"
            );
        }
    }

    #[test]
    fn footwork_v2_fleche_windup_recovery_and_variable_balestra() {
        let idle = InputState::default();
        let fleche_cmd = InputState::new(
            FootworkCmd::Fleche,
            ArmCmd::Extend,
            GuardLine::Sixte,
            0.0,
            0.0,
        );
        let adv_cmd = InputState::new(
            FootworkCmd::Advance,
            ArmCmd::Neutral,
            GuardLine::Sixte,
            0.0,
            0.0,
        );
        let lunge_cmd = InputState::new(
            FootworkCmd::Lunge,
            ArmCmd::Extend,
            GuardLine::Sixte,
            0.0,
            0.0,
        );
        let leap_cmd = InputState::new(
            FootworkCmd::Leap,
            ArmCmd::Neutral,
            GuardLine::Sixte,
            0.0,
            0.0,
        );

        // 1. Flèche windup telegraph, longer cooldown, and post-flèche defensive penalty vs legacy
        let mut m_v2 = MatchState::new(Weapon::Epee, 9901);
        m_v2.set_fleche_enabled(true);
        m_v2.place_fencer(0, -4.5);
        m_v2.place_fencer(1, 4.5);
        let mut m_leg = MatchState::new(Weapon::Epee, 9901);
        m_leg.set_fleche_enabled(true);
        m_leg.set_footwork_v2_enabled(false);
        m_leg.place_fencer(0, -4.5);
        m_leg.place_fencer(1, 4.5);

        // Step 3 ticks (~50 ms): v2 should still be in windup (slower than legacy instant full speed)
        for _ in 0..3 {
            m_v2.step(fleche_cmd, idle);
            m_leg.step(fleche_cmd, idle);
        }
        assert!(
            m_v2.fencers[0].root_vx < m_leg.fencers[0].root_vx * 0.55,
            "v2 flèche windup must telegraph with lower initial speed (v2={:.2}, leg={:.2})",
            m_v2.fencers[0].root_vx,
            m_leg.fencers[0].root_vx
        );

        // Step through full flèche completion (~48 ticks = 0.80 s)
        let mut v2_post_cooldown = 0.0;
        let mut v2_post_parry_mult = 1.0;
        let mut v2_post_rec_timer = 0.0;
        let mut leg_post_cooldown = 0.0;
        for _ in 0..48 {
            let v2_was_fleche = matches!(m_v2.fencers[0].footwork, FootworkState::Fleche { .. });
            let leg_was_fleche = matches!(m_leg.fencers[0].footwork, FootworkState::Fleche { .. });
            m_v2.step(idle, idle);
            m_leg.step(idle, idle);
            if v2_was_fleche && matches!(m_v2.fencers[0].footwork, FootworkState::EnGarde) {
                v2_post_cooldown = m_v2.fencers[0].action_cooldown;
                v2_post_parry_mult = m_v2.fencers[0].parry_mult;
                v2_post_rec_timer = m_v2.fencers[0].fleche_recovery_timer;
            }
            if leg_was_fleche && matches!(m_leg.fencers[0].footwork, FootworkState::EnGarde) {
                leg_post_cooldown = m_leg.fencers[0].action_cooldown;
            }
        }
        assert!(
            v2_post_cooldown > 0.50 && leg_post_cooldown < 0.32,
            "v2 flèche must have longer cooldown (v2={v2_post_cooldown:.2}s, leg={leg_post_cooldown:.2}s)"
        );
        assert!(
            v2_post_rec_timer > 0.35 && v2_post_parry_mult < 0.70,
            "v2 post-flèche must apply defensive wrist/parry penalty (timer={v2_post_rec_timer:.2}s, parry_mult={v2_post_parry_mult:.2})"
        );
        assert_eq!(
            m_leg.fencers[0].fleche_recovery_timer, 0.0,
            "legacy flèche must not set fleche_recovery_timer"
        );

        // 2. Variable commitment check-balestra vs full held balestra-lunge
        let mut m_check = MatchState::new(Weapon::Epee, 9902);
        m_check.place_fencer(0, -4.0);
        m_check.place_fencer(1, 4.0);
        for _ in 0..14 {
            m_check.step(adv_cmd, idle);
        }
        let mut m_full = m_check.clone();
        // Tap Lunge for 3 ticks (50 ms) then release -> check-balestra aborts to EnGarde without LungeHold
        for t in 0..12 {
            let cmd = if t < 3 { lunge_cmd } else { idle };
            m_check.step(cmd, idle);
            assert!(
                !matches!(m_check.fencers[0].footwork, FootworkState::LungeHold { .. }),
                "short check-balestra must abort cleanly into EnGarde without LungeHold (tick {t})"
            );
        }
        assert!(
            matches!(m_check.fencers[0].footwork, FootworkState::EnGarde),
            "check-balestra must land in EnGarde, got {:?}",
            m_check.fencers[0].footwork
        );
        assert!(
            m_check.fencers[0].balestra_hop_window > 0.0,
            "check-balestra must open balestra_hop_window"
        );
        // Hold Lunge for 18 ticks -> commits to LungeHold
        let mut reached_hold = false;
        for _ in 0..18 {
            m_full.step(lunge_cmd, idle);
            if matches!(m_full.fencers[0].footwork, FootworkState::LungeHold { .. }) {
                reached_hold = true;
                break;
            }
        }
        assert!(
            reached_hold,
            "held balestra-lunge must commit to full LungeHold"
        );

        // 3. Forward Leap acts as broken-time balestra hop (0.18 s anti-spam cooldown + hop window -> delayed balestra-lunge bypass)
        let mut m_leap = MatchState::new(Weapon::Epee, 9903);
        m_leap.place_fencer(0, -4.0);
        m_leap.place_fencer(1, 4.0);
        for _ in 0..14 {
            m_leap.step(adv_cmd, idle);
        }
        m_leap.step(leap_cmd, idle);
        assert!(
            matches!(m_leap.fencers[0].footwork, FootworkState::LeapAir { dir, .. } if dir > 0.0),
            "advancing leap must launch forward LeapAir"
        );
        // Wait for touchdown
        let mut landed = false;
        for _ in 0..30 {
            m_leap.step(idle, idle);
            if matches!(m_leap.fencers[0].footwork, FootworkState::EnGarde) {
                landed = true;
                break;
            }
        }
        assert!(landed, "forward leap must land in EnGarde");
        assert!(
            m_leap.fencers[0].action_cooldown > 0.12,
            "v2 forward leap must retain 0.18s cooldown to block Leap->Leap spam (got {:.3}s)",
            m_leap.fencers[0].action_cooldown
        );
        assert!(
            m_leap.fencers[0].balestra_hop_window > 0.15,
            "v2 forward leap must open balestra_hop_window ({:.3}s)",
            m_leap.fencers[0].balestra_hop_window
        );
        // Immediate back-to-back Leap must be blocked by action_cooldown
        let mut m_leap_spam = m_leap.clone();
        m_leap_spam.step(leap_cmd, idle);
        assert!(
            !matches!(m_leap_spam.fencers[0].footwork, FootworkState::LeapAir { .. }),
            "back-to-back Leap->Leap must be blocked during landing cooldown"
        );
        // Broken-time pause (4 ticks = 67 ms idle) then fire delayed balestra-lunge bypassing cooldown!
        for _ in 0..4 {
            m_leap.step(idle, idle);
        }
        m_leap.step(lunge_cmd, idle);
        assert!(
            matches!(
                m_leap.fencers[0].footwork,
                FootworkState::LungeDrive { balestra: true, .. }
            ),
            "delayed lunge inside forward-leap balestra_hop_window must launch balestra LungeDrive, got {:?}",
            m_leap.fencers[0].footwork
        );
    }

    #[test]
    fn post_halt_physics_flag_coasts_with_collisions_and_preserves_legacy_freeze() {
        let idle = InputState::default();
        let fleche = InputState::new(
            FootworkCmd::Fleche,
            ArmCmd::Extend,
            GuardLine::Quarte,
            0.0,
            0.0,
        );

        let mut m_on = MatchState::with_blade_segments(Weapon::Epee, 9950, 8);
        m_on.set_fleche_enabled(true);
        m_on.place_fencer(0, -1.45);
        m_on.place_fencer(1, 1.45);

        let mut m_off = m_on.clone();
        m_off.set_post_halt_physics_enabled(false);

        // Drive P1's flèche until TouchScored halt triggers on both
        let mut entered_halt = false;
        for t in 0..80 {
            let p1 = if t < 6 {
                fleche
            } else {
                InputState::new(FootworkCmd::Idle, ArmCmd::Extend, GuardLine::Quarte, 0.0, 0.0)
            };
            m_on.step(p1, idle);
            m_off.step(p1, idle);
            if matches!(m_on.phase, MatchPhase::TouchScored { .. }) {
                entered_halt = true;
                break;
            }
        }
        assert!(entered_halt, "P1 flèche must score and enter TouchScored halt");
        assert!(matches!(m_off.phase, MatchPhase::TouchScored { .. }));

        let on_x_at_halt = m_on.fencers[0].root_x;
        let on_stam_at_halt = m_on.fencers[0].leg_stamina;
        let on_scores_at_halt = m_on.scores;
        let off_x_at_halt = m_off.fencers[0].root_x;
        let off_tip_at_halt = m_off.fencers[0].pose.blade_tip;

        // Step 25 ticks inside the halt pause (still before the 60-tick reset)
        for _ in 0..25 {
            m_on.step(fleche, fleche);
            m_off.step(fleche, fleche);
        }
        assert!(
            (m_on.fencers[0].root_x - on_x_at_halt).abs() > 0.05,
            "post_halt_physics_enabled=true must allow natural coast-down after halt (dx={:.3}m)",
            (m_on.fencers[0].root_x - on_x_at_halt).abs()
        );
        assert!(
            (m_on.fencers[1].root_x - m_on.fencers[0].root_x) >= 0.40,
            "post-halt body collision must prevent fencers phasing through each other (sep={:.3}m)",
            m_on.fencers[1].root_x - m_on.fencers[0].root_x
        );
        assert_eq!(
            m_on.scores, on_scores_at_halt,
            "post-halt physics must never award additional touches"
        );
        assert!(
            (m_on.fencers[0].leg_stamina - on_stam_at_halt).abs() < 1e-9,
            "post-halt coast-down must pause stamina burn/regen"
        );

        // Legacy flag off: completely frozen during halt
        assert_eq!(
            m_off.fencers[0].root_x, off_x_at_halt,
            "post_halt_physics_enabled=false must keep fencers frozen during halt"
        );
        assert_eq!(
            m_off.fencers[0].pose.blade_tip, off_tip_at_halt,
            "post_halt_physics_enabled=false must keep blades frozen during halt"
        );
    }

    #[test]
    fn fleche_enabled_false_completely_blocks_fleche() {
        let mut m_on = MatchState::new(Weapon::Epee, 77);
        m_on.set_fleche_enabled(true);
        let mut m_off = MatchState::new(Weapon::Epee, 77);
        assert!(!m_off.fleche_enabled, "fleche_enabled should default to false");

        let fleche_in = InputState {
            footwork: FootworkCmd::Fleche,
            ..Default::default()
        };
        let idle = InputState::default();

        for _ in 0..20 {
            m_on.step(fleche_in, idle);
            m_off.step(fleche_in, idle);
        }

        assert!(
            matches!(m_on.fencers[0].footwork, FootworkState::Fleche { .. }),
            "fleche_enabled=true should enter Fleche state"
        );
        assert!(
            !matches!(m_off.fencers[0].footwork, FootworkState::Fleche { .. }),
            "fleche_enabled=false must never enter Fleche state"
        );
        assert!(
            (m_off.fencers[0].leg_stamina - 1.0).abs() < 1e-6,
            "fleche_enabled=false must not burn flèche stamina, got {}",
            m_off.fencers[0].leg_stamina
        );
        let exp_p1 = fencer::en_garde_center_root_x(1.0, fencer::DEFAULT_FENCER_HEIGHT_M, StanceDepth::Standard);
        assert!(
            (m_off.fencers[0].root_x - exp_p1).abs() < 1e-4,
            "fleche_enabled=false should stay at en-garde like Idle, got root_x={}",
            m_off.fencers[0].root_x
        );
    }

    #[test]
    fn fie_en_garde_feet_behind_line_and_simultaneous_in_place_reset() {
        // 1. Both fencers' front toes start strictly behind the ±2.0 m en-garde lines across heights
        for h in [1.66_f64, 1.80, 1.96] {
            let mut m = MatchState::new(Weapon::Foil, 1410);
            m.set_fencer_height(0, h);
            m.set_fencer_height(1, h);
            assert!(
                m.fencers[0].pose.front_toe.x <= -fencer::EN_GARDE_X,
                "P1 front toe must be behind -2.0 m line for h={h} (got {:.3})",
                m.fencers[0].pose.front_toe.x
            );
            assert!(
                m.fencers[1].pose.front_toe.x >= fencer::EN_GARDE_X,
                "P2 front toe must be behind +2.0 m line for h={h} (got {:.3})",
                m.fencers[1].pose.front_toe.x
            );
        }

        // 2. Simultaneous no-touch resets at the touch midpoint (Foil-off-target style), not center lines
        let idle = InputState::default();
        for weapon in [Weapon::Foil, Weapon::Sabre] {
            let mut m = MatchState::new(weapon, 1411);
            m.place_fencer(0, 2.0);
            m.place_fencer(1, 3.6);
            m.scoring_lights = [true, true];
            m.off_target_lights = [false, false];
            m.phase = MatchPhase::TouchScored {
                remaining_ticks: 1,
                p1_scored: false,
                p2_scored: false,
            };
            m.step(idle, idle);
            let mid = 0.5 * (m.fencers[0].root_x + m.fencers[1].root_x);
            assert!(
                (mid - 2.8).abs() < 0.05,
                "{weapon:?} simultaneous no-touch must resume around touch midpoint 2.8 m (got {mid:.3})"
            );
        }

        // 3. Legacy flag (fie_reset_rules_enabled = false) preserves ±2.0 m start & center simultaneous reset
        let mut legacy = MatchState::new(Weapon::Foil, 1412);
        legacy.set_fie_reset_rules_enabled(false);
        assert!((legacy.fencers[0].root_x - (-fencer::EN_GARDE_X)).abs() < 1e-6);
        assert!((legacy.fencers[1].root_x - fencer::EN_GARDE_X).abs() < 1e-6);
    }
}
