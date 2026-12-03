//! Shared 51-float ego-centric observation vector for `sim-py`, `sim-cli` IPC, and RL policies.
//!
//! ## Right-Handed Sword-Shoulder Asymmetry (Important for Bots)
//! Both fencers are right-handed: the sword shoulder sits on the outside (`+z ≈ +0.105 m` in ego
//! coordinates, where `+x` points toward the opponent, `+y` is up, and `+z` is to the fencer's
//! right/outside). Because `GuardLine` lateral offsets are applied relative to `sword_shoulder`,
//! inside and outside guards are intentionally asymmetric around the piste centerline (`z = 0`):
//! - `Quarte (0)`  → `y ≈ +0.02 m`, `z ≈ -0.045 m` (high inside, near centerline)
//! - `Sixte (1)`   → `y ≈ +0.02 m`, `z ≈ +0.265 m` (high outside, far outside)
//! - `Septime (2)` → `y ≈ -0.34 m`, `z ≈ -0.055 m` (low inside, near centerline)
//! - `Octave (3)`  → `y ≈ -0.34 m`, `z ≈ +0.285 m` (low outside, far outside)
//! - `Quinte (4)`  → `y ≈ +0.36 m`, `z ≈ +0.245 m` (high overhead horizontal head parry, Sabre 5-line)
//!
//! Furthermore, `obs[18..42]` are expressed relative to `my_guard` (`me.blade.nodes[0]`), so
//! switching `GuardLine` shifts `my_guard` laterally by up to `~0.34 m` and shifts the reported
//! opponent blade coordinates `obs[30..42]` by the opposite amount.

use crate::fencer::PISTE_HALF_LENGTH;
use crate::sim::MatchState;

/// Ego-centric observation vector length per fencer.
///
/// Breaking change post-`foil_v0`: expanded from `48` to `51` to append `row_reason` (`obs[48]`),
/// `my_bind_loss` (`obs[49]`), and `opp_bind_loss` (`obs[50]`).
pub const OBS_DIM: usize = 51;

/// Number of blade points sampled per fencer (independent of the configured segment count).
pub const OBS_BLADE_SAMPLES: usize = 4;

/// Writes a 51-float perspective-normalized observation for fencer `idx` (`0` or `1`) into `out`.
///
/// All longitudinal (`x`) and lateral (`z`) coordinates are mirrored by `me.facing` (`+1` for P1,
/// `-1` for P2) so a single policy or scripted bot fences identically from either end of the piste.
pub fn write_ego_observation(state: &MatchState, idx: usize, out: &mut [f32]) {
    debug_assert!(out.len() >= OBS_DIM);
    let me = &state.fencers[idx];
    let opp = &state.fencers[1 - idx];
    let f = me.facing;

    let mut k = 0usize;
    let mut push = |v: f64| {
        out[k] = v as f32;
        k += 1;
    };

    // [0..2]: relative distance & closing velocity
    let rel_dist = (opp.root_x - me.root_x) * f;
    let closing_vel = (me.root_vx - opp.root_vx) * f;
    push(rel_dist / PISTE_HALF_LENGTH);
    push(closing_vel / 5.0);

    // [2..4]: self piste position & velocity
    push((me.root_x * f) / PISTE_HALF_LENGTH);
    push((me.root_vx * f) / 5.0);

    // [4..9]: self posture & state
    push(me.com_offset_ratio);
    push((me.footwork.code() as f64) / 7.0);
    push(me.action_cooldown);
    push(me.arm_extension);
    push((me.guard_line as u8 as f64) / 3.0);

    // [9..14]: opponent posture & state
    push(opp.com_offset_ratio);
    push((opp.footwork.code() as f64) / 7.0);
    push(opp.action_cooldown);
    push(opp.arm_extension);
    push((opp.guard_line as u8 as f64) / 3.0);

    // [14..18]: self wrist orientation & angular velocity
    push(me.blade.root_pitch);
    push(me.blade.root_yaw);
    push(me.blade.root_omega_pitch / 20.0);
    push(me.blade.root_omega_yaw / 20.0);

    // [18..30]: self blade points at 1/4, 2/4, 3/4 and tip relative to self guard (ego frame).
    // These are exactly nodes 1..=4 on the 4-segment reference blade and are interpolated along the
    // node polyline for any other segment count, so `OBS_DIM` stays fixed at 51.
    let my_guard = me.blade.nodes[0];
    for i in 1..=OBS_BLADE_SAMPLES {
        let rel = me.blade.sample_point(i as f64 / OBS_BLADE_SAMPLES as f64) - my_guard;
        push(rel.x * f);
        push(rel.y);
        push(rel.z * f);
    }

    // [30..42]: opponent blade points at 1/4, 2/4, 3/4 and tip relative to self guard (ego frame)
    for i in 1..=OBS_BLADE_SAMPLES {
        let rel = opp.blade.sample_point(i as f64 / OBS_BLADE_SAMPLES as f64) - my_guard;
        push(rel.x * f);
        push(rel.y);
        push(rel.z * f);
    }

    // [42..48]: ruleset & bout state
    push(state.weapon as u8 as f64);
    let row_val = match state.weapon {
        crate::sim::Weapon::Foil | crate::sim::Weapon::Sabre => state.foil_row.owner.ego_sign(idx),
        _ => 0.0,
    };
    push(row_val); // Right-of-Way owner (-1.0 opponent, 0.0 neutral, +1.0 self)
    push(state.corps_a_corps_timer / state.balance_params.corps_a_corps_grace_secs.max(0.05));
    let clock_norm = if state.bout_config.bout_duration_secs > 0.0 {
        state.bout_clock_secs / state.bout_config.bout_duration_secs
    } else {
        1.0
    };
    push(clock_norm);
    push(((state.scores[idx] as f64) - (state.scores[1 - idx] as f64)) / 15.0);
    push((state.phase.code() as f64) / 4.0);

    // [48..51]: Right-of-Way reason & forte×balance bind-control loss
    let row_reason_norm = match state.weapon {
        crate::sim::Weapon::Foil | crate::sim::Weapon::Sabre => {
            (state.foil_row.reason as u8 as f64) / 5.0
        }
        _ => 0.0,
    };
    push(row_reason_norm); // 0.0=None, 0.2=PointInLine, 0.4=Attack, 0.6=BeatAttack, 0.8=ParryRiposte, 1.0=AttackNo
    push(me.blade.bind_loss); // 0.0..=0.85 self wrist-control suppression from losing a blade bind
    push(opp.blade.bind_loss); // 0.0..=0.85 opponent wrist-control suppression from losing a blade bind

    debug_assert_eq!(k, OBS_DIM);
}
