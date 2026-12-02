//! Shared 48-float ego-centric observation vector for `sim-py`, `sim-cli` IPC, and RL policies.

use crate::fencer::PISTE_HALF_LENGTH;
use crate::sim::MatchState;

/// Ego-centric observation vector length per fencer.
pub const OBS_DIM: usize = 48;

/// Number of blade points sampled per fencer (independent of the configured segment count).
pub const OBS_BLADE_SAMPLES: usize = 4;

/// Writes a 48-float perspective-normalized observation for fencer `idx` (`0` or `1`) into `out`.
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
    // node polyline for any other segment count, so `OBS_DIM` stays fixed at 48.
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
        crate::sim::Weapon::Foil => state.foil_row.owner.ego_sign(idx),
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

    debug_assert_eq!(k, OBS_DIM);
}
