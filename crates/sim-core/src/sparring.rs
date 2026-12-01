//! Deterministic built-in sparring bots for interactive Playground testing and CLI benchmarks.

use crate::input::{ArmCmd, FootworkCmd, GuardLine, InputState};
use crate::math::sin_cos_det;
use crate::sim::MatchState;

#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SparringMode {
    #[default]
    IdleDummy = 0,
    ReactiveGuard = 1,
    AggressiveLunger = 2,
}

impl SparringMode {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::ReactiveGuard,
            2 => Self::AggressiveLunger,
            _ => Self::IdleDummy,
        }
    }
}

/// Computes a deterministic `InputState` for fencer `bot_idx` (`0` or `1`) given `mode`.
pub fn compute_sparring_input(
    state: &MatchState,
    bot_idx: usize,
    mode: SparringMode,
) -> InputState {
    if mode == SparringMode::IdleDummy || bot_idx >= 2 {
        return InputState::default();
    }

    let opp_idx = 1 - bot_idx;
    let me = &state.fencers[bot_idx];
    let opp = &state.fencers[opp_idx];
    let dist = (opp.root_x - me.root_x).abs();
    let t = (state.tick as f64) / 60.0;
    let (wave, _) = sin_cos_det(t * 2.1);

    // Mirror opponent's guard line to close the line of attack
    let match_line = opp.guard_line;

    match mode {
        SparringMode::IdleDummy => InputState::default(),
        SparringMode::ReactiveGuard => {
            // Maintains ~2.1 m distance, tracks opponent's line, and counter-attacks/ripostes in range
            let footwork = if dist > 2.35 {
                if state.tick % 24 < 6 {
                    FootworkCmd::Advance
                } else {
                    FootworkCmd::Idle
                }
            } else if dist < 1.55 {
                if state.tick % 18 < 6 {
                    FootworkCmd::Retreat
                } else {
                    FootworkCmd::Idle
                }
            } else if opp.arm_extension > 0.78 && dist < 2.05 {
                // Counter-attack / stop-hit or lunge riposte
                FootworkCmd::Lunge
            } else {
                FootworkCmd::Idle
            };

            let arm = if dist < 1.95 || opp.arm_extension > 0.7 {
                ArmCmd::Extend
            } else {
                ArmCmd::Neutral
            };

            // Aim point gently toward opponent's chest height & slight parry sweep
            let pitch = if opp.hip_y < 0.70 { -0.18 } else { 0.02 };
            let yaw = wave * 0.16;
            InputState::new(footwork, arm, match_line, pitch, yaw)
        }
        SparringMode::AggressiveLunger => {
            // Presses forward with variable steps and launches periodic lunges in range
            let cycle = state.tick % 90;
            let footwork = if dist > 2.15 {
                if cycle < 18 {
                    FootworkCmd::Advance
                } else {
                    FootworkCmd::Idle
                }
            } else if dist > 1.35 && cycle % 45 < 16 {
                FootworkCmd::Lunge
            } else if dist < 1.15 {
                FootworkCmd::Retreat
            } else if cycle < 10 {
                FootworkCmd::Advance
            } else {
                FootworkCmd::Idle
            };

            let arm = if dist < 2.10 {
                ArmCmd::Extend
            } else {
                ArmCmd::Neutral
            };

            let line = match (state.tick / 75) % 4 {
                0 => GuardLine::Sixte,
                1 => GuardLine::Quarte,
                2 => GuardLine::Octave,
                _ => GuardLine::Septime,
            };
            let pitch = if line == GuardLine::Octave || line == GuardLine::Septime {
                -0.12
            } else {
                0.04
            };
            let yaw = wave * 0.22;
            InputState::new(footwork, arm, line, pitch, yaw)
        }
    }
}
