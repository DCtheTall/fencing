//! Compact deterministic replay input log and periodic keyframe snapshots.

use crate::input::InputState;
use crate::sim::{MatchState, Weapon};

/// Default snapshot interval (60 ticks = 1.0 second at 60 Hz).
pub const SNAPSHOT_INTERVAL: u32 = 60;

/// Single-tick input pair recorded for deterministic playback.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayFrame {
    pub tick: u32,
    pub p1_input: InputState,
    pub p2_input: InputState,
}

/// Complete replay recording with periodic state snapshots for fast seeking.
#[derive(Clone, Debug)]
pub struct ReplayLog {
    pub seed: u64,
    pub weapon: Weapon,
    pub frames: Vec<ReplayFrame>,
    pub snapshots: Vec<MatchState>,
    pub final_hash: u64,
}

impl ReplayLog {
    pub fn new(initial: &MatchState) -> Self {
        Self {
            seed: initial.seed,
            weapon: initial.weapon,
            frames: Vec::new(),
            snapshots: vec![initial.clone()],
            final_hash: initial.state_hash(),
        }
    }

    /// Records one tick's inputs and captures a periodic snapshot every `SNAPSHOT_INTERVAL` ticks.
    pub fn record_step(
        &mut self,
        state: &mut MatchState,
        p1_input: InputState,
        p2_input: InputState,
    ) {
        let tick = state.tick;
        state.step(p1_input, p2_input);
        self.frames.push(ReplayFrame {
            tick,
            p1_input,
            p2_input,
        });
        if state.tick.is_multiple_of(SNAPSHOT_INTERVAL) {
            self.snapshots.push(state.clone());
        }
        self.final_hash = state.state_hash();
    }

    /// Reconstructs the exact `MatchState` at `target_tick` using the nearest prior snapshot.
    pub fn seek(&self, target_tick: u32) -> MatchState {
        let clamped_tick = target_tick.min(self.frames.len() as u32);
        let snap_idx = (clamped_tick / SNAPSHOT_INTERVAL) as usize;
        let mut state = self
            .snapshots
            .get(snap_idx)
            .cloned()
            .unwrap_or_else(|| MatchState::new(self.weapon, self.seed));

        while state.tick < clamped_tick {
            let f = self.frames[state.tick as usize];
            state.step(f.p1_input, f.p2_input);
        }
        state
    }

    /// Re-simulates from tick 0 without snapshots and verifies bit-exact `final_hash`.
    pub fn verify_from_scratch(&self) -> bool {
        let mut state = self
            .snapshots
            .first()
            .cloned()
            .unwrap_or_else(|| MatchState::new(self.weapon, self.seed));
        for f in &self.frames {
            state.step(f.p1_input, f.p2_input);
        }
        state.state_hash() == self.final_hash
    }
}
