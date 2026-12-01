//! Fixed-timestep deterministic match state (`60 Hz` outer ticks, `8` sub-steps = `480 Hz`).

use crate::fencer::{BoneInstance, FencerState, FormParams, PrismVertex, EN_GARDE_X};
use crate::input::InputState;
use crate::math::{splitmix64, Fnv1a64};

pub const TICK_RATE_HZ: u32 = 60;
pub const PHYSICS_SUBSTEPS: u32 = 8;
pub const TICK_DT: f64 = 1.0 / (TICK_RATE_HZ as f64);
pub const SUBSTEP_DT: f64 = TICK_DT / (PHYSICS_SUBSTEPS as f64);

/// Weapon ruleset identifier (Épée MVP, Foil & Sabre in Phase 7).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Weapon {
    #[default]
    Epee = 0,
    Foil = 1,
    Sabre = 2,
}

impl Weapon {
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Foil,
            2 => Self::Sabre,
            _ => Self::Epee,
        }
    }
}

/// Self-contained, zero-DOM deterministic simulation state.
#[derive(Clone, Debug, PartialEq)]
pub struct MatchState {
    pub seed: u64,
    pub rng_state: u64,
    pub weapon: Weapon,
    pub tick: u32,
    pub params: FormParams,
    pub fencers: [FencerState; 2],
}

impl MatchState {
    pub fn new(weapon: Weapon, seed: u64) -> Self {
        Self::with_params(weapon, seed, FormParams::default())
    }

    pub fn with_params(weapon: Weapon, seed: u64, params: FormParams) -> Self {
        let rng_state = splitmix64(seed);
        Self {
            seed,
            rng_state,
            weapon,
            tick: 0,
            params,
            fencers: [
                FencerState::new(1.0, -EN_GARDE_X),
                FencerState::new(-1.0, EN_GARDE_X),
            ],
        }
    }

    pub fn reset(&mut self, seed: u64) {
        let weapon = self.weapon;
        let params = self.params;
        *self = Self::with_params(weapon, seed, params);
    }

    /// Advances the match by exactly one `60 Hz` tick (`8` deterministic `480 Hz` sub-steps).
    pub fn step(&mut self, p1_input: InputState, p2_input: InputState) {
        for _ in 0..PHYSICS_SUBSTEPS {
            self.fencers[0].step(p1_input, &self.params, SUBSTEP_DT);
            self.fencers[1].step(p2_input, &self.params, SUBSTEP_DT);
        }
        self.tick = self.tick.wrapping_add(1);
    }

    /// Writes all instanced bone segments for both fencers into `out` (clearing `out` first).
    pub fn write_bones(&self, out: &mut Vec<BoneInstance>) {
        out.clear();
        self.fencers[0].write_bones(0, out);
        self.fencers[1].write_bones(1, out);
    }

    /// Writes oriented upside-down trapezoidal torso prism vertices for both fencers (`8` per fencer).
    pub fn write_torso_prisms(&self, out: &mut Vec<PrismVertex>) {
        out.clear();
        self.fencers[0].write_torso_prism(0, out);
        self.fencers[1].write_torso_prism(1, out);
    }

    /// Computes a canonical FNV-1a 64-bit hash over the complete simulation state.
    pub fn state_hash(&self) -> u64 {
        let mut h = Fnv1a64::new();
        h.write_u64(self.seed);
        h.write_u64(self.rng_state);
        h.write_u8(self.weapon as u8);
        h.write_u32(self.tick);
        self.params.hash_into(&mut h);
        self.fencers[0].hash_into(&mut h);
        self.fencers[1].hash_into(&mut h);
        h.finish()
    }
}
