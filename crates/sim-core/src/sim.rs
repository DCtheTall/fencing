//! Fixed-timestep deterministic match state (`60 Hz` outer ticks, `8` sub-steps = `480 Hz`).

use crate::blade::BladeParams;
use crate::collision::{
    resolve_blade_body_collisions, resolve_blade_collisions, resolve_body_collision, EventKind,
    SimEvent,
};
use crate::fencer::{
    BalanceParams, BoneInstance, FencerState, FormParams, PrismVertex, EN_GARDE_X,
    PISTE_HALF_LENGTH,
};
use crate::input::InputState;
use crate::math::{clamp, splitmix64, Fnv1a64, Vec3};

pub const TICK_RATE_HZ: u32 = 60;
pub const PHYSICS_SUBSTEPS: u32 = 8;
pub const TICK_DT: f64 = 1.0 / (TICK_RATE_HZ as f64);
pub const SUBSTEP_DT: f64 = TICK_DT / (PHYSICS_SUBSTEPS as f64);

/// Brief replay-clarity pause (45 ticks = 0.75 s) on `HALT_CORPS_A_CORPS` before resetting to en garde.
pub const CORPS_A_CORPS_PAUSE_TICKS: u32 = 45;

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

/// Current match/bout phase.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum MatchPhase {
    #[default]
    Fence,
    /// Brief halt pause after `200 ms` corps-à-corps grace window expires without a touch.
    HaltCorpsACorps {
        remaining_ticks: u32,
        halt_mid_x: f64,
    },
}

impl MatchPhase {
    pub fn label(self) -> &'static str {
        match self {
            Self::Fence => "Fence",
            Self::HaltCorpsACorps { .. } => "HALT (Corps-a-Corps)",
        }
    }

    pub fn code(self) -> u8 {
        match self {
            Self::Fence => 0,
            Self::HaltCorpsACorps { .. } => 1,
        }
    }

    pub fn hash_into(self, h: &mut Fnv1a64) {
        h.write_u8(self.code());
        if let Self::HaltCorpsACorps {
            remaining_ticks,
            halt_mid_x,
        } = self
        {
            h.write_u32(remaining_ticks);
            h.write_f64(halt_mid_x);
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
    pub phase: MatchPhase,
    pub params: FormParams,
    pub blade_params: BladeParams,
    pub balance_params: BalanceParams,
    pub fencers: [FencerState; 2],
    /// Elapsed time (seconds) inside the `200 ms` corps-à-corps grace window.
    pub corps_a_corps_timer: f64,
    /// True when body capsules overlapped during the current tick.
    pub in_corps_a_corps: bool,
    /// Strongest collision event emitted during the most recent `60 Hz` tick.
    pub tick_event: Option<SimEvent>,
    /// Most recent collision/halt event across the match (for HUD inspection).
    pub last_contact_event: Option<SimEvent>,
}

impl MatchState {
    pub fn new(weapon: Weapon, seed: u64) -> Self {
        Self::with_params(
            weapon,
            seed,
            FormParams::default(),
            BladeParams::default(),
            BalanceParams::default(),
        )
    }

    pub fn with_params(
        weapon: Weapon,
        seed: u64,
        params: FormParams,
        blade_params: BladeParams,
        balance_params: BalanceParams,
    ) -> Self {
        let rng_state = splitmix64(seed);
        Self {
            seed,
            rng_state,
            weapon,
            tick: 0,
            phase: MatchPhase::Fence,
            params,
            blade_params,
            balance_params,
            fencers: [
                FencerState::new(1.0, -EN_GARDE_X),
                FencerState::new(-1.0, EN_GARDE_X),
            ],
            corps_a_corps_timer: 0.0,
            in_corps_a_corps: false,
            tick_event: None,
            last_contact_event: None,
        }
    }

    pub fn reset(&mut self, seed: u64) {
        let weapon = self.weapon;
        let params = self.params;
        let blade_params = self.blade_params;
        let balance_params = self.balance_params;
        *self = Self::with_params(weapon, seed, params, blade_params, balance_params);
    }

    /// Repositions a fencer cleanly at `x` in en-garde (used by Sandbox target setup).
    pub fn place_fencer(&mut self, idx: usize, x: f64) {
        if idx < 2 {
            let facing = if idx == 0 { 1.0 } else { -1.0 };
            self.fencers[idx] = FencerState::new(facing, x);
            self.corps_a_corps_timer = 0.0;
            self.in_corps_a_corps = false;
            self.phase = MatchPhase::Fence;
        }
    }

    /// Resets both fencers to en-garde centered around `mid_x`, clamped safely inside piste bounds.
    pub fn reset_en_garde_at(&mut self, mid_x: f64) {
        let half_sep = 1.15;
        let safe_mid = clamp(
            mid_x,
            -PISTE_HALF_LENGTH + half_sep + 0.5,
            PISTE_HALF_LENGTH - half_sep - 0.5,
        );
        self.fencers[0] = FencerState::new(1.0, safe_mid - half_sep);
        self.fencers[1] = FencerState::new(-1.0, safe_mid + half_sep);
        self.corps_a_corps_timer = 0.0;
        self.in_corps_a_corps = false;
        self.phase = MatchPhase::Fence;
    }

    /// Advances the match by exactly one `60 Hz` tick (`8` deterministic `480 Hz` sub-steps).
    pub fn step(&mut self, p1_input: InputState, p2_input: InputState) {
        self.tick_event = None;

        // Handle brief corps-à-corps halt pause before resetting to en garde
        if let MatchPhase::HaltCorpsACorps {
            remaining_ticks,
            halt_mid_x,
        } = self.phase
        {
            if remaining_ticks <= 1 {
                self.reset_en_garde_at(halt_mid_x);
            } else {
                self.phase = MatchPhase::HaltCorpsACorps {
                    remaining_ticks: remaining_ticks - 1,
                    halt_mid_x,
                };
            }
            self.tick = self.tick.wrapping_add(1);
            return;
        }

        let mut best_event: Option<SimEvent> = None;
        let mut body_contact_this_tick = false;

        for sub in 0..PHYSICS_SUBSTEPS {
            let salt0 = splitmix64(self.rng_state ^ ((self.tick as u64) << 8) ^ (sub as u64));
            let salt1 = splitmix64(salt0 ^ 0x55AA_55AA_55AA_55AA);
            self.fencers[0].step(
                p1_input,
                &self.params,
                &self.blade_params,
                &self.balance_params,
                salt0,
                SUBSTEP_DT,
            );
            self.fencers[1].step(
                p2_input,
                &self.params,
                &self.blade_params,
                &self.balance_params,
                salt1,
                SUBSTEP_DT,
            );

            let (left, right) = self.fencers.split_at_mut(1);
            let f0 = &mut left[0];
            let f1 = &mut right[0];

            // 1. Soft body capsule separation (corps-à-corps)
            if resolve_body_collision(f0, f1) {
                body_contact_this_tick = true;
            }

            // 2. Swept-capsule blade-on-blade & bell-guard CCD
            if let Some(ev) = resolve_blade_collisions(
                self.tick,
                SUBSTEP_DT,
                f0.facing,
                f0.pose.sword_wrist,
                &mut f0.blade,
                f1.facing,
                f1.pose.sword_wrist,
                &mut f1.blade,
            ) {
                f0.pose.blade_tip = f0.blade.tip();
                f1.pose.blade_tip = f1.blade.tip();
                if best_event
                    .map(|prev| ev.intensity > prev.intensity)
                    .unwrap_or(true)
                {
                    best_event = Some(ev);
                }
            }

            // 3. Swept blade-side vs. opponent body capsules (prevents blades phasing through arms/torso)
            if let Some(ev) = resolve_blade_body_collisions(
                self.tick,
                SUBSTEP_DT,
                f0.facing,
                f0.pose.sword_wrist,
                &mut f0.blade,
                &f1.prev_pose,
                &f1.pose,
                true,
            ) {
                f0.pose.blade_tip = f0.blade.tip();
                if best_event
                    .map(|prev| ev.intensity > prev.intensity)
                    .unwrap_or(true)
                {
                    best_event = Some(ev);
                }
            }
            if let Some(ev) = resolve_blade_body_collisions(
                self.tick,
                SUBSTEP_DT,
                f1.facing,
                f1.pose.sword_wrist,
                &mut f1.blade,
                &f0.prev_pose,
                &f0.pose,
                false,
            ) {
                f1.pose.blade_tip = f1.blade.tip();
                if best_event
                    .map(|prev| ev.intensity > prev.intensity)
                    .unwrap_or(true)
                {
                    best_event = Some(ev);
                }
            }
        }

        // Update 200 ms corps-à-corps grace timer
        let torso_dist = (self.fencers[1].root_x - self.fencers[0].root_x).abs();
        let clinched =
            body_contact_this_tick || (self.corps_a_corps_timer > 0.0 && torso_dist < 0.56);
        self.in_corps_a_corps = clinched;

        if clinched {
            self.corps_a_corps_timer += TICK_DT;
            let grace = self.balance_params.corps_a_corps_grace_secs.max(0.05);
            if self.corps_a_corps_timer >= grace {
                let mid_x = (self.fencers[0].root_x + self.fencers[1].root_x) * 0.5;
                self.phase = MatchPhase::HaltCorpsACorps {
                    remaining_ticks: CORPS_A_CORPS_PAUSE_TICKS,
                    halt_mid_x: mid_x,
                };
                best_event = Some(SimEvent {
                    tick: self.tick,
                    kind: EventKind::CorpsACorpsHalt,
                    pos: Vec3::new(mid_x, 1.05, 0.0),
                    intensity: 5.0,
                    p1_u: 0.0,
                    p2_u: 0.0,
                });
            }
        } else {
            self.corps_a_corps_timer = 0.0;
        }

        self.tick_event = best_event;
        if let Some(ev) = best_event {
            self.last_contact_event = Some(ev);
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
        self.phase.hash_into(&mut h);
        self.params.hash_into(&mut h);
        self.blade_params.hash_into(&mut h);
        self.balance_params.hash_into(&mut h);
        self.fencers[0].hash_into(&mut h);
        self.fencers[1].hash_into(&mut h);
        h.write_f64(self.corps_a_corps_timer);
        h.write_u8(if self.in_corps_a_corps { 1 } else { 0 });
        if let Some(ev) = self.tick_event {
            h.write_u8(1);
            ev.hash_into(&mut h);
        } else {
            h.write_u8(0);
        }
        if let Some(ev) = self.last_contact_event {
            h.write_u8(1);
            ev.hash_into(&mut h);
        } else {
            h.write_u8(0);
        }
        h.finish()
    }
}
