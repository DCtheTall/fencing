//! WebAssembly bindings exposing `sim-core` with zero-copy `BoneInstance` & `PrismVertex` access,
//! Épée bout scoring/lockout, built-in sparring bots, and `.replay.json` export.

use serde::{Deserialize, Serialize};
use sim_core::{
    compute_sparring_input, write_ego_observation, ArmCmd, BalanceParams, BladeFirmness,
    BladeParams, BoneInstance, BoutConfig, EventKind, FootworkCmd, FormParams, GuardLine,
    InputState, MatchState, PrismVertex, ReplayLog, SparringMode, StanceDepth, Weapon,
    DEFAULT_BLADE_SEGMENTS, DEFAULT_FENCER_HEIGHT_M, OBS_DIM,
};
use wasm_bindgen::prelude::*;

/// Compact contact event serialized for WebGPU 3D contact markers & HUD.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ContactEventJs {
    pub tick: u32,
    pub kind: &'static str,
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub intensity: f32,
    pub p1_u: f32,
    pub p2_u: f32,
}

fn event_kind_label(k: EventKind) -> &'static str {
    match k {
        EventKind::BladeContact => "Blade Contact",
        EventKind::BladeBeat => "Blade Beat",
        EventKind::GuardBlock => "Guard Block",
        EventKind::CorpsACorpsHalt => "Corps-a-Corps Halt",
        EventKind::BodyDeflect => "Body Deflect",
        EventKind::TipHit => "Tip Hit",
    }
}

/// Compact 480 Hz Right-of-Way transition event serialized for sequential referee calls.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct RowTransitionJs {
    pub owner: Option<u8>,
    pub reason: &'static str,
}

/// Compact HUD readout serialized to JS once per frame.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct HudSnapshot {
    pub tick: u32,
    pub state_hash: String,
    pub weapon: &'static str,
    pub match_phase: &'static str,
    pub p1_score: u8,
    pub p2_score: u8,
    pub score_limit: u8,
    pub bout_clock_secs: f32,
    pub priority_fencer: Option<u8>,
    pub row_owner: Option<u8>,
    pub row_reason: &'static str,
    pub winner: Option<u8>,
    pub p1_light: bool,
    pub p2_light: bool,
    pub p1_off_target: bool,
    pub p2_off_target: bool,
    pub p1_x: f32,
    pub p1_vx: f32,
    pub p1_hip_y: f32,
    pub p1_stance: &'static str,
    pub p2_stance: &'static str,
    pub p1_stamina: f32,
    pub p2_stamina: f32,
    pub p1_footwork: &'static str,
    pub p1_line: &'static str,
    pub p1_arm_ext: f32,
    pub p1_wrist_pitch_deg: f32,
    pub p1_wrist_yaw_deg: f32,
    pub p1_torque_sat: f32,
    pub p1_tip_speed: f32,
    pub p1_max_bend_deg: f32,
    pub p1_total_bend_deg: f32,
    pub blade_segments: usize,
    pub p1_com_offset: f32,
    pub p1_lunge_mult: f32,
    pub p1_parry_mult: f32,
    pub corps_a_corps_ms: f32,
    pub in_corps_a_corps: bool,
    pub p2_x: f32,
    pub distance: f32,
    pub bone_count: usize,
    pub tick_event: Option<ContactEventJs>,
    pub tick_events: Vec<ContactEventJs>,
    pub row_events: Vec<RowTransitionJs>,
    pub last_contact: Option<ContactEventJs>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ReplayFrameJson {
    tick: u32,
    p1: Vec<i32>,
    p2: Vec<i32>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ReplayFileJson {
    version: String,
    seed: u64,
    weapon: String,
    score_limit: u8,
    bout_duration_secs: f64,
    /// Elastic blade segment count (omitted for the default 4-segment blade).
    #[serde(
        default = "default_blade_segments",
        skip_serializing_if = "is_default_blade_segments"
    )]
    blade_segments: usize,
    #[serde(default, skip_serializing_if = "is_false")]
    p1_left_handed: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    p2_left_handed: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    p1_french_grip: bool,
    #[serde(default, skip_serializing_if = "is_false")]
    p2_french_grip: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    p1_stats: Option<[f64; 6]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    p2_stats: Option<[f64; 6]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    p1_height_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    p2_height_m: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    p1_firmness: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    p2_firmness: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    p1_rest_arc_cm: f64,
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    p2_rest_arc_cm: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    p1_shoe_color: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    p2_shoe_color: Option<[f32; 3]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    p1_gender: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    p2_gender: Option<String>,
    /// Halt-resume half-separation (FIE t.22.5 = `1.75`; omitted in legacy replays -> `1.15`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    halt_resume_half_sep: Option<f64>,
    /// v7 biomechanical footwork momentum, balestra & reprise toggle (omitted in legacy replays -> `false`).
    #[serde(default, alias = "momentum_enabled", skip_serializing_if = "Option::is_none")]
    momentum_enabled: Option<bool>,
    /// Close-quarters sword-arm binds & Prime/Quinte high-shoulder infighting (omitted in legacy replays -> `false`).
    #[serde(default, alias = "infighting_enabled", skip_serializing_if = "Option::is_none")]
    infighting_enabled: Option<bool>,
    /// Slewed infighting pose blends (omitted in pre-smooth `v8.1` replays -> `false`).
    #[serde(default, alias = "infighting_smooth_enabled", skip_serializing_if = "Option::is_none")]
    infighting_smooth_enabled: Option<bool>,
    /// Realistic v2 en-garde & high-line (6/4/3) arm/blade posture (omitted in prior replays -> `false`).
    #[serde(default, alias = "en_garde_v2_enabled", skip_serializing_if = "Option::is_none")]
    en_garde_v2_enabled: Option<bool>,
    /// Relaxed modern v2 off-hand arm poses & organic shoulder rotations (omitted in prior replays -> `false`).
    #[serde(default, alias = "offhand_v2_enabled", skip_serializing_if = "Option::is_none")]
    offhand_v2_enabled: Option<bool>,
    /// v9 persistent bout-scale leg stamina (omitted in pre-v9 replays -> `false`).
    #[serde(default, alias = "persistent_stamina", skip_serializing_if = "Option::is_none")]
    persistent_stamina: Option<bool>,
    /// Lateral leaps with 2 cm max lift, locked airborne velocity, and landing momentum carry (omitted in pre-leap replays -> `false`).
    #[serde(default, alias = "leaps_enabled", skip_serializing_if = "Option::is_none")]
    leaps_enabled: Option<bool>,
    /// Downward coaxial buckle default on straight hits (omitted in prior replays -> `false`).
    #[serde(default, alias = "downward_buckle_enabled", skip_serializing_if = "Option::is_none")]
    downward_buckle_enabled: Option<bool>,
    /// Elevated flèche stamina cost (0.090) & tuned leap cost (0.025) (omitted in pre-v13 replays -> `false`).
    #[serde(default, alias = "high_fleche_cost", skip_serializing_if = "Option::is_none")]
    high_fleche_cost: Option<bool>,
    /// Sticky point-weapon tip anchoring on body touches (omitted in prior replays -> `false`).
    #[serde(default, alias = "sticky_tip_enabled", skip_serializing_if = "Option::is_none")]
    sticky_tip_enabled: Option<bool>,
    /// Footwork v2: flèche windup + post-flèche recovery penalty, variable check-balestra, forward-leap hop chaining (omitted in prior replays -> `false`).
    #[serde(default, alias = "footwork_v2_enabled", skip_serializing_if = "Option::is_none")]
    footwork_v2_enabled: Option<bool>,
    /// Keep non-scoring physics & collision detection active during post-halt coast-down (omitted in prior replays -> `false`).
    #[serde(default, alias = "post_halt_physics_enabled", skip_serializing_if = "Option::is_none")]
    post_halt_physics_enabled: Option<bool>,
    /// Allow `FootworkCmd::Fleche` in Épée & Foil (omitted in prior replays -> `true`).
    #[serde(default, alias = "fleche_enabled", skip_serializing_if = "Option::is_none")]
    fleche_enabled: Option<bool>,
    /// FIE front-foot-behind-en-garde-line start + simultaneous no-touch in-place reset (omitted in prior replays -> `false`).
    #[serde(default, alias = "fie_reset_rules_enabled", skip_serializing_if = "Option::is_none")]
    fie_reset_rules_enabled: Option<bool>,
    final_hash: String,
    scores: [u8; 2],
    frames: Vec<ReplayFrameJson>,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ReplayLoadSummary {
    pub total_ticks: u32,
    pub weapon: String,
    pub blade_segments: usize,
    pub p1_french_grip: bool,
    pub p2_french_grip: bool,
    pub p1_shoe_color: Option<[f32; 3]>,
    pub p2_shoe_color: Option<[f32; 3]>,
    pub p1_gender: Option<String>,
    pub p2_gender: Option<String>,
    pub p1_final_score: u8,
    pub p2_final_score: u8,
    pub expected_hash: String,
    pub computed_hash: String,
    pub hash_verified: bool,
}

fn default_blade_segments() -> usize {
    DEFAULT_BLADE_SEGMENTS
}

fn is_default_blade_segments(n: &usize) -> bool {
    *n == DEFAULT_BLADE_SEGMENTS
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_f64(v: &f64) -> bool {
    v.abs() < 1e-9
}

fn unpack_input(a: &[i32]) -> InputState {
    InputState {
        footwork: FootworkCmd::from_u8(a.first().copied().unwrap_or(0).clamp(0, 6) as u8),
        arm: ArmCmd::from_u8(a.get(1).copied().unwrap_or(0).clamp(0, 2) as u8),
        line: GuardLine::from_u8(a.get(2).copied().unwrap_or(0).clamp(0, 7) as u8),
        wrist_pitch: a.get(3).copied().unwrap_or(0).clamp(-32767, 32767) as i16,
        wrist_yaw: a.get(4).copied().unwrap_or(0).clamp(-32767, 32767) as i16,
        stance: StanceDepth::from_u8(a.get(5).copied().unwrap_or(0).clamp(0, 3) as u8),
    }
}

fn parse_weapon_str(w: &str) -> Weapon {
    match w.to_lowercase().as_str() {
        "foil" => Weapon::Foil,
        "sabre" => Weapon::Sabre,
        _ => Weapon::Epee,
    }
}

#[wasm_bindgen]
pub struct WasmMatch {
    state: MatchState,
    replay: ReplayLog,
    bones: Vec<BoneInstance>,
    torso_verts: Vec<PrismVertex>,
    desired_stances: [StanceDepth; 2],
    fencer_genders: [Option<String>; 2],
}

#[wasm_bindgen]
impl WasmMatch {
    #[wasm_bindgen(constructor)]
    pub fn new(seed: u32) -> Self {
        let state = MatchState::new(Weapon::Epee, seed as u64);
        let replay = ReplayLog::new(&state);
        let mut bones = Vec::with_capacity(64);
        let mut torso_verts = Vec::with_capacity(16);
        state.write_bones(&mut bones);
        state.write_torso_prisms(&mut torso_verts);
        Self {
            state,
            replay,
            bones,
            torso_verts,
            desired_stances: [StanceDepth::Standard; 2],
            fencer_genders: [None, None],
        }
    }

    /// Sets the optional 3D model gender metadata (`"female"` | `"male"`) for fencer `idx` (`0` = P1, `1` = P2)
    /// so exported `.replay.json` files preserve per-fencer 3D model gender.
    pub fn set_fencer_gender(&mut self, idx: usize, gender: Option<String>) {
        if idx < 2 {
            self.fencer_genders[idx] = gender.and_then(|g| {
                let s = g.trim().to_ascii_lowercase();
                if s == "female" || s == "male" {
                    Some(s)
                } else {
                    None
                }
            });
        }
    }

    /// Enables or disables v9 persistent bout-scale leg stamina.
    pub fn set_persistent_stamina(&mut self, enabled: bool) {
        self.state.set_persistent_stamina(enabled);
    }

    /// Enables or disables lateral leaps (`FootworkCmd::Leap`).
    pub fn set_leaps_enabled(&mut self, enabled: bool) {
        self.state.set_leaps_enabled(enabled);
    }

    /// Enables or disables downward coaxial buckle default on straight hits.
    pub fn set_downward_buckle_enabled(&mut self, enabled: bool) {
        self.state.set_downward_buckle_enabled(enabled);
    }

    /// Enables or disables elevated flèche stamina cost (`0.090`) and tuned leap cost (`0.025`).
    pub fn set_high_fleche_cost(&mut self, enabled: bool) {
        self.state.set_high_fleche_cost(enabled);
    }

    /// Enables or disables sticky point-weapon tip anchoring on body touches.
    pub fn set_sticky_tip_enabled(&mut self, enabled: bool) {
        self.state.set_sticky_tip_enabled(enabled);
    }

    /// Enables or disables footwork v2 (flèche windup/penalty, variable check-balestra, forward-leap hop chaining).
    pub fn set_footwork_v2_enabled(&mut self, enabled: bool) {
        self.state.set_footwork_v2_enabled(enabled);
    }

    /// Enables or disables post-halt coast-down physics and collision detection.
    pub fn set_post_halt_physics_enabled(&mut self, enabled: bool) {
        self.state.set_post_halt_physics_enabled(enabled);
    }

    /// Enables or disables flèching (`false` completely blocks `FootworkCmd::Fleche`).
    pub fn set_fleche_enabled(&mut self, enabled: bool) {
        self.state.set_fleche_enabled(enabled);
    }

    /// Enables or disables realistic v2 en-garde & high-line (6/4/3) arm/blade posture.
    pub fn set_en_garde_v2_enabled(&mut self, enabled: bool) {
        self.state.set_en_garde_v2_enabled(enabled);
    }

    /// Enables or disables relaxed modern v2 off-hand arm poses & movement-coupled shoulder rotations.
    pub fn set_offhand_v2_enabled(&mut self, enabled: bool) {
        self.state.set_offhand_v2_enabled(enabled);
    }

    /// Returns whether relaxed modern v2 off-hand arm poses are enabled on the active match.
    pub fn offhand_v2_enabled(&self) -> bool {
        self.state.offhand_v2_enabled
    }

    /// Sets the desired stance depth for fencer `idx` (`0 = Standard`, `1 = Deep`, `2 = High`, `3 = Duck`).
    pub fn set_desired_stance(&mut self, idx: usize, stance: u8) {
        if idx < 2 {
            self.desired_stances[idx] = StanceDepth::from_u8(stance);
        }
    }

    /// Sets fencer `idx` (`0` = P1, `1` = P2) to French grip (`true`) or Pistol grip (`false`) for Épée.
    pub fn set_french_grip(&mut self, idx: usize, enabled: bool) {
        if idx < 2 {
            self.state.set_french_grip(idx, enabled);
            self.state.write_bones(&mut self.bones);
            self.state.write_torso_prisms(&mut self.torso_verts);
        }
    }

    /// Sets and zero-sum-normalizes the 6-stat profile for fencer `idx` (`0` = P1, `1` = P2).
    /// Returns the normalized 6-float array `[torque, whip, speed, dir_speed, burn_eff, regen]`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_fencer_stats(
        &mut self,
        idx: usize,
        max_blade_torque: f64,
        max_whip_force: f64,
        movement_speed: f64,
        direction_change_speed: f64,
        stamina_burn_eff: f64,
        stamina_regen_rate: f64,
    ) -> Vec<f64> {
        let norm = self.state.set_fencer_stats(
            idx,
            [
                max_blade_torque,
                max_whip_force,
                movement_speed,
                direction_change_speed,
                stamina_burn_eff,
                stamina_regen_rate,
            ],
        );
        norm.to_array().to_vec()
    }

    /// Sets physical fencer height in meters (`[1.60, 2.05]`, default `1.80 m`) for fencer `idx`.
    /// Returns the clamped height in meters and refreshes skeleton/torso buffers immediately.
    pub fn set_fencer_height(&mut self, idx: usize, height_m: f64) -> f64 {
        let clamped = self.state.set_fencer_height(idx, height_m);
        self.state.write_bones(&mut self.bones);
        self.state.write_torso_prisms(&mut self.torso_verts);
        clamped
    }

    pub fn reset(&mut self, seed: u32) {
        self.state.reset(seed as u64);
        self.replay = ReplayLog::new(&self.state);
        self.state.write_bones(&mut self.bones);
        self.state.write_torso_prisms(&mut self.torso_verts);
    }

    /// Switches active weapon ruleset (`"epee"`, `"foil"`, `"sabre"`) and resets to tick 0.
    pub fn set_weapon(&mut self, weapon: &str) {
        self.state.set_weapon(parse_weapon_str(weapon));
        self.replay = ReplayLog::new(&self.state);
        self.state.write_bones(&mut self.bones);
        self.state.write_torso_prisms(&mut self.torso_verts);
    }

    /// Returns the active weapon ruleset string (`"epee"`, `"foil"`, `"sabre"`).
    pub fn weapon(&self) -> String {
        match self.state.weapon {
            Weapon::Epee => "epee".to_string(),
            Weapon::Foil => "foil".to_string(),
            Weapon::Sabre => "sabre".to_string(),
        }
    }

    /// Starts a fresh Épée bout with the requested score limit (e.g. 5 or 15) and clock duration.
    pub fn start_bout(&mut self, seed: u32, score_limit: u8, bout_duration_secs: f64) {
        let dur = if bout_duration_secs.is_finite() {
            bout_duration_secs.clamp(0.0, 600.0)
        } else {
            180.0
        };
        self.state.bout_config = BoutConfig {
            score_limit,
            bout_duration_secs: dur,
            ..self.state.bout_config
        };
        self.reset(seed);
    }

    /// Repositions P2 (or P1) at `x` in en-garde (used by Sandbox target setup).
    pub fn place_fencer(&mut self, idx: usize, x: f64) {
        if x.is_finite() {
            let clamped = x.clamp(-6.5, 6.5);
            self.state.place_fencer(idx, clamped);
            self.state.write_bones(&mut self.bones);
            self.state.write_torso_prisms(&mut self.torso_verts);
        }
    }

    /// Updates tunable footwork & form parameters live from the WebGPU Form Sandbox sliders.
    #[allow(clippy::too_many_arguments)]
    pub fn set_form_params(
        &mut self,
        min_step_size: f64,
        max_step_size: f64,
        max_step_hold: f64,
        direction_change_delay: f64,
        lunge_reach: f64,
        lunge_duration: f64,
        recover_duration: f64,
        fleche_speed: f64,
        fleche_duration: f64,
    ) {
        let d = FormParams::default();
        let safe = |v: f64, lo: f64, hi: f64, fallback: f64| -> f64 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let min_step = safe(min_step_size, 0.08, 0.45, d.min_step_size);
        let max_step = safe(max_step_size, min_step, 0.90, d.max_step_size);
        self.state.params = FormParams {
            min_step_size: min_step,
            max_step_size: max_step,
            max_step_hold: safe(max_step_hold, 0.12, 0.60, d.max_step_hold),
            direction_change_delay: safe(
                direction_change_delay,
                0.0,
                0.25,
                d.direction_change_delay,
            ),
            lunge_reach: safe(lunge_reach, 0.3, 1.4, d.lunge_reach),
            lunge_duration: safe(lunge_duration, 0.12, 0.7, d.lunge_duration),
            recover_duration: safe(recover_duration, 0.12, 0.7, d.recover_duration),
            fleche_speed: safe(fleche_speed, 2.0, 8.0, d.fleche_speed),
            fleche_duration: safe(fleche_duration, 0.2, 0.9, d.fleche_duration),
        };
    }

    /// Updates tunable elastic blade & PD wrist torque parameters live from the Blade Sandbox sliders.
    #[allow(clippy::too_many_arguments)]
    pub fn set_blade_params(
        &mut self,
        wrist_kp: f64,
        wrist_kd: f64,
        max_wrist_torque: f64,
        forte_stiffness: f64,
        foible_stiffness_ratio: f64,
        blade_damping: f64,
        whip_coupling: f64,
    ) {
        let d = BladeParams::default();
        let safe = |v: f64, lo: f64, hi: f64, fallback: f64| -> f64 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        self.state.blade_params = BladeParams {
            wrist_kp: safe(wrist_kp, 6.0, 80.0, d.wrist_kp),
            wrist_kd: safe(wrist_kd, 0.3, 8.0, d.wrist_kd),
            max_wrist_torque: safe(max_wrist_torque, 3.0, 35.0, d.max_wrist_torque),
            forte_stiffness: safe(forte_stiffness, 60.0, 450.0, d.forte_stiffness),
            foible_stiffness_ratio: safe(
                foible_stiffness_ratio,
                0.05,
                0.50,
                d.foible_stiffness_ratio,
            ),
            blade_damping: safe(blade_damping, 0.08, 0.95, d.blade_damping),
            whip_coupling: safe(whip_coupling, 0.2, 3.5, d.whip_coupling),
            max_wrist_pitch_up: self.state.blade_params.max_wrist_pitch_up,
            max_wrist_pitch_down: self.state.blade_params.max_wrist_pitch_down,
            max_wrist_yaw: self.state.blade_params.max_wrist_yaw,
            rest_arc_cm: self.state.blade_params.rest_arc_cm,
            // Structural parameter: preserved here, changed only via `set_blade_segments`.
            segments: self.state.blade_params.segments,
        };
    }

    /// Updates FIE-legal blade resting arc height in cm (110 cm reference blade):
    /// `0.0..=1.0` downward for Épée/Foil, `-1.0..=1.0` left/right for Sabre.
    pub fn set_blade_rest_arc(&mut self, rest_arc_cm: f64) {
        let v = if rest_arc_cm.is_finite() { rest_arc_cm } else { 0.0 };
        self.state.blade_params.rest_arc_cm = match self.state.weapon {
            Weapon::Sabre => v.clamp(-1.0, 1.0),
            Weapon::Epee | Weapon::Foil => v.clamp(0.0, 1.0),
        };
    }

    /// Sets fencer `idx` (`0` = P1, `1` = P2) dominant hand (`true` = left-handed Z-reflection).
    pub fn set_handedness(&mut self, idx: usize, left_handed: bool) {
        self.state.set_handedness(idx, left_handed);
        self.state.write_bones(&mut self.bones);
        self.state.write_torso_prisms(&mut self.torso_verts);
    }

    /// Updates tunable per-weapon wrist range-of-motion limits (radians) live from the UI.
    pub fn set_wrist_rom(&mut self, max_pitch_up: f64, max_pitch_down: f64, max_yaw: f64) {
        let d = BladeParams::for_weapon(self.state.weapon);
        let safe = |v: f64, lo: f64, hi: f64, fallback: f64| -> f64 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        self.state.blade_params.max_wrist_pitch_up =
            safe(max_pitch_up, 0.25, 1.55, d.max_wrist_pitch_up);
        self.state.blade_params.max_wrist_pitch_down =
            safe(max_pitch_down, 0.25, 1.45, d.max_wrist_pitch_down);
        self.state.blade_params.max_wrist_yaw = safe(max_yaw, 0.25, 1.50, d.max_wrist_yaw);
    }

    /// Sets the number of elastic blade segments (`1..=32`, default `4`) and restarts the bout
    /// from tick 0 with the current seed (the blade state layout changes).
    pub fn set_blade_segments(&mut self, segments: u32) {
        self.state.set_blade_segments(segments as usize);
        self.replay = ReplayLog::new(&self.state);
        self.state.write_bones(&mut self.bones);
        self.state.write_torso_prisms(&mut self.torso_verts);
    }

    /// Configured number of elastic blade segments.
    pub fn blade_segments(&self) -> u32 {
        self.state.blade_segments() as u32
    }

    /// Updates tunable CoM balance & corps-à-corps parameters live from the Posture Sandbox sliders.
    pub fn set_balance_params(
        &mut self,
        stability_threshold: f64,
        swing_momentum_gain: f64,
        swing_recovery_rate: f64,
        max_penalty: f64,
        corps_a_corps_grace_secs: f64,
    ) {
        let d = BalanceParams::default();
        let safe = |v: f64, lo: f64, hi: f64, fallback: f64| -> f64 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        self.state.balance_params = BalanceParams {
            stability_threshold: safe(stability_threshold, 0.25, 0.90, d.stability_threshold),
            swing_momentum_gain: safe(swing_momentum_gain, 0.01, 0.20, d.swing_momentum_gain),
            swing_recovery_rate: safe(swing_recovery_rate, 1.0, 12.0, d.swing_recovery_rate),
            max_penalty: safe(max_penalty, 0.0, 0.70, d.max_penalty),
            corps_a_corps_grace_secs: safe(
                corps_a_corps_grace_secs,
                0.05,
                0.60,
                d.corps_a_corps_grace_secs,
            ),
        };
    }

    /// Steps the simulation by one `60 Hz` tick with explicit P1 & P2 inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        p1_footwork: u8,
        p1_arm: u8,
        p1_line: u8,
        p1_wrist_pitch: f64,
        p1_wrist_yaw: f64,
        p2_footwork: u8,
        p2_arm: u8,
        p2_line: u8,
        p2_wrist_pitch: f64,
        p2_wrist_yaw: f64,
    ) {
        let i1 = InputState::new(
            FootworkCmd::from_u8(p1_footwork),
            ArmCmd::from_u8(p1_arm),
            GuardLine::from_u8(p1_line),
            p1_wrist_pitch,
            p1_wrist_yaw,
        )
        .with_stance(self.desired_stances[0]);
        let i2 = InputState::new(
            FootworkCmd::from_u8(p2_footwork),
            ArmCmd::from_u8(p2_arm),
            GuardLine::from_u8(p2_line),
            p2_wrist_pitch,
            p2_wrist_yaw,
        )
        .with_stance(self.desired_stances[1]);
        self.replay.record_step(&mut self.state, i1, i2);
        self.state.write_bones(&mut self.bones);
        self.state.write_torso_prisms(&mut self.torso_verts);
    }

    /// Steps the simulation by one `60 Hz` tick with P2 driven by a built-in deterministic sparring bot.
    pub fn step_with_sparring(
        &mut self,
        p1_footwork: u8,
        p1_arm: u8,
        p1_line: u8,
        p1_wrist_pitch: f64,
        p1_wrist_yaw: f64,
        sparring_mode: u8,
    ) {
        let i1 = InputState::new(
            FootworkCmd::from_u8(p1_footwork),
            ArmCmd::from_u8(p1_arm),
            GuardLine::from_u8(p1_line),
            p1_wrist_pitch,
            p1_wrist_yaw,
        )
        .with_stance(self.desired_stances[0]);
        let i2 = compute_sparring_input(&self.state, 1, SparringMode::from_u8(sparring_mode));
        self.replay.record_step(&mut self.state, i1, i2);
        self.state.write_bones(&mut self.bones);
        self.state.write_torso_prisms(&mut self.torso_verts);
    }

    /// Exports the recorded live bout as a compact deterministic `.replay.json` string.
    pub fn export_replay_json(&self) -> String {
        let weapon_str = match self.state.weapon {
            Weapon::Epee => "epee",
            Weapon::Foil => "foil",
            Weapon::Sabre => "sabre",
        };
        let pack = |i: InputState| -> Vec<i32> {
            if i.stance == StanceDepth::Standard {
                vec![
                    i.footwork as i32,
                    i.arm as i32,
                    i.line as i32,
                    i.wrist_pitch as i32,
                    i.wrist_yaw as i32,
                ]
            } else {
                vec![
                    i.footwork as i32,
                    i.arm as i32,
                    i.line as i32,
                    i.wrist_pitch as i32,
                    i.wrist_yaw as i32,
                    i.stance as i32,
                ]
            }
        };
        let frames: Vec<ReplayFrameJson> = self
            .replay
            .frames
            .iter()
            .map(|f| ReplayFrameJson {
                tick: f.tick,
                p1: pack(f.p1_input),
                p2: pack(f.p2_input),
            })
            .collect();
        let file = ReplayFileJson {
            version: "FNC1".to_string(),
            seed: self.state.seed,
            weapon: weapon_str.to_string(),
            score_limit: self.state.bout_config.score_limit,
            bout_duration_secs: self.state.bout_config.bout_duration_secs,
            blade_segments: self.state.blade_segments(),
            p1_left_handed: self.state.handedness[0] < 0.0,
            p2_left_handed: self.state.handedness[1] < 0.0,
            p1_french_grip: self.state.french_grip[0] && self.state.weapon == Weapon::Epee,
            p2_french_grip: self.state.french_grip[1] && self.state.weapon == Weapon::Epee,
            p1_stats: if self.state.fencer_stats[0].is_default() {
                None
            } else {
                Some(self.state.fencer_stats[0].to_array())
            },
            p2_stats: if self.state.fencer_stats[1].is_default() {
                None
            } else {
                Some(self.state.fencer_stats[1].to_array())
            },
            p1_height_m: if (self.state.fencer_heights[0] - DEFAULT_FENCER_HEIGHT_M).abs() <= 1e-9 {
                None
            } else {
                Some(self.state.fencer_heights[0])
            },
            p2_height_m: if (self.state.fencer_heights[1] - DEFAULT_FENCER_HEIGHT_M).abs() <= 1e-9 {
                None
            } else {
                Some(self.state.fencer_heights[1])
            },
            p1_firmness: self.state.fencer_firmness[0].map(|f| f.as_str().to_string()),
            p2_firmness: self.state.fencer_firmness[1].map(|f| f.as_str().to_string()),
            p1_rest_arc_cm: self.state.fencer_blade_overrides[0].map(|b| b.rest_arc_cm).unwrap_or(0.0),
            p2_rest_arc_cm: self.state.fencer_blade_overrides[1].map(|b| b.rest_arc_cm).unwrap_or(0.0),
            p1_shoe_color: None,
            p2_shoe_color: None,
            p1_gender: self.fencer_genders[0].clone(),
            p2_gender: self.fencer_genders[1].clone(),
            halt_resume_half_sep: Some(self.state.halt_resume_half_sep),
            momentum_enabled: Some(self.state.momentum_enabled),
            infighting_enabled: Some(self.state.infighting_enabled),
            infighting_smooth_enabled: Some(self.state.infighting_smooth_enabled),
            en_garde_v2_enabled: Some(self.state.en_garde_v2_enabled),
            offhand_v2_enabled: Some(self.state.offhand_v2_enabled),
            persistent_stamina: Some(self.state.persistent_stamina),
            leaps_enabled: Some(self.state.leaps_enabled),
            downward_buckle_enabled: Some(self.state.downward_buckle_enabled),
            high_fleche_cost: Some(self.state.high_fleche_cost),
            sticky_tip_enabled: Some(self.state.sticky_tip_enabled),
            footwork_v2_enabled: Some(self.state.footwork_v2_enabled),
            post_halt_physics_enabled: Some(self.state.post_halt_physics_enabled),
            fleche_enabled: Some(self.state.fleche_enabled),
            fie_reset_rules_enabled: Some(self.state.fie_reset_rules_enabled),
            final_hash: format!("{:016x}", self.replay.final_hash),
            scores: self.state.scores,
            frames,
        };
        serde_json::to_string(&file).unwrap_or_else(|_| "{}".to_string())
    }

    /// Loads a `.replay.json` (`FNC1`), builds 60-tick snapshots, verifies its FNV-1a hash,
    /// and positions the viewer at tick 0 ready for instant scrubbing.
    pub fn load_replay_json(&mut self, json: &str) -> Result<JsValue, JsValue> {
        let file: ReplayFileJson = serde_json::from_str(json)
            .map_err(|e| JsValue::from_str(&format!("Invalid replay JSON: {e}")))?;

        let mut sim_state = MatchState::with_blade_segments(
            parse_weapon_str(&file.weapon),
            file.seed,
            file.blade_segments,
        );
        // Legacy FNC1 replays without `haltResumeHalfSep` replay bit-identically with 1.15 m half-sep
        sim_state.halt_resume_half_sep = file
            .halt_resume_half_sep
            .filter(|v| v.is_finite() && *v >= 0.5 && *v <= 3.0)
            .unwrap_or(sim_core::sim::LEGACY_HALT_RESUME_HALF_SEP);
        // Legacy pre-v7 replays lacking `momentumEnabled` replay bit-identically with v6 footwork
        sim_state.set_momentum_enabled(file.momentum_enabled.unwrap_or(false));
        // Legacy replays lacking `infightingEnabled` replay bit-identically without sword-arm binds / Prime-Quinte lift
        sim_state.set_infighting_enabled(file.infighting_enabled.unwrap_or(false));
        // Pre-smooth v8.1 replays lacking `infightingSmoothEnabled` replay bit-identically with instant infighting poses
        sim_state.set_infighting_smooth_enabled(file.infighting_smooth_enabled.unwrap_or(false));
        // Prior replays lacking `enGardeV2Enabled` replay bit-identically with legacy en-garde posture
        sim_state.set_en_garde_v2_enabled(file.en_garde_v2_enabled.unwrap_or(false));
        // Prior replays lacking `offhandV2Enabled` replay bit-identically with legacy off-hand arm posture
        sim_state.set_offhand_v2_enabled(file.offhand_v2_enabled.unwrap_or(false));
        // Pre-v9 replays lacking `persistentStamina` replay bit-identically with legacy stamina rates & +10% halt recovery
        sim_state.set_persistent_stamina(file.persistent_stamina.unwrap_or(false));
        // Pre-leap replays lacking `leapsEnabled` replay bit-identically without lateral leaps
        sim_state.set_leaps_enabled(file.leaps_enabled.unwrap_or(false));
        // Prior replays lacking `downwardBuckleEnabled` replay bit-identically with upward buckle fallback
        sim_state.set_downward_buckle_enabled(file.downward_buckle_enabled.unwrap_or(false));
        // Prior replays lacking `highFlecheCost` replay bit-identically with v12 flèche/leap costs
        sim_state.set_high_fleche_cost(file.high_fleche_cost.unwrap_or(false));
        // Prior replays lacking `stickyTipEnabled` replay bit-identically without sticky tip anchoring
        sim_state.set_sticky_tip_enabled(file.sticky_tip_enabled.unwrap_or(false));
        // Prior replays lacking `footworkV2Enabled` replay bit-identically with legacy flèche/balestra/leap
        sim_state.set_footwork_v2_enabled(file.footwork_v2_enabled.unwrap_or(false));
        // Prior replays lacking `postHaltPhysicsEnabled` replay bit-identically with frozen halt pauses
        sim_state.set_post_halt_physics_enabled(file.post_halt_physics_enabled.unwrap_or(false));
        // Prior replays lacking `flecheEnabled` preserve standard flèching (`true`)
        sim_state.set_fleche_enabled(file.fleche_enabled.unwrap_or(true));
        // Prior replays lacking `fieResetRulesEnabled` preserve legacy `±2.0 m` root_x & center simultaneous reset (`false`)
        sim_state.set_fie_reset_rules_enabled(file.fie_reset_rules_enabled.unwrap_or(false));
        if file.p1_left_handed {
            sim_state.set_handedness(0, true);
        }
        if file.p2_left_handed {
            sim_state.set_handedness(1, true);
        }
        if file.p1_french_grip {
            sim_state.set_french_grip(0, true);
        }
        if file.p2_french_grip {
            sim_state.set_french_grip(1, true);
        }
        if let Some(s) = file.p1_stats {
            sim_state.set_fencer_stats(0, s);
        }
        if let Some(s) = file.p2_stats {
            sim_state.set_fencer_stats(1, s);
        }
        if let Some(h) = file.p1_height_m {
            sim_state.set_fencer_height(0, h);
        }
        if let Some(h) = file.p2_height_m {
            sim_state.set_fencer_height(1, h);
        }
        if let Some(ref f) = file.p1_firmness {
            if let Some(firm) = BladeFirmness::from_str_opt(f) {
                sim_state.set_fencer_blade_firmness(0, firm);
            }
        }
        if let Some(ref f) = file.p2_firmness {
            if let Some(firm) = BladeFirmness::from_str_opt(f) {
                sim_state.set_fencer_blade_firmness(1, firm);
            }
        }
        if file.p1_rest_arc_cm.abs() > 1e-6 {
            sim_state.set_fencer_rest_arc(0, file.p1_rest_arc_cm);
        }
        if file.p2_rest_arc_cm.abs() > 1e-6 {
            sim_state.set_fencer_rest_arc(1, file.p2_rest_arc_cm);
        }
        sim_state.bout_config = BoutConfig {
            score_limit: file.score_limit,
            bout_duration_secs: if file.bout_duration_secs.is_finite() {
                file.bout_duration_secs.clamp(0.0, 600.0)
            } else {
                180.0
            },
            ..sim_state.bout_config
        };
        sim_state.bout_clock_secs = sim_state.bout_config.bout_duration_secs;

        let mut log = ReplayLog::new(&sim_state);
        for f in &file.frames {
            log.record_step(&mut sim_state, unpack_input(&f.p1), unpack_input(&f.p2));
        }

        let computed_hash = format!("{:016x}", log.final_hash);
        let hash_verified = computed_hash == file.final_hash;
        let summary = ReplayLoadSummary {
            total_ticks: log.frames.len() as u32,
            weapon: file.weapon,
            blade_segments: sim_state.blade_segments(),
            p1_french_grip: file.p1_french_grip,
            p2_french_grip: file.p2_french_grip,
            p1_shoe_color: file.p1_shoe_color,
            p2_shoe_color: file.p2_shoe_color,
            p1_gender: file.p1_gender.clone(),
            p2_gender: file.p2_gender.clone(),
            p1_final_score: sim_state.scores[0],
            p2_final_score: sim_state.scores[1],
            expected_hash: file.final_hash,
            computed_hash,
            hash_verified,
        };

        self.replay = log;
        self.state = self.replay.seek(0);
        self.state.write_bones(&mut self.bones);
        self.state.write_torso_prisms(&mut self.torso_verts);

        serde_wasm_bindgen::to_value(&summary)
            .map_err(|e| JsValue::from_str(&format!("Summary encode error: {e}")))
    }

    /// Seeks deterministically to `target_tick` in the loaded replay using nearest 60-tick snapshot.
    pub fn seek_replay(&mut self, target_tick: u32) {
        self.state = self.replay.seek(target_tick);
        self.state.write_bones(&mut self.bones);
        self.state.write_torso_prisms(&mut self.torso_verts);
    }

    /// Total ticks available in the current replay log.
    pub fn replay_total_ticks(&self) -> u32 {
        self.replay.frames.len() as u32
    }

    /// Returns the 71-float ego-centric observation vector for fencer `idx` (`0` = P1, `1` = P2)
    /// so external neural bots (`v7`, `v6.1`, `v5.2`, `v4.5`) can run live against the WASM sim.
    pub fn ego_observation(&self, idx: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; OBS_DIM];
        if idx < 2 {
            write_ego_observation(&self.state, idx, &mut out);
        }
        out
    }

    /// Updates bout score limit (e.g. `5` pool / `15` DE / `99` free practice) and duration (seconds).
    pub fn set_bout_config(&mut self, score_limit: u8, bout_duration_secs: f64) {
        self.state.bout_config.score_limit = score_limit.max(1);
        self.state.bout_config.bout_duration_secs = if bout_duration_secs.is_finite() {
            bout_duration_secs.clamp(0.0, 600.0)
        } else {
            180.0
        };
        self.state.bout_clock_secs = self.state.bout_config.bout_duration_secs;
    }

    /// Raw pointer to the contiguous `BoneInstance` array in WASM linear memory (`8 * f32` per bone).
    pub fn bones_ptr(&self) -> *const f32 {
        self.bones.as_ptr() as *const f32
    }

    /// Number of `BoneInstance` records currently populated.
    pub fn bones_count(&self) -> usize {
        self.bones.len()
    }

    /// Number of `f32` scalars in the `BoneInstance` buffer (`bones_count() * 8`).
    pub fn bones_f32_len(&self) -> usize {
        self.bones.len() * 8
    }

    /// Raw pointer to the contiguous `PrismVertex` torso array (`4 * f32` per vertex, 8 vertices per fencer).
    pub fn torso_verts_ptr(&self) -> *const f32 {
        self.torso_verts.as_ptr() as *const f32
    }

    /// Number of `f32` scalars in the torso prism buffer (`torso_verts.len() * 4`).
    pub fn torso_verts_f32_len(&self) -> usize {
        self.torso_verts.len() * 4
    }

    /// Number of torso prisms (`torso_verts.len() / 8`).
    pub fn torso_count(&self) -> usize {
        self.torso_verts.len() / 8
    }

    pub fn tick(&self) -> u32 {
        self.state.tick
    }

    pub fn state_hash_hex(&self) -> String {
        format!("{:016x}", self.state.state_hash())
    }

    pub fn hud_snapshot(&self) -> JsValue {
        let p1 = &self.state.fencers[0];
        let p2 = &self.state.fencers[1];
        let rad_to_deg = 180.0 / core::f64::consts::PI;
        let map_ev = |ev: sim_core::SimEvent| ContactEventJs {
            tick: ev.tick,
            kind: event_kind_label(ev.kind),
            x: ev.pos.x as f32,
            y: ev.pos.y as f32,
            z: ev.pos.z as f32,
            intensity: ev.intensity as f32,
            p1_u: ev.p1_u as f32,
            p2_u: ev.p2_u as f32,
        };
        let weapon = match self.state.weapon {
            Weapon::Epee => "epee",
            Weapon::Foil => "foil",
            Weapon::Sabre => "sabre",
        };
        let match_phase = self.state.phase_label();
        let has_row = matches!(self.state.weapon, Weapon::Foil | Weapon::Sabre);
        let row_owner = if has_row {
            self.state.foil_row.owner.as_idx().map(|i| i as u8)
        } else {
            None
        };
        let row_reason = if has_row {
            self.state.foil_row.reason.label()
        } else {
            "Neutral"
        };
        let snap = HudSnapshot {
            tick: self.state.tick,
            state_hash: self.state_hash_hex(),
            weapon,
            match_phase,
            p1_score: self.state.scores[0],
            p2_score: self.state.scores[1],
            score_limit: self.state.bout_config.score_limit,
            bout_clock_secs: self.state.bout_clock_secs as f32,
            priority_fencer: self.state.priority_fencer,
            row_owner,
            row_reason,
            winner: self.state.winner(),
            p1_light: self.state.scoring_lights[0],
            p2_light: self.state.scoring_lights[1],
            p1_off_target: self.state.off_target_lights[0],
            p2_off_target: self.state.off_target_lights[1],
            p1_x: p1.root_x as f32,
            p1_vx: p1.root_vx as f32,
            p1_hip_y: p1.hip_y as f32,
            p1_stance: p1.stance.label(),
            p2_stance: p2.stance.label(),
            p1_stamina: p1.leg_stamina as f32,
            p2_stamina: p2.leg_stamina as f32,
            p1_footwork: p1.footwork.label(),
            p1_line: p1.guard_line.label(),
            p1_arm_ext: p1.arm_extension as f32,
            p1_wrist_pitch_deg: (p1.blade.root_pitch * rad_to_deg) as f32,
            p1_wrist_yaw_deg: (p1.blade.root_yaw * rad_to_deg) as f32,
            p1_torque_sat: p1.blade.torque_saturation as f32,
            p1_tip_speed: p1.blade.tip_speed as f32,
            p1_max_bend_deg: (p1.blade.max_bend_angle * rad_to_deg) as f32,
            p1_total_bend_deg: (p1.blade.total_bend_angle * rad_to_deg) as f32,
            blade_segments: self.state.blade_segments(),
            p1_com_offset: p1.com_offset_ratio as f32,
            p1_lunge_mult: p1.lunge_mult as f32,
            p1_parry_mult: p1.parry_mult as f32,
            corps_a_corps_ms: (self.state.corps_a_corps_timer * 1000.0) as f32,
            in_corps_a_corps: self.state.in_corps_a_corps,
            p2_x: p2.root_x as f32,
            distance: (p2.root_x - p1.root_x).abs() as f32,
            bone_count: self.bones.len(),
            tick_event: self.state.tick_event.map(map_ev),
            tick_events: self.state.tick_events.iter().copied().map(map_ev).collect(),
            row_events: if has_row {
                self.state
                    .row_events
                    .iter()
                    .map(|e| RowTransitionJs {
                        owner: e.owner.as_idx().map(|i| i as u8),
                        reason: e.reason.label(),
                    })
                    .collect()
            } else {
                Vec::new()
            },
            last_contact: self.state.last_contact_event.map(map_ev),
        };
        serde_wasm_bindgen::to_value(&snap).unwrap_or(JsValue::NULL)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wasm_match_zero_copy_buffer_and_replay_export() {
        let mut m = WasmMatch::new(42);
        assert_eq!(m.bones_count(), 42); // 40 base bones + 2 Épée base guard rings
        assert_eq!(m.bones_f32_len(), 336);
        assert!(!m.bones_ptr().is_null());
        assert_eq!(m.torso_count(), 2);
        assert_eq!(m.torso_verts_f32_len(), 64);
        assert!(!m.torso_verts_ptr().is_null());

        let h0 = m.state_hash_hex();
        m.step_with_sparring(1, 1, 0, 0.2, -0.1, 1);
        assert_eq!(m.tick(), 1);
        assert_ne!(m.state_hash_hex(), h0);

        let json = m.export_replay_json();
        assert!(json.contains("\"version\":\"FNC1\""));
        assert!(json.contains("\"weapon\":\"epee\""));
        // Default 4-segment replays keep the original FNC1 schema (no bladeSegments key).
        assert!(!json.contains("bladeSegments"));
    }

    #[test]
    fn wasm_match_ten_segment_blade_bones_and_replay() {
        let mut m = WasmMatch::new(42);
        m.set_blade_segments(10);
        assert_eq!(m.blade_segments(), 10);
        // 42 default Épée bones (incl. 2 wider base guard rings) + 6 extra blade segments per fencer
        assert_eq!(m.bones_count(), 54);
        for _ in 0..120 {
            m.step_with_sparring(1, 1, 0, 0.2, -0.1, 2);
        }
        let json = m.export_replay_json();
        assert!(json.contains("\"bladeSegments\":10"));
        // Replaying the recorded log reproduces the live 10-segment state bit-exactly.
        assert_eq!(
            format!("{:016x}", m.replay.seek(120).state_hash()),
            m.state_hash_hex()
        );
        assert!(m.replay.verify_from_scratch());
    }

    #[test]
    fn fie_halt_resume_distance_new_vs_legacy_replay() {
        // 1. All new sims default to FIE t.22.5 halt-resume distance (1.75 m half-sep -> 3.50 m)
        let m = WasmMatch::new(77);
        assert!((m.state.halt_resume_half_sep - sim_core::sim::FIE_HALT_RESUME_HALF_SEP).abs() < 1e-9);
        let new_json = m.export_replay_json();
        assert!(new_json.contains("\"haltResumeHalfSep\":1.75"));

        // 2. Prior FNC1 replays (omitting `haltResumeHalfSep`) deserialize with correction OFF (legacy 1.15 m)
        let legacy_json = new_json.replace("\"haltResumeHalfSep\":1.75,", "");
        assert!(!legacy_json.contains("haltResumeHalfSep"));
        let parsed: ReplayFileJson = serde_json::from_str(&legacy_json).unwrap();
        let resolved = parsed
            .halt_resume_half_sep
            .unwrap_or(sim_core::sim::LEGACY_HALT_RESUME_HALF_SEP);
        assert!((resolved - sim_core::sim::LEGACY_HALT_RESUME_HALF_SEP).abs() < 1e-9);
    }

    #[test]
    fn v7_momentum_enabled_new_vs_legacy_replay() {
        // 1. New v7+ matches default to momentum_enabled = true and serialize it in replay JSON
        let m = WasmMatch::new(88);
        assert!(m.state.momentum_enabled);
        let new_json = m.export_replay_json();
        assert!(new_json.contains("\"momentumEnabled\":true"));

        // 2. Legacy pre-v7 replays lacking `momentumEnabled` default to momentum_enabled = false
        let legacy_json = new_json.replace("\"momentumEnabled\":true,", "");
        assert!(!legacy_json.contains("momentumEnabled"));
        let parsed: ReplayFileJson = serde_json::from_str(&legacy_json).unwrap();
        assert_eq!(parsed.momentum_enabled.unwrap_or(false), false);

        // 3. Snake-case alias `"momentum_enabled": true` is also accepted
        let snake_json = new_json.replace("\"momentumEnabled\":true", "\"momentum_enabled\":true");
        let parsed_snake: ReplayFileJson = serde_json::from_str(&snake_json).unwrap();
        assert_eq!(parsed_snake.momentum_enabled, Some(true));

        // 4. Infighting flag: new replays serialize `"infightingEnabled":true`, omitted defaults to `false`
        assert!(m.state.infighting_enabled);
        assert!(new_json.contains("\"infightingEnabled\":true"));
        let legacy_inf_json = new_json.replace("\"infightingEnabled\":true,", "");
        assert!(!legacy_inf_json.contains("infightingEnabled"));
        let parsed_leg_inf: ReplayFileJson = serde_json::from_str(&legacy_inf_json).unwrap();
        assert_eq!(parsed_leg_inf.infighting_enabled.unwrap_or(false), false);
    }
}
