//! High-throughput PyO3 + Rayon parallel fencing simulation manager (`ParallelFencingEnv`).
//!
//! Releases the Python GIL during parallel Rayon stepping and returns zero-copy NumPy arrays
//! with 51-float ego-centric perspective-mirrored observations per fencer.

use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use serde::Serialize;
use sim_core::math::splitmix64;
use sim_core::{
    write_ego_observation, ArmCmd, BladeFirmness, BladeParams, BoutConfig, FencerStats,
    FootworkCmd, GuardLine, InputState, MatchPhase, MatchState, ReplayLog, StanceDepth, Weapon,
    DEFAULT_BLADE_SEGMENTS, DEFAULT_FENCER_HEIGHT_M, MAX_BLADE_SEGMENTS, MIN_BLADE_SEGMENTS,
    OBS_DIM,
};

#[inline]
const fn env_episode_seed(base_seed: u64, env_idx: usize, episode: u64) -> u64 {
    splitmix64(splitmix64(base_seed ^ (env_idx as u64)) ^ episode)
}

fn parse_weapon(name: &str) -> PyResult<Weapon> {
    match name.to_lowercase().as_str() {
        "epee" => Ok(Weapon::Epee),
        "foil" => Ok(Weapon::Foil),
        "sabre" => Ok(Weapon::Sabre),
        other => Err(PyValueError::new_err(format!(
            "unknown weapon '{other}'; expected 'epee', 'foil', or 'sabre'"
        ))),
    }
}

fn weapon_name(w: Weapon) -> &'static str {
    match w {
        Weapon::Epee => "epee",
        Weapon::Foil => "foil",
        Weapon::Sabre => "sabre",
    }
}

fn decode_action(row: &[f32]) -> InputState {
    let fw = row[0].round().clamp(0.0, 6.0) as u8;
    let arm = row[1].round().clamp(0.0, 2.0) as u8;
    let line = row[2].round().clamp(0.0, 7.0) as u8;
    let pitch = if row[3].is_finite() {
        row[3] as f64
    } else {
        0.0
    };
    let yaw = if row[4].is_finite() {
        row[4] as f64
    } else {
        0.0
    };
    let stance = if row.len() >= 6 && row[5].is_finite() {
        StanceDepth::from_u8(row[5].round().clamp(0.0, 3.0) as u8)
    } else {
        StanceDepth::Standard
    };
    InputState::new(
        FootworkCmd::from_u8(fw),
        ArmCmd::from_u8(arm),
        GuardLine::from_u8(line),
        pitch,
        yaw,
    )
    .with_stance(stance)
}

fn is_default_blade_segments(n: &usize) -> bool {
    *n == DEFAULT_BLADE_SEGMENTS
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReplayFrameJson {
    tick: u32,
    p1: Vec<i32>,
    p2: Vec<i32>,
}

fn is_false(b: &bool) -> bool {
    !*b
}

fn is_zero_f64(v: &f64) -> bool {
    v.abs() < 1e-9
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ReplayFileJson {
    version: &'static str,
    seed: u64,
    weapon: &'static str,
    score_limit: u8,
    bout_duration_secs: f64,
    /// Elastic blade segment count (omitted for the default 4-segment blade).
    #[serde(skip_serializing_if = "is_default_blade_segments")]
    blade_segments: usize,
    #[serde(skip_serializing_if = "is_false")]
    p1_left_handed: bool,
    #[serde(skip_serializing_if = "is_false")]
    p2_left_handed: bool,
    #[serde(skip_serializing_if = "is_false")]
    p1_french_grip: bool,
    #[serde(skip_serializing_if = "is_false")]
    p2_french_grip: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    p1_stats: Option<[f64; 6]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p2_stats: Option<[f64; 6]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p1_height_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p2_height_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p1_firmness: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p2_firmness: Option<&'static str>,
    #[serde(skip_serializing_if = "is_zero_f64")]
    p1_rest_arc_cm: f64,
    #[serde(skip_serializing_if = "is_zero_f64")]
    p2_rest_arc_cm: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    p1_shoe_color: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p2_shoe_color: Option<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p1_gender: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    p2_gender: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    halt_resume_half_sep: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    momentum_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    infighting_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    infighting_smooth_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    persistent_stamina: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    leaps_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    downward_buckle_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    high_fleche_cost: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    sticky_tip_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    footwork_v2_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    post_halt_physics_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fleche_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    en_garde_v2_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    offhand_v2_enabled: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fie_reset_rules_enabled: Option<bool>,
    final_hash: String,
    scores: [u8; 2],
    frames: Vec<ReplayFrameJson>,
}

struct EnvSlot {
    state: MatchState,
    replay: ReplayLog,
    episode: u64,
}

/// Vectorized Rayon-parallel fencing simulation environment.
#[pyclass]
pub struct ParallelFencingEnv {
    slots: Vec<EnvSlot>,
    num_envs: usize,
    weapon: Weapon,
    base_seed: u64,
    bout_config: BoutConfig,
    auto_reset: bool,
    record_replays: bool,
    blade_segments: usize,
    blade_params: BladeParams,
    handedness: [bool; 2],
    french_grip: [bool; 2],
    fencer_stats: [FencerStats; 2],
    fencer_heights: [f64; 2],
    fencer_firmness: [Option<BladeFirmness>; 2],
    fencer_rest_arc: [f64; 2],
    shoe_colors: [Option<[f32; 3]>; 2],
    fencer_genders: [Option<String>; 2],
    momentum_enabled: bool,
    infighting_enabled: bool,
    persistent_stamina: bool,
    leaps_enabled: bool,
    downward_buckle_enabled: bool,
    high_fleche_cost: bool,
    sticky_tip_enabled: bool,
    footwork_v2_enabled: bool,
    post_halt_physics_enabled: bool,
    fleche_enabled: bool,
    en_garde_v2_enabled: bool,
    offhand_v2_enabled: bool,
}

#[pymethods]
impl ParallelFencingEnv {
    #[new]
    #[pyo3(signature = (
        num_envs = 1,
        weapon = "epee",
        seed = 42,
        score_limit = 5,
        bout_duration_secs = 180.0,
        auto_reset = false,
        record_replays = false,
        blade_segments = DEFAULT_BLADE_SEGMENTS,
        max_wrist_pitch_up = None,
        max_wrist_pitch_down = None,
        max_wrist_yaw = None,
        p1_left_handed = false,
        p2_left_handed = false,
        p1_french_grip = false,
        p2_french_grip = false,
        p1_stats = None,
        p2_stats = None,
        p1_firmness = None,
        p2_firmness = None,
        p1_rest_arc_cm = 0.0,
        p2_rest_arc_cm = 0.0,
        p1_shoe_color = None,
        p2_shoe_color = None,
        p1_height_m = DEFAULT_FENCER_HEIGHT_M,
        p2_height_m = DEFAULT_FENCER_HEIGHT_M,
        p1_gender = None,
        p2_gender = None,
        momentum_enabled = true,
        infighting_enabled = true,
        persistent_stamina = true,
        leaps_enabled = true,
        downward_buckle_enabled = true,
        high_fleche_cost = true,
        sticky_tip_enabled = true,
        footwork_v2_enabled = true,
        post_halt_physics_enabled = true,
        fleche_enabled = false,
        en_garde_v2_enabled = false,
        offhand_v2_enabled = false
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        num_envs: usize,
        weapon: &str,
        seed: u64,
        score_limit: u8,
        bout_duration_secs: f64,
        auto_reset: bool,
        record_replays: bool,
        blade_segments: usize,
        max_wrist_pitch_up: Option<f64>,
        max_wrist_pitch_down: Option<f64>,
        max_wrist_yaw: Option<f64>,
        p1_left_handed: bool,
        p2_left_handed: bool,
        p1_french_grip: bool,
        p2_french_grip: bool,
        p1_stats: Option<[f64; 6]>,
        p2_stats: Option<[f64; 6]>,
        p1_firmness: Option<&str>,
        p2_firmness: Option<&str>,
        p1_rest_arc_cm: f64,
        p2_rest_arc_cm: f64,
        p1_shoe_color: Option<[f32; 3]>,
        p2_shoe_color: Option<[f32; 3]>,
        p1_height_m: f64,
        p2_height_m: f64,
        p1_gender: Option<&str>,
        p2_gender: Option<&str>,
        momentum_enabled: bool,
        infighting_enabled: bool,
        persistent_stamina: bool,
        leaps_enabled: bool,
        downward_buckle_enabled: bool,
        high_fleche_cost: bool,
        sticky_tip_enabled: bool,
        footwork_v2_enabled: bool,
        post_halt_physics_enabled: bool,
        fleche_enabled: bool,
        en_garde_v2_enabled: bool,
        offhand_v2_enabled: bool,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        if !(MIN_BLADE_SEGMENTS..=MAX_BLADE_SEGMENTS).contains(&blade_segments) {
            return Err(PyValueError::new_err(format!(
                "blade_segments must be in {MIN_BLADE_SEGMENTS}..={MAX_BLADE_SEGMENTS}, got {blade_segments}"
            )));
        }
        let w = parse_weapon(weapon)?;
        let bout_config = BoutConfig {
            score_limit,
            bout_duration_secs: if bout_duration_secs.is_finite() {
                bout_duration_secs.clamp(0.0, 600.0)
            } else {
                180.0
            },
            ..BoutConfig::default()
        };
        let mut blade_params = BladeParams::for_weapon(w);
        blade_params.segments = blade_segments;
        if let Some(v) = max_wrist_pitch_up {
            if v.is_finite() {
                blade_params.max_wrist_pitch_up = v.clamp(0.25, 1.55);
            }
        }
        if let Some(v) = max_wrist_pitch_down {
            if v.is_finite() {
                blade_params.max_wrist_pitch_down = v.clamp(0.25, 1.45);
            }
        }
        if let Some(v) = max_wrist_yaw {
            if v.is_finite() {
                blade_params.max_wrist_yaw = v.clamp(0.25, 1.50);
            }
        }
        let fencer_stats = [
            p1_stats.map(FencerStats::normalized).unwrap_or_default(),
            p2_stats.map(FencerStats::normalized).unwrap_or_default(),
        ];
        let fencer_heights = [p1_height_m, p2_height_m];
        let fencer_firmness = [
            p1_firmness.and_then(BladeFirmness::from_str_opt),
            p2_firmness.and_then(BladeFirmness::from_str_opt),
        ];
        let fencer_rest_arc = [p1_rest_arc_cm, p2_rest_arc_cm];
        let mut slots = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let s = env_episode_seed(seed, i, 0);
            let mut st = MatchState::with_blade_segments(w, s, blade_segments);
            st.blade_params = blade_params;
            st.bout_config = bout_config;
            st.bout_clock_secs = bout_config.bout_duration_secs;
            st.set_momentum_enabled(momentum_enabled);
            st.set_infighting_enabled(infighting_enabled);
            st.set_persistent_stamina(persistent_stamina);
            st.set_leaps_enabled(leaps_enabled);
            st.set_downward_buckle_enabled(downward_buckle_enabled);
            st.set_high_fleche_cost(high_fleche_cost);
            st.set_sticky_tip_enabled(sticky_tip_enabled);
            st.set_footwork_v2_enabled(footwork_v2_enabled);
            st.set_post_halt_physics_enabled(post_halt_physics_enabled);
            st.set_fleche_enabled(fleche_enabled);
            st.set_en_garde_v2_enabled(en_garde_v2_enabled);
            st.set_offhand_v2_enabled(offhand_v2_enabled);
            if p1_left_handed {
                st.set_handedness(0, true);
            }
            if p2_left_handed {
                st.set_handedness(1, true);
            }
            if p1_french_grip {
                st.set_french_grip(0, true);
            }
            if p2_french_grip {
                st.set_french_grip(1, true);
            }
            if !fencer_stats[0].is_default() {
                st.set_fencer_stats(0, fencer_stats[0].to_array());
            }
            if !fencer_stats[1].is_default() {
                st.set_fencer_stats(1, fencer_stats[1].to_array());
            }
            if (fencer_heights[0] - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
                st.set_fencer_height(0, fencer_heights[0]);
            }
            if (fencer_heights[1] - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
                st.set_fencer_height(1, fencer_heights[1]);
            }
            if let Some(f) = fencer_firmness[0] {
                st.set_fencer_blade_firmness(0, f);
            }
            if let Some(f) = fencer_firmness[1] {
                st.set_fencer_blade_firmness(1, f);
            }
            if fencer_rest_arc[0].abs() > 1e-6 {
                st.set_fencer_rest_arc(0, fencer_rest_arc[0]);
            }
            if fencer_rest_arc[1].abs() > 1e-6 {
                st.set_fencer_rest_arc(1, fencer_rest_arc[1]);
            }
            let replay = ReplayLog::new(&st);
            slots.push(EnvSlot {
                state: st,
                replay,
                episode: 0,
            });
        }
        let parse_gender = |g: Option<&str>| -> PyResult<Option<String>> {
            match g.map(|s| s.trim().to_ascii_lowercase()) {
                None => Ok(None),
                Some(ref s) if s.is_empty() => Ok(None),
                Some(ref s) if s == "female" || s == "male" => Ok(Some(s.clone())),
                Some(other) => Err(PyValueError::new_err(format!(
                    "unknown fencer gender '{other}' (expected 'female', 'male', or None)"
                ))),
            }
        };
        let fencer_genders = [parse_gender(p1_gender)?, parse_gender(p2_gender)?];

        Ok(Self {
            slots,
            num_envs,
            weapon: w,
            base_seed: seed,
            bout_config,
            auto_reset,
            record_replays,
            blade_segments,
            blade_params,
            handedness: [p1_left_handed, p2_left_handed],
            french_grip: [p1_french_grip, p2_french_grip],
            fencer_stats,
            fencer_heights,
            fencer_firmness,
            fencer_rest_arc,
            shoe_colors: [p1_shoe_color, p2_shoe_color],
            fencer_genders,
            momentum_enabled,
            infighting_enabled,
            persistent_stamina,
            leaps_enabled,
            downward_buckle_enabled,
            high_fleche_cost,
            sticky_tip_enabled,
            footwork_v2_enabled,
            post_halt_physics_enabled,
            fleche_enabled,
            en_garde_v2_enabled,
            offhand_v2_enabled,
        })
    }

    /// Number of elastic blade segments per fencer (default `4`).
    #[getter]
    fn blade_segments(&self) -> usize {
        self.blade_segments
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.num_envs
    }

    #[getter]
    fn obs_dim(&self) -> usize {
        OBS_DIM
    }

    /// Resets all parallel environments and returns ego-centric obs `(num_envs, 2, OBS_DIM)`.
    fn reset<'py>(&mut self, py: Python<'py>) -> Bound<'py, PyArray3<f32>> {
        let mut obs = vec![0.0_f32; self.num_envs * 2 * OBS_DIM];
        let base_seed = self.base_seed;
        let weapon = self.weapon;
        let cfg = self.bout_config;
        let blade_segments = self.blade_segments;
        let blade_params = self.blade_params;
        let handedness = self.handedness;
        let french_grip = self.french_grip;
        let fencer_stats = self.fencer_stats;
        let fencer_heights = self.fencer_heights;
        let fencer_firmness = self.fencer_firmness;
        let fencer_rest_arc = self.fencer_rest_arc;
        let momentum_enabled = self.momentum_enabled;
        let infighting_enabled = self.infighting_enabled;
        let persistent_stamina = self.persistent_stamina;
        let leaps_enabled = self.leaps_enabled;
        let downward_buckle_enabled = self.downward_buckle_enabled;
        let high_fleche_cost = self.high_fleche_cost;
        let sticky_tip_enabled = self.sticky_tip_enabled;
        let footwork_v2_enabled = self.footwork_v2_enabled;
        let post_halt_physics_enabled = self.post_halt_physics_enabled;
        let fleche_enabled = self.fleche_enabled;
        let en_garde_v2_enabled = self.en_garde_v2_enabled;
        let offhand_v2_enabled = self.offhand_v2_enabled;

        py.detach(|| {
            self.slots
                .par_iter_mut()
                .zip(obs.par_chunks_exact_mut(2 * OBS_DIM))
                .enumerate()
                .for_each(|(idx, (slot, out_env))| {
                    slot.episode = slot.episode.wrapping_add(1);
                    let s = env_episode_seed(base_seed, idx, slot.episode);
                    let mut st = MatchState::with_blade_segments(weapon, s, blade_segments);
                    st.blade_params = blade_params;
                    st.bout_config = cfg;
                    st.bout_clock_secs = cfg.bout_duration_secs;
                    st.set_momentum_enabled(momentum_enabled);
            st.set_infighting_enabled(infighting_enabled);
            st.set_persistent_stamina(persistent_stamina);
            st.set_leaps_enabled(leaps_enabled);
            st.set_downward_buckle_enabled(downward_buckle_enabled);
            st.set_high_fleche_cost(high_fleche_cost);
            st.set_sticky_tip_enabled(sticky_tip_enabled);
            st.set_footwork_v2_enabled(footwork_v2_enabled);
            st.set_post_halt_physics_enabled(post_halt_physics_enabled);
            st.set_fleche_enabled(fleche_enabled);
            st.set_en_garde_v2_enabled(en_garde_v2_enabled);
            st.set_offhand_v2_enabled(offhand_v2_enabled);
                    if handedness[0] {
                        st.set_handedness(0, true);
                    }
                    if handedness[1] {
                        st.set_handedness(1, true);
                    }
                    if french_grip[0] {
                        st.set_french_grip(0, true);
                    }
                    if french_grip[1] {
                        st.set_french_grip(1, true);
                    }
                    if !fencer_stats[0].is_default() {
                        st.set_fencer_stats(0, fencer_stats[0].to_array());
                    }
                    if !fencer_stats[1].is_default() {
                        st.set_fencer_stats(1, fencer_stats[1].to_array());
                    }
                    if (fencer_heights[0] - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
                        st.set_fencer_height(0, fencer_heights[0]);
                    }
                    if (fencer_heights[1] - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
                        st.set_fencer_height(1, fencer_heights[1]);
                    }
                    if let Some(f) = fencer_firmness[0] {
                        st.set_fencer_blade_firmness(0, f);
                    }
                    if let Some(f) = fencer_firmness[1] {
                        st.set_fencer_blade_firmness(1, f);
                    }
                    if fencer_rest_arc[0].abs() > 1e-6 {
                        st.set_fencer_rest_arc(0, fencer_rest_arc[0]);
                    }
                    if fencer_rest_arc[1].abs() > 1e-6 {
                        st.set_fencer_rest_arc(1, fencer_rest_arc[1]);
                    }
                    slot.replay = ReplayLog::new(&st);
                    slot.state = st;
                    write_ego_observation(&slot.state, 0, &mut out_env[0..OBS_DIM]);
                    write_ego_observation(&slot.state, 1, &mut out_env[OBS_DIM..2 * OBS_DIM]);
                });
        });

        let arr = numpy::ndarray::Array3::from_shape_vec((self.num_envs, 2, OBS_DIM), obs)
            .expect("valid obs shape");
        arr.into_pyarray(py)
    }

    /// Steps all parallel environments with `actions` of shape `(num_envs, 2, 5)` or `(num_envs, 2, 6)`.
    /// Returns `(obs, rewards, dones, info)`.
    #[allow(clippy::type_complexity)]
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray3<'py, f32>,
    ) -> PyResult<(
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyDict>,
    )> {
        let shape = actions.shape();
        let act_dim = if shape.len() == 3
            && shape[0] == self.num_envs
            && shape[1] == 2
            && (shape[2] == 5 || shape[2] == 6)
        {
            shape[2]
        } else {
            return Err(PyValueError::new_err(format!(
                "expected actions shape ({}, 2, 5) or ({}, 2, 6), got {:?}",
                self.num_envs, self.num_envs, shape
            )));
        };

        let act_slice = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions array must be contiguous C-order float32"))?;

        let mut obs = vec![0.0_f32; self.num_envs * 2 * OBS_DIM];
        let mut rewards = vec![0.0_f32; self.num_envs * 2];
        let mut dones = vec![false; self.num_envs];
        let mut scores_out = vec![0u8; self.num_envs * 2];
        let mut row_owner_out = vec![-1i8; self.num_envs];
        let mut row_reason_out = vec![0u8; self.num_envs];
        let mut bind_loss_out = vec![0.0_f32; self.num_envs * 2];
        let mut stamina_out = vec![0.0_f32; self.num_envs * 2];

        let base_seed = self.base_seed;
        let weapon = self.weapon;
        let cfg = self.bout_config;
        let auto_reset = self.auto_reset;
        let record_replays = self.record_replays;
        let blade_segments = self.blade_segments;
        let blade_params = self.blade_params;
        let handedness = self.handedness;
        let french_grip = self.french_grip;
        let fencer_stats = self.fencer_stats;
        let fencer_heights = self.fencer_heights;
        let fencer_firmness = self.fencer_firmness;
        let fencer_rest_arc = self.fencer_rest_arc;
        let momentum_enabled = self.momentum_enabled;
        let infighting_enabled = self.infighting_enabled;
        let persistent_stamina = self.persistent_stamina;
        let leaps_enabled = self.leaps_enabled;
        let downward_buckle_enabled = self.downward_buckle_enabled;
        let high_fleche_cost = self.high_fleche_cost;
        let sticky_tip_enabled = self.sticky_tip_enabled;
        let footwork_v2_enabled = self.footwork_v2_enabled;
        let post_halt_physics_enabled = self.post_halt_physics_enabled;
        let fleche_enabled = self.fleche_enabled;
        let en_garde_v2_enabled = self.en_garde_v2_enabled;
        let offhand_v2_enabled = self.offhand_v2_enabled;

        py.detach(|| {
            self.slots
                .par_iter_mut()
                .zip(act_slice.par_chunks_exact(2 * act_dim))
                .zip(obs.par_chunks_exact_mut(2 * OBS_DIM))
                .zip(rewards.par_chunks_exact_mut(2))
                .zip(dones.par_iter_mut())
                .zip(scores_out.par_chunks_exact_mut(2))
                .zip(row_owner_out.par_iter_mut())
                .zip(row_reason_out.par_iter_mut())
                .zip(bind_loss_out.par_chunks_exact_mut(2))
                .zip(stamina_out.par_chunks_exact_mut(2))
                .enumerate()
                .for_each(
                    |(
                        idx,
                        (
                            (
                                (
                                    (
                                        (
                                            (
                                                (((slot, act_env), out_obs), out_rew),
                                                out_done,
                                            ),
                                            out_sc,
                                        ),
                                        out_row_owner,
                                    ),
                                    out_row_reason,
                                ),
                                out_bind_loss,
                            ),
                            out_stamina,
                        ),
                    )| {
                        let i1 = decode_action(&act_env[0..act_dim]);
                        let i2 = decode_action(&act_env[act_dim..2 * act_dim]);
                        let prev_scores = slot.state.scores;

                        if record_replays {
                            slot.replay.record_step(&mut slot.state, i1, i2);
                        } else {
                            slot.state.step(i1, i2);
                        }

                        let d0 = (slot.state.scores[0].saturating_sub(prev_scores[0])) as f32;
                        let d1 = (slot.state.scores[1].saturating_sub(prev_scores[1])) as f32;
                        out_rew[0] = d0 - d1;
                        out_rew[1] = d1 - d0;
                        out_sc[0] = slot.state.scores[0];
                        out_sc[1] = slot.state.scores[1];
                        *out_row_owner = slot
                            .state
                            .foil_row
                            .owner
                            .as_idx()
                            .map(|i| i as i8)
                            .unwrap_or(-1);
                        *out_row_reason = slot.state.foil_row.reason as u8;
                        out_bind_loss[0] = slot.state.fencers[0].blade.bind_loss as f32;
                        out_bind_loss[1] = slot.state.fencers[1].blade.bind_loss as f32;
                        out_stamina[0] = slot.state.fencers[0].leg_stamina as f32;
                        out_stamina[1] = slot.state.fencers[1].leg_stamina as f32;

                        let done = matches!(slot.state.phase, MatchPhase::MatchOver { .. });
                        *out_done = done;

                        if done && auto_reset {
                            slot.episode = slot.episode.wrapping_add(1);
                            let s = env_episode_seed(base_seed, idx, slot.episode);
                            let mut st = MatchState::with_blade_segments(weapon, s, blade_segments);
                            st.blade_params = blade_params;
                            st.bout_config = cfg;
                            st.bout_clock_secs = cfg.bout_duration_secs;
                            st.set_momentum_enabled(momentum_enabled);
            st.set_infighting_enabled(infighting_enabled);
            st.set_persistent_stamina(persistent_stamina);
            st.set_leaps_enabled(leaps_enabled);
            st.set_downward_buckle_enabled(downward_buckle_enabled);
            st.set_high_fleche_cost(high_fleche_cost);
            st.set_sticky_tip_enabled(sticky_tip_enabled);
            st.set_footwork_v2_enabled(footwork_v2_enabled);
            st.set_post_halt_physics_enabled(post_halt_physics_enabled);
            st.set_fleche_enabled(fleche_enabled);
            st.set_en_garde_v2_enabled(en_garde_v2_enabled);
            st.set_offhand_v2_enabled(offhand_v2_enabled);
                            if handedness[0] {
                                st.set_handedness(0, true);
                            }
                            if handedness[1] {
                                st.set_handedness(1, true);
                            }
                            if french_grip[0] {
                                st.set_french_grip(0, true);
                            }
                            if french_grip[1] {
                                st.set_french_grip(1, true);
                            }
                            if !fencer_stats[0].is_default() {
                                st.set_fencer_stats(0, fencer_stats[0].to_array());
                            }
                            if !fencer_stats[1].is_default() {
                                st.set_fencer_stats(1, fencer_stats[1].to_array());
                            }
                            if (fencer_heights[0] - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
                                st.set_fencer_height(0, fencer_heights[0]);
                            }
                            if (fencer_heights[1] - DEFAULT_FENCER_HEIGHT_M).abs() > 1e-9 {
                                st.set_fencer_height(1, fencer_heights[1]);
                            }
                            if let Some(f) = fencer_firmness[0] {
                                st.set_fencer_blade_firmness(0, f);
                            }
                            if let Some(f) = fencer_firmness[1] {
                                st.set_fencer_blade_firmness(1, f);
                            }
                            if fencer_rest_arc[0].abs() > 1e-6 {
                                st.set_fencer_rest_arc(0, fencer_rest_arc[0]);
                            }
                            if fencer_rest_arc[1].abs() > 1e-6 {
                                st.set_fencer_rest_arc(1, fencer_rest_arc[1]);
                            }
                            if record_replays {
                                slot.replay = ReplayLog::new(&st);
                            }
                            slot.state = st;
                        }

                        write_ego_observation(&slot.state, 0, &mut out_obs[0..OBS_DIM]);
                        write_ego_observation(&slot.state, 1, &mut out_obs[OBS_DIM..2 * OBS_DIM]);
                    },
                );
        });

        let obs_arr = numpy::ndarray::Array3::from_shape_vec((self.num_envs, 2, OBS_DIM), obs)
            .expect("valid obs shape")
            .into_pyarray(py);
        let rew_arr = numpy::ndarray::Array2::from_shape_vec((self.num_envs, 2), rewards)
            .expect("valid rewards shape")
            .into_pyarray(py);
        let done_arr = numpy::ndarray::Array1::from_vec(dones).into_pyarray(py);
        let sc_arr = numpy::ndarray::Array2::from_shape_vec((self.num_envs, 2), scores_out)
            .expect("valid scores shape")
            .into_pyarray(py);
        let row_owner_arr = numpy::ndarray::Array1::from_vec(row_owner_out).into_pyarray(py);
        let row_reason_arr = numpy::ndarray::Array1::from_vec(row_reason_out).into_pyarray(py);
        let bind_loss_arr =
            numpy::ndarray::Array2::from_shape_vec((self.num_envs, 2), bind_loss_out)
                .expect("valid bind_loss shape")
                .into_pyarray(py);
        let stamina_arr =
            numpy::ndarray::Array2::from_shape_vec((self.num_envs, 2), stamina_out)
                .expect("valid stamina shape")
                .into_pyarray(py);

        let info = PyDict::new(py);
        info.set_item("scores", sc_arr)?;
        info.set_item("row_owner", row_owner_arr)?;
        info.set_item("row_reason", row_reason_arr)?;
        info.set_item("bind_loss", bind_loss_arr)?;
        info.set_item("stamina", stamina_arr)?;
        Ok((obs_arr, rew_arr, done_arr, info))
    }

    /// Steps all parallel environments `n_steps` ticks inside a single Rayon pass,
    /// accumulating touch rewards and termination flags across the frame-skip window.
    #[allow(clippy::type_complexity)]
    fn step_n<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray3<'py, f32>,
        n_steps: usize,
    ) -> PyResult<(
        Bound<'py, PyArray3<f32>>,
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<bool>>,
    )> {
        let shape = actions.shape();
        let act_dim = if shape.len() == 3
            && shape[0] == self.num_envs
            && shape[1] == 2
            && (shape[2] == 5 || shape[2] == 6)
        {
            shape[2]
        } else {
            return Err(PyValueError::new_err(format!(
                "expected actions shape ({}, 2, 5) or ({}, 2, 6), got {:?}",
                self.num_envs, self.num_envs, shape
            )));
        };
        let act_slice = actions
            .as_slice()
            .map_err(|_| PyValueError::new_err("actions array must be contiguous C-order float32"))?;

        let steps = n_steps.max(1);
        let mut obs = vec![0.0_f32; self.num_envs * 2 * OBS_DIM];
        let mut rewards = vec![0.0_f32; self.num_envs * 2];
        let mut dones = vec![false; self.num_envs];

        py.detach(|| {
            self.slots
                .par_iter_mut()
                .zip(act_slice.par_chunks_exact(2 * act_dim))
                .zip(obs.par_chunks_exact_mut(2 * OBS_DIM))
                .zip(rewards.par_chunks_exact_mut(2))
                .zip(dones.par_iter_mut())
                .for_each(|((((slot, act_env), out_obs), out_rew), out_done)| {
                    let i1 = decode_action(&act_env[0..act_dim]);
                    let i2 = decode_action(&act_env[act_dim..2 * act_dim]);
                    let mut r0 = 0.0_f32;
                    let mut r1 = 0.0_f32;
                    let mut any_done = false;

                    for _ in 0..steps {
                        let prev_scores = slot.state.scores;
                        slot.state.step(i1, i2);
                        let d0 = (slot.state.scores[0].saturating_sub(prev_scores[0])) as f32;
                        let d1 = (slot.state.scores[1].saturating_sub(prev_scores[1])) as f32;
                        r0 += d0 - d1;
                        r1 += d1 - d0;
                        if matches!(slot.state.phase, MatchPhase::MatchOver { .. }) {
                            any_done = true;
                            break;
                        }
                    }

                    out_rew[0] = r0;
                    out_rew[1] = r1;
                    *out_done = any_done;
                    write_ego_observation(&slot.state, 0, &mut out_obs[0..OBS_DIM]);
                    write_ego_observation(&slot.state, 1, &mut out_obs[OBS_DIM..2 * OBS_DIM]);
                });
        });

        let obs_arr = numpy::ndarray::Array3::from_shape_vec((self.num_envs, 2, OBS_DIM), obs)
            .expect("valid obs shape")
            .into_pyarray(py);
        let rew_arr = numpy::ndarray::Array2::from_shape_vec((self.num_envs, 2), rewards)
            .expect("valid rewards shape")
            .into_pyarray(py);
        let done_arr = numpy::ndarray::Array1::from_vec(dones).into_pyarray(py);
        Ok((obs_arr, rew_arr, done_arr))
    }

    /// Instantly resets only the specified slot indices to their requested starting distances (m),
    /// leaving all other active slots untouched. Returns `(len(indices), 2, OBS_DIM)` obs.
    fn reset_slots<'py>(
        &mut self,
        py: Python<'py>,
        indices: Vec<usize>,
        distances: Vec<f32>,
    ) -> PyResult<Bound<'py, PyArray3<f32>>> {
        if indices.len() != distances.len() {
            return Err(PyValueError::new_err("indices and distances must have the same length"));
        }
        let m = indices.len();
        let mut obs = vec![0.0_f32; m * 2 * OBS_DIM];
        for (k, (&idx, &dist)) in indices.iter().zip(distances.iter()).enumerate() {
            let slot = self
                .slots
                .get_mut(idx)
                .ok_or_else(|| PyValueError::new_err(format!("slot index {idx} out of range")))?;
            slot.episode = slot.episode.wrapping_add(1);
            slot.state.reset_at_distance(dist as f64);
            let base = k * 2 * OBS_DIM;
            write_ego_observation(&slot.state, 0, &mut obs[base..base + OBS_DIM]);
            write_ego_observation(&slot.state, 1, &mut obs[base + OBS_DIM..base + 2 * OBS_DIM]);
        }
        let arr = numpy::ndarray::Array3::from_shape_vec((m, 2, OBS_DIM), obs)
            .expect("valid obs shape");
        Ok(arr.into_pyarray(py))
    }

    /// Exports the recorded `.replay.json` bytes for `env_idx` (requires `record_replays=True`).
    fn export_replay(&self, env_idx: usize) -> PyResult<Vec<u8>> {
        let slot = self
            .slots
            .get(env_idx)
            .ok_or_else(|| PyValueError::new_err("env_idx out of range"))?;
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
        let file = ReplayFileJson {
            version: "FNC1",
            seed: slot.state.seed,
            weapon: weapon_name(slot.state.weapon),
            score_limit: slot.state.bout_config.score_limit,
            bout_duration_secs: slot.state.bout_config.bout_duration_secs,
            blade_segments: slot.state.blade_segments(),
            p1_left_handed: slot.state.handedness[0] < 0.0,
            p2_left_handed: slot.state.handedness[1] < 0.0,
            p1_french_grip: slot.state.french_grip[0] && slot.state.weapon == Weapon::Epee,
            p2_french_grip: slot.state.french_grip[1] && slot.state.weapon == Weapon::Epee,
            p1_stats: if slot.state.fencer_stats[0].is_default() {
                None
            } else {
                Some(slot.state.fencer_stats[0].to_array())
            },
            p2_stats: if slot.state.fencer_stats[1].is_default() {
                None
            } else {
                Some(slot.state.fencer_stats[1].to_array())
            },
            p1_height_m: if (slot.state.fencer_heights[0] - DEFAULT_FENCER_HEIGHT_M).abs() <= 1e-9 {
                None
            } else {
                Some(slot.state.fencer_heights[0])
            },
            p2_height_m: if (slot.state.fencer_heights[1] - DEFAULT_FENCER_HEIGHT_M).abs() <= 1e-9 {
                None
            } else {
                Some(slot.state.fencer_heights[1])
            },
            p1_firmness: slot.state.fencer_firmness[0].map(|f| f.as_str()),
            p2_firmness: slot.state.fencer_firmness[1].map(|f| f.as_str()),
            p1_rest_arc_cm: slot.state.fencer_blade_overrides[0].map(|b| b.rest_arc_cm).unwrap_or(0.0),
            p2_rest_arc_cm: slot.state.fencer_blade_overrides[1].map(|b| b.rest_arc_cm).unwrap_or(0.0),
            p1_shoe_color: self.shoe_colors[0],
            p2_shoe_color: self.shoe_colors[1],
            p1_gender: self.fencer_genders[0].clone(),
            p2_gender: self.fencer_genders[1].clone(),
            halt_resume_half_sep: Some(slot.state.halt_resume_half_sep),
            momentum_enabled: Some(slot.state.momentum_enabled),
            infighting_enabled: Some(slot.state.infighting_enabled),
            infighting_smooth_enabled: Some(slot.state.infighting_smooth_enabled),
            persistent_stamina: Some(slot.state.persistent_stamina),
            leaps_enabled: Some(slot.state.leaps_enabled),
            downward_buckle_enabled: Some(slot.state.downward_buckle_enabled),
            high_fleche_cost: Some(slot.state.high_fleche_cost),
            sticky_tip_enabled: Some(slot.state.sticky_tip_enabled),
            footwork_v2_enabled: Some(slot.state.footwork_v2_enabled),
            post_halt_physics_enabled: Some(slot.state.post_halt_physics_enabled),
            fleche_enabled: Some(slot.state.fleche_enabled),
            en_garde_v2_enabled: Some(slot.state.en_garde_v2_enabled),
            offhand_v2_enabled: Some(slot.state.offhand_v2_enabled),
            fie_reset_rules_enabled: Some(slot.state.fie_reset_rules_enabled),
            final_hash: format!("{:016x}", slot.replay.final_hash),
            scores: slot.state.scores,
            frames: slot
                .replay
                .frames
                .iter()
                .map(|f| ReplayFrameJson {
                    tick: f.tick,
                    p1: pack(f.p1_input),
                    p2: pack(f.p2_input),
                })
                .collect(),
        };
        serde_json::to_vec(&file).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// Updates physical fencer heights (`[1.60, 2.05] m`) for a specific environment slot.
    fn set_env_heights(&mut self, env_idx: usize, p1_height_m: f64, p2_height_m: f64) -> PyResult<(f64, f64)> {
        let slot = self
            .slots
            .get_mut(env_idx)
            .ok_or_else(|| PyValueError::new_err("env_idx out of range"))?;
        let h0 = slot.state.set_fencer_height(0, p1_height_m);
        let h1 = slot.state.set_fencer_height(1, p2_height_m);
        Ok((h0, h1))
    }

    fn state_hash(&self, env_idx: usize) -> PyResult<String> {
        let slot = self
            .slots
            .get(env_idx)
            .ok_or_else(|| PyValueError::new_err("env_idx out of range"))?;
        Ok(format!("{:016x}", slot.state.state_hash()))
    }

    fn scores(&self, env_idx: usize) -> PyResult<(u8, u8)> {
        let slot = self
            .slots
            .get(env_idx)
            .ok_or_else(|| PyValueError::new_err("env_idx out of range"))?;
        Ok((slot.state.scores[0], slot.state.scores[1]))
    }

    fn winner(&self, env_idx: usize) -> PyResult<Option<u8>> {
        let slot = self
            .slots
            .get(env_idx)
            .ok_or_else(|| PyValueError::new_err("env_idx out of range"))?;
        Ok(slot.state.winner())
    }

    fn priority_fencer(&self, env_idx: usize) -> PyResult<Option<u8>> {
        let slot = self
            .slots
            .get(env_idx)
            .ok_or_else(|| PyValueError::new_err("env_idx out of range"))?;
        Ok(slot.state.priority_fencer)
    }

    fn row_owner(&self, env_idx: usize) -> PyResult<Option<u8>> {
        let slot = self
            .slots
            .get(env_idx)
            .ok_or_else(|| PyValueError::new_err("env_idx out of range"))?;
        Ok(slot.state.foil_row.owner.as_idx().map(|i| i as u8))
    }

    fn row_reason(&self, env_idx: usize) -> PyResult<String> {
        let slot = self
            .slots
            .get(env_idx)
            .ok_or_else(|| PyValueError::new_err("env_idx out of range"))?;
        Ok(slot.state.foil_row.reason.label().to_string())
    }
}

#[pymodule]
fn sim_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<ParallelFencingEnv>()?;
    m.add("OBS_DIM", OBS_DIM)?;
    m.add("DEFAULT_BLADE_SEGMENTS", DEFAULT_BLADE_SEGMENTS)?;
    m.add("MAX_BLADE_SEGMENTS", MAX_BLADE_SEGMENTS)?;
    Ok(())
}
