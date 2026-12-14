#!/usr/bin/env python3
"""Local Recurrent PPO trainer for skills_v8_offense_execution (Group C v6, 16 skills, height-augmented, 16-segment blades).

v1 upgrades over v0:
  - Added 5 new offensive entry & tempo skills:
      #33 Absence_Of_Blade_Entry        (Foil, Sabre, Épée)
      #34 Attack_In_Prep_Snap           (Foil, Sabre, Épée)
      #35 False_Beat_Bait_Entry         (Foil, Épée, Sabre)
      #36 Coule_Glide_Pressure_Entry    (Foil, Épée)
      #37 Sabre_Centerline_Point_Thrust (Sabre)
  - Explicit Foil off-target halt penalties + all recency-checked flick/whip/cut physical gates.
  - Scaled capacity (`num_envs=512`, `hidden_dim=256`) for 16 skills.

Example:
    .venv/bin/python python/rl_skills/skills_v8_offense_execution_rl.py --updates 8000 --device auto
"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import sys
import numpy as np
import sim_py

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.perception import BatchPerceptionDelayBuffer, is_opp_tip_occluded_batch
from rl_skills.common import (
    OBS_DIM,
    WEAPON_TO_IDX,
    SkillSpec,
    TrainConfig,
    compute_kinematic_features,
    run_training,
)

GROUP_C_SKILLS: list[SkillSpec] = [
    SkillSpec(0,   3, "Feint_Disengage_Evade",     ("foil", "epee", "sabre"), 30, (1.85, 2.35), ("feint_line_bias", "target_y", "target_z")),
    SkillSpec(1,   6, "Precision_Thrust_360",      ("foil", "epee", "sabre"), 26, (1.85, 2.40), ("target_y", "target_z", "commitment")),
    SkillSpec(2,   7, "Angled_Flick_Thrust",       ("foil", "epee"),          28, (1.75, 2.25), ("target_y", "target_z", "whip_angle")),
    SkillSpec(3,  10, "Limb_Stop_Hit_Snipe",       ("epee", "sabre"),         28, (2.05, 2.60), ("target_limb_idx", "max_ext_depth")),
    SkillSpec(4,  12, "Edge_Cut_Arc_360",          ("sabre",),                26, (1.80, 2.35), ("cut_zone_idx", "approach_angle_norm")),
    SkillSpec(5,  18, "Coupe_Cut_Over_Entry",      ("foil", "epee", "sabre"), 28, (1.75, 2.25), ("target_y", "target_z", "lift_clearance_m")),
    SkillSpec(6,  19, "Infighting_Close_Remise",   ("foil", "epee", "sabre"), 24, (0.85, 1.35), ("target_y", "target_z", "elbow_tuck_bias")),
    SkillSpec(7,  20, "Derobement_Blade_Evade",    ("foil", "epee", "sabre"), 28, (1.90, 2.40), ("anchor_y", "anchor_z", "evasion_radius_m")),
    SkillSpec(8,  22, "Epee_Bell_Guard_Hand_Pick", ("epee",),                 30, (2.05, 2.55), ("hand_sector", "guard_clearance_m")),
    SkillSpec(9,  23, "Under_Guard_Flank_Flick",       ("foil", "epee"),          28, (1.75, 2.25), ("low_target_y", "low_target_z", "inversion_roll")),
    SkillSpec(10, 24, "Sabre_Whip_Over_Parry_Cut",     ("sabre",),                26, (1.75, 2.25), ("over_parry_target", "whip_timing_offset")),
    SkillSpec(11, 33, "Absence_Of_Blade_Entry",        ("foil", "sabre", "epee"), 32, (2.10, 2.75), ("absence_side", "entry_tempo")),
    SkillSpec(12, 34, "Attack_In_Prep_Snap",           ("foil", "sabre", "epee"), 26, (2.00, 2.60), ("snap_urgency", "target_y")),
    SkillSpec(13, 35, "False_Beat_Bait_Entry",         ("foil", "epee", "sabre"), 32, (1.95, 2.50), ("bait_side", "finish_y")),
    SkillSpec(14, 36, "Coule_Glide_Pressure_Entry",    ("foil", "epee"),          34, (1.85, 2.40), ("glide_side", "drive_bias")),
    SkillSpec(15, 37, "Sabre_Centerline_Point_Thrust", ("sabre",),                26, (1.85, 2.45), ("thrust_height", "commitment")),
    SkillSpec(16, 46, "Overhead_Prime_Quinte_Infight", ("foil", "epee"),          40, (1.05, 1.55), ("use_quinte", "drop_dy")),
    SkillSpec(17, 47, "Low_Septime_Duck_Infight",      ("foil", "epee"),          40, (1.05, 1.60), ("duck_depth", "up_dy")),
    SkillSpec(18, 48, "Forward_Reprise_Chain",         ("epee", "foil", "sabre"), 48, (2.25, 3.05), ("reprise_dy", "urgency")),
    SkillSpec(19, 54, "High_Line_Absence_Conceal",     ("foil", "sabre", "epee"), 40, (2.10, 2.85), ("conceal_side", "finish_y")),
    SkillSpec(20, 55, "Hand_Pullback_Tempo_March",     ("sabre", "foil"),         44, (2.20, 3.00), ("pull_tempo", "finish_y")),
    SkillSpec(21, 56, "Filo_Opposition_Glide_Thrust",  ("foil", "epee", "sabre"), 40, (1.85, 2.55), ("filo_side", "target_y")),
    SkillSpec(22, 57, "Molinello_Compound_Cut_Feint",  ("sabre",),                36, (1.85, 2.55), ("arc_dir", "target_zone")),
    SkillSpec(23, 59, "Patient_Open_Line_Snipe",       ("epee", "foil"),          44, (2.25, 3.05), ("line_side", "target_y")),
]

NUM_SKILLS = len(GROUP_C_SKILLS)

V6_HEIGHT_PAIRS: tuple[tuple[float, float], ...] = (
    (1.62, 2.00),  # Compact vs Very Tall (wider v11 angular/looming invariance)
    (2.00, 1.62),  # Very Tall vs Compact
    (1.80, 1.80),  # Default baseline
    (1.71, 1.91),  # Asymmetric mid-range
)
V6_FIRMNESS_CYCLE: tuple[str, ...] = ("flexible", "medium", "firm", "extra_firm")



class GroupCV8MicroEnv:
    """Rayon-parallel multi-weapon, multi-handedness offensive execution env (Group C)."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.dt = cfg.frame_skip / 60.0

        bucket_specs: list[tuple[str, bool, list[int], float, float, str, str]] = []
        for weapon in ("foil", "epee", "sabre"):
            valid_skills = [s.local_id for s in GROUP_C_SKILLS if weapon in s.weapons]
            for opp_lh in (False, True):
                for h_i, (h1, h2) in enumerate(V6_HEIGHT_PAIRS):
                    if opp_lh and h_i == 3:
                        h1, h2 = h2, h1
                    f1 = V6_FIRMNESS_CYCLE[h_i % 4]
                    f2 = V6_FIRMNESS_CYCLE[(h_i + 1) % 4]
                    bucket_specs.append((weapon, opp_lh, valid_skills, h1, h2, f1, f2))

        weights = np.array([len(b[2]) for b in bucket_specs], dtype=np.float64)
        counts = np.maximum(4, np.round(cfg.num_envs * weights / weights.sum()).astype(int))
        counts[0] += cfg.num_envs - int(counts.sum())

        self.buckets = []
        self.slot_skill = np.zeros(cfg.num_envs, dtype=np.int64)
        self.slot_weapon = np.zeros(cfg.num_envs, dtype=np.int64)
        self.slot_max_steps = np.zeros(cfg.num_envs, dtype=np.int64)
        self.slot_init_lo = np.zeros(cfg.num_envs, dtype=np.float32)
        self.slot_init_hi = np.zeros(cfg.num_envs, dtype=np.float32)

        offset = 0
        for b_idx, ((weapon, opp_lh, valid_skills, h1, h2, f1, f2), n_slots) in enumerate(zip(bucket_specs, counts)):
            n_slots = int(n_slots)
            env = sim_py.ParallelFencingEnv(
                num_envs=n_slots,
                weapon=weapon,
                seed=cfg.seed + b_idx * 1009,
                score_limit=15,
                bout_duration_secs=180.0,
                auto_reset=True,
                record_replays=False,
                blade_segments=cfg.blade_segments,
                p1_left_handed=False,
                p2_left_handed=opp_lh,
                p1_firmness=f1,
                p2_firmness=f2,
                p1_height_m=h1,
                p2_height_m=h2,
            )
            self.buckets.append((offset, offset + n_slots, weapon, env))
            for k in range(n_slots):
                sid = valid_skills[k % len(valid_skills)]
                spec = GROUP_C_SKILLS[sid]
                self.slot_skill[offset + k] = sid
                self.slot_weapon[offset + k] = WEAPON_TO_IDX[weapon]
                self.slot_max_steps[offset + k] = spec.max_steps
                self.slot_init_lo[offset + k] = spec.init_dist_range[0]
                self.slot_init_hi[offset + k] = spec.init_dist_range[1]
            offset += n_slots

        self.num_envs = cfg.num_envs
        self.obs_p1 = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        self.obs_p2 = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        self.prev_obs_p1 = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        self.perc_p1 = BatchPerceptionDelayBuffer(
            self.num_envs,
            OBS_DIM,
            visual_delay_steps=cfg.visual_delay_steps,
            tactile_delay_steps=cfg.tactile_delay_steps,
            perspective_2d=cfg.perspective_2d,
            seed=cfg.seed + 77,
        )
        self.perceived_obs_p1 = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        self.prev_perceived_obs_p1 = np.zeros((self.num_envs, OBS_DIM), dtype=np.float32)
        self.goals = np.zeros((self.num_envs, cfg.goal_dim), dtype=np.float32)
        self.step_count = np.zeros(self.num_envs, dtype=np.int64)

        # Episode trackers for offense execution criteria (prevent reward hacking!)
        self.ep_blade_caught = np.zeros(self.num_envs, dtype=bool)
        self.ep_coupe_cleared = np.zeros(self.num_envs, dtype=bool)
        self.ep_derobe_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_got_hit = np.zeros(self.num_envs, dtype=bool)
        self.ep_flicked = np.zeros(self.num_envs, dtype=bool)
        self.ep_last_flick_step = np.full(self.num_envs, -999, dtype=np.int64)
        self.ep_under_flick = np.zeros(self.num_envs, dtype=bool)
        self.ep_last_under_flick_step = np.full(self.num_envs, -999, dtype=np.int64)
        self.ep_whip_cut = np.zeros(self.num_envs, dtype=bool)
        self.ep_last_whip_step = np.full(self.num_envs, -999, dtype=np.int64)
        self.ep_last_cut_step = np.full(self.num_envs, -999, dtype=np.int64)
        self.ep_absence_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_pq_infight = np.zeros(self.num_envs, dtype=bool)
        self.ep_septime_duck = np.zeros(self.num_envs, dtype=bool)
        self.ep_lunge_count = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_prev_lunge = np.zeros(self.num_envs, dtype=bool)
        self.ep_false_beat = np.zeros(self.num_envs, dtype=bool)
        self.ep_coule_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_min_tip_z = np.full(self.num_envs, 9.0, dtype=np.float32)
        self.ep_max_tip_z = np.full(self.num_envs, -9.0, dtype=np.float32)
        self.ep_occluded_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_pulled_back = np.zeros(self.num_envs, dtype=bool)
        self.ep_had_ext = np.zeros(self.num_envs, dtype=bool)
        self.ep_filo_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_molinello_arc = np.zeros(self.num_envs, dtype=bool)
        self.ep_line_held = np.zeros(self.num_envs, dtype=bool)

        self.opp_guard_line = self.rng.integers(0, 4, size=self.num_envs)
        self.opp_react_tick = self.rng.integers(3, 10, size=self.num_envs)
        self.difficulty = np.zeros(NUM_SKILLS, dtype=np.float32)
        self.success_hist = [deque(maxlen=cfg.grad_window) for _ in range(NUM_SKILLS)]
        self.episodes_since_ramp = np.zeros(NUM_SKILLS, dtype=np.int64)

        self.weapon_oh = np.eye(3, dtype=np.float32)[self.slot_weapon]
        self.skill_oh = np.eye(NUM_SKILLS, dtype=np.float32)[self.slot_skill]

    def _sample_goals(self, mask: np.ndarray) -> None:
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            return
        self.goals[idxs] = 0.0
        for i in idxs:
            sid = int(self.slot_skill[i])
            if sid == 0:  # Feint_Disengage_Evade
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.20, 0.15)
                self.goals[i, 2] = self.rng.uniform(-0.15, 0.15)
            elif sid == 1:  # Precision_Thrust_360
                self.goals[i, 0] = self.rng.uniform(-0.26, 0.20)
                self.goals[i, 1] = self.rng.uniform(-0.16, 0.16)
                self.goals[i, 2] = self.rng.uniform(0.5, 1.0)
            elif sid == 2:  # Angled_Flick_Thrust (incl. over-guard shoulder/torso flicks)
                self.goals[i, 0] = self.rng.uniform(-0.08, 0.22)
                self.goals[i, 1] = self.rng.uniform(-0.16, 0.16)
                self.goals[i, 2] = self.rng.uniform(-1.0, 1.0)
            elif sid == 3:  # Limb_Stop_Hit_Snipe
                self.goals[i, 0] = 0.0 if self.slot_weapon[i] == 2 else float(self.rng.choice([0.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.35, 0.80)
            elif sid == 4:  # Edge_Cut_Arc_360
                self.goals[i, 0] = float(self.rng.integers(0, 4)) / 3.0
                self.goals[i, 1] = self.rng.uniform(-1.0, 1.0)
            elif sid == 5:  # Coupe_Cut_Over_Entry
                self.goals[i, 0] = self.rng.uniform(-0.20, 0.15)
                self.goals[i, 1] = self.rng.uniform(-0.15, 0.15)
                self.goals[i, 2] = self.rng.uniform(0.10, 0.26)
            elif sid == 6:  # Infighting_Close_Remise
                self.goals[i, 0] = self.rng.uniform(-0.24, 0.15)
                self.goals[i, 1] = self.rng.uniform(-0.16, 0.16)
                self.goals[i, 2] = self.rng.uniform(0.4, 1.0)
            elif sid == 7:  # Derobement_Blade_Evade
                self.goals[i, 0] = self.rng.uniform(-0.14, 0.14)
                self.goals[i, 1] = self.rng.uniform(-0.12, 0.12)
                self.goals[i, 2] = self.rng.uniform(0.12, 0.26)
            elif sid == 8:  # Epee_Bell_Guard_Hand_Pick
                self.goals[i, 0] = float(self.rng.choice([-1.0, 0.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.05, 0.15)
            elif sid == 9:  # Under_Guard_Flank_Flick
                self.goals[i, 0] = self.rng.uniform(-0.34, -0.08)
                self.goals[i, 1] = self.rng.uniform(-0.16, 0.16)
                self.goals[i, 2] = self.rng.uniform(-1.0, 1.0)
            elif sid == 10:  # Sabre_Whip_Over_Parry_Cut
                self.goals[i, 0] = float(self.rng.choice([0.0, 0.5, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-1.0, 1.0)
            elif sid == 11:  # Absence_Of_Blade_Entry
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.5, 1.0)
            elif sid == 12:  # Attack_In_Prep_Snap
                self.goals[i, 0] = self.rng.uniform(0.7, 1.0)
                self.goals[i, 1] = self.rng.uniform(-0.15, 0.15)
            elif sid == 13:  # False_Beat_Bait_Entry
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.18, 0.15)
            elif sid == 14:  # Coule_Glide_Pressure_Entry
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.4, 1.0)
            elif sid == 15:  # Sabre_Centerline_Point_Thrust
                self.goals[i, 0] = self.rng.uniform(-0.10, 0.20)
                self.goals[i, 1] = self.rng.uniform(0.7, 1.0)
            elif sid == 16:  # Overhead_Prime_Quinte_Infight (v8 deep retracted Prime/Quinte!)
                self.goals[i, 0] = float(self.rng.choice([0.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.25, 0.10)
            elif sid == 17:  # Low_Septime_Duck_Infight (v8 Duck + Septime deep retraction!)
                self.goals[i, 0] = self.rng.uniform(0.6, 1.0)
                self.goals[i, 1] = self.rng.uniform(-0.20, 0.20)
            elif sid == 18:  # Forward_Reprise_Chain (v7 lunge -> forward-recovery reprise!)
                self.goals[i, 0] = self.rng.uniform(-0.15, 0.25)
                self.goals[i, 1] = self.rng.uniform(0.6, 1.0)
            elif sid == 19:  # High_Line_Absence_Conceal (high/back shoulder-occluded absence -> explode!)
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.18, 0.20)
            elif sid == 20:  # Hand_Pullback_Tempo_March (Oh-style march -> arm pullback -> accelerate!)
                self.goals[i, 0] = self.rng.uniform(0.4, 1.0)
                self.goals[i, 1] = self.rng.uniform(-0.15, 0.22)
            elif sid == 21:  # Filo_Opposition_Glide_Thrust (classical continuous blade-contact opposition thrust!)
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.18, 0.18)
            elif sid == 22:  # Molinello_Compound_Cut_Feint (classical Italian Sabre circular wrist-whip arc cut!)
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = float(self.rng.choice([0.0, 0.5, 1.0]))

        self.step_count[idxs] = 0
        self.ep_blade_caught[idxs] = False
        self.ep_coupe_cleared[idxs] = False
        self.ep_derobe_ticks[idxs] = 0
        self.ep_got_hit[idxs] = False
        self.ep_flicked[idxs] = False
        self.ep_last_flick_step[idxs] = -999
        self.ep_under_flick[idxs] = False
        self.ep_last_under_flick_step[idxs] = -999
        self.ep_whip_cut[idxs] = False
        self.ep_last_whip_step[idxs] = -999
        self.ep_last_cut_step[idxs] = -999
        self.ep_absence_ticks[idxs] = 0
        self.ep_pq_infight[idxs] = False
        self.ep_septime_duck[idxs] = False
        self.ep_lunge_count[idxs] = 0
        self.ep_prev_lunge[idxs] = False
        self.ep_false_beat[idxs] = False
        self.ep_coule_ticks[idxs] = 0
        self.ep_min_tip_z[idxs] = 9.0
        self.ep_max_tip_z[idxs] = -9.0
        self.ep_occluded_ticks[idxs] = 0
        self.ep_pulled_back[idxs] = False
        self.ep_had_ext[idxs] = False
        self.ep_filo_ticks[idxs] = 0
        self.ep_molinello_arc[idxs] = False
        self.ep_line_held[idxs] = False
        self.opp_guard_line[idxs] = self.rng.integers(0, 4, size=len(idxs))
        self.opp_react_tick[idxs] = self.rng.integers(3, 10, size=len(idxs))

    def _drill_opponent_actions(self) -> np.ndarray:
        """Pure vectorized NumPy drill opponent controller for Group C `(N, 6)`."""
        N = self.num_envs
        act = np.zeros((N, 6), dtype=np.float32)
        dist = self.obs_p2[:, 0] * 7.0
        p1_arm = self.obs_p2[:, 12]
        p1_tip_z = self.obs_p2[:, 41]
        is_sabre = self.slot_weapon == 2
        diff = self.difficulty[self.slot_skill]
        t = self.step_count
        act[:, 2] = np.where(is_sabre, 7.0, 1.0)

        # Skill 0: Feint_Disengage_Evade — reactive parry bot chasing P1's initial line
        m0 = self.slot_skill == 0
        if np.any(m0):
            chase = (p1_arm[m0] > 0.45) & (t[m0] >= 2)
            parry_line = np.where(p1_tip_z[m0] < 0.0, 0.0, np.where(is_sabre[m0], 7.0, 1.0))
            act[m0, 2] = np.where(chase, parry_line, np.where(is_sabre[m0], 7.0, 1.0))
            act[m0, 0] = np.where((diff[m0] > 0.4) & (dist[m0] < 1.85), 2.0, 0.0)
            act[m0, 1] = np.where((diff[m0] > 0.65) & (t[m0] > 10), 1.0, 0.0)

        # Skill 1: Precision_Thrust_360 — varied static/moving guards
        m1 = self.slot_skill == 1
        if np.any(m1):
            act[m1, 2] = np.where(is_sabre[m1], np.where(self.opp_guard_line[m1] % 2 == 0, 0.0, 7.0), self.opp_guard_line[m1].astype(np.float32))
            act[m1, 0] = np.where((diff[m1] > 0.35) & ((t[m1] // 4) % 2 == 0), 2.0, 0.0)
            act[m1, 1] = np.where((diff[m1] > 0.7) & (dist[m1] < 1.8), 1.0, 0.0)

        # Skill 2: Angled_Flick_Thrust — moving high-line guard + Épée counter-extension threat at high diff
        m2 = self.slot_skill == 2
        if np.any(m2):
            track_line = np.where(p1_tip_z[m2] < 0.0, 0.0, 1.0)
            is_epee_m2 = self.slot_weapon[m2] == 0
            epee_stop = is_epee_m2 & (diff[m2] > 0.60) & (dist[m2] < 1.75)
            ret = (diff[m2] > 0.35) & (dist[m2] < 2.05) & ((t[m2] // 3) % 2 == 0)
            act[m2, 0] = np.where(epee_stop, 3.0, np.where(ret, 2.0, 0.0))
            act[m2, 2] = np.where(diff[m2] > 0.25, track_line, np.where(self.opp_guard_line[m2] % 2 == 0, 0.0, 1.0))
            act[m2, 1] = 1.0
            act[m2, 3] = np.where(epee_stop, 0.04, 0.14)
            act[m2, 4] = np.where(act[m2, 2] == 0.0, 0.08, -0.22)
            act[m2, 5] = np.where(diff[m2] > 0.5, 3.0, 1.0)  # Deep/Duck tight guard

        # Skill 3: Limb_Stop_Hit_Snipe — advancing preparation attacker
        m3 = self.slot_skill == 3
        if np.any(m3):
            go = t[m3] >= self.opp_react_tick[m3]
            act[m3, 0] = np.where(go & (dist[m3] < 2.2), 3.0, 1.0)
            act[m3, 1] = np.where(go | (diff[m3] > 0.4), 1.0, 0.0)
            act[m3, 3] = np.where(go & is_sabre[m3], -0.65, 0.08)

        # Skill 4: Edge_Cut_Arc_360 — Sabre parry bot (Quinte/Tierce/Quarte/Seconde)
        m4 = self.slot_skill == 4
        if np.any(m4):
            lines = np.array([4.0, 7.0, 0.0, 6.0], dtype=np.float32)
            act[m4, 2] = lines[self.opp_guard_line[m4] % 4]
            act[m4, 0] = np.where((diff[m4] > 0.45) & (dist[m4] < 1.85), 2.0, 0.0)
            act[m4, 1] = np.where((diff[m4] > 0.7) & (t[m4] > 9), 1.0, 0.0)

        # Skill 5: Coupe_Cut_Over_Entry — moving lateral Quarte/Sixte/Tierce parry
        m5 = self.slot_skill == 5
        if np.any(m5):
            sw = (t[m5] >= self.opp_react_tick[m5]) & (diff[m5] > 0.3)
            act[m5, 0] = np.where((diff[m5] > 0.35) & (dist[m5] < 1.90), 2.0, np.where((diff[m5] > 0.55) & (dist[m5] > 2.20), 1.0, 0.0))
            act[m5, 2] = np.where(sw, 0.0, np.where(is_sabre[m5], 7.0, 1.0))
            act[m5, 1] = 1.0
            act[m5, 4] = np.where(sw, -0.30, 0.20)

        # Skill 6: Infighting_Close_Remise — close-range infighter with overlapping blades
        m6 = self.slot_skill == 6
        if np.any(m6):
            act[m6, 0] = np.where(dist[m6] > 1.25, 1.0, 0.0)
            act[m6, 1] = np.where((t[m6] % 4 < 2) & (diff[m6] > 0.4), 1.0, 2.0)
            act[m6, 2] = np.where((t[m6] // 3) % 2 == 0, 0.0, np.where(is_sabre[m6], 7.0, 1.0))
            act[m6, 5] = 3.0  # Duck

        # Skill 7: Derobement_Blade_Evade — sweeping beat/prise-de-fer hunter
        m7 = self.slot_skill == 7
        if np.any(m7):
            beat_dir = np.where((t[m7] // 3) % 2 == 0, -1.0, 1.0)
            act[m7, 0] = np.where(dist[m7] > 1.85, 1.0, 0.0)
            act[m7, 1] = 1.0
            act[m7, 2] = np.where(beat_dir < 0, 0.0, np.where(is_sabre[m7], 7.0, 1.0))
            act[m7, 4] = beat_dir * (0.35 + 0.45 * diff[m7])

        # Skill 8: Epee_Bell_Guard_Hand_Pick — dynamically shifting & spacing Épée guard
        m8 = self.slot_skill == 8
        if np.any(m8):
            shift = (t[m8] // 5) % 2 == 0
            act[m8, 2] = np.where(shift, 1.0, 0.0)
            act[m8, 1] = 1.0
            act[m8, 3] = np.where(shift, 0.15 * diff[m8], -0.15 * diff[m8])
            act[m8, 0] = np.where((diff[m8] > 0.6) & (dist[m8] < 1.90), 3.0, np.where((diff[m8] > 0.35) & ((t[m8] // 4) % 2 == 0), 2.0, 0.0))

        # Skill 9: Under_Guard_Flank_Flick — moving elevated high Sixte/Quarte guard
        m9 = self.slot_skill == 9
        if np.any(m9):
            act[m9, 0] = np.where((diff[m9] > 0.35) & (dist[m9] < 2.00) & ((t[m9] // 3) % 2 == 0), 2.0, 0.0)
            act[m9, 2] = np.where(self.opp_guard_line[m9] % 2 == 0, 0.0, 1.0)
            act[m9, 1] = 1.0
            act[m9, 3] = 0.35
            act[m9, 5] = 2.0  # High stance / high guard

        # Skill 10: Sabre_Whip_Over_Parry_Cut — active Quinte / Tierce / Quarte Sabre parry wall
        m10 = self.slot_skill == 10
        if np.any(m10):
            p1_tip_y = self.obs_p2[m10, 40]
            act[m10, 2] = np.where(p1_tip_y > 0.08, 4.0, np.where(p1_tip_z[m10] < 0.0, 0.0, 7.0))
            act[m10, 0] = np.where((diff[m10] > 0.35) & (dist[m10] < 1.85), 2.0, 0.0)
            act[m10, 1] = np.where((diff[m10] > 0.50) & (t[m10] > 6), 1.0, 0.0)

        # Skill 11: Absence_Of_Blade_Entry — aggressive beat/prise-de-fer hunter searching centerline
        m11 = self.slot_skill == 11
        if np.any(m11):
            hunt = (t[m11] % 4) < 2
            act[m11, 0] = np.where(dist[m11] < 1.95, 2.0, 0.0)
            act[m11, 1] = 1.0
            act[m11, 2] = np.where(hunt, 0.0, np.where(is_sabre[m11], 7.0, 1.0))
            act[m11, 4] = np.where(hunt, -0.35, 0.35) * (0.5 + 0.5 * diff[m11])

        # Skill 12: Attack_In_Prep_Snap — marching opponent with randomized 2-4 tick preparation tell (arm pullback!)
        m12 = self.slot_skill == 12
        if np.any(m12):
            in_prep = (t[m12] >= self.opp_react_tick[m12]) & (t[m12] < self.opp_react_tick[m12] + 4)
            finish = t[m12] >= (self.opp_react_tick[m12] + 4)
            act[m12, 0] = np.where(finish & (dist[m12] < 2.35), 3.0, 1.0)
            act[m12, 1] = np.where(in_prep, 2.0, np.where(finish, 1.0, 0.0))  # Arm RETRACT during prep tell!
            act[m12, 3] = np.where(finish & is_sabre[m12], -0.68, np.where(in_prep, 0.35, 0.05))

        # Skill 13: False_Beat_Bait_Entry — twitchy parry/dérobement bot that over-reacts to blade snaps
        m13 = self.slot_skill == 13
        if np.any(m13):
            p1_tip_spd = np.linalg.norm(self.obs_p2[m13, 59:61] * 15.0, axis=-1)
            baited = (p1_tip_spd > 4.5) & (t[m13] >= 2)
            act[m13, 0] = np.where((diff[m13] > 0.5) & (dist[m13] < 1.85), 2.0, 0.0)
            act[m13, 1] = 1.0
            base_l = np.where(self.opp_guard_line[m13] % 2 == 0, 0.0, np.where(is_sabre[m13], 7.0, 1.0))
            opp_l = np.where(self.opp_guard_line[m13] % 2 == 0, np.where(is_sabre[m13], 7.0, 1.0), 0.0)
            act[m13, 2] = np.where(baited, opp_l, base_l)
            act[m13, 4] = np.where(baited, 0.45, -0.15)

        # Skill 14: Coule_Glide_Pressure_Entry — extended guard that either yields (50%) or resists laterally (50%)
        m14 = self.slot_skill == 14
        if np.any(m14):
            resists = (self.opp_guard_line[m14] % 2) == 0
            engaged = (t[m14] >= 3) & (dist[m14] < 2.25)
            act[m14, 0] = np.where((~resists) & engaged & (diff[m14] > 0.45), 2.0, 0.0)
            act[m14, 1] = 1.0
            act[m14, 2] = np.where(resists & engaged, 0.0, 1.0)
            act[m14, 4] = np.where(resists & engaged, -0.35 * (0.5 + 0.5 * diff[m14]), -0.20)

        # Skill 15: Sabre_Centerline_Point_Thrust — wide Tierce/Quinte edge-parry sweeper leaving center gap
        m15 = self.slot_skill == 15
        if np.any(m15):
            wide_hi = (t[m15] // 3) % 2 == 0
            act[m15, 0] = np.where((diff[m15] > 0.4) & (dist[m15] < 1.85), 2.0, 0.0)
            act[m15, 1] = np.where((diff[m15] > 0.65) & (t[m15] > 7), 1.0, 0.0)
            act[m15, 2] = np.where(wide_hi, 4.0, 7.0)  # Wide Quinte / Tierce sweeps
            act[m15, 3] = np.where(wide_hi, 0.55, 0.25)
            act[m15, 4] = np.where(wide_hi, 0.30, -0.35)

        # Skill 16 (#46): Overhead_Prime_Quinte_Infight — close mid-guard defender
        m16 = self.slot_skill == 16
        if np.any(m16):
            act[m16, 0] = np.where(dist[m16] < 1.00, 2.0, 0.0)
            act[m16, 1] = np.where(diff[m16] > 0.4, 1.0, 0.0)
            act[m16, 2] = np.where((t[m16] // 4) % 2 == 0, 0.0, 1.0)

        # Skill 17 (#47): Low_Septime_Duck_Infight — high-line defender/counter-attacker in close quarters
        m17 = self.slot_skill == 17
        if np.any(m17):
            act[m17, 0] = np.where(dist[m17] < 1.00, 2.0, 0.0)
            act[m17, 1] = 1.0
            act[m17, 2] = 0.0
            act[m17, 3] = 0.20  # high line so Duck+Septime cleanly ducks underneath!

        # Skill 18 (#48): Forward_Reprise_Chain — pulls short on first lunge, then pauses for second lunge!
        m18 = self.slot_skill == 18
        if np.any(m18):
            pull = (t[m18] >= 4) & (t[m18] <= 12)
            act[m18, 0] = np.where(pull, 2.0, 0.0)
            act[m18, 1] = np.where((t[m18] > 14) & (diff[m18] > 0.5), 1.0, 0.0)
            act[m18, 2] = 1.0

        # Skill 19 (#54): High_Line_Absence_Conceal — blade-hunting defender sweeping 4/6 to beat
        m19 = self.slot_skill == 19
        if np.any(m19):
            hunt = (dist[m19] < 2.55) & ((t[m19] % 5) < 3)
            act[m19, 0] = np.where(dist[m19] < 1.85, 2.0, np.where(dist[m19] > 2.45, 1.0, 0.0))
            act[m19, 1] = np.where(hunt & (diff[m19] > 0.30), 1.0, 0.0)
            act[m19, 2] = np.where((t[m19] // 4) % 2 == 0, 0.0, 1.0)
            act[m19, 4] = np.where((t[m19] // 3) % 2 == 0, -0.55, 0.55)

        # Skill 20 (#55): Hand_Pullback_Tempo_March — mid-distance parry-riposte defender who bites on march
        m20 = self.slot_skill == 20
        if np.any(m20):
            parry_now = (dist[m20] < 2.25) & (t[m20] >= self.opp_react_tick[m20])
            act[m20, 0] = np.where(dist[m20] < 1.90, 2.0, 0.0)
            act[m20, 1] = np.where(parry_now & (t[m20] >= self.opp_react_tick[m20] + 4) & (diff[m20] > 0.45), 1.0, 0.0)
            act[m20, 2] = np.where(parry_now, np.where((t[m20] // 3) % 2 == 0, 0.0, 4.0), 7.0)

        # Skill 21 (#56): Filo_Opposition_Glide_Thrust — opponent extends counterattack on the line (deflect via filo!)
        m21 = self.slot_skill == 21
        if np.any(m21):
            ctr = (dist[m21] < 2.20) & (t[m21] >= self.opp_react_tick[m21])
            act[m21, 0] = np.where(dist[m21] > 2.35, 1.0, np.where(ctr & (diff[m21] > 0.5), 3.0, 0.0))
            act[m21, 1] = np.where(ctr | (dist[m21] < 2.15), 1.0, 0.0)
            act[m21, 2] = np.where(is_sabre[m21], 7.0, np.where((self.opp_guard_line[m21] % 2) == 0, 1.0, 0.0))

        # Skill 22 (#57): Molinello_Compound_Cut_Feint — Sabre defender parrying initial line (quinte/tierce)
        m22 = self.slot_skill == 22
        if np.any(m22):
            parry_hi = (dist[m22] < 2.30) & (t[m22] < self.opp_react_tick[m22] + 5)
            act[m22, 0] = np.where(dist[m22] < 1.95, 2.0, 0.0)
            act[m22, 1] = np.where((t[m22] >= self.opp_react_tick[m22] + 6) & (diff[m22] > 0.45), 1.0, 0.0)
            act[m22, 2] = np.where(parry_hi, 4.0, 7.0)  # Quinte head parry -> Tierce

        # Skill 23 (#59): Patient_Open_Line_Snipe — advancing modern rusher closing in with open/removed line
        m23 = self.slot_skill == 23
        if np.any(m23):
            rush_close = (dist[m23] < 2.05) & (t[m23] >= self.opp_react_tick[m23] + 2)
            act[m23, 0] = np.where(rush_close, 4.0, np.where(dist[m23] > 1.70, 1.0, 0.0))
            act[m23, 1] = np.where(rush_close & (diff[m23] > 0.35), 1.0, 0.0)
            # Alternates open/absence guard lines so P1 learns to snipe whichever line is left open!
            act[m23, 2] = np.where((self.opp_guard_line[m23] % 3) == 0, 3.0, np.where((self.opp_guard_line[m23] % 3) == 1, 6.0, 0.0))

        return act

    def _step_buckets_n(self, p1_act: np.ndarray, p2_act: np.ndarray, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
        """Steps all Rayon buckets `n_steps` ticks in a single Rust pass (zero per-substep Python overhead)."""
        rew_p1 = np.zeros(self.num_envs, dtype=np.float32)
        sim_done = np.zeros(self.num_envs, dtype=bool)
        for lo, hi, _weapon, env in self.buckets:
            pair = np.ascontiguousarray(np.stack([p1_act[lo:hi], p2_act[lo:hi]], axis=1), dtype=np.float32)
            obs, rew, done = env.step_n(pair, n_steps)
            self.obs_p1[lo:hi] = obs[:, 0, :]
            self.obs_p2[lo:hi] = obs[:, 1, :]
            rew_p1[lo:hi] = rew[:, 0]
            sim_done[lo:hi] = done
        return rew_p1, sim_done

    def _warmup_positions(self, mask: np.ndarray) -> None:
        """Instant O(k) Rust teleport reset for only the finished slots (zero warmup ticks!)."""
        if not np.any(mask):
            return
        dists = self.rng.uniform(self.slot_init_lo, self.slot_init_hi).astype(np.float32)
        for lo, hi, _weapon, env in self.buckets:
            local_idxs = np.flatnonzero(mask[lo:hi])
            if len(local_idxs) == 0:
                continue
            local_dists = dists[lo + local_idxs]
            obs = env.reset_slots(local_idxs.tolist(), local_dists.tolist())
            global_idxs = lo + local_idxs
            self.obs_p1[global_idxs] = obs[:, 0, :]
            self.obs_p2[global_idxs] = obs[:, 1, :]

    def reset_all(self) -> np.ndarray:
        for lo, hi, _weapon, env in self.buckets:
            obs = env.reset()
            self.obs_p1[lo:hi] = obs[:, 0, :]
            self.obs_p2[lo:hi] = obs[:, 1, :]
        all_mask = np.ones(self.num_envs, dtype=bool)
        self._sample_goals(all_mask)
        self._warmup_positions(all_mask)
        self.prev_obs_p1 = self.obs_p1.copy()
        self.perceived_obs_p1 = self.perc_p1.reset_all(self.obs_p1)
        self.prev_perceived_obs_p1 = self.perceived_obs_p1.copy()
        return self._build_policy_input()

    def _build_policy_input(self) -> np.ndarray:
        aug = compute_kinematic_features(self.perceived_obs_p1, self.prev_perceived_obs_p1, self.dt)
        return np.concatenate([aug, self.weapon_oh, self.skill_oh, self.goals], axis=-1).astype(np.float32, copy=False)

    def get_privileged_obs(self) -> np.ndarray:
        """v11 Asymmetric Critic: 0 ms undelayed true 3D ground-truth observation."""
        aug = compute_kinematic_features(self.obs_p1, self.prev_obs_p1, self.dt)
        return np.concatenate([aug, self.weapon_oh, self.skill_oh, self.goals], axis=-1).astype(np.float32, copy=False)

    def step(self, p1_actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
        self.prev_obs_p1 = self.obs_p1.copy()
        p2_actions = self._drill_opponent_actions()

        touch_rew, sim_done = self._step_buckets_n(p1_actions, p2_actions, self.cfg.frame_skip)

        self.step_count += 1
        scored = touch_rew > 0.5
        got_hit = touch_rew < -0.5
        self.ep_got_hit |= got_hit

        dist = self.obs_p1[:, 0] * 7.0
        my_arm = self.obs_p1[:, 7]
        cac = self.obs_p1[:, 44]
        my_bl = self.obs_p1[:, 49]
        my_stamina = self.obs_p1[:, 53]
        rear_wall = 7.0 + self.obs_p1[:, 2] * 7.0
        my_tip = self.obs_p1[:, 27:30]
        opp_tip = self.obs_p1[:, 39:42]
        my_tip_vel = self.obs_p1[:, 55:58] * 15.0
        opp_hand = self.obs_p1[:, 61:64]
        # True physical 3D elastic blade bend: tip deflection off the 1/4-forte root tangent (meters)
        my_p14 = self.obs_p1[:, 18:21]
        blade_bend = np.linalg.norm(my_tip - 4.0 * my_p14, axis=-1)

        rew = np.zeros(self.num_envs, dtype=np.float32)
        success = np.zeros(self.num_envs, dtype=bool)
        speed_bonus = 0.25 * (1.0 - self.step_count / np.maximum(self.slot_max_steps, 1))

        rew -= np.where(my_stamina < 0.25, 0.008, 0.0)
        rew -= np.where(rear_wall < 0.85, 0.015, 0.0)
        timeout = self.step_count >= self.slot_max_steps
        is_foil = self.slot_weapon == 1
        foil_off_target = is_foil & sim_done & (~scored) & (~got_hit) & (~timeout)
        rew -= np.where(foil_off_target, 0.25, 0.0)
        blade_gap = np.linalg.norm(self.obs_p1[:, 21:24] - self.obs_p1[:, 36:39], axis=-1)
        row = self.obs_p1[:, 43]

        # --- Skill 0: Feint_Disengage_Evade (MUST switch lateral sides cleanly around parry!) ---
        m0 = self.slot_skill == 0
        if np.any(m0):
            self.ep_blade_caught[m0] |= (my_bl[m0] > 0.08)
            self.ep_min_tip_z[m0] = np.minimum(self.ep_min_tip_z[m0], my_tip[m0, 2])
            self.ep_max_tip_z[m0] = np.maximum(self.ep_max_tip_z[m0], my_tip[m0, 2])
            switched = (self.ep_max_tip_z[m0] - self.ep_min_tip_z[m0]) > 0.16
            rew[m0] -= np.where(my_bl[m0] > 0.08, 0.06, 0.0)
            rew[m0] += np.where(
                scored[m0] & (~got_hit[m0]) & switched & (~self.ep_blade_caught[m0]),
                1.25 + speed_bonus[m0],
                np.where(scored[m0] & (~got_hit[m0]), -0.10, 0.0),
            ) - np.where(got_hit[m0], 0.55, 0.0)
            success[m0] = scored[m0] & (~got_hit[m0]) & switched & (~self.ep_blade_caught[m0])

        # --- Skill 1: Precision_Thrust_360 ---
        m1 = self.slot_skill == 1
        if np.any(m1):
            aim_err = np.sqrt((my_tip[m1, 1] - self.goals[m1, 0]) ** 2 + (my_tip[m1, 2] - self.goals[m1, 1]) ** 2)
            rew[m1] += 0.03 * np.exp(-((aim_err / 0.25) ** 2)) * my_arm[m1]
            rew[m1] += np.where(scored[m1] & (~got_hit[m1]), 1.0 + speed_bonus[m1], 0.0) - np.where(got_hit[m1], 0.55, 0.0)
            success[m1] = scored[m1] & (~got_hit[m1])

        # --- Skill 2: Angled_Flick_Thrust (MUST bend blade & whip right before touch, not straight pick!) ---
        m2 = self.slot_skill == 2
        if np.any(m2):
            whip_spd = np.linalg.norm(my_tip_vel[m2, 1:3], axis=-1)
            did_flick = (blade_bend[m2] > 0.065) & (whip_spd > 5.0) & (my_arm[m2] > 0.50)
            first_fl = did_flick & (~self.ep_flicked[m2])
            self.ep_flicked[m2] |= did_flick
            self.ep_last_flick_step[m2] = np.where(did_flick, self.step_count[m2], self.ep_last_flick_step[m2])
            recent_flick = (self.step_count[m2] - self.ep_last_flick_step[m2]) <= 5
            rew[m2] += np.where(first_fl, 0.30, 0.0)
            rew[m2] += 0.025 * np.clip(blade_bend[m2] / 0.12, 0.0, 1.0)
            rew[m2] -= np.where(my_bl[m2] > 0.10, 0.05, 0.0)
            rew[m2] += np.where(
                scored[m2] & (~got_hit[m2]) & recent_flick,
                1.30 + speed_bonus[m2],
                np.where(scored[m2] & (~got_hit[m2]), -0.10, 0.0),
            ) - np.where(got_hit[m2], 0.55, 0.0)
            success[m2] = scored[m2] & (~got_hit[m2]) & recent_flick

        # --- Skill 3: Limb_Stop_Hit_Snipe (MUST stay shallow >= 1.72 m, no deep body lunge!) ---
        m3 = self.slot_skill == 3
        if np.any(m3):
            tip_to_hand = np.linalg.norm(my_tip[m3] - opp_hand[m3], axis=-1)
            shallow = dist[m3] >= 1.72
            rew[m3] += 0.04 * np.exp(-((tip_to_hand / 0.30) ** 2))
            rew[m3] -= np.where(~shallow, 0.05, 0.0)
            rew[m3] += np.where(
                scored[m3] & (~got_hit[m3]) & shallow,
                1.25,
                np.where(scored[m3] & (~got_hit[m3]), 0.0, 0.0),
            ) - np.where(got_hit[m3], 0.60, 0.0)
            success[m3] = scored[m3] & (~got_hit[m3]) & shallow

        # --- Skill 4: Edge_Cut_Arc_360 (MUST deliver touch with a recent tangential cutting arc!) ---
        m4 = self.slot_skill == 4
        if np.any(m4):
            tang_spd = np.linalg.norm(my_tip_vel[m4, 1:3], axis=-1)
            did_cut = tang_spd > 6.5
            self.ep_last_cut_step[m4] = np.where(did_cut, self.step_count[m4], self.ep_last_cut_step[m4])
            recent_cut = (self.step_count[m4] - self.ep_last_cut_step[m4]) <= 4
            rew[m4] += 0.02 * np.clip(tang_spd / 12.0, 0.0, 1.0)
            rew[m4] -= np.where(my_bl[m4] > 0.12, 0.06, 0.0)
            rew[m4] += np.where(
                scored[m4] & (~got_hit[m4]) & recent_cut,
                1.20 + speed_bonus[m4],
                np.where(scored[m4] & (~got_hit[m4]), -0.10, 0.0),
            ) - np.where(got_hit[m4], 0.55, 0.0)
            success[m4] = scored[m4] & (~got_hit[m4]) & recent_cut

        # --- Skill 5: Coupe_Cut_Over_Entry ---
        m5 = self.slot_skill == 5
        if np.any(m5):
            cleared = (my_tip[m5, 1] > opp_tip[m5, 1] + self.goals[m5, 2]) & (my_bl[m5] < 0.05)
            first_cl = cleared & (~self.ep_coupe_cleared[m5])
            self.ep_coupe_cleared[m5] |= cleared
            rew[m5] += np.where(first_cl, 0.30, 0.0)
            rew[m5] -= np.where(my_bl[m5] > 0.08, 0.05, 0.0)
            rew[m5] += np.where(
                scored[m5] & (~got_hit[m5]) & self.ep_coupe_cleared[m5],
                1.25,
                np.where(scored[m5] & (~got_hit[m5]), -0.10, 0.0),
            ) - np.where(got_hit[m5], 0.55, 0.0)
            success[m5] = scored[m5] & (~got_hit[m5]) & self.ep_coupe_cleared[m5]

        # --- Skill 6: Infighting_Close_Remise ---
        m6 = self.slot_skill == 6
        if np.any(m6):
            rew[m6] -= np.where(cac[m6] > 0.45, 0.08, 0.0)
            rew[m6] += np.where(scored[m6] & (~got_hit[m6]), 1.2 + speed_bonus[m6], 0.0) - np.where(got_hit[m6], 0.55, 0.0)
            success[m6] = scored[m6] & (~got_hit[m6])

        # --- Skill 7: Derobement_Blade_Evade (MUST avoid opponent blade contact!) ---
        m7 = self.slot_skill == 7
        if np.any(m7):
            clean = (my_arm[m7] > 0.80) & (my_bl[m7] < 0.04)
            self.ep_blade_caught[m7] |= (my_bl[m7] >= 0.06)
            self.ep_derobe_ticks[m7] += clean.astype(np.int64)
            rew[m7] += np.where(clean, 0.04, -0.05)
            rew[m7] += np.where(
                scored[m7] & (~got_hit[m7]) & (~self.ep_blade_caught[m7]),
                1.20,
                np.where(scored[m7] & (~got_hit[m7]), -0.10, 0.0),
            ) - np.where(got_hit[m7], 0.55, 0.0)
            success[m7] = (scored[m7] & (~got_hit[m7]) & (~self.ep_blade_caught[m7])) | (
                (self.step_count[m7] >= self.slot_max_steps[m7])
                & (self.ep_derobe_ticks[m7] >= 16)
                & (~self.ep_blade_caught[m7])
                & (~self.ep_got_hit[m7])
            )

        # --- Skill 8: Epee_Bell_Guard_Hand_Pick (MUST stay out of deep body-lunge range & pick hand!) ---
        m8 = self.slot_skill == 8
        if np.any(m8):
            tip_to_hand = np.linalg.norm(my_tip[m8] - opp_hand[m8], axis=-1)
            hand_pick = (dist[m8] >= 1.82) & (tip_to_hand < 0.42)
            rew[m8] += 0.05 * np.exp(-((tip_to_hand / 0.25) ** 2))
            rew[m8] -= np.where(my_bl[m8] > 0.08, 0.06, 0.0)
            rew[m8] -= np.where(dist[m8] < 1.82, 0.05, 0.0)
            rew[m8] += np.where(
                scored[m8] & (~got_hit[m8]) & hand_pick,
                1.30,
                np.where(scored[m8] & (~got_hit[m8]), -0.10, 0.0),
            ) - np.where(got_hit[m8], 0.60, 0.0)
            success[m8] = scored[m8] & (~got_hit[m8]) & hand_pick

        # --- Skill 9: Under_Guard_Flank_Flick (MUST drop under guard with recent upward curved flick!) ---
        m9 = self.slot_skill == 9
        if np.any(m9):
            did_under = (my_tip[m9, 1] < -0.08) & (my_tip_vel[m9, 1] > 3.0) & (blade_bend[m9] > 0.055)
            first_u = did_under & (~self.ep_under_flick[m9])
            self.ep_under_flick[m9] |= did_under
            self.ep_last_under_flick_step[m9] = np.where(did_under, self.step_count[m9], self.ep_last_under_flick_step[m9])
            recent_under = (self.step_count[m9] - self.ep_last_under_flick_step[m9]) <= 5
            rew[m9] += np.where(first_u, 0.30, 0.0)
            rew[m9] += np.where((my_tip[m9, 1] < 0.0) & (my_tip_vel[m9, 1] > 2.0), 0.03, 0.0)
            rew[m9] -= np.where(my_bl[m9] > 0.08, 0.05, 0.0)
            rew[m9] += np.where(
                scored[m9] & (~got_hit[m9]) & recent_under,
                1.30 + speed_bonus[m9],
                np.where(scored[m9] & (~got_hit[m9]), -0.10, 0.0),
            ) - np.where(got_hit[m9], 0.55, 0.0)
            success[m9] = scored[m9] & (~got_hit[m9]) & recent_under

        # --- Skill 10: Sabre_Whip_Over_Parry_Cut (MUST whip foible over active parry right before touch!) ---
        m10 = self.slot_skill == 10
        if np.any(m10):
            whip_spd = np.linalg.norm(my_tip_vel[m10, 1:3], axis=-1)
            did_whip = (blade_bend[m10] > 0.050) & (whip_spd > 6.5)
            first_w = did_whip & (~self.ep_whip_cut[m10])
            self.ep_whip_cut[m10] |= did_whip
            self.ep_last_whip_step[m10] = np.where(did_whip, self.step_count[m10], self.ep_last_whip_step[m10])
            recent_whip = (self.step_count[m10] - self.ep_last_whip_step[m10]) <= 4
            rew[m10] += np.where(first_w, 0.30, 0.0)
            rew[m10] += 0.025 * np.clip(whip_spd / 12.0, 0.0, 1.0)
            rew[m10] -= np.where(my_bl[m10] > 0.14, 0.05, 0.0)
            rew[m10] += np.where(
                scored[m10] & (~got_hit[m10]) & recent_whip,
                1.30 + speed_bonus[m10],
                np.where(scored[m10] & (~got_hit[m10]), -0.10, 0.0),
            ) - np.where(got_hit[m10], 0.55, 0.0)
            success[m10] = scored[m10] & (~got_hit[m10]) & recent_whip

        # --- Skill 11: Absence_Of_Blade_Entry (conceal blade outside beat radius while closing, then clean touch!) ---
        my_occluded = is_opp_tip_occluded_batch(self.obs_p2)
        m11 = self.slot_skill == 11
        if np.any(m11):
            self.ep_blade_caught[m11] |= (my_bl[m11] > 0.06)
            absent = (blade_gap[m11] > 0.22) & (dist[m11] > 1.75) & (~self.ep_blade_caught[m11])
            self.ep_absence_ticks[m11] += absent.astype(np.int64)
            rew[m11] += np.where(absent, 0.035, 0.0) + np.where(my_occluded[m11] & (dist[m11] > 1.65), 0.025, 0.0)
            rew[m11] -= np.where(my_bl[m11] > 0.06, 0.08, 0.0)
            ok11 = scored[m11] & (~got_hit[m11]) & (~self.ep_blade_caught[m11]) & (self.ep_absence_ticks[m11] >= 2)
            rew[m11] += np.where(ok11, 1.30 + speed_bonus[m11], np.where(scored[m11] & (~got_hit[m11]), -0.10, 0.0)) - np.where(got_hit[m11], 0.55, 0.0)
            success[m11] = ok11

        # --- Skill 12: Attack_In_Prep_Snap (punish opponent prep pullback with fast committed touch!) ---
        m12 = self.slot_skill == 12
        if np.any(m12):
            has_prio = (self.slot_weapon[m12] == 0) | (row[m12] >= 0.0)
            ok12 = scored[m12] & (~got_hit[m12]) & has_prio
            rew[m12] += np.where(ok12, 1.30 + 0.35 * speed_bonus[m12], np.where(scored[m12] & (~got_hit[m12]), -0.10, 0.0)) - np.where(got_hit[m12], 0.60, 0.0)
            success[m12] = ok12

        # --- Skill 13: False_Beat_Bait_Entry (snap non-contact false beat near opp blade, then touch!) ---
        m13 = self.slot_skill == 13
        if np.any(m13):
            self.ep_blade_caught[m13] |= (my_bl[m13] > 0.08)
            snap_spd = np.linalg.norm(my_tip_vel[m13, 1:3], axis=-1)
            did_fb = (snap_spd > 5.0) & (blade_gap[m13] >= 0.06) & (blade_gap[m13] <= 0.36) & (~self.ep_blade_caught[m13])
            first_fb = did_fb & (~self.ep_false_beat[m13])
            self.ep_false_beat[m13] |= did_fb
            rew[m13] += np.where(first_fb, 0.30, 0.0)
            rew[m13] -= np.where(my_bl[m13] > 0.08, 0.06, 0.0)
            ok13 = scored[m13] & (~got_hit[m13]) & self.ep_false_beat[m13] & (~self.ep_blade_caught[m13])
            rew[m13] += np.where(ok13, 1.30 + speed_bonus[m13], np.where(scored[m13] & (~got_hit[m13]), -0.10, 0.0)) - np.where(got_hit[m13], 0.55, 0.0)
            success[m13] = ok13

        # --- Skill 14: Coule_Glide_Pressure_Entry (one-time glide bonus + drive forward to touch!) ---
        m14 = self.slot_skill == 14
        if np.any(m14):
            gliding = (blade_gap[m14] < 0.18) & (my_bl[m14] < 0.25) & (my_arm[m14] > 0.50)
            prev_c = self.ep_coule_ticks[m14].copy()
            self.ep_coule_ticks[m14] += gliding.astype(np.int64)
            first_coule = (prev_c < 2) & (self.ep_coule_ticks[m14] >= 2)
            has_coule = self.ep_coule_ticks[m14] >= 2
            closing_m14 = self.obs_p1[m14, 1] * 5.0
            rew[m14] += np.where(first_coule, 0.30, 0.0)
            rew[m14] += np.where(has_coule, 0.025 * np.clip(closing_m14 / 3.0, -0.6, 1.0), 0.0)
            rew[m14] -= np.where(timeout[m14] & (~scored[m14]), 0.25, 0.0)
            ok14 = scored[m14] & (~got_hit[m14]) & has_coule
            rew[m14] += np.where(ok14, 1.30 + speed_bonus[m14], np.where(scored[m14] & (~got_hit[m14]), -0.10, 0.0)) - np.where(got_hit[m14], 0.55, 0.0)
            success[m14] = ok14

        # --- Skill 15: Sabre_Centerline_Point_Thrust (straight linear point thrust, NOT wide edge cut!) ---
        m15 = self.slot_skill == 15
        if np.any(m15):
            tang_spd = np.linalg.norm(my_tip_vel[m15, 1:3], axis=-1)
            linear_thrust = (blade_bend[m15] < 0.040) & (tang_spd < 5.5) & (my_arm[m15] > 0.70)
            rew[m15] += np.where(linear_thrust, 0.03, 0.0)
            rew[m15] -= np.where(my_bl[m15] > 0.10, 0.06, 0.0)
            ok15 = scored[m15] & (~got_hit[m15]) & linear_thrust
            rew[m15] += np.where(ok15, 1.30 + speed_bonus[m15], np.where(scored[m15] & (~got_hit[m15]), -0.10, 0.0)) - np.where(got_hit[m15], 0.55, 0.0)
            success[m15] = ok15

        # --- Skill 16 (#46): Overhead_Prime_Quinte_Infight (v8 retracted Prime=5 / Quinte=4 close touch!) ---
        m16 = self.slot_skill == 16
        if np.any(m16):
            g_line = np.round(self.obs_p1[m16, 8] * 3.0).astype(np.int32)
            in_pq = (dist[m16] < 1.50) & ((g_line == 5) | (g_line == 4)) & (my_arm[m16] < 0.55)
            first_pq = in_pq & (~self.ep_pq_infight[m16])
            self.ep_pq_infight[m16] |= in_pq
            rew[m16] += np.where(first_pq, 0.35, 0.0)
            rew[m16] += np.where(in_pq, 0.03, 0.0)
            ok16 = scored[m16] & (~got_hit[m16]) & self.ep_pq_infight[m16]
            rew[m16] += np.where(ok16, 1.35 + speed_bonus[m16], np.where(scored[m16] & (~got_hit[m16]), 0.10, 0.0)) - np.where(got_hit[m16], 0.55, 0.0)
            success[m16] = ok16

        # --- Skill 17 (#47): Low_Septime_Duck_Infight (v8 Duck Stance + retracted Septime=2 close touch!) ---
        m17 = self.slot_skill == 17
        if np.any(m17):
            g_line = np.round(self.obs_p1[m17, 8] * 3.0).astype(np.int32)
            is_duck = self.obs_p1[m17, 52] > 0.75
            in_sd = (dist[m17] < 1.55) & is_duck & (g_line == 2) & (my_arm[m17] < 0.60)
            first_sd = in_sd & (~self.ep_septime_duck[m17])
            self.ep_septime_duck[m17] |= in_sd
            rew[m17] += np.where(first_sd, 0.40, 0.0)
            rew[m17] += np.where(in_sd, 0.035, np.where(is_duck & (dist[m17] < 1.60), 0.015, 0.0))
            ok17 = scored[m17] & (~got_hit[m17]) & self.ep_septime_duck[m17]
            rew[m17] += np.where(ok17, 1.40 + speed_bonus[m17], np.where(scored[m17] & (~got_hit[m17]), 0.10, 0.0)) - np.where(got_hit[m17], 0.55, 0.0)
            success[m17] = ok17

        # --- Skill 18 (#48): Forward_Reprise_Chain (v7 lunge -> forward-recovery second lunge!) ---
        m18 = self.slot_skill == 18
        if np.any(m18):
            fw_code = np.round(self.obs_p1[m18, 5] * 7.0).astype(np.int32)
            in_lunge = fw_code == 4
            new_lunge = in_lunge & (~self.ep_prev_lunge[m18])
            self.ep_lunge_count[m18] += new_lunge.astype(np.int64)
            self.ep_prev_lunge[m18] = in_lunge
            rew[m18] += np.where(new_lunge & (self.ep_lunge_count[m18] >= 2), 0.40, 0.0)
            ok18 = scored[m18] & (~got_hit[m18]) & (self.ep_lunge_count[m18] >= 2)
            rew[m18] += np.where(ok18, 1.35 + speed_bonus[m18], np.where(scored[m18] & (~got_hit[m18]), 0.25, 0.0)) - np.where(got_hit[m18], 0.55, 0.0)
            success[m18] = ok18

        # --- Skill 19 (#54): High_Line_Absence_Conceal (v11.1 softened 2-stage shaping: occlude -> explode!) ---
        m19 = self.slot_skill == 19
        if np.any(m19):
            self.ep_blade_caught[m19] |= (my_bl[m19] > 0.06)
            occ_approach = (my_occluded[m19] | ((my_arm[m19] < 0.48) & (blade_gap[m19] > 0.22))) & (dist[m19] > 1.35) & (~self.ep_blade_caught[m19])
            self.ep_occluded_ticks[m19] += occ_approach.astype(np.int64)
            rew[m19] += np.where(my_occluded[m19] & (dist[m19] > 1.35), 0.055, np.where(occ_approach, 0.025, 0.0))
            rew[m19] -= np.where(my_bl[m19] > 0.06, 0.07, 0.0)
            ok19 = scored[m19] & (~got_hit[m19]) & (~self.ep_blade_caught[m19]) & (self.ep_occluded_ticks[m19] >= 2)
            rew[m19] += np.where(ok19, 1.50 + speed_bonus[m19], np.where(scored[m19] & (~got_hit[m19]), 0.25, 0.0)) - np.where(got_hit[m19], 0.55, 0.0)
            success[m19] = ok19

        # --- Skill 20 (#55): Hand_Pullback_Tempo_March (v11.1: retract/tempo pause -> accelerate to single-light!) ---
        m20 = self.slot_skill == 20
        if np.any(m20):
            pulled = (my_arm[m20] < 0.46) & (dist[m20] > 1.25) & (self.step_count[m20] >= 1)
            first_pb = pulled & (~self.ep_pulled_back[m20])
            self.ep_pulled_back[m20] |= pulled
            rew[m20] += np.where(first_pb, 0.45, 0.0) + np.where(pulled & my_occluded[m20], 0.025, 0.0)
            ok20 = scored[m20] & (~got_hit[m20]) & self.ep_pulled_back[m20]
            rew[m20] += np.where(ok20, 1.50 + speed_bonus[m20], np.where(scored[m20] & (~got_hit[m20]), 0.25, 0.0)) - np.where(got_hit[m20], 0.55, 0.0)
            success[m20] = ok20

        # --- Skill 21 (#56): Filo_Opposition_Glide_Thrust (opposition blade contact -> single-light hit!) ---
        m21 = self.slot_skill == 21
        if np.any(m21):
            opp_bl = self.obs_p1[m21, 50]
            filo_ok = ((opp_bl > 0.02) | (blade_gap[m21] < 0.24)) & (my_arm[m21] > 0.45) & (opp_bl >= my_bl[m21] * 0.4)
            first_filo = filo_ok & (self.ep_filo_ticks[m21] == 0)
            self.ep_filo_ticks[m21] += filo_ok.astype(np.int64)
            rew[m21] += np.where(first_filo, 0.45, np.where(filo_ok, 0.04, 0.0))
            ok21 = scored[m21] & (~got_hit[m21]) & (self.ep_filo_ticks[m21] >= 1)
            rew[m21] += np.where(ok21, 1.55 + speed_bonus[m21], np.where(scored[m21] & (~got_hit[m21]), 0.25, 0.0)) - np.where(got_hit[m21], 0.65, 0.0)
            success[m21] = ok21

        # --- Skill 22 (#57): Molinello_Compound_Cut_Feint (Sabre circular wrist-whip arc -> clean cut!) ---
        m22 = self.slot_skill == 22
        if np.any(m22):
            self.ep_min_tip_z[m22] = np.minimum(self.ep_min_tip_z[m22], my_tip[m22, 2])
            self.ep_max_tip_z[m22] = np.maximum(self.ep_max_tip_z[m22], my_tip[m22, 2])
            arc_spd = np.linalg.norm(my_tip_vel[m22, 1:3], axis=-1)
            did_arc = (arc_spd > 5.5) & ((self.ep_max_tip_z[m22] - self.ep_min_tip_z[m22]) > 0.18)
            first_arc = did_arc & (~self.ep_molinello_arc[m22])
            self.ep_molinello_arc[m22] |= did_arc
            rew[m22] += np.where(first_arc, 0.40, 0.0) + 0.02 * np.clip(arc_spd / 12.0, 0.0, 1.0)
            ok22 = scored[m22] & (~got_hit[m22]) & self.ep_molinello_arc[m22]
            rew[m22] += np.where(ok22, 1.45 + speed_bonus[m22], np.where(scored[m22] & (~got_hit[m22]), 0.20, 0.0)) - np.where(got_hit[m22], 0.55, 0.0)
            success[m22] = ok22

        # --- Skill 23 (#59): Patient_Open_Line_Snipe (hold calm closed line -> crisp single-light snipe on advancing rusher!) ---
        m23 = self.slot_skill == 23
        if np.any(m23):
            held = (my_arm[m23] > 0.45) & (dist[m23] > 2.10) & (self.step_count[m23] >= 1)
            first_h = held & (~self.ep_line_held[m23])
            self.ep_line_held[m23] |= held
            rew[m23] += np.where(first_h, 0.35, np.where(held, 0.015, 0.0))
            ok23 = scored[m23] & (~got_hit[m23]) & self.ep_line_held[m23]
            rew[m23] += np.where(ok23, 1.55 + speed_bonus[m23], np.where(scored[m23] & (~got_hit[m23]), 0.25, 0.0)) - np.where(got_hit[m23], 0.65, 0.0)
            success[m23] = ok23

        dones = sim_done | scored | got_hit | timeout
        done_idxs = np.flatnonzero(dones)
        if len(done_idxs) > 0:
            for i in done_idxs:
                sid = int(self.slot_skill[i])
                self.success_hist[sid].append(1.0 if success[i] else 0.0)
                self.episodes_since_ramp[sid] += 1
                if (
                    len(self.success_hist[sid]) >= self.cfg.grad_window
                    and self.episodes_since_ramp[sid] >= self.cfg.grad_window
                    and self.difficulty[sid] < 1.0
                ):
                    sr = float(np.mean(self.success_hist[sid]))
                    if sr >= self.cfg.grad_threshold:
                        self.difficulty[sid] = min(1.0, round(float(self.difficulty[sid]) + 0.1, 2))
                        self.episodes_since_ramp[sid] = 0
            self._sample_goals(dones)
            self._warmup_positions(dones)
            self.prev_obs_p1[dones] = self.obs_p1[dones]

        self.prev_perceived_obs_p1 = self.perceived_obs_p1.copy()
        self.perceived_obs_p1 = self.perc_p1.push_and_get(self.obs_p1, reset_mask=dones)
        if np.any(dones):
            self.prev_perceived_obs_p1[dones] = self.perceived_obs_p1[dones]

        info = {
            "success_rates": [float(np.mean(h)) if len(h) > 0 else 0.0 for h in self.success_hist],
            "difficulties": self.difficulty.tolist(),
        }
        return self._build_policy_input(), rew, dones, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Train skills_v10_offense_execution micro-skills locally (Perception Delay + Leap).")
    parser.add_argument("--num-envs", type=int, default=480)
    parser.add_argument("--blade-segments", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--updates", type=int, default=800)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--seed", type=int, default=10342)
    parser.add_argument("--visual-delay", type=int, default=2)
    parser.add_argument("--tactile-delay", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--ckpt-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--warm-start-from", type=str, default="")
    args = parser.parse_args()

    cfg = TrainConfig(
        group_name="skills_v11_2_offense_execution",
        seed=args.seed,
        num_envs=args.num_envs,
        blade_segments=args.blade_segments,
        hidden_dim=args.hidden_dim,
        total_updates=args.updates,
        rollout_steps=args.rollout_steps,
        lr=args.lr,
        device=args.device,
        log_interval=args.log_interval,
        save_interval=args.save_interval,
        ckpt_dir=args.ckpt_dir,
        warm_start_from=args.warm_start_from,
        num_fw=7,
        visual_delay_steps=args.visual_delay,
        tactile_delay_steps=args.tactile_delay,
        perspective_2d=True,
        asymmetric_critic=True,
    )
    env = GroupCV8MicroEnv(cfg)
    run_training(env, GROUP_C_SKILLS, cfg)


if __name__ == "__main__":
    main()
