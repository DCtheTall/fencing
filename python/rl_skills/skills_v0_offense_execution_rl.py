#!/usr/bin/env python3
"""Local Recurrent PPO trainer for skills_v0_offense_execution (GroupCMicroEnv).

Example:
    .venv/bin/python python/rl_skills/train_offense_execution.py --updates 8000 --device auto
    .venv/bin/python python/rl_skills/train_offense_execution.py --updates 20 --device cpu  # quick benchmark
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
    SkillSpec(9,  23, "Under_Guard_Flank_Flick",   ("foil", "epee"),          28, (1.75, 2.25), ("low_target_y", "low_target_z", "inversion_roll")),
    SkillSpec(10, 24, "Sabre_Whip_Over_Parry_Cut", ("sabre",),                26, (1.75, 2.25), ("over_parry_target", "whip_timing_offset")),
]

NUM_SKILLS = len(GROUP_C_SKILLS)


class GroupCMicroEnv:
    """Rayon-parallel multi-weapon, multi-handedness offensive execution env (Group C)."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.dt = cfg.frame_skip / 60.0

        bucket_specs: list[tuple[str, bool, list[int]]] = []
        for weapon in ("foil", "epee", "sabre"):
            valid_skills = [s.local_id for s in GROUP_C_SKILLS if weapon in s.weapons]
            for opp_lh in (False, True):
                bucket_specs.append((weapon, opp_lh, valid_skills))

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
        for b_idx, ((weapon, opp_lh, valid_skills), n_slots) in enumerate(zip(bucket_specs, counts)):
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
        self.goals = np.zeros((self.num_envs, cfg.goal_dim), dtype=np.float32)
        self.step_count = np.zeros(self.num_envs, dtype=np.int64)

        # Episode trackers for offense execution criteria
        self.ep_blade_caught = np.zeros(self.num_envs, dtype=bool)
        self.ep_coupe_cleared = np.zeros(self.num_envs, dtype=bool)
        self.ep_derobe_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_got_hit = np.zeros(self.num_envs, dtype=bool)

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

        self.step_count[idxs] = 0
        self.ep_blade_caught[idxs] = False
        self.ep_coupe_cleared[idxs] = False
        self.ep_derobe_ticks[idxs] = 0
        self.ep_got_hit[idxs] = False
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

        # Skill 2: Angled_Flick_Thrust — tight high-line Sixte/Quarte guard occluding straight thrusts
        m2 = self.slot_skill == 2
        if np.any(m2):
            act[m2, 2] = np.where(self.opp_guard_line[m2] % 2 == 0, 0.0, 1.0)
            act[m2, 1] = np.where(diff[m2] > 0.3, 1.0, 0.0)
            act[m2, 3] = 0.12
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

        # Skill 5: Coupe_Cut_Over_Entry — lateral Quarte/Sixte/Tierce parry
        m5 = self.slot_skill == 5
        if np.any(m5):
            sw = (t[m5] >= self.opp_react_tick[m5]) & (diff[m5] > 0.3)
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

        # Skill 8: Epee_Bell_Guard_Hand_Pick — dynamically shifting Épée guard
        m8 = self.slot_skill == 8
        if np.any(m8):
            shift = (t[m8] // 5) % 2 == 0
            act[m8, 2] = np.where(shift, 1.0, 0.0)
            act[m8, 1] = 1.0
            act[m8, 3] = np.where(shift, 0.15 * diff[m8], -0.15 * diff[m8])
            act[m8, 0] = np.where((diff[m8] > 0.6) & (dist[m8] < 1.90), 3.0, 0.0)

        # Skill 9: Under_Guard_Flank_Flick — elevated high Sixte/Quarte guard
        m9 = self.slot_skill == 9
        if np.any(m9):
            act[m9, 2] = np.where(self.opp_guard_line[m9] % 2 == 0, 0.0, 1.0)
            act[m9, 1] = 1.0
            act[m9, 3] = 0.35
            act[m9, 5] = 2.0  # High stance / high guard

        # Skill 10: Sabre_Whip_Over_Parry_Cut — Quinte / Tierce Sabre parry wall
        m10 = self.slot_skill == 10
        if np.any(m10):
            act[m10, 2] = np.where(self.opp_guard_line[m10] % 2 == 0, 4.0, 7.0)  # Quinte or Tierce
            act[m10, 0] = np.where((diff[m10] > 0.5) & (dist[m10] < 1.80), 2.0, 0.0)
            act[m10, 1] = np.where((diff[m10] > 0.75) & (t[m10] > 8), 1.0, 0.0)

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
        return self._build_policy_input()

    def _build_policy_input(self) -> np.ndarray:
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

        rew = np.zeros(self.num_envs, dtype=np.float32)
        success = np.zeros(self.num_envs, dtype=bool)
        speed_bonus = 0.25 * (1.0 - self.step_count / np.maximum(self.slot_max_steps, 1))

        rew -= np.where(my_stamina < 0.25, 0.008, 0.0)
        rew -= np.where(rear_wall < 0.85, 0.015, 0.0)

        # --- Skill 0: Feint_Disengage_Evade ---
        m0 = self.slot_skill == 0
        if np.any(m0):
            self.ep_blade_caught[m0] |= (my_bl[m0] > 0.08)
            rew[m0] -= np.where(my_bl[m0] > 0.08, 0.06, 0.0)
            rew[m0] += np.where(scored[m0] & (~got_hit[m0]), 1.1 + speed_bonus[m0], 0.0) - np.where(got_hit[m0], 0.55, 0.0)
            success[m0] = scored[m0] & (~got_hit[m0]) & (~self.ep_blade_caught[m0])

        # --- Skill 1: Precision_Thrust_360 ---
        m1 = self.slot_skill == 1
        if np.any(m1):
            aim_err = np.sqrt((my_tip[m1, 1] - self.goals[m1, 0]) ** 2 + (my_tip[m1, 2] - self.goals[m1, 1]) ** 2)
            rew[m1] += 0.03 * np.exp(-((aim_err / 0.25) ** 2)) * my_arm[m1]
            rew[m1] += np.where(scored[m1] & (~got_hit[m1]), 1.0 + speed_bonus[m1], 0.0) - np.where(got_hit[m1], 0.55, 0.0)
            success[m1] = scored[m1] & (~got_hit[m1])

        # --- Skill 2: Angled_Flick_Thrust ---
        m2 = self.slot_skill == 2
        if np.any(m2):
            whip_spd = np.abs(my_tip_vel[m2, 1])
            rew[m2] += 0.02 * np.clip(whip_spd / 8.0, 0.0, 1.0)
            rew[m2] -= np.where(my_bl[m2] > 0.10, 0.05, 0.0)
            rew[m2] += np.where(scored[m2] & (~got_hit[m2]), 1.2 + speed_bonus[m2], 0.0) - np.where(got_hit[m2], 0.55, 0.0)
            success[m2] = scored[m2] & (~got_hit[m2])

        # --- Skill 3: Limb_Stop_Hit_Snipe ---
        m3 = self.slot_skill == 3
        if np.any(m3):
            tip_to_hand = np.linalg.norm(my_tip[m3] - opp_hand[m3], axis=-1)
            rew[m3] += 0.04 * np.exp(-((tip_to_hand / 0.30) ** 2))
            rew[m3] -= np.where(dist[m3] < 1.60, 0.04, 0.0)  # Avoid over-committing deep
            rew[m3] += np.where(scored[m3] & (~got_hit[m3]), 1.15, 0.0) - np.where(got_hit[m3], 0.60, 0.0)
            success[m3] = scored[m3] & (~got_hit[m3])

        # --- Skill 4: Edge_Cut_Arc_360 ---
        m4 = self.slot_skill == 4
        if np.any(m4):
            tang_spd = np.linalg.norm(my_tip_vel[m4], axis=-1)
            rew[m4] += 0.02 * np.clip(tang_spd / 10.0, 0.0, 1.0)
            rew[m4] -= np.where(my_bl[m4] > 0.12, 0.06, 0.0)
            rew[m4] += np.where(scored[m4] & (~got_hit[m4]), 1.1 + speed_bonus[m4], 0.0) - np.where(got_hit[m4], 0.55, 0.0)
            success[m4] = scored[m4] & (~got_hit[m4])

        # --- Skill 5: Coupe_Cut_Over_Entry ---
        m5 = self.slot_skill == 5
        if np.any(m5):
            cleared = (my_tip[m5, 1] > opp_tip[m5, 1] + self.goals[m5, 2]) & (my_bl[m5] < 0.05)
            first_cl = cleared & (~self.ep_coupe_cleared[m5])
            self.ep_coupe_cleared[m5] |= cleared
            rew[m5] += np.where(first_cl, 0.25, 0.0)
            rew[m5] -= np.where(my_bl[m5] > 0.08, 0.05, 0.0)
            rew[m5] += np.where(scored[m5] & (~got_hit[m5]), 1.15, 0.0) - np.where(got_hit[m5], 0.55, 0.0)
            success[m5] = scored[m5] & (~got_hit[m5]) & self.ep_coupe_cleared[m5]

        # --- Skill 6: Infighting_Close_Remise ---
        m6 = self.slot_skill == 6
        if np.any(m6):
            rew[m6] -= np.where(cac[m6] > 0.45, 0.08, 0.0)
            rew[m6] += np.where(scored[m6] & (~got_hit[m6]), 1.2 + speed_bonus[m6], 0.0) - np.where(got_hit[m6], 0.55, 0.0)
            success[m6] = scored[m6] & (~got_hit[m6])

        # --- Skill 7: Derobement_Blade_Evade ---
        m7 = self.slot_skill == 7
        if np.any(m7):
            clean = (my_arm[m7] > 0.80) & (my_bl[m7] < 0.04)
            self.ep_blade_caught[m7] |= (my_bl[m7] >= 0.06)
            self.ep_derobe_ticks[m7] += clean.astype(np.int64)
            rew[m7] += np.where(clean, 0.04, -0.05)
            rew[m7] += np.where(scored[m7] & (~got_hit[m7]), 1.1, 0.0) - np.where(got_hit[m7], 0.55, 0.0)
            success[m7] = (scored[m7] & (~got_hit[m7])) | ((self.step_count[m7] >= self.slot_max_steps[m7]) & (self.ep_derobe_ticks[m7] >= 16) & (~self.ep_blade_caught[m7]) & (~self.ep_got_hit[m7]))

        # --- Skill 8: Epee_Bell_Guard_Hand_Pick ---
        m8 = self.slot_skill == 8
        if np.any(m8):
            tip_to_hand = np.linalg.norm(my_tip[m8] - opp_hand[m8], axis=-1)
            rew[m8] += 0.05 * np.exp(-((tip_to_hand / 0.25) ** 2))
            rew[m8] -= np.where(my_bl[m8] > 0.08, 0.06, 0.0)
            rew[m8] -= np.where(dist[m8] < 1.80, 0.04, 0.0)
            rew[m8] += np.where(scored[m8] & (~got_hit[m8]), 1.25, 0.0) - np.where(got_hit[m8], 0.60, 0.0)
            success[m8] = scored[m8] & (~got_hit[m8])

        # --- Skill 9: Under_Guard_Flank_Flick ---
        m9 = self.slot_skill == 9
        if np.any(m9):
            up_whip = my_tip_vel[m9, 1] > 1.5
            rew[m9] += np.where(up_whip & (my_tip[m9, 1] < 0.0), 0.03, 0.0)
            rew[m9] -= np.where(my_bl[m9] > 0.08, 0.05, 0.0)
            rew[m9] += np.where(scored[m9] & (~got_hit[m9]), 1.2 + speed_bonus[m9], 0.0) - np.where(got_hit[m9], 0.55, 0.0)
            success[m9] = scored[m9] & (~got_hit[m9])

        # --- Skill 10: Sabre_Whip_Over_Parry_Cut ---
        m10 = self.slot_skill == 10
        if np.any(m10):
            whip_spd = np.linalg.norm(my_tip_vel[m10, 1:3], axis=-1)
            rew[m10] += 0.025 * np.clip(whip_spd / 9.0, 0.0, 1.0)
            rew[m10] -= np.where(my_bl[m10] > 0.14, 0.05, 0.0)
            rew[m10] += np.where(scored[m10] & (~got_hit[m10]), 1.2 + speed_bonus[m10], 0.0) - np.where(got_hit[m10], 0.55, 0.0)
            success[m10] = scored[m10] & (~got_hit[m10])

        timeout = self.step_count >= self.slot_max_steps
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

        info = {
            "success_rates": [float(np.mean(h)) if len(h) > 0 else 0.0 for h in self.success_hist],
            "difficulties": self.difficulty.tolist(),
        }
        return self._build_policy_input(), rew, dones, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Train skills_v0_offense_execution micro-skills locally.")
    parser.add_argument("--num-envs", type=int, default=384)
    parser.add_argument("--blade-segments", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--updates", type=int, default=8000)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=2042)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--ckpt-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    args = parser.parse_args()

    cfg = TrainConfig(
        group_name="skills_v0_offense_execution",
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
    )
    env = GroupCMicroEnv(cfg)
    run_training(env, GROUP_C_SKILLS, cfg)


if __name__ == "__main__":
    main()
