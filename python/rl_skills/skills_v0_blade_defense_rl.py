#!/usr/bin/env python3
"""Local Recurrent PPO trainer for skills_v0_blade_defense (GroupBMicroEnv).

Example:
    .venv/bin/python python/rl_skills/train_blade_defense.py --updates 6000 --device auto
    .venv/bin/python python/rl_skills/train_blade_defense.py --updates 20 --device cpu  # quick benchmark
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

GROUP_B_SKILLS: list[SkillSpec] = [
    SkillSpec(0,  2, "Active_Parry_Deflect",   ("foil", "epee", "sabre"), 28, (1.85, 2.35), ("deflect_dir_z", "deflect_dir_y", "riposte_readiness")),
    SkillSpec(1,  4, "Blade_Beat_Takeover",    ("foil", "epee", "sabre"), 26, (1.85, 2.35), ("beat_side", "beat_impulse")),
    SkillSpec(2,  8, "Opposition_Bind_Drive",  ("foil", "epee"),          30, (1.80, 2.30), ("bind_line_norm", "drive_commitment")),
    SkillSpec(3,  9, "Point_In_Line_Hold",     ("foil", "epee", "sabre"), 36, (2.20, 2.85), ("retreat_speed", "threat_anchor_y")),
    SkillSpec(4, 16, "Circular_Counter_Parry", ("foil", "epee", "sabre"), 30, (1.85, 2.35), ("rotation_dir", "catch_line_norm")),
    SkillSpec(5, 17, "Prise_De_Fer_Transport", ("foil", "epee"),          32, (1.80, 2.30), ("transport_type", "target_quadrant_norm")),
    SkillSpec(6, 26, "Yielding_Parry_Cede",    ("foil", "epee"),          30, (1.70, 2.15), ("cede_release_line", "riposte_y", "riposte_z")),
]

NUM_SKILLS = len(GROUP_B_SKILLS)


class GroupBMicroEnv:
    """Rayon-parallel multi-weapon, multi-handedness blade defense & contact env (Group B)."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.dt = cfg.frame_skip / 60.0

        bucket_specs: list[tuple[str, bool, list[int]]] = []
        for weapon in ("foil", "epee", "sabre"):
            valid_skills = [s.local_id for s in GROUP_B_SKILLS if weapon in s.weapons]
            for opp_lh in (False, True):
                bucket_specs.append((weapon, opp_lh, valid_skills))

        weights = np.array([len(b[2]) for b in bucket_specs], dtype=np.float64)
        counts = np.maximum(2, np.round(cfg.num_envs * weights / weights.sum()).astype(int))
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
                spec = GROUP_B_SKILLS[sid]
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

        # Per-episode blade-contact / leverage trackers
        self.ep_parried = np.zeros(self.num_envs, dtype=bool)
        self.ep_beat_won = np.zeros(self.num_envs, dtype=bool)
        self.ep_bind_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_pil_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_was_bound = np.zeros(self.num_envs, dtype=bool)
        self.ep_ceded_won = np.zeros(self.num_envs, dtype=bool)
        self.ep_got_hit = np.zeros(self.num_envs, dtype=bool)

        # Drill opponent randomized attack lines & timings
        self.opp_atk_line = self.rng.integers(0, 4, size=self.num_envs)
        self.opp_atk_tick = self.rng.integers(3, 12, size=self.num_envs)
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
            if sid == 0:  # Active_Parry_Deflect
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.5, 0.5)
                self.goals[i, 2] = self.rng.uniform(0.4, 1.0)
            elif sid == 1:  # Blade_Beat_Takeover
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.5, 1.0)
            elif sid == 2:  # Opposition_Bind_Drive
                self.goals[i, 0] = float(self.rng.choice([-1.0, 0.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.5, 1.0)
            elif sid == 3:  # Point_In_Line_Hold
                self.goals[i, 0] = self.rng.uniform(0.2, 1.0)
                self.goals[i, 1] = self.rng.uniform(-0.15, 0.15)
            elif sid == 4:  # Circular_Counter_Parry
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = float(self.rng.choice([-1.0, 0.0, 1.0]))
            elif sid == 5:  # Prise_De_Fer_Transport
                self.goals[i, 0] = float(self.rng.choice([0.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-1.0, 1.0)
            elif sid == 6:  # Yielding_Parry_Cede
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.20, 0.15)
                self.goals[i, 2] = self.rng.uniform(-0.15, 0.15)

        self.step_count[idxs] = 0
        self.ep_parried[idxs] = False
        self.ep_beat_won[idxs] = False
        self.ep_bind_ticks[idxs] = 0
        self.ep_pil_ticks[idxs] = 0
        self.ep_was_bound[idxs] = False
        self.ep_ceded_won[idxs] = False
        self.ep_got_hit[idxs] = False
        self.opp_atk_line[idxs] = self.rng.integers(0, 4, size=len(idxs))
        self.opp_atk_tick[idxs] = self.rng.integers(0, 4, size=len(idxs))

    def _drill_opponent_actions(self) -> np.ndarray:
        """Pure vectorized NumPy drill opponent controller for Group B `(N, 6)`."""
        N = self.num_envs
        act = np.zeros((N, 6), dtype=np.float32)
        dist = self.obs_p2[:, 0] * 7.0
        is_sabre = self.slot_weapon == 2
        diff = self.difficulty[self.slot_skill]
        t = self.step_count
        act[:, 2] = np.where(is_sabre, 7.0, 1.0)

        # Skill 0: Active_Parry_Deflect — immediate incoming thrusts / Sabre cuts
        m0 = self.slot_skill == 0
        if np.any(m0):
            go = t[m0] >= self.opp_atk_tick[m0]
            act[m0, 0] = np.where(go & (dist[m0] < 2.5), 3.0, 1.0)
            act[m0, 1] = 1.0
            act[m0, 2] = np.where(is_sabre[m0], np.where(self.opp_atk_line[m0] % 2 == 0, 0.0, 7.0), self.opp_atk_line[m0].astype(np.float32))
            act[m0, 3] = np.where(go & is_sabre[m0], -0.70, np.where(self.opp_atk_line[m0] >= 2, -0.22, 0.12))
            act[m0, 4] = np.where(self.opp_atk_line[m0] % 2 == 0, 0.06, -0.22)

        # Skill 1: Blade_Beat_Takeover — extended centerline guard / PiL; evades at high diff
        m1 = self.slot_skill == 1
        if np.any(m1):
            evade = (diff[m1] > 0.6) & (t[m1] % 5 == 0)
            in_q = (self.opp_atk_line[m1] % 2) == 0
            act[m1, 0] = np.where(dist[m1] > 2.2, 1.0, 0.0)
            act[m1, 1] = 1.0
            act[m1, 2] = np.where(evade, 0.0, np.where(in_q, 0.0, np.where(is_sabre[m1], 7.0, 1.0)))
            act[m1, 4] = np.where(evade, -0.35 * diff[m1], np.where(in_q, 0.06, -0.22))

        # Skill 2: Opposition_Bind_Drive — counter-extending guard threatening P1's torso
        m2 = self.slot_skill == 2
        if np.any(m2):
            in_quarte = (self.opp_atk_line[m2] % 2) == 0
            act[m2, 0] = np.where((dist[m2] < 2.15) & (diff[m2] > 0.4), 1.0, 0.0)
            act[m2, 1] = 1.0
            act[m2, 2] = np.where(in_quarte, 0.0, 1.0)
            # Angle Sixte inward so the blade actually threatens P1's torso centerline (realistic bind target)
            act[m2, 4] = np.where(in_quarte, 0.06, -0.24)
            act[m2, 5] = np.where(diff[m2] > 0.5, 1.0, 0.0)

        # Skill 3: Point_In_Line_Hold — marching feint attacker (attempts beat at high diff)
        m3 = self.slot_skill == 3
        if np.any(m3):
            feint_sw = (t[m3] // 3) % 2 == 0
            beat_try = (diff[m3] > 0.65) & (dist[m3] < 2.25) & (t[m3] % 6 < 2)
            act[m3, 0] = np.where(dist[m3] < 1.85, 3.0, 1.0)
            act[m3, 1] = np.where(dist[m3] < 2.1, 1.0, 0.0)
            act[m3, 2] = np.where(feint_sw, 0.0, np.where(is_sabre[m3], 7.0, 1.0))
            act[m3, 4] = np.where(beat_try, 0.45, np.where(feint_sw, -0.22, 0.22))

        # Skill 4: Circular_Counter_Parry — feint in line A then disengage into line B
        m4 = self.slot_skill == 4
        if np.any(m4):
            phase2 = t[m4] >= (self.opp_atk_tick[m4] + 3)
            act[m4, 0] = np.where(phase2 & (dist[m4] < 2.4), 3.0, 1.0)
            act[m4, 1] = 1.0
            line_a = np.where(self.opp_atk_line[m4] % 2 == 0, 0.0, np.where(is_sabre[m4], 7.0, 1.0))
            line_b = np.where(self.opp_atk_line[m4] % 2 == 0, np.where(is_sabre[m4], 7.0, 1.0), 0.0)
            act[m4, 2] = np.where(phase2, line_b, line_a)
            act[m4, 3] = np.where(phase2, -0.25 if not np.any(is_sabre[m4]) else -0.55, 0.25)
            act[m4, 4] = np.where(phase2, 0.35, -0.35) * (0.5 + 0.5 * diff[m4])

        # Skill 5: Prise_De_Fer_Transport — rigid extended Point-in-Line / guard threatening centerline
        m5 = self.slot_skill == 5
        if np.any(m5):
            resist = diff[m5] > 0.5
            in_q = (self.opp_atk_line[m5] % 2) == 0
            act[m5, 0] = np.where(dist[m5] > 2.2, 1.0, 0.0)
            act[m5, 1] = 1.0
            act[m5, 2] = np.where(in_q, 0.0, 1.0)
            act[m5, 4] = np.where(in_q, 0.06, -0.24)
            act[m5, 5] = np.where(resist, 1.0, 0.0)

        # Skill 6: Yielding_Parry_Cede — immediate heavy lateral bind/transport pressure onto P1
        m6 = self.slot_skill == 6
        if np.any(m6):
            sweep = t[m6] >= 1
            act[m6, 0] = np.where(t[m6] >= 4, 3.0, 1.0)
            act[m6, 1] = 1.0
            act[m6, 2] = np.where(sweep, 0.0, 1.0)  # Sixte -> Quarte cross-line bind pressure
            act[m6, 4] = np.where(sweep, -0.28 * (0.5 + 0.5 * diff[m6]), -0.18)
            act[m6, 5] = 1.0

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
        closing = self.obs_p1[:, 1] * 5.0
        my_arm = self.obs_p1[:, 7]
        row = self.obs_p1[:, 43]
        row_reason = np.round(self.obs_p1[:, 48] * 5.0).astype(np.int64)
        my_bl = self.obs_p1[:, 49]
        opp_bl = self.obs_p1[:, 50]
        my_stamina = self.obs_p1[:, 53]
        rear_wall = 7.0 + self.obs_p1[:, 2] * 7.0
        opp_tip = self.obs_p1[:, 39:42]
        my_tip = self.obs_p1[:, 27:30]
        blade_gap = np.linalg.norm(self.obs_p1[:, 21:24] - self.obs_p1[:, 36:39], axis=-1)

        rew = np.zeros(self.num_envs, dtype=np.float32)
        success = np.zeros(self.num_envs, dtype=bool)

        rew -= np.where(my_stamina < 0.25, 0.008, 0.0)
        rew -= np.where(rear_wall < 0.85, 0.015, 0.0)

        # --- Skill 0: Active_Parry_Deflect (MUST parry/deflect before riposte!) ---
        m0 = self.slot_skill == 0
        if np.any(m0):
            parry_ev = (opp_bl[m0] > 0.10) | ((row[m0] > 0.5) & (row_reason[m0] == 4))
            first_p = parry_ev & (~self.ep_parried[m0])
            self.ep_parried[m0] |= parry_ev
            rew[m0] += np.where(first_p, 0.50, 0.0)
            rew[m0] += np.where(self.ep_parried[m0] & (my_tip[m0, 0] > 0.55), 0.03 * self.goals[m0, 2], 0.0)
            rew[m0] += np.where(
                scored[m0] & (~got_hit[m0]) & self.ep_parried[m0],
                1.3,
                np.where(scored[m0] & (~got_hit[m0]), -0.15, 0.0),
            )
            rew[m0] -= np.where(got_hit[m0], 0.6, 0.0)
            success[m0] = (scored[m0] & (~got_hit[m0]) & self.ep_parried[m0]) | (
                (self.step_count[m0] >= self.slot_max_steps[m0]) & self.ep_parried[m0] & (~self.ep_got_hit[m0])
            )

        # --- Skill 1: Blade_Beat_Takeover (MUST beat opponent blade before follow-up!) ---
        m1 = self.slot_skill == 1
        if np.any(m1):
            beat_ev = (opp_bl[m1] > 0.10) | ((row[m1] > 0.5) & (row_reason[m1] == 3))
            first_b = beat_ev & (~self.ep_beat_won[m1])
            self.ep_beat_won[m1] |= beat_ev
            rew[m1] += np.where(first_b, 0.50, 0.0)
            rew[m1] += 0.06 * np.clip(opp_bl[m1] - my_bl[m1], -0.5, 1.0)
            rew[m1] += np.where(
                scored[m1] & (~got_hit[m1]) & self.ep_beat_won[m1],
                1.3,
                np.where(scored[m1] & (~got_hit[m1]), -0.15, 0.0),
            )
            rew[m1] -= np.where(got_hit[m1], 0.55, 0.0)
            success[m1] = (scored[m1] & (~got_hit[m1]) & self.ep_beat_won[m1]) | (
                (self.step_count[m1] >= self.slot_max_steps[m1]) & self.ep_beat_won[m1] & (~self.ep_got_hit[m1])
            )

        # --- Skill 2: Opposition_Bind_Drive ---
        m2 = self.slot_skill == 2
        if np.any(m2):
            bound = opp_bl[m2] > my_bl[m2] + 0.06
            first_bind = bound & (self.ep_bind_ticks[m2] == 0)
            self.ep_bind_ticks[m2] += bound.astype(np.int64)
            has_bind = self.ep_bind_ticks[m2] >= 1
            rew[m2] += np.where(first_bind, 0.35, 0.0)
            rew[m2] += np.where(bound, 0.08, 0.0)
            rew[m2] += np.where(bound & (closing[m2] > 0.25), 0.05 * self.goals[m2, 1], 0.0)
            rew[m2] += np.where(
                scored[m2] & (~got_hit[m2]) & has_bind,
                1.3,
                np.where(scored[m2] & (~got_hit[m2]), -0.15, 0.0),
            )
            rew[m2] -= np.where(got_hit[m2], 0.6, 0.0)
            success[m2] = (scored[m2] & (~got_hit[m2]) & has_bind) | (
                (self.step_count[m2] >= self.slot_max_steps[m2])
                & (self.ep_bind_ticks[m2] >= 4)
                & (~self.ep_got_hit[m2])
            )

        # --- Skill 3: Point_In_Line_Hold ---
        m3 = self.slot_skill == 3
        if np.any(m3):
            good_pil = (my_arm[m3] > 0.85) & (np.abs(my_tip[m3, 2]) < 0.25) & (my_bl[m3] < 0.10)
            self.ep_pil_ticks[m3] += good_pil.astype(np.int64)
            rew[m3] += np.where(good_pil, 0.04, 0.0)
            rew[m3] += np.where((row[m3] > 0.5) & (row_reason[m3] == 1), 0.03, 0.0)
            rew[m3] += np.where(scored[m3] & (~got_hit[m3]), 1.2, 0.0) - np.where(got_hit[m3], 0.6, 0.0)
            success[m3] = (scored[m3] & (~got_hit[m3])) | ((self.step_count[m3] >= self.slot_max_steps[m3]) & (self.ep_pil_ticks[m3] >= 18) & (~self.ep_got_hit[m3]))

        # --- Skill 4: Circular_Counter_Parry (MUST capture disengaging blade!) ---
        m4 = self.slot_skill == 4
        if np.any(m4):
            caught = (opp_bl[m4] > 0.10) | ((row[m4] > 0.5) & (row_reason[m4] == 4))
            first_c = caught & (~self.ep_parried[m4])
            self.ep_parried[m4] |= caught
            rew[m4] += np.where(first_c, 0.55, 0.0)
            rew[m4] += np.where(
                scored[m4] & (~got_hit[m4]) & self.ep_parried[m4],
                1.3,
                np.where(scored[m4] & (~got_hit[m4]), -0.15, 0.0),
            )
            rew[m4] -= np.where(got_hit[m4], 0.6, 0.0)
            success[m4] = (scored[m4] & (~got_hit[m4]) & self.ep_parried[m4]) | (
                (self.step_count[m4] >= self.slot_max_steps[m4]) & self.ep_parried[m4] & (~self.ep_got_hit[m4])
            )

        # --- Skill 5: Prise_De_Fer_Transport (MUST sweep opponent blade off-line!) ---
        m5 = self.slot_skill == 5
        if np.any(m5):
            swept = (opp_bl[m5] > 0.08) & (np.abs(opp_tip[m5, 2]) > 0.18)
            first_sw = swept & (self.ep_bind_ticks[m5] == 0)
            self.ep_bind_ticks[m5] += swept.astype(np.int64)
            has_sw = self.ep_bind_ticks[m5] >= 1
            rew[m5] += np.where(first_sw, 0.40, 0.0)
            rew[m5] += np.where(swept, 0.07, 0.0)
            rew[m5] += 0.04 * np.clip(opp_bl[m5] - my_bl[m5], -0.5, 1.0)
            rew[m5] += np.where(
                scored[m5] & (~got_hit[m5]) & has_sw,
                1.3,
                np.where(scored[m5] & (~got_hit[m5]), -0.15, 0.0),
            )
            rew[m5] -= np.where(got_hit[m5], 0.55, 0.0)
            success[m5] = (scored[m5] & (~got_hit[m5]) & has_sw) | (
                (self.step_count[m5] >= self.slot_max_steps[m5]) & (self.ep_bind_ticks[m5] >= 3) & (~self.ep_got_hit[m5])
            )

        # --- Skill 6: Yielding_Parry_Cede (MUST absorb bind contact & flip leverage!) ---
        m6 = self.slot_skill == 6
        if np.any(m6):
            self.ep_was_bound[m6] |= (my_bl[m6] > 0.05) | (blade_gap[m6] < 0.20)
            flipped = self.ep_was_bound[m6] & (opp_bl[m6] > my_bl[m6] + 0.05)
            first_f = flipped & (~self.ep_ceded_won[m6])
            self.ep_ceded_won[m6] |= flipped
            rew[m6] += np.where(first_f, 0.60, 0.0)
            rew[m6] += np.where(
                scored[m6] & (~got_hit[m6]) & self.ep_ceded_won[m6],
                1.3,
                np.where(scored[m6] & (~got_hit[m6]), -0.15, 0.0),
            )
            rew[m6] -= np.where(got_hit[m6], 0.6, 0.0)
            success[m6] = (scored[m6] & (~got_hit[m6]) & self.ep_ceded_won[m6]) | (
                (self.step_count[m6] >= self.slot_max_steps[m6]) & self.ep_ceded_won[m6] & (~self.ep_got_hit[m6])
            )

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
    parser = argparse.ArgumentParser(description="Train skills_v0_blade_defense micro-skills locally.")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--blade-segments", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--updates", type=int, default=6000)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--ckpt-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    args = parser.parse_args()

    cfg = TrainConfig(
        group_name="skills_v0_blade_defense",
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
    env = GroupBMicroEnv(cfg)
    run_training(env, GROUP_B_SKILLS, cfg)


if __name__ == "__main__":
    main()
