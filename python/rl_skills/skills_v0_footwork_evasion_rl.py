#!/usr/bin/env python3
"""Local Recurrent PPO trainer for skills_v0_footwork_evasion (GroupAMicroEnv).

Example:
    .venv/bin/python python/rl_skills/train_footwork_evasion.py --updates 5000 --device auto
    .venv/bin/python python/rl_skills/train_footwork_evasion.py --updates 20 --device cpu  # quick benchmark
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

GROUP_A_SKILLS: list[SkillSpec] = [
    SkillSpec(0,  1, "Micro_Spacing_Footwork",    ("foil", "epee", "sabre"), 40, (2.0, 3.0), ("desired_dist_m", "guard_height_bias")),
    SkillSpec(1,  5, "Pull_Short_Whiff_Punish",   ("foil", "epee", "sabre"), 35, (2.1, 2.7), ("counter_y", "counter_z", "safety_margin_m")),
    SkillSpec(2, 11, "Box_Explosive_Launch",      ("sabre", "foil"),         16, (3.8, 4.1), ("launch_intensity", "initial_line_bias")),
    SkillSpec(3, 14, "Fleche_Crossing_Burst",     ("foil", "epee"),          28, (2.3, 3.1), ("target_y", "target_z", "pass_side")),
    SkillSpec(4, 15, "Esquive_Counter_Void",      ("foil", "epee", "sabre"), 30, (1.9, 2.5), ("duck_bias", "counter_y", "counter_z")),
    SkillSpec(5, 25, "Sabre_Skyhook_Arm_Counter", ("sabre",),                32, (2.0, 2.6), ("arm_zone_bias", "evasion_depth")),
]

NUM_SKILLS = len(GROUP_A_SKILLS)


class GroupAMicroEnv:
    """Rayon-parallel multi-weapon, multi-handedness micro-episode manager for Group A.

    Uses multiple `sim_py.ParallelFencingEnv` buckets (weapon x opp_handedness) and pure
    vectorized NumPy drill opponents so 256+ envs step at tens of thousands of FPS with
    zero Python per-env bottleneck.
    """

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.dt = cfg.frame_skip / 60.0

        # Build (weapon, opp_left_handed, skill_local_ids) buckets proportional to skill weapon coverage
        bucket_specs: list[tuple[str, bool, list[int]]] = []
        for weapon in ("foil", "epee", "sabre"):
            valid_skills = [s.local_id for s in GROUP_A_SKILLS if weapon in s.weapons]
            for opp_lh in (False, True):
                bucket_specs.append((weapon, opp_lh, valid_skills))

        # Allocate slots across buckets (weighted by number of skills valid in that weapon)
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
                spec = GROUP_A_SKILLS[sid]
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
        self.ep_dist_err_sum = np.zeros(self.num_envs, dtype=np.float32)
        self.ep_evaded = np.zeros(self.num_envs, dtype=bool)
        self.ep_ducked = np.zeros(self.num_envs, dtype=bool)
        self.ep_ever_hit = np.zeros(self.num_envs, dtype=bool)
        self.ep_got_hit = np.zeros(self.num_envs, dtype=bool)
        self.ep_gained_row = np.zeros(self.num_envs, dtype=bool)
        self.prev_fw = np.zeros(self.num_envs, dtype=np.int64)

        # Drill opponent internal phase timers & per-skill difficulty
        self.opp_phase = self.rng.uniform(0.0, 2.0 * np.pi, size=self.num_envs).astype(np.float32)
        self.opp_attack_tick = self.rng.integers(4, 16, size=self.num_envs)
        self.difficulty = np.zeros(NUM_SKILLS, dtype=np.float32)
        self.success_hist = [deque(maxlen=cfg.grad_window) for _ in range(NUM_SKILLS)]
        self.episodes_since_ramp = np.zeros(NUM_SKILLS, dtype=np.int64)

        # Precomputed one-hots
        self.weapon_oh = np.eye(3, dtype=np.float32)[self.slot_weapon]
        self.skill_oh = np.eye(NUM_SKILLS, dtype=np.float32)[self.slot_skill]

    def _sample_goals(self, mask: np.ndarray) -> None:
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            return
        self.goals[idxs] = 0.0
        for i in idxs:
            sid = int(self.slot_skill[i])
            if sid == 0:  # Micro_Spacing_Footwork
                self.goals[i, 0] = self.rng.uniform(1.75, 2.75)
                self.goals[i, 1] = self.rng.uniform(-1.0, 1.0)
            elif sid == 1:  # Pull_Short_Whiff_Punish
                self.goals[i, 0] = self.rng.uniform(-0.22, 0.18)
                self.goals[i, 1] = self.rng.uniform(-0.16, 0.16)
                self.goals[i, 2] = self.rng.uniform(0.12, 0.32)
            elif sid == 2:  # Box_Explosive_Launch
                self.goals[i, 0] = self.rng.uniform(0.6, 1.0)
                self.goals[i, 1] = self.rng.uniform(-1.0, 1.0)
            elif sid == 3:  # Fleche_Crossing_Burst
                self.goals[i, 0] = self.rng.uniform(-0.20, 0.16)
                self.goals[i, 1] = self.rng.uniform(-0.15, 0.15)
                self.goals[i, 2] = float(self.rng.choice([-1.0, 1.0]))
            elif sid == 4:  # Esquive_Counter_Void (Passata Sotto Duck)
                self.goals[i, 0] = 1.0
                self.goals[i, 1] = self.rng.uniform(-0.28, 0.05)
                self.goals[i, 2] = self.rng.uniform(-0.14, 0.14)
            elif sid == 5:  # Sabre_Skyhook_Arm_Counter
                self.goals[i, 0] = self.rng.uniform(-1.0, 1.0)
                self.goals[i, 1] = self.rng.uniform(0.4, 1.0)

        self.step_count[idxs] = 0
        self.ep_dist_err_sum[idxs] = 0.0
        self.ep_evaded[idxs] = False
        self.ep_ducked[idxs] = False
        self.ep_ever_hit[idxs] = False
        self.ep_got_hit[idxs] = False
        self.ep_gained_row[idxs] = False
        self.opp_phase[idxs] = self.rng.uniform(0.0, 2.0 * np.pi, size=len(idxs))
        self.opp_attack_tick[idxs] = self.rng.integers(3, 14, size=len(idxs))

    def _drill_opponent_actions(self) -> np.ndarray:
        """Pure vectorized NumPy drill opponent controller for Group A `(N, 6)`."""
        N = self.num_envs
        act = np.zeros((N, 6), dtype=np.float32)
        dist = self.obs_p2[:, 0] * 7.0
        is_sabre = self.slot_weapon == 2
        act[:, 2] = np.where(is_sabre, 7.0, 1.0)  # Tierce in Sabre, Sixte in Foil/Epee
        diff = self.difficulty[self.slot_skill]
        t = self.step_count

        # Skill 0: Micro_Spacing_Footwork — oscillating advance/retreat opponent
        m0 = self.slot_skill == 0
        if np.any(m0):
            freq = 0.20 + 0.35 * diff[m0]
            wave = np.sin(self.opp_phase[m0] + t[m0] * freq)
            act[m0, 0] = np.where(wave > 0.25, 1.0, np.where(wave < -0.25, 2.0, 0.0))
            act[m0, 1] = np.where((diff[m0] > 0.5) & (dist[m0] < 2.1), 1.0, 0.0)
            act[m0, 5] = np.where(diff[m0] > 0.4, 1.0, 0.0)

        # Skill 1: Pull_Short_Whiff_Punish — commits to lunge/cut at attack_tick
        m1 = self.slot_skill == 1
        if np.any(m1):
            atk = t[m1] >= self.opp_attack_tick[m1]
            in_lunge = atk & (t[m1] < self.opp_attack_tick[m1] + 5)
            recovering = t[m1] >= self.opp_attack_tick[m1] + 5
            act[m1, 0] = np.where(in_lunge, 3.0, np.where(recovering, 4.0, 1.0))
            act[m1, 1] = np.where(in_lunge, 1.0, 0.0)
            act[m1, 3] = np.where(in_lunge & is_sabre[m1], -0.65, 0.05)
            act[m1, 5] = np.where(diff[m1] > 0.5, 1.0, 0.0)

        # Skill 2: Box_Explosive_Launch — charges off the line at speed scaled by difficulty
        m2 = self.slot_skill == 2
        if np.any(m2):
            delay = np.round((1.0 - diff[m2]) * 4.0).astype(np.int64)
            go = t[m2] >= delay
            close = dist[m2] < 2.35
            act[m2, 0] = np.where(go & close, 3.0, np.where(go, 1.0, 0.0))
            act[m2, 1] = np.where(go, 1.0, 0.0)
            act[m2, 3] = np.where(close & is_sabre[m2], -0.75, 0.20)
            act[m2, 5] = np.where(diff[m2] > 0.4, 1.0, 0.0)

        # Skill 3: Fleche_Crossing_Burst — retreating guard, counter-hits at high difficulty
        m3 = self.slot_skill == 3
        if np.any(m3):
            ret = (dist[m3] < 2.6) & (diff[m3] > 0.25)
            counter = (dist[m3] < 1.95) & (diff[m3] > 0.65)
            act[m3, 0] = np.where(ret, 2.0, 0.0)
            act[m3, 1] = np.where(counter, 1.0, 0.0)
            act[m3, 2] = np.where((t[m3] % 6 < 3) & (diff[m3] > 0.5), 0.0, 1.0)

        # Skill 4: Esquive_Counter_Void — committed high-line lunge / Sabre head cut
        m4 = self.slot_skill == 4
        if np.any(m4):
            atk = t[m4] >= self.opp_attack_tick[m4]
            act[m4, 0] = np.where(atk & (dist[m4] < 2.6), 3.0, 1.0)
            act[m4, 1] = np.where(atk, 1.0, 0.0)
            act[m4, 2] = np.where(is_sabre[m4], 0.0, 1.0)
            act[m4, 3] = np.where(is_sabre[m4], np.where(t[m4] < self.opp_attack_tick[m4] + 2, 0.85, -0.75), 0.28)

        # Skill 5: Sabre_Skyhook_Arm_Counter — marching Sabre feint-cut pressure
        m5 = self.slot_skill == 5
        if np.any(m5):
            finish = (dist[m5] < 2.15) | (t[m5] >= self.opp_attack_tick[m5] + 4)
            act[m5, 0] = np.where(finish, 3.0, 1.0)
            act[m5, 1] = 1.0
            act[m5, 2] = np.where(finish, 0.0, 7.0)
            act[m5, 3] = np.where(finish, -0.72, 0.55)
            act[m5, 5] = np.where(diff[m5] > 0.4, 1.0, 0.0)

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
        self.ep_ever_hit |= scored
        self.ep_got_hit |= got_hit

        # Extract key observables
        dist = self.obs_p1[:, 0] * 7.0
        closing = self.obs_p1[:, 1] * 5.0
        my_vx = self.obs_p1[:, 3] * 5.0
        my_arm = self.obs_p1[:, 7]
        my_fw = np.round(self.obs_p1[:, 5] * 7.0).astype(np.int64)
        opp_fw = np.round(self.obs_p1[:, 10] * 7.0).astype(np.int64)
        row = self.obs_p1[:, 43]
        cac = self.obs_p1[:, 44]
        my_stance = self.obs_p1[:, 52]
        my_stamina = self.obs_p1[:, 53]
        rear_wall = 7.0 + self.obs_p1[:, 2] * 7.0
        my_tip = self.obs_p1[:, 27:30]
        opp_hand = self.obs_p1[:, 61:64]

        rew = np.zeros(self.num_envs, dtype=np.float32)
        success = np.zeros(self.num_envs, dtype=bool)

        # Mild universal stamina & rear-wall hygiene (v3.1 tournament physics)
        rew -= np.where(my_stamina < 0.25, 0.008, 0.0)
        rew -= np.where(rear_wall < 0.85, 0.015, 0.0)

        # --- Skill 0: Micro_Spacing_Footwork ---
        m0 = self.slot_skill == 0
        if np.any(m0):
            err = np.abs(dist[m0] - self.goals[m0, 0])
            self.ep_dist_err_sum[m0] += err
            rew[m0] += 0.08 * np.exp(-((err / 0.25) ** 2))
            # Penalize jerky reversals / Planting (code 3)
            rew[m0] -= np.where(my_fw[m0] == 3, 0.03, 0.0)
            rew[m0] -= np.where(got_hit[m0], 0.6, 0.0)

        # --- Skill 1: Pull_Short_Whiff_Punish ---
        m1 = self.slot_skill == 1
        if np.any(m1):
            opp_rec = (opp_fw[m1] == 6) & (~self.ep_got_hit[m1])
            first_evade = opp_rec & (~self.ep_evaded[m1])
            self.ep_evaded[m1] |= opp_rec
            rew[m1] += np.where(first_evade, 0.35, 0.0)
            rew[m1] += np.where(self.ep_evaded[m1] & (closing[m1] > 0.5), 0.04, 0.0)
            rew[m1] += np.where(scored[m1], 1.0, 0.0) - np.where(got_hit[m1], 0.5, 0.0)
            success[m1] = scored[m1] & (~self.ep_got_hit[m1])

        # --- Skill 2: Box_Explosive_Launch ---
        m2 = self.slot_skill == 2
        if np.any(m2):
            got_row = (row[m2] > 0.5) & (~self.ep_gained_row[m2])
            self.ep_gained_row[m2] |= (row[m2] > 0.5)
            rew[m2] += 0.03 * np.clip(my_vx[m2] / 3.5, 0.0, 1.2) * self.goals[m2, 0]
            rew[m2] += 0.02 * my_arm[m2]
            rew[m2] += np.where(got_row, 0.40, 0.0)
            rew[m2] += np.where(scored[m2], 1.0, 0.0) - np.where(got_hit[m2], 0.5, 0.0)
            success[m2] = scored[m2] | ((self.step_count[m2] >= self.slot_max_steps[m2]) & (row[m2] > 0.5) & (~self.ep_got_hit[m2]))

        # --- Skill 3: Fleche_Crossing_Burst ---
        m3 = self.slot_skill == 3
        if np.any(m3):
            is_fleche = my_fw[m3] == 7
            rew[m3] += np.where(is_fleche & (my_arm[m3] > 0.75), 0.05, 0.0)
            rew[m3] += 0.02 * np.clip(closing[m3] / 4.0, 0.0, 1.2)
            rew[m3] -= np.where(cac[m3] > 0.5, 0.08, 0.0)
            rew[m3] += np.where(scored[m3], 1.0, 0.0) - np.where(got_hit[m3], 0.5, 0.0)
            success[m3] = scored[m3] & (~got_hit[m3])

        # --- Skill 4: Esquive_Counter_Void (Passata Sotto Duck) ---
        m4 = self.slot_skill == 4
        if np.any(m4):
            in_duck = my_stance[m4] > 0.75
            self.ep_ducked[m4] |= in_duck
            rew[m4] += np.where(in_duck & (dist[m4] < 2.2), 0.04, 0.0)
            rew[m4] += np.where(in_duck & (my_arm[m4] > 0.7), 0.03, 0.0)
            rew[m4] += np.where(scored[m4] & self.ep_ducked[m4], 1.2, np.where(scored[m4], 0.7, 0.0))
            rew[m4] -= np.where(got_hit[m4], 0.5, 0.0)
            success[m4] = scored[m4] & (~got_hit[m4]) & self.ep_ducked[m4]

        # --- Skill 5: Sabre_Skyhook_Arm_Counter ---
        m5 = self.slot_skill == 5
        if np.any(m5):
            tip_to_hand = np.linalg.norm(my_tip[m5] - opp_hand[m5], axis=-1)
            rew[m5] += 0.05 * np.exp(-((tip_to_hand / 0.35) ** 2))
            rew[m5] += np.where(scored[m5] & (~got_hit[m5]), 1.1, 0.0)
            rew[m5] -= np.where(got_hit[m5], 0.55, 0.0)
            success[m5] = scored[m5] & (~got_hit[m5])

        timeout = self.step_count >= self.slot_max_steps
        # Evaluate horizon success for Skill 0 (Micro_Spacing_Footwork)
        m0_end = m0 & timeout
        if np.any(m0_end):
            mean_err = self.ep_dist_err_sum[m0_end] / np.maximum(self.step_count[m0_end], 1)
            ok0 = (mean_err < 0.24) & (~self.ep_got_hit[m0_end])
            rew[m0_end] += np.where(ok0, 0.8, -0.2)
            success[m0_end] = ok0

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
            # Only warmup non-Box skills (Box starts near en-garde)
            self._warmup_positions(dones)
            self.prev_obs_p1[dones] = self.obs_p1[dones]

        info = {
            "success_rates": [float(np.mean(h)) if len(h) > 0 else 0.0 for h in self.success_hist],
            "difficulties": self.difficulty.tolist(),
        }
        return self._build_policy_input(), rew, dones, info


def main() -> None:
    parser = argparse.ArgumentParser(description="Train skills_v0_footwork_evasion micro-skills locally.")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--blade-segments", type=int, default=4)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--updates", type=int, default=5000)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--ckpt-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    args = parser.parse_args()

    cfg = TrainConfig(
        group_name="skills_v0_footwork_evasion",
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
    env = GroupAMicroEnv(cfg)
    run_training(env, GROUP_A_SKILLS, cfg)


if __name__ == "__main__":
    main()
