#!/usr/bin/env python3
"""Local Recurrent PPO trainer for skills_v8_footwork_evasion (Group A v6, 8 skills, height-augmented, 16-segment blades).

v1 upgrades over v0:
  - Upgraded to full 16-segment elastic blade physics (`--blade-segments 16`).
  - Added #27 `Sabre_Shielded_March_Advance` (knuckle-bow occluded march vs skyhook/stop-cut).
  - Strict physical gating on #5 (must evade first) and #15 (must duck first).
  - Explicit Foil off-target halt and counter-extension-into-opp-RoW penalties.

Example:
    .venv/bin/python python/rl_skills/skills_v8_footwork_evasion_rl.py --updates 5000 --device auto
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

from fencing_sdk.perception import BatchPerceptionDelayBuffer
from rl_skills.common import (
    OBS_DIM,
    WEAPON_TO_IDX,
    SkillSpec,
    TrainConfig,
    compute_kinematic_features,
    run_training,
)

GROUP_A_SKILLS: list[SkillSpec] = [
    SkillSpec(0,  1, "Micro_Spacing_Footwork",       ("foil", "epee", "sabre"), 40, (2.0, 3.0), ("desired_dist_m", "guard_height_bias")),
    SkillSpec(1,  5, "Pull_Short_Whiff_Punish",      ("foil", "epee", "sabre"), 35, (2.1, 2.7), ("counter_y", "counter_z", "safety_margin_m")),
    SkillSpec(2, 11, "Box_Explosive_Launch",         ("sabre", "foil"),         16, (3.8, 4.1), ("launch_intensity", "initial_line_bias")),
    SkillSpec(3, 14, "Fleche_Crossing_Burst",        ("foil", "epee"),          28, (2.3, 3.1), ("target_y", "target_z", "pass_side")),
    SkillSpec(4, 15, "Esquive_Counter_Void",         ("foil", "epee", "sabre"), 30, (1.9, 2.5), ("duck_bias", "counter_y", "counter_z")),
    SkillSpec(5, 25, "Sabre_Skyhook_Arm_Counter",    ("sabre",),                32, (2.0, 2.6), ("arm_zone_bias", "evasion_depth")),
    SkillSpec(6, 27, "Sabre_Shielded_March_Advance", ("sabre",),                34, (2.1, 2.9), ("march_tempo", "shield_side")),
    SkillSpec(7, 38, "Crash_In_Jam_Evade",           ("foil", "epee", "sabre"), 34, (1.95, 2.55), ("jam_side", "pocket_depth_m")),
    SkillSpec(8, 40, "Balestra_Burst_Entry",         ("epee", "foil", "sabre"), 44, (2.40, 3.25), ("target_dy", "aggression")),
    SkillSpec(9, 41, "Stutter_Step_Gather_Feint",    ("sabre", "foil"),         48, (2.30, 3.10), ("feint_cadence", "commit_dir")),
    SkillSpec(10, 42, "Deep_Crouch_Duck_Void",       ("foil", "epee"),          44, (1.50, 2.25), ("void_side", "counter_dy")),
    SkillSpec(11, 49, "Bond_En_Arriere_Leap",        ("epee", "foil", "sabre"), 40, (1.75, 2.45), ("evade_margin_m", "riposte_urgency")),
    SkillSpec(12, 50, "Forward_Momentum_Leap",       ("epee", "foil", "sabre"), 44, (2.55, 3.45), ("target_dy", "aggression")),
    SkillSpec(13, 51, "Leap_Tempo_Break",            ("epee", "foil", "sabre"), 46, (2.10, 2.95), ("break_dir", "follow_up")),
    SkillSpec(14, 52, "Stance_Height_Loom_Feint",    ("epee", "foil", "sabre"), 44, (2.05, 2.85), ("loom_dir", "commit_y")),
]

V6_HEIGHT_PAIRS: tuple[tuple[float, float], ...] = (
    (1.62, 2.00),  # Compact vs Very Tall (wider v11 angular/looming invariance)
    (2.00, 1.62),  # Very Tall vs Compact
    (1.80, 1.80),  # Default baseline
    (1.71, 1.91),  # Asymmetric mid-range
)
V6_FIRMNESS_CYCLE: tuple[str, ...] = ("flexible", "medium", "firm", "extra_firm")


NUM_SKILLS = len(GROUP_A_SKILLS)


class GroupAV8MicroEnv:
    """Rayon-parallel multi-weapon, multi-handedness micro-episode manager for Group A v1."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.dt = cfg.frame_skip / 60.0

        bucket_specs: list[tuple[str, bool, list[int], float, float, str, str]] = []
        for weapon in ("foil", "epee", "sabre"):
            valid_skills = [s.local_id for s in GROUP_A_SKILLS if weapon in s.weapons]
            for opp_lh in (False, True):
                for h_i, (h1, h2) in enumerate(V6_HEIGHT_PAIRS):
                    if opp_lh and h_i == 3:
                        h1, h2 = h2, h1
                    f1 = V6_FIRMNESS_CYCLE[h_i % 4]
                    f2 = V6_FIRMNESS_CYCLE[(h_i + 1) % 4]
                    bucket_specs.append((weapon, opp_lh, valid_skills, h1, h2, f1, f2))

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
        self.ep_dist_err_sum = np.zeros(self.num_envs, dtype=np.float32)
        self.ep_evaded = np.zeros(self.num_envs, dtype=bool)
        self.ep_ducked = np.zeros(self.num_envs, dtype=bool)
        self.ep_ever_hit = np.zeros(self.num_envs, dtype=bool)
        self.ep_got_hit = np.zeros(self.num_envs, dtype=bool)
        self.ep_gained_row = np.zeros(self.num_envs, dtype=bool)
        self.ep_march_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_min_dist = np.full(self.num_envs, 9.0, dtype=np.float32)
        self.ep_jammed = np.zeros(self.num_envs, dtype=bool)
        self.ep_balestra_mom = np.zeros(self.num_envs, dtype=bool)
        self.ep_stutter_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_leaped_back = np.zeros(self.num_envs, dtype=bool)
        self.ep_leaped_fwd = np.zeros(self.num_envs, dtype=bool)
        self.ep_leaped_tempo = np.zeros(self.num_envs, dtype=bool)
        self.ep_loom_shifted = np.zeros(self.num_envs, dtype=bool)
        self.ep_loom_init_stance = np.zeros(self.num_envs, dtype=np.float32)

        self.opp_phase = self.rng.uniform(0.0, 2.0 * np.pi, size=self.num_envs).astype(np.float32)
        self.opp_attack_tick = self.rng.integers(4, 16, size=self.num_envs)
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
            elif sid == 6:  # Sabre_Shielded_March_Advance
                self.goals[i, 0] = self.rng.uniform(0.5, 1.0)
                self.goals[i, 1] = float(self.rng.choice([-1.0, 1.0]))
            elif sid == 7:  # Crash_In_Jam_Evade
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(1.20, 1.48)
            elif sid == 8:  # Balestra_Burst_Entry
                self.goals[i, 0] = self.rng.uniform(-0.15, 0.25)
                self.goals[i, 1] = self.rng.uniform(0.6, 1.0)
            elif sid == 9:  # Stutter_Step_Gather_Feint
                self.goals[i, 0] = self.rng.uniform(0.3, 1.0)
                self.goals[i, 1] = float(self.rng.choice([-1.0, 1.0]))
            elif sid == 10:  # Deep_Crouch_Duck_Void
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.15, 0.20)
            elif sid == 11:  # Bond_En_Arriere_Leap (explosive backward defensive leap + counter/reset)
                self.goals[i, 0] = self.rng.uniform(2.05, 2.65)
                self.goals[i, 1] = self.rng.uniform(0.3, 1.0)
            elif sid == 12:  # Forward_Momentum_Leap (coil forward momentum -> lateral leap -> finish)
                self.goals[i, 0] = self.rng.uniform(-0.15, 0.22)
                self.goals[i, 1] = self.rng.uniform(0.6, 1.0)
            elif sid == 13:  # Leap_Tempo_Break (goal-directed broken-rhythm back/fwd leap)
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.4, 1.0)
            elif sid == 14:  # Stance_Height_Loom_Feint (HIGH<->DEEP/DUCK silhouette shift + finish)
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.18, 0.22)

        self.step_count[idxs] = 0
        self.ep_dist_err_sum[idxs] = 0.0
        self.ep_evaded[idxs] = False
        self.ep_ducked[idxs] = False
        self.ep_ever_hit[idxs] = False
        self.ep_got_hit[idxs] = False
        self.ep_gained_row[idxs] = False
        self.ep_march_ticks[idxs] = 0
        self.ep_min_dist[idxs] = 9.0
        self.ep_jammed[idxs] = False
        self.ep_balestra_mom[idxs] = False
        self.ep_stutter_ticks[idxs] = 0
        self.ep_leaped_back[idxs] = False
        self.ep_leaped_fwd[idxs] = False
        self.ep_leaped_tempo[idxs] = False
        self.ep_loom_shifted[idxs] = False
        self.ep_loom_init_stance[idxs] = self.obs_p1[idxs, 52]
        self.opp_phase[idxs] = self.rng.uniform(0.0, 2.0 * np.pi, size=len(idxs))
        self.opp_attack_tick[idxs] = self.rng.integers(3, 14, size=len(idxs))

    def _drill_opponent_actions(self) -> np.ndarray:
        """Pure vectorized NumPy drill opponent controller for Group A v1 `(N, 6)`."""
        N = self.num_envs
        act = np.zeros((N, 6), dtype=np.float32)
        dist = self.obs_p2[:, 0] * 7.0
        is_sabre = self.slot_weapon == 2
        act[:, 2] = np.where(is_sabre, 7.0, 1.0)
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

        # Skill 6: Sabre_Shielded_March_Advance — retreating skyhook / arm stop-cut counter-attacker
        m6 = self.slot_skill == 6
        if np.any(m6):
            snipe = (dist[m6] < 2.35) & ((t[m6] % 5) < (2 + np.round(diff[m6] * 2).astype(np.int64)))
            act[m6, 0] = np.where(dist[m6] < 2.25, 2.0, 0.0)  # Retreat while throwing arm stop-cuts
            act[m6, 1] = np.where(snipe, 1.0, 0.0)
            act[m6, 2] = np.where((t[m6] // 4) % 2 == 0, 7.0, 0.0)  # Alternate Tierce/Quarte stop-cut angles
            act[m6, 3] = np.where(snipe, -0.58, 0.45)  # Snap down onto P1's advancing wrist/forearm
            act[m6, 4] = np.where((t[m6] // 4) % 2 == 0, -0.20, 0.20)
            act[m6, 5] = np.where(diff[m6] > 0.45, 1.0, 0.0)

        # Skill 7 (#38): Crash_In_Jam_Evade — incoming extended straight lunge / cut
        m7 = self.slot_skill == 7
        if np.any(m7):
            atk = t[m7] >= np.maximum(2, self.opp_attack_tick[m7] - 3)
            act[m7, 0] = np.where(atk & (dist[m7] > 1.45), 3.0, np.where(dist[m7] > 1.90, 1.0, 0.0))
            act[m7, 1] = np.where(atk | (dist[m7] < 2.25), 1.0, 0.0)
            act[m7, 2] = np.where(is_sabre[m7], 7.0, 1.0)
            act[m7, 3] = np.where(atk & is_sabre[m7], -0.68, 0.06)
            act[m7, 5] = np.where(diff[m7] > 0.4, 1.0, 0.0)

        # Skill 8 (#40): Balestra_Burst_Entry — retreating/guarding defender
        m8 = self.slot_skill == 8
        if np.any(m8):
            act[m8, 0] = np.where((dist[m8] < 2.20) & (diff[m8] > 0.35), 2.0, 0.0)
            act[m8, 1] = np.where((dist[m8] < 1.95) & (diff[m8] > 0.50), 1.0, 0.0)
            act[m8, 2] = np.where((t[m8] // 5) % 2 == 0, 1.0, 0.0)

        # Skill 9 (#41): Stutter_Step_Gather_Feint — reactive 4m box opponent
        m9 = self.slot_skill == 9
        if np.any(m9):
            rush = (t[m9] >= 4) & (t[m9] <= 18)
            act[m9, 0] = np.where(rush, np.where(dist[m9] > 1.95, 1.0, 3.0), 0.0)
            act[m9, 1] = np.where(rush & (dist[m9] < 2.15), 1.0, 0.0)
            act[m9, 2] = 0.0

        # Skill 10 (#42): Deep_Crouch_Duck_Void — high-line chest thrust attacker
        m10 = self.slot_skill == 10
        if np.any(m10):
            atk = (t[m10] >= 3) & (t[m10] <= 20)
            act[m10, 0] = np.where(atk, np.where(dist[m10] > 1.85, 1.0, 3.0), 0.0)
            act[m10, 1] = np.where(atk, 1.0, 0.0)
            act[m10, 2] = 0.0
            act[m10, 3] = 0.15  # high chest thrust to void under

        # Skill 11 (#49): Bond_En_Arriere_Leap — aggressive incoming lunge/cut attacker
        m11 = self.slot_skill == 11
        if np.any(m11):
            atk = t[m11] >= np.maximum(2, self.opp_attack_tick[m11] - 2)
            in_lunge = atk & (t[m11] < self.opp_attack_tick[m11] + 5)
            recovering = t[m11] >= self.opp_attack_tick[m11] + 5
            act[m11, 0] = np.where(in_lunge, 3.0, np.where(recovering, 4.0, 1.0))
            act[m11, 1] = np.where(in_lunge | (dist[m11] < 2.25), 1.0, 0.0)
            act[m11, 2] = np.where(is_sabre[m11], 7.0, 1.0)
            act[m11, 3] = np.where(in_lunge & is_sabre[m11], -0.68, 0.06)
            act[m11, 5] = np.where(diff[m11] > 0.45, 1.0, 0.0)

        # Skill 12 (#50): Forward_Momentum_Leap — retreating defender at long measure
        m12 = self.slot_skill == 12
        if np.any(m12):
            ret = (dist[m12] < 2.55) & (diff[m12] > 0.20)
            ctr = (dist[m12] < 1.95) & (diff[m12] > 0.55)
            act[m12, 0] = np.where(ret, 2.0, 0.0)
            act[m12, 1] = np.where(ctr, 1.0, 0.0)
            act[m12, 2] = np.where((t[m12] // 5) % 2 == 0, 1.0, 0.0)

        # Skill 13 (#51): Leap_Tempo_Break — reactive mid-distance opponent who lunges when closed
        m13 = self.slot_skill == 13
        if np.any(m13):
            trig = (dist[m13] < 2.25) | (t[m13] >= self.opp_attack_tick[m13])
            in_atk = trig & (t[m13] < self.opp_attack_tick[m13] + 6)
            act[m13, 0] = np.where(in_atk, np.where(dist[m13] > 2.0, 1.0, 3.0), np.where(dist[m13] < 2.1, 2.0, 0.0))
            act[m13, 1] = np.where(in_atk & (dist[m13] < 2.35), 1.0, 0.0)
            act[m13, 2] = np.where(is_sabre[m13], 7.0, 0.0)
            act[m13, 3] = np.where(in_atk & is_sabre[m13], -0.60, 0.05)

        # Skill 14 (#52): Stance_Height_Loom_Feint — reactive defender who bites/parries early when approached
        m14 = self.slot_skill == 14
        if np.any(m14):
            bite = (dist[m14] < 2.45) & (t[m14] >= self.opp_attack_tick[m14])
            act[m14, 0] = np.where(bite & (dist[m14] < 2.15), 2.0, np.where(dist[m14] > 2.6, 1.0, 0.0))
            act[m14, 1] = np.where(bite & (diff[m14] > 0.35), 1.0, 0.0)
            act[m14, 2] = np.where((t[m14] // 4) % 2 == 0, 1.0, 0.0)
            act[m14, 5] = np.where(diff[m14] > 0.5, 1.0, 0.0)

        return act

    def _step_buckets_n(self, p1_act: np.ndarray, p2_act: np.ndarray, n_steps: int) -> tuple[np.ndarray, np.ndarray]:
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
        self.ep_ever_hit |= scored
        self.ep_got_hit |= got_hit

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
        is_foil = self.slot_weapon == 1

        rew = np.zeros(self.num_envs, dtype=np.float32)
        success = np.zeros(self.num_envs, dtype=bool)
        timeout = self.step_count >= self.slot_max_steps

        # Universal stamina, rear-wall, and Foil off-target / RoW hygiene
        rew -= np.where(my_stamina < 0.25, 0.008, 0.0)
        rew -= np.where(rear_wall < 0.85, 0.015, 0.0)
        foil_off_target = is_foil & sim_done & (~scored) & (~got_hit) & (~timeout)
        rew -= np.where(foil_off_target, 0.25, 0.0)
        rew -= np.where(is_foil & (row < -0.5) & (my_arm > 0.80) & (dist < 2.20), 0.025, 0.0)

        # --- Skill 0: Micro_Spacing_Footwork ---
        m0 = self.slot_skill == 0
        if np.any(m0):
            err = np.abs(dist[m0] - self.goals[m0, 0])
            self.ep_dist_err_sum[m0] += err
            rew[m0] += 0.08 * np.exp(-((err / 0.25) ** 2))
            rew[m0] -= np.where(my_fw[m0] == 3, 0.03, 0.0)
            rew[m0] -= np.where(got_hit[m0], 0.6, 0.0)

        # --- Skill 1: Pull_Short_Whiff_Punish (MUST evade/whiff opponent before punishing!) ---
        m1 = self.slot_skill == 1
        if np.any(m1):
            opp_rec = (opp_fw[m1] == 6) & (~self.ep_got_hit[m1])
            first_evade = opp_rec & (~self.ep_evaded[m1])
            self.ep_evaded[m1] |= opp_rec
            rew[m1] += np.where(first_evade, 0.40, 0.0)
            rew[m1] += np.where(self.ep_evaded[m1] & (closing[m1] > 0.5), 0.04, 0.0)
            rew[m1] += np.where(
                scored[m1] & (~got_hit[m1]) & self.ep_evaded[m1],
                1.25,
                np.where(scored[m1] & (~got_hit[m1]), -0.10, 0.0),
            ) - np.where(got_hit[m1], 0.55, 0.0)
            success[m1] = scored[m1] & (~got_hit[m1]) & self.ep_evaded[m1]

        # --- Skill 2: Box_Explosive_Launch ---
        m2 = self.slot_skill == 2
        if np.any(m2):
            got_row = (row[m2] > 0.5) & (~self.ep_gained_row[m2])
            self.ep_gained_row[m2] |= (row[m2] > 0.5)
            rew[m2] += 0.03 * np.clip(my_vx[m2] / 3.5, 0.0, 1.2) * self.goals[m2, 0]
            rew[m2] += 0.02 * my_arm[m2]
            rew[m2] += np.where(got_row, 0.40, 0.0)
            rew[m2] += np.where(scored[m2] & (~got_hit[m2]), 1.0, 0.0) - np.where(got_hit[m2], 0.5, 0.0)
            success[m2] = (scored[m2] & (~got_hit[m2])) | (
                timeout[m2] & (row[m2] > 0.5) & (~self.ep_got_hit[m2])
            )

        # --- Skill 3: Fleche_Crossing_Burst ---
        m3 = self.slot_skill == 3
        if np.any(m3):
            is_fleche = my_fw[m3] == 7
            rew[m3] += np.where(is_fleche & (my_arm[m3] > 0.75), 0.05, 0.0)
            rew[m3] += 0.02 * np.clip(closing[m3] / 4.0, 0.0, 1.2)
            rew[m3] -= np.where(cac[m3] > 0.5, 0.08, 0.0)
            rew[m3] += np.where(scored[m3] & (~got_hit[m3]), 1.1, 0.0) - np.where(got_hit[m3], 0.5, 0.0)
            success[m3] = scored[m3] & (~got_hit[m3])

        # --- Skill 4: Esquive_Counter_Void (MUST duck under incoming attack, no timeout farming!) ---
        m4 = self.slot_skill == 4
        if np.any(m4):
            in_duck = my_stance[m4] > 0.75
            first_duck = in_duck & (~self.ep_ducked[m4])
            self.ep_ducked[m4] |= in_duck
            rew[m4] += np.where(first_duck, 0.25, 0.0)
            rew[m4] -= np.where(timeout[m4] & (~scored[m4]), 0.25, 0.0)
            rew[m4] += np.where(
                scored[m4] & (~got_hit[m4]) & self.ep_ducked[m4],
                1.25,
                np.where(scored[m4] & (~got_hit[m4]), -0.10, 0.0),
            ) - np.where(got_hit[m4], 0.55, 0.0)
            success[m4] = scored[m4] & (~got_hit[m4]) & self.ep_ducked[m4]

        # --- Skill 5: Sabre_Skyhook_Arm_Counter ---
        m5 = self.slot_skill == 5
        if np.any(m5):
            tip_to_hand = np.linalg.norm(my_tip[m5] - opp_hand[m5], axis=-1)
            rew[m5] += 0.05 * np.exp(-((tip_to_hand / 0.35) ** 2))
            rew[m5] += np.where(scored[m5] & (~got_hit[m5]), 1.1, 0.0)
            rew[m5] -= np.where(got_hit[m5], 0.55, 0.0)
            success[m5] = scored[m5] & (~got_hit[m5])

        # --- Skill 6: Sabre_Shielded_March_Advance (march with RoW & knuckle-bow occlusion, zero arm hits!) ---
        m6 = self.slot_skill == 6
        if np.any(m6):
            marching = (my_vx[m6] > 0.35) & (row[m6] > 0.5) & (my_arm[m6] > 0.25)
            self.ep_march_ticks[m6] += marching.astype(np.int64)
            self.ep_min_dist[m6] = np.minimum(self.ep_min_dist[m6], dist[m6])
            rew[m6] += np.where(marching, 0.045, -0.015)
            rew[m6] += np.where(scored[m6] & (~got_hit[m6]) & (self.ep_march_ticks[m6] >= 4), 1.25, 0.0)
            rew[m6] -= np.where(got_hit[m6], 0.70, 0.0)
            success[m6] = (scored[m6] & (~got_hit[m6]) & (self.ep_march_ticks[m6] >= 4)) | (
                timeout[m6] & (~self.ep_got_hit[m6]) & (self.ep_march_ticks[m6] >= 12) & (self.ep_min_dist[m6] < 1.90)
            )

        # --- Skill 7 (#38): Crash_In_Jam_Evade (close forward inside <1.38m without getting hit or corps-a-corps) ---
        m7 = self.slot_skill == 7
        if np.any(m7):
            in_jam = (dist[m7] < self.goals[m7, 1]) & (cac[m7] < 0.45) & (~got_hit[m7])
            first_jam = in_jam & (~self.ep_jammed[m7])
            self.ep_jammed[m7] |= in_jam
            rew[m7] += np.where(first_jam, 0.40, 0.0)
            rew[m7] += np.where((~self.ep_jammed[m7]) & (my_vx[m7] > 0.40), 0.025, 0.0)
            rew[m7] -= np.where(cac[m7] > 0.45, 0.35, 0.0)
            rew[m7] += np.where(
                scored[m7] & (~got_hit[m7]) & self.ep_jammed[m7],
                1.35,
                np.where(scored[m7] & (~got_hit[m7]), -0.15, 0.0),
            ) - np.where(got_hit[m7], 0.65, 0.0)
            success[m7] = (scored[m7] & (~got_hit[m7]) & self.ep_jammed[m7]) | (
                timeout[m7] & self.ep_jammed[m7] & (~self.ep_got_hit[m7]) & (dist[m7] < 1.55)
            )

        # --- Skill 8 (#40): Balestra_Burst_Entry (build v7 momentum >= 0.35 then explode into balestra touch!) ---
        m8 = self.slot_skill == 8
        if np.any(m8):
            my_mom = self.obs_p1[m8, 69] if self.obs_p1.shape[1] >= 71 else np.zeros(int(np.sum(m8)), dtype=np.float32)
            has_mom = my_mom >= 0.35
            first_m = has_mom & (~self.ep_balestra_mom[m8])
            self.ep_balestra_mom[m8] |= has_mom
            rew[m8] += np.where(first_m, 0.35, 0.0)
            rew[m8] += 0.03 * np.clip(my_mom, 0.0, 1.0)
            ok8 = scored[m8] & (~got_hit[m8]) & self.ep_balestra_mom[m8]
            rew[m8] += np.where(ok8, 1.35, np.where(scored[m8] & (~got_hit[m8]), 0.10, 0.0)) - np.where(got_hit[m8], 0.60, 0.0)
            success[m8] = ok8

        # --- Skill 9 (#41): Stutter_Step_Gather_Feint (agile choppy gather-gear 0.15..0.55 -> surge or pull-short!) ---
        m9 = self.slot_skill == 9
        if np.any(m9):
            my_mom = self.obs_p1[m9, 69] if self.obs_p1.shape[1] >= 71 else np.zeros(int(np.sum(m9)), dtype=np.float32)
            in_gather = (np.abs(my_mom) >= 0.10) & (np.abs(my_mom) <= 0.58)
            self.ep_stutter_ticks[m9] += in_gather.astype(np.int64)
            rew[m9] += np.where(in_gather, 0.02, 0.0)
            ok9 = scored[m9] & (~got_hit[m9]) & (self.ep_stutter_ticks[m9] >= 2)
            rew[m9] += np.where(ok9, 1.30, np.where(scored[m9] & (~got_hit[m9]), 0.15, 0.0)) - np.where(got_hit[m9], 0.60, 0.0)
            success[m9] = ok9

        # --- Skill 10 (#42): Deep_Crouch_Duck_Void (Bianchi low-crouch void + upward counter!) ---
        m10 = self.slot_skill == 10
        if np.any(m10):
            is_duck = self.obs_p1[m10, 52] > 0.75
            first_d = is_duck & (~self.ep_ducked[m10])
            self.ep_ducked[m10] |= is_duck
            rew[m10] += np.where(first_d, 0.35, 0.0)
            rew[m10] += np.where(is_duck, 0.025, 0.0)
            ok10 = scored[m10] & (~got_hit[m10]) & self.ep_ducked[m10]
            rew[m10] += np.where(ok10, 1.35, np.where(scored[m10] & (~got_hit[m10]), -0.10, 0.0)) - np.where(got_hit[m10], 0.60, 0.0)
            success[m10] = ok10

        # --- Skill 11 (#49): Bond_En_Arriere_Leap (explosive backward leap evade + CoM flow + counter/reset) ---
        m11 = self.slot_skill == 11
        if np.any(m11):
            leaping_back = (my_fw[m11] == 8) & (my_vx[m11] < -0.5)
            first_lb = leaping_back & (~self.ep_leaped_back[m11])
            self.ep_leaped_back[m11] |= leaping_back
            rew[m11] += np.where(first_lb, 0.45, 0.0)
            # Penalize reversing against landing momentum into Planting / CoM instability
            rew[m11] -= np.where(self.ep_leaped_back[m11] & (my_fw[m11] == 3), 0.08, 0.0)
            ok11_hit = scored[m11] & (~got_hit[m11]) & self.ep_leaped_back[m11]
            ok11_evade = timeout[m11] & (~self.ep_got_hit[m11]) & self.ep_leaped_back[m11] & (dist[m11] >= self.goals[m11, 0] - 0.15)
            rew[m11] += np.where(ok11_hit, 1.40, np.where(ok11_evade, 0.75, np.where(scored[m11] & (~got_hit[m11]), 0.10, 0.0)))
            rew[m11] -= np.where(got_hit[m11], 0.65, 0.0)
            success[m11] = ok11_hit | ok11_evade

        # --- Skill 12 (#50): Forward_Momentum_Leap (coil forward momentum -> lateral leap -> ride momentum to hit) ---
        m12 = self.slot_skill == 12
        if np.any(m12):
            my_mom12 = self.obs_p1[m12, 69] if self.obs_p1.shape[1] >= 71 else np.zeros(int(np.sum(m12)), dtype=np.float32)
            leaping_fwd = (my_fw[m12] == 8) & (my_vx[m12] > 0.5)
            first_lf = leaping_fwd & (~self.ep_leaped_fwd[m12])
            self.ep_leaped_fwd[m12] |= leaping_fwd
            rew[m12] += np.where(first_lf, 0.45, 0.0)
            rew[m12] += np.where(~self.ep_leaped_fwd[m12], 0.025 * np.clip(my_mom12, 0.0, 1.0), 0.0)
            rew[m12] -= np.where(self.ep_leaped_fwd[m12] & (my_fw[m12] == 3), 0.08, 0.0)
            ok12 = scored[m12] & (~got_hit[m12]) & self.ep_leaped_fwd[m12]
            rew[m12] += np.where(ok12, 1.45, np.where(scored[m12] & (~got_hit[m12]), 0.10, 0.0)) - np.where(got_hit[m12], 0.60, 0.0)
            success[m12] = ok12

        # --- Skill 13 (#51): Leap_Tempo_Break (goal-directed back or forward leap tempo break + punish) ---
        m13 = self.slot_skill == 13
        if np.any(m13):
            want_fwd = self.goals[m13, 0] > 0.0
            leaping_goal = (my_fw[m13] == 8) & np.where(want_fwd, my_vx[m13] > 0.5, my_vx[m13] < -0.5)
            first_lt = leaping_goal & (~self.ep_leaped_tempo[m13])
            self.ep_leaped_tempo[m13] |= leaping_goal
            rew[m13] += np.where(first_lt, 0.45, 0.0)
            rew[m13] -= np.where(self.ep_leaped_tempo[m13] & (my_fw[m13] == 3), 0.08, 0.0)
            ok13 = scored[m13] & (~got_hit[m13]) & self.ep_leaped_tempo[m13]
            rew[m13] += np.where(ok13, 1.45, np.where(scored[m13] & (~got_hit[m13]), 0.10, 0.0)) - np.where(got_hit[m13], 0.60, 0.0)
            success[m13] = ok13

        # --- Skill 14 (#52): Stance_Height_Loom_Feint (shift stance HIGH<->DEEP/DUCK mid-step -> punish) ---
        m14 = self.slot_skill == 14
        if np.any(m14):
            shifted = (np.abs(my_stance[m14] - self.ep_loom_init_stance[m14]) >= 0.45) & (dist[m14] < 2.65)
            first_sh = shifted & (~self.ep_loom_shifted[m14])
            self.ep_loom_shifted[m14] |= shifted
            rew[m14] += np.where(first_sh, 0.40, 0.0)
            ok14 = scored[m14] & (~got_hit[m14]) & self.ep_loom_shifted[m14]
            rew[m14] += np.where(ok14, 1.45, np.where(scored[m14] & (~got_hit[m14]), 0.12, 0.0)) - np.where(got_hit[m14], 0.60, 0.0)
            success[m14] = ok14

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
    parser = argparse.ArgumentParser(description="Train skills_v10_footwork_evasion micro-skills locally (Leap + Perception Delay).")
    parser.add_argument("--num-envs", type=int, default=336)
    parser.add_argument("--blade-segments", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--updates", type=int, default=1200)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=10142)
    parser.add_argument("--visual-delay", type=int, default=2)
    parser.add_argument("--tactile-delay", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--ckpt-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--warm-start-from", type=str, default="")
    args = parser.parse_args()

    cfg = TrainConfig(
        group_name="skills_v11_footwork_evasion",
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
    env = GroupAV8MicroEnv(cfg)
    run_training(env, GROUP_A_SKILLS, cfg)


if __name__ == "__main__":
    main()
