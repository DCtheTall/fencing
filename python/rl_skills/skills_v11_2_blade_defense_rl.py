#!/usr/bin/env python3
"""Local Recurrent PPO trainer for skills_v8_blade_defense (Group B v6, 13 skills, height-augmented, 16-segment blades).

v1 upgrades over v0:
  - Added 5 new defense & counter-blade skills:
      #28 Low_Invitation_Parry_Riposte   (Foil, Épée, Sabre)
      #29 Infighting_Prime_Quinte_Parry  (Foil, Épée)
      #30 Opposition_Counter_Hit_Shield  (Épée, Foil)
      #31 Low_Line_Sweep_Parry_Riposte   (Foil, Épée, Sabre)
      #32 Extended_Counter_Parry_Riposte (Foil, Épée, Sabre)
  - Strict physical blade-contact / parry / bind / opposition gating across all 12 skills
    (un-contacted shortcut touches pay -0.15 and success=False).
  - Explicit Foil off-target halt penalties.
  - Scaled capacity (`num_envs=384`, `hidden_dim=256`) for 12 skills.

Example:
    .venv/bin/python python/rl_skills/skills_v8_blade_defense_rl.py --updates 6000 --device auto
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

GROUP_B_SKILLS: list[SkillSpec] = [
    SkillSpec(0,  2,  "Active_Parry_Deflect",          ("foil", "epee", "sabre"), 35, (2.2, 2.7), ("parry_side", "height_bias", "riposte_urgency")),
    SkillSpec(1,  4,  "Blade_Beat_Takeover",           ("foil", "epee", "sabre"), 32, (2.0, 2.6), ("beat_side", "intensity")),
    SkillSpec(2,  8,  "Opposition_Bind_Drive",         ("foil", "epee"),          45, (1.9, 2.4), ("bind_line", "drive_pressure")),
    SkillSpec(3,  9,  "Point_In_Line_Hold",            ("foil", "epee", "sabre"), 40, (2.4, 3.1), ("threat_intensity", "target_y_bias")),
    SkillSpec(4,  16, "Circular_Counter_Parry",        ("foil", "epee", "sabre"), 36, (2.1, 2.6), ("sweep_dir", "target_line")),
    SkillSpec(5,  17, "Prise_De_Fer_Transport",        ("foil", "epee"),          48, (1.9, 2.5), ("transport_mode", "side_bias")),
    SkillSpec(6,  26, "Yielding_Parry_Cede",           ("foil", "epee"),          38, (1.8, 2.3), ("cede_side", "counter_y", "counter_z")),
    SkillSpec(7,  28, "Low_Invitation_Parry_Riposte",  ("foil", "epee", "sabre"), 42, (2.1, 2.7), ("invite_depth", "riposte_urgency")),
    SkillSpec(8,  29, "Infighting_Prime_Quinte_Parry", ("foil", "epee"),          34, (1.25, 1.65), ("guard_choice", "riposte_y")),
    SkillSpec(9,  30, "Opposition_Counter_Hit_Shield", ("epee", "foil"),          34, (1.85, 2.45), ("shield_side", "counter_y")),
    SkillSpec(10, 31, "Low_Line_Sweep_Parry_Riposte",  ("foil", "epee", "sabre"), 38, (2.0, 2.6), ("sweep_line", "riposte_urgency")),
    SkillSpec(11, 32, "Extended_Counter_Parry_Riposte", ("foil", "epee", "sabre"), 36, (1.45, 1.95), ("counter_side", "riposte_urgency")),
    SkillSpec(12, 39, "Counter_Attack_Bind_Out",        ("foil", "epee", "sabre"), 34, (1.95, 2.55), ("bind_out_side", "counter_y")),
    SkillSpec(13, 43, "Sword_Arm_Blade_Trap",           ("foil", "epee"),          42, (1.05, 1.55), ("trap_side", "push_intensity")),
    SkillSpec(14, 44, "Counter_Time_Parry_Punish",      ("epee", "foil", "sabre"), 48, (1.85, 2.55), ("probe_side", "riposte_urgency")),
    SkillSpec(15, 45, "Southpaw_Angled_Line_Trap",      ("epee", "foil"),          48, (1.90, 2.65), ("line_angle", "retreat_pace")),
    SkillSpec(16, 53, "Blade_Search_Rangefinder",       ("epee", "foil", "sabre"), 44, (2.05, 2.95), ("search_side", "follow_up")),
    SkillSpec(17, 58, "Tempo_Arresto_Opposition_Stop",  ("epee", "foil", "sabre"), 40, (1.95, 2.70), ("arresto_side", "target_y")),
    SkillSpec(18, 60, "Advancing_Beat_Clear_Entry",     ("foil", "epee", "sabre"), 42, (2.15, 2.95), ("beat_side", "entry_urgency")),
]

V6_HEIGHT_PAIRS: tuple[tuple[float, float], ...] = (
    (1.62, 2.00),  # Compact vs Very Tall (wider v11 angular/looming invariance)
    (2.00, 1.62),  # Very Tall vs Compact
    (1.80, 1.80),  # Default baseline
    (1.71, 1.91),  # Asymmetric mid-range
)
V6_FIRMNESS_CYCLE: tuple[str, ...] = ("flexible", "medium", "firm", "extra_firm")


NUM_SKILLS = len(GROUP_B_SKILLS)


class GroupBV8MicroEnv:
    """Rayon-parallel multi-weapon, multi-handedness blade defense & contact env (Group B v1)."""

    def __init__(self, cfg: TrainConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.dt = cfg.frame_skip / 60.0

        bucket_specs: list[tuple[str, bool, list[int], float, float, str, str]] = []
        for weapon in ("foil", "epee", "sabre"):
            valid_skills = [s.local_id for s in GROUP_B_SKILLS if weapon in s.weapons]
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

        # Episode trackers for strict physical blade-contact verification
        self.ep_parried = np.zeros(self.num_envs, dtype=bool)
        self.ep_beat_won = np.zeros(self.num_envs, dtype=bool)
        self.ep_bind_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_pil_ticks = np.zeros(self.num_envs, dtype=np.int64)
        self.ep_was_bound = np.zeros(self.num_envs, dtype=bool)
        self.ep_ceded_won = np.zeros(self.num_envs, dtype=bool)
        self.ep_invited_low = np.zeros(self.num_envs, dtype=bool)
        self.ep_high_guard_parry = np.zeros(self.num_envs, dtype=bool)
        self.ep_shielded = np.zeros(self.num_envs, dtype=bool)
        self.ep_low_swept = np.zeros(self.num_envs, dtype=bool)
        self.ep_got_hit = np.zeros(self.num_envs, dtype=bool)
        self.ep_bound_out = np.zeros(self.num_envs, dtype=bool)
        self.ep_arm_trapped = np.zeros(self.num_envs, dtype=bool)
        self.ep_ct_probed = np.zeros(self.num_envs, dtype=bool)
        self.ep_range_found = np.zeros(self.num_envs, dtype=bool)
        self.ep_arresto_opp = np.zeros(self.num_envs, dtype=bool)
        self.ep_beat_cleared = np.zeros(self.num_envs, dtype=bool)

        self.opp_atk_line = self.rng.integers(0, 4, size=self.num_envs)
        self.opp_atk_tick = self.rng.integers(0, 4, size=self.num_envs)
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
            elif sid == 7:  # Low_Invitation_Parry_Riposte
                self.goals[i, 0] = self.rng.uniform(0.4, 1.0)
                self.goals[i, 1] = self.rng.uniform(0.6, 1.0)
            elif sid == 8:  # Infighting_Prime_Quinte_Parry
                self.goals[i, 0] = float(self.rng.choice([0.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.20, 0.15)
            elif sid == 9:  # Opposition_Counter_Hit_Shield
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.18, 0.12)
            elif sid == 10:  # Low_Line_Sweep_Parry_Riposte
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.6, 1.0)
            elif sid == 11:  # Extended_Counter_Parry_Riposte
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.6, 1.0)
            elif sid == 12:  # Counter_Attack_Bind_Out
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.5, 1.0)
            elif sid == 13:  # Sword_Arm_Blade_Trap (v8 close-quarters forearm/arm bind!)
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.6, 1.0)
            elif sid == 14:  # Counter_Time_Parry_Punish
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.6, 1.0)
            elif sid == 15:  # Southpaw_Angled_Line_Trap
                self.goals[i, 0] = self.rng.uniform(-0.25, 0.25)
                self.goals[i, 1] = self.rng.uniform(0.4, 1.0)
            elif sid == 16:  # Blade_Search_Rangefinder (tactile probe to collapse d^2 depth noise -> finish)
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(0.4, 1.0)
            elif sid == 17:  # Tempo_Arresto_Opposition_Stop (classical opposition stop-hit into advancing prep!)
                self.goals[i, 0] = float(self.rng.choice([-1.0, 1.0]))
                self.goals[i, 1] = self.rng.uniform(-0.18, 0.20)

        self.step_count[idxs] = 0
        self.ep_parried[idxs] = False
        self.ep_beat_won[idxs] = False
        self.ep_bind_ticks[idxs] = 0
        self.ep_pil_ticks[idxs] = 0
        self.ep_was_bound[idxs] = False
        self.ep_ceded_won[idxs] = False
        self.ep_invited_low[idxs] = False
        self.ep_high_guard_parry[idxs] = False
        self.ep_shielded[idxs] = False
        self.ep_low_swept[idxs] = False
        self.ep_bound_out[idxs] = False
        self.ep_arm_trapped[idxs] = False
        self.ep_ct_probed[idxs] = False
        self.ep_range_found[idxs] = False
        self.ep_arresto_opp[idxs] = False
        self.ep_beat_cleared[idxs] = False
        self.ep_got_hit[idxs] = False
        self.opp_atk_line[idxs] = self.rng.integers(0, 4, size=len(idxs))
        self.opp_atk_tick[idxs] = self.rng.integers(0, 4, size=len(idxs))

    def _drill_opponent_actions(self) -> np.ndarray:
        """Pure vectorized NumPy drill opponent controller for Group B v1 `(N, 6)`."""
        N = self.num_envs
        act = np.zeros((N, 6), dtype=np.float32)
        dist = self.obs_p2[:, 0] * 7.0
        is_sabre = self.slot_weapon == 2
        diff = self.difficulty[self.slot_skill]
        t = self.step_count
        act[:, 2] = np.where(is_sabre, 7.0, 1.0)

        # Skill 0: Active_Parry_Deflect — mix of stationary-then-lunge & advancing incoming thrusts / Sabre cuts
        m0 = self.slot_skill == 0
        if np.any(m0):
            go = t[m0] >= self.opp_atk_tick[m0]
            adv_first = (self.opp_atk_line[m0] < 2)
            act[m0, 0] = np.where(go & (dist[m0] < 2.5), 3.0, np.where(adv_first, 1.0, 0.0))
            act[m0, 1] = 1.0
            act[m0, 2] = np.where(is_sabre[m0], np.where(self.opp_atk_line[m0] % 2 == 0, 0.0, 7.0), self.opp_atk_line[m0].astype(np.float32))
            act[m0, 3] = np.where(go & is_sabre[m0], -0.70, np.where(self.opp_atk_line[m0] >= 2, -0.22, 0.12))
            act[m0, 4] = np.where(self.opp_atk_line[m0] % 2 == 0, 0.06, -0.22)

        # Skill 1: Blade_Beat_Takeover — mix of stationary PiL (50%) and advancing extended guard (50%)
        m1 = self.slot_skill == 1
        if np.any(m1):
            evade = (diff[m1] > 0.6) & (t[m1] % 5 == 0)
            in_q = (self.opp_atk_line[m1] % 2) == 0
            adv_mode = self.opp_atk_line[m1] >= 2
            act[m1, 0] = np.where((adv_mode & (dist[m1] > 1.85)) | (dist[m1] > 2.25), 1.0, 0.0)
            act[m1, 1] = 1.0
            act[m1, 2] = np.where(evade, 0.0, np.where(in_q, 0.0, np.where(is_sabre[m1], 7.0, 1.0)))
            act[m1, 4] = np.where(evade, -0.35 * diff[m1], np.where(in_q, 0.06, -0.22))

        # Skill 2: Opposition_Bind_Drive — mix of stationary extended guard (50%) and advancing pressure (50%)
        m2 = self.slot_skill == 2
        if np.any(m2):
            in_quarte = (self.opp_atk_line[m2] % 2) == 0
            adv_mode = self.opp_atk_line[m2] >= 2
            act[m2, 0] = np.where(adv_mode & (dist[m2] > 1.70), 1.0, 0.0)
            act[m2, 1] = 1.0
            act[m2, 2] = np.where(in_quarte, 0.0, 1.0)
            act[m2, 4] = np.where(in_quarte, 0.06, -0.24)
            act[m2, 5] = np.where(diff[m2] > 0.5, 1.0, 0.0)

        # Skill 3: Point_In_Line_Hold — marching feint attacker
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
            act[m4, 3] = np.where(phase2, np.where(is_sabre[m4], -0.55, -0.20), 0.25)
            act[m4, 4] = np.where(phase2, 0.35, -0.35) * (0.5 + 0.5 * diff[m4])

        # Skill 5: Prise_De_Fer_Transport — mix of stationary PiL (50%) and advancing extended guard (50%)
        m5 = self.slot_skill == 5
        if np.any(m5):
            resist = diff[m5] > 0.5
            in_q = (self.opp_atk_line[m5] % 2) == 0
            adv_mode = self.opp_atk_line[m5] >= 2
            act[m5, 0] = np.where((adv_mode & (dist[m5] > 1.80)) | (dist[m5] > 2.25), 1.0, 0.0)
            act[m5, 1] = 1.0
            act[m5, 2] = np.where(in_q, 0.0, 1.0)
            act[m5, 4] = np.where(in_q, 0.06, -0.24)
            act[m5, 5] = np.where(resist, 1.0, 0.0)

        # Skill 6: Yielding_Parry_Cede — immediate heavy lateral bind/transport pressure
        m6 = self.slot_skill == 6
        if np.any(m6):
            sweep = t[m6] >= 1
            act[m6, 0] = np.where(t[m6] >= 4, 3.0, 1.0)
            act[m6, 1] = 1.0
            act[m6, 2] = np.where(sweep, 0.0, 1.0)
            act[m6, 4] = np.where(sweep, -0.28 * (0.5 + 0.5 * diff[m6]), -0.18)
            act[m6, 5] = 1.0

        # Skill 7: Low_Invitation_Parry_Riposte — waits for P1 to drop blade low, then attacks high line!
        m7 = self.slot_skill == 7
        if np.any(m7):
            p1_low = self.obs_p2[m7, 40] < -0.04
            commit = (t[m7] >= 4) & (p1_low | (t[m7] >= 8))
            act[m7, 0] = np.where(commit & (dist[m7] < 2.45), 3.0, 1.0)
            act[m7, 1] = np.where(commit, 1.0, 0.0)
            act[m7, 2] = np.where(self.opp_atk_line[m7] % 2 == 0, 0.0, np.where(is_sabre[m7], 7.0, 1.0))
            act[m7, 3] = np.where(commit & is_sabre[m7], -0.68, 0.22)  # High-line head/chest attack into invited gap
            act[m7, 4] = np.where(self.opp_atk_line[m7] % 2 == 0, 0.06, -0.20)

        # Skill 8: Infighting_Prime_Quinte_Parry — close-range infighter retracting briefly then thrusting/flicking through P1's forte
        m8 = self.slot_skill == 8
        if np.any(m8):
            thrust = t[m8] >= 2
            act[m8, 0] = np.where(dist[m8] > 1.20, 1.0, 0.0)
            act[m8, 1] = np.where(thrust, 1.0, 2.0)  # Tuck arm on ticks 0-1 so blade enters P1's Prime/Quinte guard cleanly
            act[m8, 2] = np.where(self.opp_atk_line[m8] % 2 == 0, 0.0, 1.0)
            act[m8, 3] = np.where(t[m8] < 4, 0.35, -0.25)
            act[m8, 4] = np.where(self.opp_atk_line[m8] % 2 == 0, 0.08, -0.22)
            act[m8, 5] = 1.0

        # Skill 9: Opposition_Counter_Hit_Shield — deep committing lunge straight down centerline
        m9 = self.slot_skill == 9
        if np.any(m9):
            go = t[m9] >= self.opp_atk_tick[m9]
            act[m9, 0] = np.where(go & (dist[m9] < 2.45), 3.0, 1.0)
            act[m9, 1] = 1.0
            act[m9, 2] = np.where(self.opp_atk_line[m9] % 2 == 0, 0.0, 1.0)
            act[m9, 3] = 0.08
            act[m9, 4] = np.where(self.opp_atk_line[m9] % 2 == 0, 0.06, -0.22)
            act[m9, 5] = np.where(diff[m9] > 0.4, 1.0, 0.0)

        # Skill 10: Low_Line_Sweep_Parry_Riposte — low flick, foot shot, or Sabre flank cut attacker
        m10 = self.slot_skill == 10
        if np.any(m10):
            go = t[m10] >= self.opp_atk_tick[m10]
            act[m10, 0] = np.where(go & (dist[m10] < 2.50), 3.0, 1.0)
            act[m10, 1] = 1.0
            act[m10, 2] = np.where(is_sabre[m10], 6.0, np.where(self.opp_atk_line[m10] % 2 == 0, 2.0, 3.0))  # Seconde / Septime / Octave
            act[m10, 3] = np.where(is_sabre[m10], -0.45, -0.55)  # Low line / flank / leg attack
            act[m10, 4] = np.where(self.opp_atk_line[m10] % 2 == 0, 0.14, -0.18)

        # Skill 11: Extended_Counter_Parry_Riposte — immediate fast riposte from close range (1.45-1.95 m)
        m11 = self.slot_skill == 11
        if np.any(m11):
            riposte = t[m11] >= 2
            act[m11, 0] = np.where(riposte & (dist[m11] > 1.55), 3.0, 0.0)
            act[m11, 1] = 1.0
            act[m11, 2] = np.where(self.opp_atk_line[m11] % 2 == 0, 0.0, np.where(is_sabre[m11], 7.0, 1.0))
            act[m11, 3] = np.where(is_sabre[m11], -0.68, 0.10)
            act[m11, 4] = np.where(self.opp_atk_line[m11] % 2 == 0, 0.08, -0.22)

        # Skill 12 (#39): Counter_Attack_Bind_Out — marching RoW opponent committing into P1
        m12 = self.slot_skill == 12
        if np.any(m12):
            finish = (dist[m12] < 2.20) | (t[m12] >= self.opp_atk_tick[m12] + 2)
            act[m12, 0] = np.where(finish, 3.0, 1.0)
            act[m12, 1] = np.where(finish | (dist[m12] < 2.40), 1.0, 0.0)
            act[m12, 2] = np.where(self.opp_atk_line[m12] % 2 == 0, 0.0, np.where(is_sabre[m12], 7.0, 1.0))
            act[m12, 3] = np.where(finish & is_sabre[m12], -0.68, 0.08)
            act[m12, 5] = np.where(diff[m12] > 0.4, 1.0, 0.0)

        # Skill 13 (#43): Sword_Arm_Blade_Trap — close infighting thruster pushing into < 1.35m
        m13 = self.slot_skill == 13
        if np.any(m13):
            act[m13, 0] = np.where(dist[m13] > 1.25, 1.0, 0.0)
            act[m13, 1] = 1.0
            act[m13, 2] = np.where(self.opp_atk_line[m13] % 2 == 0, 0.0, 1.0)
            act[m13, 3] = 0.05

        # Skill 14 (#44): Counter_Time_Parry_Punish — aggressive stop-hit counter-attacker on P1 advance
        m14 = self.slot_skill == 14
        if np.any(m14):
            stop_now = (dist[m14] < 2.15) & (t[m14] >= 4)
            act[m14, 0] = np.where(stop_now, 0.0, np.where(dist[m14] > 2.30, 1.0, 0.0))
            act[m14, 1] = np.where(stop_now, 1.0, 0.0)
            act[m14, 2] = np.where(self.opp_atk_line[m14] % 2 == 0, 0.0, 1.0)
            act[m14, 3] = np.where(is_sabre[m14], -0.60, 0.05)

        # Skill 15 (#45): Southpaw_Angled_Line_Trap — high-momentum forward marcher
        m15 = self.slot_skill == 15
        if np.any(m15):
            act[m15, 0] = np.where(dist[m15] > 1.75, 1.0, 3.0)
            act[m15, 1] = np.where(dist[m15] < 2.05, 1.0, 0.0)
            act[m15, 2] = 0.0

        # Skill 16 (#53): Blade_Search_Rangefinder — elusive mid-distance opponent shifting guard/stance
        m16 = self.slot_skill == 16
        if np.any(m16):
            wave = np.sin(t[m16] * (0.25 + 0.25 * diff[m16]) + self.opp_atk_line[m16])
            act[m16, 0] = np.where(wave > 0.3, 1.0, np.where(wave < -0.3, 2.0, 0.0))
            act[m16, 1] = np.where((dist[m16] < 2.25) & (diff[m16] > 0.35), 1.0, 0.0)
            act[m16, 2] = np.where((t[m16] // 6) % 2 == 0, 1.0, 0.0)
            act[m16, 5] = np.where((t[m16] // 8) % 2 == 0, 2.0, 1.0)  # HIGH <-> DEEP loom shifts!

        # Skill 17 (#58): Tempo_Arresto_Opposition_Stop — advancing attacker stepping in with prep before lunging
        m17 = self.slot_skill == 17
        if np.any(m17):
            commit = (dist[m17] < 1.95) | (t[m17] >= self.opp_atk_tick[m17] + 6)
            act[m17, 0] = np.where(commit, 3.0, 1.0)
            act[m17, 1] = np.where(commit | (diff[m17] > 0.55), 1.0, 0.0)
            act[m17, 2] = np.where(is_sabre[m17], 7.0, np.where((self.opp_atk_line[m17] % 2) == 0, 1.0, 0.0))
            act[m17, 3] = np.where(commit & is_sabre[m17], -0.62, 0.06)

        # Skill 18 (#60): Advancing_Beat_Clear_Entry — tall patient line-sniper holding closed line & lunging on un-beaten entry
        m18 = self.slot_skill == 18
        if np.any(m18):
            sn_dist = dist[m18]
            sn_bl = self.obs_p2[m18, 49]  # opponent's own blade lock (True if P1 beat/bound them!)
            sn_gap = np.linalg.norm(self.obs_p2[m18, 21:24] - self.obs_p2[m18, 36:39], axis=-1)
            sn_fire = (sn_dist < (2.30 + 0.18 * diff[m18])) & (sn_bl < 0.06) & (sn_gap > 0.16)
            act[m18, 0] = np.where(sn_bl >= 0.06, 2.0, np.where(sn_fire, 4.0, np.where(sn_dist < 2.00, 2.0, 0.0)))
            act[m18, 1] = np.where(sn_fire | (sn_dist < 2.95), 1.0, 0.0)
            act[m18, 2] = np.where(is_sabre[m18], 7.0, np.where((self.opp_atk_line[m18] % 2) == 0, 1.0, 0.0))
            act[m18, 3] = np.where(sn_fire, -0.10, 0.0)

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
        self.ep_got_hit |= got_hit

        dist = self.obs_p1[:, 0] * 7.0
        my_arm = self.obs_p1[:, 7]
        my_line = np.round(p1_actions[:, 2]).astype(np.int64)
        row = self.obs_p1[:, 43]
        cac = self.obs_p1[:, 44]
        row_reason = np.round(self.obs_p1[:, 46] * 5.0).astype(np.int64)
        my_bl = self.obs_p1[:, 49]
        opp_bl = self.obs_p1[:, 50]
        my_stamina = self.obs_p1[:, 53]
        rear_wall = 7.0 + self.obs_p1[:, 2] * 7.0
        my_tip = self.obs_p1[:, 27:30]
        blade_gap = np.linalg.norm(self.obs_p1[:, 21:24] - self.obs_p1[:, 36:39], axis=-1)
        is_foil = self.slot_weapon == 1

        rew = np.zeros(self.num_envs, dtype=np.float32)
        success = np.zeros(self.num_envs, dtype=bool)
        timeout = self.step_count >= self.slot_max_steps

        rew -= np.where(my_stamina < 0.25, 0.008, 0.0)
        rew -= np.where(rear_wall < 0.85, 0.015, 0.0)
        foil_off_target = is_foil & sim_done & (~scored) & (~got_hit) & (~timeout)
        rew -= np.where(foil_off_target, 0.25, 0.0)

        # --- Skill 0: Active_Parry_Deflect ---
        m0 = self.slot_skill == 0
        if np.any(m0):
            parry_ev = (opp_bl[m0] > 0.10) | ((row[m0] > 0.5) & (row_reason[m0] == 4))
            first_p = parry_ev & (~self.ep_parried[m0])
            self.ep_parried[m0] |= parry_ev
            rew[m0] += np.where(first_p, 0.50, 0.0)
            rew[m0] += np.where(self.ep_parried[m0] & (my_tip[m0, 0] > 0.55), 0.03 * self.goals[m0, 2], 0.0)
            rew[m0] += np.where(
                scored[m0] & (~got_hit[m0]) & self.ep_parried[m0],
                1.30,
                np.where(scored[m0] & (~got_hit[m0]), -0.15, 0.0),
            ) - np.where(got_hit[m0], 0.60, 0.0)
            success[m0] = (scored[m0] & (~got_hit[m0]) & self.ep_parried[m0]) | (
                timeout[m0] & self.ep_parried[m0] & (~self.ep_got_hit[m0])
            )

        # --- Skill 1: Blade_Beat_Takeover ---
        m1 = self.slot_skill == 1
        if np.any(m1):
            beat_ev = (opp_bl[m1] > 0.10) | ((row[m1] > 0.5) & (row_reason[m1] == 3))
            first_b = beat_ev & (~self.ep_beat_won[m1])
            self.ep_beat_won[m1] |= beat_ev
            rew[m1] += np.where(first_b, 0.50, 0.0)
            rew[m1] += 0.06 * np.clip(opp_bl[m1] - my_bl[m1], -0.5, 1.0)
            rew[m1] += np.where(
                scored[m1] & (~got_hit[m1]) & self.ep_beat_won[m1],
                1.30,
                np.where(scored[m1] & (~got_hit[m1]), -0.15, 0.0),
            ) - np.where(got_hit[m1], 0.55, 0.0)
            success[m1] = (scored[m1] & (~got_hit[m1]) & self.ep_beat_won[m1]) | (
                timeout[m1] & self.ep_beat_won[m1] & (~self.ep_got_hit[m1])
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
            rew[m2] += 0.025 * np.exp(-((blade_gap[m2] / 0.25) ** 2))
            rew[m2] += np.where(
                scored[m2] & (~got_hit[m2]) & has_bind,
                1.30,
                np.where(scored[m2] & (~got_hit[m2]), -0.15, 0.0),
            ) - np.where(got_hit[m2], 0.55, 0.0)
            success[m2] = (scored[m2] & (~got_hit[m2]) & has_bind) | (
                timeout[m2] & (self.ep_bind_ticks[m2] >= 6) & (~self.ep_got_hit[m2])
            )

        # --- Skill 3: Point_In_Line_Hold ---
        m3 = self.slot_skill == 3
        if np.any(m3):
            pil_ok = (my_arm[m3] > 0.85) & (my_tip[m3, 0] > 0.72) & (my_bl[m3] < 0.08)
            self.ep_pil_ticks[m3] += pil_ok.astype(np.int64)
            rew[m3] += np.where(pil_ok, 0.05, -0.02)
            rew[m3] -= np.where(my_bl[m3] > 0.12, 0.08, 0.0)
            rew[m3] += np.where(scored[m3] & (~got_hit[m3]), 1.10, 0.0) - np.where(got_hit[m3], 0.60, 0.0)
            success[m3] = (scored[m3] & (~got_hit[m3])) | (
                timeout[m3] & (self.ep_pil_ticks[m3] >= 20) & (~self.ep_got_hit[m3])
            )

        # --- Skill 4: Circular_Counter_Parry ---
        m4 = self.slot_skill == 4
        if np.any(m4):
            parry_ev = (opp_bl[m4] > 0.10) | ((row[m4] > 0.5) & (row_reason[m4] == 4))
            first_p = parry_ev & (~self.ep_parried[m4])
            self.ep_parried[m4] |= parry_ev
            rew[m4] += np.where(first_p, 0.50, 0.0)
            rew[m4] += np.where(
                scored[m4] & (~got_hit[m4]) & self.ep_parried[m4],
                1.30,
                np.where(scored[m4] & (~got_hit[m4]), -0.15, 0.0),
            ) - np.where(got_hit[m4], 0.60, 0.0)
            success[m4] = (scored[m4] & (~got_hit[m4]) & self.ep_parried[m4]) | (
                timeout[m4] & self.ep_parried[m4] & (~self.ep_got_hit[m4])
            )

        # --- Skill 5: Prise_De_Fer_Transport ---
        m5 = self.slot_skill == 5
        if np.any(m5):
            bound = opp_bl[m5] > my_bl[m5] + 0.05
            first_b = bound & (self.ep_bind_ticks[m5] == 0)
            self.ep_bind_ticks[m5] += bound.astype(np.int64)
            has_bind = self.ep_bind_ticks[m5] >= 1
            rew[m5] += np.where(first_b, 0.35, 0.0)
            rew[m5] += np.where(bound, 0.07, 0.0)
            rew[m5] += 0.025 * np.exp(-((blade_gap[m5] / 0.25) ** 2))
            rew[m5] += np.where(
                scored[m5] & (~got_hit[m5]) & has_bind,
                1.30,
                np.where(scored[m5] & (~got_hit[m5]), -0.15, 0.0),
            ) - np.where(got_hit[m5], 0.55, 0.0)
            success[m5] = (scored[m5] & (~got_hit[m5]) & has_bind) | (
                timeout[m5] & (self.ep_bind_ticks[m5] >= 6) & (~self.ep_got_hit[m5])
            )

        # --- Skill 6: Yielding_Parry_Cede ---
        m6 = self.slot_skill == 6
        if np.any(m6):
            pressured = (my_bl[m6] > 0.08) | (blade_gap[m6] < 0.16)
            self.ep_was_bound[m6] |= pressured
            ceded = self.ep_was_bound[m6] & (opp_bl[m6] > my_bl[m6] + 0.05)
            first_c = ceded & (~self.ep_ceded_won[m6])
            self.ep_ceded_won[m6] |= ceded
            rew[m6] += np.where(first_c, 0.50, 0.0)
            rew[m6] += np.where(
                scored[m6] & (~got_hit[m6]) & self.ep_ceded_won[m6],
                1.30,
                np.where(scored[m6] & (~got_hit[m6]), -0.15, 0.0),
            ) - np.where(got_hit[m6], 0.55, 0.0)
            success[m6] = (scored[m6] & (~got_hit[m6]) & self.ep_ceded_won[m6]) | (
                timeout[m6] & self.ep_ceded_won[m6] & (~self.ep_got_hit[m6])
            )

        # --- Skill 7: Low_Invitation_Parry_Riposte (MUST invite low first, then parry + single-light riposte!) ---
        m7 = self.slot_skill == 7
        if np.any(m7):
            low_inv = (my_tip[m7, 1] < -0.05) & (self.step_count[m7] <= 8)
            self.ep_invited_low[m7] |= low_inv
            parry_ev = self.ep_invited_low[m7] & ((opp_bl[m7] > 0.10) | ((row[m7] > 0.5) & (row_reason[m7] == 4)))
            first_p = parry_ev & (~self.ep_parried[m7])
            self.ep_parried[m7] |= parry_ev
            rew[m7] += np.where(low_inv & (~self.ep_parried[m7]), 0.03, 0.0)
            rew[m7] += np.where(first_p, 0.55, 0.0)
            rew[m7] += np.where(
                scored[m7] & (~got_hit[m7]) & self.ep_parried[m7],
                1.35,
                np.where(scored[m7] & (~got_hit[m7]), -0.15, 0.0),
            ) - np.where(got_hit[m7], 0.60, 0.0)
            success[m7] = scored[m7] & (~got_hit[m7]) & self.ep_parried[m7]

        # --- Skill 8: Infighting_Prime_Quinte_Parry (close-range Prime/Quinte parry + riposte, no timeout camping!) ---
        m8 = self.slot_skill == 8
        if np.any(m8):
            in_pq = (my_line[m8] == 4) | (my_line[m8] == 5)  # Quinte (4) or Prime (5)
            parry_ev = ((opp_bl[m8] > 0.10) | ((row[m8] > 0.5) & (row_reason[m8] == 4))) & (in_pq | (my_tip[m8, 1] > 0.05))
            first_p = parry_ev & (~self.ep_high_guard_parry[m8])
            self.ep_high_guard_parry[m8] |= parry_ev
            rew[m8] += np.where(first_p, 0.55, 0.0)
            rew[m8] -= np.where(cac[m8] > 0.45, 0.08, 0.0)
            rew[m8] -= np.where(timeout[m8] & (~scored[m8]), 0.25, 0.0)
            rew[m8] += np.where(
                scored[m8] & (~got_hit[m8]) & self.ep_high_guard_parry[m8],
                1.35,
                np.where(scored[m8] & (~got_hit[m8]), -0.15, 0.0),
            ) - np.where(got_hit[m8], 0.60, 0.0)
            success[m8] = scored[m8] & (~got_hit[m8]) & self.ep_high_guard_parry[m8]

        # --- Skill 9: Opposition_Counter_Hit_Shield (single-light counter-hit with bell-guard/blade opposition!) ---
        m9 = self.slot_skill == 9
        if np.any(m9):
            shield_ev = (my_arm[m9] > 0.65) & ((opp_bl[m9] > 0.08) | (blade_gap[m9] < 0.22))
            first_s = shield_ev & (~self.ep_shielded[m9])
            self.ep_shielded[m9] |= shield_ev
            rew[m9] += np.where(first_s, 0.40, 0.0)
            rew[m9] += np.where(shield_ev, 0.04, 0.0)
            # Single-light ONLY (zero double-touch: scored & ~got_hit!)
            rew[m9] += np.where(
                scored[m9] & (~got_hit[m9]) & self.ep_shielded[m9],
                1.35,
                np.where(scored[m9] & (~got_hit[m9]), -0.15, 0.0),
            ) - np.where(got_hit[m9], 0.70, 0.0)
            success[m9] = scored[m9] & (~got_hit[m9]) & self.ep_shielded[m9]

        # --- Skill 10: Low_Line_Sweep_Parry_Riposte (tip-down Septime/Octave/Seconde sweep parry + riposte!) ---
        m10 = self.slot_skill == 10
        if np.any(m10):
            low_line = (my_line[m10] == 2) | (my_line[m10] == 3) | (my_line[m10] == 6) | (my_tip[m10, 1] < -0.06)
            parry_ev = low_line & ((opp_bl[m10] > 0.10) | ((row[m10] > 0.5) & (row_reason[m10] == 4)))
            first_l = parry_ev & (~self.ep_low_swept[m10])
            self.ep_low_swept[m10] |= parry_ev
            rew[m10] += np.where(first_l, 0.55, 0.0)
            rew[m10] += np.where(
                scored[m10] & (~got_hit[m10]) & self.ep_low_swept[m10],
                1.35,
                np.where(scored[m10] & (~got_hit[m10]), -0.15, 0.0),
            ) - np.where(got_hit[m10], 0.60, 0.0)
            success[m10] = (scored[m10] & (~got_hit[m10]) & self.ep_low_swept[m10]) | (
                timeout[m10] & self.ep_low_swept[m10] & (~self.ep_got_hit[m10])
            )

        # --- Skill 11: Extended_Counter_Parry_Riposte (counter-parry riposte from close range without full retreat!) ---
        m11 = self.slot_skill == 11
        if np.any(m11):
            in_pocket = dist[m11] < 2.25
            parry_ev = in_pocket & ((opp_bl[m11] > 0.10) | ((row[m11] > 0.5) & (row_reason[m11] == 4)))
            first_p = parry_ev & (~self.ep_parried[m11])
            self.ep_parried[m11] |= parry_ev
            rew[m11] += np.where(first_p, 0.55, 0.0)
            rew[m11] -= np.where(~in_pocket, 0.04, 0.0)
            rew[m11] += np.where(
                scored[m11] & (~got_hit[m11]) & self.ep_parried[m11] & in_pocket,
                1.35,
                np.where(scored[m11] & (~got_hit[m11]), -0.15, 0.0),
            ) - np.where(got_hit[m11], 0.60, 0.0)
            success[m11] = scored[m11] & (~got_hit[m11]) & self.ep_parried[m11] & in_pocket

        # --- Skill 12 (#39): Counter_Attack_Bind_Out (single-light counter-attack without RoW + closing blade bind) ---
        m12 = self.slot_skill == 12
        if np.any(m12):
            bind_ev = (my_arm[m12] > 0.60) & ((opp_bl[m12] > 0.08) | (blade_gap[m12] < 0.24))
            first_b = bind_ev & (~self.ep_bound_out[m12])
            self.ep_bound_out[m12] |= bind_ev
            rew[m12] += np.where(first_b, 0.35, 0.0)
            rew[m12] += np.where(bind_ev, 0.03, 0.0)
            rew[m12] += np.where(
                scored[m12] & (~got_hit[m12]) & self.ep_bound_out[m12],
                1.50,
                np.where(scored[m12] & (~got_hit[m12]), 0.35, 0.0),
            ) - np.where(got_hit[m12], 0.75, 0.0)
            success[m12] = scored[m12] & (~got_hit[m12]) & self.ep_bound_out[m12]

        # --- Skill 13 (#43): Sword_Arm_Blade_Trap (v8 close-quarters forearm/arm bind + smother!) ---
        m13 = self.slot_skill == 13
        if np.any(m13):
            in_close = dist[m13] < 1.45
            arm_bind = in_close & (opp_bl[m13] > 0.14) & (~got_hit[m13])
            first_ab = arm_bind & (~self.ep_arm_trapped[m13])
            self.ep_arm_trapped[m13] |= arm_bind
            rew[m13] += np.where(first_ab, 0.55, 0.0)
            rew[m13] += np.where(arm_bind, 0.06, 0.0)
            ok13 = (scored[m13] & (~got_hit[m13]) & self.ep_arm_trapped[m13]) | (
                timeout[m13] & self.ep_arm_trapped[m13] & (~self.ep_got_hit[m13])
            )
            rew[m13] += np.where(scored[m13] & (~got_hit[m13]) & self.ep_arm_trapped[m13], 1.35, 0.0)
            rew[m13] -= np.where(got_hit[m13], 0.65, 0.0)
            success[m13] = ok13

        # --- Skill 14 (#44): Counter_Time_Parry_Punish (probe -> parry opponent's stop-hit -> riposte!) ---
        m14 = self.slot_skill == 14
        if np.any(m14):
            probed = (dist[m14] < 2.25) & (self.step_count[m14] >= 2)
            self.ep_ct_probed[m14] |= probed
            parry_ev = self.ep_ct_probed[m14] & ((opp_bl[m14] > 0.10) | ((row[m14] > 0.5) & (row_reason[m14] == 4)))
            first_p = parry_ev & (~self.ep_parried[m14])
            self.ep_parried[m14] |= parry_ev
            rew[m14] += np.where(first_p, 0.50, 0.0)
            ok14 = scored[m14] & (~got_hit[m14]) & self.ep_parried[m14]
            rew[m14] += np.where(ok14, 1.35, np.where(scored[m14] & (~got_hit[m14]), 0.10, 0.0)) - np.where(got_hit[m14], 0.60, 0.0)
            success[m14] = ok14 | (timeout[m14] & self.ep_parried[m14] & (~self.ep_got_hit[m14]))

        # --- Skill 15 (#45): Southpaw_Angled_Line_Trap (retreat + hold angled line + punish forward momentum!) ---
        m15 = self.slot_skill == 15
        if np.any(m15):
            line_ok = (my_arm[m15] > 0.78) & (my_bl[m15] < 0.10)
            self.ep_pil_ticks[m15] += line_ok.astype(np.int64)
            rew[m15] += np.where(line_ok, 0.035, -0.01)
            ok15 = (scored[m15] & (~got_hit[m15])) | (timeout[m15] & (self.ep_pil_ticks[m15] >= 18) & (~self.ep_got_hit[m15]))
            rew[m15] += np.where(scored[m15] & (~got_hit[m15]), 1.30, 0.0) - np.where(got_hit[m15], 0.65, 0.0)
            success[m15] = ok15

        # --- Skill 16 (#53): Blade_Search_Rangefinder (light tactile blade probe -> collapse depth noise -> finish) ---
        m16 = self.slot_skill == 16
        if np.any(m16):
            found = (opp_bl[m16] > 0.04) | (my_bl[m16] > 0.04) | (blade_gap[m16] < 0.14)
            first_f = found & (~self.ep_range_found[m16])
            self.ep_range_found[m16] |= found
            rew[m16] += np.where(first_f, 0.45, 0.0)
            ok16 = scored[m16] & (~got_hit[m16]) & self.ep_range_found[m16]
            rew[m16] += np.where(ok16, 1.40, np.where(scored[m16] & (~got_hit[m16]), 0.15, 0.0)) - np.where(got_hit[m16], 0.60, 0.0)
            success[m16] = ok16 | (timeout[m16] & self.ep_range_found[m16] & (~self.ep_got_hit[m16]))

        # --- Skill 17 (#58): Tempo_Arresto_Opposition_Stop (classical stop-hit in tempo with opposition!) ---
        m17 = self.slot_skill == 17
        if np.any(m17):
            ext_close = (my_arm[m17] > 0.72) & (my_bl[m17] < 0.08) & ((opp_bl[m17] > 0.03) | (blade_gap[m17] < 0.22))
            self.ep_arresto_opp[m17] |= ext_close
            rew[m17] += np.where(ext_close, 0.04, 0.0)
            has_prio_or_epee = (self.slot_weapon[m17] == 0) | (row[m17] >= 0.0)
            ok17 = scored[m17] & (~got_hit[m17]) & has_prio_or_epee & (self.ep_arresto_opp[m17] | (my_arm[m17] > 0.70))
            rew[m17] += np.where(ok17, 1.50, np.where(scored[m17] & (~got_hit[m17]), 0.15, 0.0)) - np.where(got_hit[m17], 0.70, 0.0)
            success[m17] = ok17

        # --- Skill 18 (#60): Advancing_Beat_Clear_Entry (beat/parry patient sniper's line while closing -> clean single-light hit!) ---
        m18 = self.slot_skill == 18
        if np.any(m18):
            cleared = ((opp_bl[m18] > 0.03) | (blade_gap[m18] < 0.22)) & (opp_bl[m18] >= my_bl[m18] * 0.4)
            first_clr = cleared & (~self.ep_beat_cleared[m18])
            self.ep_beat_cleared[m18] |= cleared
            rew[m18] += np.where(first_clr, 0.45, np.where(cleared, 0.03, 0.0))
            ok18 = scored[m18] & (~got_hit[m18]) & self.ep_beat_cleared[m18]
            rew[m18] += np.where(ok18, 1.50, np.where(scored[m18] & (~got_hit[m18]), 0.20, 0.0)) - np.where(got_hit[m18], 0.65, 0.0)
            success[m18] = ok18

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
    parser = argparse.ArgumentParser(description="Train skills_v10_blade_defense micro-skills locally (Perception Delay + Leap).")
    parser.add_argument("--num-envs", type=int, default=384)
    parser.add_argument("--blade-segments", type=int, default=8)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--updates", type=int, default=800)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2.5e-4)
    parser.add_argument("--seed", type=int, default=10242)
    parser.add_argument("--visual-delay", type=int, default=2)
    parser.add_argument("--tactile-delay", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--ckpt-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--warm-start-from", type=str, default="")
    args = parser.parse_args()

    cfg = TrainConfig(
        group_name="skills_v11_2_blade_defense",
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
    env = GroupBV8MicroEnv(cfg)
    run_training(env, GROUP_B_SKILLS, cfg)


if __name__ == "__main__":
    main()
