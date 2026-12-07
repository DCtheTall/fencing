#!/usr/bin/env python3
"""Phase 1.5 Adversarial Co-Training (Group B vs. Group C + Group A slice, 16-segment blades).

Pairs pretrained Stage 1 `skills_v1_{footwork_evasion,blade_defense,offense_execution}`
policies head-to-head inside short 1-3s Rayon-parallel micro-episodes with 4 stability safeguards:
  1. Mixed Opponent Pool: 50% live adversarial partner + 30% historical snapshot ring + 20% scripted drills.
  2. Strict Physical Behavior Gates kept active on BOTH sides (prevents stop-hit collapse).
  3. Group A Adversarial Slice (#27 Shielded_March vs #25 Skyhook; #5/#15 vs C thrusts/cuts).
  4. Gentle Alternating Fine-Tuning (lr=1e-4, clip=0.15, alternating active learner every --alt-period updates).

Outputs fine-tuned checkpoints + frozen TorchScript models under `checkpoints/skills_v1_adversarial/`.

Example:
    .venv/bin/python python/rl_skills/skills_v1_adversarial_rl.py --updates 3000 --device auto
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
from pathlib import Path
import sys
import time
import numpy as np
import sim_py
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from rl_skills.common import (
    AUG_OBS_DIM,
    OBS_DIM,
    WEAPON_TO_IDX,
    MultiSkillGRU,
    SkillSpec,
    TrainConfig,
    compute_kinematic_features,
    export_checkpoint,
    select_devices,
)
from rl_skills.skills_v1_footwork_evasion_rl import GROUP_A_SKILLS
from rl_skills.skills_v1_blade_defense_rl import GROUP_B_SKILLS
from rl_skills.skills_v1_offense_execution_rl import GROUP_C_SKILLS

NUM_A = len(GROUP_A_SKILLS)  # 7
NUM_B = len(GROUP_B_SKILLS)  # 12
NUM_C = len(GROUP_C_SKILLS)  # 16

# Group identifiers
GRP_A = 0
GRP_B = 1
GRP_C = 2

# ---------------------------------------------------------------------------
# Phase 1.5 Adversarial Pairing Matrix
# Each entry: (p1_grp, p1_local_id, p2_grp, p2_local_id, weapons, dist_lo, dist_hi, max_steps)
# ---------------------------------------------------------------------------
PAIRING_MATRIX: list[tuple[int, int, int, int, tuple[str, ...], float, float, int]] = [
    # --- Group B (Defense / Blade) vs. Group C (Offense / Evasion) ---
    # #2 Active_Parry_Deflect vs Precision_Thrust / Edge_Cut / Sabre_Centerline_Point / Sabre_Whip_Over
    (GRP_B, 0,  GRP_C, 1,  ("foil", "epee", "sabre"), 1.80, 2.55, 34),
    (GRP_B, 0,  GRP_C, 4,  ("sabre",),                1.80, 2.50, 32),
    (GRP_B, 0,  GRP_C, 15, ("sabre",),                1.80, 2.50, 32),
    (GRP_B, 0,  GRP_C, 10, ("sabre",),                1.80, 2.40, 32),
    # #16 Circular_Counter_Parry vs Feint_Disengage / Coupe / False_Beat
    (GRP_B, 4,  GRP_C, 0,  ("foil", "epee", "sabre"), 1.70, 2.40, 34),
    (GRP_B, 4,  GRP_C, 5,  ("foil", "epee", "sabre"), 1.70, 2.35, 34),
    (GRP_B, 4,  GRP_C, 13, ("foil", "epee", "sabre"), 1.75, 2.40, 34),
    # #28 Low_Invitation_Parry_Riposte vs Precision_Thrust / Angled_Flick / Edge_Cut
    (GRP_B, 7,  GRP_C, 1,  ("foil", "epee", "sabre"), 1.85, 2.55, 38),
    (GRP_B, 7,  GRP_C, 2,  ("foil", "epee"),          1.80, 2.40, 36),
    (GRP_B, 7,  GRP_C, 4,  ("sabre",),                1.80, 2.50, 34),
    # #4 Blade_Beat_Takeover vs Derobement / Absence_Of_Blade / False_Beat
    (GRP_B, 1,  GRP_C, 7,  ("foil", "epee", "sabre"), 1.75, 2.35, 32),
    (GRP_B, 1,  GRP_C, 11, ("foil", "epee", "sabre"), 1.85, 2.45, 34),
    (GRP_B, 1,  GRP_C, 13, ("foil", "epee", "sabre"), 1.75, 2.35, 32),
    # #17 Prise_De_Fer_Transport vs Derobement / Absence_Of_Blade / Coule_Glide
    (GRP_B, 5,  GRP_C, 7,  ("foil", "epee"),          1.70, 2.35, 42),
    (GRP_B, 5,  GRP_C, 11, ("foil", "epee"),          1.80, 2.40, 42),
    (GRP_B, 5,  GRP_C, 14, ("foil", "epee"),          1.70, 2.30, 42),
    # #8 Opposition_Bind_Drive vs Coule_Glide / Derobement
    (GRP_B, 2,  GRP_C, 14, ("foil", "epee"),          1.70, 2.30, 40),
    (GRP_B, 2,  GRP_C, 7,  ("foil", "epee"),          1.70, 2.35, 40),
    # #26 Yielding_Parry_Cede vs Coule_Glide + B-vs-B (Opposition_Bind & Prise_De_Fer)
    (GRP_B, 6,  GRP_C, 14, ("foil", "epee"),          1.70, 2.30, 38),
    (GRP_B, 6,  GRP_B, 2,  ("foil", "epee"),          1.70, 2.30, 38),
    (GRP_B, 6,  GRP_B, 5,  ("foil", "epee"),          1.70, 2.30, 38),
    # #9 Point_In_Line_Hold vs Attack_In_Prep / Absence_Of_Blade / False_Beat / Blade_Beat
    (GRP_B, 3,  GRP_C, 12, ("foil", "epee", "sabre"), 1.90, 2.55, 36),
    (GRP_B, 3,  GRP_C, 11, ("foil", "epee", "sabre"), 1.90, 2.55, 36),
    (GRP_B, 3,  GRP_B, 1,  ("foil", "epee", "sabre"), 1.90, 2.55, 36),
    # #29 Infighting_Prime_Quinte_Parry vs Infighting_Close_Remise / Angled_Flick
    (GRP_B, 8,  GRP_C, 6,  ("foil", "epee"),          1.25, 1.65, 30),
    (GRP_B, 8,  GRP_C, 2,  ("foil", "epee"),          1.25, 1.65, 30),
    # #30 Opposition_Counter_Hit_Shield vs Hand_Pick / Limb_Stop_Hit / Attack_In_Prep / Angled_Flick
    (GRP_B, 9,  GRP_C, 8,  ("epee",),                 1.85, 2.45, 34),
    (GRP_B, 9,  GRP_C, 3,  ("epee",),                 1.85, 2.45, 34),
    (GRP_B, 9,  GRP_C, 12, ("foil", "epee"),          1.80, 2.45, 34),
    (GRP_B, 9,  GRP_C, 2,  ("epee", "foil"),          1.75, 2.35, 32),
    # #31 Low_Line_Sweep_Parry_Riposte vs Under_Guard_Flank_Flick / Limb_Stop_Hit / Edge_Cut
    (GRP_B, 10, GRP_C, 9,  ("foil", "epee"),          1.70, 2.25, 34),
    (GRP_B, 10, GRP_C, 3,  ("epee", "sabre"),         1.75, 2.35, 34),
    (GRP_B, 10, GRP_C, 4,  ("sabre",),                1.70, 2.30, 34),
    # #32 Extended_Counter_Parry_Riposte vs Precision_Thrust / Angled_Flick / Edge_Cut (close pocket)
    (GRP_B, 11, GRP_C, 1,  ("foil", "epee", "sabre"), 1.45, 1.95, 32),
    (GRP_B, 11, GRP_C, 2,  ("foil", "epee"),          1.45, 1.95, 32),
    (GRP_B, 11, GRP_C, 4,  ("sabre",),                1.45, 1.95, 32),
    # --- Group A Adversarial Slice (Footwork/Evasion vs Offense & Sabre March vs Skyhook) ---
    (GRP_A, 6,  GRP_A, 5,  ("sabre",),                2.00, 2.75, 34),  # #27 Shielded_March vs #25 Skyhook
    (GRP_A, 1,  GRP_C, 1,  ("foil", "epee", "sabre"), 1.95, 2.55, 34),  # #5 Pull_Short vs #6 Precision_Thrust
    (GRP_A, 1,  GRP_C, 4,  ("sabre",),                1.95, 2.55, 32),  # #5 Pull_Short vs #12 Edge_Cut
    (GRP_A, 4,  GRP_C, 1,  ("foil", "epee", "sabre"), 1.85, 2.40, 32),  # #15 Esquive vs #6 Precision_Thrust
    (GRP_A, 3,  GRP_B, 0,  ("foil", "epee"),          2.15, 2.85, 30),  # #14 Fleche vs #2 Active_Parry
    (GRP_A, 2,  GRP_A, 2,  ("sabre", "foil"),         3.80, 4.10, 18),  # #11 Box_Launch mirror
]


def _sample_goal_for(grp: int, sid: int, rng: np.random.Generator) -> np.ndarray:
    """Samples a valid 6-dim goal vector matching Stage 1 training distributions."""
    g = np.zeros(6, dtype=np.float32)
    if grp == GRP_A:
        if sid == 0:
            g[0], g[1] = rng.uniform(1.75, 2.75), rng.uniform(-1.0, 1.0)
        elif sid == 1:
            g[0], g[1], g[2] = rng.uniform(-0.22, 0.18), rng.uniform(-0.16, 0.16), rng.uniform(0.12, 0.32)
        elif sid == 2:
            g[0], g[1] = rng.uniform(0.6, 1.0), rng.uniform(-1.0, 1.0)
        elif sid == 3:
            g[0], g[1], g[2] = rng.uniform(-0.20, 0.16), rng.uniform(-0.15, 0.15), float(rng.choice([-1.0, 1.0]))
        elif sid == 4:
            g[0], g[1], g[2] = 1.0, rng.uniform(-0.28, 0.05), rng.uniform(-0.14, 0.14)
        elif sid == 5:
            g[0], g[1] = rng.uniform(-1.0, 1.0), rng.uniform(0.4, 1.0)
        elif sid == 6:
            g[0], g[1] = rng.uniform(0.5, 1.0), float(rng.choice([-1.0, 1.0]))
    elif grp == GRP_B:
        g[0] = float(rng.choice([-1.0, 1.0]))
        g[1] = rng.uniform(-0.25, 0.85)
        g[2] = rng.uniform(0.4, 1.0)
    else:  # GRP_C
        g[0] = rng.uniform(-0.25, 0.25)
        g[1] = rng.uniform(-0.20, 0.20)
        g[2] = rng.uniform(0.15, 0.85)
    return g


class SideTracker:
    """Per-side physical behavior gate trackers (mirrors v1 Stage 1 gates)."""

    def __init__(self, n: int) -> None:
        self.ep_parried = np.zeros(n, dtype=bool)
        self.ep_beat_won = np.zeros(n, dtype=bool)
        self.ep_bind_ticks = np.zeros(n, dtype=np.int64)
        self.ep_pil_ticks = np.zeros(n, dtype=np.int64)
        self.ep_was_bound = np.zeros(n, dtype=bool)
        self.ep_ceded_won = np.zeros(n, dtype=bool)
        self.ep_invited_low = np.zeros(n, dtype=bool)
        self.ep_high_guard_parry = np.zeros(n, dtype=bool)
        self.ep_shielded = np.zeros(n, dtype=bool)
        self.ep_low_swept = np.zeros(n, dtype=bool)
        self.ep_blade_caught = np.zeros(n, dtype=bool)
        self.ep_coupe_cleared = np.zeros(n, dtype=bool)
        self.ep_derobe_ticks = np.zeros(n, dtype=np.int64)
        self.ep_last_flick_step = np.full(n, -999, dtype=np.int64)
        self.ep_last_under_step = np.full(n, -999, dtype=np.int64)
        self.ep_last_whip_step = np.full(n, -999, dtype=np.int64)
        self.ep_last_cut_step = np.full(n, -999, dtype=np.int64)
        self.ep_min_tip_z = np.full(n, 9.0, dtype=np.float32)
        self.ep_max_tip_z = np.full(n, -9.0, dtype=np.float32)
        self.ep_absence_ticks = np.zeros(n, dtype=np.int64)
        self.ep_false_beat = np.zeros(n, dtype=bool)
        self.ep_coule_ticks = np.zeros(n, dtype=np.int64)
        self.ep_ducked = np.zeros(n, dtype=bool)
        self.ep_evaded = np.zeros(n, dtype=bool)
        self.ep_march_ticks = np.zeros(n, dtype=np.int64)

    def reset_mask(self, mask: np.ndarray) -> None:
        self.ep_parried[mask] = False
        self.ep_beat_won[mask] = False
        self.ep_bind_ticks[mask] = 0
        self.ep_pil_ticks[mask] = 0
        self.ep_was_bound[mask] = False
        self.ep_ceded_won[mask] = False
        self.ep_invited_low[mask] = False
        self.ep_high_guard_parry[mask] = False
        self.ep_shielded[mask] = False
        self.ep_low_swept[mask] = False
        self.ep_blade_caught[mask] = False
        self.ep_coupe_cleared[mask] = False
        self.ep_derobe_ticks[mask] = 0
        self.ep_last_flick_step[mask] = -999
        self.ep_last_under_step[mask] = -999
        self.ep_last_whip_step[mask] = -999
        self.ep_last_cut_step[mask] = -999
        self.ep_min_tip_z[mask] = 9.0
        self.ep_max_tip_z[mask] = -9.0
        self.ep_absence_ticks[mask] = 0
        self.ep_false_beat[mask] = False
        self.ep_coule_ticks[mask] = 0
        self.ep_ducked[mask] = False
        self.ep_evaded[mask] = False
        self.ep_march_ticks[mask] = 0


def compute_side_rewards(
    obs: np.ndarray,
    act: np.ndarray,
    touch_rew: np.ndarray,
    sim_done: np.ndarray,
    timeout: np.ndarray,
    step_count: np.ndarray,
    slot_grp: np.ndarray,
    slot_sid: np.ndarray,
    slot_weapon: np.ndarray,
    tr: SideTracker,
    slot_max: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes physically-gated rewards & success flags for one side (P1 or P2)."""
    N = len(obs)
    rew = np.zeros(N, dtype=np.float32)
    success = np.zeros(N, dtype=bool)
    speed_frac = (
        np.clip(1.0 - step_count.astype(np.float32) / np.maximum(slot_max.astype(np.float32), 1.0), 0.0, 1.0)
        if slot_max is not None
        else np.zeros(N, dtype=np.float32)
    )

    scored = touch_rew > 0.5
    got_hit = touch_rew < -0.5
    dist = obs[:, 0] * 7.0
    my_vx = obs[:, 3] * 5.0
    my_arm = obs[:, 7]
    opp_fw = np.round(obs[:, 10] * 7.0).astype(np.int64)
    my_line = np.round(act[:, 2]).astype(np.int64)
    row = obs[:, 43]
    cac = obs[:, 44]
    row_reason = np.round(obs[:, 46] * 5.0).astype(np.int64)
    my_bl = obs[:, 49]
    opp_bl = obs[:, 50]
    my_stance = obs[:, 52]
    my_stamina = obs[:, 53]
    rear_wall = 7.0 + obs[:, 2] * 7.0
    my_p14 = obs[:, 18:21]
    my_tip = obs[:, 27:30]
    opp_tip = obs[:, 39:42]
    my_tip_vel = obs[:, 55:58] * 15.0
    opp_hand = obs[:, 61:64]
    blade_gap = np.linalg.norm(obs[:, 21:24] - obs[:, 36:39], axis=-1)
    blade_bend = np.linalg.norm(my_tip - 4.0 * my_p14, axis=-1)
    tang_spd = np.linalg.norm(my_tip_vel[:, 1:3], axis=-1)
    is_foil = slot_weapon == 1

    # Universal hygiene + Foil off-target penalty
    rew -= np.where(my_stamina < 0.25, 0.008, 0.0)
    rew -= np.where(rear_wall < 0.85, 0.015, 0.0)
    rew -= np.where(is_foil & sim_done & (~scored) & (~got_hit) & (~timeout), 0.25, 0.0)

    # --- Group A gates ---
    ma = slot_grp == GRP_A
    if np.any(ma):
        tr.ep_evaded[ma] |= (
            (opp_fw[ma] == 6)
            | (((opp_fw[ma] == 4) | (obs[ma, 12] > 0.65)) & (my_vx[ma] < -0.35))
        ) & (~got_hit[ma])
        tr.ep_ducked[ma] |= (my_stance[ma] > 0.75)
        tr.ep_march_ticks[ma] += ((my_vx[ma] > 0.35) & (row[ma] > 0.5) & (my_arm[ma] > 0.25)).astype(np.int64)
        for sid in (1, 2, 3, 4, 5, 6):
            m = ma & (slot_sid == sid)
            if not np.any(m):
                continue
            if sid == 1:  # Pull_Short
                ok = scored[m] & (~got_hit[m]) & tr.ep_evaded[m]
                rew[m] += np.where(ok, 1.25, np.where(scored[m] & (~got_hit[m]), -0.10, 0.0)) - np.where(got_hit[m], 0.55, 0.0)
                success[m] = ok
            elif sid == 4:  # Esquive
                ok = scored[m] & (~got_hit[m]) & tr.ep_ducked[m]
                rew[m] += np.where(ok, 1.25, np.where(scored[m] & (~got_hit[m]), -0.10, 0.0)) - np.where(got_hit[m], 0.55, 0.0)
                success[m] = ok
            elif sid == 6:  # Sabre_Shielded_March
                rew[m] += np.where((my_vx[m] > 0.35) & (row[m] > 0.5), 0.03, -0.01)
                ok = (scored[m] & (~got_hit[m]) & (tr.ep_march_ticks[m] >= 3)) | (timeout[m] & (~got_hit[m]) & (tr.ep_march_ticks[m] >= 10))
                rew[m] += np.where(scored[m] & (~got_hit[m]) & (tr.ep_march_ticks[m] >= 3), 1.25, 0.0) - np.where(got_hit[m], 0.70, 0.0)
                success[m] = ok
            else:
                ok = scored[m] & (~got_hit[m])
                spd = 0.25 * speed_frac[m] if sid == 3 else 0.0  # #14 Fleche speed-of-touch bonus
                rew[m] += np.where(ok, 1.15 + spd, 0.0) - np.where(got_hit[m], 0.55, 0.0)
                success[m] = ok

    # --- Group B gates (strict blade contact / parry / bind / opposition) ---
    mb = slot_grp == GRP_B
    if np.any(mb):
        parry_now = (opp_bl[mb] > 0.10) | ((row[mb] > 0.5) & (row_reason[mb] == 4))
        beat_now = (opp_bl[mb] > 0.10) | ((row[mb] > 0.5) & (row_reason[mb] == 3))
        bound_now = opp_bl[mb] > my_bl[mb] + 0.05
        tr.ep_parried[mb] |= parry_now
        tr.ep_beat_won[mb] |= beat_now
        tr.ep_bind_ticks[mb] += bound_now.astype(np.int64)
        tr.ep_pil_ticks[mb] += ((my_arm[mb] > 0.85) & (my_tip[mb, 0] > 0.72) & (my_bl[mb] < 0.08)).astype(np.int64)
        tr.ep_was_bound[mb] |= (my_bl[mb] > 0.08) | (blade_gap[mb] < 0.16)
        tr.ep_ceded_won[mb] |= tr.ep_was_bound[mb] & bound_now
        tr.ep_invited_low[mb] |= (my_tip[mb, 1] < -0.05) & (step_count[mb] <= 8)
        tr.ep_high_guard_parry[mb] |= parry_now & ((my_line[mb] == 4) | (my_line[mb] == 5) | (my_tip[mb, 1] > 0.05))
        tr.ep_shielded[mb] |= (my_arm[mb] > 0.65) & ((opp_bl[mb] > 0.08) | (blade_gap[mb] < 0.22))
        tr.ep_low_swept[mb] |= parry_now & ((my_line[mb] == 2) | (my_line[mb] == 3) | (my_line[mb] == 6) | (my_tip[mb, 1] < -0.06))

        for sid in range(NUM_B):
            m = mb & (slot_sid == sid)
            if not np.any(m):
                continue
            if sid in (0, 4, 11):  # Active_Parry, Circular_Parry, Extended_Counter_Parry
                gate = tr.ep_parried[m] & ((dist[m] < 2.25) if sid == 11 else True)
                rew[m] += np.where(scored[m] & (~got_hit[m]) & gate, 1.30, np.where(scored[m] & (~got_hit[m]), -0.15, 0.0)) - np.where(got_hit[m], 0.60, 0.0)
                success[m] = (scored[m] & (~got_hit[m]) & gate) | (timeout[m] & gate & (~got_hit[m]))
            elif sid == 1:  # Blade_Beat
                gate = tr.ep_beat_won[m]
                rew[m] += np.where(scored[m] & (~got_hit[m]) & gate, 1.30, np.where(scored[m] & (~got_hit[m]), -0.15, 0.0)) - np.where(got_hit[m], 0.55, 0.0)
                success[m] = (scored[m] & (~got_hit[m]) & gate) | (timeout[m] & gate & (~got_hit[m]))
            elif sid in (2, 5):  # Opposition_Bind, Prise_De_Fer
                gate = tr.ep_bind_ticks[m] >= 1
                rew[m] += np.where(opp_bl[m] > my_bl[m] + 0.05, 0.06, 0.0)
                rew[m] += np.where(scored[m] & (~got_hit[m]) & gate, 1.30, np.where(scored[m] & (~got_hit[m]), -0.15, 0.0)) - np.where(got_hit[m], 0.55, 0.0)
                success[m] = (scored[m] & (~got_hit[m]) & gate) | (timeout[m] & (tr.ep_bind_ticks[m] >= 5) & (~got_hit[m]))
            elif sid == 3:  # Point_In_Line
                rew[m] += np.where((my_arm[m] > 0.85) & (my_bl[m] < 0.08), 0.04, -0.015)
                rew[m] += np.where(scored[m] & (~got_hit[m]), 1.15, 0.0) - np.where(got_hit[m], 0.60, 0.0)
                success[m] = (scored[m] & (~got_hit[m])) | (timeout[m] & (tr.ep_pil_ticks[m] >= 16) & (~got_hit[m]))
            elif sid == 6:  # Yielding_Parry_Cede
                gate = tr.ep_ceded_won[m]
                rew[m] += np.where(scored[m] & (~got_hit[m]) & gate, 1.30, np.where(scored[m] & (~got_hit[m]), -0.15, 0.0)) - np.where(got_hit[m], 0.55, 0.0)
                success[m] = (scored[m] & (~got_hit[m]) & gate) | (timeout[m] & gate & (~got_hit[m]))
            elif sid == 7:  # Low_Invitation_Parry_Riposte
                gate = tr.ep_invited_low[m] & tr.ep_parried[m]
                rew[m] += np.where(scored[m] & (~got_hit[m]) & gate, 1.35, np.where(scored[m] & (~got_hit[m]), -0.15, 0.0)) - np.where(got_hit[m], 0.60, 0.0)
                success[m] = scored[m] & (~got_hit[m]) & gate
            elif sid == 8:  # Infighting_Prime_Quinte_Parry
                gate = tr.ep_high_guard_parry[m]
                rew[m] -= np.where(cac[m] > 0.45, 0.08, 0.0)
                rew[m] += np.where(scored[m] & (~got_hit[m]) & gate, 1.35, np.where(scored[m] & (~got_hit[m]), -0.15, 0.0)) - np.where(got_hit[m], 0.60, 0.0)
                success[m] = scored[m] & (~got_hit[m]) & gate
            elif sid == 9:  # Opposition_Counter_Hit_Shield
                gate = tr.ep_shielded[m]
                rew[m] += np.where(scored[m] & (~got_hit[m]) & gate, 1.35, np.where(scored[m] & (~got_hit[m]), -0.15, 0.0)) - np.where(got_hit[m], 0.70, 0.0)
                success[m] = scored[m] & (~got_hit[m]) & gate
            elif sid == 10:  # Low_Line_Sweep_Parry_Riposte
                gate = tr.ep_low_swept[m]
                rew[m] += np.where(scored[m] & (~got_hit[m]) & gate, 1.35, np.where(scored[m] & (~got_hit[m]), -0.15, 0.0)) - np.where(got_hit[m], 0.60, 0.0)
                success[m] = (scored[m] & (~got_hit[m]) & gate) | (timeout[m] & gate & (~got_hit[m]))

    # --- Group C gates (recency-checked flicks/whips/cuts + evasion/distance) ---
    mc = slot_grp == GRP_C
    if np.any(mc):
        tr.ep_blade_caught[mc] |= (my_bl[mc] > 0.07)
        tr.ep_min_tip_z[mc] = np.minimum(tr.ep_min_tip_z[mc], my_tip[mc, 2])
        tr.ep_max_tip_z[mc] = np.maximum(tr.ep_max_tip_z[mc], my_tip[mc, 2])
        did_fl = (blade_bend[mc] > 0.065) & (tang_spd[mc] > 5.0) & (my_arm[mc] > 0.50)
        tr.ep_last_flick_step[mc] = np.where(did_fl, step_count[mc], tr.ep_last_flick_step[mc])
        did_un = (my_tip[mc, 1] < -0.08) & (my_tip_vel[mc, 1] > 3.0) & (blade_bend[mc] > 0.055)
        tr.ep_last_under_step[mc] = np.where(did_un, step_count[mc], tr.ep_last_under_step[mc])
        did_wh = (blade_bend[mc] > 0.050) & (tang_spd[mc] > 6.5)
        tr.ep_last_whip_step[mc] = np.where(did_wh, step_count[mc], tr.ep_last_whip_step[mc])
        tr.ep_last_cut_step[mc] = np.where(tang_spd[mc] > 6.5, step_count[mc], tr.ep_last_cut_step[mc])
        tr.ep_coupe_cleared[mc] |= (my_tip[mc, 1] > opp_tip[mc, 1] + 0.14) & (my_bl[mc] < 0.05)
        tr.ep_derobe_ticks[mc] += ((my_arm[mc] > 0.80) & (my_bl[mc] < 0.04)).astype(np.int64)
        tr.ep_absence_ticks[mc] += ((blade_gap[mc] > 0.22) & (~tr.ep_blade_caught[mc])).astype(np.int64)
        tr.ep_false_beat[mc] |= (tang_spd[mc] > 5.0) & (blade_gap[mc] >= 0.06) & (blade_gap[mc] <= 0.36) & (~tr.ep_blade_caught[mc])
        tr.ep_coule_ticks[mc] += ((blade_gap[mc] < 0.18) & (my_bl[mc] < 0.25) & (my_arm[mc] > 0.50)).astype(np.int64)

        for sid in range(NUM_C):
            m = mc & (slot_sid == sid)
            if not np.any(m):
                continue
            if sid == 0:  # Feint_Disengage
                gate = ((tr.ep_max_tip_z[m] - tr.ep_min_tip_z[m]) > 0.16) & (~tr.ep_blade_caught[m])
            elif sid == 2:  # Angled_Flick
                gate = (step_count[m] - tr.ep_last_flick_step[m]) <= 5
            elif sid == 3:  # Limb_Stop_Hit
                gate = dist[m] >= 1.72
            elif sid == 4:  # Edge_Cut_Arc
                gate = (step_count[m] - tr.ep_last_cut_step[m]) <= 4
            elif sid == 5:  # Coupe
                gate = tr.ep_coupe_cleared[m]
            elif sid == 7:  # Derobement
                gate = ~tr.ep_blade_caught[m]
            elif sid == 8:  # Epee_Hand_Pick
                gate = (dist[m] >= 1.82) & (np.linalg.norm(my_tip[m] - opp_hand[m], axis=-1) < 0.42)
            elif sid == 9:  # Under_Guard_Flick
                gate = (step_count[m] - tr.ep_last_under_step[m]) <= 5
            elif sid == 10:  # Sabre_Whip_Over
                gate = (step_count[m] - tr.ep_last_whip_step[m]) <= 4
            elif sid == 11:  # Absence_Of_Blade
                gate = (~tr.ep_blade_caught[m]) & (tr.ep_absence_ticks[m] >= 2)
            elif sid == 12:  # Attack_In_Prep
                gate = (slot_weapon[m] == 0) | (row[m] >= 0.0)
            elif sid == 13:  # False_Beat
                gate = tr.ep_false_beat[m] & (~tr.ep_blade_caught[m])
            elif sid == 14:  # Coule_Glide
                gate = tr.ep_coule_ticks[m] >= 2
            elif sid == 15:  # Sabre_Centerline_Point_Thrust
                gate = (blade_bend[m] < 0.040) & (tang_spd[m] < 5.5) & (my_arm[m] > 0.70)
            else:  # #6 Precision_Thrust, #19 Infighting_Remise
                gate = np.ones(int(np.sum(m)), dtype=bool)

            ok = scored[m] & (~got_hit[m]) & gate
            # Option 1: speed-of-touch bonus for explosive direct finishers (#6, #12, #34, #37)
            spd = 0.25 * speed_frac[m] if sid in (1, 4, 12, 15) else 0.0
            rew[m] += np.where(ok, 1.30 + spd, np.where(scored[m] & (~got_hit[m]), -0.10, 0.0)) - np.where(got_hit[m], 0.55, 0.0)
            if sid == 7:
                success[m] = ok | (timeout[m] & (tr.ep_derobe_ticks[m] >= 14) & (~tr.ep_blade_caught[m]) & (~got_hit[m]))
            else:
                success[m] = ok

    return rew, success


def _scripted_drill_actions(
    obs_opp: np.ndarray,
    step_count: np.ndarray,
    is_sabre: np.ndarray,
    p1_grp: np.ndarray | None = None,
    p1_sid: np.ndarray | None = None,
    slot_ids: np.ndarray | None = None,
) -> np.ndarray:
    """20% anchor opponent: oscillating scripted drill + zero-windup straight Lunge/SabreCut vs parries."""
    N = len(obs_opp)
    act = np.zeros((N, 6), dtype=np.float32)
    dist = obs_opp[:, 0] * 7.0
    sw = (step_count // 4) % 2 == 0
    act[:, 0] = np.where(dist < 2.25, 3.0, 1.0)
    act[:, 1] = np.where(step_count >= 2, 1.0, 0.0)
    act[:, 2] = np.where(sw, 0.0, np.where(is_sabre, 7.0, 1.0))
    act[:, 3] = np.where(is_sabre, -0.65, np.where(sw, 0.12, -0.15))
    act[:, 4] = np.where(sw, 0.08, -0.22)
    act[:, 5] = 1.0

    # Option 2: 50% of scripted slots facing #2 Active_Parry, #16 Circular_Parry, #32 Extended_Counter_Parry
    # fire fast, zero-windup straight Lunge (Foil/Epee) or SabreCut (Sabre) so Group B stays razor-sharp!
    if p1_grp is not None and p1_sid is not None and slot_ids is not None:
        is_parry_target = (p1_grp == GRP_B) & ((p1_sid == 0) | (p1_sid == 4) | (p1_sid == 11))
        fast_m = is_parry_target & ((slot_ids % 2) == 0)
        if np.any(fast_m):
            alt_line = ((slot_ids[fast_m] // 2) % 2) == 0
            act[fast_m, 0] = np.where(dist[fast_m] < 2.55, 3.0, 1.0)  # Immediate explosive lunge
            act[fast_m, 1] = 1.0  # Zero-windup arm extension on tick 0
            act[fast_m, 2] = np.where(
                is_sabre[fast_m],
                np.where(alt_line, 1.0, 7.0),  # Quarte / Tierce cut lines
                np.where(alt_line, 0.0, 1.0),  # Sixte / Quarte straight thrust lines
            )
            act[fast_m, 3] = np.where(
                is_sabre[fast_m],
                np.where(step_count[fast_m] >= 1, -0.85, 0.35),  # Cocked -> fast downward head/flank cut
                0.0,  # Flat straight torso lunge
            )
            act[fast_m, 4] = 0.0
            act[fast_m, 5] = 2.0  # Deep lunge stance
    return act


def _build_group_input(
    obs: np.ndarray,
    prev_obs: np.ndarray,
    dt: float,
    weapon_oh: np.ndarray,
    sid: np.ndarray,
    num_skills: int,
    goals: np.ndarray,
) -> np.ndarray:
    aug = compute_kinematic_features(obs, prev_obs, dt)
    s_oh = np.eye(num_skills, dtype=np.float32)[sid]
    return np.concatenate([aug, weapon_oh, s_oh, goals], axis=-1).astype(np.float32, copy=False)


def _ppo_update(
    policy: MultiSkillGRU,
    optimizer: torch.optim.Optimizer,
    buf_x: np.ndarray,
    buf_h0: np.ndarray,
    buf_act: np.ndarray,
    buf_logp: np.ndarray,
    buf_rew: np.ndarray,
    buf_val: np.ndarray,
    buf_done: np.ndarray,
    buf_sabre: np.ndarray,
    buf_sid: np.ndarray,
    slot_mask: np.ndarray,
    train_dev: torch.device,
    clip_eps: float = 0.15,
    chunk_len: int = 16,
    ppo_epochs: int = 3,
) -> float:
    """Fused BPTT PPO update over only the slots belonging to the active group."""
    idxs = np.flatnonzero(slot_mask)
    if len(idxs) == 0:
        return 0.0

    T = buf_rew.shape[0]
    B = len(idxs)
    rew = buf_rew[:, idxs]
    val = buf_val[:, idxs]
    done = buf_done[:, idxs]

    adv = np.zeros((T, B), dtype=np.float32)
    last_gae = np.zeros(B, dtype=np.float32)
    gamma, gae_lambda = 0.99, 0.95
    for t in reversed(range(T)):
        nxt = val[t + 1] if t + 1 < T else np.zeros(B, dtype=np.float32)
        non_term = 1.0 - done[t].astype(np.float32)
        delta = rew[t] + gamma * nxt * non_term - val[t]
        last_gae = delta + gamma * gae_lambda * non_term * last_gae
        adv[t] = last_gae
    ret = adv + val
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    n_chunks = T // chunk_len
    if n_chunks == 0:
        return 0.0

    x_t = torch.from_numpy(buf_x[: n_chunks * chunk_len, idxs]).reshape(n_chunks, chunk_len, B, -1).permute(1, 0, 2, 3).reshape(chunk_len, n_chunks * B, -1).to(train_dev)
    h0_t = torch.from_numpy(buf_h0[: n_chunks * chunk_len : chunk_len, idxs]).reshape(1, n_chunks * B, -1).to(train_dev)
    act_t = torch.from_numpy(buf_act[: n_chunks * chunk_len, idxs]).reshape(n_chunks, chunk_len, B, 6).permute(1, 0, 2, 3).reshape(chunk_len, n_chunks * B, 6).to(train_dev)
    old_lp_t = torch.from_numpy(buf_logp[: n_chunks * chunk_len, idxs]).reshape(n_chunks, chunk_len, B).permute(1, 0, 2).reshape(chunk_len, n_chunks * B).to(train_dev)
    adv_t = torch.from_numpy(adv[: n_chunks * chunk_len]).reshape(n_chunks, chunk_len, B).permute(1, 0, 2).reshape(chunk_len, n_chunks * B).to(train_dev)
    ret_t = torch.from_numpy(ret[: n_chunks * chunk_len]).reshape(n_chunks, chunk_len, B).permute(1, 0, 2).reshape(chunk_len, n_chunks * B).to(train_dev)
    sab_t = torch.from_numpy(buf_sabre[: n_chunks * chunk_len, idxs]).reshape(n_chunks, chunk_len, B).permute(1, 0, 2).reshape(chunk_len, n_chunks * B).to(train_dev)
    sid_t = torch.from_numpy(buf_sid[: n_chunks * chunk_len, idxs]).reshape(n_chunks, chunk_len, B).permute(1, 0, 2).reshape(chunk_len, n_chunks * B).to(train_dev)

    policy.to(train_dev)
    policy.train()
    total_kl = 0.0
    n_tot = n_chunks * B
    mb = min(256, n_tot)
    for _ in range(ppo_epochs):
        perm = torch.randperm(n_tot, device=train_dev)
        for s in range(0, n_tot, mb):
            mb_i = perm[s : s + mb]
            lp, ent_d, ent_c, v = policy.evaluate_chunks(
                x_t[:, mb_i], h0_t[:, mb_i], act_t[:, mb_i], sab_t[:, mb_i], sid_t[:, mb_i]
            )
            ratio = torch.exp(lp - old_lp_t[:, mb_i])
            s1 = ratio * adv_t[:, mb_i]
            s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[:, mb_i]
            loss_pi = -torch.min(s1, s2).mean()
            loss_v = 0.5 * ((v - ret_t[:, mb_i]) ** 2).mean()
            loss_ent = -0.006 * ent_d.mean() - 0.002 * ent_c.mean()
            loss = loss_pi + 0.5 * loss_v + loss_ent
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()
            with torch.no_grad():
                total_kl = float((old_lp_t[:, mb_i] - lp).mean().item())
    return total_kl


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1.5 Adversarial Co-Training (Group B vs C + Group A slice).")
    parser.add_argument("--num-envs", type=int, default=384)
    parser.add_argument("--blade-segments", type=int, default=16)
    parser.add_argument("--updates", type=int, default=3000)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--alt-period", type=int, default=50, help="Updates per active group before rotating")
    parser.add_argument("--snapshot-interval", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip-eps", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=3142)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--stage1-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "checkpoints" / "skills_v1_adversarial"))
    parser.add_argument("--resume", action="store_true", help="Resume Phase 1.5 from --resume-from (or --out-dir)/*/latest.pt")
    parser.add_argument("--resume-from", type=str, default="", help="Optional source checkpoint dir when --resume is set (preserves prior run dir)")
    parser.add_argument("--allow-fresh", action="store_true", help="Allow starting without Stage 1 checkpoints (for smoke tests)")
    args = parser.parse_args()

    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    rollout_dev, train_dev = select_devices(args.device)
    goal_dim = 6
    dt = 4 / 60.0

    # Build policies for Groups A (192), B (256), C (256)
    specs = {
        GRP_A: ("skills_v1_footwork_evasion", GROUP_A_SKILLS, NUM_A, 192),
        GRP_B: ("skills_v1_blade_defense", GROUP_B_SKILLS, NUM_B, 256),
        GRP_C: ("skills_v1_offense_execution", GROUP_C_SKILLS, NUM_C, 256),
    }
    policies: dict[int, MultiSkillGRU] = {}
    optimizers: dict[int, torch.optim.Optimizer] = {}
    snapshots: dict[int, deque[MultiSkillGRU]] = {GRP_A: deque(maxlen=6), GRP_B: deque(maxlen=6), GRP_C: deque(maxlen=6)}

    stage1_root = Path(args.stage1_dir)
    out_root = Path(args.out_dir)
    resume_root = Path(args.resume_from) if args.resume_from else out_root
    start_upd = 0
    for grp, (gname, _sk, n_sk, hdim) in specs.items():
        in_dim = AUG_OBS_DIM + 3 + n_sk + goal_dim
        pol = MultiSkillGRU(in_dim, n_sk, hidden_dim=hdim)
        ckpt_file = stage1_root / gname / "latest.pt"
        if ckpt_file.exists():
            ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            pol.load_state_dict(ck["policy"])
            print(f"Loaded Stage 1 {gname} from {ckpt_file} (upd={ck.get('update', '?')})")
        elif not args.allow_fresh:
            raise FileNotFoundError(f"Missing Stage 1 checkpoint: {ckpt_file} (pass --allow-fresh for smoke testing)")
        else:
            print(f"[allow-fresh] Initialized fresh {gname} (h={hdim}, skills={n_sk})")
        # Always keep Stage 1 anchor in historical snapshot ring
        snapshots[grp].append(copy.deepcopy(pol).cpu().eval())
        opt = torch.optim.Adam(pol.parameters(), lr=args.lr, eps=1e-5)
        if args.resume:
            res_file = resume_root / gname / "latest.pt"
            if not res_file.exists():
                raise FileNotFoundError(f"--resume requested but missing {res_file}")
            rck = torch.load(res_file, map_location="cpu", weights_only=False)
            pol.load_state_dict(rck["policy"])
            if "optimizer" in rck:
                opt.load_state_dict(rck["optimizer"])
                for st in opt.state.values():
                    for k, v in st.items():
                        if isinstance(v, torch.Tensor):
                            st[k] = v.to(train_dev)
            start_upd = max(start_upd, int(rck.get("update", 0)))
            snapshots[grp].append(copy.deepcopy(pol).cpu().eval())
            print(f"Resumed Phase 1.5 {gname} from {res_file} (upd={rck.get('update', '?')})")
        policies[grp] = pol
        optimizers[grp] = opt

    # Expand weapon x opp_handedness buckets and assign pairing rows
    weapon_pairs: dict[str, list[tuple]] = {"foil": [], "epee": [], "sabre": []}
    for row in PAIRING_MATRIX:
        for w in row[4]:
            weapon_pairs[w].append(row)

    bucket_specs = [(w, lh) for w in ("foil", "epee", "sabre") for lh in (False, True)]
    weights = np.array([len(weapon_pairs[w]) for w, _ in bucket_specs], dtype=np.float64)
    counts = np.maximum(4, np.round(args.num_envs * weights / weights.sum()).astype(int))
    counts[0] += args.num_envs - int(counts.sum())

    N = args.num_envs
    buckets = []
    slot_weapon = np.zeros(N, dtype=np.int64)
    p1_grp = np.zeros(N, dtype=np.int64)
    p1_sid = np.zeros(N, dtype=np.int64)
    p2_grp = np.zeros(N, dtype=np.int64)
    p2_sid = np.zeros(N, dtype=np.int64)
    slot_lo = np.zeros(N, dtype=np.float32)
    slot_hi = np.zeros(N, dtype=np.float32)
    slot_max = np.zeros(N, dtype=np.int64)
    # Opponent mode per slot: 0 = live (50%), 1 = historical snapshot (30%), 2 = scripted drill (20%)
    slot_opp_mode = np.zeros(N, dtype=np.int64)

    offset = 0
    for b_idx, ((w, opp_lh), n_slots) in enumerate(zip(bucket_specs, counts)):
        n_slots = int(n_slots)
        env = sim_py.ParallelFencingEnv(
            num_envs=n_slots, weapon=w, seed=args.seed + b_idx * 1009,
            score_limit=15, bout_duration_secs=180.0, auto_reset=True,
            record_replays=False, blade_segments=args.blade_segments,
            p1_left_handed=False, p2_left_handed=opp_lh,
        )
        buckets.append((offset, offset + n_slots, w, env))
        plist = weapon_pairs[w]
        for k in range(n_slots):
            idx = offset + k
            g1, s1, g2, s2, _ws, lo, hi, msteps = plist[k % len(plist)]
            slot_weapon[idx] = WEAPON_TO_IDX[w]
            p1_grp[idx], p1_sid[idx] = g1, s1
            p2_grp[idx], p2_sid[idx] = g2, s2
            slot_lo[idx], slot_hi[idx], slot_max[idx] = lo, hi, msteps
            r = (k % 10)
            slot_opp_mode[idx] = 0 if r < 5 else (1 if r < 8 else 2)
        offset += n_slots

    weapon_oh = np.eye(3, dtype=np.float32)[slot_weapon]
    is_sabre = slot_weapon == 2
    obs_p1 = np.zeros((N, OBS_DIM), dtype=np.float32)
    obs_p2 = np.zeros((N, OBS_DIM), dtype=np.float32)
    prev_p1 = np.zeros((N, OBS_DIM), dtype=np.float32)
    prev_p2 = np.zeros((N, OBS_DIM), dtype=np.float32)
    g_p1 = np.stack([_sample_goal_for(int(p1_grp[i]), int(p1_sid[i]), rng) for i in range(N)])
    g_p2 = np.stack([_sample_goal_for(int(p2_grp[i]), int(p2_sid[i]), rng) for i in range(N)])
    step_count = np.zeros(N, dtype=np.int64)
    tr1, tr2 = SideTracker(N), SideTracker(N)

    # Initial reset
    for lo, hi, _w, env in buckets:
        o = env.reset()
        obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
    dists = rng.uniform(slot_lo, slot_hi).astype(np.float32)
    for lo, hi, _w, env in buckets:
        o = env.reset_slots(list(range(hi - lo)), dists[lo:hi].tolist())
        obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
    prev_p1[:] = obs_p1
    prev_p2[:] = obs_p2

    # Hidden states per side (padded to max hidden_dim=256)
    h1 = {g: torch.zeros(1, N, specs[g][3]) for g in (GRP_A, GRP_B, GRP_C)}
    h2 = {g: torch.zeros(1, N, specs[g][3]) for g in (GRP_A, GRP_B, GRP_C)}

    T = args.rollout_steps
    sr_hist = {GRP_A: deque(maxlen=400), GRP_B: deque(maxlen=400), GRP_C: deque(maxlen=400)}
    rotation = [GRP_B, GRP_C, GRP_B, GRP_C, GRP_A]  # Focus 80% on B/C, 20% on A
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(f"Phase 1.5 Adversarial Co-Training | envs={N} segs={args.blade_segments} updates={start_upd+1}..{args.updates} rollout={rollout_dev} train={train_dev}")

    for upd in range(start_upd + 1, args.updates + 1):
        active_grp = rotation[((upd - 1) // args.alt_period) % len(rotation)]
        _, _, n_sk_act, hdim_act = specs[active_grp]
        in_dim_act = AUG_OBS_DIM + 3 + n_sk_act + goal_dim

        # Move all policies to CPU for fast batched rollout inference
        for g in (GRP_A, GRP_B, GRP_C):
            policies[g].to(rollout_dev).eval()

        # Allocate rollout buffers for BOTH sides (P1 slots where p1_grp==active_grp, P2 slots where p2_grp==active_grp & live)
        p1_train_mask = p1_grp == active_grp
        p2_train_mask = (p2_grp == active_grp) & (slot_opp_mode == 0)

        buf1_x = np.zeros((T, N, in_dim_act), dtype=np.float32)
        buf1_h0 = np.zeros((T, N, hdim_act), dtype=np.float32)
        buf1_act = np.zeros((T, N, 6), dtype=np.float32)
        buf1_lp = np.zeros((T, N), dtype=np.float32)
        buf1_rew = np.zeros((T, N), dtype=np.float32)
        buf1_val = np.zeros((T, N), dtype=np.float32)
        buf1_done = np.zeros((T, N), dtype=bool)

        buf2_x = np.zeros((T, N, in_dim_act), dtype=np.float32)
        buf2_h0 = np.zeros((T, N, hdim_act), dtype=np.float32)
        buf2_act = np.zeros((T, N, 6), dtype=np.float32)
        buf2_lp = np.zeros((T, N), dtype=np.float32)
        buf2_rew = np.zeros((T, N), dtype=np.float32)
        buf2_val = np.zeros((T, N), dtype=np.float32)
        buf2_done = np.zeros((T, N), dtype=bool)

        sab_t_all = torch.from_numpy(is_sabre)
        buf_sab = np.broadcast_to(is_sabre[None, :], (T, N)).copy()
        buf1_sid = np.broadcast_to(p1_sid[None, :], (T, N)).copy()
        buf2_sid = np.broadcast_to(p2_sid[None, :], (T, N)).copy()

        # Pick one random snapshot per group for this rollout's 30% historical slots
        cur_snaps = {g: snapshots[g][int(rng.integers(0, len(snapshots[g])))] for g in (GRP_A, GRP_B, GRP_C)}

        for t in range(T):
            act1 = np.zeros((N, 6), dtype=np.float32)
            act2 = np.zeros((N, 6), dtype=np.float32)

            # P1 actions by group
            for g in (GRP_A, GRP_B, GRP_C):
                m = p1_grp == g
                if not np.any(m):
                    continue
                idxs = np.flatnonzero(m)
                x_g = _build_group_input(obs_p1[idxs], prev_p1[idxs], dt, weapon_oh[idxs], p1_sid[idxs], specs[g][2], g_p1[idxs])
                h_in = h1[g][:, idxs, :]
                if g == active_grp:
                    buf1_x[t, idxs] = x_g
                    buf1_h0[t, idxs] = h_in[0].numpy()
                a_t, lp_t, v_t, h_out = policies[g].act_step(
                    torch.from_numpy(x_g), h_in, sab_t_all[idxs], torch.from_numpy(p1_sid[idxs]), deterministic=(g != active_grp)
                )
                act1[idxs] = a_t.numpy()
                h1[g][:, idxs, :] = h_out
                if g == active_grp:
                    buf1_act[t, idxs] = act1[idxs]
                    buf1_lp[t, idxs] = lp_t.numpy()
                    buf1_val[t, idxs] = v_t.numpy()

            # P2 actions: 50% live, 30% historical snapshot, 20% scripted drill
            m_script = slot_opp_mode == 2
            if np.any(m_script):
                s_idxs = np.flatnonzero(m_script)
                act2[m_script] = _scripted_drill_actions(
                    obs_p2[m_script], step_count[m_script], is_sabre[m_script],
                    p1_grp=p1_grp[m_script], p1_sid=p1_sid[m_script], slot_ids=s_idxs,
                )
            for g in (GRP_A, GRP_B, GRP_C):
                for mode in (0, 1):
                    m = (p2_grp == g) & (slot_opp_mode == mode)
                    if not np.any(m):
                        continue
                    idxs = np.flatnonzero(m)
                    x_g = _build_group_input(obs_p2[idxs], prev_p2[idxs], dt, weapon_oh[idxs], p2_sid[idxs], specs[g][2], g_p2[idxs])
                    h_in = h2[g][:, idxs, :]
                    net = policies[g] if mode == 0 else cur_snaps[g]
                    if mode == 0 and g == active_grp:
                        buf2_x[t, idxs] = x_g
                        buf2_h0[t, idxs] = h_in[0].numpy()
                    a_t, lp_t, v_t, h_out = net.act_step(
                        torch.from_numpy(x_g), h_in, sab_t_all[idxs], torch.from_numpy(p2_sid[idxs]),
                        deterministic=(mode == 1 or g != active_grp),
                    )
                    act2[idxs] = a_t.numpy()
                    h2[g][:, idxs, :] = h_out
                    if mode == 0 and g == active_grp:
                        buf2_act[t, idxs] = act2[idxs]
                        buf2_lp[t, idxs] = lp_t.numpy()
                        buf2_val[t, idxs] = v_t.numpy()

            prev_p1[:] = obs_p1
            prev_p2[:] = obs_p2
            rew_raw1 = np.zeros(N, dtype=np.float32)
            rew_raw2 = np.zeros(N, dtype=np.float32)
            sim_done = np.zeros(N, dtype=bool)
            for lo, hi, _w, env in buckets:
                pair = np.ascontiguousarray(np.stack([act1[lo:hi], act2[lo:hi]], axis=1), dtype=np.float32)
                o, r, d = env.step_n(pair, 4)
                obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
                rew_raw1[lo:hi], rew_raw2[lo:hi] = r[:, 0], r[:, 1]
                sim_done[lo:hi] = d

            step_count += 1
            timeout = step_count >= slot_max
            r1, s1 = compute_side_rewards(obs_p1, act1, rew_raw1, sim_done, timeout, step_count, p1_grp, p1_sid, slot_weapon, tr1, slot_max=slot_max)
            r2, s2 = compute_side_rewards(obs_p2, act2, rew_raw2, sim_done, timeout, step_count, p2_grp, p2_sid, slot_weapon, tr2, slot_max=slot_max)

            dones = sim_done | (rew_raw1 > 0.5) | (rew_raw1 < -0.5) | timeout
            buf1_rew[t], buf1_done[t] = r1, dones
            buf2_rew[t], buf2_done[t] = r2, dones

            done_idxs = np.flatnonzero(dones)
            if len(done_idxs) > 0:
                for i in done_idxs:
                    sr_hist[int(p1_grp[i])].append(1.0 if s1[i] else 0.0)
                    if slot_opp_mode[i] == 0:
                        sr_hist[int(p2_grp[i])].append(1.0 if s2[i] else 0.0)
                    g_p1[i] = _sample_goal_for(int(p1_grp[i]), int(p1_sid[i]), rng)
                    g_p2[i] = _sample_goal_for(int(p2_grp[i]), int(p2_sid[i]), rng)
                step_count[dones] = 0
                tr1.reset_mask(dones)
                tr2.reset_mask(dones)
                for g in (GRP_A, GRP_B, GRP_C):
                    h1[g][:, done_idxs, :] = 0.0
                    h2[g][:, done_idxs, :] = 0.0
                dists_d = rng.uniform(slot_lo, slot_hi).astype(np.float32)
                for lo, hi, _w, env in buckets:
                    loc = np.flatnonzero(dones[lo:hi])
                    if len(loc) > 0:
                        o = env.reset_slots(loc.tolist(), dists_d[lo + loc].tolist())
                        obs_p1[lo + loc], obs_p2[lo + loc] = o[:, 0, :], o[:, 1, :]
                prev_p1[dones] = obs_p1[dones]
                prev_p2[dones] = obs_p2[dones]

        # PPO update on active_grp using combined P1 + P2 live experiences
        kl1 = _ppo_update(policies[active_grp], optimizers[active_grp], buf1_x, buf1_h0, buf1_act, buf1_lp, buf1_rew, buf1_val, buf1_done, buf_sab, buf1_sid, p1_train_mask, train_dev, clip_eps=args.clip_eps)
        kl2 = _ppo_update(policies[active_grp], optimizers[active_grp], buf2_x, buf2_h0, buf2_act, buf2_lp, buf2_rew, buf2_val, buf2_done, buf_sab, buf2_sid, p2_train_mask, train_dev, clip_eps=args.clip_eps)

        if upd % args.snapshot_interval == 0:
            for g in (GRP_A, GRP_B, GRP_C):
                snapshots[g].append(copy.deepcopy(policies[g]).cpu().eval())

        if upd % args.log_interval == 0 or upd == 1:
            el = max(time.time() - t0, 1e-6)
            sr_a = 100.0 * np.mean(sr_hist[GRP_A]) if sr_hist[GRP_A] else 0.0
            sr_b = 100.0 * np.mean(sr_hist[GRP_B]) if sr_hist[GRP_B] else 0.0
            sr_c = 100.0 * np.mean(sr_hist[GRP_C]) if sr_hist[GRP_C] else 0.0
            g_lbl = ("A", "B", "C")[active_grp]
            print(f"[Upd {upd:5d}/{args.updates}] active={g_lbl} | {(upd - start_upd)/el:4.2f} upd/s | kl={0.5*(kl1+kl2):.4f} | SR_A={sr_a:4.1f}% SR_B={sr_b:4.1f}% SR_C={sr_c:4.1f}%")

        if upd % args.save_interval == 0 or upd == args.updates:
            for g, (gname, sk_list, n_sk, hdim) in specs.items():
                gdir = out_root / gname
                gdir.mkdir(parents=True, exist_ok=True)
                torch.save({"update": upd, "policy": policies[g].cpu().state_dict(), "optimizer": optimizers[g].state_dict()}, gdir / "latest.pt")
                if upd == args.updates:
                    cfg_exp = TrainConfig(group_name=gname, hidden_dim=hdim, blade_segments=args.blade_segments)
                    export_checkpoint(policies[g].cpu(), cfg_exp, sk_list, AUG_OBS_DIM + 3 + n_sk + goal_dim, gdir)


if __name__ == "__main__":
    main()
