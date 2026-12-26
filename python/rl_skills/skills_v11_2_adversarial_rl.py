#!/usr/bin/env python3
"""v6 Phase 1.5 Adversarial Co-Training (37 skills across Groups A, B, C; 8-seg blades; height + firmness + rest_arc_cm).

Pairs pretrained Stage-1 `skills_v6_{footwork_evasion,blade_defense,offense_execution}`
policies head-to-head inside short 1-3s Rayon-parallel micro-episodes with:
  1. 78+ Diverse Adversarial Pairings across all 37 skills (including #38 Crash_In_Jam_Evade
     and #39 Counter_Attack_Bind_Out) so no skill overfits to a single opponent archetype.
  2. Mixed Opponent Pool: 50% live adversarial partner + 30% historical snapshot ring + 20%
     multi-style scripted anchor drills (zero-windup lunge/cut, oscillating blade, retreating sniper,
     close-pocket pressure).
  3. Full v6 Biomechanical & Equipment Augmentation across 24 Rayon buckets:
       - Variable fencer heights `[1.66m, 1.94m]` (compact vs tall, tall vs compact, 1.80m, asymmetric)
       - Variable FIE blade firmness (`flexible`, `medium`, `firm`, `extra_firm`)
       - Variable idle blade resting arc (`rest_arc_cm` in `{0.0, 0.3, 0.7, 0.95}` cm on Foil/Epee)
  4. Strict Physical Behavior Gates active on BOTH sides + gentle alternating PPO fine-tuning
     (lr=1e-4, clip=0.15, rotating active learner every --alt-period updates).
  5. Exports frozen TorchScript + metadata at every `--save-interval` so early stopping is always clean.

Outputs fine-tuned checkpoints + frozen TorchScript models under `checkpoints/skills_v8_adversarial/`.

Example:
    .venv/bin/python python/rl_skills/skills_v8_adversarial_rl.py --blade-segments 8 --updates 2500 --device auto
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

from fencing_sdk.perception import BatchPerceptionDelayBuffer
from rl_skills.common import (
    AUG_OBS_DIM,
    OBS_DIM,
    WEAPON_TO_IDX,
    MultiSkillGRU,
    TrainConfig,
    compute_kinematic_features,
    export_checkpoint,
    load_state_dict_expand_obs,
    select_devices,
)
from rl_skills.skills_v11_footwork_evasion_rl import (
    GROUP_A_SKILLS,
    V6_FIRMNESS_CYCLE,
    V6_HEIGHT_PAIRS,
)
from rl_skills.skills_v11_2_blade_defense_rl import GROUP_B_SKILLS
from rl_skills.skills_v11_2_offense_execution_rl import GROUP_C_SKILLS

NUM_A = len(GROUP_A_SKILLS)  # 8
NUM_B = len(GROUP_B_SKILLS)  # 13
NUM_C = len(GROUP_C_SKILLS)  # 16

# Group identifiers
GRP_A = 0
GRP_B = 1
GRP_C = 2

# Foil/Epee idle blade resting arc (cm) pairs cycled across the 4 biomechanical buckets
V6_REST_ARC_PAIRS: tuple[tuple[float, float], ...] = (
    (0.0, 0.7),
    (0.3, 0.95),
    (0.7, 0.0),
    (0.95, 0.3),
)

# ---------------------------------------------------------------------------
# v6 Phase 1.5 Diverse Adversarial Pairing Matrix (78 matchups across all 37 skills)
# Each entry: (p1_grp, p1_local_id, p2_grp, p2_local_id, weapons, dist_lo, dist_hi, max_steps)
#
# Group A local_ids: 0:#1 Spacing, 1:#5 PullShort, 2:#11 BoxLaunch, 3:#14 Fleche,
#                    4:#15 Esquive, 5:#25 Skyhook, 6:#27 ShieldedMarch, 7:#38 CrashInJam
# Group B local_ids: 0:#2 ActiveParry, 1:#4 BladeBeat, 2:#8 OppBind, 3:#9 PointInLine,
#                    4:#16 CircularParry, 5:#17 PriseDeFer, 6:#26 YieldingParry, 7:#28 LowInvParry,
#                    8:#29 InfightPQ, 9:#30 OppCounterShield, 10:#31 LowSweepParry,
#                    11:#32 ExtCounterParry, 12:#39 CounterBindOut
# Group C local_ids: 0:#3 FeintDisengage, 1:#6 PrecisionThrust, 2:#7 AngledFlick, 3:#10 LimbStopHit,
#                    4:#12 EdgeCut, 5:#18 Coupe, 6:#19 InfightRemise, 7:#20 Derobement,
#                    8:#22 HandPick, 9:#23 UnderGuardFlick, 10:#24 SabreWhipOver,
#                    11:#33 AbsenceLure, 12:#34 AttackInPrep, 13:#35 FalseBeat,
#                    14:#36 CouleGlide, 15:#37 SabreCenterPoint
# ---------------------------------------------------------------------------
PAIRING_MATRIX: list[tuple[int, int, int, int, tuple[str, ...], float, float, int]] = [
    # === 1. Group B Defense/Parries vs Diverse Group C Offense ===
    # #2 Active_Parry_Deflect vs 6 distinct attack styles
    (GRP_B, 0,  GRP_C, 1,  ("foil", "epee", "sabre"), 1.80, 2.55, 34),  # vs #6 Precision_Thrust
    (GRP_B, 0,  GRP_C, 0,  ("foil", "epee", "sabre"), 1.75, 2.45, 34),  # vs #3 Feint_Disengage
    (GRP_B, 0,  GRP_C, 2,  ("foil", "epee"),          1.75, 2.40, 34),  # vs #7 Angled_Flick
    (GRP_B, 0,  GRP_C, 4,  ("sabre",),                1.80, 2.50, 32),  # vs #12 Edge_Cut
    (GRP_B, 0,  GRP_C, 15, ("sabre",),                1.80, 2.50, 32),  # vs #37 Sabre_Centerline_Point
    (GRP_B, 0,  GRP_C, 10, ("sabre",),                1.80, 2.40, 32),  # vs #24 Sabre_Whip_Over

    # #16 Circular_Counter_Parry vs 5 compound/evasive attacks
    (GRP_B, 4,  GRP_C, 0,  ("foil", "epee", "sabre"), 1.70, 2.40, 34),  # vs #3 Feint_Disengage
    (GRP_B, 4,  GRP_C, 5,  ("foil", "epee", "sabre"), 1.70, 2.35, 34),  # vs #18 Coupe
    (GRP_B, 4,  GRP_C, 13, ("foil", "epee", "sabre"), 1.75, 2.40, 34),  # vs #35 False_Beat
    (GRP_B, 4,  GRP_C, 2,  ("foil", "epee"),          1.70, 2.35, 34),  # vs #7 Angled_Flick
    (GRP_B, 4,  GRP_A, 3,  ("foil", "epee"),          2.10, 2.80, 30),  # vs #14 Fleche

    # #28 Low_Invitation_Parry_Riposte vs 5 opportunistic finishers
    (GRP_B, 7,  GRP_C, 1,  ("foil", "epee", "sabre"), 1.85, 2.55, 38),  # vs #6 Precision_Thrust
    (GRP_B, 7,  GRP_C, 2,  ("foil", "epee"),          1.80, 2.40, 36),  # vs #7 Angled_Flick
    (GRP_B, 7,  GRP_C, 4,  ("sabre",),                1.80, 2.50, 34),  # vs #12 Edge_Cut
    (GRP_B, 7,  GRP_C, 12, ("foil", "epee", "sabre"), 1.85, 2.50, 36),  # vs #34 Attack_In_Prep
    (GRP_B, 7,  GRP_C, 0,  ("foil", "epee"),          1.80, 2.45, 36),  # vs #3 Feint_Disengage

    # #4 Blade_Beat_Takeover vs 5 blade-evasion & counter-prep styles
    (GRP_B, 1,  GRP_C, 7,  ("foil", "epee", "sabre"), 1.75, 2.35, 32),  # vs #20 Derobement
    (GRP_B, 1,  GRP_C, 11, ("foil", "epee", "sabre"), 1.85, 2.45, 34),  # vs #33 Absence_Of_Blade
    (GRP_B, 1,  GRP_C, 13, ("foil", "epee", "sabre"), 1.75, 2.35, 32),  # vs #35 False_Beat
    (GRP_B, 1,  GRP_C, 8,  ("epee",),                 1.85, 2.45, 32),  # vs #22 Epee_Hand_Pick
    (GRP_B, 1,  GRP_C, 12, ("foil", "epee", "sabre"), 1.80, 2.45, 32),  # vs #34 Attack_In_Prep

    # #17 Prise_De_Fer_Transport vs 5 opponents
    (GRP_B, 5,  GRP_C, 7,  ("foil", "epee"),          1.70, 2.35, 42),  # vs #20 Derobement
    (GRP_B, 5,  GRP_C, 11, ("foil", "epee"),          1.80, 2.40, 42),  # vs #33 Absence_Of_Blade
    (GRP_B, 5,  GRP_C, 14, ("foil", "epee"),          1.70, 2.30, 42),  # vs #36 Coule_Glide
    (GRP_B, 5,  GRP_C, 8,  ("epee",),                 1.80, 2.40, 40),  # vs #22 Epee_Hand_Pick
    (GRP_B, 5,  GRP_B, 3,  ("foil", "epee"),          1.85, 2.45, 40),  # vs #9 Point_In_Line

    # #8 Opposition_Bind_Drive vs 4 opponents
    (GRP_B, 2,  GRP_C, 14, ("foil", "epee"),          1.70, 2.30, 40),  # vs #36 Coule_Glide
    (GRP_B, 2,  GRP_C, 7,  ("foil", "epee"),          1.70, 2.35, 40),  # vs #20 Derobement
    (GRP_B, 2,  GRP_C, 1,  ("foil", "epee"),          1.75, 2.40, 38),  # vs #6 Precision_Thrust
    (GRP_B, 2,  GRP_B, 3,  ("foil", "epee"),          1.85, 2.45, 38),  # vs #9 Point_In_Line

    # #26 Yielding_Parry_Cede vs 4 blade-taking opponents
    (GRP_B, 6,  GRP_C, 14, ("foil", "epee"),          1.70, 2.30, 38),  # vs #36 Coule_Glide
    (GRP_B, 6,  GRP_B, 2,  ("foil", "epee"),          1.70, 2.30, 38),  # vs #8 Opposition_Bind
    (GRP_B, 6,  GRP_B, 5,  ("foil", "epee"),          1.70, 2.30, 38),  # vs #17 Prise_De_Fer
    (GRP_B, 6,  GRP_B, 1,  ("foil", "epee"),          1.75, 2.35, 36),  # vs #4 Blade_Beat

    # #9 Point_In_Line_Hold vs 5 distinct threats
    (GRP_B, 3,  GRP_C, 12, ("foil", "epee", "sabre"), 1.90, 2.55, 36),  # vs #34 Attack_In_Prep
    (GRP_B, 3,  GRP_C, 11, ("foil", "epee", "sabre"), 1.90, 2.55, 36),  # vs #33 Absence_Of_Blade
    (GRP_B, 3,  GRP_B, 1,  ("foil", "epee", "sabre"), 1.90, 2.55, 36),  # vs #4 Blade_Beat
    (GRP_B, 3,  GRP_C, 13, ("foil", "epee", "sabre"), 1.85, 2.50, 36),  # vs #35 False_Beat
    (GRP_B, 3,  GRP_A, 3,  ("foil", "epee"),          2.10, 2.75, 32),  # vs #14 Fleche

    # #29 Infighting_Prime_Quinte_Parry vs 4 close-quarters threats
    (GRP_B, 8,  GRP_C, 6,  ("foil", "epee"),          1.25, 1.65, 30),  # vs #19 Infighting_Remise
    (GRP_B, 8,  GRP_C, 2,  ("foil", "epee"),          1.25, 1.65, 30),  # vs #7 Angled_Flick
    (GRP_B, 8,  GRP_C, 9,  ("foil", "epee"),          1.25, 1.65, 30),  # vs #23 Under_Guard_Flick
    (GRP_B, 8,  GRP_A, 7,  ("foil", "epee"),          1.45, 1.95, 32),  # vs #38 Crash_In_Jam

    # #30 Opposition_Counter_Hit_Shield vs 5 snipers/attackers
    (GRP_B, 9,  GRP_C, 8,  ("epee",),                 1.85, 2.45, 34),  # vs #22 Epee_Hand_Pick
    (GRP_B, 9,  GRP_C, 3,  ("epee",),                 1.85, 2.45, 34),  # vs #10 Limb_Stop_Hit
    (GRP_B, 9,  GRP_C, 12, ("foil", "epee"),          1.80, 2.45, 34),  # vs #34 Attack_In_Prep
    (GRP_B, 9,  GRP_C, 2,  ("epee", "foil"),          1.75, 2.35, 32),  # vs #7 Angled_Flick
    (GRP_B, 9,  GRP_A, 3,  ("foil", "epee"),          2.05, 2.75, 30),  # vs #14 Fleche

    # #31 Low_Line_Sweep_Parry_Riposte vs 5 low/flank/limb threats
    (GRP_B, 10, GRP_C, 9,  ("foil", "epee"),          1.70, 2.25, 34),  # vs #23 Under_Guard_Flick
    (GRP_B, 10, GRP_C, 3,  ("epee", "sabre"),         1.75, 2.35, 34),  # vs #10 Limb_Stop_Hit
    (GRP_B, 10, GRP_C, 4,  ("sabre",),                1.70, 2.30, 34),  # vs #12 Edge_Cut
    (GRP_B, 10, GRP_C, 8,  ("epee",),                 1.80, 2.40, 34),  # vs #22 Epee_Hand_Pick
    (GRP_B, 10, GRP_C, 10, ("sabre",),                1.70, 2.30, 34),  # vs #24 Sabre_Whip_Over

    # #32 Extended_Counter_Parry_Riposte vs 5 close-pocket finishers
    (GRP_B, 11, GRP_C, 1,  ("foil", "epee", "sabre"), 1.45, 1.95, 32),  # vs #6 Precision_Thrust
    (GRP_B, 11, GRP_C, 2,  ("foil", "epee"),          1.45, 1.95, 32),  # vs #7 Angled_Flick
    (GRP_B, 11, GRP_C, 4,  ("sabre",),                1.45, 1.95, 32),  # vs #12 Edge_Cut
    (GRP_B, 11, GRP_C, 6,  ("foil", "epee"),          1.35, 1.85, 32),  # vs #19 Infighting_Remise
    (GRP_B, 11, GRP_C, 5,  ("foil", "epee", "sabre"), 1.50, 2.00, 32),  # vs #18 Coupe

    # === 2. NEW v6 Skill #39 Counter_Attack_Bind_Out vs 6 diverse attackers ===
    (GRP_B, 12, GRP_C, 1,  ("foil", "epee", "sabre"), 1.85, 2.50, 34),  # vs #6 Precision_Thrust
    (GRP_B, 12, GRP_C, 0,  ("foil", "epee", "sabre"), 1.80, 2.45, 34),  # vs #3 Feint_Disengage
    (GRP_B, 12, GRP_C, 12, ("foil", "epee", "sabre"), 1.85, 2.50, 34),  # vs #34 Attack_In_Prep
    (GRP_B, 12, GRP_C, 13, ("foil", "epee", "sabre"), 1.80, 2.45, 34),  # vs #35 False_Beat
    (GRP_B, 12, GRP_A, 3,  ("foil", "epee"),          2.10, 2.75, 30),  # vs #14 Fleche
    (GRP_B, 12, GRP_C, 4,  ("sabre",),                1.85, 2.50, 32),  # vs #12 Edge_Cut

    # === 3. NEW v6 Skill #38 Crash_In_Jam_Evade vs 6 diverse incoming attacks ===
    (GRP_A, 7,  GRP_C, 1,  ("foil", "epee", "sabre"), 1.80, 2.45, 34),  # vs #6 Precision_Thrust
    (GRP_A, 7,  GRP_C, 4,  ("sabre",),                1.80, 2.45, 32),  # vs #12 Edge_Cut
    (GRP_A, 7,  GRP_B, 3,  ("foil", "epee", "sabre"), 1.85, 2.45, 34),  # vs #9 Point_In_Line (collapse inside!)
    (GRP_A, 7,  GRP_C, 12, ("foil", "epee", "sabre"), 1.80, 2.45, 34),  # vs #34 Attack_In_Prep
    (GRP_A, 7,  GRP_C, 0,  ("foil", "epee", "sabre"), 1.80, 2.40, 34),  # vs #3 Feint_Disengage
    (GRP_A, 7,  GRP_A, 3,  ("foil", "epee"),          2.05, 2.70, 32),  # vs #14 Fleche

    # === 4. Expanded Group A Adversarial Slice (Footwork/Evasion/Sabre vs diverse threats) ===
    # #1 Micro_Spacing vs live attackers
    (GRP_A, 0,  GRP_C, 1,  ("foil", "epee", "sabre"), 2.00, 2.75, 36),  # vs #6 Precision_Thrust
    (GRP_A, 0,  GRP_C, 12, ("foil", "epee", "sabre"), 2.00, 2.75, 36),  # vs #34 Attack_In_Prep
    # #5 Pull_Short_Whiff_Punish vs 4 committed attacks
    (GRP_A, 1,  GRP_C, 1,  ("foil", "epee", "sabre"), 1.95, 2.55, 34),  # vs #6 Precision_Thrust
    (GRP_A, 1,  GRP_C, 4,  ("sabre",),                1.95, 2.55, 32),  # vs #12 Edge_Cut
    (GRP_A, 1,  GRP_A, 3,  ("foil", "epee"),          2.15, 2.85, 32),  # vs #14 Fleche
    (GRP_A, 1,  GRP_C, 15, ("sabre",),                1.95, 2.55, 32),  # vs #37 Sabre_Centerline_Point
    # #15 Esquive_Counter_Void vs 4 high-line attacks
    (GRP_A, 4,  GRP_C, 1,  ("foil", "epee", "sabre"), 1.85, 2.40, 32),  # vs #6 Precision_Thrust
    (GRP_A, 4,  GRP_C, 4,  ("sabre",),                1.85, 2.45, 32),  # vs #12 Edge_Cut
    (GRP_A, 4,  GRP_C, 2,  ("foil", "epee"),          1.80, 2.40, 32),  # vs #7 Angled_Flick
    (GRP_A, 4,  GRP_C, 10, ("sabre",),                1.85, 2.45, 32),  # vs #24 Sabre_Whip_Over
    # #14 Fleche vs #2 Active_Parry & #10 Limb_Stop_Hit
    (GRP_A, 3,  GRP_B, 0,  ("foil", "epee"),          2.15, 2.85, 30),  # vs #2 Active_Parry
    (GRP_A, 3,  GRP_C, 3,  ("epee",),                 2.15, 2.85, 30),  # vs #10 Limb_Stop_Hit
    # #11 Box_Explosive_Launch vs mirror & #2 Active_Parry & #25 Skyhook
    (GRP_A, 2,  GRP_A, 2,  ("sabre", "foil"),         3.80, 4.10, 18),  # mirror
    (GRP_A, 2,  GRP_B, 0,  ("sabre", "foil"),         3.80, 4.10, 20),  # vs #2 Active_Parry
    # #27 Sabre_Shielded_March vs #25 Skyhook, #39 CounterBindOut, #10 Limb_Stop_Hit, #32 ExtCounterParry
    (GRP_A, 6,  GRP_A, 5,  ("sabre",),                2.00, 2.75, 34),  # vs #25 Skyhook
    (GRP_A, 6,  GRP_B, 12, ("sabre",),                1.95, 2.65, 34),  # vs #39 Counter_Attack_Bind_Out
    (GRP_A, 6,  GRP_C, 3,  ("sabre",),                1.95, 2.65, 34),  # vs #10 Limb_Stop_Hit
    (GRP_A, 6,  GRP_B, 11, ("sabre",),                1.85, 2.50, 34),  # vs #32 Extended_Counter_Parry
    # #25 Sabre_Skyhook vs #12 Edge_Cut & #37 Sabre_Centerline_Point
    (GRP_A, 5,  GRP_C, 4,  ("sabre",),                1.95, 2.60, 32),  # vs #12 Edge_Cut
    (GRP_A, 5,  GRP_C, 15, ("sabre",),                1.95, 2.60, 32),  # vs #37 Sabre_Centerline_Point
    # v8 Infighting, Balestra, Reprise, Stutter-Step & Counter-Time pairings (all 9 new skills #40-#48)
    (GRP_A, 8,  GRP_B, 14, ("epee", "foil", "sabre"), 2.35, 3.15, 44),  # Balestra_Burst vs Counter_Time_Parry
    (GRP_A, 8,  GRP_B, 15, ("epee", "foil"),          2.35, 3.15, 44),  # Balestra_Burst vs Southpaw_Angled_Line
    (GRP_A, 8,  GRP_A, 1,  ("epee", "foil", "sabre"), 2.35, 3.15, 44),  # Balestra_Burst vs Pull_Short
    (GRP_A, 9,  GRP_A, 2,  ("sabre", "foil"),         2.30, 3.05, 44),  # Stutter_Step_Gather vs Box_Explosive
    (GRP_A, 9,  GRP_B, 14, ("sabre", "foil"),         2.25, 3.00, 44),  # Stutter_Step_Gather vs Counter_Time
    (GRP_A, 10, GRP_C, 1,  ("foil", "epee"),          1.55, 2.25, 40),  # Deep_Crouch_Duck_Void vs Precision_Thrust
    (GRP_A, 10, GRP_C, 2,  ("foil", "epee"),          1.55, 2.25, 40),  # Deep_Crouch_Duck_Void vs Angled_Flick
    (GRP_C, 16, GRP_B, 13, ("foil", "epee"),          1.05, 1.55, 38),  # Overhead_Prime_Quinte vs Sword_Arm_Blade_Trap
    (GRP_C, 16, GRP_B, 8,  ("foil", "epee"),          1.05, 1.55, 38),  # Overhead_Prime_Quinte vs Infight_Prime_Quinte_Parry
    (GRP_C, 17, GRP_B, 13, ("foil", "epee"),          1.05, 1.60, 38),  # Low_Septime_Duck_Infight vs Sword_Arm_Blade_Trap
    (GRP_C, 17, GRP_C, 1,  ("foil", "epee"),          1.10, 1.65, 38),  # Low_Septime_Duck_Infight vs Precision_Thrust
    (GRP_C, 18, GRP_A, 1,  ("epee", "foil", "sabre"), 2.25, 3.00, 46),  # Forward_Reprise_Chain vs Pull_Short
    (GRP_C, 18, GRP_B, 0,  ("epee", "foil", "sabre"), 2.15, 2.90, 46),  # Forward_Reprise_Chain vs Active_Parry
    (GRP_B, 13, GRP_C, 6,  ("foil", "epee"),          1.05, 1.50, 38),  # Sword_Arm_Blade_Trap vs Infighting_Close_Remise
    (GRP_B, 14, GRP_C, 12, ("epee", "foil", "sabre"), 1.90, 2.55, 42),  # Counter_Time_Parry vs Attack_In_Prep
    (GRP_B, 15, GRP_C, 18, ("epee", "foil"),          2.00, 2.75, 46),  # Southpaw_Angled_Line vs Forward_Reprise
    # === v10 Lateral Leap Micro-Skills (#49, #50, #51) ===
    (GRP_A, 11, GRP_C, 1,  ("epee", "foil", "sabre"), 1.75, 2.40, 40),  # Bond_En_Arriere_Leap vs Precision_Thrust
    (GRP_A, 11, GRP_C, 4,  ("sabre",),                1.75, 2.40, 38),  # Bond_En_Arriere_Leap vs Edge_Cut
    (GRP_A, 11, GRP_A, 3,  ("epee", "foil"),          2.00, 2.65, 38),  # Bond_En_Arriere_Leap vs Fleche
    (GRP_A, 12, GRP_B, 0,  ("epee", "foil", "sabre"), 2.50, 3.35, 44),  # Forward_Momentum_Leap vs Active_Parry
    (GRP_A, 12, GRP_A, 1,  ("epee", "foil", "sabre"), 2.55, 3.40, 44),  # Forward_Momentum_Leap vs Pull_Short
    (GRP_A, 13, GRP_C, 12, ("epee", "foil", "sabre"), 2.05, 2.85, 46),  # Leap_Tempo_Break vs Attack_In_Prep
    (GRP_A, 13, GRP_B, 14, ("epee", "foil", "sabre"), 2.10, 2.90, 46),  # Leap_Tempo_Break vs Counter_Time_Parry
    # === v11 Perceptual-Deception & Tactile Rangefinder Micro-Skills (#52..#55) ===
    (GRP_A, 14, GRP_B, 0,  ("epee", "foil", "sabre"), 2.05, 2.85, 44),  # #52 Stance_Height_Loom_Feint vs Active_Parry
    (GRP_A, 14, GRP_B, 16, ("epee", "foil", "sabre"), 2.05, 2.85, 44),  # #52 Stance_Height_Loom_Feint vs #53 Blade_Search
    (GRP_B, 16, GRP_C, 19, ("epee", "foil", "sabre"), 2.05, 2.90, 44),  # #53 Blade_Search_Rangefinder vs #54 High_Line_Absence
    (GRP_B, 16, GRP_C, 11, ("epee", "foil", "sabre"), 2.05, 2.90, 44),  # #53 Blade_Search_Rangefinder vs #33 Absence_Of_Blade
    (GRP_C, 19, GRP_B, 1,  ("foil", "epee", "sabre"), 2.10, 2.85, 40),  # #54 High_Line_Absence_Conceal vs Blade_Beat
    (GRP_C, 19, GRP_B, 0,  ("foil", "epee", "sabre"), 2.05, 2.80, 40),  # #54 High_Line_Absence_Conceal vs Active_Parry
    (GRP_C, 20, GRP_B, 0,  ("sabre", "foil"),         2.20, 3.00, 44),  # #55 Hand_Pullback_Tempo_March vs Active_Parry
    (GRP_C, 20, GRP_A, 1,  ("sabre", "foil"),         2.20, 3.00, 44),  # #55 Hand_Pullback_Tempo_March vs Pull_Short
    # === v11.1 Classical Italian Micro-Skills (#56 Filo, #57 Molinello, #58 Tempo Arresto) ===
    (GRP_C, 21, GRP_B, 17, ("foil", "epee", "sabre"), 1.90, 2.55, 40),  # #56 Filo_Opposition vs #58 Tempo_Arresto
    (GRP_C, 21, GRP_B, 0,  ("foil", "epee", "sabre"), 1.90, 2.55, 40),  # #56 Filo_Opposition vs Active_Parry
    (GRP_C, 22, GRP_B, 0,  ("sabre",),                1.85, 2.55, 36),  # #57 Molinello vs Active_Parry
    (GRP_C, 22, GRP_A, 1,  ("sabre",),                1.90, 2.55, 36),  # #57 Molinello vs Pull_Short
    (GRP_B, 17, GRP_C, 1,  ("epee", "foil", "sabre"), 1.95, 2.70, 40),  # #58 Tempo_Arresto vs Precision_Thrust
    (GRP_B, 17, GRP_C, 20, ("foil", "sabre"),         2.05, 2.80, 42),  # #58 Tempo_Arresto vs #55 Hand_Pullback
    # === v11.2 Patient Open-Line Snipe (#59) vs Advancing Beat-Clear Entry (#60) ===
    (GRP_B, 18, GRP_C, 23, ("epee", "foil"),          2.20, 2.95, 44),  # #60 Advancing_Beat_Clear vs #59 Patient_Open_Line_Snipe
    (GRP_B, 18, GRP_B, 3,  ("epee", "foil", "sabre"), 2.15, 2.90, 42),  # #60 Advancing_Beat_Clear vs #9 Point_In_Line
    (GRP_B, 18, GRP_C, 8,  ("epee",),                 2.10, 2.80, 42),  # #60 Advancing_Beat_Clear vs #22 Epee_Hand_Pick
    (GRP_B, 18, GRP_B, 17, ("epee", "foil", "sabre"), 2.05, 2.75, 42),  # #60 Advancing_Beat_Clear vs #58 Tempo_Arresto
    (GRP_C, 23, GRP_A, 3,  ("epee", "foil"),          2.25, 3.00, 44),  # #59 Patient_Open_Line_Snipe vs #14 Fleche
    (GRP_C, 23, GRP_A, 7,  ("epee", "foil"),          2.10, 2.85, 44),  # #59 Patient_Open_Line_Snipe vs #38 Crash_In_Jam
    (GRP_C, 23, GRP_A, 12, ("epee", "foil"),          2.25, 3.00, 44),  # #59 Patient_Open_Line_Snipe vs #51 Forward_Momentum_Leap
    (GRP_C, 23, GRP_C, 16, ("epee", "foil"),          1.95, 2.65, 42),  # #59 Patient_Open_Line_Snipe vs #46 Overhead_PQ_Infight
]


def _sample_goal_for(grp: int, sid: int, rng: np.random.Generator) -> np.ndarray:
    """Samples a valid 6-dim goal vector matching Stage-1 v6 training distributions."""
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
        elif sid == 7:  # #38 Crash_In_Jam_Evade
            g[0], g[1] = float(rng.choice([-1.0, 1.0])), rng.uniform(1.20, 1.48)
        elif sid == 11:  # #49 Bond_En_Arriere_Leap
            g[0], g[1] = rng.uniform(2.05, 2.65), rng.uniform(0.3, 1.0)
        elif sid == 12:  # #50 Forward_Momentum_Leap
            g[0], g[1] = rng.uniform(-0.15, 0.22), rng.uniform(0.6, 1.0)
        elif sid == 13:  # #51 Leap_Tempo_Break
            g[0], g[1] = float(rng.choice([-1.0, 1.0])), rng.uniform(0.4, 1.0)
        elif sid == 14:  # #52 Stance_Height_Loom_Feint
            g[0], g[1] = float(rng.choice([-1.0, 1.0])), rng.uniform(-0.18, 0.22)
    elif grp == GRP_B:
        g[0] = float(rng.choice([-1.0, 1.0]))
        g[1] = rng.uniform(0.5, 1.0) if sid == 12 else rng.uniform(-0.25, 0.85)
        g[2] = rng.uniform(0.4, 1.0)
    else:  # GRP_C
        g[0] = rng.uniform(-0.25, 0.25)
        g[1] = rng.uniform(-0.20, 0.20)
        g[2] = rng.uniform(0.15, 0.85)
    return g


class SideTracker:
    """Per-side physical behavior gate trackers (mirrors v6 Stage-1 gates)."""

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
        self.ep_bound_out = np.zeros(n, dtype=bool)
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
        self.ep_leaped_back = np.zeros(n, dtype=bool)
        self.ep_leaped_fwd = np.zeros(n, dtype=bool)
        self.ep_leaped_tempo = np.zeros(n, dtype=bool)
        self.ep_evaded = np.zeros(n, dtype=bool)
        self.ep_march_ticks = np.zeros(n, dtype=np.int64)
        self.ep_jammed = np.zeros(n, dtype=bool)
        self.ep_dist_err_sum = np.zeros(n, dtype=np.float32)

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
        self.ep_bound_out[mask] = False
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
        self.ep_leaped_back[mask] = False
        self.ep_leaped_fwd[mask] = False
        self.ep_leaped_tempo[mask] = False
        self.ep_evaded[mask] = False
        self.ep_march_ticks[mask] = 0
        self.ep_jammed[mask] = False
        self.ep_dist_err_sum[mask] = 0.0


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
    goals: np.ndarray,
    tr: SideTracker,
    slot_max: np.ndarray | None = None,
    prev_stamina: np.ndarray | None = None,
    fleche_discipline: bool = False,
    prev_act: np.ndarray | None = None,
    fluid_precision: bool = False,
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
    my_fw = np.round(obs[:, 5] * 7.0).astype(np.int64)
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
    if fleche_discipline:
        is_fleche_skill = (slot_grp == GRP_A) & (slot_sid == 3)
        if prev_stamina is not None:
            stam_burn = np.maximum(0.0, prev_stamina - my_stamina)
            rew -= np.where(~is_fleche_skill, 0.30 * stam_burn, 0.0)
        fw_cmd = np.round(act[:, 0]).astype(np.int64)
        rew -= np.where((~is_fleche_skill) & (fw_cmd == 5), 0.05, 0.0)
        # v12.3: Immediate dense cue for getting blade taken mid-flèche (reinforces Footwork v2's -38% recovery penalty, applies to #14 Fleche too)
        rew -= np.where((my_fw == 5) & (my_bl > 0.25), 0.05, 0.0)
    if fluid_precision:
        # v14.2: Smoothness (jerk/chatter) discipline on calm frames + hand-first lunge & clean-touch precision
        if prev_act is not None:
            has_prev = step_count > 1
            calm = has_prev & (my_fw != 3) & (my_fw != 4) & (blade_gap > 0.14) & (my_bl < 0.15) & (opp_bl < 0.15)
            dw = np.hypot(act[:, 3] - prev_act[:, 3], act[:, 4] - prev_act[:, 4])
            rew -= np.where(calm, 0.004 * np.maximum(0.0, dw - 0.18), 0.0)
            fw_now = np.round(act[:, 0]).astype(np.int64)
            fw_prev = np.round(prev_act[:, 0]).astype(np.int64)
            fw_chatter = ((fw_now == 1) & (fw_prev == 2)) | ((fw_now == 2) & (fw_prev == 1))
            rew -= np.where(calm & (dist > 2.2) & fw_chatter, 0.004, 0.0)
            lunge_start = has_prev & (fw_now == 3) & (fw_prev != 3)
            rew += np.where(lunge_start & (my_arm > 0.55) & (my_tip[:, 0] > 0.45), 0.03, 0.0)
        rew += np.where(scored & (~got_hit), 0.10, 0.0)
        rew -= np.where(is_foil & sim_done & (~scored) & (~got_hit) & (~timeout), 0.10, 0.0)
        rew -= np.where((slot_weapon == 0) & scored & got_hit, 0.12, 0.0)

    # --- Group A gates ---
    ma = slot_grp == GRP_A
    if np.any(ma):
        tr.ep_evaded[ma] |= (
            (opp_fw[ma] == 6)
            | (((opp_fw[ma] == 4) | (obs[ma, 12] > 0.65)) & (my_vx[ma] < -0.35))
        ) & (~got_hit[ma])
        tr.ep_ducked[ma] |= (my_stance[ma] > 0.75)
        tr.ep_march_ticks[ma] += ((my_vx[ma] > 0.35) & (row[ma] > 0.5) & (my_arm[ma] > 0.25)).astype(np.int64)
        for sid in range(NUM_A):
            m = ma & (slot_sid == sid)
            if not np.any(m):
                continue
            if sid == 0:  # #1 Micro_Spacing_Footwork
                err = np.abs(dist[m] - goals[m, 0])
                tr.ep_dist_err_sum[m] += err
                rew[m] += 0.06 * np.exp(-((err / 0.28) ** 2)) - np.where(got_hit[m], 0.65, 0.0)
                mean_err = tr.ep_dist_err_sum[m] / np.maximum(step_count[m], 1)
                ok = timeout[m] & (mean_err < 0.32) & (~got_hit[m])
                rew[m] += np.where(ok, 0.75, 0.0)
                success[m] = ok
            elif sid == 1:  # #5 Pull_Short
                ok = scored[m] & (~got_hit[m]) & tr.ep_evaded[m]
                rew[m] += np.where(ok, 1.25, np.where(scored[m] & (~got_hit[m]), -0.10, 0.0)) - np.where(got_hit[m], 0.55, 0.0)
                success[m] = ok
            elif sid == 4:  # #15 Esquive
                ok = scored[m] & (~got_hit[m]) & tr.ep_ducked[m]
                rew[m] += np.where(ok, 1.25, np.where(scored[m] & (~got_hit[m]), -0.10, 0.0)) - np.where(got_hit[m], 0.55, 0.0)
                success[m] = ok
            elif sid == 6:  # #27 Sabre_Shielded_March
                rew[m] += np.where((my_vx[m] > 0.35) & (row[m] > 0.5), 0.03, -0.01)
                ok = (scored[m] & (~got_hit[m]) & (tr.ep_march_ticks[m] >= 3)) | (timeout[m] & (~got_hit[m]) & (tr.ep_march_ticks[m] >= 10))
                rew[m] += np.where(scored[m] & (~got_hit[m]) & (tr.ep_march_ticks[m] >= 3), 1.25, 0.0) - np.where(got_hit[m], 0.70, 0.0)
                success[m] = ok
            elif sid == 7:  # #38 Crash_In_Jam_Evade
                in_jam = (dist[m] < goals[m, 1]) & (cac[m] < 0.45) & (~got_hit[m])
                first_j = in_jam & (~tr.ep_jammed[m])
                tr.ep_jammed[m] |= in_jam
                rew[m] += np.where(first_j, 0.35, 0.0)
                rew[m] -= np.where(cac[m] > 0.45, 0.35, 0.0)
            elif sid == 11:  # #49 Bond_En_Arriere_Leap
                lb = (my_fw[m] == 8) & (my_vx[m] < -0.5)
                tr.ep_leaped_back[m] |= lb
                rew[m] -= np.where(tr.ep_leaped_back[m] & (my_fw[m] == 3), 0.06, 0.0)
                ok = (scored[m] & (~got_hit[m]) & tr.ep_leaped_back[m]) | (timeout[m] & (~got_hit[m]) & tr.ep_leaped_back[m] & (dist[m] >= 2.0))
                rew[m] += np.where(scored[m] & (~got_hit[m]) & tr.ep_leaped_back[m], 1.35, np.where(ok, 0.65, 0.0)) - np.where(got_hit[m], 0.60, 0.0)
                success[m] = ok
            elif sid == 12:  # #50 Forward_Momentum_Leap
                lf = (my_fw[m] == 8) & (my_vx[m] > 0.5)
                tr.ep_leaped_fwd[m] |= lf
                rew[m] -= np.where(tr.ep_leaped_fwd[m] & (my_fw[m] == 3), 0.06, 0.0)
                ok = scored[m] & (~got_hit[m]) & tr.ep_leaped_fwd[m]
                rew[m] += np.where(ok, 1.35, np.where(scored[m] & (~got_hit[m]), 0.10, 0.0)) - np.where(got_hit[m], 0.55, 0.0)
                success[m] = ok
            elif sid == 13:  # #51 Leap_Tempo_Break
                wf = goals[m, 0] > 0.0
                lt = (my_fw[m] == 8) & np.where(wf, my_vx[m] > 0.5, my_vx[m] < -0.5)
                tr.ep_leaped_tempo[m] |= lt
                rew[m] -= np.where(tr.ep_leaped_tempo[m] & (my_fw[m] == 3), 0.06, 0.0)
                ok = scored[m] & (~got_hit[m]) & tr.ep_leaped_tempo[m]
                rew[m] += np.where(ok, 1.35, np.where(scored[m] & (~got_hit[m]), 0.10, 0.0)) - np.where(got_hit[m], 0.55, 0.0)
                success[m] = ok
                ok = (scored[m] & (~got_hit[m]) & tr.ep_jammed[m]) | (timeout[m] & tr.ep_jammed[m] & (~got_hit[m]) & (dist[m] < 1.55))
                rew[m] += np.where(scored[m] & (~got_hit[m]) & tr.ep_jammed[m], 1.35, np.where(scored[m] & (~got_hit[m]), -0.15, 0.0)) - np.where(got_hit[m], 0.65, 0.0)
                success[m] = ok
            else:  # #11 Box_Launch, #14 Fleche, #25 Skyhook
                ok = scored[m] & (~got_hit[m])
                spd = 0.25 * speed_frac[m] if sid == 3 else 0.0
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
        tr.ep_bound_out[mb] |= (my_arm[mb] > 0.60) & ((opp_bl[mb] > 0.08) | (blade_gap[mb] < 0.24))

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
            elif sid == 12:  # #39 Counter_Attack_Bind_Out
                gate = tr.ep_bound_out[m]
                rew[m] += np.where(scored[m] & (~got_hit[m]) & gate, 1.45, np.where(scored[m] & (~got_hit[m]), 0.25, 0.0)) - np.where(got_hit[m], 0.75, 0.0)
                success[m] = scored[m] & (~got_hit[m]) & gate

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
    slot_ids: np.ndarray,
) -> np.ndarray:
    """20% anchor opponent cycling 4 distinct scripted drill styles so skills never overfit 1 anchor."""
    N = len(obs_opp)
    act = np.zeros((N, 6), dtype=np.float32)
    dist = obs_opp[:, 0] * 7.0
    style = slot_ids % 4
    sw = (step_count // 4) % 2 == 0

    # Style 0: Oscillating blade-pressure attacker
    m0 = style == 0
    if np.any(m0):
        act[m0, 0] = np.where(dist[m0] < 2.25, 3.0, 1.0)
        act[m0, 1] = np.where(step_count[m0] >= 2, 1.0, 0.0)
        act[m0, 2] = np.where(sw[m0], 0.0, np.where(is_sabre[m0], 7.0, 1.0))
        act[m0, 3] = np.where(is_sabre[m0], -0.65, np.where(sw[m0], 0.12, -0.15))
        act[m0, 4] = np.where(sw[m0], 0.08, -0.22)
        act[m0, 5] = 1.0

    # Style 1: Zero-windup explosive straight lunge / fast Sabre cut
    m1 = style == 1
    if np.any(m1):
        alt_line = ((slot_ids[m1] // 4) % 2) == 0
        act[m1, 0] = np.where(dist[m1] < 2.55, 3.0, 1.0)
        act[m1, 1] = 1.0
        act[m1, 2] = np.where(is_sabre[m1], np.where(alt_line, 1.0, 7.0), np.where(alt_line, 0.0, 1.0))
        act[m1, 3] = np.where(is_sabre[m1], np.where(step_count[m1] >= 1, -0.85, 0.35), 0.0)
        act[m1, 4] = 0.0
        act[m1, 5] = 2.0

    # Style 2: Retreating counter-sniper / parry-baiter
    m2 = style == 2
    if np.any(m2):
        snipe = (dist[m2] < 2.30) & ((step_count[m2] % 4) < 2)
        act[m2, 0] = np.where(dist[m2] < 2.05, 2.0, 0.0)
        act[m2, 1] = np.where(snipe, 1.0, 0.0)
        act[m2, 2] = np.where(sw[m2], 1.0, np.where(is_sabre[m2], 0.0, 3.0))
        act[m2, 3] = np.where(is_sabre[m2] & snipe, -0.60, np.where(snipe, 0.05, -0.10))
        act[m2, 4] = np.where(sw[m2], -0.18, 0.14)
        act[m2, 5] = 1.0

    # Style 3: Close-pocket high/low pressure pusher
    m3 = style == 3
    if np.any(m3):
        act[m3, 0] = np.where(dist[m3] > 1.45, 1.0, 0.0)
        act[m3, 1] = 1.0
        act[m3, 2] = np.where(sw[m3], 4.0, np.where(is_sabre[m3], 7.0, 2.0))
        act[m3, 3] = np.where(is_sabre[m3], -0.72, np.where(sw[m3], 0.22, -0.25))
        act[m3, 4] = np.where(sw[m3], 0.16, -0.16)
        act[m3, 5] = 1.0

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
    buf_priv: np.ndarray,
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
    priv_t = torch.from_numpy(buf_priv[: n_chunks * chunk_len, idxs]).reshape(n_chunks, chunk_len, B, -1).permute(1, 0, 2, 3).reshape(chunk_len, n_chunks * B, -1).to(train_dev)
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
                x_t[:, mb_i], h0_t[:, mb_i], act_t[:, mb_i], sab_t[:, mb_i], sid_t[:, mb_i], x_priv_seq=priv_t[:, mb_i]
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
    parser = argparse.ArgumentParser(description="v6 Phase 1.5 Adversarial Co-Training (37 skills, height + firmness + rest_arc_cm).")
    parser.add_argument("--num-envs", type=int, default=480)
    parser.add_argument("--blade-segments", type=int, default=8)
    parser.add_argument("--updates", type=int, default=2500)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--alt-period", type=int, default=50, help="Updates per active group before rotating")
    parser.add_argument("--snapshot-interval", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--clip-eps", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=10152)
    parser.add_argument("--visual-delay", type=int, default=2)
    parser.add_argument("--tactile-delay", type=int, default=1)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--log-interval", type=int, default=25)
    parser.add_argument("--save-interval", type=int, default=200)
    parser.add_argument("--stage1-dir", type=str, default=str(REPO_ROOT / "checkpoints"))
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "checkpoints" / "skills_v11_2_adversarial"))
    parser.add_argument("--resume", action="store_true", help="Resume Phase 1.5 from --resume-from (or --out-dir)/*/latest.pt")
    parser.add_argument("--resume-from", type=str, default="", help="Optional source checkpoint dir when --resume is set")
    parser.add_argument("--fleche-discipline", action="store_true", help="v12.1: persistent_stamina + high_fleche_cost=True + stamina-burn & non-fleche FLECHE tax")
    parser.add_argument("--no-fleche", action="store_true", help="Completely disable FootworkCmd::Fleche in all weapons (fleche_enabled=False)")
    parser.add_argument("--en-garde-v2", action="store_true", help="Enable coach-refined en_garde_v2_enabled posture across all 3 weapons")
    parser.add_argument("--offhand-v2", action="store_true", help="Enable relaxed modern offhand_v2_enabled posture across all 3 weapons")
    parser.add_argument("--v14_2", action="store_true", help="v14.2 Fluidity & Precision: enables --fleche-discipline --no-fleche --en-garde-v2 --offhand-v2 + smoothness & hand-first precision shaping")
    parser.add_argument("--allow-fresh", action="store_true", help="Allow starting without Stage 1 checkpoints (smoke tests)")
    args = parser.parse_args()
    if getattr(args, "v14_2", False):
        args.fleche_discipline = True
        args.no_fleche = True
        args.en_garde_v2 = True
        args.offhand_v2 = True

    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    rollout_dev, train_dev = select_devices(args.device)
    goal_dim = 6
    dt = 4 / 60.0

    specs = {
        GRP_A: ("skills_v11_2_footwork_evasion", GROUP_A_SKILLS, NUM_A, 192),
        GRP_B: ("skills_v11_2_blade_defense", GROUP_B_SKILLS, NUM_B, 256),
        GRP_C: ("skills_v11_2_offense_execution", GROUP_C_SKILLS, NUM_C, 256),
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
        pol = MultiSkillGRU(in_dim, n_sk, hidden_dim=hdim, num_fw=7, asymmetric_critic=True)
        ckpt_file = stage1_root / gname / "latest.pt"
        if not ckpt_file.exists() and grp == GRP_A:
            ckpt_file = stage1_root / "skills_v11_footwork_evasion" / "latest.pt"
        if ckpt_file.exists():
            ck = torch.load(ckpt_file, map_location="cpu", weights_only=False)
            exp = load_state_dict_expand_obs(pol, ck["policy"])
            tag = " [expanded obs_dim]" if exp else ""
            print(f"Loaded Stage 1 {gname} from {ckpt_file} (upd={ck.get('update', '?')}){tag}")
        elif not args.allow_fresh and not args.resume and not args.resume_from:
            raise FileNotFoundError(f"Missing Stage 1 checkpoint: {ckpt_file} (pass --allow-fresh for smoke testing)")
        else:
            print(f"[init] Initialized {gname} (h={hdim}, skills={n_sk})")
        # Always anchor historical snapshot ring with initial weights
        snapshots[grp].append(copy.deepcopy(pol).cpu().eval())
        opt = torch.optim.Adam(pol.parameters(), lr=args.lr, eps=1e-5)
        if args.resume:
            res_file = resume_root / gname / "latest.pt"
            if not res_file.exists():
                raise FileNotFoundError(f"--resume requested but missing {res_file}")
            rck = torch.load(res_file, map_location="cpu", weights_only=False)
            exp = load_state_dict_expand_obs(pol, rck["policy"])
            if "optimizer" in rck and not exp:
                opt.load_state_dict(rck["optimizer"])
                for st in opt.state.values():
                    for k, v in st.items():
                        if isinstance(v, torch.Tensor):
                            st[k] = v.to(train_dev)
            start_upd = max(start_upd, int(rck.get("update", 0)))
            snapshots[grp].append(copy.deepcopy(pol).cpu().eval())
            tag = " [expanded obs_dim, fresh Adam]" if exp else ""
            print(f"Resumed Phase 1.5 {gname} from {res_file} (upd={rck.get('update', '?')}){tag}")
        elif args.resume_from:
            res_file = resume_root / gname / "latest.pt"
            if not res_file.exists():
                raise FileNotFoundError(f"--resume-from requested but missing {res_file}")
            rck = torch.load(res_file, map_location="cpu", weights_only=False)
            exp = load_state_dict_expand_obs(pol, rck["policy"])
            snapshots[grp].clear()
            snapshots[grp].append(copy.deepcopy(pol).cpu().eval())
            tag = " [expanded obs_dim]" if exp else ""
            print(f"Warm-started Phase 1.5 {gname} from {res_file} (prior upd={rck.get('update', '?')} -> upd=0){tag}")
        policies[grp] = pol
        optimizers[grp] = opt

    # Expand 24 buckets: 3 weapons x 2 opp handedness x 4 (height, firmness, rest_arc_cm) configs
    weapon_pairs: dict[str, list[tuple]] = {"foil": [], "epee": [], "sabre": []}
    for row in PAIRING_MATRIX:
        for w in row[4]:
            weapon_pairs[w].append(row)

    bucket_specs: list[tuple[str, bool, float, float, str, str, float, float]] = []
    for w in ("foil", "epee", "sabre"):
        for opp_lh in (False, True):
            for h_i, (h1, h2) in enumerate(V6_HEIGHT_PAIRS):
                if opp_lh and h_i == 3:
                    h1, h2 = h2, h1
                f1 = V6_FIRMNESS_CYCLE[h_i % 4]
                f2 = V6_FIRMNESS_CYCLE[(h_i + 1) % 4]
                if w == "sabre":
                    a1, a2 = 0.0, 0.0
                else:
                    a1, a2 = V6_REST_ARC_PAIRS[h_i % 4]
                    if opp_lh:
                        a1, a2 = a2, a1
                bucket_specs.append((w, opp_lh, h1, h2, f1, f2, a1, a2))

    weights = np.array([len(weapon_pairs[b[0]]) for b in bucket_specs], dtype=np.float64)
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

    # Track per-weapon pairing cursor across buckets so ALL pairings are evenly distributed
    # across heights, handedness, firmness, and rest_arc_cm!
    weapon_cursor = {"foil": 0, "epee": 0, "sabre": 0}
    offset = 0
    for b_idx, ((w, opp_lh, h1, h2, f1, f2, a1, a2), n_slots) in enumerate(zip(bucket_specs, counts)):
        n_slots = int(n_slots)
        env = sim_py.ParallelFencingEnv(
            num_envs=n_slots,
            weapon=w,
            seed=args.seed + b_idx * 1009,
            score_limit=15,
            bout_duration_secs=180.0,
            auto_reset=True,
            record_replays=False,
            blade_segments=args.blade_segments,
            p1_left_handed=False,
            p2_left_handed=opp_lh,
            p1_firmness=f1,
            p2_firmness=f2,
            p1_rest_arc_cm=a1,
            p2_rest_arc_cm=a2,
            p1_height_m=h1,
            p2_height_m=h2,
            persistent_stamina=bool(getattr(args, "fleche_discipline", False)),
            high_fleche_cost=bool(getattr(args, "fleche_discipline", False)),
            footwork_v2_enabled=bool(getattr(args, "fleche_discipline", False)),
            fleche_enabled=not bool(getattr(args, "no_fleche", False)),
            en_garde_v2_enabled=bool(getattr(args, "en_garde_v2", False)),
            offhand_v2_enabled=bool(getattr(args, "offhand_v2", False)),
        )
        buckets.append((offset, offset + n_slots, w, env))
        plist = weapon_pairs[w]
        for k in range(n_slots):
            idx = offset + k
            p_i = weapon_cursor[w] % len(plist)
            weapon_cursor[w] += 1
            g1, s1, g2, s2, _ws, lo, hi, msteps = plist[p_i]
            slot_weapon[idx] = WEAPON_TO_IDX[w]
            p1_grp[idx], p1_sid[idx] = g1, s1
            p2_grp[idx], p2_sid[idx] = g2, s2
            slot_lo[idx], slot_hi[idx], slot_max[idx] = lo, hi, msteps
            r = (idx % 10)
            slot_opp_mode[idx] = 0 if r < 5 else (1 if r < 8 else 2)
        offset += n_slots

    weapon_oh = np.eye(3, dtype=np.float32)[slot_weapon]
    is_sabre = slot_weapon == 2
    obs_p1 = np.zeros((N, OBS_DIM), dtype=np.float32)
    obs_p2 = np.zeros((N, OBS_DIM), dtype=np.float32)
    prev_p1 = np.zeros((N, OBS_DIM), dtype=np.float32)
    prev_p2 = np.zeros((N, OBS_DIM), dtype=np.float32)
    prev_raw_p1 = np.zeros((N, OBS_DIM), dtype=np.float32)
    prev_raw_p2 = np.zeros((N, OBS_DIM), dtype=np.float32)
    perc_p1 = BatchPerceptionDelayBuffer(N, OBS_DIM, args.visual_delay, args.tactile_delay, perspective_2d=True, seed=args.seed + 11)
    perc_p2 = BatchPerceptionDelayBuffer(N, OBS_DIM, args.visual_delay, args.tactile_delay, perspective_2d=True, seed=args.seed + 22)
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
    p1_perc = perc_p1.reset_all(obs_p1)
    p2_perc = perc_p2.reset_all(obs_p2)
    prev_p1[:] = p1_perc
    prev_p2[:] = p2_perc
    prev_raw_p1[:] = obs_p1
    prev_raw_p2[:] = obs_p2
    prev_act1 = np.zeros((N, 6), dtype=np.float32)
    prev_act2 = np.zeros((N, 6), dtype=np.float32)

    h1 = {g: torch.zeros(1, N, specs[g][3]) for g in (GRP_A, GRP_B, GRP_C)}
    h2 = {g: torch.zeros(1, N, specs[g][3]) for g in (GRP_A, GRP_B, GRP_C)}

    T = args.rollout_steps
    sr_hist = {GRP_A: deque(maxlen=500), GRP_B: deque(maxlen=500), GRP_C: deque(maxlen=500)}
    rotation = [GRP_B, GRP_C, GRP_B, GRP_C, GRP_A]  # 40% B, 40% C, 20% A
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    print(
        f"v6 Phase 1.5 Adversarial Co-Training | pairings={len(PAIRING_MATRIX)} buckets={len(buckets)} "
        f"envs={N} segs={args.blade_segments} updates={start_upd+1}..{args.updates} rollout={rollout_dev} train={train_dev}"
    )

    for upd in range(start_upd + 1, args.updates + 1):
        active_grp = rotation[((upd - 1) // args.alt_period) % len(rotation)]
        _, _, n_sk_act, hdim_act = specs[active_grp]
        in_dim_act = AUG_OBS_DIM + 3 + n_sk_act + goal_dim

        for g in (GRP_A, GRP_B, GRP_C):
            policies[g].to(rollout_dev).eval()

        p1_train_mask = p1_grp == active_grp
        p2_train_mask = (p2_grp == active_grp) & (slot_opp_mode == 0)

        buf1_x = np.zeros((T, N, in_dim_act), dtype=np.float32)
        buf1_priv = np.zeros((T, N, in_dim_act), dtype=np.float32)
        buf1_h0 = np.zeros((T, N, hdim_act), dtype=np.float32)
        buf1_act = np.zeros((T, N, 6), dtype=np.float32)
        buf1_lp = np.zeros((T, N), dtype=np.float32)
        buf1_rew = np.zeros((T, N), dtype=np.float32)
        buf1_val = np.zeros((T, N), dtype=np.float32)
        buf1_done = np.zeros((T, N), dtype=bool)

        buf2_x = np.zeros((T, N, in_dim_act), dtype=np.float32)
        buf2_priv = np.zeros((T, N, in_dim_act), dtype=np.float32)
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

        cur_snaps = {g: snapshots[g][int(rng.integers(0, len(snapshots[g])))] for g in (GRP_A, GRP_B, GRP_C)}

        for t in range(T):
            act1 = np.zeros((N, 6), dtype=np.float32)
            act2 = np.zeros((N, 6), dtype=np.float32)

            for g in (GRP_A, GRP_B, GRP_C):
                m = p1_grp == g
                if not np.any(m):
                    continue
                idxs = np.flatnonzero(m)
                x_g = _build_group_input(p1_perc[idxs], prev_p1[idxs], dt, weapon_oh[idxs], p1_sid[idxs], specs[g][2], g_p1[idxs])
                x_priv_g = _build_group_input(obs_p1[idxs], prev_raw_p1[idxs], dt, weapon_oh[idxs], p1_sid[idxs], specs[g][2], g_p1[idxs])
                h_in = h1[g][:, idxs, :]
                if g == active_grp:
                    buf1_x[t, idxs] = x_g
                    buf1_priv[t, idxs] = x_priv_g
                    buf1_h0[t, idxs] = h_in[0].numpy()
                a_t, lp_t, v_t, h_out = policies[g].act_step(
                    torch.from_numpy(x_g), h_in, sab_t_all[idxs], torch.from_numpy(p1_sid[idxs]),
                    deterministic=(g != active_grp), x_priv=torch.from_numpy(x_priv_g),
                )
                act1[idxs] = a_t.numpy()
                h1[g][:, idxs, :] = h_out
                if g == active_grp:
                    buf1_act[t, idxs] = act1[idxs]
                    buf1_lp[t, idxs] = lp_t.numpy()
                    buf1_val[t, idxs] = v_t.numpy()

            m_script = slot_opp_mode == 2
            if np.any(m_script):
                s_idxs = np.flatnonzero(m_script)
                act2[m_script] = _scripted_drill_actions(
                    obs_p2[m_script], step_count[m_script], is_sabre[m_script], slot_ids=s_idxs
                )
            for g in (GRP_A, GRP_B, GRP_C):
                for mode in (0, 1):
                    m = (p2_grp == g) & (slot_opp_mode == mode)
                    if not np.any(m):
                        continue
                    idxs = np.flatnonzero(m)
                    x_g = _build_group_input(p2_perc[idxs], prev_p2[idxs], dt, weapon_oh[idxs], p2_sid[idxs], specs[g][2], g_p2[idxs])
                    x_priv_g = _build_group_input(obs_p2[idxs], prev_raw_p2[idxs], dt, weapon_oh[idxs], p2_sid[idxs], specs[g][2], g_p2[idxs])
                    h_in = h2[g][:, idxs, :]
                    net = policies[g] if mode == 0 else cur_snaps[g]
                    if mode == 0 and g == active_grp:
                        buf2_x[t, idxs] = x_g
                        buf2_priv[t, idxs] = x_priv_g
                        buf2_h0[t, idxs] = h_in[0].numpy()
                    a_t, lp_t, v_t, h_out = net.act_step(
                        torch.from_numpy(x_g), h_in, sab_t_all[idxs], torch.from_numpy(p2_sid[idxs]),
                        deterministic=(mode == 1 or g != active_grp), x_priv=torch.from_numpy(x_priv_g),
                    )
                    act2[idxs] = a_t.numpy()
                    h2[g][:, idxs, :] = h_out
                    if mode == 0 and g == active_grp:
                        buf2_act[t, idxs] = act2[idxs]
                        buf2_lp[t, idxs] = lp_t.numpy()
                        buf2_val[t, idxs] = v_t.numpy()

            prev_p1[:] = p1_perc
            prev_p2[:] = p2_perc
            prev_raw_p1[:] = obs_p1
            prev_raw_p2[:] = obs_p2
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
            r1, s1 = compute_side_rewards(
                obs_p1, act1, rew_raw1, sim_done, timeout, step_count, p1_grp, p1_sid, slot_weapon, g_p1, tr1,
                slot_max=slot_max, prev_stamina=prev_raw_p1[:, 53], fleche_discipline=bool(getattr(args, "fleche_discipline", False)),
                prev_act=prev_act1, fluid_precision=bool(getattr(args, "v14_2", False)),
            )
            r2, s2 = compute_side_rewards(
                obs_p2, act2, rew_raw2, sim_done, timeout, step_count, p2_grp, p2_sid, slot_weapon, g_p2, tr2,
                slot_max=slot_max, prev_stamina=prev_raw_p2[:, 53], fleche_discipline=bool(getattr(args, "fleche_discipline", False)),
                prev_act=prev_act2, fluid_precision=bool(getattr(args, "v14_2", False)),
            )
            prev_act1[:] = act1
            prev_act2[:] = act2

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
                prev_act1[dones] = 0.0
                prev_act2[dones] = 0.0
                for g in (GRP_A, GRP_B, GRP_C):
                    h1[g][:, done_idxs, :] = 0.0
                    h2[g][:, done_idxs, :] = 0.0
                dists_d = rng.uniform(slot_lo, slot_hi).astype(np.float32)
                for lo, hi, _w, env in buckets:
                    loc = np.flatnonzero(dones[lo:hi])
                    if len(loc) > 0:
                        o = env.reset_slots(loc.tolist(), dists_d[lo + loc].tolist())
                        obs_p1[lo + loc], obs_p2[lo + loc] = o[:, 0, :], o[:, 1, :]
            p1_perc = perc_p1.push_and_get(obs_p1, reset_mask=dones)
            p2_perc = perc_p2.push_and_get(obs_p2, reset_mask=dones)
            if np.any(dones):
                prev_p1[dones] = p1_perc[dones]
                prev_p2[dones] = p2_perc[dones]
                prev_raw_p1[dones] = obs_p1[dones]
                prev_raw_p2[dones] = obs_p2[dones]

        kl1 = _ppo_update(policies[active_grp], optimizers[active_grp], buf1_x, buf1_priv, buf1_h0, buf1_act, buf1_lp, buf1_rew, buf1_val, buf1_done, buf_sab, buf1_sid, p1_train_mask, train_dev, clip_eps=args.clip_eps)
        kl2 = _ppo_update(policies[active_grp], optimizers[active_grp], buf2_x, buf2_priv, buf2_h0, buf2_act, buf2_lp, buf2_rew, buf2_val, buf2_done, buf_sab, buf2_sid, p2_train_mask, train_dev, clip_eps=args.clip_eps)

        if upd % args.snapshot_interval == 0:
            for g in (GRP_A, GRP_B, GRP_C):
                snapshots[g].append(copy.deepcopy(policies[g]).cpu().eval())

        if upd % args.log_interval == 0 or upd == 1:
            el = max(time.time() - t0, 1e-6)
            sr_a = 100.0 * np.mean(sr_hist[GRP_A]) if sr_hist[GRP_A] else 0.0
            sr_b = 100.0 * np.mean(sr_hist[GRP_B]) if sr_hist[GRP_B] else 0.0
            sr_c = 100.0 * np.mean(sr_hist[GRP_C]) if sr_hist[GRP_C] else 0.0
            g_lbl = ("A", "B", "C")[active_grp]
            fps = ((upd - start_upd) * T * N * 4) / el
            print(f"[Upd {upd:5d}/{args.updates}] active={g_lbl} | {(upd - start_upd)/el:4.2f} upd/s | fps={fps:7,.0f} | kl={0.5*(kl1+kl2):.4f} | SR_A={sr_a:4.1f}% SR_B={sr_b:4.1f}% SR_C={sr_c:4.1f}%")

        if upd % args.save_interval == 0 or upd == args.updates:
            for g, (gname, sk_list, n_sk, hdim) in specs.items():
                gdir = out_root / gname
                gdir.mkdir(parents=True, exist_ok=True)
                torch.save({"update": upd, "policy": policies[g].cpu().state_dict(), "optimizer": optimizers[g].state_dict()}, gdir / "latest.pt")
                cfg_exp = TrainConfig(
                    group_name=gname,
                    hidden_dim=hdim,
                    blade_segments=args.blade_segments,
                    num_fw=7,
                    visual_delay_steps=args.visual_delay,
                    tactile_delay_steps=args.tactile_delay,
                    perspective_2d=True,
                    asymmetric_critic=True,
                )
                export_checkpoint(policies[g].cpu(), cfg_exp, sk_list, AUG_OBS_DIM + 3 + n_sk + goal_dim, gdir)


if __name__ == "__main__":
    main()
