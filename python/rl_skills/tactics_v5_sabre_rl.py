#!/usr/bin/env python3
"""v5 Sabre Archetype Tactical RL Trainer (8 skills: 2 per archetype x 4 Olympians).

Example:
    .venv/bin/python python/rl_skills/tactics_v5_sabre_rl.py --updates 2000 --device auto
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import BladeFirmness, FencerStats, Loadout, Weapon
from rl_skills.tactics_v5_common import (
    ATOM_ADVANCE_GUARD,
    ATOM_CHECK_BACK,
    ATOM_CHECK_FWD,
    ATOM_IDLE_FREEZE,
    ATOM_RETREAT_GUARD,
    ATOM_SABRE_CUT_FLANK,
    ATOM_SABRE_CUT_MASK,
    ATOM_STAMINA_RECOVER,
    OptionSpec,
    TacticalSkillSpec,
    train_weapon_tactics,
)

# Exact v3.3/v4.5 Sabre archetype loadouts & 60-pt stats
OH_STATS = (7, 9, 15, 11, 10, 8)
OH_LO = Loadout(weapon=Weapon.SABRE, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*OH_STATS))

SZILAGYI_STATS = (10, 7, 12, 13, 10, 8)
SZILAGYI_LO = Loadout(weapon=Weapon.SABRE, firmness=BladeFirmness.FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*SZILAGYI_STATS))

BAZADZE_STATS = (14, 8, 7, 11, 11, 9)
BAZADZE_LO = Loadout(weapon=Weapon.SABRE, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*BAZADZE_STATS))

DERSHWITZ_STATS = (8, 14, 10, 10, 10, 8)
DERSHWITZ_LO = Loadout(weapon=Weapon.SABRE, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*DERSHWITZ_STATS))

SABRE_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = (
    # 0: OffTheLineBot (Oh Sang-uk) — 9A
    TacticalSkillSpec(
        local_id=0,
        name="Oh_DualGear_4mBox_Init",
        archetype="OffTheLineBot",
        base_loadout=OH_LO,
        base_stats_60=OH_STATS,
        dist_lo=2.30,
        dist_hi=4.00,
        max_decisions=16,
        options=(
            OptionSpec("A", 2, (0.95, 0.0), "V45BoxLaunch"),
            OptionSpec("A", 6, (0.88, 1.0), "V45SabreShieldedMarch"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("ATOM", ATOM_IDLE_FREEZE, label="MarchPause"),
            OptionSpec("C", 4, (0.0, 0.0), "V45EdgeCutArc"),
            OptionSpec("C", 10, (0.5, 0.0), "V45SabreWhipOver"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("A", 1, (0.0, 0.0, 0.22), "V45PullShort"),
        ),
    ),
    # 1: OffTheLineBot (Oh Sang-uk) — 9B
    TacticalSkillSpec(
        local_id=1,
        name="Oh_Handedness_CompoundFinish",
        archetype="OffTheLineBot",
        base_loadout=OH_LO,
        base_stats_60=OH_STATS,
        dist_lo=1.60,
        dist_hi=2.45,
        max_decisions=14,
        options=(
            OptionSpec("B", 1, (-1.0, 0.92), "V45BladeBeat"),
            OptionSpec("C", 10, (0.5, 0.0), "V45SabreWhipOver"),
            OptionSpec("C", 15, (0.05, 0.92), "V45SabreCenterlineThrust"),
            OptionSpec("C", 4, (0.0, 0.0), "V45EdgeCutArc"),
            OptionSpec("C", 12, (0.95, 0.05), "V45AttackInPrep"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("B", 0, (-1.0, 0.2, 0.95), "V45ActiveParry"),
            OptionSpec("B", 11, (-1.0, 0.95), "V45ExtendedCounterParry"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 2: PullShortBot (Aron Szilagyi) — 10A
    TacticalSkillSpec(
        local_id=2,
        name="Szilagyi_RazorEdge_PullShort",
        archetype="PullShortBot",
        base_loadout=SZILAGYI_LO,
        base_stats_60=SZILAGYI_STATS,
        dist_lo=1.85,
        dist_hi=2.90,
        max_decisions=16,
        is_defensive=True,
        options=(
            OptionSpec("A", 1, (0.0, 0.0, 0.20), "V45PullShort"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="MicroRetreat"),
            OptionSpec("B", 11, (-1.0, 0.95), "V45ExtendedCounterParry"),
            OptionSpec("B", 0, (-1.0, 0.2, 0.95), "V45ActiveParry"),
            OptionSpec("A", 5, (0.0, 0.85), "V45SkyhookCounter"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("C", 4, (0.0, 0.0), "V45EdgeCutArc"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
        ),
    ),
    # 3: PullShortBot (Aron Szilagyi) — 10B
    TacticalSkillSpec(
        local_id=3,
        name="Szilagyi_AntiBox_Disruptor",
        archetype="PullShortBot",
        base_loadout=SZILAGYI_LO,
        base_stats_60=SZILAGYI_STATS,
        dist_lo=1.75,
        dist_hi=2.65,
        max_decisions=15,
        options=(
            OptionSpec("C", 12, (0.95, 0.05), "V45AttackInPrep"),
            OptionSpec("B", 1, (-1.0, 0.92), "V45BladeBeat"),
            OptionSpec("C", 15, (0.02, 0.92), "V45SabreCenterlineThrust"),
            OptionSpec("C", 10, (0.5, 0.0), "V45SabreWhipOver"),
            OptionSpec("C", 4, (0.0, 0.0), "V45EdgeCutArc"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("B", 11, (-1.0, 0.95), "V45ExtendedCounterParry"),
            OptionSpec("A", 1, (0.0, 0.0, 0.20), "V45PullShort"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
        ),
    ),
    # 4: BoxParryBot (Sandro Bazadze) — 11A
    TacticalSkillSpec(
        local_id=4,
        name="Bazadze_StandGround_BoxWall",
        archetype="BoxParryBot",
        base_loadout=BAZADZE_LO,
        base_stats_60=BAZADZE_STATS,
        dist_lo=1.65,
        dist_hi=2.55,
        max_decisions=15,
        is_defensive=True,
        options=(
            OptionSpec("B", 11, (-1.0, 0.95), "V45ExtendedCounterParry"),
            OptionSpec("B", 0, (-1.0, 0.2, 0.95), "V45ActiveParry"),
            OptionSpec("B", 10, (-1.0, 0.95), "V45LowLineSweepParry"),
            OptionSpec("B", 7, (0.70, 0.95), "V45LowInvitationParry"),
            OptionSpec("B", 3, (0.85, 0.05), "V45PointInLine"),
            OptionSpec("B", 4, (-1.0, 0.0), "V45CircularParry"),
            OptionSpec("C", 4, (0.0, 0.0), "V45EdgeCutArc"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_IDLE_FREEZE, label="HoldGround"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
        ),
    ),
    # 5: BoxParryBot (Sandro Bazadze) — 11B
    TacticalSkillSpec(
        local_id=5,
        name="Bazadze_HeavyMarch_Punish",
        archetype="BoxParryBot",
        base_loadout=BAZADZE_LO,
        base_stats_60=BAZADZE_STATS,
        dist_lo=1.75,
        dist_hi=3.20,
        max_decisions=16,
        options=(
            OptionSpec("A", 2, (0.90, 0.0), "V45BoxLaunch"),
            OptionSpec("B", 1, (-1.0, 0.92), "V45BladeBeat"),
            OptionSpec("C", 15, (0.05, 0.92), "V45SabreCenterlineThrust"),
            OptionSpec("C", 10, (0.5, 0.0), "V45SabreWhipOver"),
            OptionSpec("C", 4, (0.0, 0.0), "V45EdgeCutArc"),
            OptionSpec("B", 3, (0.85, 0.05), "V45PointInLine"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("B", 11, (-1.0, 0.95), "V45ExtendedCounterParry"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
        ),
    ),
    # 6: SkyHookBot (Eli Dershwitz) — 12A
    TacticalSkillSpec(
        local_id=6,
        name="Dershwitz_HighPrep_WhipOver",
        archetype="SkyHookBot",
        base_loadout=DERSHWITZ_LO,
        base_stats_60=DERSHWITZ_STATS,
        dist_lo=1.75,
        dist_hi=2.85,
        max_decisions=15,
        options=(
            OptionSpec("A", 6, (0.88, 1.0), "V45SabreShieldedMarch"),
            OptionSpec("C", 13, (-1.0, 0.0), "V45FalseBeatBait"),
            OptionSpec("C", 10, (0.5, 0.0), "V45SabreWhipOver"),
            OptionSpec("C", 4, (0.0, 0.0), "V45EdgeCutArc"),
            OptionSpec("C", 15, (0.02, 0.92), "V45SabreCenterlineThrust"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("A", 2, (0.90, 0.0), "V45BoxLaunch"),
        ),
    ),
    # 7: SkyHookBot (Eli Dershwitz) — 12B
    TacticalSkillSpec(
        local_id=7,
        name="Dershwitz_ArmSnipe_CounterCut",
        archetype="SkyHookBot",
        base_loadout=DERSHWITZ_LO,
        base_stats_60=DERSHWITZ_STATS,
        dist_lo=1.65,
        dist_hi=2.70,
        max_decisions=15,
        is_defensive=True,
        options=(
            OptionSpec("A", 5, (0.0, 0.85), "V45SkyhookCounter"),
            OptionSpec("B", 11, (-1.0, 0.95), "V45ExtendedCounterParry"),
            OptionSpec("B", 0, (-1.0, 0.2, 0.95), "V45ActiveParry"),
            OptionSpec("A", 1, (0.0, 0.0, 0.20), "V45PullShort"),
            OptionSpec("C", 10, (0.5, 0.0), "V45SabreWhipOver"),
            OptionSpec("C", 4, (0.0, 0.0), "V45EdgeCutArc"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
        ),
    ),
)


if __name__ == "__main__":
    train_weapon_tactics(Weapon.SABRE, SABRE_TACTICAL_SKILLS, "checkpoints/tactics_v5_sabre")
