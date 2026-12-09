#!/usr/bin/env python3
"""v8.1 Sabre 8-Olympian Tactical RL Trainer (16 skills: 2 per archetype x 8 Modern Olympians).

v8.1 upgrades over v8:
  - Adds #7 Manon Apithy-Brunet (ApithyBot, 1.78m, R, Firm) & #8 Olga Kharlan (KharlanBot, 1.73m, R, Flexible).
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
    ATOM_RETREAT_GUARD,
    ATOM_SABRE_CUT_FLANK,
    ATOM_SABRE_CUT_MASK,
    OptionSpec,
    TacticalSkillSpec,
    train_weapon_tactics,
)
from rl_skills.tactics_v8_sabre_rl import SABRE_V8_TACTICAL_SKILLS

# --- v8.1 New Modern Olympians (#7 Manon Apithy-Brunet, #8 Olga Kharlan) ---
_APITHY_STATS = (11, 8, 11, 13, 10, 7)
_APITHY_LOADOUT = Loadout(weapon=Weapon.SABRE, left_handed=False, firmness=BladeFirmness.FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*_APITHY_STATS), height_m=1.78, shoe_color=(0.75, 0.20, 0.85))

_KHARLAN_STATS = (8, 12, 14, 11, 8, 7)
_KHARLAN_LOADOUT = Loadout(weapon=Weapon.SABRE, left_handed=False, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*_KHARLAN_STATS), height_m=1.73, shoe_color=(0.15, 0.55, 0.95))

SABRE_V81_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = SABRE_V8_TACTICAL_SKILLS + (
    TacticalSkillSpec(
        local_id=12,
        name="ApithyMicroPullDiscipline",
        archetype="ApithyBot",
        base_loadout=_APITHY_LOADOUT,
        base_stats_60=_APITHY_STATS,
        dist_lo=1.95,
        dist_hi=3.00,
        max_decisions=16,
        is_defensive=True,
        options=(
            OptionSpec("A", 1, (0.0, 0.0, 0.20), "V6PullShort"),
            OptionSpec("A", 0, (2.35, -0.2), "V6MicroSpacing"),
            OptionSpec("B", 0, (-1.0, 0.2, 0.95), "V6ActiveParry"),
            OptionSpec("B", 11, (-1.0, 0.95), "V6ExtendedCounterParry"),
            OptionSpec("B", 14, (1.0, 0.92), "V8CounterTimeParry"),
            OptionSpec("C", 15, (0.05, 0.95), "V6SabreCenterlineThrust"),
            OptionSpec("B", 12, (-1.0, 0.82), "V6CounterBindOut"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    TacticalSkillSpec(
        local_id=13,
        name="ApithyCleanLineRiposte",
        archetype="ApithyBot",
        base_loadout=_APITHY_LOADOUT,
        base_stats_60=_APITHY_STATS,
        dist_lo=1.70,
        dist_hi=2.65,
        max_decisions=16,
        is_defensive=False,
        options=(
            OptionSpec("C", 15, (0.04, 0.95), "V6SabreCenterlineThrust"),
            OptionSpec("B", 1, (-1.0, 0.92), "V6BladeBeat"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("C", 12, (0.95, 0.04), "V6AttackInPrep"),
            OptionSpec("A", 6, (0.85, 1.0), "V6SabreShieldedMarch"),
            OptionSpec("C", 18, (0.05, 0.92), "V8ForwardRepriseChain"),
            OptionSpec("B", 14, (-1.0, 0.92), "V8CounterTimeParry"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
        ),
    ),
    TacticalSkillSpec(
        local_id=14,
        name="KharlanPrepCrashBlitz",
        archetype="KharlanBot",
        base_loadout=_KHARLAN_LOADOUT,
        base_stats_60=_KHARLAN_STATS,
        dist_lo=1.80,
        dist_hi=3.05,
        max_decisions=16,
        is_defensive=False,
        options=(
            OptionSpec("C", 12, (0.95, 0.04), "V6AttackInPrep"),
            OptionSpec("A", 8, (0.10, 0.95), "V8BalestraBurst"),
            OptionSpec("A", 2, (0.95, 0.0), "V6BoxLaunch"),
            OptionSpec("C", 18, (0.08, 0.95), "V8ForwardRepriseChain"),
            OptionSpec("C", 10, (0.5, 0.0), "V6SabreWhipOver"),
            OptionSpec("A", 9, (0.70, 1.0), "V8StutterStepGather"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
        ),
    ),
    TacticalSkillSpec(
        local_id=15,
        name="KharlanBrokenTimeSkyhook",
        archetype="KharlanBot",
        base_loadout=_KHARLAN_LOADOUT,
        base_stats_60=_KHARLAN_STATS,
        dist_lo=1.65,
        dist_hi=2.70,
        max_decisions=16,
        is_defensive=True,
        options=(
            OptionSpec("A", 5, (0.0, 0.88), "V6SkyhookCounter"),
            OptionSpec("C", 12, (0.95, 0.04), "V6AttackInPrep"),
            OptionSpec("C", 10, (0.5, 0.0), "V6SabreWhipOver"),
            OptionSpec("A", 7, (-1.0, 1.35), "V6CrashInJam"),
            OptionSpec("B", 11, (-1.0, 0.94), "V6ExtendedCounterParry"),
            OptionSpec("B", 12, (-1.0, 0.82), "V6CounterBindOut"),
            OptionSpec("A", 1, (0.0, 0.0, 0.20), "V6PullShort"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
)


if __name__ == "__main__":
    train_weapon_tactics(Weapon.SABRE, SABRE_V81_TACTICAL_SKILLS, "checkpoints/tactics_v8_1_sabre", v6_mode=True)
