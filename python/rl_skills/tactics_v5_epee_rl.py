#!/usr/bin/env python3
"""v5 Épée Archetype Tactical RL Trainer (8 skills: 2 per archetype x 4 Olympians).

Example:
    .venv/bin/python python/rl_skills/tactics_v5_epee_rl.py --updates 2000 --device auto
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
    ATOM_DUCK_INVITE,
    ATOM_IDLE_FREEZE,
    ATOM_LUNGE_ARM,
    ATOM_LUNGE_FOOT,
    ATOM_LUNGE_TORSO,
    ATOM_RETREAT_GUARD,
    ATOM_STAMINA_RECOVER,
    OptionSpec,
    TacticalSkillSpec,
    train_weapon_tactics,
)

# Exact v3.3/v4.5 Épée archetype loadouts & 60-pt stats
KANO_STATS = (12, 5, 10, 11, 11, 11)
KANO_LO = Loadout(weapon=Weapon.EPEE, french_grip=True, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*KANO_STATS))

BOREL_STATS = (16, 5, 10, 8, 11, 10)
BOREL_LO = Loadout(weapon=Weapon.EPEE, french_grip=False, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*BOREL_STATS))

LIMARDO_STATS = (9, 7, 12, 13, 10, 9)
LIMARDO_LO = Loadout(weapon=Weapon.EPEE, french_grip=False, firmness=BladeFirmness.FIRM, rest_arc_cm=0.7, stats=FencerStats.from_60pt(*LIMARDO_STATS))

CANNONE_STATS = (8, 12, 12, 10, 10, 8)
CANNONE_LO = Loadout(weapon=Weapon.EPEE, french_grip=False, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.95, stats=FencerStats.from_60pt(*CANNONE_STATS))

EPEE_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = (
    # 0: HandSniperBot (Koki Kano) — 1A
    TacticalSkillSpec(
        local_id=0,
        name="Kano_SecondIntention_Snipe",
        archetype="HandSniperBot",
        base_loadout=KANO_LO,
        base_stats_60=KANO_STATS,
        dist_lo=1.95,
        dist_hi=2.65,
        max_decisions=18,
        options=(
            OptionSpec("A", 0, (2.28, 0.0), "V45MicroSpacing"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("C", 8, (0.0, 0.10), "V45EpeeHandPick"),
            OptionSpec("C", 3, (0.0, 0.65), "V45LimbStopHit"),
            OptionSpec("C", 12, (0.90, -0.04), "V45AttackInPrep"),
            OptionSpec("C", 0, (1.0, -0.05, 0.0), "V45FeintDisengage"),
            OptionSpec("ATOM", ATOM_LUNGE_ARM, label="LungeArm"),
            OptionSpec("ATOM", ATOM_LUNGE_FOOT, label="LungeFoot"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
        ),
    ),
    # 1: HandSniperBot (Koki Kano) — 1B
    TacticalSkillSpec(
        local_id=1,
        name="Kano_ScoreAware_AntiDouble_Defense",
        archetype="HandSniperBot",
        base_loadout=KANO_LO,
        base_stats_60=KANO_STATS,
        dist_lo=1.80,
        dist_hi=2.55,
        max_decisions=16,
        is_defensive=True,
        options=(
            OptionSpec("A", 1, (-0.04, 0.0, 0.22), "V45PullShort"),
            OptionSpec("B", 9, (1.0, -0.04), "V45OppositionCounterShield"),
            OptionSpec("B", 10, (1.0, 0.92), "V45LowLineSweepParry"),
            OptionSpec("B", 0, (1.0, 0.0, 0.92), "V45ActiveParry"),
            OptionSpec("B", 11, (1.0, 0.92), "V45ExtendedCounterParry"),
            OptionSpec("C", 8, (0.0, 0.10), "V45EpeeHandPick"),
            OptionSpec("C", 3, (0.0, 0.65), "V45LimbStopHit"),
            OptionSpec("ATOM", ATOM_LUNGE_ARM, label="LungeArm"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
        ),
    ),
    # 2: PriseDeFerBot (Yannick Borel) — 2A
    TacticalSkillSpec(
        local_id=2,
        name="Borel_PhoneBooth_BindChain",
        archetype="PriseDeFerBot",
        base_loadout=BOREL_LO,
        base_stats_60=BOREL_STATS,
        dist_lo=1.75,
        dist_hi=2.50,
        max_decisions=18,
        options=(
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("C", 14, (1.0, 0.88), "V45CouleGlide"),
            OptionSpec("B", 1, (1.0, 0.92), "V45BladeBeat"),
            OptionSpec("B", 2, (1.0, 0.90), "V45OppositionBind"),
            OptionSpec("B", 5, (1.0, 1.0), "V45PriseDeFer"),
            OptionSpec("C", 7, (0.0, 0.0, 0.18), "V45DerobementEvade"),
            OptionSpec("C", 1, (-0.08, 0.0, 0.92), "V45PrecisionThrust"),
            OptionSpec("B", 9, (1.0, -0.04), "V45OppositionCounterShield"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 3: PriseDeFerBot (Yannick Borel) — 2B
    TacticalSkillSpec(
        local_id=3,
        name="Borel_SingleTempo_Ambush",
        archetype="PriseDeFerBot",
        base_loadout=BOREL_LO,
        base_stats_60=BOREL_STATS,
        dist_lo=1.85,
        dist_hi=2.65,
        max_decisions=18,
        options=(
            OptionSpec("A", 3, (-0.05, 0.0, 1.0), "V45FlecheBurst"),
            OptionSpec("B", 9, (1.0, -0.04), "V45OppositionCounterShield"),
            OptionSpec("B", 10, (1.0, 0.92), "V45LowLineSweepParry"),
            OptionSpec("B", 5, (1.0, 1.0), "V45PriseDeFer"),
            OptionSpec("C", 1, (-0.08, 0.0, 0.92), "V45PrecisionThrust"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 4: FootTouchBot (Ruben Limardo) — 3A
    TacticalSkillSpec(
        local_id=4,
        name="Limardo_HighFeint_LowDive",
        archetype="FootTouchBot",
        base_loadout=LIMARDO_LO,
        base_stats_60=LIMARDO_STATS,
        dist_lo=1.90,
        dist_hi=2.50,
        max_decisions=18,
        options=(
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_LUNGE_FOOT, label="LungeFoot"),
            OptionSpec("C", 3, (1.0, 0.75), "V45LimbStopHitFoot"),
            OptionSpec("C", 9, (-0.20, 0.0, 0.5), "V45UnderGuardFlick"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_LUNGE_ARM, label="LungeArm"),
            OptionSpec("C", 13, (1.0, -0.10), "V45FalseBeatBait"),
            OptionSpec("B", 10, (1.0, 0.92), "V45LowLineSweepParry"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 5: FootTouchBot (Ruben Limardo) — 3B
    TacticalSkillSpec(
        local_id=5,
        name="Limardo_TempoChess_Trap",
        archetype="FootTouchBot",
        base_loadout=LIMARDO_LO,
        base_stats_60=LIMARDO_STATS,
        dist_lo=2.00,
        dist_hi=2.80,
        max_decisions=20,
        is_defensive=True,
        options=(
            OptionSpec("A", 0, (2.30, -0.2), "V45MicroSpacing"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
            OptionSpec("B", 7, (0.75, 0.92), "V45LowInvitationParry"),
            OptionSpec("B", 6, (1.0, -0.05, 0.0), "V45YieldingParry"),
            OptionSpec("A", 1, (-0.06, 0.0, 0.22), "V45PullShort"),
            OptionSpec("A", 4, (1.0, -0.14, 0.0), "V45EsquiveVoid"),
            OptionSpec("C", 9, (-0.20, 0.0, 0.5), "V45UnderGuardFlick"),
            OptionSpec("ATOM", ATOM_LUNGE_FOOT, label="LungeFoot"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 6: FlecheFlickerBot (Romain Cannone) — 4A
    TacticalSkillSpec(
        local_id=6,
        name="Cannone_BrokenTime_Fleche",
        archetype="FlecheFlickerBot",
        base_loadout=CANNONE_LO,
        base_stats_60=CANNONE_STATS,
        dist_lo=2.00,
        dist_hi=2.70,
        max_decisions=18,
        options=(
            OptionSpec("ATOM", ATOM_IDLE_FREEZE, label="IdleFreeze"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("A", 3, (-0.06, 0.0, 1.0), "V45FlecheBurst"),
            OptionSpec("C", 2, (0.04, 0.0, 0.5), "V45AngledFlick"),
            OptionSpec("C", 0, (1.0, -0.06, 0.0), "V45FeintDisengage"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("A", 1, (-0.06, 0.0, 0.20), "V45PullShort"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 7: FlecheFlickerBot (Romain Cannone) — 4B
    TacticalSkillSpec(
        local_id=7,
        name="Cannone_DuckVoid_CounterTrap",
        archetype="FlecheFlickerBot",
        base_loadout=CANNONE_LO,
        base_stats_60=CANNONE_STATS,
        dist_lo=1.65,
        dist_hi=2.45,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("ATOM", ATOM_DUCK_INVITE, label="DuckInvite"),
            OptionSpec("A", 4, (1.0, -0.14, 0.0), "V45EsquiveVoid"),
            OptionSpec("C", 2, (0.04, 0.0, 0.5), "V45AngledFlick"),
            OptionSpec("C", 9, (-0.18, 0.0, 0.5), "V45UnderGuardFlick"),
            OptionSpec("B", 10, (1.0, 0.92), "V45LowLineSweepParry"),
            OptionSpec("B", 8, (1.0, -0.05), "V45InfightingPrimeQuinte"),
            OptionSpec("B", 11, (1.0, 0.92), "V45ExtendedCounterParry"),
            OptionSpec("A", 3, (-0.08, 0.0, 1.0), "V45FlecheBurst"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
)


if __name__ == "__main__":
    train_weapon_tactics(Weapon.EPEE, EPEE_TACTICAL_SKILLS, "checkpoints/tactics_v5_epee")
