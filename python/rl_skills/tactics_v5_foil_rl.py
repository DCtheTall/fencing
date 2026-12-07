#!/usr/bin/env python3
"""v5 Foil Archetype Tactical RL Trainer (8 skills: 2 per archetype x 4 Olympians).

Example:
    .venv/bin/python python/rl_skills/tactics_v5_foil_rl.py --updates 2000 --device auto
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import BladeFirmness, FencerStats, Loadout, Weapon
from rl_skills.tactics_v5_common import (
    ATOM_ABSENCE_BOUNCE,
    ATOM_ADVANCE_GUARD,
    ATOM_CHECK_BACK,
    ATOM_CHECK_FWD,
    ATOM_LUNGE_TORSO,
    ATOM_RETRACT_CLOSE,
    ATOM_RETREAT_GUARD,
    ATOM_STAMINA_RECOVER,
    OptionSpec,
    TacticalSkillSpec,
    train_weapon_tactics,
)

# Exact v3.3/v4.5 Foil archetype loadouts & 60-pt stats
FOCONI_STATS = (13, 5, 9, 11, 12, 10)
FOCONI_LO = Loadout(weapon=Weapon.FOIL, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*FOCONI_STATS))

CHEUNG_STATS = (8, 11, 10, 11, 10, 10)
CHEUNG_LO = Loadout(weapon=Weapon.FOIL, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.8, stats=FencerStats.from_60pt(*CHEUNG_STATS))

KIEFER_STATS = (8, 11, 7, 13, 12, 9)
KIEFER_LO = Loadout(weapon=Weapon.FOIL, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.9, stats=FencerStats.from_60pt(*KIEFER_STATS))

CHOUPENITCH_STATS = (10, 6, 11, 11, 12, 10)
CHOUPENITCH_LO = Loadout(weapon=Weapon.FOIL, firmness=BladeFirmness.FIRM, rest_arc_cm=0.3, stats=FencerStats.from_60pt(*CHOUPENITCH_STATS))

FOIL_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = (
    # 0: PointControlBot (Alessio Foconi) — 5A
    TacticalSkillSpec(
        local_id=0,
        name="Foconi_Italian_RoW_March",
        archetype="PointControlBot",
        base_loadout=FOCONI_LO,
        base_stats_60=FOCONI_STATS,
        dist_lo=1.60,
        dist_hi=2.60,
        max_decisions=20,
        options=(
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("B", 1, (1.0, 0.92), "V45BladeBeat"),
            OptionSpec("C", 14, (1.0, 0.88), "V45CouleGlide"),
            OptionSpec("C", 0, (1.0, -0.05, 0.0), "V45FeintDisengage"),
            OptionSpec("C", 7, (0.0, 0.0, 0.18), "V45DerobementEvade"),
            OptionSpec("C", 5, (-0.05, 0.0, 0.16), "V45CoupeCutOver"),
            OptionSpec("C", 1, (-0.05, 0.0, 0.92), "V45PrecisionThrust"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
        ),
    ),
    # 1: PointControlBot (Alessio Foconi) — 5B
    TacticalSkillSpec(
        local_id=1,
        name="Foconi_Classical_ParryRiposte_Matrix",
        archetype="PointControlBot",
        base_loadout=FOCONI_LO,
        base_stats_60=FOCONI_STATS,
        dist_lo=1.45,
        dist_hi=2.35,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("A", 1, (-0.04, 0.0, 0.22), "V45PullShort"),
            OptionSpec("B", 7, (0.75, 0.90), "V45LowInvitationParry"),
            OptionSpec("B", 4, (1.0, 0.0), "V45CircularParry"),
            OptionSpec("B", 0, (1.0, 0.0, 0.92), "V45ActiveParry"),
            OptionSpec("B", 11, (1.0, 0.92), "V45ExtendedCounterParry"),
            OptionSpec("B", 8, (1.0, -0.05), "V45InfightingPrimeQuinte"),
            OptionSpec("C", 6, (-0.06, 0.0, 0.80), "V45InfightingRemise"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
        ),
    ),
    # 2: DynamicFlickerBot (Cheung Ka-long) — 6A
    TacticalSkillSpec(
        local_id=2,
        name="Cheung_FloatingPoint_CompoundMarch",
        archetype="DynamicFlickerBot",
        base_loadout=CHEUNG_LO,
        base_stats_60=CHEUNG_STATS,
        dist_lo=1.65,
        dist_hi=2.55,
        max_decisions=20,
        options=(
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceFloat"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("C", 2, (0.05, 0.0, 0.5), "V45AngledFlick"),
            OptionSpec("C", 9, (-0.18, 0.0, 0.5), "V45UnderGuardFlick"),
            OptionSpec("C", 5, (-0.05, 0.0, 0.16), "V45CoupeCutOver"),
            OptionSpec("C", 13, (1.0, -0.04), "V45FalseBeatBait"),
            OptionSpec("A", 3, (-0.05, 0.0, 1.0), "V45FlecheBurst"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
        ),
    ),
    # 3: DynamicFlickerBot (Cheung Ka-long) — 6B
    TacticalSkillSpec(
        local_id=3,
        name="Cheung_PocketBreakout_Counter",
        archetype="DynamicFlickerBot",
        base_loadout=CHEUNG_LO,
        base_stats_60=CHEUNG_STATS,
        dist_lo=1.35,
        dist_hi=2.25,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatBreakout"),
            OptionSpec("A", 1, (-0.04, 0.0, 0.22), "V45PullShort"),
            OptionSpec("B", 4, (1.0, 0.0), "V45CircularParry"),
            OptionSpec("B", 11, (1.0, 0.92), "V45ExtendedCounterParry"),
            OptionSpec("B", 8, (1.0, -0.05), "V45InfightingPrimeQuinte"),
            OptionSpec("B", 0, (1.0, 0.0, 0.92), "V45ActiveParry"),
            OptionSpec("C", 2, (0.05, 0.0, 0.5), "V45AngledFlick"),
            OptionSpec("C", 9, (-0.18, 0.0, 0.5), "V45UnderGuardFlick"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
        ),
    ),
    # 4: InFighterBot (Lee Kiefer) — 7A
    TacticalSkillSpec(
        local_id=4,
        name="Kiefer_DistanceSteal_Collapse",
        archetype="InFighterBot",
        base_loadout=KIEFER_LO,
        base_stats_60=KIEFER_STATS,
        dist_lo=1.60,
        dist_hi=2.60,
        max_decisions=20,
        options=(
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceBurst"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
            OptionSpec("B", 1, (1.0, 0.92), "V45BladeBeat"),
            OptionSpec("C", 0, (1.0, -0.05, 0.0), "V45FeintDisengage"),
            OptionSpec("C", 5, (-0.05, 0.0, 0.16), "V45CoupeCutOver"),
            OptionSpec("A", 3, (-0.05, 0.0, 1.0), "V45FlecheBurst"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("B", 4, (1.0, 0.0), "V45CircularParry"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
        ),
    ),
    # 5: InFighterBot (Lee Kiefer) — 7B
    TacticalSkillSpec(
        local_id=5,
        name="Kiefer_ClosePocket_Infight",
        archetype="InFighterBot",
        base_loadout=KIEFER_LO,
        base_stats_60=KIEFER_STATS,
        dist_lo=1.25,
        dist_hi=1.75,
        max_decisions=16,
        is_defensive=True,
        options=(
            OptionSpec("B", 8, (1.0, -0.05), "V45InfightingPrimeQuinte"),
            OptionSpec("B", 6, (1.0, -0.05, 0.0), "V45YieldingParry"),
            OptionSpec("B", 11, (1.0, 0.92), "V45ExtendedCounterParry"),
            OptionSpec("B", 4, (1.0, 0.0), "V45CircularParry"),
            OptionSpec("C", 6, (-0.08, 0.0, 0.80), "V45InfightingRemise"),
            OptionSpec("C", 9, (-0.18, 0.0, 0.5), "V45UnderGuardFlick"),
            OptionSpec("C", 2, (0.05, 0.0, 0.5), "V45AngledFlick"),
            OptionSpec("ATOM", ATOM_RETRACT_CLOSE, label="RetractClose"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="Breakout"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
        ),
    ),
    # 6: AbsenceBaiterBot (Alexander Choupenitch) — 8A
    TacticalSkillSpec(
        local_id=6,
        name="Choupenitch_Handedness_AbsenceTrap",
        archetype="AbsenceBaiterBot",
        base_loadout=CHOUPENITCH_LO,
        base_stats_60=CHOUPENITCH_STATS,
        dist_lo=1.70,
        dist_hi=2.75,
        max_decisions=20,
        is_defensive=True,
        options=(
            OptionSpec("ATOM", ATOM_ABSENCE_BOUNCE, label="AbsenceBounce"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
            OptionSpec("A", 1, (-0.04, 0.0, 0.22), "V45PullShort"),
            OptionSpec("B", 7, (0.75, 0.90), "V45LowInvitationParry"),
            OptionSpec("B", 0, (1.0, 0.0, 0.92), "V45ActiveParry"),
            OptionSpec("B", 11, (1.0, 0.92), "V45ExtendedCounterParry"),
            OptionSpec("B", 4, (1.0, 0.0), "V45CircularParry"),
            OptionSpec("B", 8, (1.0, -0.05), "V45InfightingPrimeQuinte"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
        ),
    ),
    # 7: AbsenceBaiterBot (Alexander Choupenitch) — 8B
    TacticalSkillSpec(
        local_id=7,
        name="Choupenitch_CounterPrep_Punish",
        archetype="AbsenceBaiterBot",
        base_loadout=CHOUPENITCH_LO,
        base_stats_60=CHOUPENITCH_STATS,
        dist_lo=1.60,
        dist_hi=2.60,
        max_decisions=18,
        options=(
            OptionSpec("C", 12, (0.92, -0.04), "V45AttackInPrep"),
            OptionSpec("C", 11, (1.0, 0.82), "V45AbsenceOfBlade"),
            OptionSpec("C", 13, (1.0, -0.04), "V45FalseBeatBait"),
            OptionSpec("A", 3, (-0.05, 0.0, 1.0), "V45FlecheBurst"),
            OptionSpec("C", 2, (0.05, 0.0, 0.5), "V45AngledFlick"),
            OptionSpec("C", 0, (1.0, -0.05, 0.0), "V45FeintDisengage"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_ABSENCE_BOUNCE, label="AbsenceBounce"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
)


if __name__ == "__main__":
    train_weapon_tactics(Weapon.FOIL, FOIL_TACTICAL_SKILLS, "checkpoints/tactics_v5_foil")
