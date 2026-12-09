#!/usr/bin/env python3
"""v8.1 Foil 8-Olympian Tactical RL Trainer (16 skills: 2 per archetype x 8 Modern Olympians).

v8.1 upgrades over v8:
  - Short-fencer balance: upgrades FoconiBot, KieferBot, and BianchiBot with v8 close-quarters/reprise/beat tools.
  - Adds #7 Arianna Errigo (ErrigoBot, 1.80m, R, Firm) & #8 Takahiro Shikine (ShikineBot, 1.74m, R, Flex 2.0cm).
"""

from __future__ import annotations

from dataclasses import replace as dc_replace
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
    ATOM_RETREAT_GUARD,
    OptionSpec,
    TacticalSkillSpec,
    train_weapon_tactics,
)
from rl_skills.tactics_v8_foil_rl import FOIL_V8_TACTICAL_SKILLS

_base_foil = list(FOIL_V8_TACTICAL_SKILLS)

# Upgrade FoconiBot (0: add ForwardRepriseChain + CounterTimeParry; 1: add SwordArmBladeTrap)
_f0 = list(_base_foil[0].options)
_f0[5] = OptionSpec("C", 18, (0.05, 0.92), "V8ForwardRepriseChain")
_f0[6] = OptionSpec("B", 14, (-1.0, 0.90), "V8CounterTimeParry")
_base_foil[0] = dc_replace(_base_foil[0], options=tuple(_f0))
_f1 = list(_base_foil[1].options)
_f1[5] = OptionSpec("B", 13, (1.0, 0.88), "V8SwordArmBladeTrap")
_base_foil[1] = dc_replace(_base_foil[1], options=tuple(_f1))

# Upgrade KieferBot (4: add BalestraBurst + ForwardRepriseChain; 5: add SwordArmBladeTrap + LowSeptimeDuckInfight)
_k4 = list(_base_foil[4].options)
_k4[5] = OptionSpec("A", 8, (0.05, 0.94), "V8BalestraBurst")
_k4[6] = OptionSpec("C", 18, (0.05, 0.92), "V8ForwardRepriseChain")
_base_foil[4] = dc_replace(_base_foil[4], options=tuple(_k4))
_k5 = list(_base_foil[5].options)
_k5[2] = OptionSpec("B", 13, (1.0, 0.92), "V8SwordArmBladeTrap")
_k5[6] = OptionSpec("C", 17, (0.95, 0.08), "V8LowSeptimeDuckInfight")
_base_foil[5] = dc_replace(_base_foil[5], options=tuple(_k5))

# Upgrade BianchiBot (8: add BladeBeat to clear PIL/RoW; 9: add ForwardRepriseChain)
_b8 = list(_base_foil[8].options)
_b8[7] = OptionSpec("B", 1, (1.0, 0.90), "V6BladeBeat")
_base_foil[8] = dc_replace(_base_foil[8], options=tuple(_b8))
_b9 = list(_base_foil[9].options)
_b9[7] = OptionSpec("C", 18, (0.05, 0.92), "V8ForwardRepriseChain")
_base_foil[9] = dc_replace(_base_foil[9], options=tuple(_b9))

# --- v8.1 New Modern Olympians (#7 Arianna Errigo, #8 Takahiro Shikine) ---
_ERRIGO_STATS = (14, 7, 11, 10, 11, 7)
_ERRIGO_LOADOUT = Loadout(weapon=Weapon.FOIL, left_handed=False, firmness=BladeFirmness.FIRM, rest_arc_cm=0.5, stats=FencerStats.from_60pt(*_ERRIGO_STATS), height_m=1.80, shoe_color=(0.85, 0.25, 0.60))

_SHIKINE_STATS = (9, 10, 12, 13, 9, 7)
_SHIKINE_LOADOUT = Loadout(weapon=Weapon.FOIL, left_handed=False, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=2.0, stats=FencerStats.from_60pt(*_SHIKINE_STATS), height_m=1.74, shoe_color=(0.95, 0.80, 0.20))

FOIL_V81_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_base_foil) + (
    TacticalSkillSpec(
        local_id=12,
        name="ErrigoBladeTakeoverMarch",
        archetype="ErrigoBot",
        base_loadout=_ERRIGO_LOADOUT,
        base_stats_60=_ERRIGO_STATS,
        dist_lo=1.65,
        dist_hi=2.65,
        max_decisions=20,
        is_defensive=False,
        options=(
            OptionSpec("B", 1, (1.0, 0.95), "V6BladeBeat"),
            OptionSpec("B", 2, (1.0, 0.92), "V6OppositionBind"),
            OptionSpec("B", 5, (1.0, 1.0), "V6PriseDeFer"),
            OptionSpec("C", 14, (1.0, 0.90), "V6CouleGlide"),
            OptionSpec("A", 8, (0.05, 0.92), "V8BalestraBurst"),
            OptionSpec("C", 18, (0.05, 0.92), "V8ForwardRepriseChain"),
            OptionSpec("C", 1, (-0.05, 0.0, 0.95), "V6PrecisionThrust"),
            OptionSpec("C", 0, (1.0, -0.05, 0.0), "V6FeintDisengage"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
        ),
    ),
    TacticalSkillSpec(
        local_id=13,
        name="ErrigoHeavyBeatCounter",
        archetype="ErrigoBot",
        base_loadout=_ERRIGO_LOADOUT,
        base_stats_60=_ERRIGO_STATS,
        dist_lo=1.45,
        dist_hi=2.40,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("B", 0, (1.0, 0.0, 0.95), "V6ActiveParry"),
            OptionSpec("B", 11, (1.0, 0.94), "V6ExtendedCounterParry"),
            OptionSpec("B", 14, (1.0, 0.92), "V8CounterTimeParry"),
            OptionSpec("B", 1, (1.0, 0.94), "V6BladeBeat"),
            OptionSpec("B", 13, (1.0, 0.88), "V8SwordArmBladeTrap"),
            OptionSpec("C", 16, (0.0, -0.10), "V8OverheadPrimeQuinteInfight"),
            OptionSpec("B", 12, (1.0, 0.85), "V6CounterBindOut"),
            OptionSpec("C", 1, (-0.05, 0.0, 0.95), "V6PrecisionThrust"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    TacticalSkillSpec(
        local_id=14,
        name="ShikineSlowCrawlMarch",
        archetype="ShikineBot",
        base_loadout=_SHIKINE_LOADOUT,
        base_stats_60=_SHIKINE_STATS,
        dist_lo=1.60,
        dist_hi=2.60,
        max_decisions=20,
        is_defensive=False,
        options=(
            OptionSpec("A", 9, (0.65, 1.0), "V8StutterStepGather"),
            OptionSpec("C", 11, (1.0, 0.85), "V6AbsenceOfBlade"),
            OptionSpec("C", 2, (0.06, 0.0, 0.6), "V6AngledFlick"),
            OptionSpec("C", 5, (-0.05, 0.0, 0.16), "V6CoupeCutOver"),
            OptionSpec("C", 0, (1.0, -0.05, 0.0), "V6FeintDisengage"),
            OptionSpec("A", 8, (0.05, 0.92), "V8BalestraBurst"),
            OptionSpec("C", 18, (0.05, 0.92), "V8ForwardRepriseChain"),
            OptionSpec("C", 9, (-0.18, 0.0, 0.5), "V6UnderGuardFlick"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
        ),
    ),
    TacticalSkillSpec(
        local_id=15,
        name="ShikineExplosiveFlickCounter",
        archetype="ShikineBot",
        base_loadout=_SHIKINE_LOADOUT,
        base_stats_60=_SHIKINE_STATS,
        dist_lo=1.40,
        dist_hi=2.35,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("A", 1, (-0.04, 0.0, 0.22), "V6PullShort"),
            OptionSpec("B", 4, (1.0, 0.0), "V6CircularParry"),
            OptionSpec("B", 14, (1.0, 0.90), "V8CounterTimeParry"),
            OptionSpec("B", 13, (1.0, 0.88), "V8SwordArmBladeTrap"),
            OptionSpec("C", 2, (0.06, 0.0, 0.6), "V6AngledFlick"),
            OptionSpec("C", 17, (0.90, 0.05), "V8LowSeptimeDuckInfight"),
            OptionSpec("C", 12, (0.92, -0.04), "V6AttackInPrep"),
            OptionSpec("ATOM", ATOM_ABSENCE_BOUNCE, label="AbsenceBounce"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
)


if __name__ == "__main__":
    train_weapon_tactics(Weapon.FOIL, FOIL_V81_TACTICAL_SKILLS, "checkpoints/tactics_v8_1_foil", v6_mode=True)
