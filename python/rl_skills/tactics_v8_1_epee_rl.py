#!/usr/bin/env python3
"""v8.1 Épée 8-Olympian Tactical RL Trainer (16 skills: 2 per archetype x 8 Modern Olympians).

v8.1 upgrades over v8:
  - Fixes Cannone-6B regression vs v7.1 (restores defensive B8 InfightingPrimeQuinteParry instead of offensive C16).
  - Adds #7 Auriane Mallo-Breton (MalloBot, 1.83m, R, Firm) & #8 Gergely Siklosi (SiklosiBot, 1.94m, R, Extra-Firm).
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
    ATOM_ADVANCE_GUARD,
    ATOM_CHECK_BACK,
    ATOM_CHECK_FWD,
    ATOM_LUNGE_ARM,
    ATOM_LUNGE_FOOT,
    ATOM_LUNGE_TORSO,
    ATOM_RETREAT_GUARD,
    OptionSpec,
    TacticalSkillSpec,
    train_weapon_tactics,
)
from rl_skills.tactics_v8_epee_rl import EPEE_V8_TACTICAL_SKILLS

# Patch Cannone-6B (local_id=7): restore defensive B8 InfightingPrimeQuinteParry instead of offensive C16
_base_epee = list(EPEE_V8_TACTICAL_SKILLS)
_c6b_opts = list(_base_epee[7].options)
_c6b_opts[5] = OptionSpec("B", 8, (1.0, -0.05), "V6InfightingPrimeQuinte")
_base_epee[7] = dc_replace(_base_epee[7], options=tuple(_c6b_opts))

# --- v8.1 New Modern Olympians (#7 Auriane Mallo-Breton, #8 Gergely Siklosi) ---
_MALLO_STATS = (13, 8, 12, 10, 10, 7)
_MALLO_LOADOUT = Loadout(weapon=Weapon.EPEE, left_handed=False, french_grip=False, firmness=BladeFirmness.FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*_MALLO_STATS), height_m=1.83, shoe_color=(0.20, 0.45, 0.90))

_SIKLOSI_STATS = (15, 6, 8, 10, 12, 9)
_SIKLOSI_LOADOUT = Loadout(weapon=Weapon.EPEE, left_handed=False, french_grip=False, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*_SIKLOSI_STATS), height_m=1.94, shoe_color=(0.15, 0.65, 0.45))

EPEE_V81_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_base_epee) + (
    TacticalSkillSpec(
        local_id=12,
        name="MalloCenterlineMarchLock",
        archetype="MalloBot",
        base_loadout=_MALLO_LOADOUT,
        base_stats_60=_MALLO_STATS,
        dist_lo=1.85,
        dist_hi=2.75,
        max_decisions=18,
        is_defensive=False,
        options=(
            OptionSpec("C", 14, (1.0, 0.90), "V6CouleGlide"),
            OptionSpec("B", 1, (1.0, 0.92), "V6BladeBeat"),
            OptionSpec("B", 2, (1.0, 0.90), "V6OppositionBind"),
            OptionSpec("C", 1, (-0.06, 0.0, 0.94), "V6PrecisionThrust"),
            OptionSpec("A", 8, (0.05, 0.92), "V8BalestraBurst"),
            OptionSpec("C", 18, (0.05, 0.92), "V8ForwardRepriseChain"),
            OptionSpec("C", 12, (0.90, 0.0), "V6AttackInPrep"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
        ),
    ),
    TacticalSkillSpec(
        local_id=13,
        name="MalloDeepLungeBindCounter",
        archetype="MalloBot",
        base_loadout=_MALLO_LOADOUT,
        base_stats_60=_MALLO_STATS,
        dist_lo=1.65,
        dist_hi=2.55,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("B", 9, (1.0, -0.04), "V6OppositionCounterShield"),
            OptionSpec("B", 12, (1.0, 0.85), "V6CounterBindOut"),
            OptionSpec("B", 14, (1.0, 0.88), "V8CounterTimeParry"),
            OptionSpec("B", 0, (1.0, 0.0, 0.92), "V6ActiveParry"),
            OptionSpec("B", 13, (1.0, 0.85), "V8SwordArmBladeTrap"),
            OptionSpec("C", 1, (-0.06, 0.0, 0.94), "V6PrecisionThrust"),
            OptionSpec("C", 18, (0.05, 0.90), "V8ForwardRepriseChain"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_LUNGE_ARM, label="LungeArm"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    TacticalSkillSpec(
        local_id=14,
        name="SiklosiGeometricFortress",
        archetype="SiklosiBot",
        base_loadout=_SIKLOSI_LOADOUT,
        base_stats_60=_SIKLOSI_STATS,
        dist_lo=1.90,
        dist_hi=2.80,
        max_decisions=20,
        is_defensive=True,
        options=(
            OptionSpec("B", 0, (1.0, 0.0, 0.94), "V6ActiveParry"),
            OptionSpec("B", 4, (1.0, 0.0), "V6CircularCounterParry"),
            OptionSpec("B", 7, (0.75, 0.92), "V6LowInvitationParry"),
            OptionSpec("B", 10, (1.0, 0.94), "V6LowLineSweepParry"),
            OptionSpec("B", 11, (1.0, 0.94), "V6ExtendedCounterParry"),
            OptionSpec("B", 14, (1.0, 0.90), "V8CounterTimeParry"),
            OptionSpec("A", 1, (-0.04, 0.0, 0.22), "V6PullShort"),
            OptionSpec("B", 12, (1.0, 0.82), "V6CounterBindOut"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    TacticalSkillSpec(
        local_id=15,
        name="SiklosiSecondIntentionRiposte",
        archetype="SiklosiBot",
        base_loadout=_SIKLOSI_LOADOUT,
        base_stats_60=_SIKLOSI_STATS,
        dist_lo=1.75,
        dist_hi=2.65,
        max_decisions=18,
        is_defensive=False,
        options=(
            OptionSpec("B", 14, (-1.0, 0.90), "V8CounterTimeParry"),
            OptionSpec("C", 1, (-0.06, 0.0, 0.95), "V6PrecisionThrust"),
            OptionSpec("C", 8, (0.0, 0.12), "V6EpeeHandPick"),
            OptionSpec("B", 10, (1.0, 0.92), "V6LowLineSweepParry"),
            OptionSpec("B", 2, (1.0, 0.90), "V6OppositionBind"),
            OptionSpec("C", 0, (1.0, -0.05, 0.0), "V6FeintDisengage"),
            OptionSpec("C", 13, (1.0, -0.08), "V6FalseBeatBait"),
            OptionSpec("ATOM", ATOM_LUNGE_FOOT, label="LungeFoot"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
)


if __name__ == "__main__":
    train_weapon_tactics(Weapon.EPEE, EPEE_V81_TACTICAL_SKILLS, "checkpoints/tactics_v8_1_epee", v6_mode=True)
