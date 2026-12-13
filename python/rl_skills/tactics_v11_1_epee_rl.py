#!/usr/bin/env python3
"""v11.1 Épée 9-Competitor Tactical RL Trainer (18 skills: 8 Modern Olympians + Nedo Nadi Neo-Classical Spoiler)."""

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
    ATOM_RETREAT_GUARD,
    OptionSpec,
    TacticalSkillSpec,
    train_weapon_tactics,
)
from rl_skills.tactics_v11_epee_rl import EPEE_V11_TACTICAL_SKILLS

_FILO = OptionSpec("C", 21, (1.0, 0.02), "V111FiloOpposition")
_ARRESTO = OptionSpec("B", 17, (1.0, 0.02), "V111TempoArresto")
_SEARCH = OptionSpec("B", 16, (1.0, 0.80), "V11BladeSearchRange")
_BOND = OptionSpec("A", 11, (2.30, 0.70), "V10BondEnArriere")
_FWD_LEAP = OptionSpec("A", 12, (0.05, 0.92), "V10ForwardMomentumLeap")

_sk = list(EPEE_V11_TACTICAL_SKILLS)

# Distribute neo-classical skills to modern Épéeists whose real-world style uses them
for idx, slot, opt in [
    (1, 6, _ARRESTO),  # Kano Def: Tempo Arresto opposition stop-hit
    (2, 6, _FILO),     # Borel Bind: Filo opposition glide thrust
    (5, 6, _ARRESTO),  # Limardo Trap: Tempo Arresto stop-hit
    (9, 6, _FILO),     # Kong Surge: Filo opposition glide
    (12, 6, _FILO),    # Mallo March: Filo opposition glide
    (15, 6, _ARRESTO), # Siklosi Riposte: Tempo Arresto stop-hit
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

# #9 Nedo Nadi (1.88m, R, Firm Italian blade) — Self-taught Spada da Terreno neo-classical duelist
_NADI_EPEE_STATS = (12, 7, 11, 11, 10, 9)
_NADI_EPEE_LOADOUT = Loadout(
    weapon=Weapon.EPEE,
    left_handed=False,
    french_grip=False,
    firmness=BladeFirmness.FIRM,
    rest_arc_cm=0.0,
    stats=FencerStats.from_60pt(*_NADI_EPEE_STATS),
    height_m=1.88,
    shoe_color=(0.85, 0.70, 0.20),
)

EPEE_V111_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk) + (
    TacticalSkillSpec(
        local_id=16,
        name="NadiSpadaFiloLegatura",
        archetype="NadiBot",
        base_loadout=_NADI_EPEE_LOADOUT,
        base_stats_60=_NADI_EPEE_STATS,
        dist_lo=1.85,
        dist_hi=2.75,
        max_decisions=18,
        is_defensive=False,
        options=(
            _FILO,
            OptionSpec("B", 2, (1.0, 0.90), "V6OppositionBind"),
            OptionSpec("B", 5, (1.0, 1.0), "V6PriseDeFer"),
            OptionSpec("C", 0, (1.0, -0.04, 0.0), "V6FeintDisengage"),
            OptionSpec("C", 1, (-0.04, 0.0, 0.94), "V6PrecisionThrust"),
            OptionSpec("C", 12, (0.90, 0.0), "V6AttackInPrep"),
            _SEARCH,
            _ARRESTO,
            _FWD_LEAP,
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, (), "AdvanceGuard"),
        ),
    ),
    TacticalSkillSpec(
        local_id=17,
        name="NadiSpadaTempoArresto",
        archetype="NadiBot",
        base_loadout=_NADI_EPEE_LOADOUT,
        base_stats_60=_NADI_EPEE_STATS,
        dist_lo=1.75,
        dist_hi=2.65,
        max_decisions=18,
        is_defensive=True,
        options=(
            _ARRESTO,
            OptionSpec("B", 14, (1.0, 0.92), "V8CounterTimeParry"),
            OptionSpec("B", 0, (1.0, 0.0, 0.95), "V6ActiveParry"),
            OptionSpec("B", 4, (1.0, 0.0), "V6CircularParry"),
            OptionSpec("B", 9, (1.0, -0.04), "V6OppositionShield"),
            OptionSpec("A", 4, (1.0, -0.14, 0.0), "V6EsquiveVoid"),
            _SEARCH,
            OptionSpec("B", 3, (0.90, 0.02), "V6PointInLine"),
            _BOND,
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, (), "RetreatGuard"),
        ),
    ),
)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.EPEE, EPEE_V111_TACTICAL_SKILLS, "checkpoints/tactics_v11_1_epee", v6_mode=True)
