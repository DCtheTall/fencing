#!/usr/bin/env python3
"""v11.1 Foil 9-Competitor Tactical RL Trainer (18 skills: 8 Modern Olympians + Nedo Nadi Neo-Classical Spoiler)."""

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
from rl_skills.tactics_v11_foil_rl import FOIL_V11_TACTICAL_SKILLS

_FILO = OptionSpec("C", 21, (1.0, 0.02), "V111FiloOpposition")
_ARRESTO = OptionSpec("B", 17, (1.0, 0.02), "V111TempoArresto")
_SEARCH = OptionSpec("B", 16, (1.0, 0.80), "V11BladeSearchRange")
_HI_ABS = OptionSpec("C", 19, (1.0, 0.05), "V11HighLineAbsence")
_PULL_MARCH = OptionSpec("C", 20, (0.75, 0.05), "V11HandPullbackMarch")
_BOND = OptionSpec("A", 11, (2.30, 0.70), "V10BondEnArriere")
_FWD_LEAP = OptionSpec("A", 12, (0.05, 0.92), "V10ForwardMomentumLeap")

_sk = list(FOIL_V11_TACTICAL_SKILLS)

# Strictly preserve Foil OFF/DEF separation: OFF gets _FILO, DEF gets _ARRESTO!
for idx, slot, opt in [
    (0, 6, _FILO),     # Foconi OFF (Italian school): Filo opposition glide
    (1, 6, _ARRESTO),  # Foconi DEF: Tempo Arresto opposition stop-hit
    (6, 6, _ARRESTO),  # Choupenitch DEF: Tempo Arresto opposition stop-hit
    (10, 6, _ARRESTO), # Massialas DEF: Tempo Arresto opposition stop-hit
    (11, 6, _FILO),    # Massialas OFF: Filo opposition glide
    (12, 6, _FILO),    # Errigo OFF (Italian school): Filo opposition glide
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

# #9 Nedo Nadi (1.88m, R, Firm Italian Foil) — Scuola Italiana neo-classical master
_NADI_FOIL_STATS = (12, 8, 11, 11, 10, 8)
_NADI_FOIL_LOADOUT = Loadout(
    weapon=Weapon.FOIL,
    left_handed=False,
    french_grip=False,
    firmness=BladeFirmness.FIRM,
    rest_arc_cm=0.0,
    stats=FencerStats.from_60pt(*_NADI_FOIL_STATS),
    height_m=1.88,
    shoe_color=(0.85, 0.70, 0.20),
)

FOIL_V111_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk) + (
    TacticalSkillSpec(
        local_id=16,
        name="NadiScuolaTempoMarch",
        archetype="NadiBot",
        base_loadout=_NADI_FOIL_LOADOUT,
        base_stats_60=_NADI_FOIL_STATS,
        dist_lo=1.90,
        dist_hi=2.85,
        max_decisions=18,
        is_defensive=False,
        options=(
            _FILO,
            OptionSpec("C", 14, (1.0, 0.90), "V6CouleGlide"),
            OptionSpec("B", 1, (1.0, 0.92), "V6BladeBeat"),
            OptionSpec("C", 0, (1.0, -0.04, 0.0), "V6FeintDisengage"),
            OptionSpec("C", 1, (-0.04, 0.0, 0.94), "V6PrecisionThrust"),
            OptionSpec("C", 12, (0.90, 0.0), "V6AttackInPrep"),
            _HI_ABS,
            _PULL_MARCH,
            _FWD_LEAP,
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, (), "AdvanceGuard"),
        ),
    ),
    TacticalSkillSpec(
        local_id=17,
        name="NadiScuolaParataArresto",
        archetype="NadiBot",
        base_loadout=_NADI_FOIL_LOADOUT,
        base_stats_60=_NADI_FOIL_STATS,
        dist_lo=1.80,
        dist_hi=2.70,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("B", 0, (1.0, 0.0, 0.95), "V6ActiveParry"),
            OptionSpec("B", 4, (1.0, 0.0), "V6CircularParry"),
            OptionSpec("B", 14, (1.0, 0.92), "V8CounterTimeParry"),
            _ARRESTO,
            OptionSpec("A", 4, (1.0, -0.14, 0.0), "V6EsquiveVoid"),
            OptionSpec("B", 10, (1.0, 0.92), "V6LowSweepParry"),
            _SEARCH,
            OptionSpec("B", 3, (0.90, 0.02), "V6PointInLine"),
            _BOND,
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, (), "RetreatGuard"),
        ),
    ),
)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.FOIL, FOIL_V111_TACTICAL_SKILLS, "checkpoints/tactics_v11_1_foil", v6_mode=True)
