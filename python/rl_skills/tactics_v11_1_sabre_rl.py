#!/usr/bin/env python3
"""v11.1 Sabre 9-Competitor Tactical RL Trainer (18 skills: 8 Modern Olympians + Nedo Nadi Neo-Classical Spoiler)."""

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
from rl_skills.tactics_v11_sabre_rl import SABRE_V11_TACTICAL_SKILLS

_FILO = OptionSpec("C", 21, (1.0, 0.02), "V111FiloOpposition")
_MOLINELLO = OptionSpec("C", 22, (1.0, 0.5), "V111MolinelloCut")
_ARRESTO = OptionSpec("B", 17, (1.0, 0.02), "V111TempoArresto")
_SEARCH = OptionSpec("B", 16, (1.0, 0.80), "V11BladeSearchRange")
_PULL_MARCH = OptionSpec("C", 20, (0.75, 0.05), "V11HandPullbackMarch")
_BOND = OptionSpec("A", 11, (2.30, 0.70), "V10BondEnArriere")
_FWD_LEAP = OptionSpec("A", 12, (0.05, 0.92), "V10ForwardMomentumLeap")

_sk = list(SABRE_V11_TACTICAL_SKILLS)

# Distribute neo-classical Sabre skills to modern Olympians whose style uses them
for idx, slot, opt in [
    (1, 6, _MOLINELLO), # Oh CompoundFinish: Molinello compound cut
    (2, 6, _ARRESTO),   # Szilagyi PullShort: Tempo Arresto stop-cut/thrust
    (3, 5, _MOLINELLO), # Szilagyi AntiBox: Molinello circular cut
    (5, 5, _FILO),      # Bazadze March: Filo opposition blade-take finish
    (6, 5, _MOLINELLO), # Dershwitz Whip: Molinello compound cut
    (11, 6, _ARRESTO),  # Samele Point (Italian school): Tempo Arresto
    (12, 6, _ARRESTO),  # Apithy Pull: Tempo Arresto
    (14, 6, _MOLINELLO),# Kharlan Blitz: Molinello compound cut
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

# #9 Nedo Nadi (1.88m, R, Firm Italian Sabre) — Sciabola Italiana (Point + Molinello + Classical Parata)
_NADI_SABRE_STATS = (11, 9, 12, 11, 9, 8)
_NADI_SABRE_LOADOUT = Loadout(
    weapon=Weapon.SABRE,
    left_handed=False,
    french_grip=False,
    firmness=BladeFirmness.FIRM,
    rest_arc_cm=0.0,
    stats=FencerStats.from_60pt(*_NADI_SABRE_STATS),
    height_m=1.88,
    shoe_color=(0.85, 0.70, 0.20),
)

SABRE_V111_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk) + (
    TacticalSkillSpec(
        local_id=16,
        name="NadiSciabolaMolinelloPoint",
        archetype="NadiBot",
        base_loadout=_NADI_SABRE_LOADOUT,
        base_stats_60=_NADI_SABRE_STATS,
        dist_lo=2.10,
        dist_hi=3.20,
        max_decisions=18,
        is_defensive=False,
        options=(
            _MOLINELLO,
            OptionSpec("C", 15, (0.05, 0.92), "V6SabrePointThrust"),
            _FILO,
            OptionSpec("C", 4, (0.33, 0.0), "V6EdgeCut"),
            OptionSpec("A", 2, (0.90, 0.0), "V6BoxLaunch"),
            OptionSpec("B", 1, (1.0, 0.90), "V6BladeBeat"),
            _PULL_MARCH,
            OptionSpec("C", 12, (0.90, 0.0), "V6AttackInPrep"),
            _FWD_LEAP,
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, (), "AdvanceGuard"),
        ),
    ),
    TacticalSkillSpec(
        local_id=17,
        name="NadiSciabolaParataArresto",
        archetype="NadiBot",
        base_loadout=_NADI_SABRE_LOADOUT,
        base_stats_60=_NADI_SABRE_STATS,
        dist_lo=1.95,
        dist_hi=2.95,
        max_decisions=18,
        is_defensive=True,
        options=(
            _ARRESTO,
            OptionSpec("B", 0, (1.0, 0.0, 0.95), "V6ActiveParry"),
            OptionSpec("B", 4, (1.0, 0.0), "V6CircularParry"),
            OptionSpec("A", 1, (0.0, 0.0, 0.22), "V6PullShort"),
            OptionSpec("B", 14, (1.0, 0.92), "V8CounterTimeParry"),
            OptionSpec("B", 3, (0.90, 0.05), "V6PointInLine"),
            _SEARCH,
            OptionSpec("C", 15, (0.05, 0.92), "V6SabrePointThrust"),
            _BOND,
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, (), "RetreatGuard"),
        ),
    ),
)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.SABRE, SABRE_V111_TACTICAL_SKILLS, "checkpoints/tactics_v11_1_sabre", v6_mode=True)
