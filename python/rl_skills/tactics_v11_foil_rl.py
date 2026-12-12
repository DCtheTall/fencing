#!/usr/bin/env python3
"""v11 Foil 8-Olympian Tactical RL Trainer (16 skills: Asymmetric Critic + 2D Perspective + High-Line Absence & Search)."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import Weapon
from rl_skills.tactics_v5_common import OptionSpec, TacticalSkillSpec, train_weapon_tactics
from rl_skills.tactics_v10_foil_rl import FOIL_V10_TACTICAL_SKILLS

_LOOM = OptionSpec("A", 14, (1.0, 0.05), "V11StanceLoomFeint")
_SEARCH = OptionSpec("B", 16, (1.0, 0.80), "V11BladeSearchRange")
_HI_ABS = OptionSpec("C", 19, (1.0, 0.05), "V11HighLineAbsence")
_PULL_MARCH = OptionSpec("C", 20, (0.75, 0.05), "V11HandPullbackMarch")

_sk = list(FOIL_V10_TACTICAL_SKILLS)

# Strictly preserve Foil OFF/DEF separation: DEF gets _SEARCH (tactile rangefinder); OFF gets _HI_ABS/_PULL_MARCH/_LOOM!
for idx, slot, opt in [
    (0, 7, _PULL_MARCH),  # Foconi OFF: hand-pullback tempo march
    (1, 7, _SEARCH),      # Foconi DEF: blade search rangefinder
    (2, 7, _HI_ABS),      # Cheung OFF: high-line absence conceal
    (4, 7, _HI_ABS),      # Kiefer OFF: high-line absence conceal
    (5, 7, _SEARCH),      # Kiefer DEF: blade search rangefinder
    (6, 7, _SEARCH),      # Choupenitch DEF: blade search rangefinder
    (7, 7, _HI_ABS),      # Choupenitch OFF: high-line absence conceal
    (9, 7, _LOOM),        # Bianchi OFF: stance-height loom feint
    (10, 7, _SEARCH),     # Massialas DEF: blade search rangefinder
    (11, 7, _PULL_MARCH), # Massialas OFF: hand-pullback tempo march
    (12, 7, _PULL_MARCH), # Errigo OFF: hand-pullback tempo march
    (13, 7, _SEARCH),     # Errigo DEF: blade search rangefinder
    (14, 7, _HI_ABS),     # Shikine OFF: high-line absence conceal
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

FOIL_V11_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.FOIL, FOIL_V11_TACTICAL_SKILLS, "checkpoints/tactics_v11_foil", v6_mode=True)
