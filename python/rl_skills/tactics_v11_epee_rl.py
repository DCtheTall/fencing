#!/usr/bin/env python3
"""v11 Épée 8-Olympian Tactical RL Trainer (16 skills: Asymmetric Critic + 2D Perspective + v11 Perceptual Skills)."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import Weapon
from rl_skills.tactics_v5_common import OptionSpec, TacticalSkillSpec, train_weapon_tactics
from rl_skills.tactics_v10_epee_rl import EPEE_V10_TACTICAL_SKILLS

_LOOM = OptionSpec("A", 14, (1.0, 0.05), "V11StanceLoomFeint")
_SEARCH = OptionSpec("B", 16, (1.0, 0.80), "V11BladeSearchRange")
_HI_ABS = OptionSpec("C", 19, (1.0, 0.05), "V11HighLineAbsence")

_sk = list(EPEE_V10_TACTICAL_SKILLS)

for idx, slot, opt in [
    (0, 7, _LOOM),     # Kano Snipe: stance-height loom feint
    (1, 7, _SEARCH),   # Kano Def: tactile blade search rangefinder
    (2, 8, _SEARCH),   # Borel Bind: blade search rangefinder
    (3, 7, _HI_ABS),   # Borel Ambush: high-line absence
    (4, 7, _LOOM),     # Limardo HighFeint: stance-height loom feint
    (5, 7, _SEARCH),   # Limardo Trap: blade search rangefinder
    (6, 7, _HI_ABS),   # Cannone Fleche: high-line absence
    (8, 7, _SEARCH),   # Kong Def: blade search rangefinder
    (10, 7, _LOOM),    # Park Piston: stance-height loom feint
    (12, 7, _HI_ABS),  # Mallo March: high-line absence
    (14, 7, _SEARCH),  # Siklosi Fortress: blade search rangefinder
    (15, 7, _LOOM),    # Siklosi Riposte: stance-height loom feint
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

EPEE_V11_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.EPEE, EPEE_V11_TACTICAL_SKILLS, "checkpoints/tactics_v11_epee", v6_mode=True)
