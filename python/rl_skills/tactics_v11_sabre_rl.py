#!/usr/bin/env python3
"""v11 Sabre 8-Olympian Tactical RL Trainer (16 skills: Asymmetric Critic + 2D Perspective + Hand-Pullback March & Search)."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import Weapon
from rl_skills.tactics_v5_common import OptionSpec, TacticalSkillSpec, train_weapon_tactics
from rl_skills.tactics_v10_sabre_rl import SABRE_V10_TACTICAL_SKILLS

_LOOM = OptionSpec("A", 14, (1.0, 0.05), "V11StanceLoomFeint")
_SEARCH = OptionSpec("B", 16, (1.0, 0.80), "V11BladeSearchRange")
_HI_ABS = OptionSpec("C", 19, (1.0, 0.05), "V11HighLineAbsence")
_PULL_MARCH = OptionSpec("C", 20, (0.75, 0.05), "V11HandPullbackMarch")

_sk = list(SABRE_V10_TACTICAL_SKILLS)

for idx, slot, opt in [
    (0, 7, _PULL_MARCH),  # Oh Box: Oh Sanguk hand-pullback tempo march!
    (2, 7, _LOOM),        # Szilagyi PullShort: stance-height loom feint
    (3, 6, _SEARCH),      # Szilagyi AntiBox: blade search rangefinder
    (4, 7, _SEARCH),      # Bazadze BoxWall: blade search rangefinder
    (5, 6, _PULL_MARCH),  # Bazadze March: hand-pullback tempo march
    (6, 6, _HI_ABS),      # Dershwitz Whip: high-line absence conceal
    (8, 7, _HI_ABS),      # Heathcock Box: high-line absence conceal
    (9, 7, _PULL_MARCH),  # Heathcock Counter: hand-pullback tempo march
    (10, 7, _SEARCH),     # Samele CounterTime: blade search rangefinder
    (12, 7, _SEARCH),     # Apithy Pull: blade search rangefinder
    (13, 7, _HI_ABS),     # Apithy Riposte: high-line absence conceal
    (14, 7, _PULL_MARCH), # Kharlan Blitz: hand-pullback tempo march
    (15, 7, _LOOM),       # Kharlan BrokenTime: stance-height loom feint
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

SABRE_V11_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.SABRE, SABRE_V11_TACTICAL_SKILLS, "checkpoints/tactics_v11_sabre", v6_mode=True)
