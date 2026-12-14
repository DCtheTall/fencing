#!/usr/bin/env python3
"""v11.2 Sabre Human-Hardened Advancing Beat Entry Tactical RL Trainer (18 skills)."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import Weapon
from rl_skills.tactics_v5_common import OptionSpec, TacticalSkillSpec, train_weapon_tactics
from rl_skills.tactics_v11_1_sabre_rl import SABRE_V111_TACTICAL_SKILLS

_BEAT_ENTRY = OptionSpec("B", 18, (1.0, 0.85), "V112AdvancingBeatEntry")

_sk = list(SABRE_V111_TACTICAL_SKILLS)

# Give neural #60 AdvancingBeatEntry to Sabre attackers to cleanly sweep Point-in-Line / patient counter-snipers
for idx, slot, opt in [
    (0, 7, _BEAT_ENTRY),  # Oh
    (4, 7, _BEAT_ENTRY),  # Bazadze
    (8, 7, _BEAT_ENTRY),  # Heathcock
    (14, 7, _BEAT_ENTRY), # Kharlan
    (16, 7, _BEAT_ENTRY), # Nadi
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

SABRE_V112_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.SABRE, SABRE_V112_TACTICAL_SKILLS, "checkpoints/tactics_v11_2_league_sabre", v6_mode=True)
