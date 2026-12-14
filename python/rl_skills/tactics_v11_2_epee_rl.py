#!/usr/bin/env python3
"""v11.2 Épée Human-Hardened Patient Line-Sniper + Advancing Beat Entry Tactical RL Trainer (18 skills)."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import Weapon
from rl_skills.tactics_v5_common import (
    OptionSpec,
    TacticalSkillSpec,
    train_weapon_tactics,
)
from rl_skills.tactics_v11_1_epee_rl import EPEE_V111_TACTICAL_SKILLS

_SNIPE = OptionSpec("C", 23, (1.0, 0.0), "V112PatientLineSnipe")
_BEAT_ENTRY = OptionSpec("B", 18, (1.0, 0.85), "V112AdvancingBeatEntry")

_sk = list(EPEE_V111_TACTICAL_SKILLS)

# Give learned #59 Patient_Open_Line_Snipe to calm/distance/line-control Epeeists (curbs double-touch rushing),
# and give learned #60 Advancing_Beat_Clear_Entry to entry/pressure Epeeists so they clear a sniper's line before closing!
for idx, slot, opt in [
    (0, 9, _SNIPE),       # Kano Snipe: neural PatientLineSnipe
    (3, 8, _BEAT_ENTRY),  # Borel Ambush: AdvancingBeatEntry
    (4, 9, _SNIPE),       # Limardo Snipe: neural PatientLineSnipe
    (6, 8, _BEAT_ENTRY),  # Cannone Fleche: AdvancingBeatEntry
    (8, 9, _SNIPE),       # Kong Absorb Trap: neural PatientLineSnipe
    (9, 8, _BEAT_ENTRY),  # Kong Surge: AdvancingBeatEntry (clear tall sniper's blade!)
    (10, 8, _BEAT_ENTRY), # Park Piston: AdvancingBeatEntry
    (14, 9, _SNIPE),      # Siklosi Geometric Fortress: neural PatientLineSnipe
    (16, 8, _BEAT_ENTRY), # Nadi Filo Legatura: AdvancingBeatEntry
    (17, 9, _SNIPE),      # Nadi Tempo Arresto: neural PatientLineSnipe
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

EPEE_V112_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.EPEE, EPEE_V112_TACTICAL_SKILLS, "checkpoints/tactics_v11_2_league_epee", v6_mode=True)
