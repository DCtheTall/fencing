#!/usr/bin/env python3
"""v11.2 Foil Human-Hardened Advancing Beat Entry Tactical RL Trainer (18 skills)."""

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
from rl_skills.tactics_v11_1_foil_rl import FOIL_V111_TACTICAL_SKILLS

_BEAT_ENTRY = OptionSpec("B", 18, (1.0, 0.85), "V112AdvancingBeatEntry")

_sk = list(FOIL_V111_TACTICAL_SKILLS)

# Give OFF Foilists neural #60 AdvancingBeatEntry to clear a tall left-handed sniper's blade seamlessly at 15 Hz,
# while preserving all DEF Foilists' BondEnArriere/RetreatGuard/Parry backbone (no no-RoW defensive snipes in Foil).
for idx, slot, opt in [
    (2, 7, _BEAT_ENTRY),  # Cheung OFF: AdvancingBeatEntry
    (4, 7, _BEAT_ENTRY),  # Kiefer OFF: AdvancingBeatEntry (clear tall sniper's blade before collapsing!)
    (9, 8, _BEAT_ENTRY),  # Bianchi OFF: AdvancingBeatEntry
    (12, 8, _BEAT_ENTRY), # Errigo OFF: AdvancingBeatEntry
    (16, 8, _BEAT_ENTRY), # Nadi OFF: AdvancingBeatEntry
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

FOIL_V112_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.FOIL, FOIL_V112_TACTICAL_SKILLS, "checkpoints/tactics_v11_2_league_foil", v6_mode=True)
