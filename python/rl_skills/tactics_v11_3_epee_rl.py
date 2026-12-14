#!/usr/bin/env python3
"""v11.3 Épée Tactical Patience RL Trainer (18 skills, 8.0s max_decisions=40 horizon)."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import Weapon
from rl_skills.tactics_v5_common import (
    TacticalSkillSpec,
    train_weapon_tactics,
)
from rl_skills.tactics_v11_2_epee_rl import EPEE_V112_TACTICAL_SKILLS

# v11.3: Expand Épée Tier-2 episode horizon from 18 decisions (3.6s) to 40 decisions (8.0s)
# so bots can genuinely probe distance, draw reactions, and wait for clean openings instead of rushing.
EPEE_V113_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(
    dc_replace(sk, max_decisions=40) for sk in EPEE_V112_TACTICAL_SKILLS
)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.EPEE, EPEE_V113_TACTICAL_SKILLS, "checkpoints/tactics_v11_3_league_epee", v6_mode=True)
