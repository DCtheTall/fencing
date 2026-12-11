#!/usr/bin/env python3
"""v10 Épée 8-Olympian Tactical RL Trainer (16 skills: v10 Lateral Leap Micro-Skills + Perception Delay)."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import Weapon
from rl_skills.tactics_v5_common import OptionSpec, TacticalSkillSpec, train_weapon_tactics
from rl_skills.tactics_v8_1_epee_rl import EPEE_V81_TACTICAL_SKILLS

_BOND = OptionSpec("A", 11, (2.30, 0.70), "V10BondEnArriere")
_FWD_LEAP = OptionSpec("A", 12, (0.05, 0.92), "V10ForwardMomentumLeap")
_TEMPO_LEAP = OptionSpec("A", 13, (-1.0, 0.80), "V10LeapTempoBreak")

_sk = list(EPEE_V81_TACTICAL_SKILLS)

for idx, slot, opt in [
    (0, 1, _TEMPO_LEAP),   # Kano Snipe: CheckFwd -> LeapTempoBreak
    (1, 9, _BOND),         # Kano Def: RetreatGuard -> BondEnArriere
    (3, 8, _FWD_LEAP),     # Borel Ambush: CheckFwd -> ForwardMomentumLeap
    (4, 0, _FWD_LEAP),     # Limardo HighFeint: CheckFwd -> ForwardMomentumLeap
    (5, 0, _BOND),         # Limardo Trap: V6MicroSpacing -> BondEnArriere
    (6, 2, _FWD_LEAP),     # Cannone Fleche: CheckFwd -> ForwardMomentumLeap
    (7, 9, _BOND),         # Cannone Def: RetreatGuard -> BondEnArriere
    (8, 9, _BOND),         # Kong Def: RetreatGuard -> BondEnArriere
    (9, 9, _TEMPO_LEAP),   # Kong Surge: CheckBack -> LeapTempoBreak
    (10, 8, _FWD_LEAP),    # Park Piston: AdvanceGuard -> ForwardMomentumLeap
    (12, 9, _FWD_LEAP),    # Mallo March: CheckFwd -> ForwardMomentumLeap
    (14, 8, _BOND),        # Siklosi Fortress: CheckBack -> BondEnArriere
    (15, 9, _TEMPO_LEAP),  # Siklosi Riposte: RetreatGuard -> LeapTempoBreak
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

EPEE_V10_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.EPEE, EPEE_V10_TACTICAL_SKILLS, "checkpoints/tactics_v10_epee", v6_mode=True)
