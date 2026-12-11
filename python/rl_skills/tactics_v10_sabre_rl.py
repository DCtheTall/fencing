#!/usr/bin/env python3
"""v10 Sabre 8-Olympian Tactical RL Trainer (16 skills: v10 Lateral Leap Micro-Skills + Perception Delay)."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import Weapon
from rl_skills.tactics_v5_common import OptionSpec, TacticalSkillSpec, train_weapon_tactics
from rl_skills.tactics_v8_1_sabre_rl import SABRE_V81_TACTICAL_SKILLS

_BOND = OptionSpec("A", 11, (2.30, 0.70), "V10BondEnArriere")
_FWD_LEAP = OptionSpec("A", 12, (0.05, 0.92), "V10ForwardMomentumLeap")
_TEMPO_LEAP = OptionSpec("A", 13, (-1.0, 0.80), "V10LeapTempoBreak")
_PIL = OptionSpec("B", 3, (0.90, 0.05), "V6PointInLine")

_sk = list(SABRE_V81_TACTICAL_SKILLS)

for idx, slot, opt in [
    (0, 3, _FWD_LEAP),     # Oh Box: CheckFwd -> ForwardMomentumLeap
    (2, 1, _BOND),         # Szilagyi PullShort: CheckBack -> BondEnArriere
    (3, 7, _TEMPO_LEAP),   # Szilagyi AntiBox: CheckFwd -> LeapTempoBreak
    (5, 7, _FWD_LEAP),     # Bazadze March: AdvanceGuard -> ForwardMomentumLeap
    (6, 7, _FWD_LEAP),     # Dershwitz Whip: CheckFwd -> ForwardMomentumLeap
    (7, 8, _PIL),          # Dershwitz Counter: RetreatGuard -> PointInLine (stops Sabre leap blitzes)
    (7, 9, _BOND),         # Dershwitz Counter: CheckBack -> BondEnArriere
    (8, 9, _FWD_LEAP),     # Heathcock Box: CheckFwd -> ForwardMomentumLeap
    (10, 3, _PIL),         # Samele CounterTime: LowInvParry -> PointInLine (stops Sabre leap blitzes)
    (10, 9, _BOND),        # Samele CounterTime: CheckBack -> BondEnArriere
    (11, 9, _TEMPO_LEAP),  # Samele Point: CheckBack -> LeapTempoBreak
    (12, 8, _BOND),        # Apithy Pull: CheckBack -> BondEnArriere
    (13, 9, _FWD_LEAP),    # Apithy Riposte: CheckFwd -> ForwardMomentumLeap
    (14, 9, _FWD_LEAP),    # Kharlan Blitz: CheckFwd -> ForwardMomentumLeap
    (15, 8, _BOND),        # Kharlan BrokenTime: CheckBack -> BondEnArriere
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

SABRE_V10_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.SABRE, SABRE_V10_TACTICAL_SKILLS, "checkpoints/tactics_v10_sabre", v6_mode=True)
