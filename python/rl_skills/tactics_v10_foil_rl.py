#!/usr/bin/env python3
"""v10 Foil 8-Olympian Tactical RL Trainer (16 skills: v9.2 Anti-Loop Hygiene + v10 Lateral Leaps + Perception Delay)."""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import Weapon
from rl_skills.tactics_v5_common import OptionSpec, TacticalSkillSpec, train_weapon_tactics
from rl_skills.tactics_v9_2_foil_rl import FOIL_V92_TACTICAL_SKILLS

_BOND = OptionSpec("A", 11, (2.30, 0.70), "V10BondEnArriere")
_FWD_LEAP = OptionSpec("A", 12, (0.05, 0.92), "V10ForwardMomentumLeap")
_TEMPO_LEAP = OptionSpec("A", 13, (-1.0, 0.80), "V10LeapTempoBreak")

_sk = list(FOIL_V92_TACTICAL_SKILLS)

# Strictly preserve Foil OFF/DEF separation: defensive skills ONLY get V10BondEnArriere!
for idx, slot, opt in [
    (0, 1, _FWD_LEAP),     # Foconi OFF: CheckFwd -> ForwardMomentumLeap
    (1, 9, _BOND),         # Foconi DEF: RetreatGuard -> BondEnArriere
    (2, 1, _FWD_LEAP),     # Cheung OFF: CheckFwd -> ForwardMomentumLeap
    (3, 0, _BOND),         # Cheung DEF: RetreatBreakout -> BondEnArriere
    (4, 2, _FWD_LEAP),     # Kiefer OFF: CheckFwd -> ForwardMomentumLeap
    (5, 9, _BOND),         # Kiefer DEF: RetreatGuard -> BondEnArriere
    (6, 9, _BOND),         # Choupenitch DEF: RetreatGuard/CheckBack -> BondEnArriere
    (7, 1, _TEMPO_LEAP),   # Choupenitch OFF: CheckFwd -> LeapTempoBreak
    (8, 9, _BOND),         # Bianchi DEF: RetreatGuard -> BondEnArriere
    (9, 8, _FWD_LEAP),     # Bianchi OFF: CheckFwd -> ForwardMomentumLeap
    (10, 9, _BOND),        # Massialas DEF: CheckBack -> BondEnArriere
    (11, 8, _TEMPO_LEAP),  # Massialas OFF: AdvanceGuard -> LeapTempoBreak
    (12, 8, _FWD_LEAP),    # Errigo OFF: AdvanceGuard -> ForwardMomentumLeap
    (13, 9, _BOND),        # Errigo DEF: RetreatGuard -> BondEnArriere
    (14, 5, _TEMPO_LEAP),  # Shikine OFF: BalestraBurst -> LeapTempoBreak (anti-blitz tempo reset)
    (14, 8, _FWD_LEAP),    # Shikine OFF: CheckFwd -> ForwardMomentumLeap
    (15, 8, _BOND),        # Shikine DEF: CheckBack -> BondEnArriere
    (15, 9, OptionSpec("B", 7, (0.75, 0.90), "V6LowInvitationParry")),  # Shikine DEF: RetreatGuard -> LowInvitationParry
]:
    opts = list(_sk[idx].options)
    opts[slot] = opt
    _sk[idx] = dc_replace(_sk[idx], options=tuple(opts))

FOIL_V10_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.FOIL, FOIL_V10_TACTICAL_SKILLS, "checkpoints/tactics_v10_foil", v6_mode=True)
