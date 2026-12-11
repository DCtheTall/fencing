#!/usr/bin/env python3
"""v9.2 Foil 8-Olympian Tactical RL Trainer (16 skills: Anti-Loop Defensive Hygiene).

v9.2 Foil fixes over v9.1 (from full 8-bot DE audit):
  - sk3  CheungPocketBreakoutCounter (DEF): V6InfightingPrimeQuinte -> V6LowInvitationParry (fixes 75% infight spam)
  - sk5  KieferClosePocketInfight    (DEF): V6CrashInJam            -> V6PullShort (no jamming into RoW)
  - sk8  BianchiFrogmanDuckVoid      (DEF): V6CrashInJam/V6BladeBeat -> V6ActiveParry/V6CircularParry
  - sk10 MassialasSouthpawMisura     (DEF): V6PrecisionThrust       -> V6LowInvitationParry (fixes 76% counterattack loop)
  - sk15 ShikineExplosiveFlickCounter(DEF): V6AttackInPrep          -> V6ExtendedCounterParry (fixes 87% AttackInPrep spam)
"""

from __future__ import annotations

from dataclasses import replace as dc_replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import Weapon
from rl_skills.tactics_v5_common import OptionSpec, TacticalSkillSpec, train_weapon_tactics
from rl_skills.tactics_v8_2_foil_rl import FOIL_V82_TACTICAL_SKILLS

_sk = list(FOIL_V82_TACTICAL_SKILLS)

# sk3 (Cheung defense): swap V6InfightingPrimeQuinte -> V6LowInvitationParry
_o3 = list(_sk[3].options)
_o3[5] = OptionSpec("B", 7, (0.75, 0.9), "V6LowInvitationParry")
_sk[3] = dc_replace(_sk[3], options=tuple(_o3))

# sk5 (Kiefer defense): swap V6CrashInJam -> V6PullShort
_o5 = list(_sk[5].options)
_o5[0] = OptionSpec("A", 1, (-0.04, 0.0, 0.22), "V6PullShort")
_sk[5] = dc_replace(_sk[5], options=tuple(_o5))

# sk8 (Bianchi defense): give Bianchi real classical parries alongside Frogman duck-void
_o8 = list(_sk[8].options)
_o8[4] = OptionSpec("B", 0, (1.0, 0.0, 0.92), "V6ActiveParry")
_o8[7] = OptionSpec("B", 4, (1.0, 0.0), "V6CircularParry")
_sk[8] = dc_replace(_sk[8], options=tuple(_o8))

# sk10 (Massialas defense): swap V6PrecisionThrust -> V6LowInvitationParry (eliminates trailing counterattack loop)
_o10 = list(_sk[10].options)
_o10[6] = OptionSpec("B", 7, (0.75, 0.9), "V6LowInvitationParry")
_sk[10] = dc_replace(_sk[10], options=tuple(_o10))

# sk15 (Shikine defense): swap V6AttackInPrep -> V6ExtendedCounterParry (eliminates 87% AttackInPrep spam)
_o15 = list(_sk[15].options)
_o15[6] = OptionSpec("B", 11, (1.0, 0.92), "V6ExtendedCounterParry")
_sk[15] = dc_replace(_sk[15], options=tuple(_o15))

FOIL_V92_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.FOIL, FOIL_V92_TACTICAL_SKILLS, "checkpoints/tactics_v9_2_foil", v6_mode=True)
