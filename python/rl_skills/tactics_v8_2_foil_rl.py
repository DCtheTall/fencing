#!/usr/bin/env python3
"""v8.2 Foil 8-Olympian Tactical RL Trainer (16 skills: strict Offense/Defense RoW separation).

v8.2 upgrades over v8.1:
  - Strict Offense vs. Defense separation: restores defensive parries (B8 InfightingPrimeQuinteParry /
    B4 CircularParry / B13 SwordArmBladeTrap) on defensive Foil skills (sk1 Foconi, sk3 Cheung,
    sk5 Kiefer, sk6 Choupenitch, sk13 Errigo, sk15 Shikine) so Foilists never abandon RoW parries on defense.
  - Moves offensive infighting & burst finishers (C16 OverheadPrimeQuinte, C17 LowSeptimeDuck,
    A8 BalestraBurst, C18 ForwardReprise) cleanly onto the offensive Foil skills!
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
from rl_skills.tactics_v8_1_foil_rl import FOIL_V81_TACTICAL_SKILLS

_sk = list(FOIL_V81_TACTICAL_SKILLS)

# sk1 (Foconi defense): restore B8 InfightingPrimeQuinteParry instead of offensive C16
_o1 = list(_sk[1].options)
_o1[6] = OptionSpec("B", 8, (1.0, -0.05), "V6InfightingPrimeQuinte")
_sk[1] = dc_replace(_sk[1], options=tuple(_o1))

# sk3 (Cheung defense): restore B8 InfightingPrimeQuinteParry instead of offensive C16
_o3 = list(_sk[3].options)
_o3[5] = OptionSpec("B", 8, (1.0, -0.05), "V6InfightingPrimeQuinte")
_sk[3] = dc_replace(_sk[3], options=tuple(_o3))

# sk4 (Kiefer offense): put C16 OverheadPrimeQuinteInfight + A8 Balestra + C18 ForwardReprise on OFFENSE
_o4 = list(_sk[4].options)
_o4[8] = OptionSpec("C", 16, (0.0, -0.10), "V8OverheadPrimeQuinteInfight")
_sk[4] = dc_replace(_sk[4], options=tuple(_o4))

# sk5 (Kiefer defense): restore B8 InfightingPrimeQuinteParry + B0 ActiveParry instead of offensive C16/C17
_o5 = list(_sk[5].options)
_o5[1] = OptionSpec("B", 8, (1.0, -0.05), "V6InfightingPrimeQuinte")
_o5[6] = OptionSpec("B", 0, (1.0, 0.0, 0.92), "V6ActiveParry")
_sk[5] = dc_replace(_sk[5], options=tuple(_o5))

# sk6 (Choupenitch defense): restore B8 InfightingPrimeQuinteParry instead of offensive C16
_o6 = list(_sk[6].options)
_o6[8] = OptionSpec("B", 8, (1.0, -0.05), "V6InfightingPrimeQuinte")
_sk[6] = dc_replace(_sk[6], options=tuple(_o6))

# sk13 (Errigo defense): restore B8 InfightingPrimeQuinteParry instead of offensive C16
_o13 = list(_sk[13].options)
_o13[5] = OptionSpec("B", 8, (1.0, -0.05), "V6InfightingPrimeQuinte")
_sk[13] = dc_replace(_sk[13], options=tuple(_o13))

# sk15 (Shikine defense): restore B0 ActiveParry instead of offensive C17
_o15 = list(_sk[15].options)
_o15[5] = OptionSpec("B", 0, (1.0, 0.0, 0.92), "V6ActiveParry")
_sk[15] = dc_replace(_sk[15], options=tuple(_o15))

FOIL_V82_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = tuple(_sk)

if __name__ == "__main__":
    train_weapon_tactics(Weapon.FOIL, FOIL_V82_TACTICAL_SKILLS, "checkpoints/tactics_v8_2_foil", v6_mode=True)
