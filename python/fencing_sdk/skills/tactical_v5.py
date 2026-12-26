"""Frozen TorchScript wrappers for the 24 `v5` Archetype Low-Level Strategy RL Skills.

Each `TacticalSkillV5` runs a frozen 5-Hz `TacticalOptionGRU` policy on top of the frozen
`v4.5` neural micro-skills (`V45_*`) and fast vectorized atomic primitives, strictly respecting
the 15 aps `ActionRateLimiter` (`frame_skip=4`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from fencing_sdk.obs import ObservationView
from fencing_sdk.skills.base import Skill, SkillStatus
from fencing_sdk.skills.neural import _compute_kinematic_single, _load_ts_model
from fencing_sdk.skills.neural_v1_v45 import V45_A_CKPT, V45_B_CKPT, V45_C_CKPT
from fencing_sdk.types import Arm, Footwork, GuardLine, Loadout, RawAction, Stance, Weapon
from rl_skills.tactics_v5_common import (
    DECISION_EVERY,
    HID_V45_A,
    HID_V45_B,
    HID_V45_C,
    NUM_OPTIONS,
    NUM_V45_A,
    NUM_V45_B,
    NUM_V45_C,
    _step_atomic_batch,
    adjust_goal_for_handedness,
    encode_loadout_features,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
V5_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v5_epee" / "tactics_v5_epee_policy.ts.pt"
V5_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v5_foil" / "tactics_v5_foil_policy.ts.pt"
V5_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v5_sabre" / "tactics_v5_sabre_policy.ts.pt"
V51_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v5_1_epee" / "tactics_v5_epee_policy.ts.pt"
V51_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v5_1_foil" / "tactics_v5_foil_policy.ts.pt"
V51_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v5_1_sabre" / "tactics_v5_sabre_policy.ts.pt"
V52_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v5_2_epee" / "tactics_v5_epee_policy.ts.pt"
V52_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v5_2_foil" / "tactics_v5_foil_policy.ts.pt"
V52_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v5_2_sabre" / "best_policy.ts.pt"
V6_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v6_league_epee" / "best_policy.ts.pt"
V6_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v6_league_foil" / "best_policy.ts.pt"
V6_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v6_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V61_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v6_1_league_epee" / "best_policy.ts.pt"
V61_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v6_1_league_foil" / "best_policy.ts.pt"
V61_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v6_1_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V7_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v7_league_epee" / "tactics_v6_epee_policy.ts.pt"
V7_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v7_league_foil" / "tactics_v6_foil_policy.ts.pt"
V7_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v7_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V71_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v7_1_league_epee" / "best_policy.ts.pt"
V71_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v7_1_league_foil" / "best_policy.ts.pt"
V71_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v7_1_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V8_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v8_league_epee" / "tactics_v6_epee_policy.ts.pt"
V8_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v8_league_foil" / "tactics_v6_foil_policy.ts.pt"
V8_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v8_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V8_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v8_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V8_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v8_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V8_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v8_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V81_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v8_1_league_epee" / "tactics_v6_epee_policy.ts.pt"
V81_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v8_1_league_foil" / "tactics_v6_foil_policy.ts.pt"
V81_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v8_1_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V81_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v8_1_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V81_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v8_1_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V81_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v8_1_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V82_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v8_2_league_epee" / "tactics_v6_epee_policy.ts.pt"
V82_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v8_2_league_foil" / "tactics_v6_foil_policy.ts.pt"
V82_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v8_2_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V82_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v8_2_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V82_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v8_2_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V82_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v8_2_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V9_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v9_league_epee" / "tactics_v6_epee_policy.ts.pt"
V9_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v9_league_foil" / "tactics_v6_foil_policy.ts.pt"
V9_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v9_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V9_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v9_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V9_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v9_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V9_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v9_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V91_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v9_1_league_epee" / "tactics_v6_epee_policy.ts.pt"
V91_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v9_1_league_foil" / "tactics_v6_foil_policy.ts.pt"
V91_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v9_1_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V91_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v9_1_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V91_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v9_1_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V91_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v9_1_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V92_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v9_2_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V92_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v9_2_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V92_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v9_2_league_foil" / "tactics_v6_foil_policy.ts.pt"
V92_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v9_2_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V10_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v10_league_epee" / "tactics_v6_epee_policy.ts.pt"
V10_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v10_league_foil" / "tactics_v6_foil_policy.ts.pt"
V10_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v10_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V10_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v10_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V10_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v10_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V10_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v10_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V101_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v10_1_league_epee" / "tactics_v6_epee_policy.ts.pt"
V101_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v10_1_league_foil" / "tactics_v6_foil_policy.ts.pt"
V101_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v10_1_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V101_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v10_1_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V101_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v10_1_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V101_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v10_1_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V102_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v10_2_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V102_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v10_2_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V102_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v10_2_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V11_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_league_epee" / "tactics_v6_epee_policy.ts.pt"
V11_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_league_foil" / "tactics_v6_foil_policy.ts.pt"
V11_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V11_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V11_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V11_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V111_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_1_league_epee" / "tactics_v6_epee_policy.ts.pt"
V111_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_1_league_foil" / "tactics_v6_foil_policy.ts.pt"
V111_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_1_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V111_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_1_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V111_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_1_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V111_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_1_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V112_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_2_league_epee" / "tactics_v6_epee_policy.ts.pt"
V112_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_2_league_foil" / "tactics_v6_foil_policy.ts.pt"
V112_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_2_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V112_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_2_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V112_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_2_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V112_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_2_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V113_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_3_league_epee" / "tactics_v6_epee_policy.ts.pt"
V113_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_3_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V114_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_4_league_epee" / "tactics_v6_epee_policy.ts.pt"
V114_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_4_league_foil" / "tactics_v6_foil_policy.ts.pt"
V114_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v11_4_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V114_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_4_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V114_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_4_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V114_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v11_4_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V12_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_league_epee" / "tactics_v6_epee_policy.ts.pt"
V12_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_league_foil" / "tactics_v6_foil_policy.ts.pt"
V12_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V12_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V12_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V12_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V121_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_1_league_epee" / "tactics_v6_epee_policy.ts.pt"
V121_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_1_league_foil" / "tactics_v6_foil_policy.ts.pt"
V121_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_1_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V121_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_1_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V121_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_1_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V121_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_1_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V122_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_2_league_epee" / "tactics_v6_epee_policy.ts.pt"
V122_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_2_league_foil" / "tactics_v6_foil_policy.ts.pt"
V122_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_2_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V122_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_2_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V122_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_2_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V122_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_2_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V123_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_3_league_epee" / "tactics_v6_epee_policy.ts.pt"
V123_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_3_league_foil" / "tactics_v6_foil_policy.ts.pt"
V123_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_3_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V123_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_3_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V123_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_3_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V123_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_3_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V124_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_4_league_epee" / "tactics_v6_epee_policy.ts.pt"
V124_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_4_league_foil" / "tactics_v6_foil_policy.ts.pt"
V124_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v12_4_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V124_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_4_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V124_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_4_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V124_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v12_4_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V131_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v13_1_league_epee" / "tactics_v6_epee_policy.ts.pt"
V131_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v13_1_league_foil" / "tactics_v6_foil_policy.ts.pt"
V131_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v13_1_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V131_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v13_1_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V131_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v13_1_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V131_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v13_1_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V132_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v13_2_league_epee" / "tactics_v6_epee_policy.ts.pt"
V132_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v13_2_league_foil" / "tactics_v6_foil_policy.ts.pt"
V132_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v13_2_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V132_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v13_2_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V132_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v13_2_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V132_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v13_2_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V133_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v13_3_league_epee" / "tactics_v6_epee_policy.ts.pt"
V133_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v13_3_league_foil" / "tactics_v6_foil_policy.ts.pt"
V133_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v13_3_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V133_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v13_3_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V133_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v13_3_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V133_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v13_3_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V140_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v14_0_league_epee" / "tactics_v6_epee_policy.ts.pt"
V140_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v14_0_league_foil" / "tactics_v6_foil_policy.ts.pt"
V140_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v14_0_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V140_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v14_0_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V140_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v14_0_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V140_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v14_0_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V141_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v14_1_league_epee" / "tactics_v6_epee_policy.ts.pt"
V141_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v14_1_league_foil" / "tactics_v6_foil_policy.ts.pt"
V141_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v14_1_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V141_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v14_1_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V141_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v14_1_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V141_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v14_1_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
V142_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v14_2b_league_epee" / "tactics_v6_epee_policy.ts.pt"
V142_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v14_2b_league_foil" / "tactics_v6_foil_policy.ts.pt"
V142_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "tactics_v14_2_league_sabre" / "tactics_v6_sabre_policy.ts.pt"
V142_META_EPEE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v14_2b_league_epee" / "meta_v7_1_epee_policy.ts.pt"
V142_META_FOIL_CKPT = _REPO_ROOT / "checkpoints" / "meta_v14_2b_league_foil" / "meta_v7_1_foil_policy.ts.pt"
V142_META_SABRE_CKPT = _REPO_ROOT / "checkpoints" / "meta_v14_2_league_sabre" / "meta_v7_1_sabre_policy.ts.pt"
_FORCE_CKPT_OVERRIDE: Path | str | None = None
_FORCE_META_CKPT_OVERRIDE: Path | str | None = None
_FORCE_PIL_INTERRUPT: bool = False
_V12_ADAPTER_DIR = _REPO_ROOT / "checkpoints" / "v12_adapters"
_V12_ADAPTER_OVERRIDE: dict[tuple[str, str], Path | str | None] = {}
_ENABLE_V12_ADAPTERS: bool = False


def get_v12_adapter_path(src_weapon: str, dst_weapon: str) -> Path | None:
    if src_weapon == dst_weapon:
        return None
    key = (src_weapon, dst_weapon)
    if key in _V12_ADAPTER_OVERRIDE:
        p = _V12_ADAPTER_OVERRIDE[key]
        return Path(p) if p is not None else None
    if not _ENABLE_V12_ADAPTERS:
        return None
    cand = _V12_ADAPTER_DIR / f"{src_weapon}_to_{dst_weapon}" / "adapter.ts.pt"
    return cand if cand.exists() else None


class _BoutMetaRuntime:
    """Bout-persistent Tier-3 Meta-Transformer runtime state shared across skill switches within a bout."""

    def __init__(self, meta_ckpt: Path, weapon_idx: int, is_sabre: bool) -> None:
        from rl_skills.meta_transformer import BoutSegmentTracker, NUM_META_MODES

        self.model = _load_ts_model(str(meta_ckpt))
        self.meta = _load_meta(meta_ckpt)
        self.weapon_idx = weapon_idx
        self.seg_decs_limit = int(self.meta.get("seg_decs", 15 if is_sabre else 10))  # ~2.0s default; ~1.0s in v10.2
        self.meta_sample_temp: float = 0.45 if (self.seg_decs_limit <= 8 and is_sabre) else 0.0  # v10.2 decoupled sharp Meta sampling for Sabre when Tier-2 temp=0
        self.step_dt = (4 * (2 if is_sabre else 3)) / 60.0
        self.n_layers = int(self.meta.get("cache_layers", self.meta.get("n_layers", 2)))
        self.seq_len = int(self.meta.get("seq_len", 64))
        self.d_model = int(self.meta.get("d_model", 128))
        self.bias_table = np.asarray(self.meta["mode_logit_bias"], dtype=np.float32)  # [S, 5, 10]
        self.mode_temps = np.asarray(self.meta.get("mode_temps", [1.0] * NUM_META_MODES), dtype=np.float32)
        self.gate_levels = np.asarray(self.meta.get("gate_levels", [0.35, 0.70, 1.00]), dtype=np.float32)
        self.v9_mode = bool(self.meta.get("v9_mode", int(self.meta.get("in_dim", 40)) >= 45))

        self.tracker = BoutSegmentTracker(1, weapon_idx, v9_mode=self.v9_mode)
        self.k_cache = torch.zeros(self.n_layers, 1, self.seq_len, self.d_model, dtype=torch.float32)
        self.v_cache = torch.zeros(self.n_layers, 1, self.seq_len, self.d_model, dtype=torch.float32)
        self.kv_mask = torch.zeros(1, self.seq_len, dtype=torch.float32)
        self.neutral_mode: int = min(4, self.bias_table.shape[1] - 1)
        self.active_mode: int = self.neutral_mode
        self.active_gate: float = 1.0
        self.decs_since_meta: int = 999
        self.prev_s1: int = 0
        self.prev_s2: int = 0
        self.prev_time_rem: float = 1.0

    def reset_bout(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.kv_mask.zero_()
        self.tracker.reset_bout(np.array([True]))
        self.active_mode = self.neutral_mode
        self.decs_since_meta = 999
        self.prev_s1 = 0
        self.prev_s2 = 0
        self.prev_time_rem = 1.0

    @torch.no_grad()
    def step_and_get_bias(
        self,
        raw: np.ndarray,
        local_skill_id: int,
        same_handed: bool,
        rng: np.random.Generator,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, float]:
        s1 = int(round(float(raw[64]) * 15.0)) if len(raw) >= 66 else 0
        s2 = int(round(float(raw[65]) * 15.0)) if len(raw) >= 66 else 0
        t_rem = float(raw[45])
        if (s1 < self.prev_s1 or s2 < self.prev_s2) or (s1 == 0 and s2 == 0 and t_rem > self.prev_time_rem + 0.05):
            self.reset_bout()

        touch_happened = (s1 > self.prev_s1) or (s2 > self.prev_s2)
        if touch_happened:
            self.tracker.record_touch_outcome(np.array([s1 > self.prev_s1]), np.array([s2 > self.prev_s2]))
        self.prev_s1, self.prev_s2, self.prev_time_rem = s1, s2, t_rem

        self.tracker.update(raw[None, :])
        self.decs_since_meta += 1

        if touch_happened or self.decs_since_meta >= self.seg_decs_limit:
            arch_idx = np.array([local_skill_id // 2], dtype=np.int64)
            x_m = self.tracker.build_token(raw[None, :], arch_idx, np.array([same_handed], dtype=bool), step_dt=self.step_dt)
            out = self.model(
                torch.from_numpy(x_m), self.k_cache, self.v_cache, self.kv_mask
            )
            if len(out) == 5:
                logits, gate_t, self.k_cache, self.v_cache, self.kv_mask = out
                if gate_t.ndim == 2:
                    g_arr = gate_t[0].numpy().astype(np.float64)
                    if deterministic:
                        g_idx = int(np.argmax(g_arr))
                    else:
                        g_arr -= g_arr.max()
                        gp = np.exp(g_arr)
                        gp /= gp.sum()
                        g_idx = int(rng.choice(len(gp), p=gp))
                    self.active_gate = float(self.gate_levels[g_idx])
                else:
                    self.active_gate = float(gate_t[0].item())
            else:
                logits, self.k_cache, self.v_cache, self.kv_mask = out
                self.active_gate = 1.0
            arr = logits[0].numpy().astype(np.float64)
            if deterministic and self.meta_sample_temp <= 1e-4:
                mode = int(np.argmax(arr))
            elif deterministic:
                z = (arr - arr.max()) / self.meta_sample_temp
                p = np.exp(z)
                p /= p.sum()
                mode = int(rng.choice(len(p), p=p))
            else:
                arr -= arr.max()
                p = np.exp(arr)
                p /= p.sum()
                mode = int(rng.choice(len(p), p=p))
            self.active_mode = mode
            self.tracker.prev_mode[0] = mode
            self.tracker.reset_segment(np.array([True]))
            self.decs_since_meta = 0

        return self.bias_table[local_skill_id, self.active_mode] * self.active_gate, float(self.mode_temps[self.active_mode])


_BOUT_META_RUNTIMES: dict[tuple[int, str], _BoutMetaRuntime] = {}

_META_CACHE: dict[str, dict[str, Any]] = {}


def _load_meta(ckpt_path: Path | str) -> dict[str, Any]:
    p = str(ckpt_path)
    if p not in _META_CACHE:
        meta_path = p.replace("_policy.ts.pt", "_meta.json")
        _META_CACHE[p] = json.loads(Path(meta_path).read_text())
    return _META_CACHE[p]


_FINISHING_LABELS = frozenset({
    "LungeArm",
    "LungeFoot",
    "LungeTorso",
    "SabreCutFlank",
    "SabreCutMask",
    "V45AngledFlick",
    "V45AttackInPrep",
    "V45BoxLaunch",
    "V45CouleGlide",
    "V45CoupeCutOver",
    "V45EdgeCutArc",
    "V45EpeeHandPick",
    "V45FeintDisengage",
    "V45FlecheBurst",
    "V45InfightingPrimeQuinte",
    "V45InfightingRemise",
    "V45LimbStopHit",
    "V45LimbStopHitFoot",
    "V45PrecisionThrust",
    "V45SabreCenterlineThrust",
    "V45SabreWhipOver",
    "V45SkyhookCounter",
    "V45UnderGuardFlick",
    "V6AngledFlick",
    "V6AttackInPrep",
    "V6BoxLaunch",
    "V6CouleGlide",
    "V6CoupeCutOver",
    "V6EdgeCutArc",
    "V6EpeeHandPick",
    "V6FeintDisengage",
    "V6FlecheBurst",
    "V6InfightingRemise",
    "V6LimbStopHit",
    "V6LimbStopHitFoot",
    "V6PrecisionThrust",
    "V6SabreCenterlineThrust",
    "V6SabreWhipOver",
    "V6SkyhookCounter",
    "V6UnderGuardFlick",
    "V8BalestraBurst",
    "V8ForwardRepriseChain",
    "V8OverheadPrimeQuinteInfight",
    "V8OverheadQuinteInfight",
    "V8LowSeptimeDuckInfight",
    "V111FiloOppositionGlide",
    "V111MolinelloCompoundCut",
    "V112PatientLineSnipe",
    "V112AdvancingBeatEntry",
})


class TacticalSkillV5(Skill):
    """Hierarchical 5-Hz tactical skill composing frozen `v4.5` micro-skills & atomic primitives."""

    name: str = "TacticalSkillV5"
    FRAME_SKIP: int = 4

    def __init__(
        self,
        weapon: Weapon,
        local_skill_id: int,
        loadout: Loadout,
        duration_ticks: int = 210,
        ckpt_path: Path | str | None = None,
        meta_ckpt_path: Path | str | None = None,
        abort_on_opp_row: bool = False,
        abort_on_have_row: bool = False,
        urgent_flip: bool = False,
        pil_interrupt: bool = False,
        temperature: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> None:
        super().__init__()
        self.weapon = weapon
        self.weapon_idx = {"epee": 0, "foil": 1, "sabre": 2}[weapon.value]
        self.is_sabre = weapon == Weapon.SABRE
        self.local_skill_id = int(local_skill_id)
        self.loadout = loadout
        self.duration_ticks = max(4, int(duration_ticks))
        self.abort_on_opp_row = bool(abort_on_opp_row)
        self.abort_on_have_row = bool(abort_on_have_row)
        self.urgent_flip = bool(urgent_flip)
        self.temperature = float(temperature)
        self._rng = rng if rng is not None else np.random.default_rng()

        if _FORCE_CKPT_OVERRIDE is not None:
            ckpt_path = _FORCE_CKPT_OVERRIDE
        elif ckpt_path is None:
            ckpt_path = {Weapon.EPEE: V5_EPEE_CKPT, Weapon.FOIL: V5_FOIL_CKPT, Weapon.SABRE: V5_SABRE_CKPT}[weapon]
        self._ckpt_path = Path(ckpt_path)
        self.pil_interrupt = bool(pil_interrupt or _FORCE_PIL_INTERRUPT or ("v13_2" in str(self._ckpt_path)) or ("v13_3" in str(self._ckpt_path)) or ("v14_0" in str(self._ckpt_path)) or ("v14_1" in str(self._ckpt_path)) or ("v14_2" in str(self._ckpt_path)))
        eff_meta_ckpt = _FORCE_META_CKPT_OVERRIDE if _FORCE_META_CKPT_OVERRIDE is not None else meta_ckpt_path
        self._meta_rt: _BoutMetaRuntime | None = None
        if eff_meta_ckpt is not None:
            mp = Path(eff_meta_ckpt)
            rt_key = (id(self.loadout), str(mp))
            rt = _BOUT_META_RUNTIMES.get(rt_key)
            if rt is None:
                rt = _BoutMetaRuntime(mp, self.weapon_idx, self.is_sabre)
                if len(_BOUT_META_RUNTIMES) > 64:
                    _BOUT_META_RUNTIMES.clear()
                _BOUT_META_RUNTIMES[rt_key] = rt
            self._meta_rt = rt
        self._meta = _load_meta(self._ckpt_path)
        self._decision_every = int(self._meta.get("decision_every", DECISION_EVERY))
        self._in_dim = int(self._meta.get("in_dim", 104))
        self._num_skills = int(self._meta.get("num_skills", 8))
        # in_dim = (obs_dim + 9) + num_skills + 4 (tempo) + 10 (loadout) + 6 (opt_ctx) = obs_dim + 29 + num_skills
        self._obs_dim = self._in_dim - (29 + self._num_skills)
        self._options = self._meta["skills"][self.local_skill_id]["options"]
        self._model = _load_ts_model(str(self._ckpt_path))
        adapter_p = get_v12_adapter_path(self.weapon.value, self.loadout.weapon.value)
        self._adapter = _load_ts_model(str(adapter_p)) if adapter_p is not None else None
        self._is_tx = self._meta.get("arch") == "transformer"
        if self._is_tx:
            self._tx_layers = int(self._meta.get("n_layers", 2))
            self._tx_seq_len = int(self._meta.get("seq_len", 64))
            self._tx_d_model = int(self._meta.get("hidden_dim", 192))
            self._kv_cache = torch.zeros(2 * self._tx_layers, 1, self._tx_seq_len, self._tx_d_model, dtype=torch.float32)
            self._kv_mask = torch.zeros(1, self._tx_seq_len, dtype=torch.float32)
            self._h_tac = torch.zeros(1, 1, 1, dtype=torch.float32)
        else:
            self._h_tac = torch.zeros(1, 1, int(self._meta["hidden_dim"]), dtype=torch.float32)
            self._kv_cache = torch.zeros(1, 1, 1, 1, dtype=torch.float32)
            self._kv_mask = torch.zeros(1, 1, dtype=torch.float32)

        # Frozen sub-skill models (v4.5 default for v5.x; v6 Stage-1.5 when specified in meta)
        micro_root = self._meta.get("micro_skills_root")
        if micro_root:
            mroot = Path(micro_root)
            if not mroot.is_absolute():
                mroot = Path(__file__).resolve().parents[3] / mroot
            if (mroot / "skills_v11_2_footwork_evasion").exists():
                pfx = "skills_v11_2"
            elif (mroot / "skills_v11_1_footwork_evasion").exists():
                pfx = "skills_v11_1"
            elif (mroot / "skills_v11_footwork_evasion").exists():
                pfx = "skills_v11"
            elif (mroot / "skills_v10_footwork_evasion").exists():
                pfx = "skills_v10"
            elif (mroot / "skills_v8_footwork_evasion").exists():
                pfx = "skills_v8"
            else:
                pfx = "skills_v6"
            self._mod_a = _load_ts_model(str(mroot / f"{pfx}_footwork_evasion" / f"{pfx}_footwork_evasion_policy.ts.pt"))
            self._mod_b = _load_ts_model(str(mroot / f"{pfx}_blade_defense" / f"{pfx}_blade_defense_policy.ts.pt"))
            self._mod_c = _load_ts_model(str(mroot / f"{pfx}_offense_execution" / f"{pfx}_offense_execution_policy.ts.pt"))
            def_a = 15 if pfx in ("skills_v11_2", "skills_v11_1", "skills_v11") else (14 if pfx == "skills_v10" else (11 if pfx == "skills_v8" else 8))
            def_b = 19 if pfx == "skills_v11_2" else (18 if pfx == "skills_v11_1" else (17 if pfx == "skills_v11" else (16 if pfx in ("skills_v10", "skills_v8") else 13)))
            def_c = 24 if pfx == "skills_v11_2" else (23 if pfx == "skills_v11_1" else (21 if pfx == "skills_v11" else (19 if pfx in ("skills_v10", "skills_v8") else 16)))
            def_obs = 71 if pfx in ("skills_v11_2", "skills_v11_1", "skills_v11", "skills_v10", "skills_v8") else 69
            self._num_a = int(self._meta.get("num_a", def_a))
            self._num_b = int(self._meta.get("num_b", def_b))
            self._num_c = int(self._meta.get("num_c", def_c))
            self._micro_obs_dim = int(self._meta.get("micro_obs_dim", def_obs))
        else:
            self._mod_a = _load_ts_model(str(V45_A_CKPT))
            self._mod_b = _load_ts_model(str(V45_B_CKPT))
            self._mod_c = _load_ts_model(str(V45_C_CKPT))
            self._num_a = NUM_V45_A
            self._num_b = NUM_V45_B
            self._num_c = NUM_V45_C
            self._micro_obs_dim = 67
        self._h_a = torch.zeros(1, 1, HID_V45_A, dtype=torch.float32)
        self._h_b = torch.zeros(1, 1, HID_V45_B, dtype=torch.float32)
        self._h_c = torch.zeros(1, 1, HID_V45_C, dtype=torch.float32)

        self._w_oh = np.zeros(3, dtype=np.float32)
        self._w_oh[self.weapon_idx] = 1.0
        self._s_oh = np.zeros(self._num_skills, dtype=np.float32)
        self._s_oh[self.local_skill_id] = 1.0

        self._prev_raw: np.ndarray | None = None
        self._cur_opt_idx: int = -1
        self._sub_ticks: int = 0
        self._step_15hz: int = 0
        self._cached = RawAction()
        self._prev_opp_lunging: bool = False
        self._prev_opp_row: bool = False
        self._prev_opp_recovering: bool = False
        self._prev_opp_ext: float = 0.0

    @property
    def is_finishing(self) -> bool:
        if self._cur_opt_idx < 0 or self._sub_ticks > 6:
            return False
        return self._options[self._cur_opt_idx].get("label", "") in _FINISHING_LABELS

    def _sample_option(self, logits: torch.Tensor) -> int:
        if self.temperature <= 1e-4:
            return int(logits.argmax(dim=-1).item())
        z = logits[0].numpy().astype(np.float64) / self.temperature
        # Top-3 filtering so we mix strong learned chains without sampling junk tails
        if z.shape[0] > 3:
            top3 = np.argpartition(z, -3)[-3:]
            mask = np.full_like(z, -1e9)
            mask[top3] = z[top3]
            z = mask
        z = z - np.max(z)
        probs = np.exp(z)
        probs /= np.sum(probs)
        return int(self._rng.choice(len(probs), p=probs))

    def _should_abort(self, obs: ObservationView) -> bool:
        if self.ticks >= self.duration_ticks:
            return True
        if self.abort_on_opp_row and obs.opp_has_row:
            return True
        if self.abort_on_have_row and self.ticks >= 20 and not self.is_finishing:
            if obs.have_row or (not obs.opp_has_row and not obs.opp_lunging and obs.distance_m > 2.65):
                return True
        return False

    @torch.no_grad()
    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        if self._should_abort(obs):
            return self._cached, SkillStatus.DONE

        if self.ticks % self.FRAME_SKIP == 0:
            raw = obs.raw
            prev = raw if self._prev_raw is None else self._prev_raw
            aug = _compute_kinematic_single(raw[: self._obs_dim], prev[: self._obs_dim], self.FRAME_SKIP / 60.0)
            aug_m = (
                aug
                if self._micro_obs_dim == self._obs_dim
                else _compute_kinematic_single(raw[: self._micro_obs_dim], prev[: self._micro_obs_dim], self.FRAME_SKIP / 60.0)
            )
            self._prev_raw = raw.copy()

            # Optional event-triggered immediate tactical re-decision (used in Epee + v13.2 PiL threat interrupt)
            flip_now = False
            if self.urgent_flip:
                flip_now = (
                    (obs.opp_lunging and not self._prev_opp_lunging)
                    or (obs.opp_has_row and not self._prev_opp_row)
                    or (obs.opp_recovering and not self._prev_opp_recovering)
                )
            opp_ext_now = float(raw[12])
            row_ok_for_pil = (self.weapon_idx == 0) or (not self.is_finishing and not obs.have_row)
            pil_snap_flip = self.pil_interrupt and row_ok_for_pil and opp_ext_now > 0.65 and self._prev_opp_ext <= 0.65 and obs.distance_m < 3.2
            self._prev_opp_lunging = bool(obs.opp_lunging)
            self._prev_opp_row = bool(obs.opp_has_row)
            self._prev_opp_recovering = bool(obs.opp_recovering)
            self._prev_opp_ext = opp_ext_now

            # Tactical decision every self._decision_every 15-Hz ticks (3 = 5 Hz, 2 = 7.5 Hz for Sabre v5.2)
            if self._step_15hz % self._decision_every == 0 or self._cur_opt_idx < 0 or (flip_now and not self.is_finishing) or pil_snap_flip:
                s_diff = float(raw[47] - raw[48])
                is_tr = 1.0 if s_diff < -0.01 else 0.0
                is_lb = 1.0 if (raw[47] >= 14.0 / 15.0 - 1e-3 and raw[48] >= 14.0 / 15.0 - 1e-3) else 0.0
                tempo_score = np.array([s_diff, is_tr, is_lb, float(raw[1])], dtype=np.float32)
                lo_feats = encode_loadout_features(self.loadout, obs.same_handed)
                rear_wall = float(np.clip((7.0 + float(raw[2]) * 7.0) / 7.0, 0.0, 1.0))
                blade_gap = float(np.clip(np.linalg.norm(raw[21:24] - raw[36:39]), 0.0, 2.0))
                opt_ctx = np.array(
                    [
                        max(self._cur_opt_idx, 0) / float(NUM_OPTIONS),
                        min(self._sub_ticks / 18.0, 1.0),
                        1.0 if self._sub_ticks > 0 else 0.0,
                        float(raw[53]),
                        rear_wall,
                        blade_gap,
                    ],
                    dtype=np.float32,
                )
                x_tac = np.concatenate([aug, self._s_oh, tempo_score, lo_feats, opt_ctx], axis=0)[None, :]
                if self._is_tx:
                    logits, self._kv_cache, self._kv_mask = self._model(torch.from_numpy(x_tac), self._kv_cache, self._kv_mask)
                else:
                    logits, self._h_tac = self._model(torch.from_numpy(x_tac), self._h_tac)
                if self._meta_rt is not None:
                    bias_np, meta_temp = self._meta_rt.step_and_get_bias(
                        raw, self.local_skill_id, obs.same_handed, self._rng, deterministic=(self.temperature <= 1e-4)
                    )
                    logits = (logits + torch.from_numpy(bias_np).unsqueeze(0)) / max(meta_temp, 0.25)
                if self._adapter is not None:
                    logits = logits + self._adapter(torch.from_numpy(x_tac))
                new_opt = self._sample_option(logits)
                if new_opt != self._cur_opt_idx:
                    self._cur_opt_idx = new_opt
                    self._sub_ticks = 0
                    self._h_a.zero_()
                    self._h_b.zero_()
                    self._h_c.zero_()

            opt_spec = self._options[self._cur_opt_idx]
            kind = opt_spec["kind"]
            loc_id = int(opt_spec["local_id"])
            if kind == "ATOM":
                a_np = _step_atomic_batch(
                    raw[None, :],
                    np.array([loc_id], dtype=np.int64),
                    np.array([self._sub_ticks], dtype=np.int64),
                    np.array([obs.same_handed], dtype=bool),
                    self.is_sabre,
                )[0]
            else:
                g = adjust_goal_for_handedness(kind, loc_id, opt_spec.get("goal", []), obs.same_handed)
                if kind == "A":
                    mod, h_ref, n_sk = self._mod_a, self._h_a, self._num_a
                elif kind == "B":
                    mod, h_ref, n_sk = self._mod_b, self._h_b, self._num_b
                else:
                    mod, h_ref, n_sk = self._mod_c, self._h_c, self._num_c
                s_oh = np.zeros(n_sk, dtype=np.float32)
                s_oh[loc_id] = 1.0
                x_m = np.concatenate([aug_m, self._w_oh, s_oh, g], axis=0)[None, :]
                sab_t = torch.tensor([self.is_sabre], dtype=torch.bool)
                a_t, h_next = mod(torch.from_numpy(x_m), h_ref, sab_t)
                if kind == "A":
                    self._h_a = h_next
                elif kind == "B":
                    self._h_b = h_next
                else:
                    self._h_c = h_next
                a_np = a_t[0].numpy()
                if self.is_sabre and int(round(float(a_np[0]))) == 5:
                    a_np[0] = 3.0

            self._sub_ticks += 1
            self._step_15hz += 1
            self._cached = RawAction(
                footwork=Footwork(int(np.clip(round(float(a_np[0])), 0, 6))),
                arm=Arm(int(np.clip(round(float(a_np[1])), 0, 2))),
                line=GuardLine(int(np.clip(round(float(a_np[2])), 0, 7))),
                wrist_pitch=float(np.clip(a_np[3], -1.0, 1.0)),
                wrist_yaw=float(np.clip(a_np[4], -1.0, 1.0)),
                stance=Stance(int(np.clip(round(float(a_np[5])), 0, 3))),
            )

        self.ticks += 1
        status = SkillStatus.DONE if self.ticks >= self.duration_ticks else SkillStatus.RUNNING
        return self._cached, status


def _bind_tactical(weapon: Weapon, local_id: int, cls_name: str) -> type:
    class _V5Skill(TacticalSkillV5):
        name = cls_name

        def __init__(self, loadout: Loadout, duration_ticks: int = 210, **kwargs) -> None:
            super().__init__(weapon=weapon, local_skill_id=local_id, loadout=loadout, duration_ticks=duration_ticks, **kwargs)

    _V5Skill.__name__ = cls_name
    _V5Skill.__qualname__ = cls_name
    return _V5Skill


# Épée (12: 4 original + 2 v8 Olympians)
KanoSecondIntentionSnipe = _bind_tactical(Weapon.EPEE, 0, "KanoSecondIntentionSnipe")
KanoScoreAwareAntiDouble = _bind_tactical(Weapon.EPEE, 1, "KanoScoreAwareAntiDouble")
BorelPhoneBoothBindChain = _bind_tactical(Weapon.EPEE, 2, "BorelPhoneBoothBindChain")
BorelSingleTempoAmbush = _bind_tactical(Weapon.EPEE, 3, "BorelSingleTempoAmbush")
LimardoHighFeintLowDive = _bind_tactical(Weapon.EPEE, 4, "LimardoHighFeintLowDive")
LimardoTempoChessTrap = _bind_tactical(Weapon.EPEE, 5, "LimardoTempoChessTrap")
CannoneBrokenTimeFleche = _bind_tactical(Weapon.EPEE, 6, "CannoneBrokenTimeFleche")
CannoneDuckVoidCounterTrap = _bind_tactical(Weapon.EPEE, 7, "CannoneDuckVoidCounterTrap")
KongSouthpawAbsorbTrap = _bind_tactical(Weapon.EPEE, 8, "KongSouthpawAbsorbTrap")
KongClutchCounterSurge = _bind_tactical(Weapon.EPEE, 9, "KongClutchCounterSurge")
ParkBalestraReprisePiston = _bind_tactical(Weapon.EPEE, 10, "ParkBalestraReprisePiston")
ParkInfightPrimeArmTrap = _bind_tactical(Weapon.EPEE, 11, "ParkInfightPrimeArmTrap")
MalloCenterlineMarchLock = _bind_tactical(Weapon.EPEE, 12, "MalloCenterlineMarchLock")
MalloDeepLungeBindCounter = _bind_tactical(Weapon.EPEE, 13, "MalloDeepLungeBindCounter")
SiklosiGeometricFortress = _bind_tactical(Weapon.EPEE, 14, "SiklosiGeometricFortress")
SiklosiSecondIntentionRiposte = _bind_tactical(Weapon.EPEE, 15, "SiklosiSecondIntentionRiposte")
NadiSpadaFiloLegatura = _bind_tactical(Weapon.EPEE, 16, "NadiSpadaFiloLegatura")
NadiSpadaTempoArresto = _bind_tactical(Weapon.EPEE, 17, "NadiSpadaTempoArresto")

# Foil (12: 4 original + 2 v8 Olympians)
FoconiItalianRoWMarch = _bind_tactical(Weapon.FOIL, 0, "FoconiItalianRoWMarch")
FoconiClassicalParryMatrix = _bind_tactical(Weapon.FOIL, 1, "FoconiClassicalParryMatrix")
CheungFloatingPointMarch = _bind_tactical(Weapon.FOIL, 2, "CheungFloatingPointMarch")
CheungPocketBreakoutCounter = _bind_tactical(Weapon.FOIL, 3, "CheungPocketBreakoutCounter")
KieferDistanceStealCollapse = _bind_tactical(Weapon.FOIL, 4, "KieferDistanceStealCollapse")
KieferClosePocketInfight = _bind_tactical(Weapon.FOIL, 5, "KieferClosePocketInfight")
ChoupenitchAbsenceTrap = _bind_tactical(Weapon.FOIL, 6, "ChoupenitchAbsenceTrap")
ChoupenitchCounterPrepPunish = _bind_tactical(Weapon.FOIL, 7, "ChoupenitchCounterPrepPunish")
BianchiFrogmanDuckVoid = _bind_tactical(Weapon.FOIL, 8, "BianchiFrogmanDuckVoid")
BianchiAerialInfightBurst = _bind_tactical(Weapon.FOIL, 9, "BianchiAerialInfightBurst")
MassialasSouthpawMisura = _bind_tactical(Weapon.FOIL, 10, "MassialasSouthpawMisura")
MassialasPrecisionCounterTime = _bind_tactical(Weapon.FOIL, 11, "MassialasPrecisionCounterTime")
ErrigoBladeTakeoverMarch = _bind_tactical(Weapon.FOIL, 12, "ErrigoBladeTakeoverMarch")
ErrigoHeavyBeatCounter = _bind_tactical(Weapon.FOIL, 13, "ErrigoHeavyBeatCounter")
ShikineSlowCrawlMarch = _bind_tactical(Weapon.FOIL, 14, "ShikineSlowCrawlMarch")
ShikineExplosiveFlickCounter = _bind_tactical(Weapon.FOIL, 15, "ShikineExplosiveFlickCounter")
NadiScuolaTempoMarch = _bind_tactical(Weapon.FOIL, 16, "NadiScuolaTempoMarch")
NadiScuolaParataArresto = _bind_tactical(Weapon.FOIL, 17, "NadiScuolaParataArresto")

# Sabre (12: 4 original + 2 v8 Olympians)
OhDualGearBoxInit = _bind_tactical(Weapon.SABRE, 0, "OhDualGearBoxInit")
OhHandednessCompoundFinish = _bind_tactical(Weapon.SABRE, 1, "OhHandednessCompoundFinish")
SzilagyiRazorEdgePullShort = _bind_tactical(Weapon.SABRE, 2, "SzilagyiRazorEdgePullShort")
SzilagyiAntiBoxDisruptor = _bind_tactical(Weapon.SABRE, 3, "SzilagyiAntiBoxDisruptor")
BazadzeStandGroundBoxWall = _bind_tactical(Weapon.SABRE, 4, "BazadzeStandGroundBoxWall")
BazadzeHeavyMarchPunish = _bind_tactical(Weapon.SABRE, 5, "BazadzeHeavyMarchPunish")
DershwitzHighPrepWhipOver = _bind_tactical(Weapon.SABRE, 6, "DershwitzHighPrepWhipOver")
DershwitzArmSnipeCounterCut = _bind_tactical(Weapon.SABRE, 7, "DershwitzArmSnipeCounterCut")
HeathcockStutterBoxPrep = _bind_tactical(Weapon.SABRE, 8, "HeathcockStutterBoxPrep")
HeathcockExplosiveBalestraFinish = _bind_tactical(Weapon.SABRE, 9, "HeathcockExplosiveBalestraFinish")
SameleSouthpawCounterTime = _bind_tactical(Weapon.SABRE, 10, "SameleSouthpawCounterTime")
SameleParryRipostePoint = _bind_tactical(Weapon.SABRE, 11, "SameleParryRipostePoint")
ApithyMicroPullDiscipline = _bind_tactical(Weapon.SABRE, 12, "ApithyMicroPullDiscipline")
ApithyCleanLineRiposte = _bind_tactical(Weapon.SABRE, 13, "ApithyCleanLineRiposte")
KharlanPrepCrashBlitz = _bind_tactical(Weapon.SABRE, 14, "KharlanPrepCrashBlitz")
KharlanBrokenTimeSkyhook = _bind_tactical(Weapon.SABRE, 15, "KharlanBrokenTimeSkyhook")
NadiSciabolaMolinelloPoint = _bind_tactical(Weapon.SABRE, 16, "NadiSciabolaMolinelloPoint")
NadiSciabolaParataArresto = _bind_tactical(Weapon.SABRE, 17, "NadiSciabolaParataArresto")
