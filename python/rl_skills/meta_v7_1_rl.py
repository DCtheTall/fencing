#!/usr/bin/env python3
"""v7.1 Bout-Scale In-Context Meta-Transformer Trainer (Phase 1: Frozen v7 Tactics + Micro-Skills).

Trains a 2-layer Pre-LN ALiBi Causal Transformer (`BoutMetaTransformer`, d=128, L=64) at ~0.5 Hz
across full multi-touch bouts (`score_limit=10`), steering the frozen `v7` 5-7.5 Hz Tactics Transformer
via 7 interpretable strategic modes (`0..5` tactical postures + `6: NEUTRAL_BASE`).

Opponent mix per bout (designed to force genuine in-context adaptation):
  - 40% Frozen `v7` champions (neutral mode) across archetypes, Olympic heights & handedness
  - 35% Fixed-Mode Exploiters (`v7` locked to a hidden mode `0..5` for the entire bout)
  - 25% Historical `v7.1` Meta-Transformer self-play snapshots

Example:
    .venv/bin/python python/rl_skills/meta_v7_1_rl.py --weapon foil --updates 400 --device auto
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
from pathlib import Path
import sys
import time

import numpy as np
import sim_py
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.perception import BatchPerceptionDelayBuffer
from fencing_sdk.types import Weapon
from rl_skills.common import OBS_DIM, WEAPON_TO_IDX, select_devices
from rl_skills.meta_transformer import (
    META_MODE_NAMES,
    META_MODE_TEMPS,
    META_OBS_DIM,
    NUM_GATE_LEVELS,
    NUM_META_MODES,
    V9_META_MODE_TEMPS,
    V9_META_OBS_DIM,
    V9_NUM_META_MODES,
    V9_WEAPON_MODE_NAMES,
    WEAPON_GATE_LEVELS,
    WEAPON_MODE_NAMES,
    BoutMetaTransformer,
    BoutSegmentTracker,
    build_mode_logit_bias_from_specs,
    export_meta_checkpoint,
)

# Authentic Olympic archetype signature meta-modes (2 preferred modes per archetype per weapon).
# Strictly gated on scoring a touch (+0.12) in --pfsp-league so each Olympian favors its genuine
# strategic identity when winning while remaining 100% free to counter-switch when trailing/punished.
ARCH_META_STYLE_MODES: dict[str, tuple[tuple[int, int], ...]] = {
    # 0=PATIENT_SNIPE, 1=BLADE_DRIVE, 2=COUNTER_DEFEND, 3=EXPLOSIVE_SURGE, 4=NEUTRAL
    "epee": ((0, 2), (1, 3), (0, 3), (3, 1), (0, 2), (3, 1), (1, 3), (2, 0), (1, 2)),   # Kano, Borel, Limardo, Cannone, Kong, Park, Mallo, Siklosi, Nadi
    # 0=MARCH_PRESS, 1=BROKEN_EVADE, 2=COUNTER_PARRY, 3=BLADE_INFIGHT, 4=NEUTRAL
    "foil": ((2, 0), (1, 0), (3, 0), (1, 2), (1, 3), (2, 0), (0, 3), (1, 0), (0, 2)),   # Foconi, Cheung, Kiefer, Choupenitch, Bianchi, Massialas, Errigo, Shikine, Nadi
    # 0=BOX_SURGE, 1=PULL_COUNTER, 2=PARRY_BEAT, 3=WHIP_DISRUPT, 4=NEUTRAL
    "sabre": ((0, 3), (1, 2), (2, 0), (3, 1), (0, 3), (2, 1), (1, 2), (3, 0), (2, 3)),  # Oh, Szilagyi, Bazadze, Dershwitz, Heathcock, Samele, Apithy, Kharlan, Nadi
}

# v8.1 Situational Bout-Context Meta-Style Modes per Olympian: (LEADING>=+2, TRAILING<=-2, HOT>=2W, COLD>=2L).
# Strictly gated on scoring a touch so each Olympian learns authentic mid-bout strategic shifts
# (e.g., Kong resetting to calm distance when down 1-7, Park surging when trailing, Siklosi resetting to neutral).
ARCH_CONTEXT_META_MODES: dict[str, tuple[tuple[int, int, int, int], ...]] = {
    "epee": (
        (2, 0, 0, 2),  # Kano: counter-defend lead/cold, patient snipe trailing/hot
        (1, 3, 1, 3),  # Borel: blade-drive lead/hot, explosive surge trailing/cold
        (0, 3, 0, 2),  # Limardo: patient snipe lead/hot, surge trailing, counter-defend cold
        (2, 3, 3, 1),  # Cannone: counter lead, surge trailing/hot, blade-drive cold
        (0, 2, 3, 0),  # Kong: patient snipe lead/cold, counter-defend trailing, surge hot
        (1, 3, 3, 3),  # Park: blade-drive lead, explosive surge trailing/hot/cold
        (2, 1, 1, 3),  # Mallo: counter lead, blade-drive trailing/hot, surge cold
        (2, 0, 2, 4),  # Siklosi: counter-defend lead/hot, patient snipe trailing, Zen neutral cold
        (2, 1, 1, 2),  # Nadi: classical tempo-arresto counter-defend lead/cold, filo blade-drive trailing/hot
    ),
    "foil": (
        (2, 0, 0, 2),  # Foconi: counter-parry lead/cold, march-press trailing/hot
        (1, 0, 1, 2),  # Cheung: broken-evade lead/hot, march-press trailing, counter-parry cold (v9.2 anti-infight-spam)
        (3, 0, 3, 1),  # Kiefer: blade-infight lead/hot, march-press trailing, broken-evade cold
        (2, 1, 1, 2),  # Choupenitch: counter-parry lead/cold, broken-evade trailing/hot
        (1, 2, 1, 1),  # Bianchi: broken-evade lead/hot/cold, counter-parry trailing (v9.2 anti-loop)
        (2, 2, 2, 4),  # Massialas: counter-parry lead/trailing/hot, neutral cold (v9.2 anti-counterattack-loop)
        (2, 3, 0, 3),  # Errigo: counter-parry lead, blade-infight trailing/cold, march-press hot
        (2, 1, 0, 2),  # Shikine: counter-parry lead/cold, broken-evade trailing, march-press hot (v9.2 anti-loop)
        (2, 0, 0, 2),  # Nadi: classical Scuola Italiana parry-riposte lead/cold, tempo march-press trailing/hot
    ),
    "sabre": (
        (0, 3, 0, 1),  # Oh: box-surge lead/hot, whip-disrupt trailing, pull-counter cold
        (1, 2, 1, 3),  # Szilagyi: pull-counter lead/hot, parry-beat trailing, whip-disrupt cold
        (2, 0, 2, 0),  # Bazadze: parry-beat lead/hot, box-surge trailing/cold
        (1, 3, 3, 2),  # Dershwitz: pull-counter lead, whip-disrupt trailing/hot, parry-beat cold
        (0, 3, 0, 1),  # Heathcock: box-surge lead/hot, whip-disrupt trailing, pull-counter cold
        (2, 1, 2, 4),  # Samele: parry-beat lead/hot, pull-counter trailing, neutral cold
        (1, 0, 2, 3),  # Apithy: pull-counter lead, box-surge trailing, parry-beat hot, whip-disrupt cold
        (3, 0, 3, 0),  # Kharlan: whip-disrupt lead/hot, box-surge trailing/cold
        (2, 3, 3, 2),  # Nadi: classical parry-beat lead/cold, molinello whip-disrupt trailing/hot
    ),
}

# v9 Tired-State Olympian Modes (when my_stamina < 0.35; 5 = PACE_CONSERVE)
ARCH_TIRED_META_MODES: dict[str, tuple[int, ...]] = {
    "epee": (5, 1, 5, 3, 5, 3, 2, 5, 5),   # + Nadi=PACE_CONSERVE
    "foil": (2, 5, 5, 5, 5, 2, 3, 5, 2),   # + Nadi=COUNTER_PARRY
    "sabre": (5, 1, 2, 3, 5, 2, 1, 3, 2),  # + Nadi=PARRY_BEAT
}
# v9 Aggressive pressure modes rewarded (+0.12, touch-gated) when opponent is gassed (<0.35) & we have stamina edge
PRESSURE_META_MODES: dict[str, tuple[int, int]] = {
    "epee": (1, 3),   # BLADE_DRIVE, EXPLOSIVE_SURGE
    "foil": (0, 3),   # MARCH_PRESS, BLADE_INFIGHT
    "sabre": (0, 3),  # BOX_SURGE, WHIP_DISRUPT
}
from rl_skills.tactical_transformer import TacticalOptionTransformer
from rl_skills.tactics_v5_common import (
    ATOM_AIP_SNIPER,
    ATOM_DISTANCE_BIND_LOCK,
    ATOM_IDLE_TARGET,
    ATOM_OPP_FLECHE_RUSH,
    ATOM_PATIENT_LINE_SNIPER,
    ATOM_TEMPO_SNAP_PIL,
    BatchedMicroExecutor,
    DECISION_EVERY,
    NUM_OPTIONS,
    OptionSpec,
    TACTICAL_OBS_DIM,
    build_tactical_input,
    encode_loadout_features,
)


def _load_weapon_skills(weapon_name: str, v8_mode: bool = False, v8_1_mode: bool = False, v8_2_mode: bool = False, v9_2_mode: bool = False, v10_mode: bool = False, v11_mode: bool = False, v11_1_mode: bool = False, v11_2_mode: bool = False, v11_3_mode: bool = False):
    if v11_3_mode and weapon_name == "epee":
        from rl_skills.tactics_v11_3_epee_rl import EPEE_V113_TACTICAL_SKILLS
        return Weapon.EPEE, EPEE_V113_TACTICAL_SKILLS
    if v11_2_mode:
        if weapon_name == "epee":
            from rl_skills.tactics_v11_2_epee_rl import EPEE_V112_TACTICAL_SKILLS
            return Weapon.EPEE, EPEE_V112_TACTICAL_SKILLS
        if weapon_name == "foil":
            from rl_skills.tactics_v11_2_foil_rl import FOIL_V112_TACTICAL_SKILLS
            return Weapon.FOIL, FOIL_V112_TACTICAL_SKILLS
        from rl_skills.tactics_v11_2_sabre_rl import SABRE_V112_TACTICAL_SKILLS
        return Weapon.SABRE, SABRE_V112_TACTICAL_SKILLS
    if v11_1_mode:
        if weapon_name == "epee":
            from rl_skills.tactics_v11_1_epee_rl import EPEE_V111_TACTICAL_SKILLS
            return Weapon.EPEE, EPEE_V111_TACTICAL_SKILLS
        if weapon_name == "foil":
            from rl_skills.tactics_v11_1_foil_rl import FOIL_V111_TACTICAL_SKILLS
            return Weapon.FOIL, FOIL_V111_TACTICAL_SKILLS
        from rl_skills.tactics_v11_1_sabre_rl import SABRE_V111_TACTICAL_SKILLS
        return Weapon.SABRE, SABRE_V111_TACTICAL_SKILLS
    if v11_mode:
        if weapon_name == "epee":
            from rl_skills.tactics_v11_epee_rl import EPEE_V11_TACTICAL_SKILLS
            return Weapon.EPEE, EPEE_V11_TACTICAL_SKILLS
        if weapon_name == "foil":
            from rl_skills.tactics_v11_foil_rl import FOIL_V11_TACTICAL_SKILLS
            return Weapon.FOIL, FOIL_V11_TACTICAL_SKILLS
        from rl_skills.tactics_v11_sabre_rl import SABRE_V11_TACTICAL_SKILLS
        return Weapon.SABRE, SABRE_V11_TACTICAL_SKILLS
    if v10_mode:
        if weapon_name == "epee":
            from rl_skills.tactics_v10_epee_rl import EPEE_V10_TACTICAL_SKILLS
            return Weapon.EPEE, EPEE_V10_TACTICAL_SKILLS
        if weapon_name == "foil":
            from rl_skills.tactics_v10_foil_rl import FOIL_V10_TACTICAL_SKILLS
            return Weapon.FOIL, FOIL_V10_TACTICAL_SKILLS
        from rl_skills.tactics_v10_sabre_rl import SABRE_V10_TACTICAL_SKILLS
        return Weapon.SABRE, SABRE_V10_TACTICAL_SKILLS
    if v9_2_mode and weapon_name == "foil":
        from rl_skills.tactics_v9_2_foil_rl import FOIL_V92_TACTICAL_SKILLS
        return Weapon.FOIL, FOIL_V92_TACTICAL_SKILLS
    if v8_2_mode:
        if weapon_name == "epee":
            from rl_skills.tactics_v8_1_epee_rl import EPEE_V81_TACTICAL_SKILLS
            return Weapon.EPEE, EPEE_V81_TACTICAL_SKILLS
        if weapon_name == "foil":
            from rl_skills.tactics_v8_2_foil_rl import FOIL_V82_TACTICAL_SKILLS
            return Weapon.FOIL, FOIL_V82_TACTICAL_SKILLS
        if weapon_name == "sabre":
            from rl_skills.tactics_v8_1_sabre_rl import SABRE_V81_TACTICAL_SKILLS
            return Weapon.SABRE, SABRE_V81_TACTICAL_SKILLS
    if v8_1_mode:
        if weapon_name == "epee":
            from rl_skills.tactics_v8_1_epee_rl import EPEE_V81_TACTICAL_SKILLS
            return Weapon.EPEE, EPEE_V81_TACTICAL_SKILLS
        if weapon_name == "foil":
            from rl_skills.tactics_v8_1_foil_rl import FOIL_V81_TACTICAL_SKILLS
            return Weapon.FOIL, FOIL_V81_TACTICAL_SKILLS
        if weapon_name == "sabre":
            from rl_skills.tactics_v8_1_sabre_rl import SABRE_V81_TACTICAL_SKILLS
            return Weapon.SABRE, SABRE_V81_TACTICAL_SKILLS
    if v8_mode:
        if weapon_name == "epee":
            from rl_skills.tactics_v8_epee_rl import EPEE_V8_TACTICAL_SKILLS
            return Weapon.EPEE, EPEE_V8_TACTICAL_SKILLS
        if weapon_name == "foil":
            from rl_skills.tactics_v8_foil_rl import FOIL_V8_TACTICAL_SKILLS
            return Weapon.FOIL, FOIL_V8_TACTICAL_SKILLS
        if weapon_name == "sabre":
            from rl_skills.tactics_v8_sabre_rl import SABRE_V8_TACTICAL_SKILLS
            return Weapon.SABRE, SABRE_V8_TACTICAL_SKILLS
    if weapon_name == "epee":
        from rl_skills.tactics_v6_epee_rl import EPEE_V6_TACTICAL_SKILLS
        return Weapon.EPEE, EPEE_V6_TACTICAL_SKILLS
    if weapon_name == "foil":
        from rl_skills.tactics_v6_foil_rl import FOIL_V6_TACTICAL_SKILLS
        return Weapon.FOIL, FOIL_V6_TACTICAL_SKILLS
    if weapon_name == "sabre":
        from rl_skills.tactics_v6_sabre_rl import SABRE_V6_TACTICAL_SKILLS
        return Weapon.SABRE, SABRE_V6_TACTICAL_SKILLS
    raise ValueError(f"Unknown weapon: {weapon_name}")


def _load_frozen_v7_tactics(weapon_name: str, ckpt_path: Path, num_skills: int = 8) -> TacticalOptionTransformer:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    in_dim = TACTICAL_OBS_DIM + (num_skills - 8)
    pol = TacticalOptionTransformer(
        in_dim=in_dim,
        num_skills=num_skills,
        num_options=NUM_OPTIONS,
        d_model=192,
        n_layers=2,
        n_heads=4,
        seq_len=64,
    )
    pol.load_state_dict(ck["policy"], strict=False)
    pol.eval()
    for p in pol.parameters():
        p.requires_grad_(False)
    return pol


_FOIL_DEF_SID = np.array([1, 3, 5, 6, 8, 10, 13, 15, 17], dtype=np.int64)
_FOIL_OFF_SID = np.array([0, 2, 4, 7, 9, 11, 12, 14, 16], dtype=np.int64)


def _pick_skill_id_for_arch(obs: np.ndarray, arch_idx: np.ndarray, weapon_name: str) -> np.ndarray:
    """Maps each env's archetype + current distance/RoW context to its true offensive/defensive skill."""
    dist = obs[:, 0] * 7.0
    have_row = obs[:, 43] > 0.5
    opp_row = obs[:, 43] < -0.5
    s0 = arch_idx * 2
    if weapon_name == "epee":
        # Close/pressing -> skill 1, mid/sniping -> skill 0
        use_1 = dist < 2.15
        return np.where(use_1, s0 + 1, s0).astype(np.int64)
    elif weapon_name == "foil":
        # v9.2: Route opp_row to each Foilist's TRUE defensive skill ID (handles mixed even/odd layouts!)
        if len(arch_idx) > 0 and int(arch_idx.max()) < len(_FOIL_DEF_SID):
            return np.where(opp_row & (dist < 2.45), _FOIL_DEF_SID[arch_idx], _FOIL_OFF_SID[arch_idx]).astype(np.int64)
        use_1 = have_row | (dist < 1.95)
        return np.where(use_1, s0 + 1, s0).astype(np.int64)
    else:  # sabre
        # Off-the-line / box -> skill 0 when far, finish/counter -> skill 1 when close or opp_row
        use_1 = (dist < 2.55) | opp_row
        return np.where(use_1, s0 + 1, s0).astype(np.int64)


def run_meta_live_validation(
    meta_pol: BoutMetaTransformer,
    weapon_name: str,
    mode_bias_np: np.ndarray,
    out_dir: Path,
    blade_segments: int = 8,
    seg_decs: int | None = None,
    val_vs_v12_4: bool = False,
    val_vs_v13_1: bool = False,
    val_vs_v13_2: bool = False,
    val_vs_v13_3: bool = False,
    val_vs_v14_0: bool = False,
    val_vs_v14_1: bool = False,
    fleche_enabled: bool = True,
    en_garde_v2_enabled: bool = False,
    offhand_v2_enabled: bool = False,
    tactics_ts_path: Path | None = None,
) -> tuple[float, float]:
    """Runs live 15-touch Olympic H2H validation (v14.2: vs v14.1; v14.1: vs v14.0; v14: vs v13.3; ...)."""
    import fencing_sdk.skills.tactical_v5 as tv5
    from fencing_sdk.eval.arena import run_match

    ts_path, _ = export_meta_checkpoint(meta_pol, weapon_name, mode_bias_np, out_dir, filename_prefix="_val_tmp", quiet=True, seg_decs=seg_decs)
    w_idx = WEAPON_TO_IDX[weapon_name]

    if val_vs_v12_4 or val_vs_v13_1 or val_vs_v13_2 or val_vs_v13_3 or val_vs_v14_0 or val_vs_v14_1:
        if val_vs_v14_1:
            from bots.fie_tournament_v14_1 import V141_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        elif val_vs_v14_0:
            from bots.fie_tournament_v14_0 import V140_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        elif val_vs_v13_3:
            from bots.fie_tournament_v13_3 import V133_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        elif val_vs_v13_2:
            from bots.fie_tournament_v13_2 import V132_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        elif val_vs_v13_1:
            from bots.fie_tournament_v13_1 import V131_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        else:
            from bots.fie_tournament_v12_4 import V124_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        bots = _VAL_BY_W[weapon_name]
        wins = losses = ts = tr = 0
        for b_idx, cls in enumerate(bots):
            for b_left, off in ((False, 0), (True, 50)):
                tv5._BOUT_META_RUNTIMES.clear()
                a = _apply_height_mode(cls(left_handed=False), "olympic")
                b = _apply_height_mode(cls(left_handed=b_left), "olympic")
                orig_decide = a.decide
                def _wrap_cand(obs, _orig=orig_decide, _mp=str(ts_path), _tp=tactics_ts_path, _pi=(val_vs_v13_1 or val_vs_v13_2 or val_vs_v13_3 or val_vs_v14_0 or val_vs_v14_1)):
                    p_m, p_t, p_pi = tv5._FORCE_META_CKPT_OVERRIDE, tv5._FORCE_CKPT_OVERRIDE, tv5._FORCE_PIL_INTERRUPT
                    tv5._FORCE_META_CKPT_OVERRIDE = _mp
                    if _tp is not None:
                        tv5._FORCE_CKPT_OVERRIDE = _tp
                    if _pi:
                        tv5._FORCE_PIL_INTERRUPT = True
                    try:
                        return _orig(obs)
                    finally:
                        tv5._FORCE_META_CKPT_OVERRIDE = p_m
                        tv5._FORCE_CKPT_OVERRIDE = p_t
                        tv5._FORCE_PIL_INTERRUPT = p_pi
                a.decide = _wrap_cand
                res = run_match(
                    a, b, seed=82000 + w_idx * 1000 + b_idx * 10 + off,
                    score_limit=15, bout_duration_secs=360.0, max_ticks=24000,
                    blade_segments=blade_segments, max_actions_per_sec=15,
                    persistent_stamina=True, high_fleche_cost=True,
                    footwork_v2_enabled=True, sticky_tip_enabled=True,
                    fleche_enabled=fleche_enabled,
                    en_garde_v2_enabled=en_garde_v2_enabled,
                    offhand_v2_enabled=offhand_v2_enabled,
                )
                ts += res.score_p1
                tr += res.score_p2
                if res.score_p1 > res.score_p2:
                    wins += 1
                elif res.score_p2 > res.score_p1:
                    losses += 1
        tv5._BOUT_META_RUNTIMES.clear()
        tot = max(wins + losses, 1)
        return 100.0 * wins / tot, (ts - tr) / float(tot)

    from bots.fie_tournament_v7 import V7_BY_WEAPON, _apply_height_mode
    bots = V7_BY_WEAPON[weapon_name]

    def _wrap_meta(bot, mp: str):
        orig_decide = bot.decide

        def _wrapped(obs):
            prev = tv5._FORCE_META_CKPT_OVERRIDE
            tv5._FORCE_META_CKPT_OVERRIDE = mp
            try:
                return orig_decide(obs)
            finally:
                tv5._FORCE_META_CKPT_OVERRIDE = prev

        bot.decide = _wrapped
        return bot

    wins = losses = ts = tr = 0
    for b_idx, cls in enumerate(bots):
        for b_left, swap, off in ((False, False, 0), (True, False, 50), (False, True, 100), (True, True, 150)):
            tv5._BOUT_META_RUNTIMES.clear()
            a = _wrap_meta(_apply_height_mode(cls(left_handed=False), "olympic"), str(ts_path))
            b = _apply_height_mode(cls(left_handed=b_left), "olympic")
            seed = 81000 + w_idx * 1000 + b_idx * 10 + off
            res = run_match(
                b if swap else a, a if swap else b,
                seed=seed, score_limit=15, bout_duration_secs=360.0,
                max_ticks=24000, blade_segments=blade_segments, max_actions_per_sec=15,
            )
            s1, s2 = (res.score_p2, res.score_p1) if swap else (res.score_p1, res.score_p2)
            ts += s1
            tr += s2
            if s1 > s2:
                wins += 1
            elif s2 > s1:
                losses += 1

    # Clear cached _val_tmp runtimes so memory stays clean
    tv5._BOUT_META_RUNTIMES.clear()
    tot = max(wins + losses, 1)
    return 100.0 * wins / tot, (ts - tr) / float(tot)


def train_meta(args: argparse.Namespace) -> None:
    is_v14_2 = bool(getattr(args, "v14_2", False))
    if is_v14_2:
        args.v14_1 = True
        args.offhand_v2 = True
    is_v14_1 = bool(getattr(args, "v14_1", False))
    if is_v14_1:
        args.v14 = True
        args.en_garde_v2 = True
    is_v14 = bool(getattr(args, "v14", False))
    if is_v14:
        args.no_fleche = True
    is_v13_3 = bool(getattr(args, "v13_3", False)) or is_v14
    is_v13_2 = bool(getattr(args, "v13_2", False)) or is_v13_3
    is_v13 = bool(getattr(args, "v13", False)) or is_v13_2
    is_v12_4 = bool(getattr(args, "v12_4", False)) or is_v13
    is_v12_3 = bool(getattr(args, "v12_3", False)) or is_v12_4
    is_v12_2 = bool(getattr(args, "v12_2", False)) or is_v12_3
    is_v12_1 = bool(getattr(args, "v12_1", False)) or is_v12_2
    is_v12 = bool(getattr(args, "v12", False)) or is_v12_1
    if is_v12:
        args.v11_4 = True
        args.pfsp_league = True
        import fencing_sdk.skills.tactical_v5 as _tv5
        _tv5._ENABLE_V12_ADAPTERS = True
    is_v11_4 = bool(getattr(args, "v11_4", False))
    is_v11_3 = bool(getattr(args, "v11_3", False)) or is_v11_4
    is_v11_2 = bool(getattr(args, "v11_2", False)) or is_v11_3
    is_v11_1 = bool(getattr(args, "v11_1", False)) or is_v11_2
    is_v11 = bool(getattr(args, "v11", False)) or is_v11_1
    is_v10_2 = bool(getattr(args, "v10_2", False)) or is_v11
    is_v10 = bool(getattr(args, "v10", False)) or is_v10_2
    is_v9_2 = bool(getattr(args, "v9_2", False)) or is_v10
    is_v9_1 = bool(getattr(args, "v9_1", False)) or is_v9_2
    is_v9 = bool(getattr(args, "v9", False)) or is_v9_1
    weapon, skills = _load_weapon_skills(args.weapon, v8_mode=args.v8, v8_1_mode=args.v8_1, v8_2_mode=(args.v8_2 or is_v9), v9_2_mode=is_v9_2, v10_mode=is_v10, v11_mode=is_v11, v11_1_mode=is_v11_1, v11_2_mode=is_v11_2, v11_3_mode=is_v11_3)
    num_skills = len(skills)
    num_archs = num_skills // 2
    weapon_idx = WEAPON_TO_IDX[weapon.value]
    dec_every = 2 if weapon == Weapon.SABRE else DECISION_EVERY
    step_dt = (4 * dec_every) / 60.0  # 0.20s (5Hz) or 0.133s (7.5Hz)
    if getattr(args, "seg_decs", 0) > 0:
        seg_decs = int(args.seg_decs)
    elif is_v10_2:
        seg_decs = 8 if weapon == Weapon.SABRE else 5  # ~1.0s high-frequency Meta cadence (v10.2)
    else:
        seg_decs = 15 if weapon == Weapon.SABRE else 10  # ~2.0s per macro-segment
    meta_obs_dim = V9_META_OBS_DIM if is_v9 else META_OBS_DIM
    num_modes = V9_NUM_META_MODES if is_v9 else NUM_META_MODES
    neutral_mode = 4

    rollout_dev, train_dev = select_devices(args.device)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # Load frozen Tactics Transformer + Micro-Skills
    default_tac_dir = (
        f"tactics_v9_1_league_{weapon.value}" if is_v9_1
        else (
            f"tactics_v9_league_{weapon.value}" if is_v9
            else (
                f"tactics_v8_2_league_{weapon.value}" if args.v8_2
                else (
                    f"tactics_v8_1_league_{weapon.value}" if args.v8_1
                    else (f"tactics_v8_league_{weapon.value}" if args.v8 else f"tactics_v7_league_{weapon.value}")
                )
            )
        )
    )
    tactics_ckpt = Path(args.tactics_ckpt or (REPO_ROOT / "checkpoints" / default_tac_dir / "latest.pt"))
    if not tactics_ckpt.exists():
        raise FileNotFoundError(f"Missing frozen tactics checkpoint: {tactics_ckpt}")
    v7_tactics = _load_frozen_v7_tactics(weapon.value, tactics_ckpt, num_skills=num_skills)

    micro_root = Path(args.micro_skills_dir)
    mode_names = (V9_WEAPON_MODE_NAMES if is_v9 else WEAPON_MODE_NAMES).get(weapon.value, META_MODE_NAMES)
    mode_bias_np = build_mode_logit_bias_from_specs(
        skills, weapon_name=weapon.value, boost=args.mode_boost, dampen=args.mode_dampen, num_modes=num_modes
    )  # [num_skills, num_modes, 10]
    mode_bias_t = torch.from_numpy(mode_bias_np)
    mode_temps_t = torch.tensor(V9_META_MODE_TEMPS if is_v9 else META_MODE_TEMPS, dtype=torch.float32)

    # Build vectorized multi-touch bout buckets (num_archs x num_archs = 16 or 36 buckets)
    n_buckets = num_archs * num_archs
    envs_per_bucket = max(2, args.num_envs // n_buckets)
    N = n_buckets * envs_per_bucket
    buckets: list[tuple[int, int, sim_py.ParallelFencingEnv]] = []
    slot_p1_arch = np.zeros(N, dtype=np.int64)
    slot_p2_arch = np.zeros(N, dtype=np.int64)
    slot_same_handed = np.ones(N, dtype=bool)
    slot_p2_lh = np.zeros(N, dtype=bool)
    slot_is_5t = np.zeros(N, dtype=bool)
    slot_p1_lo_feats = np.zeros((N, 10), dtype=np.float32)
    slot_p2_lo_feats = np.zeros((N, 10), dtype=np.float32)

    arch_loadouts = [skills[a * 2].base_loadout for a in range(num_archs)]

    cursor = 0
    for a1 in range(num_archs):
        for a2 in range(num_archs):
            lo1 = arch_loadouts[a1]
            lo2 = arch_loadouts[a2]
            p2_left = bool((a1 + a2) % 2 == 1)
            same_h = (lo1.left_handed == p2_left)
            # Height jitter (+/- 8 cm, plus 1.80m coverage on alternating buckets) so Meta-RL generalizes to 1.80m & Olympic heights
            p1_h = 1.80 if ((a1 + a2) % 4 == 0) else float(np.clip(lo1.height_m + rng.uniform(-0.08, 0.08), 1.62, 1.98))
            p2_h = 1.80 if ((a1 + a2) % 4 == 2) else float(np.clip(lo2.height_m + rng.uniform(-0.08, 0.08), 1.62, 1.98))
            if is_v11_4 and a2 == 0:
                # v11.4: Guarantee every archetype trains against a 1.93m Lefty PIL_SNIPER & DIST_BIND in 5-touch bouts!
                p2_left = True
                same_h = (lo1.left_handed == p2_left)
                p2_h = 1.93
            p2_stats_list = lo2.stats.to_list()
            p2_firm = lo2.firmness.value
            p2_fg = lo2.effective_french_grip()
            # v11.1 --rand-builds: ~15% of opponent buckets use skewed/suboptimal heights & stat builds to teach exploitation
            if bool(getattr(args, "rand_builds", False)) and ((a1 * num_archs + a2) % 7 == 6):
                p2_h = float(rng.choice([1.58, 1.64, 1.98, 2.04])) if rng.random() < 0.6 else float(rng.uniform(1.58, 2.04))
                # Skewed 60-pt build (e.g., glass-cannon max lunge / zero defense, or slow heavy tank)
                raw_w = rng.dirichlet(np.full(6, 0.45))
                pts = np.floor(raw_w * 60.0).astype(int)
                pts = np.clip(pts, 1, 20)
                while int(pts.sum()) < 60:
                    idx_add = int(rng.integers(0, 6))
                    if pts[idx_add] < 20:
                        pts[idx_add] += 1
                while int(pts.sum()) > 60:
                    idx_sub = int(rng.integers(0, 6))
                    if pts[idx_sub] > 1:
                        pts[idx_sub] -= 1
                p2_stats_list = pts.tolist()
                p2_firm = str(rng.choice(["soft", "medium", "firm"]))
                if weapon == Weapon.EPEE:
                    p2_fg = bool(rng.random() < 0.4)
            b_lim = (5 if ((a1 + a2) % 3 == 0) else 15) if is_v9 else args.bout_score_limit
            env = sim_py.ParallelFencingEnv(
                num_envs=envs_per_bucket,
                weapon=weapon.value,
                seed=args.seed + cursor * 37,
                score_limit=b_lim,
                bout_duration_secs=300.0,
                auto_reset=True,
                record_replays=False,
                blade_segments=args.blade_segments,
                p1_left_handed=lo1.left_handed,
                p2_left_handed=p2_left,
                p1_french_grip=lo1.effective_french_grip(),
                p2_french_grip=p2_fg,
                p1_stats=lo1.stats.to_list(),
                p2_stats=p2_stats_list,
                p1_firmness=lo1.firmness.value,
                p2_firmness=p2_firm,
                p1_rest_arc_cm=lo1.rest_arc_cm,
                p2_rest_arc_cm=lo2.rest_arc_cm,
                p1_height_m=p1_h,
                p2_height_m=p2_h,
                momentum_enabled=True,
                persistent_stamina=is_v9,
                fleche_enabled=not bool(getattr(args, "no_fleche", False)),
                en_garde_v2_enabled=bool(getattr(args, "en_garde_v2", False)),
                offhand_v2_enabled=bool(getattr(args, "offhand_v2", False)),
            )
            hi = cursor + envs_per_bucket
            buckets.append((cursor, hi, env))
            slot_p1_arch[cursor:hi] = a1
            slot_p2_arch[cursor:hi] = a2
            slot_same_handed[cursor:hi] = same_h
            slot_p2_lh[cursor:hi] = p2_left
            slot_is_5t[cursor:hi] = (b_lim <= 5)
            slot_p1_lo_feats[cursor:hi] = encode_loadout_features(lo1, same_h)
            slot_p2_lo_feats[cursor:hi] = encode_loadout_features(lo2, same_h)
            cursor = hi

    # Opponent mode assignment per env slot:
    #   Phase 1 default:     55% Frozen v7 neutral, 25% Fixed-Mode Exploiters, 20% Self-Play Meta snapshots
    #   Phase 2 PFSP league: 25% Frozen v7 neutral, 25% Fixed-Mode Exploiters, 50% Self-Play Meta snapshots
    slot_opp_kind = np.zeros(N, dtype=np.int64)
    slot_opp_fixed_mode = np.full(N, neutral_mode, dtype=np.int64)
    active_modes_list = [m for m in range(num_modes) if m != neutral_mode]
    v12_adv_bots: dict[int, object] = {}
    v12_cross_classes: list[type] = []
    if is_v12:
        from rl_skills.tactics_v5_common import AdversarialBotPool, _load_v12_cross_weapon_pools, _make_v12_visitor
        _v12_nat, _v12_oa, _v12_ob = _load_v12_cross_weapon_pools(
            weapon, use_v12_bots=is_v12_1, use_v12_1_bots=is_v12_2, use_v12_2_bots=is_v12_3, use_v12_3_bots=is_v12_4, use_v12_4_bots=is_v13
        )
        # For Foil, pair Epee->Foil visitors with Native v11.4 Foil anchors (dropping off-target-heavy Sabre->Foil cuts)
        v12_cross_classes = (_v12_oa + _v12_nat) if weapon == Weapon.FOIL else (_v12_oa + _v12_ob)
    for i in range(N):
        r = i % 20
        if args.pfsp_league:
            if getattr(args, "sniper_opp", False) and r >= 17:
                slot_opp_kind[i] = 3  # 15% Tall Patient Line-Sniper (v11.2 human-hardening)
            elif is_v11_4 and slot_p2_arch[i] == 0:
                # v11.4: Guaranteed per-archetype 1.93m Lefty PIL_SNIPER (slot 0) + DIST_BIND (slot 1) = 11.1% total
                slot_opp_kind[i] = 3 if (i % 2 == 0) else 4
            elif is_v12 and r < 4:
                # v12: ~18% LIVE v11.4 Cross-Weapon Adapted Visitors (cycling all 18 bots from the other 2 weapons)
                slot_opp_kind[i] = 5
                v12_adv_bots[i] = _make_v12_visitor(v12_cross_classes[len(v12_adv_bots) % len(v12_cross_classes)], weapon, bool(slot_p2_lh[i]))
            elif r < 5:
                slot_opp_kind[i] = 0
            elif r < 9:
                slot_opp_kind[i] = 1
                slot_opp_fixed_mode[i] = int(active_modes_list[int(rng.integers(0, len(active_modes_list)))])
            else:
                slot_opp_kind[i] = 2
        else:
            if r < 11:
                slot_opp_kind[i] = 0
            elif r < 16:
                slot_opp_kind[i] = 1
                slot_opp_fixed_mode[i] = int(active_modes_list[int(rng.integers(0, len(active_modes_list)))])
            else:
                slot_opp_kind[i] = 2

    use_persp = bool(getattr(args, "perspective_2d", False)) or is_v11
    v12_adv_pool = (
        AdversarialBotPool(
            v12_adv_bots,
            seed=args.seed + 777,
            visual_delay_ticks=getattr(args, "visual_delay", 0) * 4,
            tactile_delay_ticks=getattr(args, "tactile_delay", 0) * 4,
            perspective_2d=use_persp,
        )
        if v12_adv_bots
        else None
    )

    # Precompute archetype style-mode lookup [num_archs, num_modes] for gated style bonus
    arch_style_mask = np.zeros((num_archs, num_modes), dtype=bool)
    for a_i in range(num_archs):
        for m_i in ARCH_META_STYLE_MODES[weapon.value][a_i]:
            arch_style_mask[a_i, m_i] = True
    arch_ctx_modes = np.asarray(ARCH_CONTEXT_META_MODES[weapon.value][:num_archs], dtype=np.int64)  # [A, 4]
    arch_tired_modes = np.asarray(ARCH_TIRED_META_MODES[weapon.value][:num_archs], dtype=np.int64)  # [A]
    press_m0, press_m1 = PRESSURE_META_MODES[weapon.value]

    # Meta-Transformer Policy + Optimizer
    gate_levels = WEAPON_GATE_LEVELS[weapon.value] if (args.v8_2 or is_v9) else (0.35, 0.70, 1.00)
    use_persp = bool(getattr(args, "perspective_2d", False)) or is_v11
    use_asym = bool(getattr(args, "asymmetric_critic", False)) or is_v11
    meta_pol = BoutMetaTransformer(
        in_dim=meta_obs_dim,
        num_modes=num_modes,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        seq_len=args.seq_len,
        gate_levels=gate_levels,
        asymmetric_critic=use_asym,
        n_loops=int(getattr(args, "n_loops", 1)),
        loop_gate_init=float(getattr(args, "loop_gate_init", 0.0)),
    )
    loop_lr_mult = float(getattr(args, "loop_lr_mult", 20.0))
    loop_params = [p for n, p in meta_pol.named_parameters() if n in ("loop_in_emb", "loop_out_gate")]
    base_params = [p for n, p in meta_pol.named_parameters() if n not in ("loop_in_emb", "loop_out_gate")]
    if loop_params and loop_lr_mult != 1.0:
        optimizer = torch.optim.Adam(
            [
                {"params": base_params, "lr": args.lr, "lr_mult": 1.0},
                {"params": loop_params, "lr": args.lr * loop_lr_mult, "lr_mult": loop_lr_mult},
            ],
            eps=1e-5,
        )
    else:
        optimizer = torch.optim.Adam(meta_pol.parameters(), lr=args.lr, eps=1e-5)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_upd = 0
    best_val_score: tuple[float, float] = (-1.0, -999.0)
    if args.resume:
        lp = out_dir / "latest.pt"
        if not lp.exists():
            raise FileNotFoundError(f"--resume requested but missing {lp}")
        ck = torch.load(lp, map_location="cpu", weights_only=False)
        meta_pol.load_state_dict(ck["policy"])
        if "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
            for st in optimizer.state.values():
                for k, v in st.items():
                    if isinstance(v, torch.Tensor):
                        st[k] = v.to(train_dev)
        start_upd = int(ck.get("update", 0))
        if "best_val_score" in ck:
            best_val_score = tuple(ck["best_val_score"])
        print(f"Resumed meta_v7_1_{weapon.value} from {lp} (upd={start_upd})")
    elif args.resume_from:
        lp = Path(args.resume_from)
        if not lp.exists():
            raise FileNotFoundError(f"--resume-from requested but missing {lp}")
        ck = torch.load(lp, map_location="cpu", weights_only=False)
        sd = dict(ck["policy"])
        if args.v8_2 or is_v9:
            sd.pop("gate_levels_t", None)
        # v9 warm-start adapter: 40->45 in_proj (LayerNorm + Linear) & 5->6 head_mode
        cur_sd = meta_pol.state_dict()
        for k in ("in_proj.0.weight", "in_proj.0.bias", "in_proj.1.weight"):
            if k in sd and k in cur_sd and sd[k].shape != cur_sd[k].shape:
                old_t = sd.pop(k)
                new_t = cur_sd[k].detach().clone()
                if old_t.ndim == 1:
                    c = min(old_t.shape[0], new_t.shape[0])
                    new_t[:c] = old_t[:c]
                else:
                    c = min(old_t.shape[1], new_t.shape[1])
                    new_t.zero_()
                    new_t[:, :c] = old_t[:, :c]
                sd[k] = new_t
        if "head_mode.weight" in sd and sd["head_mode.weight"].shape != meta_pol.head_mode.weight.shape:
            old_mw = sd.pop("head_mode.weight")
            old_mb = sd.pop("head_mode.bias")
            new_mw = meta_pol.head_mode.weight.detach().clone()
            new_mb = meta_pol.head_mode.bias.detach().clone()
            cm = min(old_mw.shape[0], new_mw.shape[0])
            new_mw[:cm] = old_mw[:cm]
            new_mb[:cm] = old_mb[:cm]
            if new_mw.shape[0] > cm:
                new_mw[cm:].zero_()
                new_mb[cm:].zero_()
            sd["head_mode.weight"] = new_mw
            sd["head_mode.bias"] = new_mb
        meta_pol.load_state_dict(sd, strict=False)
        start_upd = 0
        print(f"Warm-started meta_{'v9' if is_v9 else 'v7_1'}_{weapon.value} from {lp} (prior upd={ck.get('update', '?')}, dim={meta_obs_dim}, modes={num_modes}, gates={gate_levels}) -> {out_dir}")

    snapshots: deque[BoutMetaTransformer] = deque(maxlen=max(4, int(getattr(args, "snapshot_pool", 6))))
    snapshots.append(copy.deepcopy(meta_pol).cpu().eval())

    # Micro executors & Tier-2 KV caches
    exec_p1 = BatchedMicroExecutor(N, weapon_idx, micro_root=micro_root, is_v6=True)
    exec_p2 = BatchedMicroExecutor(N, weapon_idx, micro_root=micro_root, is_v6=True)
    tac_cache_p1 = v7_tactics.init_cache(N, device="cpu")
    tac_cache_p2 = v7_tactics.init_cache(N, device="cpu")
    meta_cache_p1 = meta_pol.init_cache(N, device="cpu")
    meta_cache_p2 = meta_pol.init_cache(N, device="cpu")

    tracker_p1 = BoutSegmentTracker(N, weapon_idx, v9_mode=is_v9)
    tracker_p1_priv = BoutSegmentTracker(N, weapon_idx, v9_mode=is_v9) if use_asym else None
    tracker_p2 = BoutSegmentTracker(N, weapon_idx, v9_mode=is_v9)

    obs_p1 = np.zeros((N, OBS_DIM), dtype=np.float32)
    obs_p2 = np.zeros((N, OBS_DIM), dtype=np.float32)
    prev_p1 = np.zeros((N, OBS_DIM), dtype=np.float32)
    prev_p2 = np.zeros((N, OBS_DIM), dtype=np.float32)
    perc_p1 = BatchPerceptionDelayBuffer(N, OBS_DIM, getattr(args, "visual_delay", 0), getattr(args, "tactile_delay", 0), perspective_2d=use_persp, seed=args.seed + 101)
    perc_p2 = BatchPerceptionDelayBuffer(N, OBS_DIM, getattr(args, "visual_delay", 0), getattr(args, "tactile_delay", 0), perspective_2d=use_persp, seed=args.seed + 202)
    for lo, hi, env in buckets:
        o = env.reset()
        obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
    prev_p1[:] = obs_p1
    prev_p2[:] = obs_p2
    p1_perc = perc_p1.reset_all(obs_p1)
    p2_perc = perc_p2.reset_all(obs_p2)
    p1_prev_perc = p1_perc.copy()
    p2_prev_perc = p2_perc.copy()

    cur_opt_p1 = np.zeros(N, dtype=np.int64)
    cur_opt_p2 = np.zeros(N, dtype=np.int64)
    prev_scores_p1 = np.zeros(N, dtype=np.int32)
    prev_scores_p2 = np.zeros(N, dtype=np.int32)
    cur_mode_p1 = np.full(N, neutral_mode, dtype=np.int64)
    cur_mode_p2 = np.where(slot_opp_kind == 1, slot_opp_fixed_mode, neutral_mode).astype(np.int64)
    prev_lost_touch_p1 = np.zeros(N, dtype=bool)
    switched_after_loss_p1 = np.zeros(N, dtype=bool)
    consec_stalemates = np.zeros(N, dtype=np.int32)
    switched_after_stalemate_p1 = np.zeros(N, dtype=bool)
    prev_dist_p1 = (obs_p1[:, 0] * 7.0).copy()
    phrase_elapsed_s = np.zeros(N, dtype=np.float32)
    fast_loss_thresh = 1.2 if weapon == Weapon.SABRE else 2.5
    last_bout_done = np.ones(N, dtype=np.float32)

    T = args.rollout_steps
    print(
        f"v7.1 META-TRANSFORMER [{weapon.value.upper()} TX-{args.n_layers}L(d={args.d_model},L={args.seq_len})] | "
        f"envs={N} (16x{envs_per_bucket}) | score_limit={args.bout_score_limit} | T_meta={T} ({seg_decs}x{step_dt:.2f}s) | "
        f"updates={start_upd + 1}..{args.updates} | lr={args.lr} | train={train_dev}"
    )

    t_start = time.time()
    for upd in range(start_upd + 1, args.updates + 1):
        # Cosine LR decay
        frac = (upd - 1) / max(args.updates - 1, 1)
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now * float(pg.get("lr_mult", 1.0))
        adapt_bonus_scale = 0.05 * max(0.0, 1.0 - frac / 0.75)

        meta_pol.cpu().eval()
        cur_snap = snapshots[int(rng.integers(0, len(snapshots)))]

        buf_x = np.zeros((T, N, meta_obs_dim), dtype=np.float32)
        buf_priv = np.zeros((T, N, meta_obs_dim), dtype=np.float32) if use_asym else None
        buf_act = np.zeros((T, N), dtype=np.int64)
        buf_lp = np.zeros((T, N), dtype=np.float32)
        buf_val = np.zeros((T, N), dtype=np.float32)
        buf_rew = np.zeros((T, N), dtype=np.float32)
        buf_done = np.zeros((T, N), dtype=np.float32)  # 1.0 if bout ended BEFORE step t

        # Telemetry accumulators
        tot_t_w = tot_t_l = 0
        early_w = early_l = late_w = late_l = 0
        bout_w = bout_l = 0
        mode_counts = np.zeros(num_modes, dtype=np.int64)
        gate_sum = 0.0
        switches = 0
        total_decs = 0
        stalemate_cnt = 0
        stalemate_breaks = 0
        quick_losses = 0
        end_stam_5_sum = end_stam_5_cnt = 0.0
        end_stam_15_sum = end_stam_15_cnt = 0.0

        for step_k in range(T):
            # 1. Build meta tokens & select strategic modes + strength gate for P1 (and self-play P2)
            x_meta_p1 = tracker_p1.build_token(p1_perc, slot_p1_arch, slot_same_handed, step_dt=step_dt)
            buf_x[step_k] = x_meta_p1
            buf_done[step_k] = last_bout_done
            x_priv_t = None
            if use_asym and tracker_p1_priv is not None and buf_priv is not None:
                x_meta_priv = tracker_p1_priv.build_token(obs_p1, slot_p1_arch, slot_same_handed, step_dt=step_dt)
                buf_priv[step_k] = x_meta_priv
                x_priv_t = torch.from_numpy(x_meta_priv)

            act1_t, gate1_t, lp1_t, val1_t, meta_cache_p1 = meta_pol.act_step(
                torch.from_numpy(x_meta_p1), meta_cache_p1, x_priv=x_priv_t
            )
            act1_joint = act1_t.numpy()
            act1_mode = act1_joint // NUM_GATE_LEVELS
            cur_gate_p1 = gate1_t.unsqueeze(-1)  # [N, 1]
            gate_sum += float(gate1_t.sum().item())
            buf_act[step_k] = act1_joint
            buf_lp[step_k] = lp1_t.numpy()
            buf_val[step_k] = val1_t.numpy()

            switched = (act1_mode != cur_mode_p1) & (last_bout_done < 0.5)
            switches += int(np.sum(switched))
            total_decs += N
            switched_after_loss_p1 = switched & prev_lost_touch_p1
            switched_after_stalemate_p1 = switched & (consec_stalemates >= 2)
            cur_mode_p1[:] = act1_mode
            tracker_p1.prev_mode[:] = act1_mode
            for m_i in range(num_modes):
                mode_counts[m_i] += int(np.sum(act1_mode == m_i))

            # P2 meta selection for self-play slots
            m_sp = slot_opp_kind == 2
            cur_gate_p2 = torch.ones(N, 1, dtype=torch.float32)
            if np.any(m_sp):
                x_meta_p2 = tracker_p2.build_token(p2_perc, slot_p2_arch, slot_same_handed, step_dt=step_dt)
                act2_t, gate2_t, _, _, meta_cache_p2 = cur_snap.act_step(torch.from_numpy(x_meta_p2), meta_cache_p2)
                act2_mode = act2_t.numpy() // NUM_GATE_LEVELS
                cur_mode_p2[m_sp] = act2_mode[m_sp]
                cur_gate_p2[m_sp, 0] = gate2_t[m_sp]
                tracker_p2.prev_mode[m_sp] = act2_mode[m_sp]

            tracker_p1.reset_segment(np.ones(N, dtype=bool))
            if tracker_p1_priv is not None:
                tracker_p1_priv.prev_mode[:] = act1_mode
                tracker_p1_priv.reset_segment(np.ones(N, dtype=bool))
            tracker_p2.reset_segment(np.ones(N, dtype=bool))

            seg_rew = np.zeros(N, dtype=np.float32)
            seg_fleche_taken_pen = np.zeros(N, dtype=np.float32)
            seg_had_fleche = np.zeros(N, dtype=bool)
            seg_bout_done = np.zeros(N, dtype=bool)

            # 2. Roll forward `seg_decs` Tier-2 tactical decisions (~2.0s of live fencing)
            for _d in range(seg_decs):
                sid1 = _pick_skill_id_for_arch(p1_perc, slot_p1_arch, weapon.value)
                sid2 = _pick_skill_id_for_arch(p2_perc, slot_p2_arch, weapon.value)

                x1_tac = build_tactical_input(p1_perc, p1_prev_perc, sid1, slot_p1_lo_feats, cur_opt_p1, exec_p1.sub_ticks, num_skills=num_skills)
                x2_tac = build_tactical_input(p2_perc, p2_prev_perc, sid2, slot_p2_lo_feats, cur_opt_p2, exec_p2.sub_ticks, num_skills=num_skills)

                with torch.no_grad():
                    logits1, _, kv1, mk1 = v7_tactics.step_logits(torch.from_numpy(x1_tac), tac_cache_p1[0], tac_cache_p1[1])
                    tac_cache_p1 = (kv1, mk1)
                    b1 = mode_bias_t[torch.from_numpy(sid1), torch.from_numpy(cur_mode_p1)] * cur_gate_p1  # [N, 10]
                    t1 = mode_temps_t[torch.from_numpy(cur_mode_p1)].unsqueeze(-1) * args.tac_temp
                    opt1_np = torch.distributions.Categorical(logits=(logits1 + b1) / t1).sample().numpy()

                    logits2, _, kv2, mk2 = v7_tactics.step_logits(torch.from_numpy(x2_tac), tac_cache_p2[0], tac_cache_p2[1])
                    tac_cache_p2 = (kv2, mk2)
                    b2 = mode_bias_t[torch.from_numpy(sid2), torch.from_numpy(cur_mode_p2)] * cur_gate_p2
                    t2 = mode_temps_t[torch.from_numpy(cur_mode_p2)].unsqueeze(-1) * args.tac_temp
                    opt2_np = torch.distributions.Categorical(logits=(logits2 + b2) / t2).sample().numpy()

                cur_opt_p1[:] = opt1_np
                cur_opt_p2[:] = opt2_np
                exec_p1.assign_options(np.arange(N), [skills[sid1[i]].options[opt1_np[i]] for i in range(N)], same_handed=slot_same_handed)
                _sniper_opt = OptionSpec("ATOM", ATOM_PATIENT_LINE_SNIPER, (), "PatientLineSniper")
                _snap_pil_opt = OptionSpec("ATOM", ATOM_TEMPO_SNAP_PIL, (), "TempoSnapPiL")
                _fleche_opt = OptionSpec("ATOM", ATOM_AIP_SNIPER, (), "AiPSniper") if is_v14_2 else OptionSpec("ATOM", ATOM_OPP_FLECHE_RUSH, (), "OppFlecheRush")
                _bind_opt = OptionSpec("ATOM", ATOM_DISTANCE_BIND_LOCK, (), "DistanceBindLock")
                def _pick_sniper_opt(idx: int) -> OptionSpec:
                    if is_v13_3:
                        m3 = idx % 3
                        return _sniper_opt if m3 == 0 else (_snap_pil_opt if m3 == 1 else _fleche_opt)
                    return _snap_pil_opt if (is_v13_2 and idx % 2 == 1) else _sniper_opt
                exec_p2.assign_options(
                    np.arange(N),
                    [
                        _pick_sniper_opt(i) if slot_opp_kind[i] == 3
                        else (_bind_opt if slot_opp_kind[i] == 4 else skills[sid2[i]].options[opt2_np[i]])
                        for i in range(N)
                    ],
                    same_handed=slot_same_handed,
                )

                # Step physics `dec_every` x 4 = 8 or 12 ticks
                pre_step_stam_p1 = obs_p1[:, 53].copy()
                pre_step_stam_p2 = obs_p2[:, 53].copy()
                step_bout_done = np.zeros(N, dtype=bool)
                for _sub in range(dec_every):
                    act1_6d = exec_p1.step_15hz(p1_perc, p1_prev_perc, slot_same_handed)
                    act2_6d = exec_p2.step_15hz(p2_perc, p2_prev_perc, slot_same_handed)
                    if v12_adv_pool is not None:
                        v12_adv_pool.step_15hz(obs_p2, act2_6d)
                    prev_p1[:] = obs_p1
                    prev_p2[:] = obs_p2
                    p1_prev_perc[:] = p1_perc
                    p2_prev_perc[:] = p2_perc
                    actions = np.stack([act1_6d, act2_6d], axis=1)

                    for _f in range(4):
                        for lo, hi, env in buckets:
                            o, _r, done_b, _info = env.step(actions[lo:hi])
                            obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
                            if np.any(done_b):
                                step_bout_done[lo:hi] |= done_b
                                seg_bout_done[lo:hi] |= done_b
                    p1_perc = perc_p1.push_and_get(obs_p1)
                    p2_perc = perc_p2.push_and_get(obs_p2)
                    if is_v12_3 and (weapon != Weapon.SABRE):
                        in_fl = np.round(obs_p1[:, 5] * 7.0).astype(np.int64) == 5
                        seg_had_fleche |= in_fl
                        fl_taken = in_fl & (obs_p1[:, 49] > 0.25)
                        seg_fleche_taken_pen = np.minimum(seg_fleche_taken_pen + np.where(fl_taken, 0.05, 0.0), 0.15)

                tracker_p1.update(p1_perc)
                if tracker_p1_priv is not None:
                    tracker_p1_priv.update(obs_p1)
                tracker_p2.update(p2_perc)
                phrase_elapsed_s += step_dt

                # Detect touch score changes & full bout completions (obs[64]=my_score/15, obs[65]=opp_score/15)
                cur_s1 = np.round(obs_p1[:, 64] * 15.0).astype(np.int32)
                cur_s2 = np.round(obs_p1[:, 65] * 15.0).astype(np.int32)

                # If auto_reset triggered on bout completion, scores wrapped back to 0!
                bout_end_now = step_bout_done | ((cur_s1 < prev_scores_p1) | (cur_s2 < prev_scores_p2))
                scored_touch = (~bout_end_now) & (cur_s1 > prev_scores_p1)
                conceded_touch = (~bout_end_now) & (cur_s2 > prev_scores_p2)

                # v8.2 Stalemate Loop-Breaker: detect double-touches (epee) or non-scoring simultaneous/off-target halts
                cur_dist_p1 = obs_p1[:, 0] * 7.0
                double_touch = scored_touch & conceded_touch
                if is_v12_3 and (weapon != Weapon.SABRE):
                    fl_hit_mask = conceded_touch & (~double_touch) & seg_had_fleche
                    if np.any(fl_hit_mask):
                        seg_rew[fl_hit_mask] -= 0.25
                    seg_had_fleche[scored_touch | conceded_touch | bout_end_now] = False
                non_score_halt = (
                    (~bout_end_now)
                    & (~scored_touch)
                    & (~conceded_touch)
                    & (prev_dist_p1 < 2.80)
                    & (cur_dist_p1 >= 3.85)
                )
                stalemate_now = double_touch | non_score_halt
                if np.any(stalemate_now):
                    consec_stalemates[stalemate_now] += 1
                    stalemate_cnt += int(np.sum(stalemate_now))
                    if args.v8_2 or is_v9:
                        loop_stuck = stalemate_now & (consec_stalemates >= 2) & (~switched_after_stalemate_p1)
                        if is_v9_1 and weapon == Weapon.FOIL:
                            # Foil compounding stalemate penalty: -0.10 (2nd), -0.18 (3rd), -0.25 (4th+)
                            c_pen = np.where(consec_stalemates >= 4, 0.25, np.where(consec_stalemates == 3, 0.18, 0.10))
                            seg_rew[loop_stuck] -= c_pen[loop_stuck]
                        elif is_v9_1 and weapon == Weapon.SABRE:
                            # Sabre gentler compounding penalty so it breaks loops without abandoning PULL_CO/BOX_SURGE
                            c_pen = np.where(consec_stalemates >= 4, 0.12, np.where(consec_stalemates == 3, 0.08, 0.05))
                            seg_rew[loop_stuck] -= c_pen[loop_stuck]
                        else:
                            seg_rew[loop_stuck] -= 0.05

                if np.any(scored_touch | conceded_touch):
                    # Capture pre-touch bout context for v8.1 situational meta-style rewards
                    pre_diff = prev_scores_p1 - prev_scores_p2
                    pre_cw = tracker_p1.consec_wins.copy()
                    pre_cl = tracker_p1.consec_losses.copy()
                    tracker_p1.record_touch_outcome(scored_touch, conceded_touch)
                    if tracker_p1_priv is not None:
                        tracker_p1_priv.record_touch_outcome(scored_touch, conceded_touch)
                    tracker_p2.record_touch_outcome(conceded_touch, scored_touch)
                    w_only = scored_touch & (~conceded_touch)
                    l_only = conceded_touch & (~scored_touch)
                    seg_rew[w_only] += 1.0
                    seg_rew[l_only] -= 1.0
                    if args.meta_style_bonus > 0.0:
                        in_style = arch_style_mask[slot_p1_arch, cur_mode_p1]
                        seg_rew[w_only & in_style] += 0.65 * args.meta_style_bonus  # ~+0.08 base archetype identity
                        # Situational bout-context shift bonus (~+0.12) gated strictly on scoring a touch
                        is_cold = pre_cl >= 2.0
                        is_hot = (~is_cold) & (pre_cw >= 2.0)
                        is_trail = (~is_cold) & (~is_hot) & (pre_diff <= -2)
                        is_lead = (~is_cold) & (~is_hot) & (~is_trail) & (pre_diff >= 2)
                        ctx_match = (
                            (is_cold & (cur_mode_p1 == arch_ctx_modes[slot_p1_arch, 3]))
                            | (is_hot & (cur_mode_p1 == arch_ctx_modes[slot_p1_arch, 2]))
                            | (is_trail & (cur_mode_p1 == arch_ctx_modes[slot_p1_arch, 1]))
                            | (is_lead & (cur_mode_p1 == arch_ctx_modes[slot_p1_arch, 0]))
                        )
                        seg_rew[w_only & ctx_match] += args.meta_style_bonus
                    if is_v9:
                        # v9 Tired-State Olympian Style (+0.12) & "Smell Blood" Punish-Tired Opponent (+0.12), touch-gated
                        is_tired = pre_step_stam_p1 < 0.35
                        tired_match = is_tired & (cur_mode_p1 == arch_tired_modes[slot_p1_arch])
                        seg_rew[w_only & tired_match] += 0.12
                        opp_gassed = (pre_step_stam_p2 < 0.35) & ((pre_step_stam_p1 - pre_step_stam_p2) >= 0.20)
                        press_match = opp_gassed & ((cur_mode_p1 == press_m0) | (cur_mode_p1 == press_m1))
                        seg_rew[w_only & press_match] += 0.12
                    if args.v8_2 or is_v9:
                        broke_loop = w_only & switched_after_stalemate_p1
                        if np.any(broke_loop):
                            seg_rew[broke_loop] += 0.18 if is_v9_1 else 0.15
                            stalemate_breaks += int(np.sum(broke_loop))
                    if (is_v9_1 and weapon == Weapon.FOIL) or (is_v11_3 and weapon == Weapon.EPEE):
                        # Quick-loss reckless-rush penalty (<2.5s): Foil (v9.1+) and Epee (v11.3+)
                        quick_loss = l_only & (phrase_elapsed_s < fast_loss_thresh)
                        if np.any(quick_loss):
                            seg_rew[quick_loss] -= 0.15
                            quick_losses += int(np.sum(quick_loss))
                    if adapt_bonus_scale > 0.0:
                        seg_rew[w_only & switched_after_loss_p1] += adapt_bonus_scale
                    if is_v11_2:
                        # v11.2+: faster 1-loss adaptation in 5-touch bouts (+0.25) & Epee anti-double shaping
                        seg_rew[w_only & switched_after_loss_p1 & slot_is_5t] += 0.25
                        if weapon == Weapon.EPEE and np.any(double_touch):
                            if is_v11_3:
                                # v11.3 score-aware Epee double-touch shaping:
                                # -0.18 when trailing (don't help leader reach 15), -0.05 tied, 0.0 when leading
                                dbl_pen = np.where(pre_diff <= -1, 0.18, np.where(pre_diff == 0, 0.05, 0.0))
                                seg_rew[double_touch] -= dbl_pen[double_touch]
                            else:
                                seg_rew[double_touch] -= 0.05
                        if is_v11_3 and weapon == Weapon.EPEE and np.any(w_only):
                            # v11.3 universal Epee snipe-pick bonus (+0.10, strictly single-light gated):
                            #   1. Hand/wrist pick at range (>=1.90m, tip_y 0.85-1.32m) when opponent's blade is angled/off-line
                            #   2. Leg/foot pick (tip_y < 0.72m) when opponent is stepping/advancing/lunging forward
                            dist_prev = prev_p1[:, 0] * 7.0
                            my_tip_y = 1.24 + prev_p1[:, 28]
                            b_opp = prev_p1[:, 39:42] - prev_p1[:, 30:33]
                            b_opp_norm = np.linalg.norm(b_opp, axis=-1) + 1e-6
                            opp_angled = (np.hypot(b_opp[:, 1], b_opp[:, 2]) / b_opp_norm) > 0.35
                            bg_prev = np.linalg.norm(prev_p1[:, 21:24] - prev_p1[:, 36:39], axis=-1)
                            hand_pick = (dist_prev >= 1.90) & (my_tip_y >= 0.85) & (my_tip_y <= 1.32) & (opp_angled | (bg_prev > 0.35))
                            opp_fw = np.round(prev_p1[:, 10] * 7.0).astype(np.int32)
                            opp_stepping = np.isin(opp_fw, (1, 2, 4, 5, 7)) | ((prev_p1[:, 1] * 5.0) > 0.35)
                            leg_pick = (my_tip_y < 0.72) & opp_stepping
                            seg_rew[w_only & (hand_pick | leg_pick)] += 0.10
                    prev_lost_touch_p1[l_only] = True
                    prev_lost_touch_p1[w_only] = False
                    switched_after_loss_p1[w_only | l_only] = False
                    consec_stalemates[w_only | l_only] = 0
                    switched_after_stalemate_p1[w_only | l_only] = False

                    tot_t_w += int(np.sum(w_only))
                    tot_t_l += int(np.sum(l_only))
                    touch_num = prev_scores_p1 + prev_scores_p2 + 1
                    early_w += int(np.sum(w_only & (touch_num <= 4)))
                    early_l += int(np.sum(l_only & (touch_num <= 4)))
                    late_w += int(np.sum(w_only & (touch_num >= 5)))
                    late_l += int(np.sum(l_only & (touch_num >= 5)))

                    touch_reset = scored_touch | conceded_touch
                    exec_p1.reset_mask(touch_reset)
                    exec_p2.reset_mask(touch_reset)

                if np.any(bout_end_now):
                    # Infer bout winner from last pre-reset score (whoever was ahead or reached limit-1)
                    won_bout = bout_end_now & (prev_scores_p1 >= prev_scores_p2)
                    lost_bout = bout_end_now & (prev_scores_p2 > prev_scores_p1)
                    seg_rew[won_bout] += 2.0
                    seg_rew[lost_bout] -= 2.0
                    if is_v9:
                        # v9 End-of-bout stamina pacing shaper:
                        #   -0.25 if >50% stamina left on a loss or narrow win (margin <= 3)
                        #   +0.15 if <25% stamina left on a win or close loss (margin <= 3)
                        margin = prev_scores_p1 - prev_scores_p2
                        leftover_pen = bout_end_now & (pre_step_stam_p1 > 0.50) & (lost_bout | (margin <= 3))
                        effort_bonus = bout_end_now & (pre_step_stam_p1 < 0.25) & (won_bout | ((-margin) <= 3))
                        seg_rew[leftover_pen] -= 0.25
                        seg_rew[effort_bonus] += 0.15
                        m5 = bout_end_now & slot_is_5t
                        m15 = bout_end_now & (~slot_is_5t)
                        if np.any(m5):
                            end_stam_5_sum += float(pre_step_stam_p1[m5].sum())
                            end_stam_5_cnt += float(np.sum(m5))
                        if np.any(m15):
                            end_stam_15_sum += float(pre_step_stam_p1[m15].sum())
                            end_stam_15_cnt += float(np.sum(m15))
                    bout_w += int(np.sum(won_bout))
                    bout_l += int(np.sum(lost_bout))

                    # Reset bout-level state & resample hidden exploiter mode for next bout
                    done_t = torch.from_numpy(bout_end_now)
                    BoutMetaTransformer.reset_cache_mask(meta_cache_p1, done_t)
                    BoutMetaTransformer.reset_cache_mask(meta_cache_p2, done_t)
                    tac_cache_p1[0][:, done_t, :, :] = 0.0
                    tac_cache_p1[1][done_t, :] = 0.0
                    tac_cache_p2[0][:, done_t, :, :] = 0.0
                    tac_cache_p2[1][done_t, :] = 0.0
                    exec_p1.reset_mask(bout_end_now)
                    exec_p2.reset_mask(bout_end_now)
                    if v12_adv_pool is not None:
                        v12_adv_pool.reset_slots(np.flatnonzero(bout_end_now), rng)
                    tracker_p1.reset_bout(bout_end_now)
                    if tracker_p1_priv is not None:
                        tracker_p1_priv.reset_bout(bout_end_now)
                    tracker_p2.reset_bout(bout_end_now)
                    prev_lost_touch_p1[bout_end_now] = False
                    switched_after_loss_p1[bout_end_now] = False
                    consec_stalemates[bout_end_now] = 0
                    switched_after_stalemate_p1[bout_end_now] = False
                    prev_p1[bout_end_now] = obs_p1[bout_end_now]
                    prev_p2[bout_end_now] = obs_p2[bout_end_now]

                touch_or_bout_reset = scored_touch | conceded_touch | non_score_halt | bout_end_now
                if np.any(touch_or_bout_reset):
                    perc_p1.reset_slots(touch_or_bout_reset, obs_p1)
                    perc_p2.reset_slots(touch_or_bout_reset, obs_p2)
                    p1_perc[touch_or_bout_reset] = obs_p1[touch_or_bout_reset]
                    p2_perc[touch_or_bout_reset] = obs_p2[touch_or_bout_reset]
                    p1_prev_perc[touch_or_bout_reset] = obs_p1[touch_or_bout_reset]
                    p2_prev_perc[touch_or_bout_reset] = obs_p2[touch_or_bout_reset]

                    # Resample hidden opponent mode on Fixed-Mode Exploiter slots
                    exp_reset = bout_end_now & (slot_opp_kind == 1)
                    if np.any(exp_reset):
                        new_m = np.array([active_modes_list[int(k)] for k in rng.integers(0, len(active_modes_list), size=int(np.sum(exp_reset)))], dtype=np.int64)
                        slot_opp_fixed_mode[exp_reset] = new_m
                        cur_mode_p2[exp_reset] = new_m

                prev_scores_p1[:] = np.where(bout_end_now, 0, cur_s1)
                prev_scores_p2[:] = np.where(bout_end_now, 0, cur_s2)
                prev_dist_p1[:] = cur_dist_p1
                phrase_elapsed_s[scored_touch | conceded_touch | non_score_halt | bout_end_now] = 0.0

            if is_v12_3 and (weapon != Weapon.SABRE):
                seg_rew -= seg_fleche_taken_pen
            buf_rew[step_k] = seg_rew
            last_bout_done = seg_bout_done.astype(np.float32)

        # Bootstrap final value
        with torch.no_grad():
            x_last = tracker_p1.build_token(p1_perc, slot_p1_arch, slot_same_handed, step_dt=step_dt)
            xp_last = (
                torch.from_numpy(tracker_p1_priv.build_token(obs_p1, slot_p1_arch, slot_same_handed, step_dt=step_dt))
                if tracker_p1_priv is not None
                else None
            )
            _, _, _, last_val_t, _ = meta_pol.act_step(torch.from_numpy(x_last), meta_cache_p1, x_priv=xp_last)
            next_val = last_val_t.numpy()

        # GAE (gamma=0.98 across ~2s macro-steps -> ~100s horizon covering full 15-touch bout!)
        adv = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            if t == T - 1:
                nt = 1.0 - last_bout_done
                nv = next_val
            else:
                nt = 1.0 - buf_done[t + 1]
                nv = buf_val[t + 1]
            delta = buf_rew[t] + args.gamma * nv * nt - buf_val[t]
            last_gae = delta + args.gamma * args.gae_lambda * nt * last_gae
            adv[t] = last_gae
        ret = adv + buf_val
        adv_norm = (adv - adv.mean()) / (adv.std() + 1e-8)

        # PPO update on GPU (`train_dev`)
        meta_pol.to(train_dev).train()
        x_t = torch.from_numpy(buf_x).to(train_dev)
        priv_t = torch.from_numpy(buf_priv).to(train_dev) if (use_asym and buf_priv is not None) else None
        act_t = torch.from_numpy(buf_act).to(train_dev)
        old_lp_t = torch.from_numpy(buf_lp).to(train_dev)
        done_t = torch.from_numpy(buf_done).to(train_dev)
        adv_t = torch.from_numpy(adv_norm).to(train_dev)
        ret_t = torch.from_numpy(ret).to(train_dev)

        mb_size = max(1, N // 4)
        approx_kl = 0.0
        ent_val = 0.0
        n_mb = 0
        for _ep in range(args.ppo_epochs):
            perm = torch.randperm(N, device=train_dev)
            for start in range(0, N, mb_size):
                b = perm[start : start + mb_size]
                lp, ent, vals = meta_pol.evaluate_seq(
                    x_t[:, b], act_t[:, b], done_t[:, b], x_priv_seq=(priv_t[:, b] if priv_t is not None else None)
                )
                ratio = torch.exp(lp - old_lp_t[:, b])
                pg1 = -adv_t[:, b] * ratio
                pg2 = -adv_t[:, b] * torch.clamp(ratio, 1.0 - args.clip_coef, 1.0 + args.clip_coef)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((vals - ret_t[:, b]) ** 2).mean()
                ent_loss = ent.mean()
                loss = pg_loss + 0.5 * v_loss - args.ent_coef * ent_loss

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(meta_pol.parameters(), 0.5)
                optimizer.step()

                approx_kl += float((old_lp_t[:, b] - lp).mean().item())
                ent_val += float(ent_loss.item())
                n_mb += 1

        approx_kl /= max(n_mb, 1)
        ent_val /= max(n_mb, 1)

        if upd % 25 == 0:
            snapshots.append(copy.deepcopy(meta_pol).cpu().eval())

        if upd == 1 or upd % args.log_interval == 0 or upd == args.updates:
            elapsed = max(time.time() - t_start, 1e-3)
            upd_s = (upd - start_upd) / elapsed
            t_wr = 100.0 * tot_t_w / max(tot_t_w + tot_t_l, 1)
            e_wr = 100.0 * early_w / max(early_w + early_l, 1)
            l_wr = 100.0 * late_w / max(late_w + late_l, 1)
            b_wr = 100.0 * bout_w / max(bout_w + bout_l, 1)
            sw_pct = 100.0 * switches / max(total_decs, 1)
            top_m_idx = int(np.argmax(mode_counts))
            top_m_pct = 100.0 * mode_counts[top_m_idx] / max(mode_counts.sum(), 1)
            stl_str = f" stl={stalemate_cnt}(brk={stalemate_breaks})" if (args.v8_2 or is_v9) else ""
            if is_v9:
                pace_pct = 100.0 * mode_counts[5] / max(mode_counts.sum(), 1)
                es5 = 100.0 * end_stam_5_sum / max(end_stam_5_cnt, 1.0)
                es15 = 100.0 * end_stam_15_sum / max(end_stam_15_cnt, 1.0)
                stl_str += f" pace={pace_pct:4.1f}% endStam(5t={es5:4.1f}%/15t={es15:4.1f}%)"
                if is_v9_1:
                    stl_str += f" qL={quick_losses}"
            print(
                f"[META-{weapon.value.upper()} Upd {upd:4d}/{args.updates}] {upd_s:4.2f} upd/s | "
                f"tWR={t_wr:5.1f}% (early={e_wr:4.1f}% late={l_wr:4.1f}%) bWR={b_wr:5.1f}% ({bout_w}-{bout_l}) | "
                f"ent={ent_val:.2f} sw={sw_pct:4.1f}% g={gate_sum/max(total_decs,1):.2f} top={mode_names[top_m_idx][:7]}({top_m_pct:4.1f}%) kl={approx_kl:.4f}{stl_str}"
            )

        if args.eval_interval > 0 and (upd % args.eval_interval == 0 or upd == args.updates):
            _tac_ts = None
            if is_v13 and args.tactics_ckpt:
                _cand_ts = Path(args.tactics_ckpt).parent / f"tactics_v6_{weapon.value}_policy.ts.pt"
                if _cand_ts.exists():
                    _tac_ts = _cand_ts
            val_wr, val_ind = run_meta_live_validation(
                meta_pol, weapon.value, mode_bias_np, out_dir,
                blade_segments=args.blade_segments, seg_decs=seg_decs,
                val_vs_v12_4=is_v13, val_vs_v13_1=is_v13_2, val_vs_v13_2=is_v13_3,
                val_vs_v13_3=is_v14, val_vs_v14_0=is_v14_1, val_vs_v14_1=is_v14_2,
                fleche_enabled=not bool(getattr(args, "no_fleche", False)),
                en_garde_v2_enabled=bool(getattr(args, "en_garde_v2", False)),
                offhand_v2_enabled=bool(getattr(args, "offhand_v2", False)),
                tactics_ts_path=_tac_ts,
            )
            is_best = (val_wr, val_ind) > best_val_score
            if is_best:
                best_val_score = (val_wr, val_ind)
                export_meta_checkpoint(meta_pol, weapon.value, mode_bias_np, out_dir, filename_prefix="best", quiet=True, seg_decs=seg_decs)
            tag_b = " ** NEW BEST -> best_policy.ts.pt **" if is_best else ""
            val_lbl = "v14.1 (18b 15t v2)" if is_v14_2 else ("v14.0 (18b 15t v2)" if is_v14_1 else ("v13.3 (18b 15t no-fleche)" if is_v14 else ("v13.2 (18b 15t Oly)" if is_v13_3 else ("v13.1 (18b 15t Oly)" if is_v13_2 else ("v12.4 (18b 15t Oly)" if is_v13 else "v7.0 (16b 15t Oly)")))))
            lg_str = ""
            if meta_pol.n_loops > 1 and meta_pol.loop_out_gate is not None:
                lg_mean = float(torch.tanh(meta_pol.loop_out_gate).abs().mean().item())
                le_norm = float(meta_pol.loop_in_emb.norm().item()) if meta_pol.loop_in_emb is not None else 0.0
                lg_str = f" | loopGate={lg_mean:.3f} loopEmb={le_norm:.3f}"
            print(f"  >> VAL [META-{weapon.value.upper()} u={upd:4d}] vs {val_lbl}: WR={val_wr:5.1f}% Ind={val_ind:+.2f}/b{lg_str}{tag_b}")

        if upd % args.save_interval == 0 or upd == args.updates:
            torch.save(
                {
                    "update": upd,
                    "policy": meta_pol.cpu().state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "mode_logit_bias": mode_bias_np,
                    "best_val_score": best_val_score,
                },
                out_dir / "latest.pt",
            )
            if upd == args.updates or upd % args.save_interval == 0:
                export_meta_checkpoint(meta_pol, weapon.value, mode_bias_np, out_dir, quiet=(upd != args.updates), seg_decs=seg_decs)


def main() -> None:
    p = argparse.ArgumentParser(description="v7.1 Bout-Scale Meta-Transformer PPO Trainer")
    p.add_argument("--weapon", type=str, required=True, choices=["epee", "foil", "sabre"])
    p.add_argument("--num-envs", type=int, default=64, help="Parallel multi-touch bouts (multiple of 16)")
    p.add_argument("--bout-score-limit", type=int, default=10, help="Touches per training bout")
    p.add_argument("--rollout-steps", type=int, default=24, help="0.5 Hz macro-steps per PPO update (~48s/env)")
    p.add_argument("--updates", type=int, default=400)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--n-loops", type=int, default=1, help="v13.0: weight-tied depth loops in BoutMetaTransformer (2 = 4 effective layers)")
    p.add_argument("--loop-gate-init", type=float, default=0.0, help="v13.1: initial value for loop_out_gate (0.0=identity, 0.15=open Pass-2 gate)")
    p.add_argument("--loop-lr-mult", type=float, default=20.0, help="v13.0: LR multiplier for loop_out_gate & loop_in_emb param group (e.g. 20x -> 1e-3)")
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--seq-len", type=int, default=64)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=5e-5)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.20)
    p.add_argument("--ent-coef", type=float, default=0.015)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--mode-boost", type=float, default=0.55)
    p.add_argument("--mode-dampen", type=float, default=-0.15)
    p.add_argument("--tac-temp", type=float, default=0.50, help="Tier-2 sampling temp matching live bot operating sharpness")
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--blade-segments", type=int, default=8)
    p.add_argument("--tactics-ckpt", type=str, default="")
    p.add_argument("--micro-skills-dir", type=str, default=str(REPO_ROOT / "checkpoints" / "skills_v7_adversarial"))
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--resume-from", type=str, default="", help="Warm-start from a prior Meta-Transformer latest.pt")
    p.add_argument("--v8", action="store_true", help="Use v8 18-Olympian 12-skill / 6-archetype setup")
    p.add_argument("--v8_1", action="store_true", help="Use v8.1 24-Olympian 16-skill / 8-archetype setup with sampled gate g")
    p.add_argument("--v8_2", action="store_true", help="Use v8.2 24-Olympian setup with weapon-tailored gate levels and stalemate loop-breaker")
    p.add_argument("--v9", action="store_true", help="Use v9 persistent stamina setup (45-d token, 6 modes w/ PACE_CONSERVE, 5t/15t mix, stamina rewards)")
    p.add_argument("--v9_1", action="store_true", help="Use v9.1 setup (v9 + stronger stalemate loop-breaker + obs[43] opp_row fix)")
    p.add_argument("--v9_2", action="store_true", help="Use v9.2 setup (v9.1 + Foil anti-loop defensive skills & true OFF/DEF skill routing)")
    p.add_argument("--v10", action="store_true", help="Use v10 setup (v9.2 + Leap micro-skills + Opponent-Only Perception Delay)")
    p.add_argument("--v10_2", action="store_true", help="Use v10.2 high-frequency 1.0s + touch-reset Meta cadence (seq_len=128, T_meta=48, gamma=0.99)")
    p.add_argument("--v11", action="store_true", help="Use v11 Asymmetric Actor-Critic + 2D Perspective + 1.0s Meta cadence")
    p.add_argument("--v11_1", action="store_true", help="Use v11.1 9-Archetype (24 Olympians + Nedo Nadi) + classical skills setup")
    p.add_argument("--v11_2", action="store_true", help="Use v11.2 Human-Hardened Patient Line-Sniper Meta + faster 5t adaptation + Epee anti-double")
    p.add_argument("--v11_3", action="store_true", help="Use v11.3 Epee tactical patience (8.0s Tier-2, quick-loss <2.5s pen, score-aware double-touch)")
    p.add_argument("--v11_4", action="store_true", help="Use v11.4 Tall Point-in-Line + Distance-Bind precision drills (10%% from frozen-neutral, 0%% PFSP stolen) across all 3 weapons")
    p.add_argument("--v12", action="store_true", help="Use v12 Cross-Meta League: ~18%% LIVE v11.4 adapted cross-weapon visitors from the other 2 weapons inside non-PFSP slots")
    p.add_argument("--v12_1", action="store_true", help="Use v12.1 Cross-Meta League: ~18%% LIVE v12 adapted cross-weapon visitors under high_fleche_cost=True")
    p.add_argument("--v12_2", action="store_true", help="Use v12.2 Footwork-v2 Cross-Meta League: ~18%% LIVE v12.1 adapted cross-weapon visitors under footwork_v2_enabled=True")
    p.add_argument("--v12_3", action="store_true", help="Use v12.3 Footwork-v2 Polish: ~18%% LIVE v12.2 visitors + mid-flèche blade-taken (-0.05) & flèche-got-hit (-0.25) cues")
    p.add_argument("--v12_4", action="store_true", help="Use v12.4 Slow-Flèche (3.8 m/s + 20%% CoM) Cross-Meta League: ~18%% LIVE v12.3 visitors + v12.3 flèche cues")
    p.add_argument("--v13", action="store_true", help="Use v13.0 Modern League: v12.4 visitors + 18-bout v12.4 live validation")
    p.add_argument("--v13_2", action="store_true", help="Use v13.2 Anti-PiL Hardening: 50/50 Static + Tempo-Snap PiL snipers + v13.1 validation")
    p.add_argument("--v13_3", action="store_true", help="Use v13.3 Human-Meta Polish: 33/33/33 Static PiL + Tempo-Snap PiL + Opp-Flèche rush + v13.2 validation")
    p.add_argument("--v14", action="store_true", help="Use v14.0 No-Flèche Generation: enables --no-fleche + v13.3 live validation under fleche_enabled=False")
    p.add_argument("--v14_1", action="store_true", help="Use v14.1 En-Garde v2 + Aerobic Stamina: enables --v14 --no-fleche --en-garde-v2 + v14.0 live validation")
    p.add_argument("--v14_2", action="store_true", help="Use v14.2 Fluidity & Tempo Respect: enables --v14_1 --offhand-v2 + AiP stop-hit predator + v14.1 live validation")
    p.add_argument("--no-fleche", action="store_true", help="Completely disable FootworkCmd::Fleche in all weapons (fleche_enabled=False)")
    p.add_argument("--en-garde-v2", action="store_true", help="Enable coach-refined en_garde_v2_enabled posture across all 3 weapons")
    p.add_argument("--offhand-v2", action="store_true", help="Enable relaxed modern offhand_v2_enabled posture across all 3 weapons")
    p.add_argument("--sniper-opp", action="store_true", help="v11.2+: 15%% Tall Patient Line-Sniper opponent slots")
    p.add_argument("--rand-builds", action="store_true", help="v11.1+: ~15%% skewed/suboptimal opponent heights & stat builds")
    p.add_argument("--snapshot-pool", type=int, default=6, help="PFSP Meta snapshot ring size (12 for v11.1)")
    p.add_argument("--perspective-2d", action="store_true", help="v11+: egocentric 2D perspective + d^2 depth noise + occlusion")
    p.add_argument("--asymmetric-critic", action="store_true", help="v11+: privileged 0ms true-3D critic during PPO")
    p.add_argument("--seg-decs", type=int, default=0, help="Override Tier-2 decisions per Tier-3 Meta step (0=auto)")
    p.add_argument("--visual-delay", type=int, default=0, help="v10+: opponent visual perception delay in 15 Hz steps (2 = 133 ms)")
    p.add_argument("--tactile-delay", type=int, default=0, help="v10+: blade-feel tactile delay in 15 Hz steps (1 = 67 ms)")
    p.add_argument("--pfsp-league", action="store_true", help="50%% PFSP self-play Meta snapshots + archetype meta-style rewards")
    p.add_argument("--meta-style-bonus", type=float, default=0.0, help="Gated touch-score bonus for archetype-aligned meta mode (auto 0.12 if --pfsp-league)")
    p.add_argument("--save-interval", type=int, default=50)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=7101)
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()
    if args.pfsp_league and args.meta_style_bonus == 0.0:
        args.meta_style_bonus = 0.12
    if not args.out_dir:
        args.out_dir = str(REPO_ROOT / "checkpoints" / f"meta_v7_1_{args.weapon}")
    train_meta(args)


if __name__ == "__main__":
    main()
