#!/usr/bin/env python3
"""v12 Cross-Weapon Residual Logit Adapter Trainer (6 directed shared adapters).

Freezes a source weapon's v11.4 Tier-1 micro-skills + Tier-2 Tactics Transformer +
Tier-3 Meta-Transformer and trains a compact (~30K param) zero-initialized residual MLP
adapter `delta_logits = adapter(x_tac)` against live native v11.4 bots of the target weapon.

Usage:
    PYTHONPATH=python .venv/bin/python python/rl_skills/v12_cross_weapon_adapter_rl.py \
        --src foil --dst epee --updates 200 --blade-segments 8
"""

from __future__ import annotations

import argparse
from dataclasses import replace as dc_replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import sim_py
import torch
import torch.nn as nn
from torch.distributions import Categorical

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.perception import BatchPerceptionDelayBuffer
from fencing_sdk.types import Weapon
from rl_skills.common import AUG_OBS_DIM, OBS_DIM, WEAPON_TO_IDX, select_devices
from rl_skills.meta_transformer import (
    BoutMetaTransformer,
    BoutSegmentTracker,
    V9_META_MODE_TEMPS,
    V9_META_OBS_DIM,
    V9_NUM_META_MODES,
    WEAPON_GATE_LEVELS,
    build_mode_logit_bias_from_specs,
)
from rl_skills.tactical_transformer import TacticalOptionTransformer
from rl_skills.tactics_v5_common import (
    AdversarialBotPool,
    BatchedMicroExecutor,
    DECISION_EVERY,
    NUM_OPTIONS,
    TACTICAL_OBS_DIM,
    build_tactical_input,
    encode_loadout_features,
)
from rl_skills.tactics_v5_2_league import (
    CAT_ABSENCE,
    CAT_BEAT,
    CAT_BIND,
    CAT_DIRECT,
    CAT_FLECHE,
    CAT_FLICK,
    CAT_FLOAT,
    CAT_FREEZE,
    CAT_HAND,
    CAT_LOW,
    CAT_PARRY,
    CAT_PULL,
    CAT_RETRACT,
    CAT_WHIP,
    StyleBonusTracker,
    _label_to_cat_mask,
)

# 10 shared semantic tactical categories for Nedo Nadi cross-weapon category distillation
_SEMANTIC_CATS = (
    CAT_PARRY,
    CAT_BIND,
    CAT_BEAT,
    CAT_PULL,
    CAT_ABSENCE,
    CAT_RETRACT,
    CAT_FLOAT,
    CAT_FREEZE,
    CAT_FLICK | CAT_WHIP,
    CAT_DIRECT | CAT_HAND | CAT_LOW | CAT_FLECHE,
)
_NUM_SEM_CATS = len(_SEMANTIC_CATS) + 1  # +1 fallback "other" bucket


def _build_nadi_cat_matrix(skills) -> np.ndarray:
    """Returns [2, 10, _NUM_SEM_CATS] row-normalized projection from Nadi's 2 skills' options to shared categories."""
    mat = np.zeros((2, NUM_OPTIONS, _NUM_SEM_CATS), dtype=np.float32)
    for k, sid in enumerate((16, 17)):
        for oi, opt in enumerate(skills[sid].options):
            cm = _label_to_cat_mask(opt.label)
            matched = False
            for ci, bit in enumerate(_SEMANTIC_CATS):
                if (cm & bit) != 0:
                    mat[k, oi, ci] = 1.0
                    matched = True
            if not matched:
                mat[k, oi, -1] = 1.0
            mat[k, oi] /= max(mat[k, oi].sum(), 1e-6)
    return mat


class CrossWeaponAdapterActor(nn.Module):
    """Exportable TorchScript residual logit adapter (~30K params, zero-init output)."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, num_options: int = NUM_OPTIONS) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.head = nn.Linear(hidden_dim, num_options)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.net(x))


class CrossWeaponAdapterAC(nn.Module):
    """Asymmetric Actor-Critic wrapper: 2D delayed actor + 0ms true-3D critic."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, num_options: int = NUM_OPTIONS) -> None:
        super().__init__()
        self.actor = CrossWeaponAdapterActor(in_dim, hidden_dim, num_options)
        self.critic = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x_actor: torch.Tensor, x_critic: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(x_actor), self.critic(x_critic).squeeze(-1)


def _load_src_skills(src: str):
    if src == "epee":
        from rl_skills.tactics_v11_3_epee_rl import EPEE_V113_TACTICAL_SKILLS
        return Weapon.EPEE, EPEE_V113_TACTICAL_SKILLS
    if src == "foil":
        from rl_skills.tactics_v11_2_foil_rl import FOIL_V112_TACTICAL_SKILLS
        return Weapon.FOIL, FOIL_V112_TACTICAL_SKILLS
    from rl_skills.tactics_v11_2_sabre_rl import SABRE_V112_TACTICAL_SKILLS
    return Weapon.SABRE, SABRE_V112_TACTICAL_SKILLS


def _load_v114_bot_classes(weapon: str):
    if weapon == "epee":
        from bots.epee_v11_4 import ALL_EPEE_V114_BOTS
        return ALL_EPEE_V114_BOTS
    if weapon == "foil":
        from bots.foil_v11_4 import ALL_FOIL_V114_BOTS
        return ALL_FOIL_V114_BOTS
    from bots.sabre_v11_4 import ALL_SABRE_V114_BOTS
    return ALL_SABRE_V114_BOTS


def _export_adapter(ac: CrossWeaponAdapterAC, in_dim: int, src: str, dst: str, out_dir: Path, upd: int) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    actor_cpu = ac.actor.cpu().eval()
    example = torch.zeros(1, in_dim, dtype=torch.float32)
    traced = torch.jit.trace(actor_cpu, example)
    ts_path = out_dir / "adapter.ts.pt"
    traced.save(str(ts_path))
    meta = {
        "src_weapon": src,
        "dst_weapon": dst,
        "in_dim": in_dim,
        "num_options": NUM_OPTIONS,
        "update": upd,
        "params": sum(p.numel() for p in actor_cpu.parameters()),
    }
    (out_dir / "adapter_meta.json").write_text(json.dumps(meta, indent=2))
    return ts_path


def _quick_live_val(src: str, dst: str, adapter_ts: Path, blade_segments: int = 8) -> tuple[float, float]:
    """Quick 27-bout 5-touch live eval (all 9 src bots vs 3 diverse native dst bots)."""
    from fencing_sdk.eval.arena import run_match
    import fencing_sdk.skills.tactical_v5 as tv5

    src_bots = _load_v114_bot_classes(src)
    dst_bots = _load_v114_bot_classes(dst)
    dst_w = {"epee": Weapon.EPEE, "foil": Weapon.FOIL, "sabre": Weapon.SABRE}[dst]
    # Pick 3 strong representative native opponents (indices 0, 2, 4)
    opp_subset = [dst_bots[0], dst_bots[2], dst_bots[4]]

    old_ov = dict(tv5._V12_ADAPTER_OVERRIDE)
    tv5._V12_ADAPTER_OVERRIDE[(src, dst)] = adapter_ts
    tv5._BOUT_META_RUNTIMES.clear()
    wins = losses = ts = tr = 0
    try:
        for i, s_cls in enumerate(src_bots):
            for j, d_cls in enumerate(opp_subset):
                a = s_cls()
                a.loadout = dc_replace(a.loadout, weapon=dst_w)
                b = d_cls()
                res = run_match(
                    a, b, seed=61000 + i * 10 + j, score_limit=5, bout_duration_secs=180.0,
                    max_ticks=10800, blade_segments=blade_segments, max_actions_per_sec=15,
                    downward_buckle_enabled=True,
                )
                if res.score_p1 >= res.score_p2:
                    wins += 1
                else:
                    losses += 1
                ts += res.score_p1
                tr += res.score_p2
    finally:
        tv5._V12_ADAPTER_OVERRIDE.clear()
        tv5._V12_ADAPTER_OVERRIDE.update(old_ov)
        tv5._BOUT_META_RUNTIMES.clear()
    tot = max(wins + losses, 1)
    return 100.0 * wins / tot, (ts - tr) / float(tot)


def train_adapter(args: argparse.Namespace) -> None:
    src = args.src
    dst = args.dst
    assert src != dst, "--src and --dst must be different weapons"

    src_w, src_skills = _load_src_skills(src)
    dst_w = {"epee": Weapon.EPEE, "foil": Weapon.FOIL, "sabre": Weapon.SABRE}[dst]
    src_w_idx = WEAPON_TO_IDX[src]
    dst_w_idx = WEAPON_TO_IDX[dst]
    is_dst_epee = dst == "epee"
    is_dst_foil = dst == "foil"
    is_dst_sabre = dst == "sabre"

    num_skills = len(src_skills)
    in_dim = TACTICAL_OBS_DIM + (num_skills - 8)
    dec_every = 2 if is_dst_sabre else DECISION_EVERY
    step_dt = (4 * dec_every) / 60.0
    max_dec = 40 if is_dst_epee else (24 if is_dst_sabre else 22)

    _, train_dev = select_devices(args.device)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    # 1. Load frozen v11.4 Tier-2 Tactics Transformer (source weapon)
    tac_ckpt = REPO_ROOT / "checkpoints" / f"tactics_v11_4_league_{src}" / "latest.pt"
    ck_t2 = torch.load(tac_ckpt, map_location="cpu", weights_only=False)
    t2_pol = TacticalOptionTransformer(
        in_dim=in_dim, num_skills=num_skills, num_options=NUM_OPTIONS,
        d_model=192, n_layers=2, n_heads=4, seq_len=64, asymmetric_critic=True,
    )
    t2_pol.load_state_dict(ck_t2["policy"], strict=False)
    t2_pol.eval()
    for p in t2_pol.parameters():
        p.requires_grad_(False)

    # 2. Load frozen v11.4 Tier-3 Meta-Transformer (source weapon)
    meta_ckpt = REPO_ROOT / "checkpoints" / f"meta_v11_4_league_{src}" / "latest.pt"
    ck_m = torch.load(meta_ckpt, map_location="cpu", weights_only=False)
    meta_pol = BoutMetaTransformer(
        in_dim=V9_META_OBS_DIM, num_modes=V9_NUM_META_MODES,
        d_model=128, n_layers=2, n_heads=4, seq_len=128,
        gate_levels=WEAPON_GATE_LEVELS[src], asymmetric_critic=True,
    )
    meta_pol.load_state_dict(ck_m["policy"], strict=False)
    meta_pol.eval()
    for p in meta_pol.parameters():
        p.requires_grad_(False)
    mode_bias_np = build_mode_logit_bias_from_specs(src_skills, weapon_name=src, boost=0.55, dampen=-0.15, num_modes=V9_NUM_META_MODES)
    mode_bias_t = torch.from_numpy(mode_bias_np)
    mode_temps_t = torch.tensor(V9_META_MODE_TEMPS, dtype=torch.float32)
    meta_seg_decs = 8 if src == "sabre" else 5

    # 2b. Optional Nedo Nadi cross-weapon semantic category distillation teacher (target-weapon v11.4 NadiBot!)
    use_nadi_distill = float(getattr(args, "nadi_distill_coef", 0.0)) > 0.0
    dst_t2_pol = None
    dst_nadi_cache = None
    nadi_src_mat_t = None
    nadi_dst_mat_np = None
    nadi_slots = np.flatnonzero(np.isin(np.arange(num_skills), (16, 17)))  # placeholder, updated after slot_sid built
    if use_nadi_distill:
        _, dst_skills = _load_src_skills(dst)
        dst_tac_ckpt = REPO_ROOT / "checkpoints" / f"tactics_v11_4_league_{dst}" / "latest.pt"
        ck_dt2 = torch.load(dst_tac_ckpt, map_location="cpu", weights_only=False)
        dst_t2_pol = TacticalOptionTransformer(
            in_dim=in_dim, num_skills=num_skills, num_options=NUM_OPTIONS,
            d_model=192, n_layers=2, n_heads=4, seq_len=64, asymmetric_critic=True,
        )
        dst_t2_pol.load_state_dict(ck_dt2["policy"], strict=False)
        dst_t2_pol.eval()
        for p in dst_t2_pol.parameters():
            p.requires_grad_(False)
        nadi_src_mat_t = torch.from_numpy(_build_nadi_cat_matrix(src_skills))  # [2, 10, K]
        nadi_dst_mat_np = _build_nadi_cat_matrix(dst_skills)  # [2, 10, K]
    # 3. Build parallel envs: 18 source skills x 6 envs/skill = 108 envs vs live native v11.4 dst bots!
    dst_bot_classes = _load_v114_bot_classes(dst)
    n_opp_variants = 3
    envs_per_bucket = 1
    buckets = []
    N = num_skills * 2 * n_opp_variants
    slot_sid = np.zeros(N, dtype=np.int64)
    slot_arch = np.zeros(N, dtype=np.int64)
    slot_same_h = np.ones(N, dtype=bool)
    slot_lo_feats = np.zeros((N, 10), dtype=np.float32)
    adv_bots_by_slot: dict[int, object] = {}

    idx = 0
    for sid, sk in enumerate(src_skills):
        p1_lo = dc_replace(sk.base_loadout, weapon=dst_w)
        for opp_lh in (False, True):
            for v_k in range(n_opp_variants):
                opp_cls = dst_bot_classes[(sid * 3 + v_k) % len(dst_bot_classes)]
                opp_bot = opp_cls()
                # Preserve authentic native stats/height, toggle handedness for RvR/RvL coverage
                opp_bot.loadout = dc_replace(opp_bot.loadout, left_handed=opp_lh)
                p2_lo = opp_bot.loadout
                same_h = p1_lo.left_handed == p2_lo.left_handed
                env = sim_py.ParallelFencingEnv(
                    num_envs=envs_per_bucket,
                    weapon=dst,
                    seed=args.seed + idx * 41,
                    score_limit=1,
                    bout_duration_secs=180.0,
                    auto_reset=True,
                    record_replays=False,
                    blade_segments=args.blade_segments,
                    p1_left_handed=p1_lo.left_handed,
                    p2_left_handed=p2_lo.left_handed,
                    p1_french_grip=p1_lo.effective_french_grip(),
                    p2_french_grip=p2_lo.effective_french_grip(),
                    p1_stats=p1_lo.stats.to_list(),
                    p2_stats=p2_lo.stats.to_list(),
                    p1_firmness=p1_lo.firmness.value,
                    p2_firmness=p2_lo.firmness.value,
                    p1_rest_arc_cm=p1_lo.rest_arc_cm,
                    p2_rest_arc_cm=p2_lo.rest_arc_cm,
                    p1_height_m=p1_lo.height_m,
                    p2_height_m=p2_lo.height_m,
                    momentum_enabled=True,
                    persistent_stamina=True,
                    downward_buckle_enabled=True,
                )
                buckets.append((idx, idx + 1, env))
                slot_sid[idx] = sid
                slot_arch[idx] = sid // 2
                slot_same_h[idx] = same_h
                slot_lo_feats[idx] = encode_loadout_features(p1_lo, same_h)
                adv_bots_by_slot[idx] = opp_bot
                idx += 1

    adv_pool = AdversarialBotPool(
        adv_bots_by_slot,
        seed=args.seed + 777,
        visual_delay_ticks=8,
        tactile_delay_ticks=4,
        perspective_2d=True,
    )
    exec_p1 = BatchedMicroExecutor(N, src_w_idx, micro_root=REPO_ROOT / "checkpoints" / "skills_v11_2_adversarial", is_v6=True)
    style_tracker = StyleBonusTracker(N, src_w_idx, slot_sid, src_skills)
    nadi_mask_env = (slot_sid >= 16)
    nadi_slots = np.flatnonzero(nadi_mask_env)
    if use_nadi_distill and dst_t2_pol is not None:
        dst_nadi_cache = dst_t2_pol.init_cache(len(nadi_slots), device="cpu")

    # 4. Adapter model + optimizer
    ac = CrossWeaponAdapterAC(in_dim=in_dim, hidden_dim=128, num_options=NUM_OPTIONS)
    optimizer = torch.optim.Adam(ac.parameters(), lr=args.lr, eps=1e-5)
    out_dir = Path(args.out_dir or (REPO_ROOT / "checkpoints" / "v12_adapters" / f"{src}_to_{dst}"))
    out_dir.mkdir(parents=True, exist_ok=True)

    # Runtime buffers
    obs_p1 = np.zeros((N, OBS_DIM), dtype=np.float32)
    obs_p2 = np.zeros((N, OBS_DIM), dtype=np.float32)
    prev_p1 = np.zeros((N, OBS_DIM), dtype=np.float32)
    perc_p1 = BatchPerceptionDelayBuffer(N, OBS_DIM, 2, 1, perspective_2d=True, seed=args.seed + 101)
    for lo, hi, env in buckets:
        o = env.reset()
        obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
    prev_p1[:] = obs_p1
    p1_perc = perc_p1.reset_all(obs_p1)
    p1_prev_perc = p1_perc.copy()

    tac_cache = t2_pol.init_cache(N, device="cpu")
    meta_cache = meta_pol.init_cache(N, device="cpu")
    meta_tracker = BoutSegmentTracker(N, src_w_idx, v9_mode=True)
    cur_mode = np.full(N, 4, dtype=np.int64)
    cur_gate = torch.ones(N, 1, dtype=torch.float32)
    decs_since_meta = np.full(N, meta_seg_decs, dtype=np.int32)
    cur_opt = np.zeros(N, dtype=np.int64)
    dec_count = np.zeros(N, dtype=np.int64)

    T = args.rollout_steps
    print(
        f"v12 CROSS-WEAPON ADAPTER [{src.upper()} -> {dst.upper()}] | envs={N} | {1.0/step_dt:.1f}Hz | "
        f"params={sum(p.numel() for p in ac.actor.parameters())} | updates=1..{args.updates} | train={train_dev}"
    )

    t0 = time.time()
    best_val = (-1.0, -999.0)
    for upd in range(1, args.updates + 1):
        frac = (upd - 1) / max(args.updates - 1, 1)
        lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + np.cos(np.pi * frac))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        ac.cpu().eval()
        buf_x = np.zeros((T, N, in_dim), dtype=np.float32)
        buf_xpriv = np.zeros((T, N, in_dim), dtype=np.float32)
        buf_base = np.zeros((T, N, NUM_OPTIONS), dtype=np.float32)
        buf_act = np.zeros((T, N), dtype=np.int64)
        buf_lp = np.zeros((T, N), dtype=np.float32)
        buf_val = np.zeros((T, N), dtype=np.float32)
        buf_rew = np.zeros((T, N), dtype=np.float32)
        buf_done = np.zeros((T, N), dtype=np.float32)
        buf_nadi_cat = np.zeros((T, N, _NUM_SEM_CATS), dtype=np.float32) if use_nadi_distill else None
        buf_sid = np.broadcast_to(slot_sid[None, :], (T, N)).copy()

        n_sc = n_hit = n_dbl = n_to = 0
        delta_abs_sum = 0.0

        for t in range(T):
            # Step frozen Meta-Transformer when due
            need_meta = decs_since_meta >= meta_seg_decs
            if np.any(need_meta):
                x_meta = meta_tracker.build_token(p1_perc, slot_arch, slot_same_h, step_dt=step_dt)
                with torch.no_grad():
                    m_act, m_gate, _, _, meta_cache_next = meta_pol.act_step(torch.from_numpy(x_meta), meta_cache)
                m_mode = m_act.numpy() // 3
                m_mask_t = torch.from_numpy(need_meta)
                # Update only slots that needed meta step
                for k_i in range(len(meta_cache)):
                    if meta_cache[k_i].ndim == 4:
                        meta_cache[k_i][:, m_mask_t] = meta_cache_next[k_i][:, m_mask_t]
                    else:
                        meta_cache[k_i][m_mask_t] = meta_cache_next[k_i][m_mask_t]
                cur_mode[need_meta] = m_mode[need_meta]
                cur_gate[m_mask_t, 0] = m_gate[m_mask_t]
                meta_tracker.prev_mode[need_meta] = m_mode[need_meta]
                meta_tracker.reset_segment(need_meta)
                decs_since_meta[need_meta] = 0

            x_tac = build_tactical_input(p1_perc, p1_prev_perc, slot_sid, slot_lo_feats, cur_opt, exec_p1.sub_ticks, num_skills=num_skills)
            x_priv = build_tactical_input(obs_p1, prev_p1, slot_sid, slot_lo_feats, cur_opt, exec_p1.sub_ticks, num_skills=num_skills)
            with torch.no_grad():
                t2_logits, _, kv_n, mk_n = t2_pol.step_logits(torch.from_numpy(x_tac), tac_cache[0], tac_cache[1])
                tac_cache = (kv_n, mk_n)
                b_m = mode_bias_t[torch.from_numpy(slot_sid), torch.from_numpy(cur_mode)] * cur_gate
                t_m = mode_temps_t[torch.from_numpy(cur_mode)].unsqueeze(-1).clamp(min=0.25)
                base_logits = (t2_logits + b_m) / t_m
                delta, val = ac(torch.from_numpy(x_tac), torch.from_numpy(x_priv))
                logits = base_logits + delta
                dist_cat = Categorical(logits=logits)
                act_t = dist_cat.sample()
                lp_t = dist_cat.log_prob(act_t)

            buf_x[t] = x_tac
            buf_xpriv[t] = x_priv
            buf_base[t] = base_logits.numpy()
            buf_act[t] = act_t.numpy()
            buf_lp[t] = lp_t.numpy()
            buf_val[t] = val.numpy()
            delta_abs_sum += float(delta.abs().mean().item())
            if use_nadi_distill and dst_t2_pol is not None and dst_nadi_cache is not None and buf_nadi_cat is not None:
                with torch.no_grad():
                    x_nadi = x_tac[nadi_slots]
                    dt2_logits, _, dkv_n, dmk_n = dst_t2_pol.step_logits(torch.from_numpy(x_nadi), dst_nadi_cache[0], dst_nadi_cache[1])
                    dst_nadi_cache = (dkv_n, dmk_n)
                    p_dst = torch.softmax(dt2_logits / 0.70, dim=-1).numpy()  # [M, 10]
                    k_idx = slot_sid[nadi_slots] - 16
                    for mi in range(len(nadi_slots)):
                        buf_nadi_cat[t, nadi_slots[mi]] = p_dst[mi] @ nadi_dst_mat_np[k_idx[mi]]

            cur_opt[:] = buf_act[t]
            exec_p1.assign_options(np.arange(N), [src_skills[slot_sid[i]].options[cur_opt[i]] for i in range(N)], same_handed=slot_same_h)

            step_rew = np.zeros(N, dtype=np.float32)
            ep_done = np.zeros(N, dtype=bool)
            ep_sc = np.zeros(N, dtype=bool)
            ep_ht = np.zeros(N, dtype=bool)
            ep_dbl = np.zeros(N, dtype=bool)
            ep_oft = np.zeros(N, dtype=bool)

            for _sub in range(dec_every):
                a1 = exec_p1.step_15hz(p1_perc, p1_prev_perc, slot_same_h)
                a2 = np.zeros((N, 6), dtype=np.float32)
                prev_p1[:] = obs_p1
                p1_prev_perc[:] = p1_perc
                r1_raw = np.zeros(N, dtype=np.float32)
                r2_raw = np.zeros(N, dtype=np.float32)
                sd_raw = np.zeros(N, dtype=bool)
                if is_dst_sabre:
                    for _half in range(2):
                        adv_pool.step_ticks(obs_p2, a2, n_ticks=2)
                        for lo, hi, env in buckets:
                            pair = np.ascontiguousarray(np.stack([a1[lo:hi], a2[lo:hi]], axis=1), dtype=np.float32)
                            o, r, d = env.step_n(pair, 2)
                            obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
                            r1_raw[lo:hi] = np.maximum(r1_raw[lo:hi], r[:, 0])
                            r2_raw[lo:hi] = np.maximum(r2_raw[lo:hi], r[:, 1])
                            sd_raw[lo:hi] |= d
                else:
                    adv_pool.step_15hz(obs_p2, a2)
                    for lo, hi, env in buckets:
                        pair = np.ascontiguousarray(np.stack([a1[lo:hi], a2[lo:hi]], axis=1), dtype=np.float32)
                        o, r, d = env.step_n(pair, 4)
                        obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
                        r1_raw[lo:hi], r2_raw[lo:hi] = r[:, 0], r[:, 1]
                        sd_raw[lo:hi] = d

                alive = ~ep_done
                p1_perc = perc_p1.push_and_get(obs_p1)
                sc = alive & (r1_raw > 0.5) & (r2_raw <= 0.5)
                ht = alive & (r2_raw > 0.5) & (r1_raw <= 0.5)
                dbl = alive & (r1_raw > 0.5) & (r2_raw > 0.5)
                oft = alive & is_dst_foil & sd_raw & (~sc) & (~ht) & (~dbl)

                ep_sc |= sc
                ep_ht |= ht
                ep_dbl |= dbl
                ep_oft |= oft
                ep_done |= (sc | ht | dbl | sd_raw)

                step_rew -= np.where(alive & (obs_p1[:, 53] < 0.20), 0.005, 0.0)
                step_rew -= np.where(alive & ((7.0 + obs_p1[:, 2] * 7.0) < 0.80), 0.012, 0.0)
                step_rew -= np.where(alive & (obs_p1[:, 44] > 0.50), 0.03, 0.0)

            meta_tracker.update(p1_perc)
            decs_since_meta += 1
            dec_count += 1
            timeout = (~ep_done) & (dec_count >= max_dec)
            dones = ep_done | timeout

            # Target-weapon rewards
            step_rew += np.where(ep_sc, 1.0, 0.0)
            step_rew -= np.where(ep_ht, 0.85, 0.0)
            step_rew -= np.where(ep_oft, 0.35, 0.0)
            if is_dst_epee:
                s_diff = obs_p1[:, 47] - obs_p1[:, 48]
                step_rew += np.where(ep_dbl, np.where(s_diff >= 2.0 / 15.0, 0.10, -0.35), 0.0)
                if np.any(ep_ht):
                    was_def = (style_tracker.opt_cat[slot_sid, cur_opt] & (CAT_PARRY | CAT_BIND)) != 0
                    bg_prev = np.linalg.norm(prev_p1[:, 21:24] - prev_p1[:, 36:39], axis=-1)
                    no_bl = (prev_p1[:, 49] < 0.03) & (prev_p1[:, 50] < 0.03) & (bg_prev > 0.24)
                    adv_ext = (prev_p1[:, 3] > 0.05) | (prev_p1[:, 7] > 0.55)
                    step_rew -= np.where(ep_ht & (~ep_dbl) & (~was_def) & no_bl & adv_ext, 0.25, 0.0)
            else:
                # Foil & Sabre RoW discipline
                if np.any(ep_ht):
                    opp_row = prev_p1[:, 43] < -0.5
                    threw_ext = prev_p1[:, 7] > 0.55
                    was_parry = (style_tracker.opt_cat[slot_sid, cur_opt] & CAT_PARRY) != 0
                    step_rew -= np.where(ep_ht & opp_row & threw_ext & (~was_parry), 0.25, 0.0)
                if np.any(ep_sc):
                    rr = prev_p1[:, 48]
                    step_rew += np.where(ep_sc & ((rr >= 0.75) | ((rr >= 0.55) & (rr <= 0.65))), 0.12, 0.0)
            step_rew -= np.where(timeout, 0.12, 0.0)

            buf_rew[t] = step_rew
            buf_done[t] = dones.astype(np.float32)

            n_sc += int(np.sum(ep_sc))
            n_hit += int(np.sum(ep_ht))
            n_dbl += int(np.sum(ep_dbl))
            n_to += int(np.sum(timeout))

            if np.any(dones):
                meta_tracker.record_touch_outcome(ep_sc, ep_ht)
                dec_count[dones] = 0
                cur_opt[dones] = 0
                decs_since_meta[dones] = meta_seg_decs
                exec_p1.reset_mask(dones)
                # Reset Tier-2 KV cache on touch reset 25% of the time (keep cross-touch memory 75%)
                rst_kv = dones & (rng.random(N) < 0.25)
                if np.any(rst_kv):
                    m_t = torch.from_numpy(rst_kv)
                    tac_cache[0][:, m_t] = 0.0
                    tac_cache[1][m_t] = 0.0
                    if use_nadi_distill and dst_nadi_cache is not None:
                        nm_t = torch.from_numpy(rst_kv[nadi_slots])
                        dst_nadi_cache[0][:, nm_t] = 0.0
                        dst_nadi_cache[1][nm_t] = 0.0
                # Reset env + perception + opponent pool on EVERY done (touch or timeout) so envs never stall
                for lo, hi, env in buckets:
                    if dones[lo]:
                        o = env.reset()
                        obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
                        prev_p1[lo:hi] = obs_p1[lo:hi]
                perc_p1.reset_slots(dones, obs_p1)
                p1_perc[dones] = obs_p1[dones]
                p1_prev_perc[dones] = p1_perc[dones]
                adv_pool.reset_slots(np.flatnonzero(dones), rng)

        # Bootstrap value & GAE
        x_last_priv = build_tactical_input(obs_p1, prev_p1, slot_sid, slot_lo_feats, cur_opt, exec_p1.sub_ticks, num_skills=num_skills)
        with torch.no_grad():
            next_val = ac.critic(torch.from_numpy(x_last_priv)).squeeze(-1).numpy()
        adv = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            non_term = 1.0 - buf_done[t]
            nv = next_val if t == T - 1 else buf_val[t + 1]
            delta_v = buf_rew[t] + args.gamma * nv * non_term - buf_val[t]
            last_gae = delta_v + args.gamma * args.gae_lambda * non_term * last_gae
            adv[t] = last_gae
        ret = adv + buf_val

        # PPO update on train_dev (only ~30K adapter params!)
        ac.to(train_dev).train()
        B = T * N
        x_flat = torch.from_numpy(buf_x.reshape(B, in_dim)).to(train_dev)
        xp_flat = torch.from_numpy(buf_xpriv.reshape(B, in_dim)).to(train_dev)
        base_flat = torch.from_numpy(buf_base.reshape(B, NUM_OPTIONS)).to(train_dev)
        act_flat = torch.from_numpy(buf_act.reshape(B)).to(train_dev)
        old_lp_flat = torch.from_numpy(buf_lp.reshape(B)).to(train_dev)
        adv_flat = torch.from_numpy(adv.reshape(B)).to(train_dev)
        adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)
        ret_flat = torch.from_numpy(ret.reshape(B)).to(train_dev)
        sid_flat = torch.from_numpy(buf_sid.reshape(B)).to(train_dev)
        nadi_cat_flat = torch.from_numpy(buf_nadi_cat.reshape(B, _NUM_SEM_CATS)).to(train_dev) if (use_nadi_distill and buf_nadi_cat is not None) else None
        nadi_src_mat_dev = nadi_src_mat_t.to(train_dev) if (use_nadi_distill and nadi_src_mat_t is not None) else None

        mb_size = min(512, B)
        kl_sum = ent_sum = 0.0
        n_mb = 0
        for _ep in range(4):
            perm = torch.randperm(B, device=train_dev)
            for s in range(0, B, mb_size):
                idx_b = perm[s : s + mb_size]
                delta_b, val_b = ac(x_flat[idx_b], xp_flat[idx_b])
                dist_b = Categorical(logits=base_flat[idx_b] + delta_b)
                lp_b = dist_b.log_prob(act_flat[idx_b])
                ent_b = dist_b.entropy().mean()
                ratio = (lp_b - old_lp_flat[idx_b]).exp()
                pg1 = -adv_flat[idx_b] * ratio
                pg2 = -adv_flat[idx_b] * ratio.clamp(1.0 - 0.2, 1.0 + 0.2)
                pg_loss = torch.max(pg1, pg2).mean()
                v_loss = 0.5 * ((val_b - ret_flat[idx_b]) ** 2).mean()
                if upd <= args.critic_warmup:
                    # Critic-only warmup: calibrate value head while adapter stays exact identity (delta=0)
                    loss = 0.5 * v_loss
                else:
                    reg_loss = 2e-3 * (delta_b ** 2).mean()
                    distill_loss = 0.0
                    if use_nadi_distill and nadi_cat_flat is not None and nadi_src_mat_dev is not None:
                        m_nadi_b = sid_flat[idx_b] >= 16
                        if m_nadi_b.any():
                            p_opt_b = torch.softmax(base_flat[idx_b][m_nadi_b] + delta_b[m_nadi_b], dim=-1)  # [M, 10]
                            k_b = sid_flat[idx_b][m_nadi_b] - 16
                            proj_b = nadi_src_mat_dev[k_b]  # [M, 10, K]
                            p_cat_stu = torch.bmm(p_opt_b.unsqueeze(1), proj_b).squeeze(1).clamp(min=1e-6)
                            p_cat_tea = nadi_cat_flat[idx_b][m_nadi_b].clamp(min=1e-6)
                            distill_loss = float(args.nadi_distill_coef) * (p_cat_tea * (p_cat_tea.log() - p_cat_stu.log())).sum(dim=-1).mean()
                    loss = pg_loss + 0.5 * v_loss - args.ent_coef * ent_b + reg_loss + distill_loss
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), 0.5)
                optimizer.step()
                kl_sum += float((old_lp_flat[idx_b] - lp_b).mean().item())
                ent_sum += float(ent_b.item())
                n_mb += 1

        if upd == 1 or upd % args.log_interval == 0 or upd == args.updates:
            dt = max(time.time() - t0, 1e-3)
            tot_ep = max(n_sc + n_hit + n_dbl + n_to, 1)
            print(
                f"[V12 {src.upper()}->{dst.upper()} Upd {upd:3d}/{args.updates}] {upd/dt:4.2f} upd/s | "
                f"SR={100*n_sc/tot_ep:5.1f}% Hit={100*n_hit/tot_ep:4.1f}% Dbl={100*n_dbl/tot_ep:4.1f}% TO={100*n_to/tot_ep:4.1f}% | "
                f"|dLogit|={delta_abs_sum/T:.3f} ent={ent_sum/max(n_mb,1):.2f} kl={kl_sum/max(n_mb,1):.4f}"
            )

        if args.eval_interval > 0 and (upd % args.eval_interval == 0 or upd == args.updates):
            ts_path = _export_adapter(ac, in_dim, src, dst, out_dir, upd)
            wr, ind = _quick_live_val(src, dst, ts_path, blade_segments=args.blade_segments)
            tag = ""
            if (wr, ind) > best_val:
                best_val = (wr, ind)
                torch.save({"update": upd, "ac": ac.cpu().state_dict(), "best_val": best_val}, out_dir / "best.pt")
                tag = " ** NEW BEST **"
            print(f"  >> VAL [{src.upper()}->{dst.upper()} u={upd:3d}] (27b 5t vs native v11.4): WR={wr:5.1f}% Ind={ind:+.2f}/b{tag}")

    # Export best checkpoint as final adapter.ts.pt
    best_p = out_dir / "best.pt"
    if best_p.exists():
        ck_b = torch.load(best_p, map_location="cpu", weights_only=False)
        ac.load_state_dict(ck_b["ac"])
        _export_adapter(ac, in_dim, src, dst, out_dir, int(ck_b["update"]))
        print(f"Exported best adapter ({src}->{dst}, upd={ck_b['update']}, val={best_val}) -> {out_dir / 'adapter.ts.pt'}")


def main() -> None:
    p = argparse.ArgumentParser(description="v12 Cross-Weapon Residual Logit Adapter Trainer")
    p.add_argument("--src", type=str, required=True, choices=["epee", "foil", "sabre"])
    p.add_argument("--dst", type=str, required=True, choices=["epee", "foil", "sabre"])
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--rollout-steps", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-lr", type=float, default=2e-5)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-coef", type=float, default=0.005)
    p.add_argument("--critic-warmup", type=int, default=5)
    p.add_argument("--nadi-distill-coef", type=float, default=0.0, help="Semantic category KL distillation weight from target-weapon NadiBot specialist")
    p.add_argument("--blade-segments", type=int, default=8)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--log-interval", type=int, default=25)
    p.add_argument("--out-dir", type=str, default="")
    p.add_argument("--seed", type=int, default=12001)
    p.add_argument("--device", type=str, default="auto")
    train_adapter(p.parse_args())


if __name__ == "__main__":
    main()
