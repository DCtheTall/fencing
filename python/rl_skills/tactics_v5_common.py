"""Shared Hierarchical Tactical RL engine for `v5` (24 Archetype Low-Level Strategy Skills).

Each weapon trains an 8-skill `TacticalOptionGRU` (2 tactical skills per archetype x 4 archetypes)
operating at 5 Hz (every 3 15-Hz ticks = 12 physics ticks = 0.20 s) on top of:
  - Frozen `v4.5` neural micro-skills (batched TorchScript inference for Groups A, B, C)
  - Fast vectorized atomic primitives (`Lunge`, `SabreCut`, `CheckStep`, `StaminaRecover`, spacing)

Includes:
  - Blade firmness jitter (+/- 1 step) and 60-pt fencer stat jitter (+/- 1 pt/stat) per env bucket
  - 50/50 RvR & RvL opponent handedness
  - 3-tier vectorized opponent pool (50% live v4.5 neural archetype, 30% self-play snapshot, 20% classical v3.3-style)
  - Built-in per-skill diagnostics (SR, touch rate, timeout rate, option entropy, off-target/double-touch rates)
  - Clean `--resume` support and frozen TorchScript export
"""

from __future__ import annotations

import argparse
from collections import deque
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.perception import BatchPerceptionDelayBuffer, PerceptionDelayBuffer

from fencing_sdk.rl.vec_env import _make_sim_env
from fencing_sdk.types import BladeFirmness, FencerStats, Loadout, Weapon
from rl_skills.common import AUG_OBS_DIM, OBS_DIM, WEAPON_TO_IDX, compute_kinematic_features, load_state_dict_expand_obs, load_state_dict_expand_skills, select_devices
from rl_skills.tactical_transformer import TacticalOptionTransformer, TracedTacticalTxStep

# Frozen v4.5 micro-skill TorchScript checkpoints
V45_ROOT = REPO_ROOT / "checkpoints" / "skills_v1_adversarial_v4_5"
V45_A_CKPT = V45_ROOT / "skills_v1_footwork_evasion" / "skills_v1_footwork_evasion_policy.ts.pt"
V45_B_CKPT = V45_ROOT / "skills_v1_blade_defense" / "skills_v1_blade_defense_policy.ts.pt"
V45_C_CKPT = V45_ROOT / "skills_v1_offense_execution" / "skills_v1_offense_execution_policy.ts.pt"

NUM_V45_A = 7
NUM_V45_B = 12
NUM_V45_C = 16
HID_V45_A = 192
HID_V45_B = 256
HID_V45_C = 256

FIRMNESS_ORDER = [
    BladeFirmness.FLEXIBLE,
    BladeFirmness.MEDIUM,
    BladeFirmness.FIRM,
    BladeFirmness.EXTRA_FIRM,
]

# Micro-skill local IDs whose goal[0] encodes left/right side bias and should flip in RvL
_SIDE_FLIP_A = {3, 6, 7}  # FlecheBurst (goal[2]), SabreShieldedMarch (goal[1]), CrashInJam (goal[0])
_SIDE_FLIP_B = {0, 1, 2, 4, 5, 6, 9, 10, 11, 12}  # incl. #39 CounterAttackBindOut (goal[0])
_SIDE_FLIP_C = {0, 11, 13, 14}


def adjust_goal_for_handedness(kind: str, local_id: int, goal: Sequence[float], same_handed: bool) -> np.ndarray:
    g = np.zeros(6, dtype=np.float32)
    n = min(6, len(goal))
    if n > 0:
        g[:n] = goal[:n]
    if not same_handed:
        if kind == "A" and local_id == 3:
            g[2] = -g[2]  # pass_side
        elif kind == "A" and local_id == 6:
            g[1] = -g[1]  # shield_side
        elif kind == "A" and local_id == 7:
            g[0] = -g[0]  # CrashInJam jam_side
        elif kind == "B" and local_id == 5:
            g[1] = -g[1]  # PriseDeFer side_bias
        elif kind == "B" and local_id in _SIDE_FLIP_B:
            g[0] = -g[0]
        elif kind == "C" and local_id in _SIDE_FLIP_C:
            g[0] = -g[0]
    return g
# Atomic primitive IDs (vectorized 15-Hz executors)
ATOM_ADVANCE_GUARD = 0
ATOM_RETREAT_GUARD = 1
ATOM_IDLE_FREEZE = 2
ATOM_CHECK_FWD = 3
ATOM_CHECK_BACK = 4
ATOM_STAMINA_RECOVER = 5
ATOM_LUNGE_TORSO = 6
ATOM_LUNGE_FOOT = 7
ATOM_LUNGE_ARM = 8
ATOM_SABRE_CUT_MASK = 9
ATOM_SABRE_CUT_FLANK = 10
ATOM_DUCK_INVITE = 11
ATOM_RETRACT_CLOSE = 12
ATOM_ABSENCE_BOUNCE = 13
ATOM_PATIENT_LINE_SNIPER = 14
ATOM_DISTANCE_BIND_LOCK = 15
ATOM_TEMPO_SNAP_PIL = 16
ATOM_OPP_FLECHE_RUSH = 17
ATOM_IDLE_TARGET = 18
ATOM_AIP_SNIPER = 19

# Tactical observation dimension:
# 76 (aug ego obs) + 8 (skill one-hot) + 4 (tempo/score) + 10 (loadout/stats) + 6 (option context) = 104
TACTICAL_OBS_DIM = AUG_OBS_DIM + 8 + 4 + 10 + 6  # 104
NUM_OPTIONS = 10
DECISION_EVERY = 3  # 3 x 15-Hz ticks = 0.20 s per tactical decision (5 Hz)


@dataclass(frozen=True)
class OptionSpec:
    """One selectable sub-skill in a tactical skill's 10-option palette."""

    kind: str  # "A", "B", "C", or "ATOM"
    local_id: int  # micro-skill id (for A/B/C) or ATOM_* constant (for ATOM)
    goal: tuple[float, ...] = (0.0, 0.0, 0.0)
    label: str = ""


@dataclass(frozen=True)
class TacticalSkillSpec:
    """Definition of one archetype low-level strategy RL skill."""

    local_id: int  # 0..7 within weapon
    name: str
    archetype: str
    base_loadout: Loadout
    base_stats_60: tuple[int, int, int, int, int, int]
    dist_lo: float
    dist_hi: float
    max_decisions: int  # e.g. 14..24 decisions (= 2.8..4.8 s)
    options: tuple[OptionSpec, ...]  # exactly NUM_OPTIONS (10)
    is_defensive: bool = False  # if True, opponent starts with aggressive pressure/RoW


def jitter_loadout(
    base: Loadout,
    base_stats_60: tuple[int, int, int, int, int, int],
    firm_delta: int,
    stat_rng: np.random.Generator,
    apply_stat_jitter: bool = True,
    apply_height_jitter: bool = False,
    apply_arc_jitter: bool = False,
) -> tuple[Loadout, tuple[float, ...]]:
    """Applies +/- 1 blade firmness jitter, +/- 1 60-pt stat jitter (re-balanced to 60),
    and (in v6) +/- 3 cm height jitter & +/- 0.15 cm rest_arc_cm jitter (Foil/Epee)."""
    f_idx = FIRMNESS_ORDER.index(base.firmness)
    new_f_idx = int(np.clip(f_idx + firm_delta, 0, len(FIRMNESS_ORDER) - 1))
    new_firm = FIRMNESS_ORDER[new_f_idx]

    pts = np.array(base_stats_60, dtype=np.int64)
    if apply_stat_jitter:
        delta = stat_rng.integers(-1, 2, size=6)
        pts = np.clip(pts + delta, 4, 16)
        # Re-balance sum back to 60 cleanly
        while int(pts.sum()) > 60:
            cands = np.flatnonzero(pts > 4)
            pts[int(stat_rng.choice(cands))] -= 1
        while int(pts.sum()) < 60:
            cands = np.flatnonzero(pts < 16)
            pts[int(stat_rng.choice(cands))] += 1

    new_height = float(base.height_m)
    if apply_height_jitter:
        new_height = float(np.clip(base.height_m + stat_rng.uniform(-0.03, 0.03), 1.62, 1.98))

    new_arc = float(base.rest_arc_cm)
    if apply_arc_jitter and base.weapon != Weapon.SABRE:
        new_arc = float(np.clip(base.rest_arc_cm + stat_rng.uniform(-0.15, 0.15), 0.0, 1.0))

    stats = FencerStats.from_60pt(*[float(x) for x in pts])
    new_lo = Loadout(
        weapon=base.weapon,
        left_handed=base.left_handed,
        french_grip=base.french_grip,
        firmness=new_firm,
        rest_arc_cm=new_arc,
        initial_stance=base.initial_stance,
        stats=stats,
        height_m=new_height,
    )
    return new_lo, tuple(stats.to_list())


def encode_loadout_features(loadout: Loadout, same_handed: bool) -> np.ndarray:
    """10-dim loadout & fencer stat vector fed into the Tactical GRU."""
    f_norm = FIRMNESS_ORDER.index(loadout.firmness) / 3.0
    return np.array(
        [
            f_norm,
            float(loadout.rest_arc_cm) / 1.5,
            1.0 if loadout.effective_french_grip() else 0.0,
            1.0 if same_handed else -1.0,
            *loadout.stats.to_list(),
        ],
        dtype=np.float32,
    )


class TacticalOptionGRU(nn.Module):
    """5 Hz Hierarchical Tactical GRU selecting among 10 sub-skill options per tactical skill."""

    def __init__(self, in_dim: int = TACTICAL_OBS_DIM, num_skills: int = 8, num_options: int = NUM_OPTIONS, hidden_dim: int = 256) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_skills = num_skills
        self.num_options = num_options
        self.hidden_dim = hidden_dim

        self.encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        self.head_opt = nn.Linear(hidden_dim, num_options)
        self.head_val = nn.Linear(hidden_dim, num_skills)

        for layer in (self.encoder[1], self.encoder[3]):
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2.0))
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.head_opt.weight, gain=0.05)
        nn.init.zeros_(self.head_opt.bias)
        nn.init.orthogonal_(self.head_val.weight, gain=1.0)
        nn.init.zeros_(self.head_val.bias)

    @torch.no_grad()
    def act_step(
        self,
        x: torch.Tensor,
        h: torch.Tensor,
        skill_ids: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = self.encoder(x).unsqueeze(0)
        out, h_next = self.gru(emb, h)
        feat = out.squeeze(0)
        logits = self.head_opt(feat)
        dist = Categorical(logits=logits)
        opt = logits.argmax(dim=-1) if deterministic else dist.sample()
        lp = dist.log_prob(opt)
        vals = self.head_val(feat).gather(1, skill_ids.unsqueeze(1)).squeeze(1)
        return opt, lp, vals, h_next

    def evaluate_seq(
        self,
        x_seq: torch.Tensor,
        h0: torch.Tensor,
        opt_seq: torch.Tensor,
        sid_seq: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T, B, D = x_seq.shape
        emb = self.encoder(x_seq.reshape(T * B, D)).reshape(T, B, self.hidden_dim)
        out, _ = self.gru(emb, h0)
        logits = self.head_opt(out)
        dist = Categorical(logits=logits)
        lp = dist.log_prob(opt_seq)
        ent = dist.entropy()
        vals = self.head_val(out).gather(2, sid_seq.unsqueeze(2)).squeeze(2)
        return lp, ent, vals


class _TracedTacticalStep(nn.Module):
    def __init__(self, net: TacticalOptionGRU) -> None:
        super().__init__()
        self.encoder = net.encoder
        self.gru = net.gru
        self.head_opt = net.head_opt

    def forward(self, x: torch.Tensor, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.encoder(x).unsqueeze(0)
        out, h_next = self.gru(emb, h)
        return self.head_opt(out.squeeze(0)), h_next


def export_tactical_checkpoint(
    policy: TacticalOptionGRU | TacticalOptionTransformer,
    weapon_name: str,
    skills: Sequence[TacticalSkillSpec],
    out_dir: Path,
    quiet: bool = False,
    filename_prefix: str | None = None,
    decision_every: int = DECISION_EVERY,
    version: str = "v5",
    micro_skills_root: str | None = None,
    num_a: int = NUM_V45_A,
    num_b: int = NUM_V45_B,
    num_c: int = NUM_V45_C,
    micro_obs_dim: int = 67,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    is_tx = isinstance(policy, TacticalOptionTransformer)
    if is_tx:
        pol_cpu = copy.deepcopy(policy).cpu().eval()
        wrapper = TracedTacticalTxStep(pol_cpu)
        ex_x = torch.zeros(1, pol_cpu.in_dim, dtype=torch.float32)
        ex_kv, ex_m = pol_cpu.init_cache(1, device="cpu")
        traced = torch.jit.trace(wrapper, (ex_x, ex_kv, ex_m))
    else:
        wrapper = _TracedTacticalStep(copy.deepcopy(policy).cpu().eval())
        ex_x = torch.zeros(1, policy.in_dim, dtype=torch.float32)
        ex_h = torch.zeros(1, 1, policy.hidden_dim, dtype=torch.float32)
        traced = torch.jit.trace(wrapper, (ex_x, ex_h))
    prefix = filename_prefix if filename_prefix is not None else f"tactics_{version}_{weapon_name}"
    ts_path = out_dir / f"{prefix}_policy.ts.pt"
    traced.save(str(ts_path))
    meta = {
        "group_name": f"tactics_{version}_{weapon_name}",
        "arch": "transformer" if is_tx else "gru",
        "weapon": weapon_name,
        "in_dim": policy.in_dim,
        "num_skills": policy.num_skills,
        "num_options": policy.num_options,
        "hidden_dim": policy.hidden_dim,
        **({"n_layers": int(policy.n_layers), "n_heads": int(policy.n_heads), "seq_len": int(policy.seq_len)} if is_tx else {}),
        "decision_every": int(decision_every),
        "num_a": int(num_a),
        "num_b": int(num_b),
        "num_c": int(num_c),
        "micro_obs_dim": int(micro_obs_dim),
        **({"micro_skills_root": str(micro_skills_root)} if micro_skills_root else {}),
        "skills": [
            {
                "local_id": s.local_id,
                "name": s.name,
                "archetype": s.archetype,
                "options": [
                    {"kind": o.kind, "local_id": o.local_id, "goal": list(o.goal), "label": o.label}
                    for o in s.options
                ],
            }
            for s in skills
        ],
    }
    meta_path = out_dir / f"{prefix}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    if not quiet:
        print(f"Exported frozen {version} Tactical TorchScript ({meta['arch']}) -> {ts_path}")


class BatchedMicroExecutor:
    """Runs frozen TorchScript micro-skills (v4.5 or v6 Stage-1.5 A/B/C) + vectorized atomic primitives at 15 Hz."""

    def __init__(self, num_envs: int, weapon_idx: int, micro_root: Path | None = None, is_v6: bool = False) -> None:
        self.N = num_envs
        self.weapon_idx = weapon_idx
        self.is_sabre = weapon_idx == 2
        self.is_v6 = is_v6
        self.w_oh = np.zeros((num_envs, 3), dtype=np.float32)
        self.w_oh[:, weapon_idx] = 1.0

        if is_v6:
            mroot = micro_root or (REPO_ROOT / "checkpoints" / "skills_v6_adversarial")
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
            self.mod_a = torch.jit.load(str(mroot / f"{pfx}_footwork_evasion" / f"{pfx}_footwork_evasion_policy.ts.pt"), map_location="cpu").eval()
            self.mod_b = torch.jit.load(str(mroot / f"{pfx}_blade_defense" / f"{pfx}_blade_defense_policy.ts.pt"), map_location="cpu").eval()
            self.mod_c = torch.jit.load(str(mroot / f"{pfx}_offense_execution" / f"{pfx}_offense_execution_policy.ts.pt"), map_location="cpu").eval()
            meta_a = mroot / f"{pfx}_footwork_evasion" / f"{pfx}_footwork_evasion_meta.json"
            meta_b = mroot / f"{pfx}_blade_defense" / f"{pfx}_blade_defense_meta.json"
            meta_c = mroot / f"{pfx}_offense_execution" / f"{pfx}_offense_execution_meta.json"
            def_a = 15 if pfx in ("skills_v11_2", "skills_v11_1", "skills_v11") else (14 if pfx == "skills_v10" else (11 if pfx == "skills_v8" else 8))
            def_b = 19 if pfx == "skills_v11_2" else (18 if pfx == "skills_v11_1" else (17 if pfx == "skills_v11" else (16 if pfx in ("skills_v10", "skills_v8") else 13)))
            def_c = 24 if pfx == "skills_v11_2" else (23 if pfx == "skills_v11_1" else (21 if pfx == "skills_v11" else (19 if pfx in ("skills_v10", "skills_v8") else 16)))
            def_obs = 71 if pfx in ("skills_v11_2", "skills_v11_1", "skills_v11", "skills_v10", "skills_v8") else 69
            if meta_a.exists() and meta_b.exists() and meta_c.exists():
                ma = json.loads(meta_a.read_text())
                mb = json.loads(meta_b.read_text())
                mc = json.loads(meta_c.read_text())
                self.num_a = len(ma.get("skills", [])) or def_a
                self.num_b = len(mb.get("skills", [])) or def_b
                self.num_c = len(mc.get("skills", [])) or def_c
                self.micro_obs_dim = int(ma.get("obs_dim", def_obs))
            else:
                self.num_a, self.num_b, self.num_c = def_a, def_b, def_c
                self.micro_obs_dim = def_obs
        else:
            self.mod_a = torch.jit.load(str(V45_A_CKPT), map_location="cpu").eval()
            self.mod_b = torch.jit.load(str(V45_B_CKPT), map_location="cpu").eval()
            self.mod_c = torch.jit.load(str(V45_C_CKPT), map_location="cpu").eval()
            self.num_a, self.num_b, self.num_c = NUM_V45_A, NUM_V45_B, NUM_V45_C
            self.micro_obs_dim = 67

        self.h_a = torch.zeros(1, num_envs, HID_V45_A, dtype=torch.float32)
        self.h_b = torch.zeros(1, num_envs, HID_V45_B, dtype=torch.float32)
        self.h_c = torch.zeros(1, num_envs, HID_V45_C, dtype=torch.float32)

        # Active sub-skill state per env
        self.kind = np.full(num_envs, 3, dtype=np.int64)  # 0=A, 1=B, 2=C, 3=ATOM
        self.local_id = np.zeros(num_envs, dtype=np.int64)
        self.goal = np.zeros((num_envs, 6), dtype=np.float32)
        self.sub_ticks = np.zeros(num_envs, dtype=np.int64)

    def reset_mask(self, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        idxs = np.flatnonzero(mask)
        self.h_a[:, idxs, :] = 0.0
        self.h_b[:, idxs, :] = 0.0
        self.h_c[:, idxs, :] = 0.0
        self.sub_ticks[mask] = 0

    def assign_options(self, idxs: np.ndarray, opt_specs: list[OptionSpec], same_handed: np.ndarray | None = None) -> None:
        if len(idxs) == 0:
            return
        kind_map = {"A": 0, "B": 1, "C": 2, "ATOM": 3}
        for slot, spec in zip(idxs, opt_specs):
            k = kind_map[spec.kind]
            changed = (self.kind[slot] != k) or (self.local_id[slot] != spec.local_id)
            if changed:
                self.kind[slot] = k
                self.local_id[slot] = spec.local_id
                sh = True if same_handed is None else bool(same_handed[slot])
                self.goal[slot] = adjust_goal_for_handedness(spec.kind, spec.local_id, spec.goal, sh)
                self.sub_ticks[slot] = 0
                self.h_a[:, slot, :] = 0.0
                self.h_b[:, slot, :] = 0.0
                self.h_c[:, slot, :] = 0.0

    @torch.no_grad()
    def step_15hz(self, obs: np.ndarray, prev_obs: np.ndarray, same_handed: np.ndarray) -> np.ndarray:
        """Computes 6D motor actions for all N envs in batched mode."""
        N = self.N
        act = np.zeros((N, 6), dtype=np.float32)
        aug = compute_kinematic_features(obs[:, : self.micro_obs_dim], prev_obs[:, : self.micro_obs_dim], 4 / 60.0)

        for grp_code, mod, h_buf, n_sk in (
            (0, self.mod_a, self.h_a, self.num_a),
            (1, self.mod_b, self.h_b, self.num_b),
            (2, self.mod_c, self.h_c, self.num_c),
        ):
            m = self.kind == grp_code
            if not np.any(m):
                continue
            idxs = np.flatnonzero(m)
            s_oh = np.eye(n_sk, dtype=np.float32)[self.local_id[idxs]]
            x = np.concatenate([aug[idxs], self.w_oh[idxs], s_oh, self.goal[idxs]], axis=-1)
            sab_t = torch.full((len(idxs),), self.is_sabre, dtype=torch.bool)
            out_a, h_next = mod(torch.from_numpy(x), h_buf[:, idxs, :], sab_t)
            h_buf[:, idxs, :] = h_next
            a_np = out_a.numpy()
            if self.is_sabre:
                a_np[:, 0] = np.where(a_np[:, 0] == 5.0, 3.0, a_np[:, 0])
            act[idxs] = a_np

        m_at = self.kind == 3
        if np.any(m_at):
            idxs = np.flatnonzero(m_at)
            act[idxs] = _step_atomic_batch(
                obs[idxs], self.local_id[idxs], self.sub_ticks[idxs], same_handed[idxs], self.is_sabre
            )

        self.sub_ticks += 1
        return act


def _step_atomic_batch(
    obs: np.ndarray,
    atom_id: np.ndarray,
    sub_ticks: np.ndarray,
    same_handed: np.ndarray,
    is_sabre: bool,
) -> np.ndarray:
    """Fast vectorized 15-Hz executor for atomic fencing primitives."""
    M = len(obs)
    act = np.zeros((M, 6), dtype=np.float32)
    dist = obs[:, 0] * 7.0
    rear_wall = 7.0 + obs[:, 2] * 7.0
    my_stam = obs[:, 53]
    pref_line = np.where(same_handed, 1.0, 0.0)  # SIXTE=1, QUARTE=0
    sab_line = np.where(same_handed, 0.0, 7.0)   # QUARTE=0, TIERCE=7

    # Default: neutral guard in standard/deep stance
    act[:, 2] = sab_line if is_sabre else pref_line
    act[:, 5] = np.where(my_stam > 0.40, 1.0, 0.0)

    # 0: ADVANCE_GUARD
    m = atom_id == ATOM_ADVANCE_GUARD
    if np.any(m):
        act[m, 0] = np.where(dist[m] > 1.85, 1.0, 0.0)
        act[m, 3] = 0.25 if is_sabre else 0.0

    # 1: RETREAT_GUARD (switches to HIGH stance when fatigued at safe distance for active recovery)
    m = atom_id == ATOM_RETREAT_GUARD
    if np.any(m):
        act[m, 0] = np.where(rear_wall[m] > 1.15, 2.0, 0.0)
        act[m, 3] = 0.25 if is_sabre else 0.0
        act[m, 5] = np.where((my_stam[m] < 0.45) & (dist[m] > 2.35), 2.0, act[m, 5])

    # 2: IDLE_FREEZE (broken-time pause; uses HIGH stance when fatigued at safe distance)
    m = atom_id == ATOM_IDLE_FREEZE
    if np.any(m):
        act[m, 0] = 0.0
        act[m, 1] = 0.0
        act[m, 5] = np.where((my_stam[m] < 0.45) & (dist[m] > 2.35), 2.0, act[m, 5])

    # 3: CHECK_FWD (advance 2 ticks -> retreat 2 ticks)
    m = atom_id == ATOM_CHECK_FWD
    if np.any(m):
        fwd = (sub_ticks[m] % 4) < 2
        act[m, 0] = np.where(fwd, 1.0, np.where(rear_wall[m] > 1.20, 2.0, 0.0))

    # 4: CHECK_BACK (retreat 2 ticks -> advance 2 ticks)
    m = atom_id == ATOM_CHECK_BACK
    if np.any(m):
        bck = (sub_ticks[m] % 4) < 2
        act[m, 0] = np.where(bck & (rear_wall[m] > 1.20), 2.0, 1.0)

    # 5: STAMINA_RECOVER (High stance = 2, keep safe measure)
    m = atom_id == ATOM_STAMINA_RECOVER
    if np.any(m):
        act[m, 0] = np.where((dist[m] < 2.40) & (rear_wall[m] > 1.25), 2.0, 0.0)
        act[m, 1] = 0.0
        act[m, 5] = 2.0  # HIGH stance

    # 6: LUNGE_TORSO (explosive direct lunge to torso)
    m = atom_id == ATOM_LUNGE_TORSO
    if np.any(m):
        act[m, 0] = np.where(sub_ticks[m] < 3, 3.0, 4.0)  # LUNGE -> RECOVER
        act[m, 1] = 1.0
        act[m, 3] = 0.0
        act[m, 5] = 1.0

    # 7: LUNGE_FOOT (low-line foot/ankle lunge in Epee)
    m = atom_id == ATOM_LUNGE_FOOT
    if np.any(m):
        act[m, 0] = np.where(sub_ticks[m] < 3, 3.0, 4.0)
        act[m, 1] = 1.0
        act[m, 2] = np.where(same_handed[m], 3.0, 2.0)  # OCTAVE / SEPTIME
        act[m, 3] = -0.78
        act[m, 5] = 1.0

    # 8: LUNGE_ARM (fast half-lunge wrist/forearm snipe)
    m = atom_id == ATOM_LUNGE_ARM
    if np.any(m):
        act[m, 0] = np.where(sub_ticks[m] == 0, 3.0, np.where(rear_wall[m] > 1.20, 2.0, 4.0))
        act[m, 1] = 1.0
        act[m, 3] = 0.05
        act[m, 5] = 1.0

    # 9: SABRE_CUT_MASK (fast zero-windup overhead head cut)
    m = atom_id == ATOM_SABRE_CUT_MASK
    if np.any(m):
        act[m, 0] = np.where(dist[m] > 1.65, np.where(sub_ticks[m] < 3, 3.0, 4.0), 1.0)
        act[m, 1] = 1.0
        act[m, 2] = sab_line[m]
        act[m, 3] = np.where(sub_ticks[m] == 0, 0.35, -0.85)
        act[m, 5] = 1.0

    # 10: SABRE_CUT_FLANK (feint high -> whip flank cut)
    m = atom_id == ATOM_SABRE_CUT_FLANK
    if np.any(m):
        act[m, 0] = np.where(dist[m] > 1.65, np.where(sub_ticks[m] < 3, 3.0, 4.0), 1.0)
        act[m, 1] = 1.0
        act[m, 2] = np.where(sub_ticks[m] == 0, 4.0, 6.0)  # QUINTE -> SECONDE
        act[m, 3] = np.where(sub_ticks[m] == 0, 0.40, -0.55)
        act[m, 4] = 0.25
        act[m, 5] = 1.0

    # 11: DUCK_INVITE (low duck invitation)
    m = atom_id == ATOM_DUCK_INVITE
    if np.any(m):
        act[m, 0] = np.where((dist[m] < 2.15) & (rear_wall[m] > 1.20), 2.0, 0.0)
        act[m, 1] = 0.0
        act[m, 2] = np.where(same_handed[m], 3.0, 2.0)
        act[m, 5] = 3.0  # DUCK

    # 12: RETRACT_CLOSE (retracted-arm infighting micro-step)
    m = atom_id == ATOM_RETRACT_CLOSE
    if np.any(m):
        act[m, 0] = np.where((dist[m] < 1.32) & (rear_wall[m] > 0.95), 2.0, 1.0)
        act[m, 1] = np.where((sub_ticks[m] % 3) == 0, 2.0, 1.0)  # RETRACT -> EXTEND
        act[m, 2] = np.where((sub_ticks[m] % 2) == 0, 0.0, 2.0)  # QUARTE / SEPTIME
        act[m, 5] = 3.0

    # 13: ABSENCE_BOUNCE (Octave/Seconde absence-of-blade bounce)
    m = atom_id == ATOM_ABSENCE_BOUNCE
    if np.any(m):
        fwd = (sub_ticks[m] % 6) < 3
        act[m, 0] = np.where(dist[m] > 2.40, 1.0, np.where(fwd, 1.0, np.where(rear_wall[m] > 1.20, 2.0, 0.0)))
        act[m, 1] = 0.0
        act[m, 2] = np.where(same_handed[m], 3.0, 6.0)  # OCTAVE / SECONDE
        act[m, 3] = -0.25
        act[m, 5] = 1.0

    # 14: PATIENT_LINE_SNIPER (v11.4 calibrated: lethal tall open-line Point-in-Line ambusher across all 3 weapons)
    m = atom_id == ATOM_PATIENT_LINE_SNIPER
    if np.any(m):
        blade_gap = np.linalg.norm(obs[m, 21:24] - obs[m, 36:39], axis=-1)
        my_bl = obs[m, 49]
        opp_tip_y = 1.24 + obs[m, 40]
        opp_line = np.round(obs[m, 13] * 3.0).astype(np.int32)
        opp_fw = np.round(obs[m, 10] * 7.0).astype(np.int32)
        closing_m = obs[m, 1] * 5.0
        opp_advancing = (closing_m > 0.20) | np.isin(opp_fw, (1, 2, 4, 5, 7))
        blade_taken = my_bl > 0.08
        # Fire crisp straight extension LUNGE (Footwork.LUNGE == 3.0!) when opponent steps forward into lunge range
        fire_lunge = (~blade_taken) & (
            ((dist[m] <= 2.48) & opp_advancing) | (dist[m] <= 2.15)
        )
        too_close = (dist[m] < 1.95) & (rear_wall[m] > 0.90) & (~fire_lunge)
        too_far = dist[m] > 2.85
        act[m, 0] = np.where(
            blade_taken & (rear_wall[m] > 0.90),
            2.0,
            np.where(fire_lunge, 3.0, np.where(too_close, 2.0, np.where(too_far, 1.0, 0.0))),
        )
        # Hold calm extended Point-in-Line in measure; retract briefly only if blade is beaten
        act[m, 1] = np.where(fire_lunge | ((dist[m] < 3.10) & (~blade_taken)), 1.0, 0.0)
        # Hold steady closed Sixte Point-in-Line (avoiding twitchy line-flips that drop PiL priority); disengage to Quarte only if beaten
        chosen_line = np.where(blade_taken, 0.0, 1.0)
        act[m, 2] = chosen_line
        # Aim tip directly at weapon-valid target center (compensating for Sixte +0.16m / Quarte -0.15m guard offset & height!)
        w_code = np.round(obs[m, 42]).astype(np.int32)
        epee_pitch = np.where(opp_tip_y > 1.28, -0.36, np.where(opp_tip_y < 1.00, -0.14, -0.26))
        foil_pitch = np.where(opp_tip_y > 1.26, -0.28, -0.22)
        sabre_pitch = np.where(opp_tip_y > 1.26, -0.20, -0.12)
        snipe_pitch = np.where(w_code == 0, epee_pitch, np.where(w_code == 1, foil_pitch, sabre_pitch))
        act[m, 3] = snipe_pitch
        # Sixte (1.0) hand sits at z=+0.16m -> yaw=-0.22 aims straight at chest; Quarte (0.0) sits at z=-0.15m -> yaw=+0.20
        act[m, 4] = np.where(chosen_line > 0.5, -0.22, 0.20)
        act[m, 5] = 0.0

    # 15: DISTANCE_BIND_LOCK (v11.4 calibrated: engages opponent's blade from distance -> straight opposition lockout lunge)
    m = atom_id == ATOM_DISTANCE_BIND_LOCK
    if np.any(m):
        blade_gap = np.linalg.norm(obs[m, 21:24] - obs[m, 36:39], axis=-1)
        my_bl = obs[m, 49]
        opp_bl = obs[m, 50]
        opp_line = np.round(obs[m, 13] * 3.0).astype(np.int32)
        opp_in_sixte = np.isin(opp_line, (1, 3, 5))
        # Match opponent's physical blade side (same line if RvR/LvL, mirrored line if RvL/LvR!)
        match_my_sixte = np.where(same_handed[m], opp_in_sixte, ~opp_in_sixte)
        bind_line = np.where(match_my_sixte, 1.0, 0.0)
        have_bind = (opp_bl > 0.03) | ((blade_gap < 0.20) & (my_bl < 0.08))
        fire_lock = have_bind & (dist[m] <= 2.50)
        need_close = (~fire_lock) & (dist[m] > 2.15)
        pull_reset = (~have_bind) & (dist[m] < 1.95) & (rear_wall[m] > 0.90)
        act[m, 0] = np.where(fire_lock, 3.0, np.where(pull_reset, 2.0, np.where(need_close, 1.0, 0.0)))
        act[m, 1] = np.where(fire_lock | (dist[m] < 2.90), 1.0, 0.0)
        act[m, 2] = bind_line
        w_code = np.round(obs[m, 42]).astype(np.int32)
        act[m, 3] = np.where(w_code == 0, -0.24, np.where(w_code == 1, -0.24, -0.14))
        act[m, 4] = np.where(bind_line > 0.5, -0.22, 0.20)
        act[m, 5] = 0.0

    # 16: TEMPO_SNAP_PIL (v13.2 human-hardening: holds retracted guard in Sixte OR Quarte, then snaps straight into
    # Point-in-Line / stop-hit out of tempo the instant the opponent advances into measure; disengages if beaten)
    m = atom_id == ATOM_TEMPO_SNAP_PIL
    if np.any(m):
        slot_idx = np.flatnonzero(m)
        prefer_quarte = (slot_idx % 2) == 1
        opp_fw = np.round(obs[m, 11] * 7.0).astype(np.int32)
        my_bl = obs[m, 49]
        opp_tip_y = obs[m, 37]
        closing_m = obs[m, 1] * 5.0
        opp_advancing = (closing_m > 0.15) | np.isin(opp_fw, (1, 4, 5, 7))
        blade_taken = my_bl > 0.08
        # Snap straight into Point-in-Line out of tempo when opponent steps forward inside 2.95m (or crowds < 2.35m)
        snap_pil = (~blade_taken) & (((dist[m] <= 2.95) & opp_advancing) | (dist[m] <= 2.35))
        # Crisp stop-hit lunge if opponent commits hard inside 2.35m while advancing
        fire_stophit = (~blade_taken) & (dist[m] <= 2.35) & opp_advancing
        too_close = (dist[m] < 1.95) & (rear_wall[m] > 0.90) & (~fire_stophit)
        too_far = dist[m] > 2.75
        act[m, 0] = np.where(
            blade_taken & (rear_wall[m] > 0.90),
            2.0,
            np.where(fire_stophit, 3.0, np.where(too_close, 2.0, np.where(too_far, 1.0, 0.0))),
        )
        act[m, 1] = np.where(snap_pil, 1.0, 0.0)
        # Half slots hold Sixte (1.0), half hold Quarte (0.0); disengage to opposite line if beaten
        base_line = np.where(prefer_quarte, 0.0, 1.0)
        chosen_line = np.where(blade_taken, 1.0 - base_line, base_line)
        act[m, 2] = chosen_line
        w_code = np.round(obs[m, 42]).astype(np.int32)
        epee_pitch = np.where(opp_tip_y > 1.28, -0.36, np.where(opp_tip_y < 1.00, -0.14, -0.26))
        foil_pitch = np.where(opp_tip_y > 1.26, -0.28, -0.22)
        sabre_pitch = np.where(opp_tip_y > 1.26, -0.20, -0.12)
        act[m, 3] = np.where(w_code == 0, epee_pitch, np.where(w_code == 1, foil_pitch, sabre_pitch))
        act[m, 4] = np.where(chosen_line > 0.5, -0.22, 0.20)
        act[m, 5] = 0.0

    # 17: OPP_FLECHE_RUSH (v13.3 human-hardening: tall opposition flèche in inward-6 vs opposite-handed,
    # straight-4 rush vs same-handed; keeps point aimed on target unless heavily beaten to punish weak parries)
    m = atom_id == ATOM_OPP_FLECHE_RUSH
    if np.any(m):
        my_bl = obs[m, 49]
        opp_tip_y = obs[m, 37]
        heavy_beat = my_bl > 0.25
        # Opposite-handed (LvR/RvL): closed Sixte (1.0) angled inward; Same-handed (LvL/RvR): straight into Quarte (0.0)
        rush_line = np.where(same_handed[m], 0.0, 1.0)
        in_fleche_range = (dist[m] <= 3.10) & (~heavy_beat)
        in_lunge_range = (dist[m] <= 2.30) & same_handed[m] & (~heavy_beat)
        act[m, 0] = np.where(
            heavy_beat & (rear_wall[m] > 0.90),
            2.0,
            np.where(in_lunge_range, 3.0, np.where(in_fleche_range, 5.0, 1.0)),
        )
        act[m, 1] = np.where(heavy_beat, 0.0, 1.0)
        act[m, 2] = rush_line
        w_code = np.round(obs[m, 42]).astype(np.int32)
        epee_pitch = np.where(opp_tip_y > 1.28, -0.34, -0.24)
        foil_pitch = np.where(opp_tip_y > 1.26, -0.26, -0.20)
        sabre_pitch = np.where(opp_tip_y > 1.26, -0.18, -0.10)
        act[m, 3] = np.where(w_code == 0, epee_pitch, np.where(w_code == 1, foil_pitch, sabre_pitch))
        # Inward-6 lockout yaw (-0.30) vs opposite-handed; straight Quarte yaw (+0.20) vs same-handed
        act[m, 4] = np.where(same_handed[m], 0.20, -0.30)
        act[m, 5] = 0.0

    # 18: IDLE_TARGET (v13.3: calm stationary en-garde dummy so bots learn to finish cleanly vs unreacting opponents)
    m = atom_id == ATOM_IDLE_TARGET
    if np.any(m):
        slot_idx = np.flatnonzero(m)
        act[m, 0] = 0.0
        act[m, 1] = 0.0
        act[m, 2] = np.where((slot_idx % 2) == 0, 1.0, 0.0)
        act[m, 3] = -0.10
        act[m, 4] = 0.0
        act[m, 5] = 0.0

    # 19: AIP_SNIPER (v14.2: Attack-in-Preparation / Stop-Hit predator; holds poised 2.35-2.65m measure and
    # fires a fast aimed extension-lunge the instant the opponent steps inside 2.45m unprepared/off-line)
    m = atom_id == ATOM_AIP_SNIPER
    if np.any(m):
        my_bl = obs[m, 49]
        closing_spd = obs[m, 1] * 10.0
        opp_arm = obs[m, 12]
        opp_tip_y = obs[m, 37]
        blade_gap_m = np.linalg.norm(obs[m, 21:24] - obs[m, 36:39], axis=-1)
        unprepared = (opp_arm < 0.58) | (blade_gap_m > 0.20)
        trigger_stop_hit = (dist[m] <= 2.45) & (dist[m] >= 1.55) & (closing_spd > 0.30) & unprepared & (my_bl < 0.20)
        too_close_beaten = (my_bl >= 0.20) | (dist[m] < 1.55)
        too_far = dist[m] > 2.75
        act[m, 0] = np.where(
            trigger_stop_hit,
            3.0,
            np.where(too_close_beaten & (rear_wall[m] > 0.90), 2.0, np.where(too_far, 1.0, 0.0)),
        )
        act[m, 1] = np.where(trigger_stop_hit, 1.0, 0.0)
        # Closed Sixte vs same-handed, Quarte vs opposite-handed for clean counter-line stop-hits
        act[m, 2] = np.where(same_handed[m], 1.0, 0.0)
        w_code = np.round(obs[m, 42]).astype(np.int32)
        epee_pitch = np.where(opp_tip_y > 1.28, -0.28, -0.18)
        foil_pitch = np.where(opp_tip_y > 1.26, -0.22, -0.14)
        sabre_pitch = np.where(opp_tip_y > 1.26, -0.16, -0.08)
        act[m, 3] = np.where(trigger_stop_hit, np.where(w_code == 0, epee_pitch, np.where(w_code == 1, foil_pitch, sabre_pitch)), -0.08)
        act[m, 4] = np.where(trigger_stop_hit, np.where(same_handed[m], -0.18, 0.16), 0.0)
        act[m, 5] = 0.0

    return act


def _fast_v45_opponent_options(
    obs_p2: np.ndarray,
    same_handed: np.ndarray,
    weapon_idx: int,
    opp_is_classical: np.ndarray,
    rng: np.random.Generator,
    force_attack: np.ndarray | None = None,
) -> list[OptionSpec]:
    """Fast vectorized opponent option selector: 50% v4.5 neural archetype + 20% classical v3.3-style."""
    N = len(obs_p2)
    dist = obs_p2[:, 0] * 7.0
    opp_fw = np.round(obs_p2[:, 10] * 7.0).astype(np.int64)
    opp_arm = obs_p2[:, 12]
    row = obs_p2[:, 43]
    blade_gap = np.linalg.norm(obs_p2[:, 21:24] - obs_p2[:, 36:39], axis=-1)
    my_stam = obs_p2[:, 53]
    out: list[OptionSpec] = []
    for i in range(N):
        d = float(dist[i])
        sh = 1.0 if same_handed[i] else -1.0
        opp_lunging = opp_fw[i] in (4, 5)
        opp_has_row = row[i] < -0.5
        have_row = row[i] > 0.5

        if force_attack is not None and force_attack[i]:
            # Defensive tactical skills face an immediate aggressive incoming attack!
            if weapon_idx == 2:
                out.append(OptionSpec("ATOM", ATOM_SABRE_CUT_MASK) if rng.random() < 0.5 else OptionSpec("C", 4, (0.0, 0.0)))
            elif weapon_idx == 1:
                out.append(OptionSpec("ATOM", ATOM_LUNGE_TORSO) if rng.random() < 0.55 else OptionSpec("C", 2, (0.05, 0.0, 0.5)))
            else:
                out.append(OptionSpec("ATOM", ATOM_LUNGE_TORSO) if rng.random() < 0.5 else OptionSpec("A", 3, (-0.06, 0.0, sh)))
            continue

        if opp_is_classical[i]:
            # Classical v3.3-style straight attacker / crisp defender
            if weapon_idx == 2:  # Sabre
                if opp_has_row and d < 2.30:
                    out.append(OptionSpec("B", 0, (-1.0, 0.2, 0.95)))
                elif d <= 2.35:
                    out.append(OptionSpec("ATOM", ATOM_SABRE_CUT_MASK if rng.random() < 0.6 else ATOM_SABRE_CUT_FLANK))
                else:
                    out.append(OptionSpec("ATOM", ATOM_ADVANCE_GUARD))
            elif weapon_idx == 1:  # Foil
                if opp_has_row and d < 2.25:
                    out.append(OptionSpec("B", 4 if d > 1.80 else 0, (sh, 0.0, 0.92)))
                elif d <= 2.30:
                    out.append(OptionSpec("ATOM", ATOM_LUNGE_TORSO))
                else:
                    out.append(OptionSpec("ATOM", ATOM_ADVANCE_GUARD))
            else:  # Epee
                if opp_lunging and d < 2.35:
                    out.append(OptionSpec("B", 9, (sh, -0.04, 0.9)))
                elif d <= 2.35:
                    out.append(OptionSpec("ATOM", ATOM_LUNGE_FOOT if (d < 2.20 and rng.random() < 0.25) else ATOM_LUNGE_TORSO))
                else:
                    out.append(OptionSpec("ATOM", ATOM_ADVANCE_GUARD))
        else:
            # Live v4.5 neural archetype mix
            if my_stam[i] < 0.32 and d > 2.35 and not opp_has_row:
                out.append(OptionSpec("ATOM", ATOM_STAMINA_RECOVER))
            elif weapon_idx == 2:  # Sabre v4.5
                if d >= 3.65 and not opp_has_row:
                    out.append(OptionSpec("A", 2, (0.92, 0.0)))  # BoxLaunch
                elif opp_has_row or (opp_lunging and not have_row):
                    if opp_lunging and d > 2.08:
                        out.append(OptionSpec("A", 1 if rng.random() < 0.5 else 5, (0.0, 0.0, 0.22)))
                    elif d < 2.10:
                        out.append(OptionSpec("B", 11, (-1.0, 0.95)))
                    else:
                        out.append(OptionSpec("B", 0, (-1.0, 0.2, 0.95)))
                elif d <= 2.35:
                    r = rng.random()
                    if r < 0.40:
                        out.append(OptionSpec("C", 4, (0.0, 0.0)))  # EdgeCutArc
                    elif r < 0.70:
                        out.append(OptionSpec("C", 10, (0.5, 0.0)))  # SabreWhipOver
                    elif r < 0.85:
                        out.append(OptionSpec("C", 15, (0.04, 0.92)))  # CenterlineThrust
                    else:
                        out.append(OptionSpec("ATOM", ATOM_SABRE_CUT_MASK))
                else:
                    out.append(OptionSpec("A", 6, (0.88, sh)) if have_row else OptionSpec("ATOM", ATOM_ADVANCE_GUARD))
            elif weapon_idx == 1:  # Foil v4.5
                if opp_has_row or (opp_lunging and not have_row):
                    if opp_lunging and d > 2.12:
                        out.append(OptionSpec("A", 1, (-0.04, 0.0, 0.22)))
                    elif d < 1.58:
                        out.append(OptionSpec("B", 8, (1.0, -0.05)))
                    elif d < 1.85:
                        out.append(OptionSpec("B", 11, (sh, 0.92)))
                    else:
                        out.append(OptionSpec("B", 4, (sh, 0.0)))
                elif d <= 2.35:
                    r = rng.random()
                    if d < 1.55:
                        out.append(OptionSpec("C", 6, (-0.08, 0.0, 0.80)))
                    elif r < 0.25:
                        out.append(OptionSpec("C", 2, (0.05, 0.0, 0.5)))  # AngledFlick
                    elif r < 0.45 and blade_gap[i] < 0.35:
                        out.append(OptionSpec("B", 1, (sh, 0.92)))  # BladeBeat
                    elif r < 0.65:
                        out.append(OptionSpec("C", 0, (sh, -0.05, 0.0)))  # FeintDisengage
                    else:
                        out.append(OptionSpec("ATOM", ATOM_LUNGE_TORSO))
                else:
                    out.append(OptionSpec("ATOM", ATOM_ADVANCE_GUARD))
            else:  # Epee v4.5
                if opp_lunging and d < 2.40:
                    out.append(OptionSpec("B", 9 if rng.random() < 0.6 else 10, (sh, -0.04, 0.92)))
                elif d <= 2.45:
                    r = rng.random()
                    if blade_gap[i] < 0.28 and r < 0.45:
                        out.append(OptionSpec("B", 5, (1.0, sh)))  # PriseDeFer
                    elif opp_arm[i] > 0.45 and r < 0.65:
                        out.append(OptionSpec("C", 8, (0.0, 0.10)))  # HandPick
                    elif r < 0.80:
                        out.append(OptionSpec("A", 3, (-0.06, 0.0, sh)))  # FlecheBurst
                    else:
                        out.append(OptionSpec("ATOM", ATOM_LUNGE_TORSO))
                else:
                    out.append(OptionSpec("ATOM", ATOM_ADVANCE_GUARD))
    return out


def _load_adversarial_bot_classes(weapon: Weapon) -> tuple[list[type], list[type]]:
    """Lazy-import frozen v4.5 and v3.3 archetype bot classes for live adversarial training."""
    if weapon == Weapon.EPEE:
        from bots.epee_v4_5 import FlecheFlickerBot as E45F, FootTouchBot as E45Ft, HandSniperBot as E45H, PriseDeFerBot as E45P
        from bots.epee_v3_3 import FlecheFlickerBot as E33F, FootTouchBot as E33Ft, HandSniperBot as E33H, PriseDeFerBot as E33P
        return [E45H, E45P, E45Ft, E45F], [E33H, E33P, E33Ft, E33F]
    if weapon == Weapon.FOIL:
        from bots.foil_v4_5 import AbsenceBaiterBot as F45A, DynamicFlickerBot as F45D, InFighterBot as F45I, PointControlBot as F45P
        from bots.foil_v3_3 import AbsenceBaiterBot as F33A, DynamicFlickerBot as F33D, InFighterBot as F33I, PointControlBot as F33P
        return [F45P, F45D, F45I, F45A], [F33P, F33D, F33I, F33A]
    from bots.sabre_v4_5 import BoxParryBot as S45B, OffTheLineBot as S45O, PullShortBot as S45P, SkyHookBot as S45S
    from bots.sabre_v3_3 import BoxParryBot as S33B, OffTheLineBot as S33O, PullShortBot as S33P, SkyHookBot as S33S
    return [S45O, S45P, S45B, S45S], [S33O, S33P, S33B, S33S]


def _load_v12_cross_weapon_pools(
    weapon: Weapon,
    use_v12_bots: bool = False,
    use_v12_1_bots: bool = False,
    use_v12_2_bots: bool = False,
    use_v12_3_bots: bool = False,
    use_v12_4_bots: bool = False,
) -> tuple[list[type], list[type], list[type]]:
    """Lazy-import all 27 v11.4..v12.4 bots grouped as (native_9, other_weapon_a_9, other_weapon_b_9)."""
    if use_v12_4_bots:
        from bots.epee_v12_4 import ALL_EPEE_V124_BOTS as _EB
        from bots.foil_v12_4 import ALL_FOIL_V124_BOTS as _FB
        from bots.sabre_v12_4 import ALL_SABRE_V124_BOTS as _SB
    elif use_v12_3_bots:
        from bots.epee_v12_3 import ALL_EPEE_V123_BOTS as _EB
        from bots.foil_v12_3 import ALL_FOIL_V123_BOTS as _FB
        from bots.sabre_v12_3 import ALL_SABRE_V123_BOTS as _SB
    elif use_v12_2_bots:
        from bots.epee_v12_2 import ALL_EPEE_V122_BOTS as _EB
        from bots.foil_v12_2 import ALL_FOIL_V122_BOTS as _FB
        from bots.sabre_v12_2 import ALL_SABRE_V122_BOTS as _SB
    elif use_v12_1_bots:
        from bots.epee_v12_1 import ALL_EPEE_V121_BOTS as _EB
        from bots.foil_v12_1 import ALL_FOIL_V121_BOTS as _FB
        from bots.sabre_v12_1 import ALL_SABRE_V121_BOTS as _SB
    elif use_v12_bots:
        from bots.epee_v12 import ALL_EPEE_V12_BOTS as _EB
        from bots.foil_v12 import ALL_FOIL_V12_BOTS as _FB
        from bots.sabre_v12 import ALL_SABRE_V12_BOTS as _SB
    else:
        from bots.epee_v11_4 import ALL_EPEE_V114_BOTS as _EB
        from bots.foil_v11_4 import ALL_FOIL_V114_BOTS as _FB
        from bots.sabre_v11_4 import ALL_SABRE_V114_BOTS as _SB

    by_w = {
        Weapon.EPEE: list(_EB),
        Weapon.FOIL: list(_FB),
        Weapon.SABRE: list(_SB),
    }
    others = [w for w in (Weapon.EPEE, Weapon.FOIL, Weapon.SABRE) if w != weapon]
    return by_w[weapon], by_w[others[0]], by_w[others[1]]


def _make_v12_visitor(bot_cls: type, target_weapon: Weapon, opp_lh: bool) -> object:
    """Instantiate a v11.4 bot configured to fence in `target_weapon` (activating v12 cross-weapon adapters if cross-weapon)."""
    from dataclasses import replace as dc_replace

    bot = bot_cls()
    bot.loadout = dc_replace(bot.loadout, weapon=target_weapon, left_handed=opp_lh)
    return bot


class AdversarialBotPool:
    """Runs real frozen v4.5 and v3.3 FencerAgent bots at exact 60-Hz / 15-aps cadence inside the 15-Hz training loop."""

    def __init__(
        self,
        bots_by_slot: dict[int, object],
        seed: int,
        visual_delay_ticks: int = 0,
        tactile_delay_ticks: int = 0,
        perspective_2d: bool = False,
    ) -> None:
        self.bots = bots_by_slot
        self.slots = np.array(sorted(bots_by_slot.keys()), dtype=np.int64)
        for idx, slot in enumerate(self.slots):
            bot = self.bots[int(slot)]
            if visual_delay_ticks > 0 or tactile_delay_ticks > 0 or perspective_2d:
                bot.perception_buffer = PerceptionDelayBuffer(
                    visual_delay_ticks, tactile_delay_ticks, perspective_2d=perspective_2d, seed=seed + idx * 17
                )
            bot.reset(seed=seed + idx * 31, side=1)

    def reset_slots(self, done_idxs: np.ndarray, rng: np.random.Generator) -> None:
        for slot in done_idxs:
            s = int(slot)
            bot = self.bots.get(s)
            if bot is not None:
                bot.reset(seed=int(rng.integers(0, 1_000_000)), side=1)

    def step_ticks(self, obs_p2: np.ndarray, out_a2: np.ndarray, n_ticks: int = 4) -> None:
        """Advances each live bot `n_ticks` physics ticks (exact 60-Hz cadence) and writes its 6D action into out_a2."""
        for slot in self.slots:
            s = int(slot)
            bot = self.bots[s]
            o = obs_p2[s]
            a = bot.act_raw(o)
            for _ in range(n_ticks - 1):
                a = bot.act_raw(o)
            out_a2[s] = a

    def step_15hz(self, obs_p2: np.ndarray, out_a2: np.ndarray) -> None:
        self.step_ticks(obs_p2, out_a2, n_ticks=4)


def build_tactical_input(
    obs: np.ndarray,
    prev_obs: np.ndarray,
    skill_ids: np.ndarray,
    loadout_feats: np.ndarray,
    cur_opt: np.ndarray,
    cur_opt_ticks: np.ndarray,
    num_skills: int = 8,
) -> np.ndarray:
    """Builds the 104-dim tactical observation vector."""
    aug = compute_kinematic_features(obs, prev_obs, 4 / 60.0)
    s_oh = np.eye(num_skills, dtype=np.float32)[skill_ids]
    s_diff = obs[:, 47] - obs[:, 48]
    is_trailing = (s_diff < -0.01).astype(np.float32)
    is_la_belle = ((obs[:, 47] >= 14.0 / 15.0 - 1e-3) & (obs[:, 48] >= 14.0 / 15.0 - 1e-3)).astype(np.float32)
    closing = obs[:, 1]
    tempo_score = np.stack([s_diff, is_trailing, is_la_belle, closing], axis=-1).astype(np.float32)

    rear_wall = np.clip((7.0 + obs[:, 2] * 7.0) / 7.0, 0.0, 1.0)
    blade_gap = np.clip(np.linalg.norm(obs[:, 21:24] - obs[:, 36:39], axis=-1), 0.0, 2.0)
    opt_ctx = np.stack(
        [
            cur_opt.astype(np.float32) / float(NUM_OPTIONS),
            np.clip(cur_opt_ticks.astype(np.float32) / 18.0, 0.0, 1.0),
            (cur_opt_ticks > 0).astype(np.float32),
            obs[:, 53],  # my_stamina
            rear_wall,
            blade_gap,
        ],
        axis=-1,
    ).astype(np.float32)
    return np.concatenate([aug, s_oh, tempo_score, loadout_feats, opt_ctx], axis=-1).astype(np.float32, copy=False)


def train_weapon_tactics(
    weapon: Weapon,
    skills: Sequence[TacticalSkillSpec],
    default_out_dir: str,
    v6_mode: bool = False,
) -> None:
    ver_tag = "v6" if v6_mode else "v5"
    parser = argparse.ArgumentParser(description=f"Train {ver_tag} {weapon.value.upper()} Archetype Tactical RL Skills (8 skills).")
    parser.add_argument("--num-envs", type=int, default=192, help="Total parallel envs (multiple of 48 recommended)")
    parser.add_argument("--blade-segments", type=int, default=8 if v6_mode else 16, help="Elastic blade segments")
    parser.add_argument(
        "--micro-skills-dir",
        type=str,
        default=str(REPO_ROOT / "checkpoints" / ("skills_v6_adversarial" if v6_mode else "skills_v1_adversarial_v4_5")),
        help="Directory containing frozen Stage-1.5 micro-skill checkpoints",
    )
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--rollout-steps", type=int, default=32, help="5-Hz tactical decisions per rollout (32 = 6.4 s)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ent-coef", type=float, default=0.035)
    parser.add_argument("--clip-eps", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=5100 + WEAPON_TO_IDX[weapon.value] * 100)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--log-interval", type=int, default=20)
    parser.add_argument("--save-interval", type=int, default=100)
    parser.add_argument("--snapshot-interval", type=int, default=200)
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / default_out_dir))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--resume-from", type=str, default="", help="Warm-start policy weights from a prior latest.pt (resets update=0 and Adam)")
    parser.add_argument("--adversarial", action="store_true", help="Enable v5.1 live adversarial opponent pool (v4.5 + v3.3 bots + self-play + drills)")
    parser.add_argument("--league", action="store_true", help="Enable v5.2 PFSP self-play league + 36 style bonuses + stress drills + cosine LR + best-ckpt eval")
    parser.add_argument("--lr-min", type=float, default=3e-5, help="Cosine LR floor in --league mode")
    parser.add_argument("--eval-interval", type=int, default=200, help="Live-bout validation interval for best_policy export in --league mode")
    parser.add_argument("--style-coef", type=float, default=1.0, help="Multiplier on the 36 archetype style bonuses in --league mode")
    parser.add_argument("--decision-every", type=int, default=DECISION_EVERY, help="15-Hz sub-steps per tactical decision (3=5Hz, 2=7.5Hz for Sabre)")
    parser.add_argument("--no-jitter", action="store_true", help="Disable blade firmness / stat loadout jitter")
    parser.add_argument("--arch", type=str, default="gru", choices=["gru", "transformer"], help="Tactical policy backbone (v6=gru, v6.1=transformer)")
    parser.add_argument("--d-model", type=int, default=192, help="Transformer d_model (v6.1)")
    parser.add_argument("--n-layers", type=int, default=2, help="Transformer layers (v6.1)")
    parser.add_argument("--n-heads", type=int, default=4, help="Transformer attention heads (v6.1)")
    parser.add_argument("--seq-len", type=int, default=64, help="Transformer KV-cache context window length (v6.1)")
    parser.add_argument("--cross-touch-prob", type=float, default=0.85, help="Prob of keeping Transformer KV-cache across touch resets (multi-touch memory)")
    parser.add_argument("--v9", action="store_true", help="Enable v9 persistent stamina (5t/15t mix, v8.2 anchors, tired-opponent & fatigued-efficiency rewards)")
    parser.add_argument("--v9_1", action="store_true", help="Enable v9.1 (v9 + Foil/Sabre no-RoW 2-light counterattack penalty, clean-RoW bonus & repeated simultaneous penalty)")
    parser.add_argument("--visual-delay", type=int, default=0, help="v10+: opponent visual perception delay in 15 Hz steps (2 = 133 ms)")
    parser.add_argument("--tactile-delay", type=int, default=0, help="v10+: blade-feel tactile delay in 15 Hz steps (1 = 67 ms)")
    parser.add_argument("--perspective-2d", action="store_true", help="v11+: egocentric 2D perspective + d^2 depth noise + occlusion")
    parser.add_argument("--asymmetric-critic", action="store_true", help="v11+: privileged 0ms true-3D critic during PPO (discarded at inference)")
    parser.add_argument("--rand-builds", action="store_true", help="v11.1+: 15%% randomized/skewed opponent heights & stat builds to teach weakness exploitation")
    parser.add_argument("--sniper-opp", action="store_true", help="v11.2+: 15%% tall patient line-sniper opponent slots + Epee anti-double shaping")
    parser.add_argument("--v11_3", action="store_true", help="v11.3 Epee tactical patience: no speed bonus + unprotected-rush penalty (-0.25)")
    parser.add_argument("--v11_4", action="store_true", help="v11.4 Point-in-Line & Distance-Bind tall precision drills (10%% inside stress-drill bucket) + RoW-safe anti-walk-in penalty")
    parser.add_argument("--v12", action="store_true", help="v12 Cross-Meta League: replaces legacy v4.5/v5.2/v8 slots with 20%% v11.4 adapted cross-weapon visitors + 5%% v11.4 native anchor")
    parser.add_argument("--v12_1", action="store_true", help="v12.1 Cross-Meta League: uses v12 bots as adapted cross-weapon visitors + native anchor under high_fleche_cost=True")
    parser.add_argument("--v12_2", action="store_true", help="v12.2 Footwork-v2 Cross-Meta League: uses v12.1 bots as adapted cross-weapon visitors + native anchor under footwork_v2_enabled=True")
    parser.add_argument("--v12_3", action="store_true", help="v12.3 Footwork-v2 Polish: uses v12.2 visitors + mid-flèche blade-taken (-0.05) & flèche-got-hit (-0.25) shaping")
    parser.add_argument("--v12_4", action="store_true", help="v12.4 Slow-Flèche (3.8 m/s + 20%% CoM) Cross-Meta League: uses v12.3 visitors + v12.3 flèche shaping")
    parser.add_argument("--v13", action="store_true", help="v13.0 Modern League: uses v12.4 visitors + 18-bout v12.4 live validation (replaces legacy v4.4/v4.5/v5.2 val)")
    parser.add_argument("--v13_2", action="store_true", help="v13.2 Anti-PiL Tempo-Snap Hardening: 10%% Tempo-Snap multi-line PiL + impact walk-in penalty + v13.1 validation")
    parser.add_argument("--v13_3", action="store_true", help="v13.3 Human-Meta Polish: adds 5%% Tall Opposition-Flèche/Straight-4 rush + 2.5%% Idle target + v13.2 validation")
    parser.add_argument("--v14", action="store_true", help="v14.0 No-Flèche Generation: enables --no-fleche + v13.3 live validation under fleche_enabled=False")
    parser.add_argument("--v14_1", action="store_true", help="v14.1 En-Garde v2 + Aerobic Stamina: enables --v14 --no-fleche --en-garde-v2 + v14.0 live validation")
    parser.add_argument("--v14_2", action="store_true", help="v14.2 Fluidity & Tempo Respect: enables --v14_1 --offhand-v2 + AiP stop-hit predator + phrase commitment + v14.1 live validation")
    parser.add_argument("--no-fleche", action="store_true", help="Completely disable FootworkCmd::Fleche in all weapons (fleche_enabled=False)")
    parser.add_argument("--en-garde-v2", action="store_true", help="Enable coach-refined en_garde_v2_enabled posture across all 3 weapons")
    parser.add_argument("--offhand-v2", action="store_true", help="Enable relaxed modern offhand_v2_enabled posture across all 3 weapons")
    parser.add_argument("--pred-coef", type=float, default=0.0, help="v10.1+: auxiliary predictive world-model MSE loss weight (e.g. 0.15)")
    args = parser.parse_args()
    if getattr(args, "v14_2", False):
        args.v14_1 = True
        args.offhand_v2 = True
    if getattr(args, "v14_1", False):
        args.v14 = True
        args.en_garde_v2 = True
    if getattr(args, "v14", False):
        args.v13_3 = True
        args.no_fleche = True
    if getattr(args, "v13_3", False):
        args.v13_2 = True
    if getattr(args, "v13_2", False):
        args.v13 = True
    if getattr(args, "v13", False):
        args.v12_4 = True
    if getattr(args, "v12_4", False):
        args.v12_3 = True
    if getattr(args, "v12_3", False):
        args.v12_2 = True
    if getattr(args, "v12_2", False):
        args.v12_1 = True
    if getattr(args, "v12_1", False):
        args.v12 = True
    if getattr(args, "v12", False):
        args.v11_4 = True
        args.league = True
        import fencing_sdk.skills.tactical_v5 as _tv5
        _tv5._ENABLE_V12_ADAPTERS = True
    if getattr(args, "v9_1", False):
        args.v9 = True
    is_tx = args.arch == "transformer"
    if args.league:
        args.adversarial = True
    dec_every = max(1, int(args.decision_every))
    use_30hz_adv = bool(args.adversarial and weapon == Weapon.SABRE and dec_every <= 2)

    assert len(skills) in (8, 12, 16, 18), f"Expected 8, 12, 16, or 18 tactical skills for {weapon.value}, got {len(skills)}"
    for s in skills:
        assert len(s.options) == NUM_OPTIONS, f"{s.name} must define {NUM_OPTIONS} options, got {len(s.options)}"

    torch.set_num_threads(1)
    rng = np.random.default_rng(args.seed)
    rollout_dev, train_dev = select_devices(args.device)
    weapon_idx = WEAPON_TO_IDX[weapon.value]
    is_foil = weapon == Weapon.FOIL
    is_epee = weapon == Weapon.EPEE

    # Build 6 * len(skills) buckets: len(skills) x 2 handedness (RvR/RvL) x 3 firmness/stat jitter variants
    n_buckets = len(skills) * 6
    envs_per_bucket = max(2, args.num_envs // n_buckets)
    N = envs_per_bucket * n_buckets
    buckets = []
    slot_sid = np.zeros(N, dtype=np.int64)
    slot_same_handed = np.ones(N, dtype=bool)
    slot_lo = np.zeros(N, dtype=np.float32)
    slot_hi = np.zeros(N, dtype=np.float32)
    slot_max_dec = np.zeros(N, dtype=np.int64)
    slot_loadout_feats = np.zeros((N, 10), dtype=np.float32)
    # Opponent modes:
    # Standard v5:      0=v4.5 vectorized (50%), 1=self-play snap (30%), 2=classical vectorized (20%)
    # Adversarial v5.1: 3=LIVE v4.5 (35%), 4=LIVE v3.3 (25%), 1=self-play snap (20%), 0=vectorized drills (20%)
    # League v5.2:      1=PFSP self-play (45%), 5=stochastic self-play T=0.6 (15%),
    #                   3=LIVE v4.5 (10%), 6=LIVE v4.4 (10%), 4=LIVE v3.3 (5%), 0=stress drills (15%)
    slot_opp_mode = np.zeros(N, dtype=np.int64)
    v45_classes, v33_classes = _load_adversarial_bot_classes(weapon) if args.adversarial else ([], [])
    v44_classes = []
    v52_classes = []
    v8_anchor_classes = []
    v12_native_classes: list[type] = []
    v12_other_a_classes: list[type] = []
    v12_other_b_classes: list[type] = []
    if args.league:
        from rl_skills.tactics_v5_2_league import PFSPTracker, StyleBonusTracker, load_v44_bot_classes, load_v52_bot_classes, load_v8_anchor_bot_classes, load_v82_anchor_bot_classes, run_fast_live_validation
        v44_classes = load_v44_bot_classes(weapon)
        if v6_mode:
            v52_classes = load_v52_bot_classes(weapon)
            v8_anchor_classes = load_v82_anchor_bot_classes(weapon) if getattr(args, "v9", False) else load_v8_anchor_bot_classes(weapon)
        if getattr(args, "v12", False):
            v12_native_classes, v12_other_a_classes, v12_other_b_classes = _load_v12_cross_weapon_pools(
                weapon,
                use_v12_bots=bool(getattr(args, "v12_1", False)),
                use_v12_1_bots=bool(getattr(args, "v12_2", False)),
                use_v12_2_bots=bool(getattr(args, "v12_3", False)),
                use_v12_3_bots=bool(getattr(args, "v12_4", False)),
                use_v12_4_bots=bool(getattr(args, "v13", False)),
            )
    adv_bots_by_slot: dict[int, object] = {}

    # Collect all archetype loadouts for opponent pool variety (4, 6, or 8 archetypes)
    arch_loadouts = [skills[k * 2].base_loadout for k in range(len(skills) // 2)]

    offset = 0
    b_idx = 0
    for sk in skills:
        for opp_lh in (False, True):
            for f_delta in (-1, 0, 1):
                p1_lo, _ = jitter_loadout(
                    sk.base_loadout, sk.base_stats_60,
                    0 if args.no_jitter else f_delta,
                    rng,
                    apply_stat_jitter=(not args.no_jitter),
                    apply_height_jitter=(v6_mode and not args.no_jitter),
                    apply_arc_jitter=(v6_mode and not args.no_jitter),
                )
                opp_arch_idx = (b_idx + 1) % 4
                opp_base = arch_loadouts[(b_idx + 1) % len(arch_loadouts)]
                p2_h = float(np.clip(opp_base.height_m + (rng.uniform(-0.03, 0.03) if (v6_mode and not args.no_jitter) else 0.0), 1.62, 1.98))
                # v8.1 Height-asymmetric curriculum: oversample tall (1.89-1.96m) opponents for compact fencers (<1.79m)
                if v6_mode and p1_lo.height_m < 1.79 and f_delta in (-1, 1):
                    p2_h = max(p2_h, float(rng.uniform(1.89, 1.96)))
                p2_arc = float(np.clip(opp_base.rest_arc_cm + (rng.uniform(-0.15, 0.15) if (v6_mode and not args.no_jitter and weapon != Weapon.SABRE) else 0.0), 0.0, 1.0))
                p2_stats = opp_base.stats
                p2_firm = opp_base.firmness
                p2_fg = opp_base.french_grip
                # v11.1 Randomized / skewed opponent builds (~16.7% of buckets) to teach exploiting sub-optimal builds!
                if getattr(args, "rand_builds", False) and (b_idx % 6 == 0):
                    p2_h = float(rng.uniform(1.58, 2.04))
                    skew_presets = (
                        (10, 10, 16, 16, 4, 4),   # Glass-cannon sprinter (gasses out fast)
                        (16, 6, 4, 6, 14, 14),    # Slow heavy tank (low footwork speed)
                        (4, 16, 12, 12, 8, 8),    # Low-torque whip-only (loses blade binds)
                        (14, 14, 10, 10, 6, 6),   # Aggressive blade-heavy low-stamina
                    )
                    if rng.random() < 0.70:
                        raw_s = skew_presets[int(rng.integers(0, len(skew_presets)))]
                    else:
                        w_dir = rng.dirichlet(np.ones(6)) * 36.0 + 4.0
                        raw_s = tuple(int(round(x)) for x in w_dir)
                    p2_stats = FencerStats.from_60pt(*raw_s)
                    p2_firm = list(BladeFirmness)[int(rng.integers(0, 4))]
                    if weapon == Weapon.EPEE:
                        p2_fg = bool(rng.random() < 0.35)
                # v11.4: Ensure tall (1.93m) reach on buckets containing Point-in-Line / Distance-Bind drill slots
                if getattr(args, "v11_4", False) and (b_idx % 10 in (8, 9)):
                    p2_h = float(rng.uniform(1.91, 1.96))
                p2_lo = Loadout(
                    weapon=weapon,
                    left_handed=opp_lh,
                    french_grip=p2_fg,
                    firmness=p2_firm,
                    rest_arc_cm=p2_arc,
                    stats=p2_stats,
                    height_m=p2_h,
                )
                b_score_limit = 5 if (getattr(args, "v9", False) and (b_idx % 3 == 0)) else 15
                env = _make_sim_env(
                    num_envs=envs_per_bucket,
                    p1_loadout=p1_lo,
                    p2_loadout=p2_lo,
                    seed=args.seed + b_idx * 97,
                    score_limit=b_score_limit,
                    bout_duration_secs=180.0,
                    auto_reset=True,
                    record_replays=False,
                    blade_segments=args.blade_segments,
                    persistent_stamina=bool(getattr(args, "v9", False)),
                    fleche_enabled=not bool(getattr(args, "no_fleche", False)),
                    en_garde_v2_enabled=bool(getattr(args, "en_garde_v2", False)),
                    offhand_v2_enabled=bool(getattr(args, "offhand_v2", False)),
                )
                hi = offset + envs_per_bucket
                buckets.append((offset, hi, env))
                slot_sid[offset:hi] = sk.local_id
                slot_same_handed[offset:hi] = not opp_lh
                slot_lo[offset:hi] = sk.dist_lo
                slot_hi[offset:hi] = sk.dist_hi
                slot_max_dec[offset:hi] = max(8, int(round(sk.max_decisions * DECISION_EVERY / dec_every)))
                slot_loadout_feats[offset:hi] = encode_loadout_features(p1_lo, same_handed=(not opp_lh))
                for k in range(envs_per_bucket):
                    slot_i = offset + k
                    if args.league:
                        r = slot_i % 20
                        if getattr(args, "sniper_opp", False):
                            if r < 8:  # 40% PFSP self-play league
                                slot_opp_mode[slot_i] = 1
                            elif r < 10:  # 10% stochastic self-play (T=0.6)
                                slot_opp_mode[slot_i] = 5
                            elif r < 12:  # 10% LIVE v5.2
                                slot_opp_mode[slot_i] = 3
                                adv_bots_by_slot[slot_i] = (v52_classes if v6_mode else v45_classes)[opp_arch_idx](left_handed=opp_lh)
                            elif r < 13:  # 5% LIVE v4.5
                                slot_opp_mode[slot_i] = 6
                                adv_bots_by_slot[slot_i] = (v45_classes if v6_mode else v44_classes)[opp_arch_idx](left_handed=opp_lh)
                            elif r < 15:  # 10% LIVE v8/v7.1 prior-gen champion anchor
                                slot_opp_mode[slot_i] = 4
                                adv_bots_by_slot[slot_i] = (v8_anchor_classes if v6_mode else v33_classes)[opp_arch_idx](left_handed=opp_lh)
                            elif r < 17:  # 10% targeted stress drills
                                slot_opp_mode[slot_i] = 0
                            else:  # 15% Tall Patient Line-Sniper (v11.2 human-hardening)
                                slot_opp_mode[slot_i] = 7
                        elif r < 9:  # 45% PFSP self-play league
                            slot_opp_mode[slot_i] = 1
                        elif getattr(args, "v13_3", False) and r == 10:  # 5% Tall Opposition-Flèche / Straight-4 Rush (v13.3)
                            slot_opp_mode[slot_i] = 10
                        elif getattr(args, "v13_2", False) and r == 11:  # 5% Tempo-Snap Multi-Line PiL Sniper (v13.2)
                            slot_opp_mode[slot_i] = 9
                        elif r < 12:  # 15% (10% in v13.2, 5% in v13.3) stochastic self-play (T=0.6)
                            slot_opp_mode[slot_i] = 5
                        elif getattr(args, "v12", False) and r < 14:  # 10% LIVE v11.4 Cross-Weapon Adapted Visitors (Weapon A, all 9 Olympians)
                            slot_opp_mode[slot_i] = 3
                            adv_bots_by_slot[slot_i] = _make_v12_visitor(v12_other_a_classes[(slot_i // 2) % len(v12_other_a_classes)], weapon, opp_lh)
                        elif getattr(args, "v12", False) and r < 16:  # 10% LIVE v11.4 Visitors (Weapon B for Epee/Sabre; Native v11.4 anchor for Foil to avoid Sabre cut off-target noise)
                            slot_opp_mode[slot_i] = 6
                            _pool_b = v12_native_classes if weapon == Weapon.FOIL else v12_other_b_classes
                            adv_bots_by_slot[slot_i] = _make_v12_visitor(_pool_b[(slot_i // 2) % len(_pool_b)], weapon, opp_lh)
                        elif getattr(args, "v12", False) and r < 17:  # 5% LIVE v11.4 Native Champion Anchor (all 9 native bots)
                            slot_opp_mode[slot_i] = 4
                            adv_bots_by_slot[slot_i] = _make_v12_visitor(v12_native_classes[slot_i % len(v12_native_classes)], weapon, opp_lh)
                        elif r < 14:  # 10% LIVE v5.2 (v6) or v4.5 (v5)
                            slot_opp_mode[slot_i] = 3
                            adv_bots_by_slot[slot_i] = (v52_classes if v6_mode else v45_classes)[opp_arch_idx](left_handed=opp_lh)
                        elif r < 15:  # 5% LIVE v4.5 (v6) or v4.4 (v5)
                            slot_opp_mode[slot_i] = 6
                            adv_bots_by_slot[slot_i] = (v45_classes if v6_mode else v44_classes)[opp_arch_idx](left_handed=opp_lh)
                        elif r < 17:  # 10% LIVE v8/v7.1 prior-gen champion anchor (v6) or v3.3 (v5)
                            slot_opp_mode[slot_i] = 4
                            adv_bots_by_slot[slot_i] = (v8_anchor_classes if v6_mode else v33_classes)[opp_arch_idx](left_handed=opp_lh)
                        elif getattr(args, "v11_4", False) and r == 17:  # 5% Tall Point-in-Line Open-Line Sniper (inside stress-drill bucket, 0% PFSP stolen)
                            slot_opp_mode[slot_i] = 7
                        elif getattr(args, "v11_4", False) and r == 18:  # 5% Tall Distance-Bind Lockout (inside stress-drill bucket, 0% PFSP stolen)
                            slot_opp_mode[slot_i] = 8
                        elif getattr(args, "v13_3", False) and r == 19:  # 2.5% Tempo-Snap PiL + 2.5% Idle Target (v13.3)
                            slot_opp_mode[slot_i] = 11 if ((slot_i // 20) % 2 == 1) else 9
                        elif getattr(args, "v13_2", False) and r == 19:  # 5% Tempo-Snap Multi-Line PiL Sniper (v13.2, total 10% Tempo-Snap + 5% Static + 5% Bind)
                            slot_opp_mode[slot_i] = 9
                        else:  # 5% (v11.4) or 15% targeted stress drills
                            slot_opp_mode[slot_i] = 0
                    elif args.adversarial:
                        r = slot_i % 20
                        if r < 7:  # 35% LIVE v4.5 bots
                            slot_opp_mode[slot_i] = 3
                            adv_bots_by_slot[slot_i] = v45_classes[opp_arch_idx](left_handed=opp_lh)
                        elif r < 12:  # 25% LIVE v3.3 bots
                            slot_opp_mode[slot_i] = 4
                            adv_bots_by_slot[slot_i] = v33_classes[opp_arch_idx](left_handed=opp_lh)
                        elif r < 16:  # 20% self-play snapshot
                            slot_opp_mode[slot_i] = 1
                        else:  # 20% vectorized drills (incl. force_attack defensive drills)
                            slot_opp_mode[slot_i] = 0
                    else:
                        r = slot_i % 10
                        slot_opp_mode[slot_i] = 0 if r < 5 else (1 if r < 8 else 2)
                offset = hi
                b_idx += 1

    adv_pool = (
        AdversarialBotPool(
            adv_bots_by_slot,
            seed=args.seed + 777,
            visual_delay_ticks=getattr(args, "visual_delay", 0) * 4,
            tactile_delay_ticks=getattr(args, "tactile_delay", 0) * 4,
            perspective_2d=bool(getattr(args, "perspective_2d", False)),
        )
        if args.adversarial
        else None
    )

    num_skills = len(skills)
    tac_obs_dim = AUG_OBS_DIM + num_skills + 4 + 10 + 6
    if is_tx:
        policy: TacticalOptionGRU | TacticalOptionTransformer = TacticalOptionTransformer(
            tac_obs_dim,
            num_skills=num_skills,
            num_options=NUM_OPTIONS,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            seq_len=args.seq_len,
            asymmetric_critic=bool(getattr(args, "asymmetric_critic", False)),
        )
    else:
        policy = TacticalOptionGRU(tac_obs_dim, num_skills=num_skills, num_options=NUM_OPTIONS, hidden_dim=256)
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.lr, eps=1e-5)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    start_upd = 0
    best_val_score: tuple[float, float] = (-1.0, -999.0)
    if args.resume:
        ckpt_p = out_dir / "latest.pt"
        if not ckpt_p.exists():
            raise FileNotFoundError(f"--resume requested but missing {ckpt_p}")
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        exp = load_state_dict_expand_obs(policy, ck["policy"])
        if "optimizer" in ck and not exp:
            optimizer.load_state_dict(ck["optimizer"])
            for st in optimizer.state.values():
                for k, v in st.items():
                    if isinstance(v, torch.Tensor):
                        st[k] = v.to(train_dev)
        start_upd = int(ck.get("update", 0))
        if "best_val_score" in ck:
            best_val_score = tuple(ck["best_val_score"])
        tag = " [expanded obs_dim, fresh Adam]" if exp else ""
        print(f"Resumed tactics_v5_{weapon.value} from {ckpt_p} (upd={start_upd}){tag}")
    elif args.resume_from:
        ckpt_p = Path(args.resume_from)
        if not ckpt_p.exists():
            raise FileNotFoundError(f"--resume-from requested but missing {ckpt_p}")
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        for pk, pv in policy.state_dict().items():
            if (pk.startswith("head_pred.") or pk.startswith("critic_net.")) and pk not in ck["policy"]:
                ck["policy"][pk] = pv
        first_w = ck["policy"].get("in_proj.1.weight", ck["policy"].get("encoder.1.weight"))
        old_in = int(first_w.shape[1]) if first_w is not None else tac_obs_dim
        old_n_sk = num_skills - (tac_obs_dim - old_in)
        if old_in < tac_obs_dim and old_n_sk >= 8:
            exp = load_state_dict_expand_skills(policy, ck["policy"], insert_at=AUG_OBS_DIM + old_n_sk)
            tag = f" [expanded skills {old_n_sk}->{num_skills}]" if exp else ""
        else:
            exp = load_state_dict_expand_obs(policy, ck["policy"])
            tag = " [expanded obs_dim]" if exp else ""
        start_upd = 0
        print(f"Warm-started tactics_v5_{weapon.value} from {ckpt_p} (prior upd={ck.get('update', '?')}) -> {out_dir}{tag}")

    snapshots: deque[TacticalOptionGRU] = deque(maxlen=6)
    snapshots.append(copy.deepcopy(policy).cpu().eval())

    micro_root = Path(args.micro_skills_dir)
    exec_p1 = BatchedMicroExecutor(N, weapon_idx, micro_root=micro_root, is_v6=v6_mode)
    exec_p2 = BatchedMicroExecutor(N, weapon_idx, micro_root=micro_root, is_v6=v6_mode)
    if args.adversarial:
        exec_p2.kind[(slot_opp_mode == 3) | (slot_opp_mode == 4) | (slot_opp_mode == 6)] = -1

    obs_p1 = np.zeros((N, OBS_DIM), dtype=np.float32)
    obs_p2 = np.zeros((N, OBS_DIM), dtype=np.float32)
    prev_p1 = np.zeros((N, OBS_DIM), dtype=np.float32)
    prev_p2 = np.zeros((N, OBS_DIM), dtype=np.float32)
    use_persp = bool(getattr(args, "perspective_2d", False))
    use_asym = bool(is_tx and getattr(args, "asymmetric_critic", False))
    perc_p1 = BatchPerceptionDelayBuffer(N, OBS_DIM, getattr(args, "visual_delay", 0), getattr(args, "tactile_delay", 0), perspective_2d=use_persp, seed=args.seed + 101)
    perc_p2 = BatchPerceptionDelayBuffer(N, OBS_DIM, getattr(args, "visual_delay", 0), getattr(args, "tactile_delay", 0), perspective_2d=use_persp, seed=args.seed + 202)

    for lo, hi, env in buckets:
        o = env.reset()
        obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
    dists = rng.uniform(slot_lo, slot_hi).astype(np.float32)
    for lo, hi, env in buckets:
        o = env.reset_slots(list(range(hi - lo)), dists[lo:hi].tolist())
        obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
    prev_p1[:] = obs_p1
    prev_p2[:] = obs_p2
    p1_perc = perc_p1.reset_all(obs_p1)
    p2_perc = perc_p2.reset_all(obs_p2)
    p1_prev_perc = p1_perc.copy()
    p2_prev_perc = p2_perc.copy()

    h_p1 = policy.init_cache(N, device="cpu") if is_tx else torch.zeros(1, N, policy.hidden_dim)
    h_p2_sp = policy.init_cache(N, device="cpu") if is_tx else torch.zeros(1, N, policy.hidden_dim)
    bout_id_p1 = np.zeros(N, dtype=np.int64)
    cur_opt_p1 = np.zeros(N, dtype=np.int64)
    cur_opt_p2 = np.zeros(N, dtype=np.int64)
    dec_count = np.zeros(N, dtype=np.int64)
    ep_sub_step = np.zeros(N, dtype=np.int64)
    ep_tip_jerk_ema = np.zeros(N, dtype=np.float32)
    ep_prev_contact = np.zeros(N, dtype=bool)
    ep_contact_events = np.zeros(N, dtype=np.int32)
    ep_last_clean_contact = np.full(N, -999, dtype=np.int64)
    recent_fleche_decs = np.zeros(N, dtype=np.int64)
    consec_simul = np.zeros(N, dtype=np.int32)
    prev_dist_tac = (obs_p1[:, 0] * 7.0).copy()
    p2_sp_sid = np.array([(int(s) + 2) % num_skills for s in slot_sid], dtype=np.int64)

    # Diagnostic rolling stats per tactical skill + adversarial opponent splits
    sk_sr = [deque(maxlen=200) for _ in range(num_skills)]
    sk_to = [deque(maxlen=200) for _ in range(num_skills)]
    sk_hit = [deque(maxlen=200) for _ in range(num_skills)]
    sk_opt_counts = np.zeros((num_skills, NUM_OPTIONS), dtype=np.int64)
    adv_sr_v45: deque[float] = deque(maxlen=400)
    adv_sr_v44: deque[float] = deque(maxlen=400)
    adv_sr_v33: deque[float] = deque(maxlen=400)
    adv_sr_sp: deque[float] = deque(maxlen=400)
    style_log: deque[float] = deque(maxlen=400)
    is_offensive_slot = np.array([not skills[int(s)].is_defensive for s in slot_sid], dtype=bool)
    pfsp = PFSPTracker(num_skills=num_skills) if args.league else None
    style_tracker = StyleBonusTracker(N, weapon_idx, slot_sid, skills) if args.league else None
    if args.league:
        for i in range(N):
            if slot_opp_mode[i] in (1, 5):
                p2_sp_sid[i] = pfsp.sample_opp_sid(int(slot_sid[i]), bool(slot_same_handed[i]), rng)
    # Identify MarchPause option index on Sabre skill 0 (OffTheLineBot) to discourage 4m box stalling
    oh_pause_opt = -1
    if weapon_idx == 2:
        for j, opt in enumerate(skills[0].options):
            if opt.label == "MarchPause":
                oh_pause_opt = j
                break

    def _sample_spawn_dists() -> np.ndarray:
        d = rng.uniform(slot_lo, slot_hi).astype(np.float32)
        if args.adversarial:
            if weapon_idx == 2:
                # Sabre matches start at 4.0m where v4.5 fires V45BoxLaunch at 3.72m:
                # train 50% of offensive & 35% of defensive episodes from true 3.70-4.00m box starts!
                box_p = np.where(is_offensive_slot, 0.50, 0.35)
                open_mask = rng.random(N) < box_p
                if np.any(open_mask):
                    d[open_mask] = rng.uniform(3.70, 4.00, size=int(open_mask.sum())).astype(np.float32)
            else:
                # Foil & Epee: 40% of offensive episodes start from true opening approach (3.00-3.85m)
                open_mask = is_offensive_slot & (rng.random(N) < 0.40)
                if np.any(open_mask):
                    d[open_mask] = rng.uniform(3.00, 3.85, size=int(open_mask.sum())).astype(np.float32)
            if args.league:
                # Stress drill (Mode 0) weapon-specific close-pocket Foil spawns (25% of Foil Mode 0)
                if weapon_idx == 1:
                    cp = (slot_opp_mode == 0) & (rng.random(N) < 0.25)
                    if np.any(cp):
                        d[cp] = rng.uniform(1.22, 1.58, size=int(cp.sum())).astype(np.float32)
        return d

    T = args.rollout_steps
    t0 = time.time()
    mode_tag = "v5.2 LEAGUE+STYLE" if args.league else ("v5.1 ADVERSARIAL" if args.adversarial else "v5 Tactical RL")
    arch_tag = f"TX-{args.n_layers}L(d={args.d_model},L={args.seq_len})" if is_tx else "GRU(256)"
    hz_str = f"{15.0 / dec_every:.1f}Hz" + (" +30Hz-adv" if use_30hz_adv else "")
    print(f"{mode_tag} [{weapon.value.upper()} {arch_tag}] | {hz_str} | envs={N} (48 buckets x {envs_per_bucket}) | T={T} updates={start_upd+1}..{args.updates} | lr={args.lr} ent={args.ent_coef} | jitter={not args.no_jitter} | train={train_dev}")

    for upd in range(start_upd + 1, args.updates + 1):
        if args.league:
            prog = min(1.0, float(upd) / max(1.0, float(args.updates)))
            cur_lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + float(np.cos(np.pi * prog)))
            for pg_opt in optimizer.param_groups:
                pg_opt["lr"] = cur_lr
        policy.to(rollout_dev).eval()
        cur_snap = snapshots[int(rng.integers(0, len(snapshots)))]

        buf_x = np.zeros((T, N, tac_obs_dim), dtype=np.float32)
        buf_pred_tgt = np.zeros((T, N, 5), dtype=np.float32)
        buf_h0 = np.zeros((T, N, 1 if is_tx else policy.hidden_dim), dtype=np.float32)
        buf_bout_id = np.zeros((T, N), dtype=np.int64)
        buf_opt = np.zeros((T, N), dtype=np.int64)
        buf_lp = np.zeros((T, N), dtype=np.float32)
        buf_rew = np.zeros((T, N), dtype=np.float32)
        buf_val = np.zeros((T, N), dtype=np.float32)
        buf_priv = np.zeros((T, N, tac_obs_dim), dtype=np.float32) if use_asym else None
        buf_done = np.zeros((T, N), dtype=bool)
        buf_sid = np.broadcast_to(slot_sid[None, :], (T, N)).copy()
        if is_tx:
            # Start each T-step rollout with fresh KV-cache so act_step and parallel evaluate_seq match exactly
            h_p1 = policy.init_cache(N, device="cpu")
            bout_id_p1[:] = 0

        for t in range(T):
            x1 = build_tactical_input(p1_perc, p1_prev_perc, slot_sid, slot_loadout_feats, cur_opt_p1, exec_p1.sub_ticks, num_skills=num_skills)
            buf_x[t] = x1
            x1_priv_t = None
            if use_asym and buf_priv is not None:
                x1_priv = build_tactical_input(obs_p1, prev_p1, slot_sid, slot_loadout_feats, cur_opt_p1, exec_p1.sub_ticks, num_skills=num_skills)
                buf_priv[t] = x1_priv
                x1_priv_t = torch.from_numpy(x1_priv)
            buf_pred_tgt[t] = obs_p1[:, [0, 1, 39, 40, 41]]
            if is_tx:
                buf_bout_id[t] = bout_id_p1
            else:
                buf_h0[t] = h_p1[0].numpy()

            if use_asym:
                opt1_t, lp1_t, val1_t, h_p1 = policy.act_step(
                    torch.from_numpy(x1), h_p1, torch.from_numpy(slot_sid), deterministic=False, x_priv=x1_priv_t
                )
            else:
                opt1_t, lp1_t, val1_t, h_p1 = policy.act_step(
                    torch.from_numpy(x1), h_p1, torch.from_numpy(slot_sid), deterministic=False
                )
            opt1_np = opt1_t.numpy()
            prev_opt_p1 = cur_opt_p1.copy()
            buf_opt[t] = opt1_np
            buf_lp[t] = lp1_t.numpy()
            buf_val[t] = val1_t.numpy()
            cur_opt_p1[:] = opt1_np

            for i in range(N):
                sk_opt_counts[slot_sid[i], opt1_np[i]] += 1
            if style_tracker is not None:
                style_tracker.record_decision(obs_p1, slot_sid, opt1_np)
            exec_p1.assign_options(np.arange(N), [skills[slot_sid[i]].options[opt1_np[i]] for i in range(N)], same_handed=slot_same_handed)

            # P2 tactical selection: PFSP self-play (mode 1) + stochastic self-play T=0.6 (mode 5) + vectorized drills
            m_sp_all = (slot_opp_mode == 1) | (slot_opp_mode == 5)
            if np.any(m_sp_all):
                sp_idxs = np.flatnonzero(m_sp_all)
                x2 = build_tactical_input(p2_perc[sp_idxs], p2_prev_perc[sp_idxs], p2_sp_sid[sp_idxs], slot_loadout_feats[sp_idxs], cur_opt_p2[sp_idxs], exec_p2.sub_ticks[sp_idxs], num_skills=num_skills)
                with torch.no_grad():
                    if is_tx:
                        kv2_sub = h_p2_sp[0][:, sp_idxs, :, :]
                        m2_sub = h_p2_sp[1][sp_idxs, :]
                        logits2, _, kv2_next, m2_next = cur_snap.step_logits(torch.from_numpy(x2), kv2_sub, m2_sub)
                        h_p2_sp[0][:, sp_idxs, :, :] = kv2_next
                        h_p2_sp[1][sp_idxs, :] = m2_next
                    else:
                        emb2 = cur_snap.encoder(torch.from_numpy(x2)).unsqueeze(0)
                        out2, h_sp_next = cur_snap.gru(emb2, h_p2_sp[:, sp_idxs, :])
                        logits2 = cur_snap.head_opt(out2.squeeze(0))
                        h_p2_sp[:, sp_idxs, :] = h_sp_next
                opt2_np = logits2.argmax(dim=-1).numpy()
                # Mode 5: high-variance stochastic self-play (T=0.60)
                m_stoch = slot_opp_mode[sp_idxs] == 5
                if np.any(m_stoch):
                    st_pos = np.flatnonzero(m_stoch)
                    opt2_np[st_pos] = Categorical(logits=logits2[st_pos] / 0.60).sample().numpy()
                cur_opt_p2[sp_idxs] = opt2_np
                exec_p2.assign_options(sp_idxs, [skills[p2_sp_sid[idx]].options[opt2_np[k]] for k, idx in enumerate(sp_idxs)], same_handed=slot_same_handed)

            m_vec_opp = (slot_opp_mode == 0) | (slot_opp_mode == 2)
            if np.any(m_vec_opp):
                b_idxs = np.flatnonzero(m_vec_opp)
                if args.league:
                    # 15% Targeted Stress Drills: 40% sudden ambush, 35% wall/march pressure, 25% weapon cheese
                    slot_is_def = np.array(
                        [(skills[slot_sid[idx]].is_defensive or (rng.random() < 0.40)) and dec_count[idx] < 2 for idx in b_idxs],
                        dtype=bool,
                    )
                    b_opts = _fast_v45_opponent_options(
                        obs_p2[b_idxs], slot_same_handed[b_idxs], weapon_idx, np.zeros(len(b_idxs), dtype=bool), rng, force_attack=slot_is_def
                    )
                    for k, idx in enumerate(b_idxs):
                        if not slot_is_def[k] and rng.random() < 0.25:
                            sh_v = 1.0 if slot_same_handed[idx] else -1.0
                            if weapon_idx == 2:  # Sabre: PointInLine + BoxLaunch cheese
                                b_opts[k] = OptionSpec("B", 7, (0.85, 0.05)) if rng.random() < 0.5 else OptionSpec("A", 2, (0.95, 0.0))
                            elif weapon_idx == 1:  # Foil: AbsenceOfBlade bait
                                b_opts[k] = OptionSpec("B", 2, (sh_v, 0.65))
                            else:  # Epee: HandPick + FootLunge stress
                                b_opts[k] = OptionSpec("C", 8, (0.0, 0.10)) if rng.random() < 0.5 else OptionSpec("ATOM", ATOM_LUNGE_FOOT)
                else:
                    slot_is_def = np.array([skills[slot_sid[idx]].is_defensive and dec_count[idx] < 2 for idx in b_idxs], dtype=bool)
                    b_opts = _fast_v45_opponent_options(
                        obs_p2[b_idxs], slot_same_handed[b_idxs], weapon_idx, slot_opp_mode[b_idxs] == 2, rng, force_attack=slot_is_def
                    )
                exec_p2.assign_options(b_idxs, b_opts, same_handed=slot_same_handed)

            m_sniper_opp = slot_opp_mode == 7
            if np.any(m_sniper_opp):
                sn_idxs = np.flatnonzero(m_sniper_opp)
                exec_p2.assign_options(
                    sn_idxs,
                    [OptionSpec("ATOM", ATOM_PATIENT_LINE_SNIPER, (), "PatientLineSniper") for _ in range(len(sn_idxs))],
                    same_handed=slot_same_handed,
                )
            m_bind_opp = slot_opp_mode == 8
            if np.any(m_bind_opp):
                bd_idxs = np.flatnonzero(m_bind_opp)
                exec_p2.assign_options(
                    bd_idxs,
                    [OptionSpec("ATOM", ATOM_DISTANCE_BIND_LOCK, (), "DistanceBindLock") for _ in range(len(bd_idxs))],
                    same_handed=slot_same_handed,
                )
            m_snap_pil_opp = slot_opp_mode == 9
            if np.any(m_snap_pil_opp):
                sp_idxs = np.flatnonzero(m_snap_pil_opp)
                exec_p2.assign_options(
                    sp_idxs,
                    [OptionSpec("ATOM", ATOM_TEMPO_SNAP_PIL, (), "TempoSnapPiL") for _ in range(len(sp_idxs))],
                    same_handed=slot_same_handed,
                )
            m_fleche_opp = slot_opp_mode == 10
            if np.any(m_fleche_opp):
                fl_idxs = np.flatnonzero(m_fleche_opp)
                _m10_opt = OptionSpec("ATOM", ATOM_AIP_SNIPER, (), "AiPSniper") if getattr(args, "v14_2", False) else OptionSpec("ATOM", ATOM_OPP_FLECHE_RUSH, (), "OppFlecheRush")
                exec_p2.assign_options(
                    fl_idxs,
                    [_m10_opt for _ in range(len(fl_idxs))],
                    same_handed=slot_same_handed,
                )
            m_idle_opp = slot_opp_mode == 11
            if np.any(m_idle_opp):
                id_idxs = np.flatnonzero(m_idle_opp)
                exec_p2.assign_options(
                    id_idxs,
                    [OptionSpec("ATOM", ATOM_IDLE_TARGET, (), "IdleTarget") for _ in range(len(id_idxs))],
                    same_handed=slot_same_handed,
                )

            # Execute DECISION_EVERY (3) 15-Hz sub-steps (= 12 physics ticks = 0.20 s)
            step_rew = np.zeros(N, dtype=np.float32)
            if getattr(args, "v14_2", False):
                # Subtle phrase-commitment hysteresis: discourage mid-phrase option chatter when calm & outside measure
                _bg = np.linalg.norm(obs_p1[:, 21:24] - obs_p1[:, 36:39], axis=-1)
                _opp_fw_now = np.round(obs_p1[:, 10] * 7.0).astype(np.int64)
                _calm_sw = (dec_count > 0) & (opt1_np != prev_opt_p1) & ((obs_p1[:, 0] * 7.0) > 2.20) & (_bg > 0.16) & (_opp_fw_now != 3) & (_opp_fw_now != 4) & (obs_p1[:, 49] < 0.15)
                step_rew -= np.where(_calm_sw, 0.005, 0.0)
            ep_done = np.zeros(N, dtype=bool)
            ep_scored = np.zeros(N, dtype=bool)
            ep_hit = np.zeros(N, dtype=bool)
            ep_double = np.zeros(N, dtype=bool)
            ep_offtarget = np.zeros(N, dtype=bool)

            for _sub in range(dec_every):
                a1 = exec_p1.step_15hz(p1_perc, p1_prev_perc, slot_same_handed)
                a2 = exec_p2.step_15hz(p2_perc, p2_prev_perc, slot_same_handed)
                prev_p1[:] = obs_p1
                prev_p2[:] = obs_p2
                p1_prev_perc[:] = p1_perc
                p2_prev_perc[:] = p2_perc
                r1_raw = np.zeros(N, dtype=np.float32)
                r2_raw = np.zeros(N, dtype=np.float32)
                sd_raw = np.zeros(N, dtype=bool)
                if use_30hz_adv and adv_pool is not None:
                    # 2 x 2-tick steps = 30 Hz obs refresh for live Sabre v4.5/v4.4/v3.3 bots!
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
                    if adv_pool is not None:
                        adv_pool.step_15hz(obs_p2, a2)
                    for lo, hi, env in buckets:
                        pair = np.ascontiguousarray(np.stack([a1[lo:hi], a2[lo:hi]], axis=1), dtype=np.float32)
                        o, r, d = env.step_n(pair, 4)
                        obs_p1[lo:hi], obs_p2[lo:hi] = o[:, 0, :], o[:, 1, :]
                        r1_raw[lo:hi], r2_raw[lo:hi] = r[:, 0], r[:, 1]
                        sd_raw[lo:hi] = d

                alive = ~ep_done
                p1_perc = perc_p1.push_and_get(obs_p1)
                p2_perc = perc_p2.push_and_get(obs_p2)
                sc = alive & (r1_raw > 0.5) & (r2_raw <= 0.5)
                ht = alive & (r2_raw > 0.5) & (r1_raw <= 0.5)
                dbl = alive & (r1_raw > 0.5) & (r2_raw > 0.5)
                oft = alive & is_foil & sd_raw & (~sc) & (~ht) & (~dbl)

                ep_scored |= sc
                ep_hit |= ht
                ep_double |= dbl
                ep_offtarget |= oft
                ep_done |= (sc | ht | dbl | sd_raw)
                if getattr(args, "v14_2", False):
                    ep_sub_step += alive.astype(np.int64)
                    _tv_now = obs_p1[:, 55:58] * 15.0
                    _tv_prev = prev_p1[:, 55:58] * 15.0
                    _jerk = np.linalg.norm(_tv_now - _tv_prev, axis=-1)
                    ep_tip_jerk_ema = np.where(alive, 0.75 * ep_tip_jerk_ema + 0.25 * _jerk, ep_tip_jerk_ema)
                    _in_c = alive & (obs_p1[:, 45] > 0.5)
                    _c_rise = _in_c & (~ep_prev_contact)
                    ep_contact_events += _c_rise.astype(np.int32)
                    ep_last_clean_contact = np.where(_c_rise & (obs_p1[:, 49] < 0.25), ep_sub_step, ep_last_clean_contact)
                    ep_prev_contact = np.where(alive, _in_c, ep_prev_contact)

                # Mild hygiene penalties (never farmable)
                step_rew -= np.where(alive & (obs_p1[:, 53] < 0.20), 0.005, 0.0)
                step_rew -= np.where(alive & ((7.0 + obs_p1[:, 2] * 7.0) < 0.80), 0.012, 0.0)
                step_rew -= np.where(alive & (obs_p1[:, 44] > 0.50), 0.03, 0.0)  # corps-a-corps
                if getattr(args, "v12_3", False) and (weapon != Weapon.SABRE):
                    in_fleche_now = alive & (np.round(obs_p1[:, 5] * 7.0).astype(np.int64) == 5)
                    recent_fleche_decs = np.where(in_fleche_now, 5, recent_fleche_decs)
                    step_rew -= np.where(in_fleche_now & (obs_p1[:, 49] > 0.25), 0.05, 0.0)

            dec_count += 1
            timeout = (~ep_done) & (dec_count >= slot_max_dec)
            dones = ep_done | timeout

            # Clean outcome rewards (+ v5.2 archetype style bonus strictly gated on ep_scored)
            spd_frac = np.clip(1.0 - dec_count.astype(np.float32) / np.maximum(slot_max_dec.astype(np.float32), 1.0), 0.0, 1.0)
            if getattr(args, "v11_3", False) and is_epee:
                step_rew += np.where(ep_scored, 1.0, 0.0)
            else:
                step_rew += np.where(ep_scored, 1.0 + 0.20 * spd_frac, 0.0)
            if getattr(args, "v14_2", False) and np.any(ep_scored):
                # Touch-gated single-light bonuses (100% unfarmable):
                # (1) Smooth blade-path finish (+0.08 max for low-jerk tip trajectory over last ~0.5s)
                _smooth_q = np.clip(1.0 - ep_tip_jerk_ema / 6.0, 0.0, 1.0)
                step_rew += np.where(ep_scored, 0.08 * _smooth_q, 0.0)
                # (2) Tight, fast single-contact parry-riposte (+0.12 for 1 clean contact + riposte <= 0.80s)
                _dt_parry = ep_sub_step - ep_last_clean_contact
                _tight_pr = ep_scored & (ep_contact_events == 1) & (_dt_parry > 0) & (_dt_parry <= 12)
                step_rew += np.where(_tight_pr, 0.12, 0.0)
            if style_tracker is not None and np.any(ep_scored):
                sb = style_tracker.compute_bonus(ep_scored, obs_p1, prev_p1, slot_sid, cur_opt_p1, dec_count) * float(args.style_coef)
                if getattr(args, "v9", False):
                    # v9 touch-gated stamina bonuses: punish gassed opponent (+0.05) & fatigued efficiency (+0.05)
                    my_st = obs_p1[:, 53]
                    opp_st = obs_p2[:, 53]
                    punish_tired = ep_scored & (opp_st < 0.35) & ((my_st - opp_st) >= 0.15)
                    fatigued_eff = ep_scored & (my_st < 0.35)
                    sb = sb + np.where(punish_tired, 0.05, 0.0) + np.where(fatigued_eff, 0.05, 0.0)
                step_rew += sb
                for si in np.flatnonzero(ep_scored):
                    style_log.append(float(sb[si]))
            if args.league and oh_pause_opt >= 0:
                # Discourage OffTheLineBot stalling in MarchPause at 4m box start (>3.2m)
                oh_stall = (~ep_done) & (slot_sid == 0) & (cur_opt_p1 == oh_pause_opt) & ((obs_p1[:, 0] * 7.0) > 3.20)
                step_rew -= np.where(oh_stall, 0.015, 0.0)
            step_rew -= np.where(ep_hit, 0.85, 0.0)
            if getattr(args, "v12_3", False) and (weapon != Weapon.SABRE):
                step_rew -= np.where(ep_hit & (~ep_double) & (recent_fleche_decs > 0), 0.25, 0.0)
                recent_fleche_decs = np.where(dones, 0, np.maximum(recent_fleche_decs - 1, 0))
            if (getattr(args, "v11_3", False) and is_epee) or getattr(args, "v11_4", False):
                if np.any(ep_hit):
                    if style_tracker is not None:
                        from rl_skills.tactics_v5_2_league import CAT_BEAT, CAT_BIND, CAT_FREEZE, CAT_PARRY, CAT_PULL
                        was_def_opt = (style_tracker.opt_cat[slot_sid, cur_opt_p1] & (CAT_PARRY | CAT_BIND)) != 0
                        was_pil_clear = (style_tracker.opt_cat[slot_sid, cur_opt_p1] & (CAT_BEAT | CAT_BIND | CAT_PARRY | CAT_PULL | CAT_FREEZE)) != 0
                    else:
                        was_def_opt = np.zeros(N, dtype=bool)
                        was_pil_clear = np.zeros(N, dtype=bool)
                    blade_gap_prev = np.linalg.norm(prev_p1[:, 21:24] - prev_p1[:, 36:39], axis=-1)
                    no_blade_act = (prev_p1[:, 49] < 0.03) & (prev_p1[:, 50] < 0.03) & (blade_gap_prev > 0.20)
                    pen_mask = np.zeros(N, dtype=bool)
                    if getattr(args, "v11_3", False) and is_epee:
                        adv_or_ext = (prev_p1[:, 3] > 0.05) | (prev_p1[:, 7] > 0.55)
                        pen_mask |= ep_hit & (~ep_double) & (~was_def_opt) & no_blade_act & (blade_gap_prev > 0.24) & adv_or_ext
                    if getattr(args, "v11_4", False):
                        # v11.4 / v13.2 RoW-safe Point-in-Line walk-in penalty (-0.25): strictly gated on ep_hit (lost touch!),
                        # so RoW attacks that win with priority are NEVER penalized. v13.2 also catches mid-step snapped PiL!
                        if getattr(args, "v13_2", False):
                            opp_pil = (prev_p1[:, 12] > 0.72) | (obs_p1[:, 12] > 0.68)
                            was_adv = (prev_p1[:, 3] > 0.05) | (obs_p1[:, 3] > 0.05)
                        else:
                            opp_pil = prev_p1[:, 12] > 0.72
                            was_adv = prev_p1[:, 3] > 0.05
                        pen_mask |= ep_hit & (~ep_double) & opp_pil & was_adv & (~was_pil_clear) & no_blade_act
                    step_rew -= np.where(pen_mask, 0.25, 0.0)
                if getattr(args, "v11_4", False) and np.any(ep_scored):
                    # Touch-gated +0.10 reward for cleanly clearing or evading an extended Point-in-Line blade and scoring
                    if style_tracker is not None:
                        from rl_skills.tactics_v5_2_league import CAT_BEAT, CAT_BIND, CAT_FREEZE, CAT_PARRY, CAT_PULL
                        cleared_pil = (style_tracker.opt_cat[slot_sid, cur_opt_p1] & (CAT_BEAT | CAT_BIND | CAT_PARRY | CAT_PULL | CAT_FREEZE)) != 0
                    else:
                        cleared_pil = np.zeros(N, dtype=bool)
                    opp_pil_sc = ((prev_p1[:, 12] > 0.72) | (obs_p1[:, 12] > 0.68)) if getattr(args, "v13_2", False) else (prev_p1[:, 12] > 0.72)
                    step_rew += np.where(ep_scored & opp_pil_sc & cleared_pil, 0.10, 0.0)
            if getattr(args, "sniper_opp", False) and is_epee:
                # v11.2 Epee anti-double shaping: discourage reckless mutual rushes in favor of clean single-light snipes & blade-takes
                step_rew -= np.where(ep_double, 0.10, 0.0)
            if getattr(args, "v9_1", False) and weapon_idx in (1, 2):
                # v9.1 Foil/Sabre RoW discipline & repeated-simultaneous breaker:
                # 1. Extra -0.25 penalty when losing a touch by throwing an arm extension without RoW (2-light counterattack)
                if np.any(ep_hit):
                    opp_had_row = prev_p1[:, 43] < -0.5
                    threw_ext = prev_p1[:, 7] > 0.55
                    if style_tracker is not None:
                        from rl_skills.tactics_v5_2_league import CAT_PARRY
                        was_parry = (style_tracker.opt_cat[slot_sid, cur_opt_p1] & CAT_PARRY) != 0
                    else:
                        was_parry = np.zeros(N, dtype=bool)
                    bad_counter = ep_hit & opp_had_row & threw_ext & (~was_parry)
                    step_rew -= np.where(bad_counter, 0.25, 0.0)
                # 2. Touch-gated +0.12 bonus for winning RoW cleanly via Parry-Riposte (0.8) or Beat-Attack (0.6)
                if np.any(ep_scored):
                    rr = prev_p1[:, 48]
                    clean_row = ep_scored & ((rr >= 0.75) | ((rr >= 0.55) & (rr <= 0.65)))
                    step_rew += np.where(clean_row, 0.12, 0.0)
                # 3. Escalating penalty for repeated non-scoring simultaneous/off-target halts (-0.02 / -0.12 / -0.20)
                cur_dist_tac = obs_p1[:, 0] * 7.0
                non_score_halt = (~ep_done) & (prev_dist_tac < 2.80) & (cur_dist_tac >= 3.85)
                if np.any(non_score_halt):
                    consec_simul[non_score_halt] += 1
                    sim_pen = np.where(consec_simul >= 3, 0.20, np.where(consec_simul == 2, 0.12, 0.02))
                    step_rew -= np.where(non_score_halt, sim_pen, 0.0)
                consec_simul[ep_scored | ep_hit] = 0
                prev_dist_tac[:] = cur_dist_tac
            step_rew -= np.where(ep_offtarget, 0.35, 0.0)
            if is_epee:
                # Score-aware double-touch reward: penalize when trailing/even, mild positive when ahead
                s_diff = obs_p1[:, 47] - obs_p1[:, 48]
                step_rew += np.where(ep_double, np.where(s_diff >= 2.0 / 15.0, 0.15, -0.45), 0.0)
            to_pen = 0.25 if (is_foil and args.adversarial) else 0.12
            step_rew -= np.where(timeout, to_pen, 0.0)

            buf_rew[t] = step_rew
            buf_done[t] = dones

            if np.any(dones):
                done_idxs = np.flatnonzero(dones)
                for i in done_idxs:
                    s_i = int(slot_sid[i])
                    sc_val = 1.0 if ep_scored[i] else 0.0
                    sk_sr[s_i].append(sc_val)
                    sk_hit[s_i].append(1.0 if ep_hit[i] else 0.0)
                    sk_to[s_i].append(1.0 if timeout[i] else 0.0)
                    om = int(slot_opp_mode[i])
                    if om == 3:
                        adv_sr_v45.append(sc_val)
                    elif om == 6:
                        adv_sr_v44.append(sc_val)
                    elif om == 4:
                        adv_sr_v33.append(sc_val)
                    elif om in (1, 5):
                        adv_sr_sp.append(sc_val)
                        if pfsp is not None:
                            pfsp.record(s_i, int(p2_sp_sid[i]), bool(slot_same_handed[i]), sc_val)
                            p2_sp_sid[i] = pfsp.sample_opp_sid(s_i, bool(slot_same_handed[i]), rng)
                dec_count[dones] = 0
                ep_sub_step[dones] = 0
                ep_tip_jerk_ema[dones] = 0.0
                ep_prev_contact[dones] = False
                ep_contact_events[dones] = 0
                ep_last_clean_contact[dones] = -999
                cur_opt_p1[dones] = 0
                cur_opt_p2[dones] = 0
                exec_p1.reset_mask(dones)
                exec_p2.reset_mask(dones)
                if style_tracker is not None:
                    style_tracker.reset_mask(done_idxs)
                if adv_pool is not None:
                    adv_pool.reset_slots(done_idxs, rng)
                if is_tx:
                    # Cross-touch bout memory: keep KV-cache with prob cross_touch_prob so Transformer attends across touches
                    wipe = rng.random(len(done_idxs)) >= args.cross_touch_prob
                    wipe_idxs = done_idxs[wipe]
                    if len(wipe_idxs) > 0:
                        h_p1[0][:, wipe_idxs, :, :] = 0.0
                        h_p1[1][wipe_idxs, :] = 0.0
                        bout_id_p1[wipe_idxs] += 1
                    h_p2_sp[0][:, done_idxs, :, :] = 0.0
                    h_p2_sp[1][done_idxs, :] = 0.0
                else:
                    h_p1[:, done_idxs, :] = 0.0
                    h_p2_sp[:, done_idxs, :] = 0.0
                dists_d = _sample_spawn_dists()
                for lo, hi, env in buckets:
                    loc = np.flatnonzero(dones[lo:hi])
                    if len(loc) > 0:
                        o = env.reset_slots(loc.tolist(), dists_d[lo + loc].tolist())
                        obs_p1[lo + loc], obs_p2[lo + loc] = o[:, 0, :], o[:, 1, :]
                prev_p1[dones] = obs_p1[dones]
                prev_p2[dones] = obs_p2[dones]
                perc_p1.reset_slots(dones, obs_p1)
                perc_p2.reset_slots(dones, obs_p2)
                p1_perc[dones] = obs_p1[dones]
                p2_perc[dones] = obs_p2[dones]
                p1_prev_perc[dones] = obs_p1[dones]
                p2_prev_perc[dones] = obs_p2[dones]

        # GAE + BPTT PPO update
        adv = np.zeros((T, N), dtype=np.float32)
        last_gae = np.zeros(N, dtype=np.float32)
        for t in reversed(range(T)):
            nv = buf_val[t + 1] if t + 1 < T else np.zeros(N, dtype=np.float32)
            nt = 1.0 - buf_done[t].astype(np.float32)
            delta = buf_rew[t] + 0.99 * nv * nt - buf_val[t]
            last_gae = delta + 0.99 * 0.95 * nt * last_gae
            adv[t] = last_gae
        ret = adv + buf_val
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        policy.to(train_dev).train()
        x_t = torch.from_numpy(buf_x).to(train_dev)
        priv_t = torch.from_numpy(buf_priv).to(train_dev) if (use_asym and buf_priv is not None) else None
        h0_t = torch.from_numpy(buf_h0).to(train_dev)
        bid_t = torch.from_numpy(buf_bout_id).to(train_dev) if is_tx else None
        opt_t = torch.from_numpy(buf_opt).to(train_dev)
        old_lp_t = torch.from_numpy(buf_lp).to(train_dev)
        adv_t = torch.from_numpy(adv).to(train_dev)
        ret_t = torch.from_numpy(ret).to(train_dev)
        sid_t = torch.from_numpy(buf_sid).to(train_dev)
        pred_tgt_t = torch.from_numpy(buf_pred_tgt).to(train_dev)
        pred_coef = float(getattr(args, "pred_coef", 0.0))

        chunk_len = T if is_tx else 16
        mb_size = max(16, N // 4)
        kl_val = 0.0
        ent_val = 0.0
        for _ in range(4):
            perm = torch.randperm(N, device=train_dev)
            for s0 in range(0, N, mb_size):
                mb = perm[s0 : s0 + mb_size]
                for c0 in range(0, T, chunk_len):
                    c1 = min(T, c0 + chunk_len)
                    pred_loss = 0.0
                    if is_tx:
                        xp_mb = priv_t[c0:c1, mb] if priv_t is not None else None
                        if pred_coef > 0.0:
                            lp, ent, val, pred_out = policy.evaluate_seq(
                                x_t[c0:c1, mb], opt_t[c0:c1, mb], sid_t[c0:c1, mb], bid_t[c0:c1, mb], return_pred=True, x_priv_seq=xp_mb
                            )
                            pred_loss = torch.nn.functional.mse_loss(pred_out, pred_tgt_t[c0:c1, mb])
                        else:
                            lp, ent, val = policy.evaluate_seq(
                                x_t[c0:c1, mb], opt_t[c0:c1, mb], sid_t[c0:c1, mb], bid_t[c0:c1, mb], x_priv_seq=xp_mb
                            )
                    else:
                        lp, ent, val = policy.evaluate_seq(
                            x_t[c0:c1, mb], h0_t[c0, mb].unsqueeze(0).contiguous(), opt_t[c0:c1, mb], sid_t[c0:c1, mb]
                        )
                    ratio = (lp - old_lp_t[c0:c1, mb]).exp()
                    mb_adv = adv_t[c0:c1, mb]
                    pg = -torch.min(ratio * mb_adv, torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * mb_adv).mean()
                    vf = 0.5 * (val - ret_t[c0:c1, mb]).pow(2).mean()
                    loss = pg + 0.5 * vf - args.ent_coef * ent.mean() + pred_coef * pred_loss
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                    optimizer.step()
                    kl_val = float((old_lp_t[c0:c1, mb] - lp).mean().item())
                    ent_val = float(ent.mean().item())

        if upd % args.snapshot_interval == 0:
            snapshots.append(copy.deepcopy(policy).cpu().eval())

        if upd % args.log_interval == 0 or upd == start_upd + 1 or upd == args.updates:
            el = max(time.time() - t0, 1e-6)
            srs = [100.0 * np.mean(d) if d else 0.0 for d in sk_sr]
            tos = [100.0 * np.mean(d) if d else 0.0 for d in sk_to]
            hts = [100.0 * np.mean(d) if d else 0.0 for d in sk_hit]
            # Option entropy / diversity check
            probs = sk_opt_counts / np.maximum(sk_opt_counts.sum(axis=1, keepdims=True), 1)
            max_share = float(probs.max(axis=1).mean()) * 100.0
            adv_str = ""
            if args.league:
                v45_s = 100.0 * np.mean(adv_sr_v45) if adv_sr_v45 else 0.0
                v44_s = 100.0 * np.mean(adv_sr_v44) if adv_sr_v44 else 0.0
                sp_s = 100.0 * np.mean(adv_sr_sp) if adv_sr_sp else 0.0
                st_m = float(np.mean(style_log)) if style_log else 0.0
                adv_str = f" | vsSP={sp_s:4.1f}% vs45={v45_s:4.1f}% vs44={v44_s:4.1f}% sty=+{st_m:.2f}"
            elif args.adversarial:
                v45_s = 100.0 * np.mean(adv_sr_v45) if adv_sr_v45 else 0.0
                v33_s = 100.0 * np.mean(adv_sr_v33) if adv_sr_v33 else 0.0
                sp_s = 100.0 * np.mean(adv_sr_sp) if adv_sr_sp else 0.0
                adv_str = f" | vsV45={v45_s:4.1f}% vsV33={v33_s:4.1f}% vsSP={sp_s:4.1f}%"
            print(
                f"[{weapon.value.upper()} Upd {upd:4d}/{args.updates}] {(upd-start_upd)/el:4.2f} upd/s | "
                f"SR={np.mean(srs):4.1f}% Hit={np.mean(hts):4.1f}% TO={np.mean(tos):4.1f}%{adv_str} | "
                f"ent={ent_val:.2f} topOpt={max_share:4.1f}% kl={kl_val:.4f} | "
                f"per_sk=[" + " ".join(f"{x:2.0f}" for x in srs) + "]"
            )
            sk_opt_counts[:] = 0

        exp_kw = dict(
            decision_every=dec_every,
            version=ver_tag,
            micro_skills_root=str(micro_root.relative_to(REPO_ROOT)) if v6_mode and micro_root.is_relative_to(REPO_ROOT) else (str(micro_root) if v6_mode else None),
            num_a=exec_p1.num_a,
            num_b=exec_p1.num_b,
            num_c=exec_p1.num_c,
            micro_obs_dim=exec_p1.micro_obs_dim,
        )
        if args.league and (upd % args.eval_interval == 0 or upd == args.updates):
            _exp = lambda pol, wn, sks, od, **kw: export_tactical_checkpoint(pol, wn, sks, od, **exp_kw, **kw)
            use_v13_val = bool(getattr(args, "v13", False))
            use_v132_val = bool(getattr(args, "v13_2", False))
            use_v133_val = bool(getattr(args, "v13_3", False))
            use_v14_val = bool(getattr(args, "v14", False))
            use_v141_val = bool(getattr(args, "v14_1", False))
            use_v142_val = bool(getattr(args, "v14_2", False))
            val_wr, val_ind = run_fast_live_validation(
                policy.cpu(), weapon.value, skills, out_dir, _exp,
                blade_segments=args.blade_segments, v6_mode=v6_mode,
                val_vs_v12_4=use_v13_val, val_vs_v13_1=use_v132_val, val_vs_v13_2=use_v133_val,
                val_vs_v13_3=use_v14_val, val_vs_v14_0=use_v141_val, val_vs_v14_1=use_v142_val,
                fleche_enabled=not bool(getattr(args, "no_fleche", False)),
                en_garde_v2_enabled=bool(getattr(args, "en_garde_v2", False)),
                offhand_v2_enabled=bool(getattr(args, "offhand_v2", False)),
            )
            is_best = (val_wr, val_ind) > best_val_score
            if is_best:
                best_val_score = (val_wr, val_ind)
                export_tactical_checkpoint(policy.cpu(), weapon.value, skills, out_dir, quiet=True, filename_prefix="best", **exp_kw)
                torch.save(
                    {"update": upd, "policy": policy.cpu().state_dict(), "best_val_score": best_val_score},
                    out_dir / "best.pt",
                )
            tag_b = " ** NEW BEST -> best_policy.ts.pt **" if is_best else ""
            val_lbl = "v14.1 18b v2" if use_v142_val else ("v14.0 18b v2" if use_v141_val else ("v13.3 18b no-fleche" if use_v14_val else ("v13.2 18b" if use_v133_val else ("v13.1 18b" if use_v132_val else ("v12.4 18b" if use_v13_val else ("v5.2+v4.5+v4.4 24b" if v6_mode else "v4.5+v4.4+v3.3 24b"))))))
            print(f"  >> VAL [{weapon.value.upper()} u={upd:4d}] vs({val_lbl}): WR={val_wr:5.1f}% Ind={val_ind:+.2f}/b{tag_b}")

        if upd % args.save_interval == 0 or upd == args.updates:
            torch.save(
                {"update": upd, "policy": policy.cpu().state_dict(), "optimizer": optimizer.state_dict(), "best_val_score": best_val_score},
                out_dir / "latest.pt",
            )
            if upd == args.updates:
                export_tactical_checkpoint(policy.cpu(), weapon.value, skills, out_dir, **exp_kw)
