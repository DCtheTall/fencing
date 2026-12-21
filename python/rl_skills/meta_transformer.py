"""v7.1 0.5 Hz Bout-Scale In-Context Meta-Transformer (Tier 3 Strategic Controller).

Runs once per touch reset and every ~2.0 seconds (0.5 Hz) with a rolling KV-cache that persists
across the entire 15-touch bout (~25-60 tokens, fitting inside `seq_len=64`).

Selects one of 7 interpretable strategic modes (`0..5` tactical postures + `6: NEUTRAL_BASE`),
steering the frozen `v7` 5-7.5 Hz Tactics Transformer via a clean category-calibrated residual
logit bias `Delta_logits[skill_id, mode, 10]` and mode temperature multiplier.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

from rl_skills.tactical_transformer import CausalALiBiBlock

META_OBS_DIM = 40
V9_META_OBS_DIM = 45
NUM_META_MODES = 5
V9_NUM_META_MODES = 6
GATE_LEVELS = (0.35, 0.70, 1.00)
WEAPON_GATE_LEVELS: dict[str, tuple[float, float, float]] = {
    "epee": (0.35, 0.70, 1.00),
    "foil": (0.25, 0.55, 0.80),   # v8.2: cap RoW gate at 0.80 so Foil parries are never over-suppressed
    "sabre": (0.25, 0.55, 0.80),  # v8.2: cap RoW gate at 0.80 so Sabre keeps box/pull flexibility
}
NUM_GATE_LEVELS = len(GATE_LEVELS)
META_MODE_NAMES = (
    "MODE_0",
    "MODE_1",
    "MODE_2",
    "MODE_3",
    "NEUTRAL_BASE",
)

WEAPON_MODE_NAMES: dict[str, tuple[str, ...]] = {
    "epee": ("PATIENT_SNIPE", "BLADE_DRIVE", "COUNTER_DEFEND", "EXPLOSIVE_SURGE", "NEUTRAL_BASE"),
    "foil": ("MARCH_PRESS", "BROKEN_EVADE", "COUNTER_PARRY", "BLADE_INFIGHT", "NEUTRAL_BASE"),
    "sabre": ("BOX_SURGE", "PULL_COUNTER", "PARRY_BEAT", "WHIP_DISRUPT", "NEUTRAL_BASE"),
}
V9_WEAPON_MODE_NAMES: dict[str, tuple[str, ...]] = {
    k: v + ("PACE_CONSERVE",) for k, v in WEAPON_MODE_NAMES.items()
}

# Gentle per-mode temperature multipliers applied to Tier-2 option sampling
META_MODE_TEMPS = (0.95, 1.02, 0.92, 0.98, 1.00)
V9_META_MODE_TEMPS = (0.95, 1.02, 0.92, 0.98, 1.00, 0.90)
_PACE_CONSERVE_KEYWORDS: tuple[str, ...] = (
    "Retreat", "CheckBack", "Spacing", "Parry", "Pull", "Absence", "Line",
    "HandPick", "SmallStep", "Yield", "MicroRetreat",
)

# Weapon-tailored option label keyword matching (ensuring rich, balanced coverage across all 4 active modes)
_WEAPON_MODE_KEYWORDS: dict[str, tuple[tuple[str, ...], ...]] = {
    "epee": (
        ("HandPick", "Foot", "Low", "StopHit", "PrecisionThrust", "Spacing", "Retreat", "CheckBack", "Absence", "LineSnipe", "PatientLine"),
        ("Bind", "Prise", "Beat", "Coule", "Opposition", "Line", "Transport", "Advance", "Filo"),
        ("Parry", "Pull", "BindOut", "Counter", "Sweep", "Yield", "ExtendedCounter", "LowInv", "Arresto"),
        ("Fleche", "Flick", "Lunge", "AttackInPrep", "Crash", "Infight", "Remise", "Esquive", "Feint", "Disengage", "Flank"),
        (),
    ),
    "foil": (
        ("Box", "Launch", "Lunge", "Direct", "AttackInPrep", "PrecisionThrust", "Advance", "March"),
        ("Absence", "Flick", "Esquive", "Feint", "Disengage", "Coupe", "Float", "Derobement", "Flank", "Low"),
        ("Parry", "Pull", "BindOut", "Counter", "Sweep", "Yield", "Retreat", "CheckBack", "Spacing", "Line", "Arresto", "LineSnipe", "PatientLine"),
        ("Beat", "Bind", "Prise", "Coule", "Crash", "Jam", "Infight", "Remise", "Retract", "Prime", "Quinte", "Breakout", "Filo"),
        (),
    ),
    "sabre": (
        ("Box", "Launch", "EdgeCut", "SabreCut", "March", "Direct", "Centerline", "Lunge", "Advance"),
        ("Pull", "StopHit", "SkyHook", "Counter", "Retreat", "CheckBack", "Spacing"),
        ("Parry", "Beat", "Line", "Sweep", "LowInv", "ExtendedCounter", "BindOut", "Arresto"),
        ("Whip", "Feint", "Disengage", "Absence", "AttackInPrep", "Crash", "Infight", "Remise", "FalseBeat", "Esquive", "Molinello"),
        (),
    ),
}


def build_mode_logit_bias_from_labels(
    skill_option_labels: Sequence[Sequence[str]],
    weapon_name: str = "foil",
    boost: float = 0.55,
    dampen: float = -0.15,
    num_modes: int = NUM_META_MODES,
) -> np.ndarray:
    """Builds a `[num_skills, num_modes, num_options]` weapon-tailored residual logit bias tensor.

    Mode 4 (`NEUTRAL_BASE`) is identically 0.0 so the Meta-Transformer can always fall back to
    pure unmodified tactics. When `num_modes >= 6` (v9), Mode 5 is `PACE_CONSERVE`.
    """
    num_skills = len(skill_option_labels)
    num_opts = max((len(x) for x in skill_option_labels), default=10)
    bias = np.zeros((num_skills, num_modes, num_opts), dtype=np.float32)
    kw_table = _WEAPON_MODE_KEYWORDS.get(weapon_name, _WEAPON_MODE_KEYWORDS["foil"])

    for sid, labels in enumerate(skill_option_labels):
        for m in range(num_modes):
            if m == 4:
                continue  # NEUTRAL_BASE stays identically 0.0
            kws = kw_table[m] if m < 4 else _PACE_CONSERVE_KEYWORDS
            matched = []
            for j, lbl in enumerate(labels):
                if any(kw.lower() in lbl.lower() for kw in kws):
                    matched.append(j)
            if matched:
                bias[sid, m, : len(labels)] = dampen
                for j in matched:
                    bias[sid, m, j] = boost
                bias[sid, m, : len(labels)] -= bias[sid, m, : len(labels)].mean()
    return bias


def build_mode_logit_bias_from_specs(
    skills: Sequence,
    weapon_name: str = "foil",
    boost: float = 0.55,
    dampen: float = -0.15,
    num_modes: int = NUM_META_MODES,
) -> np.ndarray:
    """Convenience wrapper accepting `Sequence[TacticalSkillSpec]`."""
    labels = [[opt.label for opt in s.options] for s in skills]
    return build_mode_logit_bias_from_labels(labels, weapon_name=weapon_name, boost=boost, dampen=dampen, num_modes=num_modes)


class BoutSegmentTracker:
    """Vectorized `[N]` (or `[1]`) bout-segment feature aggregator producing exact `40-d` meta tokens.

    Shared identically between `meta_v7_1_rl.py` training and `tactical_v5.py` runtime inference
    to guarantee zero train/serve feature skew.
    """

    def __init__(self, num_envs: int, weapon_idx: int, v9_mode: bool = False) -> None:
        self.N = num_envs
        self.v9_mode = v9_mode
        self.weapon_oh = np.zeros((num_envs, 3), dtype=np.float32)
        self.weapon_oh[:, weapon_idx] = 1.0

        # Bout-persistent state (resets only on full bout reset)
        self.consec_losses = np.zeros(num_envs, dtype=np.float32)
        self.consec_wins = np.zeros(num_envs, dtype=np.float32)
        self.last_touch_outcome = np.zeros(num_envs, dtype=np.float32)  # -1, 0, +1
        self.prev_mode = np.full(num_envs, 4, dtype=np.int64)  # start NEUTRAL_BASE
        self.prev_my_score = np.zeros(num_envs, dtype=np.int32)
        self.prev_opp_score = np.zeros(num_envs, dtype=np.int32)
        self.opp_fatigue_est = np.zeros(num_envs, dtype=np.float32)

        # Segment accumulators (reset after each meta token is emitted)
        self.seg_steps = np.zeros(num_envs, dtype=np.float32)
        self.opp_dist_sum = np.zeros(num_envs, dtype=np.float32)
        self.opp_dist_min = np.full(num_envs, 4.0, dtype=np.float32)
        self.opp_mom_max = np.zeros(num_envs, dtype=np.float32)
        self.opp_mom_sum = np.zeros(num_envs, dtype=np.float32)
        self.opp_lunge_sum = np.zeros(num_envs, dtype=np.float32)
        self.opp_parry_sum = np.zeros(num_envs, dtype=np.float32)
        self.blade_contact_sum = np.zeros(num_envs, dtype=np.float32)
        self.closing_sum = np.zeros(num_envs, dtype=np.float32)
        self.opp_arm_sum = np.zeros(num_envs, dtype=np.float32)
        self.opp_low_sum = np.zeros(num_envs, dtype=np.float32)
        self.opp_hi_gear_sum = np.zeros(num_envs, dtype=np.float32)

        self.my_mom_max = np.zeros(num_envs, dtype=np.float32)
        self.my_hi_gear_sum = np.zeros(num_envs, dtype=np.float32)
        self.my_dist_sum = np.zeros(num_envs, dtype=np.float32)

    def reset_bout(self, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        self.consec_losses[mask] = 0.0
        self.consec_wins[mask] = 0.0
        self.last_touch_outcome[mask] = 0.0
        self.prev_mode[mask] = 4
        self.prev_my_score[mask] = 0
        self.prev_opp_score[mask] = 0
        self.opp_fatigue_est[mask] = 0.0
        self.reset_segment(mask)

    def reset_segment(self, mask: np.ndarray) -> None:
        if not np.any(mask):
            return
        self.seg_steps[mask] = 0.0
        self.opp_dist_sum[mask] = 0.0
        self.opp_dist_min[mask] = 4.0
        self.opp_mom_max[mask] = 0.0
        self.opp_mom_sum[mask] = 0.0
        self.opp_lunge_sum[mask] = 0.0
        self.opp_parry_sum[mask] = 0.0
        self.blade_contact_sum[mask] = 0.0
        self.closing_sum[mask] = 0.0
        self.opp_arm_sum[mask] = 0.0
        self.opp_low_sum[mask] = 0.0
        self.opp_hi_gear_sum[mask] = 0.0
        self.my_mom_max[mask] = 0.0
        self.my_hi_gear_sum[mask] = 0.0
        self.my_dist_sum[mask] = 0.0

    def update(self, obs: np.ndarray) -> None:
        """Accumulate one tick (at 5-15 Hz) from raw `obs` of shape `[N, >=69]`."""
        dist = obs[:, 0] * 7.0
        closing = obs[:, 1] * 5.0
        opp_fw = np.round(obs[:, 10] * 7.0).astype(np.int32)
        opp_arm = obs[:, 12]
        blade_gap = np.linalg.norm(obs[:, 21:24] - obs[:, 36:39], axis=-1)
        opp_low = (obs[:, 54] > 0.75).astype(np.float32) if obs.shape[1] > 54 else np.zeros(self.N, dtype=np.float32)
        my_mom = obs[:, 69] if obs.shape[1] >= 71 else np.zeros(self.N, dtype=np.float32)
        opp_mom = obs[:, 70] if obs.shape[1] >= 71 else np.zeros(self.N, dtype=np.float32)

        self.seg_steps += 1.0
        self.opp_dist_sum += dist
        self.opp_dist_min = np.minimum(self.opp_dist_min, dist)
        self.opp_mom_max = np.maximum(self.opp_mom_max, opp_mom)
        self.opp_mom_sum += opp_mom
        self.opp_lunge_sum += ((opp_fw == 4) | (opp_fw == 5)).astype(np.float32)
        self.opp_parry_sum += ((blade_gap < 0.25) & (opp_arm < 0.75)).astype(np.float32)
        self.blade_contact_sum += (blade_gap < 0.22).astype(np.float32)
        self.closing_sum += closing
        self.opp_arm_sum += opp_arm
        self.opp_low_sum += opp_low
        self.opp_hi_gear_sum += (opp_mom >= 0.50).astype(np.float32)

        self.my_mom_max = np.maximum(self.my_mom_max, my_mom)
        self.my_hi_gear_sum += (my_mom >= 0.50).astype(np.float32)
        self.my_dist_sum += dist
        if self.v9_mode:
            opp_st_val = obs[:, 54] if obs.shape[1] > 54 else np.zeros(self.N, dtype=np.float32)
            opp_effort = (
                ((opp_fw == 4) | (opp_fw == 5)).astype(np.float32) * 0.035
                + (opp_st_val > 0.25).astype(np.float32) * 0.008
                - (opp_st_val < -0.50).astype(np.float32) * 0.015
                - (opp_fw == 0).astype(np.float32) * 0.004
            )
            self.opp_fatigue_est = np.clip(self.opp_fatigue_est + opp_effort, 0.0, 1.0)

    def record_touch_outcome(self, scored_mask: np.ndarray, conceded_mask: np.ndarray) -> None:
        win_only = scored_mask & (~conceded_mask)
        loss_only = conceded_mask & (~scored_mask)
        both = scored_mask & conceded_mask
        if np.any(win_only):
            self.last_touch_outcome[win_only] = 1.0
            self.consec_wins[win_only] = np.minimum(self.consec_wins[win_only] + 1.0, 5.0)
            self.consec_losses[win_only] = 0.0
        if np.any(loss_only):
            self.last_touch_outcome[loss_only] = -1.0
            self.consec_losses[loss_only] = np.minimum(self.consec_losses[loss_only] + 1.0, 5.0)
            self.consec_wins[loss_only] = 0.0
        if np.any(both):
            self.last_touch_outcome[both] = 0.0

    def build_token(
        self,
        obs: np.ndarray,
        arch_idx: np.ndarray,
        same_handed: np.ndarray,
        step_dt: float = 1.0 / 5.0,
    ) -> np.ndarray:
        """Builds the `(N, 40)` (or `(N, 45)` in v9_mode) normalized meta-observation token."""
        N = self.N
        out = np.zeros((N, V9_META_OBS_DIM if self.v9_mode else META_OBS_DIM), dtype=np.float32)
        denom = np.maximum(self.seg_steps, 1.0)
        has_data = (self.seg_steps > 0.5).astype(np.float32)

        # 1. Bout & Score Context [0:8]
        my_sc = obs[:, 64] if obs.shape[1] >= 66 else np.zeros(N, dtype=np.float32)   # already /15.0
        opp_sc = obs[:, 65] if obs.shape[1] >= 66 else np.zeros(N, dtype=np.float32)  # already /15.0
        out[:, 0] = my_sc
        out[:, 1] = opp_sc
        out[:, 2] = my_sc - opp_sc
        out[:, 3] = obs[:, 45]  # bout time remaining norm
        out[:, 4] = self.last_touch_outcome
        out[:, 5] = self.consec_losses / 5.0
        out[:, 6] = self.consec_wins / 5.0
        out[:, 7] = np.clip((self.seg_steps * step_dt) / 5.0, 0.0, 1.0)

        # 2. Matchup & Biomechanics [8:18] (10 dims; arch 0..3 at 8..11, arch 4..8 encoded in 34..35)
        arch_c = np.clip(arch_idx, 0, 8)
        m_low = arch_c < 4
        if np.any(m_low):
            out[np.flatnonzero(m_low), 8 + arch_c[m_low]] = 1.0
        m_4 = arch_c == 4
        if np.any(m_4):
            out[m_4, 34] = 1.0
        m_5 = arch_c == 5
        if np.any(m_5):
            out[m_5, 35] = 1.0
        m_6 = arch_c == 6
        if np.any(m_6):
            out[m_6, 34] = 1.0
            out[m_6, 35] = 1.0
        m_7 = arch_c == 7
        if np.any(m_7):
            out[m_7, 34] = -1.0
            out[m_7, 35] = 1.0
        m_8 = arch_c == 8
        if np.any(m_8):
            out[m_8, 34] = 1.0
            out[m_8, 35] = -1.0
        out[:, 12:15] = self.weapon_oh
        out[:, 15] = obs[:, 67] if obs.shape[1] >= 69 else 0.0  # my_height_norm
        out[:, 16] = obs[:, 68] if obs.shape[1] >= 69 else 0.0  # opp_height_norm
        out[:, 17] = same_handed.astype(np.float32)

        # 3. Opponent Behavior Profile [18:29] (11 dims)
        out[:, 18] = np.where(has_data > 0.5, (self.opp_dist_sum / denom) / 4.0, obs[:, 0] * 7.0 / 4.0)
        out[:, 19] = np.where(has_data > 0.5, self.opp_dist_min / 4.0, obs[:, 0] * 7.0 / 4.0)
        out[:, 20] = self.opp_mom_max
        out[:, 21] = self.opp_mom_sum / denom
        out[:, 22] = self.opp_lunge_sum / denom
        out[:, 23] = self.opp_parry_sum / denom
        out[:, 24] = self.blade_contact_sum / denom
        out[:, 25] = np.clip((self.closing_sum / denom) / 3.0, -1.0, 1.0)
        out[:, 26] = self.opp_arm_sum / denom
        out[:, 27] = self.opp_low_sum / denom
        out[:, 28] = self.opp_hi_gear_sum / denom

        # 4. Self Plan & Execution Summary [29:40] (11 dims; slots 34..35 shared with arch 4..7)
        m_std = (self.prev_mode >= 0) & (self.prev_mode < 5)
        if np.any(m_std):
            out[np.flatnonzero(m_std), 29 + self.prev_mode[m_std]] = 1.0
        out[:, 36] = self.my_mom_max
        out[:, 37] = self.my_hi_gear_sum / denom
        out[:, 38] = np.where(has_data > 0.5, (self.my_dist_sum / denom) / 4.0, obs[:, 0] * 7.0 / 4.0)
        out[:, 39] = obs[:, 53]  # my leg stamina
        if self.v9_mode:
            score_lim = obs[:, 66] if obs.shape[1] >= 67 else np.ones(N, dtype=np.float32)
            out[:, 40] = (score_lim <= 0.40).astype(np.float32)  # is_5_touch
            out[:, 41] = np.clip(score_lim - np.maximum(my_sc, opp_sc), 0.0, 1.0)  # touches_remaining_norm
            out[:, 42] = self.opp_fatigue_est
            out[:, 43] = obs[:, 53] - (1.0 - self.opp_fatigue_est)  # observable stamina advantage est
            out[:, 44] = (self.prev_mode == 5).astype(np.float32)  # prev_mode == PACE_CONSERVE
        return out


class BoutMetaTransformer(nn.Module):
    """2-Layer Pre-LN ALiBi Causal Transformer for 0.5 Hz Bout-Scale Strategic Mode Selection."""

    def __init__(
        self,
        in_dim: int = META_OBS_DIM,
        num_modes: int = NUM_META_MODES,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        seq_len: int = 64,
        gate_levels: tuple[float, ...] = GATE_LEVELS,
        asymmetric_critic: bool = False,
        n_loops: int = 1,
        loop_gate_init: float = 0.0,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_modes = num_modes
        self.d_model = d_model
        self.hidden_dim = d_model
        self.n_layers = n_layers
        self.n_loops = max(1, int(n_loops))
        self.n_heads = n_heads
        self.seq_len = seq_len
        self.asymmetric_critic = bool(asymmetric_critic)

        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
        )
        nn.init.orthogonal_(self.in_proj[1].weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.in_proj[1].bias)

        self.blocks = nn.ModuleList(
            [CausalALiBiBlock(d_model=d_model, n_heads=n_heads, ffn_dim=2 * d_model, n_layers=n_layers) for _ in range(n_layers)]
        )
        if self.n_loops > 1:
            # v13.x Looped Transformer: loop-step embedding & residual gate (`loop_gate_init=0.0` for
            # bit-exact warm-start, or e.g. `0.15` so Pass 2 immediately gets strong gradients).
            self.loop_in_emb = nn.Parameter(torch.zeros(self.n_loops - 1, 1, d_model))
            self.loop_out_gate = nn.Parameter(torch.full((self.n_loops - 1, 1, d_model), float(loop_gate_init)))
        else:
            self.register_parameter("loop_in_emb", None)
            self.register_parameter("loop_out_gate", None)
        self.final_ln = nn.LayerNorm(d_model)

        self.head_mode = nn.Linear(d_model, num_modes)
        self.head_gate = nn.Linear(d_model, 1)
        self.head_gate_cat = nn.Linear(d_model, NUM_GATE_LEVELS)
        self.head_val = nn.Linear(d_model, 1)
        nn.init.orthogonal_(self.head_mode.weight, gain=0.01)
        nn.init.zeros_(self.head_mode.bias)
        nn.init.orthogonal_(self.head_gate.weight, gain=0.01)
        nn.init.constant_(self.head_gate.bias, 0.85)  # legacy scalar
        nn.init.orthogonal_(self.head_gate_cat.weight, gain=0.01)
        with torch.no_grad():
            self.head_gate_cat.bias.copy_(torch.tensor([0.0, 0.55, 0.0]))  # starts centered on 0.70, explores 0.35 & 1.0
        nn.init.orthogonal_(self.head_val.weight, gain=1.0)
        nn.init.zeros_(self.head_val.bias)
        self.register_buffer("gate_levels_t", torch.tensor(gate_levels, dtype=torch.float32))
        if self.asymmetric_critic:
            self.critic_net = nn.Sequential(
                nn.LayerNorm(in_dim + d_model),
                nn.Linear(in_dim + d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, 1),
            )
            for layer in (self.critic_net[1], self.critic_net[3]):
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(self.critic_net[5].weight, gain=1.0)
            nn.init.zeros_(self.critic_net[5].bias)
        else:
            self.critic_net = None

    def init_cache(self, batch_size: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cache_layers = self.n_layers * self.n_loops
        k_cache = torch.zeros(cache_layers, batch_size, self.seq_len, self.d_model, device=device)
        v_cache = torch.zeros(cache_layers, batch_size, self.seq_len, self.d_model, device=device)
        kv_mask = torch.zeros(batch_size, self.seq_len, device=device)
        return k_cache, v_cache, kv_mask

    @staticmethod
    def reset_cache_mask(cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor], done_mask: torch.Tensor) -> None:
        if not torch.any(done_mask):
            return
        k_c, v_c, kv_m = cache
        k_c[:, done_mask, :, :] = 0.0
        v_c[:, done_mask, :, :] = 0.0
        kv_m[done_mask, :] = 0.0

    def forward_step(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        x_priv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        k_cache, v_cache, kv_mask = cache
        B = x.shape[0]
        new_mask = torch.cat([kv_mask[:, 1:], torch.ones(B, 1, device=x.device, dtype=x.dtype)], dim=1)

        h = self.in_proj(x)
        new_ks = []
        new_vs = []
        c_idx = 0
        for lp in range(self.n_loops):
            h_prev = h
            h_cur = h if lp == 0 else (h + self.loop_in_emb[lp - 1])
            for blk in self.blocks:
                h_cur, nk, nv = blk.forward_step(h_cur, k_cache[c_idx], v_cache[c_idx], new_mask)
                new_ks.append(nk)
                new_vs.append(nv)
                c_idx += 1
            if lp == 0:
                h = h_cur
            else:
                h = h_prev + torch.tanh(self.loop_out_gate[lp - 1]) * (h_cur - h_prev)

        h = self.final_ln(h)
        logits = self.head_mode(h)
        gate_logits = self.head_gate_cat(h)
        if self.critic_net is not None and x_priv is not None:
            val = self.critic_net(torch.cat([h.detach(), x_priv], dim=-1)).squeeze(-1)
        else:
            val = self.head_val(h).squeeze(-1)
        return logits, gate_logits, val, (torch.stack(new_ks, dim=0), torch.stack(new_vs, dim=0), new_mask)

    @torch.no_grad()
    def act_step(
        self,
        x: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        deterministic: bool = False,
        temperature: float = 1.0,
        x_priv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        logits, gate_logits, val, new_cache = self.forward_step(x, cache, x_priv=x_priv)
        t_eff = max(temperature, 1e-4)
        dist_m = Categorical(logits=logits / t_eff)
        dist_g = Categorical(logits=gate_logits / t_eff)
        act_m = logits.argmax(dim=-1) if deterministic else dist_m.sample()
        act_g = gate_logits.argmax(dim=-1) if deterministic else dist_g.sample()
        act_joint = act_m * NUM_GATE_LEVELS + act_g
        gate_val = self.gate_levels_t[act_g]
        lp = dist_m.log_prob(act_m) + dist_g.log_prob(act_g)
        return act_joint, gate_val, lp, val, new_cache

    def evaluate_seq(
        self,
        x_seq: torch.Tensor,
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        x_priv_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Parallel causal PPO evaluation over `[T, B, D]` sequences.

        `done_seq[t, b]` is 1.0 if a full bout ended BEFORE step `t` (preventing attention across bouts).
        """
        T, B, _ = x_seq.shape
        device = x_seq.device

        # Episode ID per timestep so tokens only attend within the same bout
        ep_ids = torch.cumsum(done_seq, dim=0).transpose(0, 1)  # [B, T]
        same_ep = (ep_ids.unsqueeze(2) == ep_ids.unsqueeze(1))  # [B, T, T]
        idx = torch.arange(T, device=device)
        dist = idx.unsqueeze(1) - idx.unsqueeze(0)  # [T, T], dist[i,j] = i - j
        causal_win = (dist >= 0) & (dist < self.seq_len)  # [T, T]
        allowed = same_ep & causal_win.unsqueeze(0)  # [B, T, T]
        attn_mask = torch.where(
            allowed.unsqueeze(1),
            torch.zeros(1, device=device, dtype=x_seq.dtype),
            torch.full((1,), -1e9, device=device, dtype=x_seq.dtype),
        )

        h = self.in_proj(x_seq.transpose(0, 1))  # [B, T, D]
        for lp in range(self.n_loops):
            h_prev = h
            h_cur = h if lp == 0 else (h + self.loop_in_emb[lp - 1].unsqueeze(0))
            for blk in self.blocks:
                h_cur = blk.forward_seq(h_cur, attn_mask)
            if lp == 0:
                h = h_cur
            else:
                h = h_prev + torch.tanh(self.loop_out_gate[lp - 1].unsqueeze(0)) * (h_cur - h_prev)
        h = self.final_ln(h)  # [B, T, D]

        logits = self.head_mode(h).transpose(0, 1)  # [T, B, M]
        gate_logits = self.head_gate_cat(h).transpose(0, 1)  # [T, B, G]
        if self.critic_net is not None and x_priv_seq is not None:
            xp_bt = x_priv_seq.transpose(0, 1).contiguous()
            vals = self.critic_net(torch.cat([h.detach(), xp_bt], dim=-1)).squeeze(-1).transpose(0, 1)
        else:
            vals = self.head_val(h).squeeze(-1).transpose(0, 1)  # [T, B]
        act_m = torch.div(act_seq, NUM_GATE_LEVELS, rounding_mode="floor")
        act_g = act_seq % NUM_GATE_LEVELS
        dist_m = Categorical(logits=logits)
        dist_g = Categorical(logits=gate_logits)
        lp = dist_m.log_prob(act_m) + dist_g.log_prob(act_g)
        ent = dist_m.entropy() + 0.5 * dist_g.entropy()
        return lp, ent, vals


class BoutMetaTorchScriptWrapper(nn.Module):
    """Clean TorchScript wrapper for `BoutMetaTransformer` (`x, k_c, v_c, kv_m -> logits, k_c', v_c', kv_m'`)."""

    def __init__(self, pol: BoutMetaTransformer) -> None:
        super().__init__()
        self.pol = pol

    def forward(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        kv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, gate, _, (nk, nv, nm) = self.pol.forward_step(x, (k_cache, v_cache, kv_mask))
        return logits, gate, nk, nv, nm


def export_meta_checkpoint(
    policy: BoutMetaTransformer,
    weapon_name: str,
    mode_logit_bias: np.ndarray,
    out_dir: Path,
    filename_prefix: str | None = None,
    quiet: bool = False,
    seg_decs: int | None = None,
) -> tuple[Path, Path]:
    """Exports TorchScript `*_meta_policy.ts.pt` + `*_meta_info.json` (including `mode_logit_bias`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pol_cpu = policy.cpu().eval()
    wrapper = BoutMetaTorchScriptWrapper(pol_cpu).eval()
    ex_x = torch.zeros(1, pol_cpu.in_dim, dtype=torch.float32)
    ex_k, ex_v, ex_m = pol_cpu.init_cache(1, device="cpu")
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, (ex_x, ex_k, ex_v, ex_m))

    prefix = filename_prefix or f"meta_v7_1_{weapon_name}"
    ts_path = out_dir / f"{prefix}_policy.ts.pt"
    meta_path = out_dir / f"{prefix}_meta.json"
    traced.save(str(ts_path))

    m_names = list((V9_WEAPON_MODE_NAMES if pol_cpu.num_modes >= 6 else WEAPON_MODE_NAMES).get(weapon_name, META_MODE_NAMES))
    m_temps = list(V9_META_MODE_TEMPS if pol_cpu.num_modes >= 6 else META_MODE_TEMPS)
    info = {
        "version": "v9" if pol_cpu.in_dim >= V9_META_OBS_DIM else "v7.1",
        "arch": "meta_transformer",
        "weapon": weapon_name,
        "in_dim": int(pol_cpu.in_dim),
        "num_modes": int(pol_cpu.num_modes),
        "v9_mode": bool(pol_cpu.in_dim >= V9_META_OBS_DIM),
        "mode_names": m_names,
        "mode_temps": m_temps,
        "gate_levels": [float(x) for x in pol_cpu.gate_levels_t.tolist()],
        "d_model": int(pol_cpu.d_model),
        "n_layers": int(pol_cpu.n_layers),
        "n_loops": int(pol_cpu.n_loops),
        "cache_layers": int(pol_cpu.n_layers * pol_cpu.n_loops),
        "n_heads": int(pol_cpu.n_heads),
        "seq_len": int(pol_cpu.seq_len),
        "mode_logit_bias": np.asarray(mode_logit_bias, dtype=np.float32).tolist(),
    }
    if seg_decs is not None:
        info["seg_decs"] = int(seg_decs)
    meta_path.write_text(json.dumps(info, indent=2))
    if not quiet:
        print(f"Exported frozen v7.1 Meta-Transformer -> {ts_path}")
    return ts_path, meta_path
