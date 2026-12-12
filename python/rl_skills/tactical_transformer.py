"""v6.1 2-Layer Pre-LN ALiBi Causal Transformer for Hierarchical Stage-2 Tactical RL.

Designed for:
  1. Fast O(L) single-token rollout inference via a fixed-shape rolling KV-cache (Miyoo Flip v2 / 60 fps ready).
  2. Fast parallel O(T^2) batched causal sequence evaluation on MPS during PPO updates.
  3. Shift-invariant ALiBi (Attention with Linear Biases) across 4 heads with multi-scale recency slopes
     [0.5, 0.25, 0.125, 0.0625] covering immediate parry timing (0.4s) up to multi-touch bout memory (12-15s).
  4. Exact step-by-step vs. sequence equivalence and clean TorchScript tracing (`torch.jit.trace`).
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def _alibi_slopes(n_heads: int) -> list[float]:
    """Multi-scale recency slopes: fast reflexive head (0.5) down to long bout-memory head (0.0625)."""
    return [0.5 / (2.0 ** i) for i in range(n_heads)]


class CausalALiBiBlock(nn.Module):
    """Single Pre-LN Causal Self-Attention + FFN block with rolling KV-cache support."""

    def __init__(self, d_model: int = 192, n_heads: int = 4, ffn_dim: int = 384, n_layers: int = 2) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

        self.ln2 = nn.LayerNorm(d_model)
        self.ffn1 = nn.Linear(d_model, ffn_dim)
        self.ffn2 = nn.Linear(ffn_dim, d_model)

        self.register_buffer(
            "slopes",
            torch.tensor(_alibi_slopes(n_heads), dtype=torch.float32).view(1, n_heads, 1, 1),
            persistent=False,
        )

        # PPO-stable orthogonal initialization with scaled residual projections
        res_gain = 0.5 / math.sqrt(float(n_layers))
        nn.init.orthogonal_(self.qkv.weight, gain=1.0)
        nn.init.zeros_(self.qkv.bias)
        nn.init.orthogonal_(self.proj.weight, gain=res_gain)
        nn.init.zeros_(self.proj.bias)
        nn.init.orthogonal_(self.ffn1.weight, gain=math.sqrt(2.0))
        nn.init.zeros_(self.ffn1.bias)
        nn.init.orthogonal_(self.ffn2.weight, gain=res_gain)
        nn.init.zeros_(self.ffn2.bias)

    def forward_step(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        kv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-token O(L) KV-cached step.

        Args:
            x:       [B, D]
            k_cache: [B, L, D] (oldest at index 0, newest at index L-1; will shift left by 1)
            v_cache: [B, L, D]
            kv_mask: [B, L] float mask (1.0 = valid token, 0.0 = empty) ALREADY shifted with 1.0 at L-1
        Returns:
            x_out:     [B, D]
            new_k_c:   [B, L, D]
            new_v_c:   [B, L, D]
        """
        B, L, D = k_cache.shape
        H = self.n_heads
        Dh = self.head_dim

        h = self.ln1(x)
        qkv = self.qkv(h)  # [B, 3D]
        q, k_new, v_new = qkv.chunk(3, dim=-1)  # each [B, D]

        new_k_c = torch.cat([k_cache[:, 1:, :], k_new.unsqueeze(1)], dim=1)  # [B, L, D]
        new_v_c = torch.cat([v_cache[:, 1:, :], v_new.unsqueeze(1)], dim=1)  # [B, L, D]

        q_h = q.view(B, H, 1, Dh)
        k_h = new_k_c.view(B, L, H, Dh).transpose(1, 2)  # [B, H, L, Dh]
        v_h = new_v_c.view(B, L, H, Dh).transpose(1, 2)  # [B, H, L, Dh]

        # Attention scores [B, H, 1, L]
        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * self.scale

        # ALiBi relative distance bias: position L-1 attends to [0..L-1] -> dist = [L-1, L-2, ..., 0]
        dist = torch.arange(L - 1, -1, -1, device=x.device, dtype=x.dtype).view(1, 1, 1, L)
        scores = scores - self.slopes * dist

        # Mask empty cache slots with large negative value
        mask_bias = (1.0 - kv_mask).view(B, 1, 1, L) * (-1e9)
        scores = scores + mask_bias

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_h).squeeze(2).reshape(B, D)
        x = x + self.proj(out)

        # Pre-LN FFN
        x = x + self.ffn2(F.gelu(self.ffn1(self.ln2(x))))
        return x, new_k_c, new_v_c

    def forward_seq(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        """Parallel causal sequence forward for PPO training.

        Args:
            x:         [B, T, D]
            attn_mask: [B, 1, T, T] additive mask (0.0 for allowed, -1e9 for disallowed)
        Returns:
            x_out:     [B, T, D]
        """
        B, T, D = x.shape
        H = self.n_heads
        Dh = self.head_dim

        h = self.ln1(x)
        qkv = self.qkv(h)  # [B, T, 3D]
        q, k, v = qkv.chunk(3, dim=-1)

        q_h = q.view(B, T, H, Dh).transpose(1, 2)  # [B, H, T, Dh]
        k_h = k.view(B, T, H, Dh).transpose(1, 2)
        v_h = v.view(B, T, H, Dh).transpose(1, 2)

        scores = torch.matmul(q_h, k_h.transpose(-2, -1)) * self.scale  # [B, H, T, T]

        pos = torch.arange(T, device=x.device, dtype=x.dtype)
        rel = (pos.unsqueeze(1) - pos.unsqueeze(0)).clamp(min=0.0).view(1, 1, T, T)
        scores = scores - self.slopes * rel + attn_mask

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_h).transpose(1, 2).reshape(B, T, D)
        x = x + self.proj(out)

        x = x + self.ffn2(F.gelu(self.ffn1(self.ln2(x))))
        return x


class TacticalOptionTransformer(nn.Module):
    """2-Layer Pre-LN ALiBi Causal Transformer selecting among 10 sub-skill options per tactical skill."""

    def __init__(
        self,
        in_dim: int,
        num_skills: int = 8,
        num_options: int = 10,
        d_model: int = 192,
        n_layers: int = 2,
        n_heads: int = 4,
        seq_len: int = 64,
        asymmetric_critic: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_skills = num_skills
        self.num_options = num_options
        self.hidden_dim = d_model  # alias for compatibility with trainer
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.seq_len = seq_len
        self.asymmetric_critic = bool(asymmetric_critic)

        self.encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.blocks = nn.ModuleList(
            [CausalALiBiBlock(d_model=d_model, n_heads=n_heads, ffn_dim=d_model * 2, n_layers=n_layers) for _ in range(n_layers)]
        )
        self.ln_out = nn.LayerNorm(d_model)
        self.head_opt = nn.Linear(d_model, num_options)
        self.head_val = nn.Linear(d_model, num_skills)
        # v10.1 auxiliary predictive world-model head: predicts true current [dist, closing, opp_tip_xyz]
        # from delayed perception history (training-only; omitted from TracedTacticalTxStep export).
        self.head_pred = nn.Linear(d_model, 5)
        if self.asymmetric_critic:
            # v11 Asymmetric Privileged Critic: sees 0ms true-3D state + detached actor representation (omitted from export)
            self.critic_net = nn.Sequential(
                nn.LayerNorm(in_dim + d_model),
                nn.Linear(in_dim + d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, num_skills),
            )
            for layer in (self.critic_net[1], self.critic_net[3]):
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(layer.bias)
            nn.init.orthogonal_(self.critic_net[5].weight, gain=1.0)
            nn.init.zeros_(self.critic_net[5].bias)
        else:
            self.critic_net = None

        for layer in (self.encoder[1], self.encoder[3]):
            nn.init.orthogonal_(layer.weight, gain=math.sqrt(2.0))
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.head_opt.weight, gain=0.05)
        nn.init.zeros_(self.head_opt.bias)
        nn.init.orthogonal_(self.head_val.weight, gain=1.0)
        nn.init.zeros_(self.head_val.bias)
        nn.init.orthogonal_(self.head_pred.weight, gain=0.5)
        nn.init.zeros_(self.head_pred.bias)

    def init_cache(self, batch_size: int, device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
        """Allocates empty rolling KV-cache `[2*n_layers, B, L, D]` and valid mask `[B, L]`."""
        kv_cache = torch.zeros(2 * self.n_layers, batch_size, self.seq_len, self.d_model, dtype=torch.float32, device=device)
        kv_mask = torch.zeros(batch_size, self.seq_len, dtype=torch.float32, device=device)
        return kv_cache, kv_mask

    def step_logits(
        self,
        x: torch.Tensor,
        kv_cache: torch.Tensor,
        kv_mask: torch.Tensor,
        x_priv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs one KV-cached step -> `(logits [B, O], val_all [B, S], next_kv_cache, next_kv_mask)`."""
        B = x.shape[0]
        next_mask = torch.cat([kv_mask[:, 1:], torch.ones((B, 1), dtype=x.dtype, device=x.device)], dim=1)
        h = self.encoder(x)
        new_caches: list[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            h, k_c, v_c = blk.forward_step(h, kv_cache[2 * i], kv_cache[2 * i + 1], next_mask)
            new_caches.append(k_c)
            new_caches.append(v_c)
        h = self.ln_out(h)
        next_cache = torch.stack(new_caches, dim=0)
        if self.critic_net is not None and x_priv is not None:
            val_all = self.critic_net(torch.cat([h.detach(), x_priv], dim=-1))
        else:
            val_all = self.head_val(h)
        return self.head_opt(h), val_all, next_cache, next_mask

    @torch.no_grad()
    def act_step(
        self,
        x: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor],
        skill_id: torch.Tensor,
        deterministic: bool = False,
        temperature: float = 1.0,
        x_priv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        kv_cache, kv_mask = state
        logits, val_all, next_cache, next_mask = self.step_logits(x, kv_cache, kv_mask, x_priv=x_priv)
        if deterministic:
            opt = logits.argmax(dim=-1)
            dist = Categorical(logits=logits)
        else:
            dist = Categorical(logits=logits / max(temperature, 1e-3))
            opt = dist.sample()
        lp = dist.log_prob(opt)
        val = val_all.gather(1, skill_id.view(-1, 1)).squeeze(1)
        return opt, lp, val, (next_cache, next_mask)

    def evaluate_seq(
        self,
        x_seq: torch.Tensor,
        opt_seq: torch.Tensor,
        sid_seq: torch.Tensor,
        bout_id_seq: torch.Tensor,
        return_pred: bool = False,
        x_priv_seq: torch.Tensor | None = None,
    ):
        """Parallel causal PPO sequence evaluation.

        Args:
            x_seq:       [T, B, in_dim]
            opt_seq:     [T, B]
            sid_seq:     [T, B]
            bout_id_seq: [T, B] integer bout/episode segment IDs (attention only attends within same bout_id & causal)
        Returns:
            lp [T, B], ent [T, B], val [T, B]
        """
        T, B, _ = x_seq.shape
        x_bt = x_seq.transpose(0, 1).contiguous()  # [B, T, in_dim]
        bid_bt = bout_id_seq.transpose(0, 1)  # [B, T]

        # Build causal + same-bout + window<=seq_len additive mask [B, 1, T, T]
        idx = torch.arange(T, device=x_seq.device)
        causal_ok = (idx.unsqueeze(1) >= idx.unsqueeze(0)) & ((idx.unsqueeze(1) - idx.unsqueeze(0)) < self.seq_len)
        same_bout = bid_bt.unsqueeze(2) == bid_bt.unsqueeze(1)  # [B, T, T]
        allow = causal_ok.unsqueeze(0) & same_bout  # [B, T, T]
        attn_mask = torch.where(allow, 0.0, -1e9).unsqueeze(1).to(x_seq.dtype)

        h = self.encoder(x_bt)
        for blk in self.blocks:
            h = blk.forward_seq(h, attn_mask)
        h = self.ln_out(h)

        logits = self.head_opt(h).transpose(0, 1)  # [T, B, O]
        if self.critic_net is not None and x_priv_seq is not None:
            xp_bt = x_priv_seq.transpose(0, 1).contiguous()
            val_all = self.critic_net(torch.cat([h.detach(), xp_bt], dim=-1)).transpose(0, 1)
        else:
            val_all = self.head_val(h).transpose(0, 1)  # [T, B, S]
        dist = Categorical(logits=logits)
        lp = dist.log_prob(opt_seq)
        ent = dist.entropy()
        val = val_all.gather(2, sid_seq.unsqueeze(-1)).squeeze(-1)
        if return_pred:
            pred = self.head_pred(h).transpose(0, 1)  # [T, B, 5]
            return lp, ent, val, pred
        return lp, ent, val


class TracedTacticalTxStep(nn.Module):
    """TorchScript-traceable single-step KV-cached wrapper for live 60-fps bots & native export."""

    def __init__(self, policy: TacticalOptionTransformer) -> None:
        super().__init__()
        self.encoder = policy.encoder
        self.blocks = policy.blocks
        self.ln_out = policy.ln_out
        self.head_opt = policy.head_opt
        self.n_layers = policy.n_layers

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: torch.Tensor,
        kv_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        next_mask = torch.cat([kv_mask[:, 1:], torch.ones((B, 1), dtype=x.dtype, device=x.device)], dim=1)
        h = self.encoder(x)
        new_caches: list[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            h, k_c, v_c = blk.forward_step(h, kv_cache[2 * i], kv_cache[2 * i + 1], next_mask)
            new_caches.append(k_c)
            new_caches.append(v_c)
        h = self.ln_out(h)
        next_cache = torch.stack(new_caches, dim=0)
        return self.head_opt(h), next_cache, next_mask
