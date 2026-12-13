"""Shared MultiSkillGRU, Kinematic Perception, Recurrent PPO Trainer, and Export Utilities."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import time
import numpy as np
import torch
import torch.nn as nn
import sim_py

OBS_DIM = int(sim_py.OBS_DIM)  # 67
KIN_DIM = 9
AUG_OBS_DIM = OBS_DIM + KIN_DIM  # 76
WEAPON_TO_IDX = {"epee": 0, "foil": 1, "sabre": 2}


@dataclass
class TrainConfig:
    group_name: str = "group_a"
    seed: int = 42
    num_envs: int = 256
    frame_skip: int = 4              # 15 Hz decision rate (matches 15 aps tournament limiter)
    blade_segments: int = 4
    rollout_steps: int = 64
    total_updates: int = 5000
    hidden_dim: int = 192
    goal_dim: int = 6
    lr: float = 3e-4
    min_lr: float = 3e-5
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_coef: float = 0.20
    vf_coef: float = 0.50
    ent_coef_disc: float = 0.012
    ent_coef_cont: float = 0.005
    max_grad_norm: float = 0.5
    ppo_epochs: int = 4
    num_minibatches: int = 4
    grad_window: int = 200
    grad_threshold: float = 0.85
    log_interval: int = 20
    save_interval: int = 200
    device: str = "auto"             # "auto", "cuda", "mps", or "cpu"
    ckpt_dir: str = "checkpoints"
    warm_start_from: str = ""        # Optional prior latest.pt (auto-expands skill_oh & head_value)
    num_fw: int = 6                  # 6 (v0..v9.2) or 7 (v10+ with Footwork.LEAP = 6)
    visual_delay_steps: int = 0      # v10+: opponent visual perception delay in 15 Hz steps (2 = 133 ms)
    tactile_delay_steps: int = 0     # v10+: blade-feel tactile delay in 15 Hz steps (1 = 67 ms)
    perspective_2d: bool = False     # v11+: egocentric 2D perspective + d^2 depth noise + occlusion
    asymmetric_critic: bool = False  # v11+: privileged 0ms true-3D critic during PPO (discarded at inference)


@dataclass(frozen=True)
class SkillSpec:
    local_id: int
    global_id: int
    name: str
    weapons: tuple[str, ...]
    max_steps: int
    init_dist_range: tuple[float, float]
    goal_names: tuple[str, ...]


def compute_kinematic_features(
    obs: np.ndarray,
    prev_obs: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Augments `(N, 67)` ego obs with 9 kinematic perception features -> `(N, 76)`."""
    my_vx = obs[:, 3] * 5.0
    d_arm = (obs[:, 7] - prev_obs[:, 7]) / max(dt, 1e-4)
    hilt_vx = my_vx + d_arm * 0.55

    my_tip_vel = obs[:, 55:58] * 15.0
    opp_tip_vel = obs[:, 58:61] * 15.0

    hand_rel_vel = my_tip_vel.copy()
    hand_rel_vel[:, 0] -= hilt_vx
    hand_rel_vel /= 15.0

    threat_rel_vel = opp_tip_vel.copy()
    threat_rel_vel[:, 0] -= my_vx
    threat_rel_vel /= 15.0

    opp_tip_pos = obs[:, 39:42]
    opp_tip_dist = np.linalg.norm(opp_tip_pos, axis=-1, keepdims=True)
    incoming_spd = -threat_rel_vel[:, 0:1]
    blade_gap = np.linalg.norm(obs[:, 21:24] - obs[:, 36:39], axis=-1, keepdims=True)

    return np.concatenate(
        [obs, hand_rel_vel, threat_rel_vel, opp_tip_dist, incoming_spd, blade_gap],
        axis=-1,
    ).astype(np.float32, copy=False)


def ortho_init(layer: nn.Module, gain: float = math.sqrt(2.0)) -> nn.Module:
    if isinstance(layer, nn.Linear):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.constant_(layer.bias, 0.0)
    return layer


def load_state_dict_expand_obs(model: nn.Module, state_dict: dict[str, torch.Tensor]) -> bool:
    """Load `state_dict` into `model`, seamlessly expanding input layers if `OBS_DIM` grew (e.g. v6 69 -> v7 71).

    Because feature vectors are laid out as `[raw_obs (0..OBS_DIM), kin_9, extra...]`, new observation columns
    are inserted at `insert_at = OBS_DIM - delta` (zero-padded for Linear weights & LayerNorm bias, ones for
    LayerNorm weight) so all existing kinematic/weapon/skill/goal columns remain 100% aligned.
    Returns True if any parameter tensor was expanded.
    """
    model_sd = model.state_dict()
    expanded = False
    adapted: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k in model_sd and v.shape != model_sd[k].shape:
            if k.startswith("critic_net."):
                # Re-initialize privileged critic cleanly when skill count changes
                adapted[k] = model_sd[k].clone().to(device=v.device, dtype=v.dtype)
                expanded = True
                continue
            target = model_sd[k]
            if v.ndim == 2 and target.ndim == 2 and v.shape[0] == target.shape[0] and v.shape[1] < target.shape[1]:
                delta = target.shape[1] - v.shape[1]
                insert_at = max(0, OBS_DIM - delta)
                new_t = torch.zeros_like(target, device=v.device, dtype=v.dtype)
                new_t[:, :insert_at] = v[:, :insert_at]
                new_t[:, insert_at + delta :] = v[:, insert_at:]
                adapted[k] = new_t
                expanded = True
                continue
            if v.ndim == 1 and target.ndim == 1 and v.shape[0] < target.shape[0]:
                delta = target.shape[0] - v.shape[0]
                insert_at = max(0, OBS_DIM - delta)
                fill_val = 1.0 if k.endswith(".weight") else 0.0
                new_t = torch.full_like(target, fill_val, device=v.device, dtype=v.dtype)
                new_t[:insert_at] = v[:insert_at]
                new_t[insert_at + delta :] = v[insert_at:]
                adapted[k] = new_t
                expanded = True
                continue
        adapted[k] = v
    model.load_state_dict(adapted)
    return expanded


def load_state_dict_expand_skills(
    model: nn.Module,
    state_dict: dict[str, torch.Tensor],
    insert_at: int,
) -> bool:
    """Load `state_dict` into `model`, expanding `skill_oh` input columns at `insert_at` AND
    per-skill output rows (`head_value`) when `num_skills` grows (e.g. v7 8/13/16 -> v8 11/16/19,
    or Tier-2 Tactics 8 -> 12). Existing weights are preserved identically; new slices stay zero/init.
    """
    model_sd = model.state_dict()
    expanded = False
    adapted: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        if k in model_sd and v.shape != model_sd[k].shape:
            if k.startswith("critic_net."):
                # Re-initialize privileged critic cleanly when skill count changes
                adapted[k] = model_sd[k].clone().to(device=v.device, dtype=v.dtype)
                expanded = True
                continue
            target = model_sd[k]
            # Input column expansion (2D Linear.weight: [out, old_in] -> [out, new_in])
            if v.ndim == 2 and target.ndim == 2 and v.shape[0] == target.shape[0] and v.shape[1] < target.shape[1]:
                delta = target.shape[1] - v.shape[1]
                new_t = torch.zeros_like(target, device=v.device, dtype=v.dtype)
                new_t[:, :insert_at] = v[:, :insert_at]
                new_t[:, insert_at + delta :] = v[:, insert_at:]
                adapted[k] = new_t
                expanded = True
                continue
            # Output row expansion (2D head_value.weight: [old_sk, H] -> [new_sk, H])
            if v.ndim == 2 and target.ndim == 2 and v.shape[1] == target.shape[1] and v.shape[0] < target.shape[0]:
                new_t = target.clone().to(device=v.device, dtype=v.dtype)
                new_t[: v.shape[0], :] = v
                adapted[k] = new_t
                expanded = True
                continue
            # 1D LayerNorm input expansion OR 1D head_value.bias expansion
            if v.ndim == 1 and target.ndim == 1 and v.shape[0] < target.shape[0]:
                if "head_" in k:
                    new_t = target.clone().to(device=v.device, dtype=v.dtype)
                    new_t[: v.shape[0]] = v
                else:
                    delta = target.shape[0] - v.shape[0]
                    fill_val = 1.0 if k.endswith(".weight") else 0.0
                    new_t = torch.full_like(target, fill_val, device=v.device, dtype=v.dtype)
                    new_t[:insert_at] = v[:insert_at]
                    new_t[insert_at + delta :] = v[insert_at:]
                adapted[k] = new_t
                expanded = True
                continue
        adapted[k] = v
    model.load_state_dict(adapted, strict=False)
    return expanded


class MultiSkillGRU(nn.Module):
    """Goal-conditioned multi-skill recurrent policy with exact 6D `sim-core` hybrid heads."""

    def __init__(
        self,
        in_dim: int,
        num_skills: int,
        hidden_dim: int = 192,
        num_fw: int = 6,
        asymmetric_critic: bool = False,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_skills = num_skills
        self.hidden_dim = hidden_dim
        self.num_fw = num_fw
        self.asymmetric_critic = bool(asymmetric_critic)

        self.encoder = nn.Sequential(
            nn.LayerNorm(in_dim),
            ortho_init(nn.Linear(in_dim, hidden_dim)),
            nn.SiLU(),
            ortho_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=False)
        for name, p in self.gru.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p)
            elif "bias" in name:
                nn.init.constant_(p, 0.0)

        self.head_fw = ortho_init(nn.Linear(hidden_dim, num_fw), gain=0.01)
        self.head_arm = ortho_init(nn.Linear(hidden_dim, 3), gain=0.01)
        self.head_line = ortho_init(nn.Linear(hidden_dim, 8), gain=0.01)
        self.head_stance = ortho_init(nn.Linear(hidden_dim, 4), gain=0.01)
        self.head_wrist_mean = ortho_init(nn.Linear(hidden_dim, 2), gain=0.01)
        self.wrist_log_std = nn.Parameter(torch.full((2,), -0.5))
        self.head_value = ortho_init(nn.Linear(hidden_dim, num_skills), gain=1.0)
        if self.asymmetric_critic:
            # v11 Asymmetric Privileged Critic: sees 0ms true-3D ground truth + detached actor GRU state
            self.critic_net = nn.Sequential(
                nn.LayerNorm(in_dim + hidden_dim),
                ortho_init(nn.Linear(in_dim + hidden_dim, hidden_dim)),
                nn.SiLU(),
                ortho_init(nn.Linear(hidden_dim, hidden_dim)),
                nn.SiLU(),
                ortho_init(nn.Linear(hidden_dim, num_skills), gain=1.0),
            )
        else:
            self.critic_net = None

    def _heads(
        self,
        h: torch.Tensor,
        is_sabre: torch.Tensor,
        skill_ids: torch.Tensor,
        x_priv: torch.Tensor | None = None,
    ):
        fw_logits = self.head_fw(h)
        if is_sabre.any():
            fw_logits = fw_logits.clone()
            fw_logits[..., 5] = fw_logits[..., 5].masked_fill(is_sabre, -1e9)
        arm_logits = self.head_arm(h)
        line_logits = self.head_line(h)
        stance_logits = self.head_stance(h)
        wrist_mean = torch.tanh(self.head_wrist_mean(h))
        wrist_std = torch.exp(self.wrist_log_std.clamp(-3.0, 0.5)).expand_as(wrist_mean)
        if self.critic_net is not None and x_priv is not None:
            vals_all = self.critic_net(torch.cat([h.detach(), x_priv], dim=-1))
        else:
            vals_all = self.head_value(h)
        values = vals_all.gather(-1, skill_ids.unsqueeze(-1)).squeeze(-1)
        return fw_logits, arm_logits, line_logits, stance_logits, wrist_mean, wrist_std, values

    @torch.no_grad()
    def act_step(
        self,
        x: torch.Tensor,
        h_state: torch.Tensor,
        is_sabre: torch.Tensor,
        skill_ids: torch.Tensor,
        deterministic: bool = False,
        x_priv: torch.Tensor | None = None,
    ):
        emb = self.encoder(x).unsqueeze(0)
        gru_out, next_h = self.gru(emb, h_state)
        h = gru_out.squeeze(0)
        fw_l, arm_l, line_l, st_l, w_mean, w_std, val = self._heads(h, is_sabre, skill_ids, x_priv=x_priv)

        d_fw = torch.distributions.Categorical(logits=fw_l)
        d_arm = torch.distributions.Categorical(logits=arm_l)
        d_line = torch.distributions.Categorical(logits=line_l)
        d_st = torch.distributions.Categorical(logits=st_l)
        d_w = torch.distributions.Normal(w_mean, w_std)

        if deterministic:
            fw, arm, line, st, wrist = fw_l.argmax(-1), arm_l.argmax(-1), line_l.argmax(-1), st_l.argmax(-1), w_mean
        else:
            fw, arm, line, st = d_fw.sample(), d_arm.sample(), d_line.sample(), d_st.sample()
            wrist = d_w.sample().clamp(-1.0, 1.0)

        logp = (
            d_fw.log_prob(fw)
            + d_arm.log_prob(arm)
            + d_line.log_prob(line)
            + d_st.log_prob(st)
            + d_w.log_prob(wrist).sum(-1)
        )
        act_6d = torch.stack([fw.float(), arm.float(), line.float(), wrist[:, 0], wrist[:, 1], st.float()], dim=-1)
        return act_6d, logp, val, next_h

    def evaluate_chunks(
        self,
        x_seq: torch.Tensor,        # (L, B, in_dim)
        h0: torch.Tensor,           # (1, B, hidden)
        act_seq: torch.Tensor,      # (L, B, 6)
        is_sabre: torch.Tensor,     # (L, B) bool
        skill_ids: torch.Tensor,    # (L, B) long
        x_priv_seq: torch.Tensor | None = None,
    ):
        """Single fused multi-step GRU forward pass over `(L, B)` BPTT chunks (3-6x faster)."""
        emb = self.encoder(x_seq)
        gru_out, _ = self.gru(emb, h0)

        fw_l, arm_l, line_l, st_l, w_mean, w_std, val = self._heads(gru_out, is_sabre, skill_ids, x_priv=x_priv_seq)
        d_fw = torch.distributions.Categorical(logits=fw_l)
        d_arm = torch.distributions.Categorical(logits=arm_l)
        d_line = torch.distributions.Categorical(logits=line_l)
        d_st = torch.distributions.Categorical(logits=st_l)
        d_w = torch.distributions.Normal(w_mean, w_std)

        logp = (
            d_fw.log_prob(act_seq[..., 0].long())
            + d_arm.log_prob(act_seq[..., 1].long())
            + d_line.log_prob(act_seq[..., 2].long())
            + d_st.log_prob(act_seq[..., 5].long())
            + d_w.log_prob(act_seq[..., 3:5]).sum(-1)
        )
        ent_disc = d_fw.entropy() + d_arm.entropy() + d_line.entropy() + d_st.entropy()
        ent_cont = d_w.entropy().sum(-1)
        return logp, ent_disc, ent_cont, val


class DeterministicInferenceWrapper(nn.Module):
    """Exportable deterministic inference wrapper: `(x, h_in, is_sabre) -> (action_6d, h_out)`."""

    def __init__(self, policy: MultiSkillGRU) -> None:
        super().__init__()
        self.encoder = policy.encoder
        self.gru = policy.gru
        self.head_fw = policy.head_fw
        self.head_arm = policy.head_arm
        self.head_line = policy.head_line
        self.head_stance = policy.head_stance
        self.head_wrist_mean = policy.head_wrist_mean

    def forward(self, x: torch.Tensor, h_in: torch.Tensor, is_sabre: torch.Tensor):
        emb = self.encoder(x).unsqueeze(0)
        gru_out, h_out = self.gru(emb, h_in)
        h = gru_out.squeeze(0)
        fw_logits = self.head_fw(h)
        mask = is_sabre.unsqueeze(-1) & (torch.arange(fw_logits.shape[-1], device=x.device) == 5)
        fw_logits = fw_logits.masked_fill(mask, -1e9)
        fw = fw_logits.argmax(-1).float()
        arm = self.head_arm(h).argmax(-1).float()
        line = self.head_line(h).argmax(-1).float()
        stance = self.head_stance(h).argmax(-1).float()
        wrist = torch.tanh(self.head_wrist_mean(h))
        action_6d = torch.stack([fw, arm, line, wrist[:, 0], wrist[:, 1], stance], dim=-1)
        return action_6d, h_out


def select_devices(pref: str) -> tuple[torch.device, torch.device]:
    """Returns `(rollout_device, train_device)`.

    On Apple Silicon (`auto`), uses **hybrid CPU rollout + MPS GPU training**:
    CPU avoids Metal kernel launch overhead during 1-step `act_step()`, while MPS
    accelerates batched fused 16-step BPTT updates.
    """
    if pref == "auto":
        if torch.cuda.is_available():
            d = torch.device("cuda")
            return d, d
        if torch.backends.mps.is_available():
            return torch.device("cpu"), torch.device("mps")
        d = torch.device("cpu")
        return d, d
    d = torch.device(pref)
    return d, d


def export_checkpoint(
    policy: MultiSkillGRU,
    cfg: TrainConfig,
    skills: list[SkillSpec],
    policy_in_dim: int,
    ckpt_dir: Path,
) -> None:
    policy.eval()
    wrapper = DeterministicInferenceWrapper(policy).cpu().eval()
    dummy_x = torch.zeros(1, policy_in_dim)
    dummy_h = torch.zeros(1, 1, cfg.hidden_dim)
    dummy_sabre = torch.zeros(1, dtype=torch.bool)

    ts_path = ckpt_dir / f"{cfg.group_name}_policy.ts.pt"
    torch.jit.trace(wrapper, (dummy_x, dummy_h, dummy_sabre)).save(str(ts_path))

    meta = {
        "group": cfg.group_name,
        "obs_dim": OBS_DIM,
        "aug_obs_dim": AUG_OBS_DIM,
        "policy_in_dim": policy_in_dim,
        "hidden_dim": cfg.hidden_dim,
        "num_fw": cfg.num_fw,
        "visual_delay_steps": cfg.visual_delay_steps,
        "tactile_delay_steps": cfg.tactile_delay_steps,
        "perspective_2d": cfg.perspective_2d,
        "asymmetric_critic": cfg.asymmetric_critic,
        "frame_skip": cfg.frame_skip,
        "blade_segments": cfg.blade_segments,
        "skills": [
            {
                "local_id": s.local_id,
                "global_id": s.global_id,
                "name": s.name,
                "weapons": list(s.weapons),
                "goal_names": list(s.goal_names),
            }
            for s in skills
        ],
    }
    meta_path = ckpt_dir / f"{cfg.group_name}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Exported frozen TorchScript -> {ts_path}")
    print(f"Exported metadata           -> {meta_path}")


def run_training(env, skills: list[SkillSpec], cfg: TrainConfig) -> None:
    """Runs Recurrent PPO with fused 16-step BPTT, hybrid CPU/MPS execution, and auto-resume."""
    # Prevent PyTorch OpenMP threads from fighting with Rayon's physics threadpool
    torch.set_num_threads(1)

    rollout_dev, train_dev = select_devices(cfg.device)
    hybrid = rollout_dev != train_dev
    use_cuda_amp = train_dev.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if (use_cuda_amp and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda_amp else torch.float32)
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    num_skills = len(skills)
    policy_in_dim = AUG_OBS_DIM + 3 + num_skills + cfg.goal_dim
    ckpt_dir = Path(cfg.ckpt_dir) / cfg.group_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    policy = MultiSkillGRU(
        policy_in_dim, num_skills, hidden_dim=cfg.hidden_dim, num_fw=cfg.num_fw, asymmetric_critic=cfg.asymmetric_critic
    ).to(train_dev)
    rollout_policy = (
        MultiSkillGRU(
            policy_in_dim, num_skills, hidden_dim=cfg.hidden_dim, num_fw=cfg.num_fw, asymmetric_critic=cfg.asymmetric_critic
        ).to(rollout_dev)
        if hybrid
        else policy
    )
    optimizer = torch.optim.AdamW(policy.parameters(), lr=cfg.lr, eps=1e-5, weight_decay=1e-4)

    start_update = 0
    latest_ckpt = ckpt_dir / "latest.pt"
    if latest_ckpt.exists():
        ckpt = torch.load(latest_ckpt, map_location=train_dev, weights_only=False)
        policy.load_state_dict(ckpt["policy"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_update = int(ckpt["update"])
        env.difficulty = np.array(ckpt["difficulty"], dtype=np.float32)
        print(f"Resumed {cfg.group_name} from update {start_update} | difficulties={env.difficulty.tolist()}")
    elif cfg.warm_start_from:
        ws_p = Path(cfg.warm_start_from)
        if not ws_p.exists():
            raise FileNotFoundError(f"warm_start_from missing: {ws_p}")
        ckpt = torch.load(ws_p, map_location=train_dev, weights_only=False)
        old_in = int(ckpt["policy"]["encoder.1.weight"].shape[1])
        old_n_sk = old_in - (AUG_OBS_DIM + 3 + cfg.goal_dim)
        insert_at = AUG_OBS_DIM + 3 + old_n_sk
        exp = load_state_dict_expand_skills(policy, ckpt["policy"], insert_at=insert_at)
        tag = f" [expanded skills {old_n_sk}->{num_skills}]" if exp else ""
        print(f"Warm-started {cfg.group_name} from {ws_p} (prior upd={ckpt.get('update', '?')}){tag}")

    if hybrid:
        rollout_policy.load_state_dict(policy.state_dict())

    print(
        f"Training {cfg.group_name} ({num_skills} skills) | rollout={rollout_dev} train={train_dev} "
        f"amp={amp_dtype} | envs={cfg.num_envs} segs={cfg.blade_segments} hidden={cfg.hidden_dim} updates={cfg.total_updates}"
    )

    obs_np = env.reset_all()
    h_state = torch.zeros(1, cfg.num_envs, cfg.hidden_dim, device=rollout_dev)
    skill_ids_r = torch.as_tensor(env.slot_skill, dtype=torch.long, device=rollout_dev)
    is_sabre_r = torch.as_tensor(env.slot_weapon == 2, dtype=torch.bool, device=rollout_dev)
    prev_done_r = torch.zeros(cfg.num_envs, dtype=torch.float32, device=rollout_dev)

    T, N = cfg.rollout_steps, cfg.num_envs
    chunk_len = 16
    assert T % chunk_len == 0, f"rollout_steps ({T}) must be divisible by chunk_len ({chunk_len})"
    num_chunks = T // chunk_len

    use_priv = bool(cfg.asymmetric_critic and hasattr(env, "get_privileged_obs"))
    buf_obs = torch.zeros(T, N, policy_in_dim, device=rollout_dev)
    buf_priv_obs = torch.zeros(T, N, policy_in_dim, device=rollout_dev) if use_priv else None
    buf_act = torch.zeros(T, N, 6, device=rollout_dev)
    buf_logp = torch.zeros(T, N, device=rollout_dev)
    buf_rew = torch.zeros(T, N, device=rollout_dev)
    buf_done = torch.zeros(T, N, device=rollout_dev)
    buf_val = torch.zeros(T, N, device=rollout_dev)
    buf_chunk_h = torch.zeros(num_chunks, N, cfg.hidden_dim, device=rollout_dev)

    t_start = time.perf_counter()
    total_phys_frames = 0

    for update in range(start_update + 1, cfg.total_updates + 1):
        frac = 1.0 - (update - 1) / max(1, cfg.total_updates)
        lr_now = cfg.min_lr + 0.5 * (cfg.lr - cfg.min_lr) * (1.0 + math.cos(math.pi * (1.0 - frac)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        # 1. Collect rollout on rollout_dev (CPU on Apple Silicon = zero Metal launch latency)
        for t in range(T):
            obs_t = torch.as_tensor(obs_np, dtype=torch.float32, device=rollout_dev)
            buf_obs[t] = obs_t
            priv_t = None
            if use_priv and buf_priv_obs is not None:
                priv_t = torch.as_tensor(env.get_privileged_obs(), dtype=torch.float32, device=rollout_dev)
                buf_priv_obs[t] = priv_t
            h_state = h_state * (1.0 - prev_done_r.view(1, N, 1))
            if t % chunk_len == 0:
                buf_chunk_h[t // chunk_len] = h_state.squeeze(0)

            act_t, logp_t, val_t, h_state = rollout_policy.act_step(
                obs_t, h_state, is_sabre_r, skill_ids_r, x_priv=priv_t
            )
            buf_act[t] = act_t
            buf_logp[t] = logp_t
            buf_val[t] = val_t

            act_np = act_t.numpy() if rollout_dev.type == "cpu" else act_t.cpu().numpy()
            obs_np, rew_np, done_np, info = env.step(act_np)
            buf_rew[t] = torch.as_tensor(rew_np, dtype=torch.float32, device=rollout_dev)
            done_t = torch.as_tensor(done_np, dtype=torch.float32, device=rollout_dev)
            buf_done[t] = done_t
            prev_done_r = done_t
            total_phys_frames += N * cfg.frame_skip

        with torch.no_grad():
            obs_last = torch.as_tensor(obs_np, dtype=torch.float32, device=rollout_dev)
            priv_last = (
                torch.as_tensor(env.get_privileged_obs(), dtype=torch.float32, device=rollout_dev)
                if use_priv
                else None
            )
            h_last = h_state * (1.0 - prev_done_r.view(1, N, 1))
            _, _, last_val, _ = rollout_policy.act_step(obs_last, h_last, is_sabre_r, skill_ids_r, x_priv=priv_last)

        # 2. Compute GAE & per-skill advantage normalization on rollout_dev
        adv = torch.zeros(T, N, device=rollout_dev)
        gae = torch.zeros(N, device=rollout_dev)
        for t in reversed(range(T)):
            next_nonterm = 1.0 - buf_done[t]
            next_v = last_val if t == T - 1 else buf_val[t + 1]
            delta = buf_rew[t] + cfg.gamma * next_v * next_nonterm - buf_val[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterm * gae
            adv[t] = gae
        returns = adv + buf_val

        adv_norm = adv.clone()
        for sid in range(num_skills):
            m = skill_ids_r == sid
            if m.any():
                a_s = adv[:, m]
                adv_norm[:, m] = (a_s - a_s.mean()) / (a_s.std() + 1e-8)

        # 3. Reshape into (chunk_len, num_chunks * N) fused BPTT sequences and move ONCE to train_dev
        B_tot = num_chunks * N
        c_obs = buf_obs.view(num_chunks, chunk_len, N, policy_in_dim).permute(1, 0, 2, 3).reshape(chunk_len, B_tot, policy_in_dim).to(train_dev)
        c_priv = (
            buf_priv_obs.view(num_chunks, chunk_len, N, policy_in_dim).permute(1, 0, 2, 3).reshape(chunk_len, B_tot, policy_in_dim).to(train_dev)
            if (use_priv and buf_priv_obs is not None)
            else None
        )
        c_act = buf_act.view(num_chunks, chunk_len, N, 6).permute(1, 0, 2, 3).reshape(chunk_len, B_tot, 6).to(train_dev)
        c_logp = buf_logp.view(num_chunks, chunk_len, N).permute(1, 0, 2).reshape(chunk_len, B_tot).to(train_dev)
        c_adv = adv_norm.view(num_chunks, chunk_len, N).permute(1, 0, 2).reshape(chunk_len, B_tot).to(train_dev)
        c_ret = returns.view(num_chunks, chunk_len, N).permute(1, 0, 2).reshape(chunk_len, B_tot).to(train_dev)
        c_h0 = buf_chunk_h.reshape(1, B_tot, cfg.hidden_dim).to(train_dev)
        c_sab = is_sabre_r.unsqueeze(0).expand(num_chunks, N).reshape(1, B_tot).expand(chunk_len, B_tot).to(train_dev)
        c_sid = skill_ids_r.unsqueeze(0).expand(num_chunks, N).reshape(1, B_tot).expand(chunk_len, B_tot).to(train_dev)

        mb_size = B_tot // cfg.num_minibatches
        approx_kl = 0.0
        for _epoch in range(cfg.ppo_epochs):
            perm = torch.randperm(B_tot, device=train_dev)
            for start in range(0, B_tot, mb_size):
                idx = perm[start : start + mb_size]
                with torch.amp.autocast(
                    device_type=train_dev.type,
                    dtype=amp_dtype,
                    enabled=(use_cuda_amp and amp_dtype != torch.float32),
                ):
                    new_logp, ent_d, ent_c, new_val = policy.evaluate_chunks(
                        c_obs[:, idx],
                        c_h0[:, idx],
                        c_act[:, idx],
                        c_sab[:, idx],
                        c_sid[:, idx],
                        x_priv_seq=(c_priv[:, idx] if c_priv is not None else None),
                    )
                    log_ratio = new_logp - c_logp[:, idx]
                    ratio = log_ratio.exp()
                    mb_adv = c_adv[:, idx]

                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_loss = 0.5 * ((new_val - c_ret[:, idx]) ** 2).mean()
                    ent_loss = cfg.ent_coef_disc * ent_d.mean() + cfg.ent_coef_cont * ent_c.mean()
                    loss = pg_loss + cfg.vf_coef * v_loss - ent_loss

                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                approx_kl = float(((ratio - 1.0) - log_ratio).mean().item())

        if hybrid:
            rollout_policy.load_state_dict(policy.state_dict())

        if update % cfg.log_interval == 0 or update == 1:
            elapsed = time.perf_counter() - t_start
            fps = total_phys_frames / max(elapsed, 1e-6)
            ups = (update - start_update) / max(elapsed, 1e-6)
            mean_r = float(buf_rew.mean().item())
            sr_str = " | ".join(
                f"#{skills[i].global_id}:{info['success_rates'][i]*100:4.0f}%@{info['difficulties'][i]:.1f}"
                for i in range(num_skills)
            )
            print(
                f"[Upd {update:5d}/{cfg.total_updates}] {ups:.2f} upd/s | fps={fps:7,.0f} "
                f"kl={approx_kl:.4f} r={mean_r:+.3f} || {sr_str}",
                flush=True,
            )

        if update % cfg.save_interval == 0 or update == cfg.total_updates:
            torch.save(
                {
                    "update": update,
                    "policy": policy.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "difficulty": env.difficulty.tolist(),
                    "config": cfg.__dict__,
                },
                latest_ckpt,
            )

    export_checkpoint(policy, cfg, skills, policy_in_dim, ckpt_dir)
