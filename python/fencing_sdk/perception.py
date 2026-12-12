"""Opponent-only human perception delay buffers (60 Hz single-agent & 15 Hz vectorized batch).

Design principles (v10):
- **0 ms (instant):** Own proprioception (`my_piste_x`, `my_vx`, `my_com_offset`, `my_footwork_code`,
  `my_action_cooldown`, `my_arm_ext`, `my_line`, `my_wrist_*`, `my_blade_pts`, `my_stance`,
  `my_stamina`, `my_tip_vel`, `my_momentum`), match phase, scoreboard, clock, and static bout facts
  (`weapon`, `same_handed`, `my_height_norm`, `opp_height_norm`).
- **~67 ms tactile (*sentiment du fer*):** `4` ticks @ 60 Hz = `1` step @ 15 Hz on blade-contact /
  pressure channels (`corps_a_corps_ratio`, `my_bind_loss`, `opp_bind_loss`).
- **~133 ms visual opponent perception** (+ 1 step motor = ~167-200 ms total visual-to-action latency):
  `8` ticks @ 60 Hz = `2` steps @ 15 Hz on opponent visual kinematics, blade, posture, and RoW
  (`distance_m`, `closing_speed_mps`, `opp_com_offset`, `opp_footwork_code`, `opp_action_cooldown`,
  `opp_arm_ext`, `opp_line`, `opp_blade_pts`, `row_owner`, `row_reason`, `opp_stance`, `opp_tip_vel`,
  `opp_hand_pos`, `opp_momentum`).
- Both single-agent (60 Hz) and batch (15 Hz) buffers flush cleanly on episode/touch reset so stale
  pre-touch opponent observations never bleed across "Fence!" starts.
"""

from __future__ import annotations

import numpy as np


# Exact 71-d observation channel masks (see fencing_sdk/obs.py)
VISUAL_OPP_IDX = np.array(
    [
        0, 1,                           # distance_m, closing_speed_mps
        9, 10, 11, 12, 13,              # opp_com, opp_fw, opp_cd, opp_arm, opp_line
        30, 31, 32, 33, 34, 35,         # opp_blade_pts (1/4, 2/4)
        36, 37, 38, 39, 40, 41,         # opp_blade_pts (3/4, tip)
        43, 48,                         # row_owner, row_reason
        54,                             # opp_stance
        58, 59, 60,                     # opp_tip_vel
        61, 62, 63,                     # opp_hand_pos
        70,                             # opp_momentum
    ],
    dtype=np.int64,
)

TACTILE_IDX = np.array(
    [
        44,                             # corps_a_corps_ratio
        49, 50,                         # my_bind_loss, opp_bind_loss
    ],
    dtype=np.int64,
)

# Defaults matching 133.3 ms visual + 66.7 ms tactile at both 60 Hz and 15 Hz (frame_skip=4)
DEFAULT_VISUAL_DELAY_TICKS_60HZ = 8
DEFAULT_TACTILE_DELAY_TICKS_60HZ = 4
DEFAULT_VISUAL_DELAY_STEPS_15HZ = 2
DEFAULT_TACTILE_DELAY_STEPS_15HZ = 1

# Depth-axis indices in opponent keypoints (opp_blade_pts x: 30,33,36,39; opp_hand x: 61)
_OPP_DEPTH_X_IDX = np.array([30, 33, 36, 39, 61], dtype=np.int64)
_OPP_BLADE_SLICE = slice(30, 42)
_OPP_TIP_VEL_SLICE = slice(58, 61)


def is_opp_tip_occluded_batch(obs: np.ndarray) -> np.ndarray:
    """Vectorized `(N,)` bool: True when opponent's blade tip is visually occluded/concealed.

    Triggered when opponent's arm is non-extended (`opp_arm_ext < 0.48`) AND the tip is either
    tucked behind/beside the lead shoulder (high-line absence `tip_y > 0.24` or pulled back
    `tip_x > hand_x - 0.18` or angled wide `|tip_z - hand_z| > 0.22`), while NOT in blade contact.
    """
    opp_arm = obs[:, 12]
    tactile = (obs[:, 49] > 0.03) | (obs[:, 50] > 0.03)
    hand_x = obs[:, 61]
    hand_z = obs[:, 63]
    tip_x = obs[:, 39]
    tip_y = obs[:, 40]
    tip_z = obs[:, 41]
    concealed_pose = (
        (tip_x > hand_x - 0.18)
        | (tip_y > 0.24)
        | (np.abs(tip_z - hand_z) > 0.22)
    )
    return (opp_arm < 0.48) & concealed_pose & (~tactile)


def apply_perspective_2d_batch(
    obs_vis: np.ndarray,
    depth_err: np.ndarray,
    last_seen_blade: np.ndarray,
    rng: np.random.Generator,
    rho: float = 0.80,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Applies v11 egocentric 2D perspective projection + d^2 depth noise + occlusion in-place on a copy.

    Physics & human perception model:
      1. Tactile rangefinder (*sentiment du fer*): when delayed `my_bind_loss` or `opp_bind_loss` > 0.03,
         depth uncertainty collapses to +/-2 cm!
      2. Binocular depth noise scales quadratically with distance: `sigma_d = 0.018 * d^2` (AR(1) smoothed
         with `rho=0.80` so it persists across frames rather than averaging out instantaneously).
      3. Stance-height optical loom bias: shifting `opp_stance` (HIGH=-1 .. DUCK=+1) subtly alters
         apparent vertical angular size, biasing visual distance estimate by `-0.07 * opp_stance` meters.
      4. 2D perspective foreshortening: lateral/vertical angular coords `(dy/d, dz/d)` stay crisp, while
         depth along sightline (`dx`) carries `depth_err` + extra foreshortening noise when the opponent's
         blade points straight along the sightline (`|v_yz|/|v|` small) or arm is tucked.
      5. High-line / shoulder occlusion: when `is_opp_tip_occluded_batch` fires, opponent blade keypoints
         freeze at `last_seen_blade` and decay gently toward the opponent's shoulder silhouette, and
         `opp_tip_vel` is masked out (0) until the blade emerges.
    """
    out = obs_vis.copy()
    n = out.shape[0]
    d = np.clip(out[:, 0] * 7.0, 0.35, 7.0)
    tactile = (out[:, 49] > 0.03) | (out[:, 50] > 0.03)

    # 1. Distance-scaled AR(1) depth noise (collapses on tactile blade contact)
    sigma_d = np.where(tactile, 0.02, 0.018 * (d * d))
    innov_scale = np.sqrt(max(1.0 - rho * rho, 1e-6))
    new_depth_err = rho * depth_err + innov_scale * sigma_d * rng.standard_normal(n).astype(np.float32)
    # Clamp tactile error immediately on blade contact
    new_depth_err = np.where(tactile, np.clip(new_depth_err, -0.03, 0.03), np.clip(new_depth_err, -0.45, 0.45))

    # 2. Stance-height optical loom bias (HIGH=-1 -> looks slightly closer; DUCK=+1 -> looks slightly further)
    opp_stance = out[:, 54] if out.shape[1] > 54 else np.zeros(n, dtype=np.float32)
    loom_bias = np.where(tactile, 0.0, 0.065 * opp_stance)
    total_d_err = new_depth_err + loom_bias

    # Apply to perceived distance & closing speed
    d_perc = np.clip(d + total_d_err, 0.25, 7.0)
    out[:, 0] = d_perc / 7.0
    # Closing speed gets proportional optical-flow noise (smaller when close or in contact)
    spd_sigma = np.where(tactile, 0.05, 0.08 * d)
    out[:, 1] = np.clip(out[:, 1] + (spd_sigma * rng.standard_normal(n).astype(np.float32)) / 5.0, -2.0, 2.0)

    # 3. 2D perspective scaling + foreshortening on opponent blade & hand depth
    scale_ratio = d_perc / d  # keeps 2D angular projection (dy/d, dz/d) invariant!
    # Foreshortening factor: how aligned opponent blade is with the sightline (1 = straight at/away, 0 = broadside)
    bx = out[:, 39] - out[:, 61]
    by = out[:, 40] - out[:, 62]
    bz = out[:, 41] - out[:, 63]
    b_len = np.sqrt(bx * bx + by * by + bz * bz) + 1e-5
    foreshort = np.clip(np.abs(bx) / b_len, 0.0, 1.0)
    fs_noise = np.where(tactile, 0.0, 0.12 * foreshort * rng.standard_normal(n).astype(np.float32))

    for col in (30, 33, 36, 39):
        out[:, col] = out[:, col] + total_d_err + fs_noise
    out[:, 61] = out[:, 61] + total_d_err
    # Scale lateral/vertical coords gently by apparent distance ratio so 2D angular projection is preserved
    for col in (31, 32, 34, 35, 37, 38, 40, 41, 62, 63):
        out[:, col] = out[:, col] * scale_ratio

    # Foreshortening ambiguity on opp_arm_ext when not in contact
    arm_noise = np.where(tactile, 0.0, (0.06 + 0.10 * foreshort) * rng.standard_normal(n).astype(np.float32))
    out[:, 12] = np.clip(out[:, 12] + arm_noise, 0.0, 1.0)

    # 4. High-line / shoulder occlusion
    occluded = is_opp_tip_occluded_batch(obs_vis)
    new_last_seen = last_seen_blade.copy()
    vis_mask = ~occluded
    if np.any(vis_mask):
        new_last_seen[vis_mask] = out[vis_mask, _OPP_BLADE_SLICE]
    if np.any(occluded):
        # Decay frozen last-seen blade gently toward opponent hand/shoulder silhouette
        hand_rep = np.tile(out[occluded, 61:64], (1, 4))
        new_last_seen[occluded] = 0.85 * new_last_seen[occluded] + 0.15 * hand_rep
        out[occluded, _OPP_BLADE_SLICE] = new_last_seen[occluded]
        out[occluded, _OPP_TIP_VEL_SLICE] = 0.0
        # Arm extension is also harder to read while occluded behind shoulder
        out[occluded, 12] = np.minimum(out[occluded, 12], 0.20)

    return out, new_depth_err.astype(np.float32), new_last_seen, occluded


class PerceptionDelayBuffer:
    """Single-agent 60 Hz ring buffer for `FencerAgent.act_raw()`."""

    def __init__(
        self,
        visual_delay_ticks: int = DEFAULT_VISUAL_DELAY_TICKS_60HZ,
        tactile_delay_ticks: int = DEFAULT_TACTILE_DELAY_TICKS_60HZ,
        perspective_2d: bool = False,
        seed: int = 0,
    ) -> None:
        self.visual_delay = max(0, int(visual_delay_ticks))
        self.tactile_delay = max(0, int(tactile_delay_ticks))
        self.perspective_2d = bool(perspective_2d)
        self._cap = max(self.visual_delay, self.tactile_delay) + 1
        self._buf: np.ndarray | None = None
        self._head: int = 0
        self._initialized: bool = False
        self._rng = np.random.default_rng(seed)
        self._depth_err = np.zeros(1, dtype=np.float32)
        self._last_seen_blade = np.zeros((1, 12), dtype=np.float32)

    def reset(self, seed: int | None = None) -> None:
        self._initialized = False
        self._head = 0
        self._depth_err.fill(0.0)
        self._last_seen_blade.fill(0.0)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def flush(self, raw_obs: np.ndarray) -> np.ndarray:
        """Fills the ring buffer with `raw_obs` (used on bout reset and 'Fence!' touch starts)."""
        obs = np.asarray(raw_obs, dtype=np.float32)
        if self._buf is None or self._buf.shape[1] != obs.shape[0]:
            self._buf = np.empty((self._cap, obs.shape[0]), dtype=np.float32)
        self._buf[:] = obs
        self._head = 0
        self._initialized = True
        self._depth_err.fill(0.0)
        if obs.shape[0] >= 42:
            self._last_seen_blade[0] = obs[_OPP_BLADE_SLICE]
        return obs.copy()

    def push_and_get(self, raw_obs: np.ndarray) -> np.ndarray:
        """Pushes current `raw_obs` and returns perceived obs with delayed opponent & tactile slices."""
        if self.visual_delay == 0 and self.tactile_delay == 0 and not self.perspective_2d:
            return np.asarray(raw_obs, dtype=np.float32)
        obs = np.asarray(raw_obs, dtype=np.float32)
        if not self._initialized or self._buf is None or self._buf.shape[1] != obs.shape[0]:
            return self.flush(obs)

        self._head = (self._head + 1) % self._cap
        self._buf[self._head] = obs

        out = obs.copy()
        d = obs.shape[0]
        if self.visual_delay > 0:
            vis_slot = (self._head - self.visual_delay) % self._cap
            v_idx = VISUAL_OPP_IDX[VISUAL_OPP_IDX < d]
            out[v_idx] = self._buf[vis_slot, v_idx]
        if self.tactile_delay > 0:
            tac_slot = (self._head - self.tactile_delay) % self._cap
            t_idx = TACTILE_IDX[TACTILE_IDX < d]
            out[t_idx] = self._buf[tac_slot, t_idx]
        if self.perspective_2d and d >= 64:
            # 60 Hz AR(1) rho=0.945 matches 15 Hz rho=0.80 (0.945^4 ~= 0.80)
            p_out, self._depth_err, self._last_seen_blade, _ = apply_perspective_2d_batch(
                out[None, :], self._depth_err, self._last_seen_blade, self._rng, rho=0.945
            )
            out = p_out[0]
        return out


class BatchPerceptionDelayBuffer:
    """Vectorized `(N, OBS_DIM)` ring buffer for 15 Hz RL training (Tier-1, Tier-2, Tier-3)."""

    def __init__(
        self,
        num_envs: int,
        obs_dim: int = 71,
        visual_delay_steps: int = DEFAULT_VISUAL_DELAY_STEPS_15HZ,
        tactile_delay_steps: int = DEFAULT_TACTILE_DELAY_STEPS_15HZ,
        perspective_2d: bool = False,
        seed: int = 1101,
    ) -> None:
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.visual_delay = max(0, int(visual_delay_steps))
        self.tactile_delay = max(0, int(tactile_delay_steps))
        self.perspective_2d = bool(perspective_2d)
        self._cap = max(self.visual_delay, self.tactile_delay) + 1
        self._buf = np.zeros((self._cap, self.num_envs, self.obs_dim), dtype=np.float32)
        self._head = 0
        self._initialized = False
        self._vis_idx = VISUAL_OPP_IDX[VISUAL_OPP_IDX < self.obs_dim]
        self._tac_idx = TACTILE_IDX[TACTILE_IDX < self.obs_dim]
        self._rng = np.random.default_rng(seed)
        self._depth_err = np.zeros(self.num_envs, dtype=np.float32)
        self._last_seen_blade = np.zeros((self.num_envs, 12), dtype=np.float32)
        self.last_occluded = np.zeros(self.num_envs, dtype=bool)

    def reset_all(self, raw_obs: np.ndarray) -> np.ndarray:
        """Flushes all `N` slots with `raw_obs` (shape `(N, D)`)."""
        obs = np.asarray(raw_obs, dtype=np.float32)
        self._buf[:] = obs[None, :, :]
        self._head = 0
        self._initialized = True
        self._depth_err.fill(0.0)
        if obs.shape[1] >= 42:
            self._last_seen_blade[:] = obs[:, _OPP_BLADE_SLICE]
        self.last_occluded.fill(False)
        return obs.copy()

    def reset_slots(self, mask: np.ndarray, raw_obs: np.ndarray) -> None:
        """Flushes only masked env slots (e.g. after episode done or new touch 'Fence!')."""
        if not np.any(mask):
            return
        obs = np.asarray(raw_obs, dtype=np.float32)
        self._buf[:, mask, :] = obs[None, mask, :]
        self._depth_err[mask] = 0.0
        if obs.shape[1] >= 42:
            self._last_seen_blade[mask] = obs[mask, _OPP_BLADE_SLICE]
        self.last_occluded[mask] = False

    def push_and_get(
        self,
        raw_obs: np.ndarray,
        reset_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Pushes `(N, D)` `raw_obs`, flushes any `reset_mask` slots, and returns perceived `(N, D)`."""
        obs = np.asarray(raw_obs, dtype=np.float32)
        if self.visual_delay == 0 and self.tactile_delay == 0 and not self.perspective_2d:
            return obs.copy()
        if not self._initialized:
            return self.reset_all(obs)

        self._head = (self._head + 1) % self._cap
        self._buf[self._head] = obs
        if reset_mask is not None and np.any(reset_mask):
            self._buf[:, reset_mask, :] = obs[None, reset_mask, :]
            self._depth_err[reset_mask] = 0.0
            if obs.shape[1] >= 42:
                self._last_seen_blade[reset_mask] = obs[reset_mask, _OPP_BLADE_SLICE]
            self.last_occluded[reset_mask] = False

        out = obs.copy()
        if self.visual_delay > 0:
            vis_slot = (self._head - self.visual_delay) % self._cap
            out[:, self._vis_idx] = self._buf[vis_slot][:, self._vis_idx]
        if self.tactile_delay > 0:
            tac_slot = (self._head - self.tactile_delay) % self._cap
            out[:, self._tac_idx] = self._buf[tac_slot][:, self._tac_idx]
        if self.perspective_2d and obs.shape[1] >= 64:
            out, self._depth_err, self._last_seen_blade, self.last_occluded = apply_perspective_2d_batch(
                out, self._depth_err, self._last_seen_blade, self._rng, rho=0.80
            )
        return out
