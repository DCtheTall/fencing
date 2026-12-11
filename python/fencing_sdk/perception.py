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


class PerceptionDelayBuffer:
    """Single-agent 60 Hz ring buffer for `FencerAgent.act_raw()`."""

    def __init__(
        self,
        visual_delay_ticks: int = DEFAULT_VISUAL_DELAY_TICKS_60HZ,
        tactile_delay_ticks: int = DEFAULT_TACTILE_DELAY_TICKS_60HZ,
    ) -> None:
        self.visual_delay = max(0, int(visual_delay_ticks))
        self.tactile_delay = max(0, int(tactile_delay_ticks))
        self._cap = max(self.visual_delay, self.tactile_delay) + 1
        self._buf: np.ndarray | None = None
        self._head: int = 0
        self._initialized: bool = False

    def reset(self) -> None:
        self._initialized = False
        self._head = 0

    def flush(self, raw_obs: np.ndarray) -> np.ndarray:
        """Fills the ring buffer with `raw_obs` (used on bout reset and 'Fence!' touch starts)."""
        obs = np.asarray(raw_obs, dtype=np.float32)
        if self._buf is None or self._buf.shape[1] != obs.shape[0]:
            self._buf = np.empty((self._cap, obs.shape[0]), dtype=np.float32)
        self._buf[:] = obs
        self._head = 0
        self._initialized = True
        return obs.copy()

    def push_and_get(self, raw_obs: np.ndarray) -> np.ndarray:
        """Pushes current `raw_obs` and returns perceived obs with delayed opponent & tactile slices."""
        if self.visual_delay == 0 and self.tactile_delay == 0:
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
        return out


class BatchPerceptionDelayBuffer:
    """Vectorized `(N, OBS_DIM)` ring buffer for 15 Hz RL training (Tier-1, Tier-2, Tier-3)."""

    def __init__(
        self,
        num_envs: int,
        obs_dim: int = 71,
        visual_delay_steps: int = DEFAULT_VISUAL_DELAY_STEPS_15HZ,
        tactile_delay_steps: int = DEFAULT_TACTILE_DELAY_STEPS_15HZ,
    ) -> None:
        self.num_envs = int(num_envs)
        self.obs_dim = int(obs_dim)
        self.visual_delay = max(0, int(visual_delay_steps))
        self.tactile_delay = max(0, int(tactile_delay_steps))
        self._cap = max(self.visual_delay, self.tactile_delay) + 1
        self._buf = np.zeros((self._cap, self.num_envs, self.obs_dim), dtype=np.float32)
        self._head = 0
        self._initialized = False
        self._vis_idx = VISUAL_OPP_IDX[VISUAL_OPP_IDX < self.obs_dim]
        self._tac_idx = TACTILE_IDX[TACTILE_IDX < self.obs_dim]

    def reset_all(self, raw_obs: np.ndarray) -> np.ndarray:
        """Flushes all `N` slots with `raw_obs` (shape `(N, D)`)."""
        obs = np.asarray(raw_obs, dtype=np.float32)
        self._buf[:] = obs[None, :, :]
        self._head = 0
        self._initialized = True
        return obs.copy()

    def reset_slots(self, mask: np.ndarray, raw_obs: np.ndarray) -> None:
        """Flushes only masked env slots (e.g. after episode done or new touch 'Fence!')."""
        if not np.any(mask):
            return
        obs = np.asarray(raw_obs, dtype=np.float32)
        self._buf[:, mask, :] = obs[None, mask, :]

    def push_and_get(
        self,
        raw_obs: np.ndarray,
        reset_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Pushes `(N, D)` `raw_obs`, flushes any `reset_mask` slots, and returns perceived `(N, D)`."""
        obs = np.asarray(raw_obs, dtype=np.float32)
        if self.visual_delay == 0 and self.tactile_delay == 0:
            return obs.copy()
        if not self._initialized:
            return self.reset_all(obs)

        self._head = (self._head + 1) % self._cap
        self._buf[self._head] = obs
        if reset_mask is not None and np.any(reset_mask):
            self._buf[:, reset_mask, :] = obs[None, reset_mask, :]

        out = obs.copy()
        if self.visual_delay > 0:
            vis_slot = (self._head - self.visual_delay) % self._cap
            out[:, self._vis_idx] = self._buf[vis_slot][:, self._vis_idx]
        if self.tactile_delay > 0:
            tac_slot = (self._head - self.tactile_delay) % self._cap
            out[:, self._tac_idx] = self._buf[tac_slot][:, self._tac_idx]
        return out
