"""Configurable per-weapon reward shaping for RL fencing policies."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from fencing_sdk.types import Weapon


@dataclass
class RewardConfig:
    """Weights for sparse touch/win rewards plus optional annealable dense shaping."""

    touch_reward: float = 1.0
    win_bonus: float = 2.0
    row_gain_bonus: float = 0.02
    bind_dominance_scale: float = 0.005
    low_stamina_penalty: float = 0.002
    shaping_scale: float = 1.0

    @classmethod
    def for_weapon(cls, weapon: Weapon, dense: bool = True) -> "RewardConfig":
        if not dense:
            return cls(row_gain_bonus=0.0, bind_dominance_scale=0.0, low_stamina_penalty=0.0, shaping_scale=0.0)
        if weapon == Weapon.EPEE:
            return cls(row_gain_bonus=0.0, bind_dominance_scale=0.006, low_stamina_penalty=0.002)
        return cls(row_gain_bonus=0.025, bind_dominance_scale=0.004, low_stamina_penalty=0.002)


class RewardShaper:
    """Vectorized reward computation over `(N,)` parallel environments for fencer `0` (P1)."""

    def __init__(self, config: RewardConfig) -> None:
        self.config = config
        self._prev_row: np.ndarray | None = None

    def reset(self, num_envs: int) -> None:
        self._prev_row = np.zeros(num_envs, dtype=np.float32)

    def compute(
        self,
        raw_touch_reward: np.ndarray,
        obs_p1: np.ndarray,
        dones: np.ndarray,
        scores: np.ndarray,
        info: dict[str, np.ndarray],
    ) -> np.ndarray:
        cfg = self.config
        n = len(raw_touch_reward)
        if self._prev_row is None or len(self._prev_row) != n:
            self._prev_row = np.zeros(n, dtype=np.float32)

        rew = raw_touch_reward.astype(np.float32) * cfg.touch_reward

        # Bout win/loss bonus on termination
        if cfg.win_bonus != 0.0:
            won = dones & (scores[:, 0] > scores[:, 1])
            lost = dones & (scores[:, 1] > scores[:, 0])
            rew = rew + np.where(won, cfg.win_bonus, 0.0) - np.where(lost, cfg.win_bonus, 0.0)

        if cfg.shaping_scale > 0.0:
            dense = np.zeros(n, dtype=np.float32)
            # RoW acquisition shaping (Foil & Sabre)
            cur_row = obs_p1[:, 43]
            if cfg.row_gain_bonus != 0.0:
                gained = (cur_row > 0.5) & (self._prev_row <= 0.5)
                dense += np.where(gained, cfg.row_gain_bonus, 0.0)
            self._prev_row = np.where(dones, 0.0, cur_row)

            # Bind leverage shaping
            if cfg.bind_dominance_scale != 0.0 and "bind_loss" in info:
                bl = info["bind_loss"]
                dense += cfg.bind_dominance_scale * (bl[:, 1] - bl[:, 0])

            # Mild penalty for bottoming out leg stamina (< 20%)
            if cfg.low_stamina_penalty != 0.0:
                stamina = obs_p1[:, 53]
                dense -= np.where(stamina < 0.20, cfg.low_stamina_penalty, 0.0)

            rew = rew + cfg.shaping_scale * dense

        return rew.astype(np.float32)
