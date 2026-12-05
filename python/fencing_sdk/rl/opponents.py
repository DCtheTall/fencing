"""Opponent pool management for vectorized RL training (archetypal bots + frozen RL checkpoints)."""

from __future__ import annotations

from typing import Callable, Sequence
import numpy as np

from fencing_sdk.agent import FencerAgent

OpponentFactory = Callable[[int], FencerAgent | Callable[[np.ndarray], np.ndarray]]


class _IdleOpponent:
    """Default stationary en-garde opponent returning 6-float neutral action."""

    def reset(self, seed: int = 0, side: int = 1) -> None:
        pass

    def act(self, obs: np.ndarray) -> np.ndarray:
        return np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float32)


class OpponentPool:
    """Manages per-env opponents across a vectorized Rayon batch with sampling & win-rate tracking."""

    def __init__(self, factories: Sequence[OpponentFactory] | None = None, seed: int = 0) -> None:
        self._factories: list[OpponentFactory] = list(factories) if factories else [lambda _s: _IdleOpponent()]
        self._rng = np.random.default_rng(seed)
        self._instances: list[FencerAgent | Callable[[np.ndarray], np.ndarray]] = []

    def add_factory(self, factory: OpponentFactory) -> None:
        self._factories.append(factory)

    def reset(self, num_envs: int) -> None:
        self._instances = [self._sample_one(i) for i in range(num_envs)]

    def resample_env(self, env_idx: int, episode_seed: int) -> None:
        if 0 <= env_idx < len(self._instances):
            self._instances[env_idx] = self._sample_one(episode_seed)

    def _sample_one(self, seed: int):
        idx = int(self._rng.integers(0, len(self._factories)))
        opp = self._factories[idx](seed)
        if hasattr(opp, "reset"):
            opp.reset(seed=seed, side=1)
        return opp

    def act_batch(self, obs_p2: np.ndarray) -> np.ndarray:
        """Compute `(N, 6)` actions for all P2 opponents."""
        n = obs_p2.shape[0]
        if len(self._instances) != n:
            self.reset(n)
        out = np.zeros((n, 6), dtype=np.float32)
        for i in range(n):
            opp = self._instances[i]
            act = opp.act(obs_p2[i]) if hasattr(opp, "act") else opp(obs_p2[i])
            vec = np.asarray(act, dtype=np.float32).reshape(-1)
            out[i, : min(6, len(vec))] = vec[:6]
        return out
