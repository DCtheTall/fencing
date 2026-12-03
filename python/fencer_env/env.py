"""Gymnasium-compatible wrapper and throughput benchmark for `sim_py.ParallelFencingEnv`."""

from __future__ import annotations

import time
from typing import Any

import gymnasium as gym
import numpy as np
import sim_py


class FencingGymEnv(gym.Env):
    """Single-agent Gymnasium environment wrapping `sim_py.ParallelFencingEnv(num_envs=1)`.

    P1 is controlled by the RL agent; P2 is controlled by an optional opponent callable
    `opponent_fn(obs_p2) -> np.ndarray(5,)` (defaults to idle en-garde).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        weapon: str = "epee",
        seed: int = 42,
        score_limit: int = 5,
        bout_duration_secs: float = 180.0,
        record_replays: bool = False,
        opponent_fn: Any = None,
        blade_segments: int = 4,
    ) -> None:
        super().__init__()
        self._env = sim_py.ParallelFencingEnv(
            num_envs=1,
            weapon=weapon,
            seed=seed,
            score_limit=score_limit,
            bout_duration_secs=bout_duration_secs,
            auto_reset=False,
            record_replays=record_replays,
            blade_segments=blade_segments,
        )
        self._opponent_fn = opponent_fn
        self._last_opp_obs = np.zeros(sim_py.OBS_DIM, dtype=np.float32)

        self.observation_space = gym.spaces.Box(
            low=-10.0, high=10.0, shape=(sim_py.OBS_DIM,), dtype=np.float32
        )
        self.action_space = gym.spaces.Box(
            low=np.array([0.0, 0.0, 0.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([5.0, 2.0, 4.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        obs = self._env.reset()
        self._last_opp_obs = obs[0, 1].copy()
        return obs[0, 0].copy(), {"state_hash": self._env.state_hash(0)}

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        acts = np.zeros((1, 2, 5), dtype=np.float32)
        acts[0, 0] = np.asarray(action, dtype=np.float32)
        if self._opponent_fn is not None:
            acts[0, 1] = np.asarray(self._opponent_fn(self._last_opp_obs), dtype=np.float32)
        else:
            acts[0, 1] = np.array([0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)

        obs, rewards, dones, info = self._env.step(acts)
        self._last_opp_obs = obs[0, 1].copy()
        terminated = bool(dones[0])
        return (
            obs[0, 0].copy(),
            float(rewards[0, 0]),
            terminated,
            False,
            {
                "scores": tuple(int(x) for x in info["scores"][0]),
                "state_hash": self._env.state_hash(0),
            },
        )

    def export_replay(self) -> bytes:
        return bytes(self._env.export_replay(0))


def benchmark_throughput(num_envs: int = 64, steps: int = 500) -> float:
    """Benchmarks Rayon-parallel simulation steps/second across `num_envs`."""
    env = sim_py.ParallelFencingEnv(num_envs=num_envs, weapon="epee", seed=42, auto_reset=True)
    env.reset()
    rng = np.random.default_rng(0)
    actions = np.zeros((num_envs, 2, 5), dtype=np.float32)
    actions[:, :, 0] = rng.integers(0, 6, size=(num_envs, 2))
    actions[:, :, 1] = rng.integers(0, 3, size=(num_envs, 2))
    actions[:, :, 2] = rng.integers(0, 4, size=(num_envs, 2))
    actions[:, :, 3:5] = rng.uniform(-0.8, 0.8, size=(num_envs, 2, 2))

    t0 = time.perf_counter()
    for _ in range(steps):
        env.step(actions)
    elapsed = time.perf_counter() - t0
    return (num_envs * steps) / max(elapsed, 1e-9)


if __name__ == "__main__":
    sps = benchmark_throughput(64, 500)
    print(f"ParallelFencingEnv(64 envs x 500 steps): {sps:,.0f} env-steps/sec")
