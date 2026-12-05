"""Single-agent Gymnasium environment (`FencingGymEnv`) backed by `FencingRLVecEnv(num_envs=1)`."""

from __future__ import annotations

from typing import Any
import gymnasium as gym
import numpy as np

from fencing_sdk.obs import OBS_DIM
from fencing_sdk.rl.action_spaces import ActionAdapter, TacticalContinuousAdapter
from fencing_sdk.rl.opponents import OpponentFactory, OpponentPool
from fencing_sdk.rl.rewards import RewardConfig
from fencing_sdk.rl.vec_env import FencingRLVecEnv
from fencing_sdk.types import Loadout


class FencingGymEnv(gym.Env):
    """Standard Gymnasium single-agent environment for SB3 / CleanRL / unit testing."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        loadout: Loadout | None = None,
        opponent_loadout: Loadout | None = None,
        action_adapter: ActionAdapter | None = None,
        opponent_factory: OpponentFactory | None = None,
        reward_config: RewardConfig | None = None,
        seed: int = 42,
        score_limit: int = 5,
        bout_duration_secs: float = 180.0,
        record_replays: bool = False,
        blade_segments: int = 4,
    ) -> None:
        super().__init__()
        pool = OpponentPool([opponent_factory] if opponent_factory is not None else None, seed=seed)
        self._vec = FencingRLVecEnv(
            num_envs=1,
            loadout=loadout,
            opponent_loadout=opponent_loadout,
            action_adapter=action_adapter if action_adapter is not None else TacticalContinuousAdapter(frame_skip=4),
            opponent_pool=pool,
            reward_config=reward_config,
            seed=seed,
            score_limit=score_limit,
            bout_duration_secs=bout_duration_secs,
            auto_reset=False,
            record_replays=record_replays,
            blade_segments=blade_segments,
        )
        self.observation_space = gym.spaces.Box(low=-10.0, high=10.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = self._vec.action_space

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        obs = self._vec.reset()[0]
        return obs, {"state_hash": self._vec.state_hash(0)}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, rew, done, info = self._vec.step(np.asarray(action, dtype=np.float32)[None, :])
        return (
            obs[0],
            float(rew[0]),
            bool(done[0]),
            False,
            {
                "scores": tuple(int(x) for x in info["scores"][0]),
                "stamina": tuple(float(x) for x in info["stamina"][0]),
                "state_hash": self._vec.state_hash(0),
            },
        )

    def export_replay(self) -> bytes:
        return self._vec.export_replay(0)
