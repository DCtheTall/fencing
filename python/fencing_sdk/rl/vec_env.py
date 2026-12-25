"""Rayon-parallel vectorized RL environment (`FencingRLVecEnv`) wrapping `sim_py.ParallelFencingEnv`."""

from __future__ import annotations

from typing import Any
import numpy as np
import sim_py

from fencing_sdk.obs import OBS_DIM, ObservationView
from fencing_sdk.rl.action_spaces import ActionAdapter, TacticalContinuousAdapter
from fencing_sdk.rl.opponents import OpponentPool
from fencing_sdk.rl.rewards import RewardConfig, RewardShaper
from fencing_sdk.types import Loadout


def _make_sim_env(
    num_envs: int,
    p1_loadout: Loadout,
    p2_loadout: Loadout,
    seed: int,
    score_limit: int,
    bout_duration_secs: float,
    auto_reset: bool,
    record_replays: bool,
    blade_segments: int,
    momentum_enabled: bool = True,
    infighting_enabled: bool = True,
    persistent_stamina: bool = True,
    leaps_enabled: bool = True,
    downward_buckle_enabled: bool = True,
    high_fleche_cost: bool = True,
    sticky_tip_enabled: bool = True,
    footwork_v2_enabled: bool = True,
    post_halt_physics_enabled: bool = True,
    fleche_enabled: bool = False,
    en_garde_v2_enabled: bool = False,
    offhand_v2_enabled: bool = False,
) -> sim_py.ParallelFencingEnv:
    kwargs: dict[str, Any] = dict(
        num_envs=num_envs,
        weapon=p1_loadout.weapon.value,
        seed=seed,
        score_limit=score_limit,
        bout_duration_secs=bout_duration_secs,
        auto_reset=auto_reset,
        record_replays=record_replays,
        blade_segments=blade_segments,
        p1_left_handed=p1_loadout.left_handed,
        p2_left_handed=p2_loadout.left_handed,
        p1_french_grip=p1_loadout.effective_french_grip(),
        p2_french_grip=p2_loadout.effective_french_grip(),
        p1_stats=None if p1_loadout.stats.is_default() else p1_loadout.stats.to_list(),
        p2_stats=None if p2_loadout.stats.is_default() else p2_loadout.stats.to_list(),
    )
    # Forward per-fencer blade firmness, resting arc, and shoe tint when supported by sim_py
    try:
        return sim_py.ParallelFencingEnv(
            **kwargs,
            p1_firmness=p1_loadout.firmness.value,
            p2_firmness=p2_loadout.firmness.value,
            p1_rest_arc_cm=p1_loadout.rest_arc_cm,
            p2_rest_arc_cm=p2_loadout.rest_arc_cm,
            p1_shoe_color=list(p1_loadout.shoe_color) if p1_loadout.shoe_color is not None else None,
            p2_shoe_color=list(p2_loadout.shoe_color) if p2_loadout.shoe_color is not None else None,
            p1_height_m=p1_loadout.height_m,
            p2_height_m=p2_loadout.height_m,
            p1_gender=p1_loadout.gender,
            p2_gender=p2_loadout.gender,
            momentum_enabled=momentum_enabled,
            infighting_enabled=infighting_enabled,
            persistent_stamina=persistent_stamina,
            leaps_enabled=leaps_enabled,
            downward_buckle_enabled=downward_buckle_enabled,
            high_fleche_cost=high_fleche_cost,
            sticky_tip_enabled=sticky_tip_enabled,
            footwork_v2_enabled=footwork_v2_enabled,
            post_halt_physics_enabled=post_halt_physics_enabled,
            fleche_enabled=fleche_enabled,
            en_garde_v2_enabled=en_garde_v2_enabled,
            offhand_v2_enabled=offhand_v2_enabled,
        )
    except TypeError:
        return sim_py.ParallelFencingEnv(**kwargs)


class FencingRLVecEnv:
    """High-throughput vectorized RL environment over `N` Rayon-parallel fencing bouts.

    Supports any `ActionAdapter` (`TacticalContinuousAdapter` 15 Hz default, `SkillOptionAdapter`,
    or `Raw6DAdapter` 60 Hz), pluggable `OpponentPool`, and per-weapon `RewardShaper`.
    """

    def __init__(
        self,
        num_envs: int = 32,
        loadout: Loadout | None = None,
        opponent_loadout: Loadout | None = None,
        action_adapter: ActionAdapter | None = None,
        opponent_pool: OpponentPool | None = None,
        reward_config: RewardConfig | None = None,
        seed: int = 42,
        score_limit: int = 5,
        bout_duration_secs: float = 180.0,
        auto_reset: bool = True,
        record_replays: bool = False,
        blade_segments: int = 4,
        momentum_enabled: bool = True,
        infighting_enabled: bool = True,
        persistent_stamina: bool = True,
        leaps_enabled: bool = True,
        downward_buckle_enabled: bool = True,
        high_fleche_cost: bool = True,
        sticky_tip_enabled: bool = True,
        footwork_v2_enabled: bool = True,
        post_halt_physics_enabled: bool = True,
        fleche_enabled: bool = False,
        en_garde_v2_enabled: bool = False,
        offhand_v2_enabled: bool = False,
    ) -> None:
        self.num_envs = num_envs
        self.loadout = loadout if loadout is not None else Loadout()
        self.opponent_loadout = opponent_loadout if opponent_loadout is not None else Loadout(weapon=self.loadout.weapon)
        self.action_adapter = action_adapter if action_adapter is not None else TacticalContinuousAdapter(frame_skip=4)
        self.opponent_pool = opponent_pool if opponent_pool is not None else OpponentPool(seed=seed)
        self.reward_shaper = RewardShaper(
            reward_config if reward_config is not None else RewardConfig.for_weapon(self.loadout.weapon)
        )
        self._seed = seed
        self._episodes = np.zeros(num_envs, dtype=np.int64)

        self._sim = _make_sim_env(
            num_envs=num_envs,
            p1_loadout=self.loadout,
            p2_loadout=self.opponent_loadout,
            seed=seed,
            score_limit=score_limit,
            bout_duration_secs=bout_duration_secs,
            auto_reset=auto_reset,
            record_replays=record_replays,
            blade_segments=blade_segments,
            momentum_enabled=momentum_enabled,
            infighting_enabled=infighting_enabled,
            persistent_stamina=persistent_stamina,
            leaps_enabled=leaps_enabled,
            downward_buckle_enabled=downward_buckle_enabled,
            high_fleche_cost=high_fleche_cost,
            sticky_tip_enabled=sticky_tip_enabled,
            footwork_v2_enabled=footwork_v2_enabled,
            post_halt_physics_enabled=post_halt_physics_enabled,
            fleche_enabled=fleche_enabled,
            en_garde_v2_enabled=en_garde_v2_enabled,
            offhand_v2_enabled=offhand_v2_enabled,
        )
        self._last_obs = np.zeros((num_envs, 2, OBS_DIM), dtype=np.float32)

    @property
    def action_space(self):
        return self.action_adapter.action_space

    @property
    def obs_dim(self) -> int:
        return int(sim_py.OBS_DIM)

    def reset(self) -> np.ndarray:
        obs = self._sim.reset()
        self._last_obs = obs.copy()
        self.action_adapter.reset(self.num_envs)
        self.opponent_pool.reset(self.num_envs)
        self.reward_shaper.reset(self.num_envs)
        return obs[:, 0, :].copy()

    def step(
        self, actions: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
        """Steps all `N` envs by `action_adapter.frame_skip` 60 Hz ticks."""
        act_arr = np.asarray(actions, dtype=np.float32)
        if act_arr.ndim == 1:
            act_arr = act_arr[None, :]

        total_rew = np.zeros(self.num_envs, dtype=np.float32)
        ever_done = np.zeros(self.num_envs, dtype=bool)
        last_info: dict[str, Any] = {}
        raw_acts = np.zeros((self.num_envs, 2, 6), dtype=np.float32)

        for sub in range(self.action_adapter.frame_skip):
            for i in range(self.num_envs):
                raw_acts[i, 0] = self.action_adapter.decode_step(
                    i, act_arr[i], ObservationView(self._last_obs[i, 0]), sub
                )
            raw_acts[:, 1] = self.opponent_pool.act_batch(self._last_obs[:, 1])

            obs, rew, dones, info = self._sim.step(raw_acts)
            self._last_obs = obs.copy()
            shaped = self.reward_shaper.compute(rew[:, 0], obs[:, 0], dones, info["scores"], info)
            total_rew += shaped
            ever_done |= dones
            last_info = info

            if np.any(dones):
                for i in np.flatnonzero(dones):
                    self._episodes[i] += 1
                    self.opponent_pool.resample_env(int(i), int(self._seed + i * 1000 + self._episodes[i]))

        return self._last_obs[:, 0, :].copy(), total_rew, ever_done, last_info

    def export_replay(self, env_idx: int = 0) -> bytes:
        return bytes(self._sim.export_replay(env_idx))

    def state_hash(self, env_idx: int = 0) -> str:
        return str(self._sim.state_hash(env_idx))
