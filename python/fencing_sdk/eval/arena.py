"""1v1, round-robin, and DE bout runner for `FencerAgent` bots with Replay Theater `.replay.json` export."""

from __future__ import annotations

import os
from typing import Sequence
import numpy as np

from fencing_sdk.agent import FencerAgent
from fencing_sdk.eval.telemetry import BoutTelemetry
from fencing_sdk.obs import ObservationView
from fencing_sdk.rl.vec_env import _make_sim_env
from fencing_sdk.types import Loadout, RawAction, Weapon


class LegacyBotAgent(FencerAgent):
    """Wraps a v1 `BaseFencerBot` (dict or ndarray `act()`) as a `FencerAgent` for benchmarking."""

    def __init__(self, bot: object, weapon: Weapon, name: str | None = None, loadout: Loadout | None = None) -> None:
        super().__init__(loadout=loadout if loadout is not None else Loadout(weapon=weapon))
        self._bot = bot
        self.name = name if name is not None else getattr(bot, "name", type(bot).__name__)

    def reset(self, seed: int = 0, side: int = 0) -> None:
        super().reset(seed=seed, side=side)
        if hasattr(self._bot, "reset"):
            try:
                self._bot.reset(seed=seed)
            except TypeError:
                self._bot.reset()

    def decide(self, obs: ObservationView) -> RawAction | None:
        return None

    def act_raw(self, raw_obs: np.ndarray) -> np.ndarray:
        out = self._bot.act(raw_obs)
        if isinstance(out, dict):
            return np.array(
                [
                    float(out.get("footwork", 0)),
                    float(out.get("arm", 0)),
                    float(out.get("line", 1)),
                    float(out.get("wrist_pitch", 0.0)),
                    float(out.get("wrist_yaw", 0.0)),
                    float(out.get("stance", 1)),
                ],
                dtype=np.float32,
            )
        arr = np.asarray(out, dtype=np.float32).ravel()
        if arr.size == 5:
            return np.concatenate([arr, np.array([1.0], dtype=np.float32)])
        return arr[:6]


def run_match(
    agent1: FencerAgent,
    agent2: FencerAgent,
    seed: int = 42,
    score_limit: int = 15,
    bout_duration_secs: float = 180.0,
    max_ticks: int = 18000,
    replay_path: str | None = None,
    blade_segments: int = 4,
) -> BoutTelemetry:
    """Runs a deterministic 1v1 bout between two `FencerAgent`s and optionally saves `.replay.json`."""
    if agent1.loadout.weapon != agent2.loadout.weapon:
        raise ValueError(
            f"Weapon mismatch: {agent1.name} ({agent1.loadout.weapon}) vs {agent2.name} ({agent2.loadout.weapon})"
        )

    env = _make_sim_env(
        num_envs=1,
        p1_loadout=agent1.loadout,
        p2_loadout=agent2.loadout,
        seed=seed,
        score_limit=score_limit,
        bout_duration_secs=bout_duration_secs,
        auto_reset=False,
        record_replays=replay_path is not None,
        blade_segments=blade_segments,
    )
    obs = env.reset()
    agent1.reset(seed=seed, side=0)
    agent2.reset(seed=seed + 1, side=1)

    telemetry = BoutTelemetry(
        p1_name=agent1.name,
        p2_name=agent2.name,
        weapon=agent1.loadout.weapon.value,
    )
    acts = np.zeros((1, 2, 6), dtype=np.float32)
    prev_scores = (0, 0)
    done = False

    while not done and telemetry.ticks < max_ticks:
        acts[0, 0] = agent1.act_raw(obs[0, 0])
        acts[0, 1] = agent2.act_raw(obs[0, 1])
        obs, _rew, dones, info = env.step(acts)
        sc = (int(info["scores"][0, 0]), int(info["scores"][0, 1]))
        scored = sc != prev_scores
        prev_scores = sc
        telemetry.record_tick(obs[0, 0], obs[0, 1], scored=scored, bind_loss=info.get("bind_loss", [None])[0])
        done = bool(dones[0])

    s1, s2 = env.scores(0)
    telemetry.finalize(int(s1), int(s2), env.winner(0), env.state_hash(0))

    if replay_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(replay_path)), exist_ok=True)
        with open(replay_path, "wb") as f:
            f.write(bytes(env.export_replay(0)))

    return telemetry


def run_round_robin(
    agents: Sequence[FencerAgent],
    base_seed: int = 1000,
    score_limit: int = 5,
    replay_dir: str | None = None,
) -> list[BoutTelemetry]:
    """Runs a full round-robin pool among `agents` (useful for benchmarking the 12 archetypal bots)."""
    results: list[BoutTelemetry] = []
    match_idx = 0
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            a1, a2 = agents[i], agents[j]
            seed = base_seed + match_idx
            rpath = None
            if replay_dir is not None:
                rpath = os.path.join(replay_dir, f"POOL_{a1.name}_vs_{a2.name}_s{seed}.replay.json")
            results.append(run_match(a1, a2, seed=seed, score_limit=score_limit, replay_path=rpath))
            match_idx += 1
    return results
