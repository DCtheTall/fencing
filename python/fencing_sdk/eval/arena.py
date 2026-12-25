"""1v1, round-robin, and DE bout runner for `FencerAgent` bots with Replay Theater `.replay.json` export."""

from __future__ import annotations

from collections import deque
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


class ActionRateLimiter:
    """Rolling 1-second (60-tick) action-change budget allowing bots to act on any 60 fps frame.

    Holding the previous action is free. Changing any discrete channel (`footwork`, `arm`,
    `line`, `stance`) or shifting wrist aim by more than `wrist_tol` consumes 1 action from
    the rolling `window_ticks` budget. When the budget is exhausted, the previous action is
    held until an earlier action expires from the rolling window.
    """

    def __init__(
        self,
        max_actions_per_sec: int = 15,
        window_ticks: int = 60,
        wrist_tol: float = 0.08,
    ) -> None:
        self.max_actions_per_sec = max(1, int(max_actions_per_sec))
        self.window_ticks = max(1, int(window_ticks))
        self.wrist_tol = float(wrist_tol)
        self._ticks: deque[int] = deque()
        self._held: np.ndarray | None = None
        self.accepted_changes: int = 0
        self.throttled_changes: int = 0

    def reset_phrase(self) -> None:
        self._ticks.clear()
        self._held = None

    def filter(self, tick: int, desired: np.ndarray) -> np.ndarray:
        if self._held is None:
            self._held = np.array(desired, dtype=np.float32, copy=True)
            self._ticks.append(tick)
            self.accepted_changes += 1
            return self._held

        changed = (
            int(round(float(desired[0]))) != int(round(float(self._held[0])))
            or int(round(float(desired[1]))) != int(round(float(self._held[1])))
            or int(round(float(desired[2]))) != int(round(float(self._held[2])))
            or int(round(float(desired[5]))) != int(round(float(self._held[5])))
            or abs(float(desired[3]) - float(self._held[3])) > self.wrist_tol
            or abs(float(desired[4]) - float(self._held[4])) > self.wrist_tol
        )
        if not changed:
            return self._held

        cutoff = tick - self.window_ticks
        while self._ticks and self._ticks[0] <= cutoff:
            self._ticks.popleft()

        if len(self._ticks) < self.max_actions_per_sec:
            self._held = np.array(desired, dtype=np.float32, copy=True)
            self._ticks.append(tick)
            self.accepted_changes += 1
            return self._held

        self.throttled_changes += 1
        return self._held


def run_match(
    agent1: FencerAgent,
    agent2: FencerAgent,
    seed: int = 42,
    score_limit: int = 15,
    bout_duration_secs: float = 180.0,
    max_ticks: int = 18000,
    replay_path: str | None = None,
    blade_segments: int = 4,
    max_actions_per_sec: int | None = None,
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
) -> BoutTelemetry:
    """Runs a deterministic 1v1 bout between two `FencerAgent`s and optionally saves `.replay.json`."""
    if agent1.loadout.weapon != agent2.loadout.weapon:
        raise ValueError(
            f"Weapon mismatch: {agent1.name} ({agent1.loadout.weapon}) vs {agent2.name} ({agent2.loadout.weapon})"
        )

    # Broadcast open-chest convention: when opposite-handed fencers bout,
    # always place the left-handed fencer on the left (side 0) and right-handed on the right (side 1).
    swapped = (not agent1.loadout.left_handed) and agent2.loadout.left_handed
    left_agent, right_agent = (agent2, agent1) if swapped else (agent1, agent2)

    env = _make_sim_env(
        num_envs=1,
        p1_loadout=left_agent.loadout,
        p2_loadout=right_agent.loadout,
        seed=seed,
        score_limit=score_limit,
        bout_duration_secs=bout_duration_secs,
        auto_reset=False,
        record_replays=replay_path is not None,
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
    obs = env.reset()
    left_agent.reset(seed=seed, side=0)
    right_agent.reset(seed=seed + 1, side=1)

    telemetry = BoutTelemetry(
        p1_name=agent1.name,
        p2_name=agent2.name,
        weapon=agent1.loadout.weapon.value,
    )
    acts = np.zeros((1, 2, 6), dtype=np.float32)
    prev_scores = (0, 0)
    done = False
    lim1 = ActionRateLimiter(max_actions_per_sec) if max_actions_per_sec is not None else None
    lim2 = ActionRateLimiter(max_actions_per_sec) if max_actions_per_sec is not None else None

    while not done and telemetry.ticks < max_ticks:
        a_left = left_agent.act_raw(obs[0, 0])
        a_right = right_agent.act_raw(obs[0, 1])
        if lim1 is not None:
            a_left = lim1.filter(telemetry.ticks, a_left)
        if lim2 is not None:
            a_right = lim2.filter(telemetry.ticks, a_right)
        acts[0, 0] = a_left
        acts[0, 1] = a_right
        obs, _rew, dones, info = env.step(acts)
        sc = (int(info["scores"][0, 0]), int(info["scores"][0, 1]))
        scored = sc != prev_scores
        prev_scores = sc
        if scored:
            if lim1 is not None:
                lim1.reset_phrase()
            if lim2 is not None:
                lim2.reset_phrase()
        raw_bl = info.get("bind_loss", [None])[0]
        if swapped:
            bl = raw_bl[::-1] if raw_bl is not None else None
            telemetry.record_tick(obs[0, 1], obs[0, 0], scored=scored, bind_loss=bl)
        else:
            telemetry.record_tick(obs[0, 0], obs[0, 1], scored=scored, bind_loss=raw_bl)
        done = bool(dones[0])

    s_left, s_right = env.scores(0)
    raw_winner = env.winner(0)
    if swapped:
        s1, s2 = int(s_right), int(s_left)
        winner = (1 - raw_winner) if raw_winner in (0, 1) else raw_winner
    else:
        s1, s2 = int(s_left), int(s_right)
        winner = raw_winner
    telemetry.finalize(s1, s2, winner, env.state_hash(0))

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
) -> list[BoutTelemetry]:
    """Runs a full round-robin pool among `agents` (useful for benchmarking the 12 archetypal bots)."""
    results: list[BoutTelemetry] = []
    match_idx = 0
    for i in range(len(agents)):
        for j in range(i + 1, len(agents)):
            a1, a2 = agents[i], agents[j]
            if (not a1.loadout.left_handed) and a2.loadout.left_handed:
                a1, a2 = a2, a1
            seed = base_seed + match_idx
            rpath = None
            if replay_dir is not None:
                rpath = os.path.join(replay_dir, f"POOL_{a1.name}_vs_{a2.name}_s{seed}.replay.json")
            results.append(
                run_match(
                    a1,
                    a2,
                    seed=seed,
                    score_limit=score_limit,
                    replay_path=rpath,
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
            )
            match_idx += 1
    return results
