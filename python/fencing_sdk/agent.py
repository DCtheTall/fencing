"""High-level `FencerAgent` base class for archetypal bots and stdio IPC compatibility."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import sys
import numpy as np

from fencing_sdk.obs import ObservationView
from fencing_sdk.skills.base import Skill, SkillRunner
from fencing_sdk.types import GuardLine, Loadout, MatchPhase, RawAction, Stance, Weapon


class FencerAgent(ABC):
    """Base class for expressive, tactical Python fencer bots.

    Subclasses declare a `loadout` (weapon, handedness, French grip, FIE blade firmness,
    resting arc, initial stance, and zero-sum `FencerStats`) and implement `decide(obs)`.
    """

    name: str = "FencerAgent"

    def __init__(self, loadout: Loadout | None = None) -> None:
        self.loadout: Loadout = loadout if loadout is not None else Loadout()
        default_line = GuardLine.TIERCE if self.loadout.weapon == Weapon.SABRE else GuardLine.SIXTE
        self.runner = SkillRunner(default_stance=self.loadout.initial_stance, default_line=default_line)
        self.rng = np.random.default_rng(0)
        self.side: int = 0
        self.tick: int = 0
        self._last_phase: MatchPhase = MatchPhase.FENCE

    def reset(self, seed: int = 0, side: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.side = side
        self.tick = 0
        self._last_phase = MatchPhase.FENCE
        self.runner.clear()
        self.on_reset(seed, side)

    def on_reset(self, seed: int, side: int) -> None:
        """Optional hook for subclasses to reset custom tactical memory."""

    def choose_pre_action_stance(self, obs: ObservationView) -> Stance:
        """Called during `TouchScored` / `HaltCorpsACorps` pauses to set stance before 'Fence!'."""
        return self.loadout.initial_stance

    @abstractmethod
    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        """Return a new `Skill` (preempts any active skill), a direct `RawAction` override,
        or `None` to let the currently running skill continue."""

    def act_raw(self, raw_obs: np.ndarray) -> np.ndarray:
        """Executes one 60 Hz tick and returns a 6-float action vector for `sim_py`."""
        obs = ObservationView(raw_obs)

        # Clear any in-flight skill when transitioning out of active fencing
        if obs.is_pre_action:
            self.runner.clear()
            self._last_phase = obs.phase
            stance = self.choose_pre_action_stance(obs)
            return RawAction(line=self.runner.default_line, stance=stance).to_vec()

        if self._last_phase != MatchPhase.FENCE and obs.phase == MatchPhase.FENCE:
            self.runner.clear()
        self._last_phase = obs.phase

        decision = self.decide(obs)
        self.tick += 1

        if isinstance(decision, RawAction):
            self.runner.clear()
            return decision.to_vec()
        if isinstance(decision, Skill):
            self.runner.set_skill(decision)
        return self.runner.step(obs).to_vec()

    def act(self, raw_obs: np.ndarray) -> np.ndarray:
        """Alias matching `sim_py` / bot tournament conventions (returns 6-float numpy vector)."""
        return self.act_raw(raw_obs)


def run_stdio_ipc_agent(agent: FencerAgent) -> None:
    """Adapter allowing any `FencerAgent` to run inside `sim-cli ipc-match`."""
    initialized_side: int | None = None
    for raw in sys.stdin:
        raw = raw.strip()
        if not raw:
            continue
        msg = json.loads(raw)
        side = int(msg.get("side", 0))
        if initialized_side != side or int(msg.get("tick", 0)) == 0:
            agent.reset(seed=int(msg.get("seed", 42)), side=side)
            initialized_side = side
        vec = agent.act_raw(np.asarray(msg["obs"], dtype=np.float32))
        out = {
            "footwork": int(round(float(vec[0]))),
            "arm": int(round(float(vec[1]))),
            "line": int(round(float(vec[2]))),
            "wrist_pitch": float(vec[3]),
            "wrist_yaw": float(vec[4]),
            "stance": int(round(float(vec[5]))),
        }
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
