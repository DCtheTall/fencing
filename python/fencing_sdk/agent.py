"""High-level `FencerAgent` base class for archetypal bots and stdio IPC compatibility."""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import sys
import numpy as np

from fencing_sdk.obs import ObservationView
from fencing_sdk.perception import PerceptionDelayBuffer
from fencing_sdk.skills.base import Skill, SkillRunner
from fencing_sdk.tempo import TempoObserver
from fencing_sdk.types import Footwork, GuardLine, Loadout, MatchPhase, RawAction, Stance, Weapon


class FencerAgent(ABC):
    """Base class for expressive, tactical Python fencer bots.

    Subclasses declare a `loadout` (weapon, handedness, French grip, FIE blade firmness,
    resting arc, initial stance, and zero-sum `FencerStats`) and implement `decide(obs)`.
    """

    name: str = "FencerAgent"

    def __init__(
        self,
        loadout: Loadout | None = None,
        prevent_planting: bool = True,
        perception_delay_ticks: int = 0,
        tactile_delay_ticks: int | None = None,
        perspective_2d: bool = False,
    ) -> None:
        self.loadout: Loadout = loadout if loadout is not None else Loadout()
        self.prevent_planting: bool = prevent_planting
        self.perception_delay_ticks: int = max(0, int(perception_delay_ticks))
        self.perspective_2d: bool = bool(perspective_2d)
        tac = (
            max(0, int(tactile_delay_ticks))
            if tactile_delay_ticks is not None
            else (self.perception_delay_ticks // 2)
        )
        self.perception_buffer: PerceptionDelayBuffer | None = (
            PerceptionDelayBuffer(
                visual_delay_ticks=self.perception_delay_ticks,
                tactile_delay_ticks=tac,
                perspective_2d=self.perspective_2d,
            )
            if (self.perception_delay_ticks > 0 or tac > 0 or self.perspective_2d)
            else None
        )
        default_line = GuardLine.TIERCE if self.loadout.weapon == Weapon.SABRE else GuardLine.SIXTE
        self.runner = SkillRunner(default_stance=self.loadout.initial_stance, default_line=default_line)
        self.tempo = TempoObserver()
        self.rng = np.random.default_rng(0)
        self.side: int = 0
        self.tick: int = 0
        self.touch_idx: int = 0
        self.consec_doubles: int = 0
        self.consec_losses: int = 0
        self._last_score_diff: float = 0.0
        self._last_phase: MatchPhase = MatchPhase.FENCE
        self._last_fwd_tick: int = -100
        self._last_back_tick: int = -100

    def reset(self, seed: int = 0, side: int = 0) -> None:
        self.rng = np.random.default_rng(seed)
        self.side = side
        self.tick = 0
        self.touch_idx = 0
        self.consec_doubles = 0
        self.consec_losses = 0
        self._last_score_diff = 0.0
        self._last_phase = MatchPhase.FENCE
        self._last_fwd_tick = -100
        self._last_back_tick = -100
        self.runner.clear()
        self.tempo.reset()
        if self.perception_buffer is not None:
            self.perception_buffer.reset(seed=seed)
        self.on_reset(seed, side)

    def safe_footwork(self, desired: Footwork, obs: ObservationView, wall_margin_m: float = 1.15) -> Footwork:
        """Non-mutating check that filters OOB retreats and 14-tick reversal `Planting` freezes."""
        if desired == Footwork.RETREAT and obs.rear_wall_margin_m < wall_margin_m:
            return Footwork.IDLE
        if desired == Footwork.RETREAT and (self.tick - self._last_fwd_tick) < 15:
            return Footwork.IDLE
        if desired == Footwork.ADVANCE and (self.tick - self._last_back_tick) < 15:
            return Footwork.IDLE
        return desired

    def on_reset(self, seed: int, side: int) -> None:
        """Optional hook for subclasses to reset custom tactical memory."""

    def choose_pre_action_stance(self, obs: ObservationView) -> Stance:
        """Called during `TouchScored` / `HaltCorpsACorps` pauses to set stance before 'Fence!'."""
        return self.loadout.initial_stance

    @abstractmethod
    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        """Return a new `Skill` (preempts any active skill), a direct `RawAction` override,
        or `None` to let the currently running skill continue."""

    def _apply_footwork_guard(self, action: RawAction, obs: ObservationView) -> RawAction:
        fw = action.footwork
        if self.prevent_planting:
            if fw == Footwork.RETREAT and obs.rear_wall_margin_m < 1.15:
                fw = Footwork.IDLE
            elif fw == Footwork.LEAP and obs.my_momentum <= 0.10 and obs.rear_wall_margin_m < 1.25:
                fw = Footwork.IDLE
            elif fw == Footwork.RETREAT and (self.tick - self._last_fwd_tick) < 15:
                fw = Footwork.IDLE
            elif fw == Footwork.ADVANCE and (self.tick - self._last_back_tick) < 15:
                fw = Footwork.IDLE
        if fw in (Footwork.ADVANCE, Footwork.LUNGE, Footwork.FLECHE) or (
            fw == Footwork.LEAP and obs.my_momentum > 0.10
        ):
            self._last_fwd_tick = self.tick
        elif fw in (Footwork.RETREAT, Footwork.RECOVER) or (
            fw == Footwork.LEAP and obs.my_momentum <= 0.10
        ):
            self._last_back_tick = self.tick
        if fw == action.footwork:
            return action
        return RawAction(
            footwork=fw,
            arm=action.arm,
            line=action.line,
            wrist_pitch=action.wrist_pitch,
            wrist_yaw=action.wrist_yaw,
            stance=action.stance,
        )

    def act_raw(self, raw_obs: np.ndarray) -> np.ndarray:
        """Executes one 60 Hz tick and returns a 6-float action vector for `sim_py`."""
        obs_instant = ObservationView(raw_obs)

        # Clear any in-flight skill when transitioning out of active fencing
        if obs_instant.is_pre_action:
            self.runner.clear()
            if self.perception_buffer is not None:
                self.perception_buffer.flush(raw_obs)
            self._last_phase = obs_instant.phase
            self._last_fwd_tick = -100
            self._last_back_tick = -100
            stance = self.choose_pre_action_stance(obs_instant)
            return RawAction(line=self.runner.default_line, stance=stance).to_vec()

        if self._last_phase != MatchPhase.FENCE and obs_instant.phase == MatchPhase.FENCE:
            self.runner.clear()
            self.tempo.reset_phrase()
            if self.perception_buffer is not None:
                self.perception_buffer.flush(raw_obs)
            self._last_fwd_tick = -100
            self._last_back_tick = -100
            if self._last_phase == MatchPhase.TOUCH_SCORED:
                self.touch_idx += 1
                delta = obs_instant.score_diff - self._last_score_diff
                if abs(delta) < 1e-4:
                    self.consec_doubles += 1
                    self.consec_losses = 0
                elif delta > 0.0:
                    self.consec_doubles = 0
                    self.consec_losses = 0
                else:
                    self.consec_losses += 1
                    self.consec_doubles = 0
                self._last_score_diff = obs_instant.score_diff
        self._last_phase = obs_instant.phase

        if self.perception_buffer is not None:
            obs = ObservationView(self.perception_buffer.push_and_get(raw_obs))
        else:
            obs = obs_instant

        self.tempo.update(obs)

        decision = self.decide(obs)

        if isinstance(decision, RawAction):
            self.runner.clear()
            action = self._apply_footwork_guard(decision, obs)
        else:
            if isinstance(decision, Skill):
                self.runner.set_skill(decision)
            action = self._apply_footwork_guard(self.runner.step(obs), obs)

        self.tick += 1
        return action.to_vec()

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
