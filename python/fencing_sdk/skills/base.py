"""Base Skill protocol, status enum, and 60 Hz `SkillRunner` motor controller."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum

from fencing_sdk.obs import ObservationView
from fencing_sdk.types import GuardLine, RawAction, Stance


class SkillStatus(str, Enum):
    RUNNING = "running"
    DONE = "done"


class Skill(ABC):
    """Stateful multi-tick fencing skill executed at 60 Hz."""

    name: str = "Skill"

    def __init__(self) -> None:
        self.ticks: int = 0

    def reset(self) -> None:
        self.ticks = 0

    @abstractmethod
    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        """Advance the skill by one 60 Hz tick and return `(RawAction, SkillStatus)`."""


class SkillRunner:
    """Executes the active `Skill` at 60 Hz with clean preemption and phase-reset handling."""

    def __init__(self, default_stance: Stance = Stance.STANDARD, default_line: GuardLine = GuardLine.SIXTE) -> None:
        self.default_stance = default_stance
        self.default_line = default_line
        self.active: Skill | None = None

    def clear(self) -> None:
        self.active = None

    def set_skill(self, skill: Skill | None) -> None:
        self.active = skill
        if skill is not None:
            skill.reset()

    @property
    def is_running(self) -> bool:
        return self.active is not None

    @property
    def is_busy(self) -> bool:
        return self.active is not None

    @property
    def active_name(self) -> str | None:
        return self.active.name if self.active is not None else None

    def step(self, obs: ObservationView) -> RawAction:
        if self.active is None:
            return RawAction(line=self.default_line, stance=self.default_stance)
        action, status = self.active.step(obs)
        self.active.ticks += 1
        if status == SkillStatus.DONE:
            self.active = None
        return action
