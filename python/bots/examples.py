"""Example scripted heuristic fencer bots demonstrating the `BaseFencerBot` SDK."""

from __future__ import annotations

import math
import numpy as np
from .base import BaseFencerBot


class IdleBot(BaseFencerBot):
    name = "IdleBot"

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        return {"footwork": 0, "arm": 0, "line": 1, "wrist_pitch": 0.0, "wrist_yaw": 0.0}


class AggressiveLungerBot(BaseFencerBot):
    name = "AggressiveLungerBot"

    def __init__(self) -> None:
        self._tick = 0

    def reset(self, side: int, weapon: str) -> None:
        self._tick = 0

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1
        dist = float(obs[0]) * 7.0
        opp_arm = float(obs[12])
        cycle = self._tick % 75

        if dist > 2.15:
            fw = 1 if cycle < 16 else 0
        elif dist > 1.30 and cycle % 40 < 14:
            fw = 3  # Lunge
        elif dist < 1.15:
            fw = 2  # Retreat
        else:
            fw = 1 if cycle < 8 else 0

        arm = 1 if dist < 2.25 else 0
        line = 0 if opp_arm > 0.6 else 1
        yaw = -0.25 if line == 1 else 0.05
        return {"footwork": fw, "arm": arm, "line": line, "wrist_pitch": 0.02, "wrist_yaw": yaw}


class ParryRiposteBot(BaseFencerBot):
    name = "ParryRiposteBot"

    def __init__(self) -> None:
        self._tick = 0

    def reset(self, side: int, weapon: str) -> None:
        self._tick = 0

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1
        dist = float(obs[0]) * 7.0
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Track opponent's line to beat/parry, then lunge riposte when they over-extend
        if dist > 2.30:
            fw = 1 if self._tick % 24 < 6 else 0
        elif dist < 1.45:
            fw = 2 if self._tick % 16 < 6 else 0
        elif opp_arm > 0.72 and dist < 2.05:
            fw = 3  # Riposte lunge
        else:
            fw = 0

        arm = 1 if (dist < 1.95 or opp_arm > 0.65) else 0
        yaw = -0.22 if opp_line in (1, 3) else 0.08
        return {"footwork": fw, "arm": arm, "line": opp_line, "wrist_pitch": 0.0, "wrist_yaw": yaw}


class FlickBot(BaseFencerBot):
    name = "FlickBot"

    def __init__(self) -> None:
        self._tick = 0

    def reset(self, side: int, weapon: str) -> None:
        self._tick = 0

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1
        dist = float(obs[0]) * 7.0
        phase = self._tick % 40

        if dist > 2.05:
            fw = 1 if phase < 12 else 0
        elif dist < 1.30:
            fw = 2
        elif phase in range(18, 28):
            fw = 3
        else:
            fw = 0

        # Raise blade high, then snap wrist downward to flick over guard
        if dist < 2.15 and 12 <= phase < 20:
            pitch = 0.75
        elif dist < 2.15 and 20 <= phase < 32:
            pitch = -0.80
        else:
            pitch = 0.15 * math.sin(self._tick * 0.12)

        return {"footwork": fw, "arm": 1 if dist < 2.2 else 0, "line": 0, "wrist_pitch": pitch, "wrist_yaw": 0.0}
