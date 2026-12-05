"""Bout telemetry and analytics for evaluating archetypal bots and RL checkpoints."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

from fencing_sdk.obs import ObservationView
from fencing_sdk.types import Stance


@dataclass
class BoutTelemetry:
    """Summary metrics recorded over a single bout."""

    p1_name: str
    p2_name: str
    weapon: str
    score_p1: int = 0
    score_p2: int = 0
    winner: int | None = None
    ticks: int = 0
    state_hash: str = ""
    min_stamina_p1: float = 1.0
    min_stamina_p2: float = 1.0
    stance_ticks_p1: dict[str, int] = field(default_factory=lambda: {s.name: 0 for s in Stance})
    stance_ticks_p2: dict[str, int] = field(default_factory=lambda: {s.name: 0 for s in Stance})
    touch_distances_m: list[float] = field(default_factory=list)
    mean_bind_loss_p1: float = 0.0
    mean_bind_loss_p2: float = 0.0
    _bind_sum_p1: float = 0.0
    _bind_sum_p2: float = 0.0

    def record_tick(
        self,
        obs_p1: np.ndarray,
        obs_p2: np.ndarray,
        scored: bool,
        bind_loss: np.ndarray | None = None,
    ) -> None:
        v1 = ObservationView(obs_p1)
        v2 = ObservationView(obs_p2)
        self.ticks += 1
        self.min_stamina_p1 = min(self.min_stamina_p1, v1.my_stamina)
        self.min_stamina_p2 = min(self.min_stamina_p2, v2.my_stamina)
        self.stance_ticks_p1[v1.my_stance.name] += 1
        self.stance_ticks_p2[v2.my_stance.name] += 1
        if scored:
            self.touch_distances_m.append(round(v1.distance_m, 3))
        if bind_loss is not None:
            self._bind_sum_p1 += float(bind_loss[0])
            self._bind_sum_p2 += float(bind_loss[1])

    def finalize(self, score_p1: int, score_p2: int, winner: int | None, state_hash: str) -> None:
        self.score_p1 = score_p1
        self.score_p2 = score_p2
        self.winner = winner
        self.state_hash = state_hash
        if self.ticks > 0:
            self.mean_bind_loss_p1 = self._bind_sum_p1 / self.ticks
            self.mean_bind_loss_p2 = self._bind_sum_p2 / self.ticks
