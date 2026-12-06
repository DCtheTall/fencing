"""Tempo & Opponent Footwork Speed Observer for `FencerAgent` bots.

Tracks opponent moving speed, rolling tempo/rhythm changes, rushing/stalling flags,
close-quarters dwell ticks, and legitimate observable fatigue inference (comparing
current opponent moving speed against their early-bout baseline moving speed without
ever reading hidden opponent stamina).
"""

from __future__ import annotations

from collections import deque

from fencing_sdk.obs import ObservationView


class TempoObserver:
    """Rolling 60 Hz observer of opponent footwork speed, rhythm, and fatigue slowdown."""

    def __init__(self, window_ticks: int = 36) -> None:
        self.window_ticks: int = max(8, int(window_ticks))
        self._opp_speeds: deque[float] = deque(maxlen=self.window_ticks)
        self._closing_speeds: deque[float] = deque(maxlen=self.window_ticks)
        self._baseline_move_speeds: list[float] = []
        self._recent_move_speeds: deque[float] = deque(maxlen=90)
        self._prev_opp_fw: int = 0
        self._fw_changes: deque[int] = deque(maxlen=60)
        self.close_ticks: int = 0
        self.phrase_ticks: int = 0

    def reset(self) -> None:
        self._opp_speeds.clear()
        self._closing_speeds.clear()
        self._baseline_move_speeds.clear()
        self._recent_move_speeds.clear()
        self._prev_opp_fw = 0
        self._fw_changes.clear()
        self.close_ticks = 0
        self.phrase_ticks = 0

    def reset_phrase(self) -> None:
        self._opp_speeds.clear()
        self._closing_speeds.clear()
        self._prev_opp_fw = 0
        self._fw_changes.clear()
        self.close_ticks = 0
        self.phrase_ticks = 0

    def update(self, obs: ObservationView) -> None:
        self.phrase_ticks += 1
        # In ego coordinates, closing_speed = my_vx + opp_vx_toward_me -> opp_vx_toward_me = closing - my_vx
        opp_spd = abs(float(obs.closing_speed_mps) - float(obs.my_vx))
        self._opp_speeds.append(opp_spd)
        self._closing_speeds.append(float(obs.closing_speed_mps))

        # Track active moving speeds (Advance/Retreat) to estimate early-bout baseline vs current speed
        opp_fw = int(obs.opp_footwork_code)
        if opp_fw in (1, 2) and opp_spd > 0.35:
            if len(self._baseline_move_speeds) < 60:
                self._baseline_move_speeds.append(opp_spd)
            self._recent_move_speeds.append(opp_spd)

        changed = 1 if (opp_fw != self._prev_opp_fw and self.phrase_ticks > 1) else 0
        self._fw_changes.append(changed)
        self._prev_opp_fw = opp_fw

        if obs.distance_m < 1.58:
            self.close_ticks += 1
        else:
            self.close_ticks = 0

    @property
    def opp_speed_mps(self) -> float:
        """Latest observed opponent horizontal footwork speed (m/s)."""
        return self._opp_speeds[-1] if self._opp_speeds else 0.0

    @property
    def opp_avg_speed_mps(self) -> float:
        """Rolling mean opponent footwork speed over `window_ticks` (m/s)."""
        return sum(self._opp_speeds) / len(self._opp_speeds) if self._opp_speeds else 0.0

    @property
    def opp_peak_speed_mps(self) -> float:
        """Rolling peak opponent footwork speed over `window_ticks` (m/s)."""
        return max(self._opp_speeds) if self._opp_speeds else 0.0

    @property
    def avg_closing_mps(self) -> float:
        """Rolling mean closing speed (positive = closing distance, negative = opening)."""
        return sum(self._closing_speeds) / len(self._closing_speeds) if self._closing_speeds else 0.0

    @property
    def opp_tempo_hz(self) -> float:
        """Observed opponent footwork state transitions per second (tempo activity)."""
        if not self._fw_changes:
            return 0.0
        return sum(self._fw_changes) * (60.0 / len(self._fw_changes))

    @property
    def opp_speed_ratio(self) -> float:
        """Current opponent moving speed divided by early-bout baseline (`< 0.85` signals fatigue)."""
        if len(self._baseline_move_speeds) < 12 or len(self._recent_move_speeds) < 12:
            return 1.0
        base = sum(self._baseline_move_speeds) / len(self._baseline_move_speeds)
        recent = sum(self._recent_move_speeds) / len(self._recent_move_speeds)
        return recent / max(base, 0.25)

    @property
    def opp_is_fatigued(self) -> bool:
        """True when opponent's observed footwork speed has dropped >= 14% below early-bout baseline."""
        return self.opp_speed_ratio < 0.86

    @property
    def opp_is_rushing(self) -> bool:
        """True when opponent is aggressively closing distance at high speed."""
        return self.avg_closing_mps > 0.45 and self.opp_speed_mps > 1.05

    @property
    def opp_is_stalling(self) -> bool:
        """True when opponent is nearly stationary over the rolling window."""
        return len(self._opp_speeds) >= 18 and self.opp_avg_speed_mps < 0.22
