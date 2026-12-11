"""Zero-copy typed observation wrappers (`ObservationView` and `BatchObservationView`) for 69-dim ego obs."""

from __future__ import annotations

import numpy as np

from fencing_sdk.types import (
    GuardLine,
    MatchPhase,
    Measure,
    RowReason,
    Stance,
    Weapon,
)

PISTE_HALF_LENGTH = 7.0
OBS_DIM = 71


def _decode_stance(val: float) -> Stance:
    if val < -0.5:
        return Stance.HIGH
    if val < 0.25:
        return Stance.STANDARD
    if val < 0.75:
        return Stance.DEEP
    return Stance.DUCK


def _decode_weapon(val: float) -> Weapon:
    code = int(round(val))
    if code == 1:
        return Weapon.FOIL
    if code == 2:
        return Weapon.SABRE
    return Weapon.EPEE


class ObservationView:
    """Typed, zero-copy view over a single 64-float ego-centric observation vector."""

    __slots__ = ("raw",)

    def __init__(self, raw: np.ndarray) -> None:
        self.raw = np.asarray(raw, dtype=np.float32)

    # --- Distance, Piste & Velocity ---
    @property
    def distance_m(self) -> float:
        return float(self.raw[0]) * PISTE_HALF_LENGTH

    @property
    def closing_speed_mps(self) -> float:
        return float(self.raw[1]) * 5.0

    @property
    def my_piste_x(self) -> float:
        return float(self.raw[2]) * PISTE_HALF_LENGTH

    @property
    def my_vx(self) -> float:
        return float(self.raw[3]) * 5.0

    @property
    def rear_wall_margin_m(self) -> float:
        return PISTE_HALF_LENGTH + self.my_piste_x

    @property
    def opp_wall_margin_m(self) -> float:
        return PISTE_HALF_LENGTH - (self.my_piste_x + self.distance_m)

    @property
    def measure(self) -> Measure:
        d = self.distance_m
        if d < 1.15:
            return Measure.INFIGHTING
        if d < 1.65:
            return Measure.EXTENSION
        if d < 2.25:
            return Measure.LUNGE
        if d < 2.85:
            return Measure.STEP_LUNGE
        return Measure.OUT_OF_MEASURE

    # --- Self Posture & State ---
    @property
    def my_com_offset(self) -> float:
        return float(self.raw[4])

    @property
    def my_footwork_code(self) -> int:
        return int(round(float(self.raw[5]) * 7.0))

    @property
    def my_is_leaping(self) -> bool:
        return self.my_footwork_code == 8

    @property
    def my_action_cooldown(self) -> float:
        return float(self.raw[6])

    @property
    def my_arm_ext(self) -> float:
        return float(self.raw[7])

    @property
    def my_line(self) -> GuardLine:
        return GuardLine(max(0, min(7, int(round(float(self.raw[8]) * 3.0)))))

    @property
    def my_wrist_pitch(self) -> float:
        return float(self.raw[14])

    @property
    def my_wrist_yaw(self) -> float:
        return float(self.raw[15])

    @property
    def my_wrist_omega_pitch(self) -> float:
        return float(self.raw[16]) * 20.0

    @property
    def my_wrist_omega_yaw(self) -> float:
        return float(self.raw[17]) * 20.0

    # --- Opponent Posture & State ---
    @property
    def opp_com_offset(self) -> float:
        return float(self.raw[9])

    @property
    def opp_footwork_code(self) -> int:
        return int(round(float(self.raw[10]) * 7.0))

    @property
    def opp_action_cooldown(self) -> float:
        return float(self.raw[11])

    @property
    def opp_arm_ext(self) -> float:
        return float(self.raw[12])

    @property
    def opp_line(self) -> GuardLine:
        return GuardLine(max(0, min(7, int(round(float(self.raw[13]) * 3.0)))))

    @property
    def opp_is_lunging(self) -> bool:
        return self.opp_footwork_code in (4, 5)  # LungeDrive / LungeHold

    @property
    def opp_is_recovering(self) -> bool:
        return self.opp_footwork_code == 6  # Recovering

    @property
    def opp_is_fleching(self) -> bool:
        return self.opp_footwork_code == 7

    @property
    def opp_is_leaping(self) -> bool:
        return self.opp_footwork_code == 8

    @property
    def opp_lunging(self) -> bool:
        """True when opponent is in LungeDrive, LungeHold, or Fleche."""
        return self.opp_footwork_code in (4, 5, 7)

    @property
    def opp_recovering(self) -> bool:
        return self.opp_footwork_code == 6

    # --- Blades (relative to self guard, ego frame) ---
    @property
    def my_blade_pts(self) -> np.ndarray:
        """Shape (4, 3): 1/4, 2/4, 3/4, tip relative to self guard."""
        return self.raw[18:30].reshape(4, 3)

    @property
    def opp_blade_pts(self) -> np.ndarray:
        """Shape (4, 3): opponent 1/4, 2/4, 3/4, tip relative to self guard."""
        return self.raw[30:42].reshape(4, 3)

    @property
    def my_tip(self) -> np.ndarray:
        return self.raw[27:30]

    @property
    def opp_tip(self) -> np.ndarray:
        return self.raw[39:42]

    @property
    def opp_tip_y(self) -> float:
        """Approximate world height (m) of opponent's blade tip (self guard ~1.24 m + ego dy)."""
        base_y = 1.24 + (0.08 if self.my_stance == Stance.HIGH else (-0.12 if self.my_stance == Stance.DEEP else (-0.20 if self.my_stance == Stance.DUCK else 0.0)))
        return base_y + float(self.raw[40])

    @property
    def blade_contact(self) -> bool:
        """True when blades are in close contact or active bind leverage."""
        return self.blade_gap_m < 0.14 or self.my_bind_loss > 0.05 or self.opp_bind_loss > 0.05

    @property
    def my_blade_deflection(self) -> float:
        """Alias for my_bind_loss (blade deflection / leverage loss under opponent contact)."""
        return self.my_bind_loss

    @property
    def opp_forte(self) -> np.ndarray:
        return self.raw[30:33]

    @property
    def opp_foible(self) -> np.ndarray:
        return self.raw[36:39]

    @property
    def blade_gap_m(self) -> float:
        """Approximate minimum distance between my mid-blade and opponent mid-blade."""
        d_mid = np.linalg.norm(self.raw[21:24] - self.raw[36:39])
        d_tip = np.linalg.norm(self.raw[24:27] - self.raw[33:36])
        return float(min(d_mid, d_tip))

    # --- Bout, RoW, Bind, Handedness, Stance, Stamina ---
    @property
    def weapon(self) -> Weapon:
        return _decode_weapon(float(self.raw[42]))

    @property
    def row_owner(self) -> int:
        """+1 = self, -1 = opponent, 0 = neutral / Épée."""
        v = float(self.raw[43])
        return 1 if v > 0.5 else (-1 if v < -0.5 else 0)

    @property
    def have_row(self) -> bool:
        return self.row_owner == 1

    @property
    def opp_has_row(self) -> bool:
        return self.row_owner == -1

    @property
    def corps_a_corps_ratio(self) -> float:
        return float(self.raw[44])

    @property
    def clock_ratio(self) -> float:
        return float(self.raw[45])

    @property
    def score_diff(self) -> int:
        return int(round(float(self.raw[46]) * 15.0))

    @property
    def phase(self) -> MatchPhase:
        return MatchPhase(max(0, min(4, int(round(float(self.raw[47]) * 4.0)))))

    @property
    def is_pre_action(self) -> bool:
        return self.phase in (MatchPhase.TOUCH_SCORED, MatchPhase.HALT_CORPS_A_CORPS)

    @property
    def row_reason(self) -> RowReason:
        return RowReason(max(0, min(5, int(round(float(self.raw[48]) * 5.0)))))

    @property
    def my_bind_loss(self) -> float:
        return float(self.raw[49])

    @property
    def opp_bind_loss(self) -> float:
        return float(self.raw[50])

    @property
    def same_handed(self) -> bool:
        return float(self.raw[51]) >= 0.0 if len(self.raw) > 51 else True

    @property
    def my_stance(self) -> Stance:
        return _decode_stance(float(self.raw[52])) if len(self.raw) > 52 else Stance.STANDARD

    @property
    def my_stamina(self) -> float:
        return float(self.raw[53]) if len(self.raw) > 53 else 1.0

    @property
    def stamina_fatigued(self) -> bool:
        return self.my_stamina < 0.35

    @property
    def opp_stance(self) -> Stance:
        return _decode_stance(float(self.raw[54])) if len(self.raw) > 54 else Stance.STANDARD

    # --- Tip Velocities & Opponent Sword Hand (obs[55..64]) ---
    @property
    def my_tip_vel(self) -> np.ndarray:
        if len(self.raw) >= 58:
            return self.raw[55:58] * 15.0
        return np.zeros(3, dtype=np.float32)

    @property
    def opp_tip_vel(self) -> np.ndarray:
        if len(self.raw) >= 61:
            return self.raw[58:61] * 15.0
        return np.zeros(3, dtype=np.float32)

    @property
    def incoming_threat_speed(self) -> float:
        """Speed (m/s) at which opponent's blade tip is moving directly toward me (`-x` in ego)."""
        return float(-self.opp_tip_vel[0])

    @property
    def opp_hand_pos(self) -> np.ndarray:
        """Opponent sword-wrist 3D position relative to my guard (ego frame, meters)."""
        if len(self.raw) >= 64:
            return self.raw[61:64]
        return self.opp_forte

    @property
    def my_score(self) -> int:
        """My absolute touch count in the current bout."""
        if len(self.raw) >= 67:
            return int(round(float(self.raw[64]) * 15.0))
        return max(0, self.score_diff)

    @property
    def opp_score(self) -> int:
        """Opponent's absolute touch count in the current bout."""
        if len(self.raw) >= 67:
            return int(round(float(self.raw[65]) * 15.0))
        return max(0, -self.score_diff)

    @property
    def score_limit(self) -> int:
        """Bout target score (e.g. 5 for Poules, 15 for Direct Elimination)."""
        if len(self.raw) >= 67:
            return max(1, int(round(float(self.raw[66]) * 15.0)))
        return 15

    @property
    def touches_to_win(self) -> int:
        """Touches I still need to win the bout."""
        return max(0, self.score_limit - self.my_score)

    @property
    def opp_touches_to_win(self) -> int:
        """Touches opponent still needs to win the bout."""
        return max(0, self.score_limit - self.opp_score)

    @property
    def is_trailing(self) -> bool:
        """True when behind on score (`my_score < opp_score`)."""
        return self.my_score < self.opp_score

    @property
    def is_la_belle(self) -> bool:
        """True on sudden-death tie at `score_limit - 1` (e.g. 14-14 or 4-4)."""
        return self.my_score == self.score_limit - 1 and self.opp_score == self.score_limit - 1

    @property
    def my_height_norm(self) -> float:
        """Normalized own height `(H_me - 1.80) / 0.20` (`0.0` at 1.80 m default)."""
        if len(self.raw) >= 69:
            return float(self.raw[67])
        return 0.0

    @property
    def opp_height_norm(self) -> float:
        """Normalized opponent height `(H_opp - 1.80) / 0.20` (`0.0` at 1.80 m default)."""
        if len(self.raw) >= 69:
            return float(self.raw[68])
        return 0.0

    @property
    def my_height_m(self) -> float:
        """Own physical height in meters (`default = 1.80 m`)."""
        return 1.80 + 0.20 * self.my_height_norm

    @property
    def opp_height_m(self) -> float:
        """Opponent physical height in meters (`default = 1.80 m`)."""
        return 1.80 + 0.20 * self.opp_height_norm

    @property
    def my_momentum(self) -> float:
        """Own directional footwork momentum in `[-1.0, +1.0]` (`+1.0` forward march, `-1.0` retreat)."""
        if len(self.raw) >= 70:
            return float(self.raw[69])
        return 0.0

    @property
    def opp_momentum(self) -> float:
        """Opponent directional footwork momentum in `[-1.0, +1.0]`."""
        if len(self.raw) >= 71:
            return float(self.raw[70])
        return 0.0


class BatchObservationView:
    """Vectorized NumPy view over `(N, 71)` ego observations for fast RL & parallel bot pools."""

    def __init__(self, raw: np.ndarray) -> None:
        self.raw = np.asarray(raw, dtype=np.float32)
        if self.raw.ndim != 2:
            raise ValueError(f"Expected 2D (N, OBS_DIM) array, got shape {self.raw.shape}")

    @property
    def distance_m(self) -> np.ndarray:
        return self.raw[:, 0] * PISTE_HALF_LENGTH

    @property
    def closing_speed_mps(self) -> np.ndarray:
        return self.raw[:, 1] * 5.0

    @property
    def my_stamina(self) -> np.ndarray:
        return self.raw[:, 53]

    @property
    def same_handed(self) -> np.ndarray:
        return self.raw[:, 51] >= 0.0

    @property
    def row_owner(self) -> np.ndarray:
        return self.raw[:, 43]

    @property
    def incoming_threat_speed(self) -> np.ndarray:
        return -self.raw[:, 58] * 15.0

    @property
    def opp_hand_pos(self) -> np.ndarray:
        return self.raw[:, 61:64]

    @property
    def score_limit(self) -> np.ndarray:
        """Bout target score per environment (e.g. 5 for Poules, 15 for Direct Elimination)."""
        if self.raw.shape[1] >= 67:
            return np.maximum(1, np.rint(self.raw[:, 66] * 15.0)).astype(np.int32)
        return np.full(self.raw.shape[0], 15, dtype=np.int32)

    @property
    def my_momentum(self) -> np.ndarray:
        return self.raw[:, 69]

    @property
    def opp_momentum(self) -> np.ndarray:
        return self.raw[:, 70]

    def at(self, idx: int) -> ObservationView:
        return ObservationView(self.raw[idx])
