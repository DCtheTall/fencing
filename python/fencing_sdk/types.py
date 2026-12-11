"""Core enums, loadouts, zero-sum fencer stats, and low-level action types for `fencing_sdk`."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum, Enum
from typing import Sequence
import numpy as np


class Weapon(str, Enum):
    EPEE = "epee"
    FOIL = "foil"
    SABRE = "sabre"


class Footwork(IntEnum):
    IDLE = 0
    ADVANCE = 1
    RETREAT = 2
    LUNGE = 3
    RECOVER = 4
    FLECHE = 5
    LEAP = 6


class Arm(IntEnum):
    NEUTRAL = 0
    EXTEND = 1
    RETRACT = 2


class GuardLine(IntEnum):
    """Canonical FIE guard lines (discriminants match `sim-core` `GuardLine`)."""

    QUARTE = 0   # High inside (Line 4)
    SIXTE = 1    # High outside (Line 6)
    SEPTIME = 2  # Low inside (Line 7)
    OCTAVE = 3   # Low outside (Line 8)
    QUINTE = 4   # High overhead horizontal (Line 5, Sabre head parry)
    PRIME = 5    # Pronated high-inside downward sweep (Line 1)
    SECONDE = 6  # Pronated low-outside flank parry (Line 2)
    TIERCE = 7   # Pronated high-outside guard (Line 3, Sabre en-garde)


class Stance(IntEnum):
    """Discrete stance depth tiers (discriminants match `sim-core` `StanceDepth`)."""

    STANDARD = 0  # hip_y = 0.84 m, balanced
    DEEP = 1      # hip_y = 0.72 m, fastest footwork & reversals, higher stamina burn
    HIGH = 2      # hip_y = 0.92 m, fastest stamina recovery, slower footwork
    DUCK = 3      # hip_y = 0.64 m + forward torso duck, shrinks target & max balance (parry-riposte)


class BladeFirmness(str, Enum):
    FLEXIBLE = "flexible"
    MEDIUM = "medium"
    FIRM = "firm"
    EXTRA_FIRM = "extra_firm"


class TargetZone(str, Enum):
    TORSO = "torso"
    MASK = "mask"
    HAND = "hand"
    FRONT_ARM = "front_arm"
    FLANK = "flank"
    CHEST = "chest"
    FOOT = "foot"


class Measure(str, Enum):
    OUT_OF_MEASURE = "out_of_measure"
    STEP_LUNGE = "step_lunge"
    LUNGE = "lunge"
    EXTENSION = "extension"
    INFIGHTING = "infighting"


class MatchPhase(IntEnum):
    FENCE = 0
    LOCKOUT = 1
    TOUCH_SCORED = 2
    HALT_CORPS_A_CORPS = 3
    MATCH_OVER = 4


class RowReason(IntEnum):
    NONE = 0
    POINT_IN_LINE = 1
    ATTACK = 2
    BEAT_ATTACK = 3
    PARRY_RIPOSTE = 4
    ATTACK_NO = 5


# Mirrors `sim-core::FENCER_STAT_WEIGHTS`
FENCER_STAT_WEIGHTS = np.array([1.20, 1.00, 1.30, 1.00, 0.80, 0.70], dtype=np.float64)

# Weapon-specific biological wrist ROM limits (radians, mirrors `sim-core::BladeParams::for_weapon`)
WEAPON_WRIST_ROM: dict[Weapon, tuple[float, float, float]] = {
    Weapon.EPEE: (0.85, 0.56, 0.85),   # (pitch_up, pitch_down, yaw)
    Weapon.FOIL: (1.00, 0.62, 1.00),
    Weapon.SABRE: (1.45, 0.78, 1.30),
}

# Ego-frame guard-line (dy, dz) offsets relative to shoulder (mirrors `sim-core::guard_line_offsets`)
GUARD_LINE_OFFSETS: dict[GuardLine, tuple[float, float]] = {
    GuardLine.PRIME: (0.14, -0.22),
    GuardLine.SECONDE: (-0.26, 0.22),
    GuardLine.TIERCE: (0.04, 0.20),
    GuardLine.QUARTE: (0.02, -0.15),
    GuardLine.QUINTE: (0.36, 0.12),
    GuardLine.SIXTE: (0.02, 0.16),
    GuardLine.SEPTIME: (-0.34, -0.16),
    GuardLine.OCTAVE: (-0.34, 0.18),
}


@dataclass(frozen=True)
class FencerStats:
    """Zero-sum weighted 6-stat build (`each in [-1.0, +1.0]`, `sum(w_i * s_i) == 0`)."""

    max_blade_torque: float = 0.0        # w=1.20, [0.80x, 1.20x]
    max_whip_force: float = 0.0          # w=1.00, [0.75x, 1.25x]
    movement_speed: float = 0.0          # w=1.30, [0.84x, 1.16x]
    direction_change_speed: float = 0.0  # w=1.00, [0.75x, 1.25x]
    stamina_burn_eff: float = 0.0        # w=0.80, [1.25x, 0.75x] (+1 = 25% slower burn)
    stamina_regen_rate: float = 0.0      # w=0.70, [0.72x, 1.28x]

    @classmethod
    def normalized(cls, raw: Sequence[float]) -> "FencerStats":
        """Projects an arbitrary 6-stat request onto `[-1, 1]^6` with exact zero weighted sum."""
        s = np.array([float(raw[i]) if np.isfinite(raw[i]) else 0.0 for i in range(6)], dtype=np.float64)
        s = np.clip(s, -1.0, 1.0)
        w = FENCER_STAT_WEIGHTS
        for _ in range(8):
            wsum = float(np.dot(w, s))
            if abs(wsum) < 1e-12:
                break
            free = (s > -1.0 + 1e-12) if wsum > 0.0 else (s < 1.0 - 1e-12)
            denom = float(np.sum((w[free]) ** 2))
            if denom <= 1e-12:
                break
            lam = wsum / denom
            s[free] = np.clip(s[free] - lam * w[free], -1.0, 1.0)
        return cls(*[float(v) for v in s])

    @classmethod
    def from_60pt(
        cls,
        torque: float,
        whip: float,
        speed: float,
        agility: float,
        efficiency: float,
        regen: float,
    ) -> "FencerStats":
        """Convert 60-point archetype table (`baseline=10, range=[4, 16]`) to zero-sum stats."""
        return cls.normalized([
            (torque - 10.0) / 6.0,
            (whip - 10.0) / 6.0,
            (speed - 10.0) / 6.0,
            (agility - 10.0) / 6.0,
            (efficiency - 10.0) / 6.0,
            (regen - 10.0) / 6.0,
        ])

    def to_list(self) -> list[float]:
        return [
            self.max_blade_torque,
            self.max_whip_force,
            self.movement_speed,
            self.direction_change_speed,
            self.stamina_burn_eff,
            self.stamina_regen_rate,
        ]

    def is_default(self) -> bool:
        return all(abs(v) < 1e-9 for v in self.to_list())


@dataclass(frozen=True)
class Loadout:
    """Per-fencer equipment, handedness, stance, and zero-sum stat configuration."""

    weapon: Weapon = Weapon.EPEE
    left_handed: bool = False
    french_grip: bool = False
    firmness: BladeFirmness = BladeFirmness.MEDIUM
    rest_arc_cm: float = 0.0
    initial_stance: Stance = Stance.STANDARD
    stats: FencerStats = field(default_factory=FencerStats)
    shoe_color: tuple[float, float, float] | None = None
    height_m: float = 1.80
    gender: str | None = None  # Optional 3D model gender ("female" | "male")

    def effective_french_grip(self) -> bool:
        return self.french_grip and self.weapon == Weapon.EPEE


@dataclass(frozen=True)
class RawAction:
    """Single 60 Hz tick motor command mapping 1:1 to `sim-core::InputState`."""

    footwork: Footwork = Footwork.IDLE
    arm: Arm = Arm.NEUTRAL
    line: GuardLine = GuardLine.SIXTE
    wrist_pitch: float = 0.0
    wrist_yaw: float = 0.0
    stance: Stance = Stance.STANDARD

    def to_vec(self) -> np.ndarray:
        return np.array(
            [
                float(int(self.footwork)),
                float(int(self.arm)),
                float(int(self.line)),
                float(np.clip(self.wrist_pitch, -1.0, 1.0)),
                float(np.clip(self.wrist_yaw, -1.0, 1.0)),
                float(int(self.stance)),
            ],
            dtype=np.float32,
        )

    def to_dict(self) -> dict[str, float | int]:
        return {
            "footwork": int(self.footwork),
            "arm": int(self.arm),
            "line": int(self.line),
            "wrist_pitch": float(np.clip(self.wrist_pitch, -1.0, 1.0)),
            "wrist_yaw": float(np.clip(self.wrist_yaw, -1.0, 1.0)),
            "stance": int(self.stance),
        }
