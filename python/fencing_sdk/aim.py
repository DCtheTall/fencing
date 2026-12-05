"""Weapon-aware 3D AimSolver mapping ego-frame targets into normalized `(line, wrist_pitch, wrist_yaw)`."""

from __future__ import annotations

import math
import numpy as np

from fencing_sdk.obs import ObservationView
from fencing_sdk.types import (
    GUARD_LINE_OFFSETS,
    GuardLine,
    Stance,
    TargetZone,
    WEAPON_WRIST_ROM,
    Weapon,
)

# Guard-line natural pitch/yaw bias mirrors `sim-core::fencer.rs`
_LINE_PITCH_BIAS: dict[GuardLine, float] = {
    GuardLine.PRIME: -0.78,
    GuardLine.SECONDE: -0.48,
    GuardLine.TIERCE: 0.06,
    GuardLine.QUARTE: 0.04,
    GuardLine.SIXTE: 0.04,
    GuardLine.QUINTE: 0.08,
    GuardLine.SEPTIME: -0.14,
    GuardLine.OCTAVE: -0.14,
}


def _stance_height_delta(stance: Stance) -> float:
    """Vertical offset (m) of opponent's torso/mask relative to Standard en-garde."""
    if stance == Stance.HIGH:
        return 0.08
    if stance == Stance.DEEP:
        return -0.12
    if stance == Stance.DUCK:
        return -0.24
    return 0.0


class AimSolver:
    """Converts high-level 3D targets or body zones into weapon-ROM-normalized wrist commands."""

    @staticmethod
    def estimate_zone_target(obs: ObservationView, zone: TargetZone) -> np.ndarray:
        """Estimates 3D ego-frame target coordinates relative to `my_guard`."""
        if zone == TargetZone.HAND:
            hand = obs.opp_hand_pos
            # Aim just behind the bell guard onto the exposed wrist/forearm; if our guard is
            # already close to theirs (< 0.68 m), shift onto the upper forearm/shoulder so
            # we never pitch wildly at a bell guard 15 cm in front of our own hand.
            if float(hand[0]) < 0.68:
                return np.array(
                    [max(0.78, float(hand[0]) + 0.24), float(hand[1]) + 0.02, float(hand[2]) * 0.75],
                    dtype=np.float32,
                )
            return np.array(
                [float(hand[0]) + 0.09, float(hand[1]) + 0.02, float(hand[2])],
                dtype=np.float32,
            )

        # Estimate opponent torso center X from distance and my arm extension
        # My guard sits roughly ~0.55..0.90 m ahead of my pelvis depending on arm extension.
        my_guard_ahead = 0.55 + 0.35 * obs.my_arm_ext
        dx = max(0.25, obs.distance_m - my_guard_ahead)
        dy_stance = _stance_height_delta(obs.opp_stance) - _stance_height_delta(obs.my_stance)

        # Lateral & vertical offset of my current guard relative to shoulder (shoulder_y ≈ hip_y + 0.50 = 1.34 m)
        my_line_y, my_line_z = GUARD_LINE_OFFSETS.get(obs.my_line, (0.02, 0.16))
        torso_z = -(0.105 + my_line_z)  # opponent centerline sits near z=0 in piste coords
        base_dy = dy_stance - my_line_y

        if zone == TargetZone.MASK:
            return np.array([dx, 0.20 + base_dy, torso_z], dtype=np.float32)
        if zone == TargetZone.CHEST:
            return np.array([dx, -0.06 + base_dy, torso_z], dtype=np.float32)
        if zone == TargetZone.FLANK:
            flank_z = torso_z + (0.12 if obs.same_handed else -0.12)
            return np.array([dx, -0.30 + base_dy, flank_z], dtype=np.float32)
        if zone == TargetZone.FRONT_ARM:
            hand = obs.opp_hand_pos
            if float(hand[0]) < 0.58:
                return np.array([dx, -0.06 + base_dy, torso_z], dtype=np.float32)
            return np.array(
                [max(0.78, float(hand[0]) + 0.15), max(-0.08, float(hand[1]) + 0.02), float(hand[2]) * 0.85],
                dtype=np.float32,
            )
        if zone == TargetZone.FOOT:
            return np.array(
                [max(0.68, dx - 0.12), -0.92 - _stance_height_delta(obs.my_stance) - my_line_y, torso_z],
                dtype=np.float32,
            )
        # Default: TargetZone.TORSO (center mass of torso lamé, ~1.09 m world height)
        return np.array([dx, -0.22 + base_dy, torso_z], dtype=np.float32)

    @classmethod
    def aim_at_point(
        cls,
        obs: ObservationView,
        target_rel: np.ndarray,
        line: GuardLine | None = None,
        lead_ticks: float = 0.0,
        flat_reach: bool = False,
    ) -> tuple[GuardLine, float, float]:
        """Solves `(guard_line, wrist_pitch, wrist_yaw)` in `[-1, 1]` to point blade at `target_rel`.

        `target_rel` is in ego coordinates relative to `obs`'s *current* guard. If `line` differs
        from `obs.my_line`, the solver automatically compensates for the guard's `(dy, dz)` shift.
        When `flat_reach=True`, clamps pitch so horizontal reach stays >= 97% of full blade length.
        """
        chosen_line = line if line is not None else obs.my_line
        cur_ly, cur_lz = GUARD_LINE_OFFSETS.get(obs.my_line, (0.02, 0.16))
        new_ly, new_lz = GUARD_LINE_OFFSETS.get(chosen_line, (0.02, 0.16))

        tx = max(0.35, float(target_rel[0]) - obs.closing_speed_mps * (lead_ticks / 60.0))
        ty = float(target_rel[1]) - (new_ly - cur_ly)
        tz = float(target_rel[2]) - (new_lz - cur_lz)

        pitch_rad = math.atan2(ty, tx) - _LINE_PITCH_BIAS.get(chosen_line, 0.0)
        if flat_reach:
            pitch_rad = max(-0.20, min(0.20, pitch_rad))
        yaw_rad = math.atan2(tz, tx)

        max_up, max_down, max_yaw = WEAPON_WRIST_ROM[obs.weapon]
        pitch_norm = pitch_rad / max_up if pitch_rad >= 0.0 else pitch_rad / max_down
        yaw_norm = yaw_rad / max_yaw

        return (
            chosen_line,
            float(max(-1.0, min(1.0, pitch_norm))),
            float(max(-1.0, min(1.0, yaw_norm))),
        )

    @classmethod
    def aim_at_zone(
        cls,
        obs: ObservationView,
        zone: TargetZone,
        line: GuardLine | None = None,
        lead_ticks: float = 0.0,
        offset_yz: tuple[float, float] = (0.0, 0.0),
        flat_reach: bool = False,
    ) -> tuple[GuardLine, float, float]:
        pt = cls.estimate_zone_target(obs, zone)
        pt[1] += offset_yz[0]
        pt[2] += offset_yz[1]
        return cls.aim_at_point(obs, pt, line=line, lead_ticks=lead_ticks, flat_reach=flat_reach)

    @staticmethod
    def counter_opposition_line(obs: ObservationView) -> GuardLine:
        """Selects the matching-line counter-opposition guard for Épée/Foil single-light exchanges.

        For same-handed fencers, matching the opponent's high line (`Sixte` vs `Sixte`,
        `Quarte` vs `Quarte`) creates an angled opposition wedge that deflects deep lunges
        instead of trading parallel double touches. For opposite-handed fencers, crosses
        to the mirrored high line (`Sixte` <-> `Quarte`).
        """
        ol = obs.opp_line
        if obs.same_handed:
            if ol in (GuardLine.SIXTE, GuardLine.QUARTE, GuardLine.OCTAVE, GuardLine.SEPTIME):
                return ol
            return GuardLine.SIXTE
        if ol == GuardLine.SIXTE:
            return GuardLine.QUARTE
        if ol == GuardLine.QUARTE:
            return GuardLine.SIXTE
        if ol == GuardLine.OCTAVE:
            return GuardLine.SEPTIME
        if ol == GuardLine.SEPTIME:
            return GuardLine.OCTAVE
        return GuardLine.QUARTE

    @staticmethod
    def best_parry_line(obs: ObservationView) -> GuardLine:
        """Selects the optimal closing parry line based on opponent tip position, velocity, and weapon."""
        tip_y = float(obs.opp_tip[1])
        tip_z = float(obs.opp_tip[2])
        vel_y = float(obs.opp_tip_vel[1])

        if obs.weapon == Weapon.SABRE:
            # High downward head cut -> Quinte (5) early!
            if tip_y > 0.14 or (tip_y > 0.02 and vel_y < -1.5):
                return GuardLine.QUINTE
            if tip_y < -0.18:
                return GuardLine.SECONDE
            return GuardLine.QUARTE if tip_z < 0.0 else GuardLine.TIERCE

        # Foil / Épée: high vs low, inside (-z) vs outside (+z)
        if tip_y < -0.16:
            return GuardLine.SEPTIME if tip_z < 0.0 else GuardLine.OCTAVE
        return GuardLine.QUARTE if tip_z < 0.0 else GuardLine.SIXTE
