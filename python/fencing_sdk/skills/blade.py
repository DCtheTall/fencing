"""Bladework primitives: 3D aiming, Point-in-Line, beats, binds, disengages, flicks, and Sabre cuts."""

from __future__ import annotations

import math

from fencing_sdk.aim import AimSolver
from fencing_sdk.obs import ObservationView
from fencing_sdk.skills.base import Skill, SkillStatus
from fencing_sdk.types import Arm, Footwork, GuardLine, RawAction, Stance, TargetZone, Weapon


class AimAt(Skill):
    """Tracks a 3D target zone with chosen arm state and optional footwork."""

    name = "AimAt"

    def __init__(
        self,
        target: TargetZone = TargetZone.TORSO,
        arm: Arm = Arm.EXTEND,
        line: GuardLine | None = None,
        footwork: Footwork = Footwork.IDLE,
        duration_ticks: int = 10,
        offset_yz: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        super().__init__()
        self.target = target
        self.arm = arm
        self.line = line
        self.footwork = footwork
        self.duration_ticks = duration_ticks
        self.offset_yz = offset_yz

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        line, pitch, yaw = AimSolver.aim_at_zone(
            obs, self.target, line=self.line, lead_ticks=2.0, offset_yz=self.offset_yz
        )
        status = SkillStatus.DONE if self.ticks + 1 >= self.duration_ticks else SkillStatus.RUNNING
        return RawAction(
            footwork=self.footwork, arm=self.arm, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=obs.my_stance
        ), status


class PointInLine(Skill):
    """Establishes and holds a threatening Point-in-Line (Foil/Sabre RoW)."""

    name = "PointInLine"

    def __init__(self, target: TargetZone = TargetZone.TORSO, duration_ticks: int = 24) -> None:
        super().__init__()
        self.target = target
        self.duration_ticks = duration_ticks

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        line, pitch, yaw = AimSolver.aim_at_zone(obs, self.target, line=GuardLine.SIXTE)
        fw = Footwork.RETREAT if obs.distance_m < 1.85 and obs.rear_wall_margin_m > 1.2 else Footwork.IDLE
        status = SkillStatus.DONE if self.ticks + 1 >= self.duration_ticks else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=obs.my_stance
        ), status


class Beat(Skill):
    """Crisp lateral beat against opponent's blade foible."""

    name = "Beat"

    def __init__(self, beat_line: GuardLine | None = None, advance: bool = True) -> None:
        super().__init__()
        self.beat_line = beat_line
        self.advance = advance

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        opp_mid = obs.opp_foible
        target_line = self.beat_line
        if target_line is None:
            target_line = GuardLine.QUARTE if float(opp_mid[2]) < 0.0 else GuardLine.SIXTE
        # First 4 ticks: wind slightly outside opponent blade; next 6 ticks: snap across opponent blade
        _, pitch, yaw = AimSolver.aim_at_point(obs, opp_mid, line=target_line)
        if self.ticks < 4:
            yaw_cmd = max(-1.0, min(1.0, yaw + (0.25 if target_line == GuardLine.QUARTE else -0.25)))
        else:
            yaw_cmd = max(-1.0, min(1.0, yaw + (-0.35 if target_line == GuardLine.QUARTE else 0.35)))
        fw = Footwork.ADVANCE if (self.advance and self.ticks < 8) else Footwork.IDLE
        status = SkillStatus.DONE if self.ticks >= 10 else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=target_line, wrist_pitch=pitch, wrist_yaw=yaw_cmd, stance=obs.my_stance
        ), status


class BindTransport(Skill):
    """Engages forte-on-foible and transports opponent's blade into `to_line`, finishing with a thrust."""

    name = "BindTransport"

    def __init__(
        self,
        to_line: GuardLine = GuardLine.OCTAVE,
        finish_target: TargetZone = TargetZone.TORSO,
        lunge: bool = True,
    ) -> None:
        super().__init__()
        self.to_line = to_line
        self.finish_target = finish_target
        self.lunge = lunge

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        if self.ticks < 10:
            # Close onto opponent's blade in starting high line then sweep to `to_line`
            start_line = GuardLine.SIXTE if self.to_line in (GuardLine.SEPTIME, GuardLine.OCTAVE) else GuardLine.QUARTE
            line = start_line if self.ticks < 4 else self.to_line
            _, pitch, yaw = AimSolver.aim_at_point(obs, obs.opp_foible, line=line)
            return RawAction(
                footwork=Footwork.ADVANCE, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=obs.my_stance
            ), SkillStatus.RUNNING
        # Finish in the transported line
        line, pitch, yaw = AimSolver.aim_at_zone(obs, self.finish_target, line=self.to_line, lead_ticks=3.0)
        fw = Footwork.LUNGE if (self.lunge and self.ticks < 20) else Footwork.IDLE
        status = SkillStatus.DONE if self.ticks >= 24 else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=obs.my_stance
        ), status


class Disengage(Skill):
    """Smooth semicircular tip evasion around opponent's blade into the open line, then finish."""

    name = "Disengage"

    def __init__(
        self,
        around: str = "under",
        finish_target: TargetZone = TargetZone.TORSO,
        lunge: bool = True,
    ) -> None:
        super().__init__()
        self.around = around
        self.finish_target = finish_target
        self.lunge = lunge
        self._start_line: GuardLine = GuardLine.SIXTE
        self._end_line: GuardLine = GuardLine.QUARTE

    def reset(self) -> None:
        super().reset()

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        if self.ticks == 0:
            self._start_line = obs.my_line
            self._end_line = GuardLine.QUARTE if self._start_line in (GuardLine.SIXTE, GuardLine.OCTAVE, GuardLine.TIERCE) else GuardLine.SIXTE

        if self.ticks < 8:
            # Circular evasion arc around opponent's guard/foible
            t = (self.ticks + 1) / 8.0
            sign_y = -1.0 if self.around == "under" else 1.0
            arc_y = sign_y * 0.22 * math.sin(math.pi * t)
            dir_z = -1.0 if self._end_line == GuardLine.QUARTE else 1.0
            arc_z = dir_z * 0.20 * (1.0 - math.cos(math.pi * t)) * 0.5
            line, pitch, yaw = AimSolver.aim_at_zone(
                obs, self.finish_target, line=self._end_line, offset_yz=(arc_y, arc_z)
            )
            return RawAction(
                footwork=Footwork.ADVANCE, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=obs.my_stance
            ), SkillStatus.RUNNING

        line, pitch, yaw = AimSolver.aim_at_zone(obs, self.finish_target, line=self._end_line, lead_ticks=3.0)
        fw = Footwork.LUNGE if (self.lunge and self.ticks < 18) else Footwork.IDLE
        status = SkillStatus.DONE if self.ticks >= 22 else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=obs.my_stance
        ), status


class Flick(Skill):
    """Upward wind-up followed by a sharp downward wrist whip to arc the tip onto target (Foil/Épée)."""

    name = "Flick"

    def __init__(self, target: TargetZone = TargetZone.TORSO, lunge: bool = False) -> None:
        super().__init__()
        self.target = target
        self.lunge = lunge

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        line, base_pitch, yaw = AimSolver.aim_at_zone(obs, self.target, line=GuardLine.SIXTE, lead_ticks=2.0)
        if self.ticks < 8:
            # Raise tip cleanly above opponent's guard
            pitch = min(1.0, max(0.75, base_pitch + 0.70))
            fw = Footwork.ADVANCE
        elif self.ticks < 16:
            # Snap downward to whip the foible over the guard onto target
            pitch = max(-1.0, min(-0.80, base_pitch - 0.75))
            fw = Footwork.LUNGE if self.lunge else Footwork.IDLE
        else:
            pitch = base_pitch
            fw = Footwork.RECOVER
        status = SkillStatus.DONE if self.ticks >= 22 else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=obs.my_stance
        ), status


class SabreCut(Skill):
    """High-speed Sabre cut (Head, Flank, Chest, or Arm) with crisp biological wrist snap."""

    name = "SabreCut"

    def __init__(self, zone: TargetZone = TargetZone.MASK, lunge: bool = True) -> None:
        super().__init__()
        self.zone = zone
        self.lunge = lunge

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        if self.zone == TargetZone.MASK:
            line = GuardLine.QUARTE
            wind_p, cut_p, yaw = 0.90, -0.68, 0.04
        elif self.zone == TargetZone.FLANK:
            line = GuardLine.TIERCE
            wind_p, cut_p, yaw = 0.55, -0.45, 0.42
        elif self.zone == TargetZone.FRONT_ARM:
            line = GuardLine.TIERCE
            wind_p, cut_p, yaw = 0.45, -0.55, 0.15
        else:
            line = GuardLine.QUARTE
            wind_p, cut_p, yaw = 0.65, -0.42, -0.35

        if self.ticks < 7:
            fw = Footwork.ADVANCE
            pitch = wind_p
        elif self.ticks < 18:
            fw = Footwork.LUNGE if self.lunge else Footwork.IDLE
            pitch = cut_p
        else:
            fw = Footwork.RECOVER
            pitch = 0.15
        status = SkillStatus.DONE if self.ticks >= 23 else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=obs.my_stance
        ), status
