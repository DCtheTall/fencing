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
        # Crisp 5-tick beat: 2 ticks tight cock, 3 ticks sharp snap across opponent's blade
        _, pitch, yaw = AimSolver.aim_at_point(obs, opp_mid, line=target_line, flat_reach=(obs.weapon == Weapon.EPEE))
        if self.ticks < 2:
            yaw_cmd = max(-1.0, min(1.0, yaw + (0.14 if target_line == GuardLine.QUARTE else -0.14)))
        else:
            yaw_cmd = max(-1.0, min(1.0, yaw + (-0.22 if target_line == GuardLine.QUARTE else 0.22)))
        fw = Footwork.ADVANCE if (self.advance and self.ticks < 4) else Footwork.IDLE
        status = SkillStatus.DONE if self.ticks >= 5 else SkillStatus.RUNNING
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
        stance: Stance | None = None,
    ) -> None:
        super().__init__()
        self.to_line = to_line
        self.finish_target = finish_target
        self.lunge = lunge
        self.stance = stance

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        st_cmd = self.stance if self.stance is not None else obs.my_stance
        if self.ticks < 3:
            # Crisp 3-tick forte engagement then immediate transport into `to_line`
            start_line = GuardLine.SIXTE if self.to_line in (GuardLine.SEPTIME, GuardLine.OCTAVE) else GuardLine.QUARTE
            line = start_line if self.ticks < 1 else self.to_line
            _, pitch, yaw = AimSolver.aim_at_point(
                obs, obs.opp_foible, line=line, flat_reach=(obs.weapon == Weapon.EPEE)
            )
            return RawAction(
                footwork=Footwork.ADVANCE, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=st_cmd
            ), SkillStatus.RUNNING
        # Simultaneous transport + lunge finish in opposition
        line, pitch, yaw = AimSolver.aim_at_zone(
            obs, self.finish_target, line=self.to_line, lead_ticks=3.0, flat_reach=(obs.weapon == Weapon.EPEE)
        )
        fw = Footwork.LUNGE if (self.lunge and self.ticks < 14) else Footwork.RECOVER
        status = SkillStatus.DONE if self.ticks >= 18 else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=st_cmd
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

    def __init__(
        self,
        target: TargetZone = TargetZone.TORSO,
        lunge: bool = False,
        windup_ticks: int = 4,
    ) -> None:
        super().__init__()
        self.target = target
        self.lunge = lunge
        self.windup_ticks = max(2, windup_ticks)

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        line, base_pitch, yaw = AimSolver.aim_at_zone(obs, self.target, line=GuardLine.SIXTE, lead_ticks=2.0)
        if self.ticks < self.windup_ticks:
            # Crisp upward cock of the wrist to clear opponent's guard
            pitch = min(1.0, max(0.70, base_pitch + 0.65))
            fw = Footwork.ADVANCE
        elif self.ticks < self.windup_ticks + 9:
            # Snap downward to whip the flexible foible over the guard onto target
            pitch = max(-1.0, min(-0.85, base_pitch - 0.80))
            fw = Footwork.LUNGE if self.lunge else Footwork.ADVANCE
        else:
            pitch = base_pitch
            fw = Footwork.RECOVER
        status = SkillStatus.DONE if self.ticks >= self.windup_ticks + 13 else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=obs.my_stance
        ), status


class SabreCut(Skill):
    """High-speed Sabre cut (Head, Flank, Chest, or Arm) with continuous whip-through impact."""

    name = "SabreCut"

    def __init__(
        self,
        zone: TargetZone = TargetZone.MASK,
        lunge: bool = True,
        stance: Stance | None = None,
        cut_ticks: int = 8,
        feint_high: bool = False,
    ) -> None:
        super().__init__()
        self.zone = zone
        self.lunge = lunge
        self.stance = stance
        self.cut_ticks = max(6, cut_ticks)
        self.feint_high = feint_high

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        st = self.stance if self.stance is not None else obs.my_stance
        # Explosive Sabre cut: 3-tick high/wide cock (or high head feint to draw Quinte!)
        # while launching lunge, then full-torque snap through target.
        if self.ticks < 3:
            fw = Footwork.LUNGE if (self.lunge and self.ticks >= 2) else Footwork.ADVANCE
            if self.feint_high:
                line, pitch, yaw = GuardLine.QUARTE, 0.94, 0.04
            elif self.zone == TargetZone.FLANK:
                line, pitch, yaw = GuardLine.TIERCE, 0.35, 0.88
            elif self.zone == TargetZone.CHEST:
                line, pitch, yaw = GuardLine.QUARTE, 0.48, -0.85
            elif self.zone == TargetZone.FRONT_ARM:
                line, pitch, yaw = GuardLine.TIERCE, 0.68, 0.15
            else:
                # In opposite-handed (RvL) Sabre, Quarte collides with opponent's Quarte;
                # cut to the mask from the open outside Tierce line!
                if obs.same_handed:
                    line, pitch, yaw = GuardLine.QUARTE, 0.94, 0.04
                else:
                    line, pitch, yaw = GuardLine.TIERCE, 0.94, -0.22
        elif self.ticks < 3 + self.cut_ticks:
            fw = Footwork.LUNGE if self.lunge else Footwork.ADVANCE
            if self.zone == TargetZone.FLANK:
                line, pitch, yaw = GuardLine.TIERCE, -0.35, -0.45
            elif self.zone == TargetZone.CHEST:
                line, pitch, yaw = GuardLine.QUARTE, -0.35, 0.42
            elif self.zone == TargetZone.FRONT_ARM:
                line, pitch, yaw = GuardLine.TIERCE, -0.60, 0.10
            else:
                if obs.same_handed:
                    line, pitch, yaw = GuardLine.QUARTE, -0.82, 0.04
                else:
                    line, pitch, yaw = GuardLine.TIERCE, -0.82, -0.22
        else:
            fw = Footwork.RECOVER
            line = GuardLine.TIERCE if self.zone in (TargetZone.FLANK, TargetZone.FRONT_ARM) else GuardLine.QUARTE
            pitch, yaw = 0.28, 0.0

        status = SkillStatus.DONE if self.ticks >= 6 + self.cut_ticks else SkillStatus.RUNNING
        return RawAction(
            footwork=fw,
            arm=Arm.EXTEND,
            line=line,
            wrist_pitch=max(-1.0, min(1.0, pitch)),
            wrist_yaw=max(-1.0, min(1.0, yaw)),
            stance=st,
        ), status


class DefensiveParry(Skill):
    """Single-tempo adaptive parry (auto-selects optimal line from opponent tip/line).

    Finishes (`DONE`) as soon as blade contact is made or `max_ticks` elapse, letting
    the caller chain into any custom riposte (`Flick`, `SabreCut`, `Lunge`, etc.).
    """

    name = "DefensiveParry"

    def __init__(
        self,
        parry_line: GuardLine | None = None,
        use_duck: bool = False,
        retreat: bool = False,
        max_ticks: int = 10,
    ) -> None:
        super().__init__()
        self.parry_line = parry_line
        self.use_duck = use_duck
        self.retreat = retreat
        self.max_ticks = max_ticks

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        if self.parry_line is not None:
            line = self.parry_line
        elif obs.weapon == Weapon.SABRE and obs.opp_tip_y > 1.38:
            line = GuardLine.QUINTE
        else:
            line = AimSolver.counter_opposition_line(obs)
        st = Stance.DUCK if (self.use_duck and obs.my_stamina > 0.36) else Stance.DEEP
        fw = Footwork.RETREAT if (self.retreat and obs.rear_wall_margin_m > 1.25) else Footwork.IDLE
        done = obs.blade_contact or self.ticks + 1 >= self.max_ticks
        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=line,
            wrist_pitch=0.12 if line == GuardLine.QUINTE else 0.0,
            wrist_yaw=0.0,
            stance=st,
        ), (SkillStatus.DONE if done else SkillStatus.RUNNING)


class BeatPrep(Skill):
    """Crisp forte blade-beat preparation to disrupt Point-in-Line or high guard before attacking."""

    name = "BeatPrep"

    def __init__(self, beat_line: GuardLine = GuardLine.QUARTE, advance: bool = True, max_ticks: int = 8) -> None:
        super().__init__()
        self.beat_line = beat_line
        self.advance = advance
        self.max_ticks = max_ticks

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        line, pitch, yaw = AimSolver.aim_at_point(obs, obs.opp_foible, line=self.beat_line)
        fw = Footwork.ADVANCE if (self.advance and obs.distance_m > 1.75) else Footwork.IDLE
        done = obs.blade_contact or self.ticks + 1 >= self.max_ticks
        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL if self.ticks < 2 else Arm.EXTEND,
            line=line,
            wrist_pitch=max(-1.0, min(1.0, pitch * 0.7)),
            wrist_yaw=max(-1.0, min(1.0, yaw * 0.85)),
            stance=Stance.DEEP if obs.my_stamina > 0.35 else Stance.STANDARD,
        ), (SkillStatus.DONE if done else SkillStatus.RUNNING)
