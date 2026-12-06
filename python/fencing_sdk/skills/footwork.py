"""Footwork, distance management, and stance-transition skills."""

from __future__ import annotations

from fencing_sdk.aim import AimSolver
from fencing_sdk.obs import ObservationView
from fencing_sdk.skills.base import Skill, SkillStatus
from fencing_sdk.types import Arm, Footwork, GuardLine, RawAction, Stance, TargetZone, Weapon


class HoldMeasure(Skill):
    """Maintains a target distance (`target_dist_m ± tolerance_m`) with smooth micro-steps."""

    name = "HoldMeasure"

    def __init__(
        self,
        target_dist_m: float = 2.15,
        tolerance_m: float = 0.14,
        stance: Stance | None = None,
        line: GuardLine | None = None,
        duration_ticks: int = 12,
        wall_safety_m: float = 1.2,
        track_target: TargetZone | None = None,
        arm: Arm = Arm.NEUTRAL,
    ) -> None:
        super().__init__()
        self.target_dist_m = target_dist_m
        self.tolerance_m = tolerance_m
        self.stance = stance
        self.line = line
        self.duration_ticks = duration_ticks
        self.wall_safety_m = wall_safety_m
        self.track_target = track_target
        self.arm = arm

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        err = obs.distance_m - self.target_dist_m
        fw = Footwork.IDLE
        if err > self.tolerance_m:
            fw = Footwork.ADVANCE
        elif err < -self.tolerance_m and obs.rear_wall_margin_m > self.wall_safety_m:
            fw = Footwork.RETREAT
        line = self.line if self.line is not None else (
            GuardLine.TIERCE if obs.weapon == Weapon.SABRE else GuardLine.SIXTE
        )
        pitch, yaw = 0.0, 0.0
        if self.track_target is not None:
            line, pitch, yaw = AimSolver.aim_at_zone(obs, self.track_target, line=line, lead_ticks=1.5)
        stance = self.stance if self.stance is not None else obs.my_stance
        status = SkillStatus.DONE if self.ticks + 1 >= self.duration_ticks else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=self.arm, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=stance
        ), status


class Step(Skill):
    """Performs a calibrated short, medium, or sweeping advance/retreat step."""

    name = "Step"

    def __init__(
        self,
        direction: int = 1,
        size: str = "medium",
        stance: Stance | None = None,
        line: GuardLine | None = None,
    ) -> None:
        super().__init__()
        self.direction = 1 if direction >= 0 else -1
        self.hold_ticks = {"short": 4, "medium": 9, "sweep": 15}.get(size, 9)
        self.stance = stance
        self.line = line

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        fw = Footwork.ADVANCE if self.direction > 0 else Footwork.RETREAT
        if fw == Footwork.RETREAT and obs.rear_wall_margin_m <= 1.0:
            fw = Footwork.IDLE
        if self.ticks >= self.hold_ticks:
            fw = Footwork.IDLE
        line = self.line if self.line is not None else obs.my_line
        stance = self.stance if self.stance is not None else obs.my_stance
        status = SkillStatus.DONE if self.ticks + 1 >= self.hold_ticks + 6 else SkillStatus.RUNNING
        return RawAction(footwork=fw, arm=Arm.NEUTRAL, line=line, stance=stance), status


class CheckStep(Skill):
    """Quick forward/back hesitation feint to draw an opponent reaction or fall-short."""

    name = "CheckStep"

    def __init__(self, forward_first: bool = True, stance: Stance | None = None) -> None:
        super().__init__()
        self.forward_first = forward_first
        self.stance = stance

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        first = Footwork.ADVANCE if self.forward_first else Footwork.RETREAT
        second = Footwork.RETREAT if self.forward_first else Footwork.ADVANCE
        if self.ticks < 6:
            fw = first
        elif self.ticks < 13:
            fw = second
        else:
            fw = Footwork.IDLE
        stance = self.stance if self.stance is not None else obs.my_stance
        status = SkillStatus.DONE if self.ticks >= 16 else SkillStatus.RUNNING
        return RawAction(footwork=fw, arm=Arm.NEUTRAL, line=obs.my_line, stance=stance), status


class Lunge(Skill):
    """Timed extension + lunge with configurable depth (`0.2..1.0`) and 3D target aiming."""

    name = "Lunge"

    def __init__(
        self,
        target: TargetZone = TargetZone.TORSO,
        depth: float = 0.85,
        line: GuardLine | None = None,
        stance: Stance | None = None,
        offset_yz: tuple[float, float] = (0.0, 0.0),
        flat_reach: bool = False,
        pre_extend_ticks: int = 2,
    ) -> None:
        super().__init__()
        self.target = target
        self.hold_ticks = max(4, min(18, int(round(4 + 13 * max(0.0, min(1.0, depth))))))
        self.line = line
        self.stance = stance
        self.offset_yz = offset_yz
        self.flat_reach = flat_reach
        self.pre_extend_ticks = max(0, pre_extend_ticks)

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        line, pitch, yaw = AimSolver.aim_at_zone(
            obs, self.target, line=self.line, lead_ticks=3.0, offset_yz=self.offset_yz, flat_reach=self.flat_reach
        )
        # Lead with arm extension before explosive lunge drive (Hand-Before-Foot)
        if self.ticks < self.pre_extend_ticks:
            fw = Footwork.IDLE
        elif self.ticks < self.pre_extend_ticks + self.hold_ticks:
            fw = Footwork.LUNGE
        else:
            fw = Footwork.RECOVER
        stance = self.stance if self.stance is not None else obs.my_stance
        status = SkillStatus.DONE if self.ticks >= self.pre_extend_ticks + self.hold_ticks + 6 else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=stance
        ), status


class Fleche(Skill):
    """Explosive running flèche (automatically falls back to deep `Lunge` in Sabre where flèche is illegal)."""

    name = "Fleche"

    def __init__(
        self,
        target: TargetZone = TargetZone.TORSO,
        line: GuardLine | None = None,
        offset_yz: tuple[float, float] = (0.0, 0.0),
        flat_reach: bool = False,
        stance: Stance | None = None,
    ) -> None:
        super().__init__()
        self.target = target
        self.line = line
        self.offset_yz = offset_yz
        self.flat_reach = flat_reach
        self.stance = stance

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        line, pitch, yaw = AimSolver.aim_at_zone(
            obs, self.target, line=self.line, lead_ticks=4.0, offset_yz=self.offset_yz, flat_reach=self.flat_reach
        )
        explosive = Footwork.LUNGE if obs.weapon == Weapon.SABRE else Footwork.FLECHE
        fw = Footwork.IDLE if self.ticks < 1 else (explosive if self.ticks < 20 else Footwork.IDLE)
        st = self.stance if self.stance is not None else obs.my_stance
        status = SkillStatus.DONE if self.ticks >= 24 else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=st
        ), status


class Recover(Skill):
    """Recovers cleanly to en-garde with optional target stance."""

    name = "Recover"

    def __init__(self, stance: Stance | None = None, retreat_ticks: int = 8) -> None:
        super().__init__()
        self.stance = stance
        self.retreat_ticks = retreat_ticks

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        if self.ticks < 6:
            fw = Footwork.RECOVER
        elif self.ticks < 6 + self.retreat_ticks and obs.rear_wall_margin_m > 1.0:
            fw = Footwork.RETREAT
        else:
            fw = Footwork.IDLE
        stance = self.stance if self.stance is not None else obs.my_stance
        status = SkillStatus.DONE if self.ticks >= 6 + self.retreat_ticks + 2 else SkillStatus.RUNNING
        return RawAction(footwork=fw, arm=Arm.NEUTRAL, line=obs.my_line, stance=stance), status


class ShiftStance(Skill):
    """Pauses briefly in EnGarde to shift cleanly to `target_stance` (respects mid-step lock)."""

    name = "ShiftStance"

    def __init__(self, target_stance: Stance, max_ticks: int = 8) -> None:
        super().__init__()
        self.target_stance = target_stance
        self.max_ticks = max_ticks

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        done = obs.my_stance == self.target_stance or self.ticks + 1 >= self.max_ticks
        return RawAction(
            footwork=Footwork.IDLE, arm=Arm.NEUTRAL, line=obs.my_line, stance=self.target_stance
        ), (SkillStatus.DONE if done else SkillStatus.RUNNING)


class StaminaRecover(Skill):
    """Paces outside striking measure in `HIGH` or `STANDARD` stance to rebuild leg stamina cleanly.

    Automatically aborts (`DONE`) as soon as `obs.my_stamina >= resume_stamina`, the opponent
    closes inside `danger_dist_m`, or `max_ticks` elapse.
    """

    name = "StaminaRecover"

    def __init__(
        self,
        resume_stamina: float = 0.55,
        safe_dist_m: float = 2.48,
        danger_dist_m: float = 2.08,
        stance: Stance = Stance.HIGH,
        line: GuardLine | None = None,
        max_ticks: int = 36,
    ) -> None:
        super().__init__()
        self.resume_stamina = resume_stamina
        self.safe_dist_m = safe_dist_m
        self.danger_dist_m = danger_dist_m
        self.stance = stance
        self.line = line
        self.max_ticks = max_ticks

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        dist = obs.distance_m
        if (
            obs.my_stamina >= self.resume_stamina
            or dist <= self.danger_dist_m
            or obs.opp_lunging
            or self.ticks + 1 >= self.max_ticks
        ):
            return RawAction(
                footwork=Footwork.IDLE,
                arm=Arm.NEUTRAL,
                line=self.line if self.line is not None else obs.my_line,
                stance=Stance.STANDARD,
            ), SkillStatus.DONE

        fw = Footwork.RETREAT if (dist < self.safe_dist_m and obs.rear_wall_margin_m > 1.35) else Footwork.IDLE
        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=self.line if self.line is not None else obs.my_line,
            stance=self.stance if fw == Footwork.IDLE else Stance.STANDARD,
        ), SkillStatus.RUNNING
