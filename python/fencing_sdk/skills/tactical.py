"""Compound tactical skills: BeatAttack, FeintDisengage, ParryRiposte (with Duck option), StopHit."""

from __future__ import annotations

from fencing_sdk.aim import AimSolver
from fencing_sdk.obs import ObservationView
from fencing_sdk.skills.base import Skill, SkillStatus
from fencing_sdk.skills.blade import Beat, Disengage, SabreCut
from fencing_sdk.skills.footwork import Lunge
from fencing_sdk.types import Arm, Footwork, GuardLine, RawAction, RowReason, Stance, TargetZone, Weapon


class BeatAttack(Skill):
    """Crisp beat on opponent's blade immediately followed by an aimed lunge or Sabre cut."""

    name = "BeatAttack"

    def __init__(
        self,
        finish_target: TargetZone = TargetZone.TORSO,
        beat_line: GuardLine | None = None,
        lunge: bool = True,
    ) -> None:
        super().__init__()
        self._beat = Beat(beat_line=beat_line, advance=True)
        self._finish_target = finish_target
        self._lunge = lunge
        self._finish: Skill | None = None

    def reset(self) -> None:
        super().reset()
        self._beat.reset()
        self._finish = None

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        if self._finish is None:
            act, st = self._beat.step(obs)
            self._beat.ticks += 1
            if st == SkillStatus.DONE:
                if obs.weapon == Weapon.SABRE:
                    self._finish = SabreCut(zone=self._finish_target, lunge=self._lunge)
                else:
                    self._finish = Lunge(target=self._finish_target, depth=0.85)
                self._finish.reset()
            return act, SkillStatus.RUNNING
        act, st = self._finish.step(obs)
        self._finish.ticks += 1
        return act, st


class FeintDisengage(Skill):
    """Threatening partial extension to draw a parry, then disengages into the open line."""

    name = "FeintDisengage"

    def __init__(
        self,
        feint_target: TargetZone = TargetZone.TORSO,
        finish_target: TargetZone = TargetZone.TORSO,
        feint_ticks: int = 9,
        lunge: bool = True,
    ) -> None:
        super().__init__()
        self.feint_target = feint_target
        self.finish_target = finish_target
        self.feint_ticks = feint_ticks
        self._disengage = Disengage(around="under", finish_target=finish_target, lunge=lunge)

    def reset(self) -> None:
        super().reset()
        self._disengage.reset()

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        if self.ticks < self.feint_ticks:
            line, pitch, yaw = AimSolver.aim_at_zone(obs, self.feint_target, line=obs.my_line)
            return RawAction(
                footwork=Footwork.ADVANCE, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=obs.my_stance
            ), SkillStatus.RUNNING
        act, st = self._disengage.step(obs)
        self._disengage.ticks += 1
        return act, st


class ParryRiposte(Skill):
    """Closes the threatened line (optionally dropping into `Stance.DUCK` for max balance/torque),
    then fires an immediate riposte once blade contact / RoW transfer occurs."""

    name = "ParryRiposte"

    def __init__(
        self,
        parry_line: GuardLine | None = None,
        riposte_target: TargetZone = TargetZone.TORSO,
        use_duck: bool = False,
        max_parry_ticks: int = 16,
    ) -> None:
        super().__init__()
        self.parry_line = parry_line
        self.riposte_target = riposte_target
        self.use_duck = use_duck
        self.max_parry_ticks = max_parry_ticks
        self._riposting = False
        self._riposte_ticks = 0
        self._chosen_line: GuardLine | None = None

    def reset(self) -> None:
        super().reset()
        self._riposting = False
        self._riposte_ticks = 0
        self._chosen_line = None

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        if not self._riposting:
            if self._chosen_line is None:
                self._chosen_line = self.parry_line if self.parry_line is not None else AimSolver.best_parry_line(obs)

            # Detect parry success (ParryRiposte RoW transfer, close blade contact, or max parry window)
            parry_succeeded = (
                (obs.have_row and obs.row_reason == RowReason.PARRY_RIPOSTE)
                or (self.ticks >= 6 and obs.blade_gap_m < 0.14)
                or self.ticks >= self.max_parry_ticks
            )
            if parry_succeeded:
                self._riposting = True
                self._riposte_ticks = 0
            else:
                stance = Stance.DUCK if self.use_duck else obs.my_stance
                # In Quinte (5), keep wrist neutral so horizontal overhead bar stays level
                if self._chosen_line == GuardLine.QUINTE:
                    pitch, yaw = 0.0, 0.0
                else:
                    _, pitch, yaw = AimSolver.aim_at_point(obs, obs.opp_foible, line=self._chosen_line)
                    # Firmly sweep across the closing line
                    yaw = max(-1.0, min(1.0, yaw + (-0.25 if self._chosen_line in (GuardLine.QUARTE, GuardLine.SEPTIME) else 0.25)))
                return RawAction(
                    footwork=Footwork.IDLE, arm=Arm.NEUTRAL, line=self._chosen_line,
                    wrist_pitch=pitch, wrist_yaw=yaw, stance=stance,
                ), SkillStatus.RUNNING

        # Riposte phase
        self._riposte_ticks += 1
        line, pitch, yaw = AimSolver.aim_at_zone(obs, self.riposte_target, lead_ticks=2.0)
        fw = Footwork.LUNGE if (obs.distance_m > 1.65 and self._riposte_ticks < 10) else Footwork.IDLE
        done = self._riposte_ticks >= 16
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=obs.my_stance
        ), (SkillStatus.DONE if done else SkillStatus.RUNNING)


class StopHit(Skill):
    """Counter-attack in tempo aimed at opponent's hand/arm or torso, with optional retreat or duck."""

    name = "StopHit"

    def __init__(
        self,
        target: TargetZone = TargetZone.HAND,
        retreat: bool = True,
        use_duck: bool = False,
        duration_ticks: int = 14,
    ) -> None:
        super().__init__()
        self.target = target
        self.retreat = retreat
        self.use_duck = use_duck
        self.duration_ticks = duration_ticks

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        line, pitch, yaw = AimSolver.aim_at_zone(obs, self.target, lead_ticks=2.0)
        fw = Footwork.RETREAT if (self.retreat and obs.rear_wall_margin_m > 1.0 and self.ticks >= 4) else Footwork.IDLE
        stance = Stance.DUCK if self.use_duck else obs.my_stance
        status = SkillStatus.DONE if self.ticks + 1 >= self.duration_ticks else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=stance
        ), status
