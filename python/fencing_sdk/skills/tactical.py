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
                if obs.weapon in (Weapon.FOIL, Weapon.SABRE) and obs.opp_has_row:
                    # Beat missed opponent's Point-in-Line / RoW: abort cleanly instead of impaling!
                    return act, SkillStatus.DONE
                if obs.weapon == Weapon.SABRE:
                    self._finish = SabreCut(zone=self._finish_target, lunge=self._lunge)
                else:
                    self._finish = Lunge(
                        target=self._finish_target,
                        depth=0.85,
                        flat_reach=(obs.weapon == Weapon.EPEE),
                        pre_extend_ticks=0,
                    )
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
        extend_on_parry: bool | None = None,
        retreat_on_parry: bool = True,
    ) -> None:
        super().__init__()
        self.parry_line = parry_line
        self.riposte_target = riposte_target
        self.use_duck = use_duck
        self.max_parry_ticks = max_parry_ticks
        self.extend_on_parry = extend_on_parry
        self.retreat_on_parry = retreat_on_parry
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
            if self.parry_line is not None:
                self._chosen_line = self.parry_line
            else:
                # Dynamically track opponent's attacking line so feints don't freeze our parry
                self._chosen_line = AimSolver.best_parry_line(obs)

            if obs.weapon in (Weapon.FOIL, Weapon.SABRE):
                # In Right-of-Way weapons, ONLY riposte once RoW actually transfers to us!
                if obs.have_row:
                    self._riposting = True
                    self._riposte_ticks = 0
                elif not obs.opp_has_row and self.ticks >= 4:
                    # Opponent lost RoW (attack-no / recovery) -> immediate counter-riposte!
                    self._riposting = True
                    self._riposte_ticks = 0
                elif self.ticks >= self.max_parry_ticks:
                    # Opponent still holds RoW: abort cleanly without suicidal lunge!
                    return RawAction(
                        footwork=Footwork.RETREAT if obs.rear_wall_margin_m > 1.25 else Footwork.IDLE,
                        arm=Arm.NEUTRAL,
                        line=self._chosen_line,
                        stance=obs.my_stance,
                    ), SkillStatus.DONE
            else:
                parry_succeeded = (
                    (self.ticks >= 5 and obs.blade_gap_m < 0.14)
                    or self.ticks >= self.max_parry_ticks
                )
                if parry_succeeded:
                    self._riposting = True
                    self._riposte_ticks = 0

            if not self._riposting:
                stance = Stance.DUCK if self.use_duck else obs.my_stance
                use_ext = (obs.weapon == Weapon.EPEE) if self.extend_on_parry is None else self.extend_on_parry
                # In Quinte (5), keep wrist neutral so horizontal overhead bar stays level;
                # in Sabre, use crisp canonical upright parry angles so cuts never slice over guard!
                if self._chosen_line == GuardLine.QUINTE:
                    pitch, yaw = 0.0, 0.0
                elif obs.weapon == Weapon.SABRE:
                    if self._chosen_line == GuardLine.SECONDE:
                        pitch, yaw = -0.25, 0.25
                    elif self._chosen_line == GuardLine.QUARTE:
                        pitch, yaw = 0.44, -0.24
                    else:
                        pitch, yaw = 0.44, 0.24
                else:
                    _, pitch, yaw = AimSolver.aim_at_point(obs, obs.opp_foible, line=self._chosen_line)
                    # Firmly sweep across the closing line to knock opponent's foible off-target
                    yaw = max(-1.0, min(1.0, yaw + (-0.28 if self._chosen_line in (GuardLine.QUARTE, GuardLine.SEPTIME) else 0.28)))
                    if obs.weapon == Weapon.EPEE:
                        pitch = max(-0.24, min(0.24, pitch))
                if not self.retreat_on_parry:
                    fw = Footwork.IDLE
                elif obs.weapon == Weapon.EPEE:
                    fw = Footwork.RETREAT if (obs.distance_m < 1.85 and obs.rear_wall_margin_m > 1.2) else Footwork.IDLE
                else:
                    fw = Footwork.RETREAT if (obs.distance_m < 2.05 and obs.rear_wall_margin_m > 1.25) else Footwork.IDLE
                return RawAction(
                    footwork=fw, arm=Arm.EXTEND if use_ext else Arm.NEUTRAL, line=self._chosen_line,
                    wrist_pitch=pitch, wrist_yaw=yaw, stance=stance,
                ), SkillStatus.RUNNING

        # Riposte phase
        self._riposte_ticks += 1
        if obs.weapon == Weapon.SABRE:
            # Instant continuous-sweep Sabre riposte cut (head, flank, or chest)
            t = min(1.0, self._riposte_ticks / 8.0)
            if self.riposte_target == TargetZone.FLANK:
                line = GuardLine.TIERCE
                pitch = 0.25 - 0.60 * t
                yaw = 0.78 - 1.15 * t
            elif self.riposte_target == TargetZone.CHEST:
                line = GuardLine.QUARTE
                pitch = 0.35 - 0.65 * t
                yaw = -0.75 + 1.10 * t
            else:
                line = GuardLine.QUARTE if obs.same_handed else GuardLine.TIERCE
                pitch = 0.85 - 1.55 * t
                yaw = 0.04 if obs.same_handed else -0.22
            fw = Footwork.LUNGE if (obs.distance_m > 1.48 and self._riposte_ticks < 10) else Footwork.IDLE
            done = self._riposte_ticks >= 11
            return RawAction(
                footwork=fw,
                arm=Arm.EXTEND,
                line=line,
                wrist_pitch=max(-1.0, min(1.0, pitch)),
                wrist_yaw=max(-1.0, min(1.0, yaw)),
                stance=obs.my_stance,
            ), (SkillStatus.DONE if done else SkillStatus.RUNNING)

        line, pitch, yaw = AimSolver.aim_at_zone(obs, self.riposte_target, lead_ticks=2.0)
        fw = Footwork.LUNGE if (obs.distance_m > 1.55 and self._riposte_ticks < 11) else Footwork.IDLE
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
        opp_line = AimSolver.best_parry_line(obs) if obs.weapon == Weapon.EPEE else None
        line, pitch, yaw = AimSolver.aim_at_zone(
            obs, self.target, line=opp_line, lead_ticks=2.0, flat_reach=(obs.weapon == Weapon.EPEE and self.target != TargetZone.FOOT)
        )
        fw = Footwork.RETREAT if (self.retreat and obs.rear_wall_margin_m > 1.15 and self.ticks >= 2) else Footwork.IDLE
        stance = Stance.DUCK if self.use_duck else obs.my_stance
        status = SkillStatus.DONE if self.ticks + 1 >= self.duration_ticks else SkillStatus.RUNNING
        return RawAction(
            footwork=fw, arm=Arm.EXTEND, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=stance
        ), status


class CloseQuartersInfight(Skill):
    """Shared close-quarters infighting & stalemate-breaker skill (`dist < 1.58 m`).

    Alternates angulated torso/flank extensions and cleanly breaks out to hitting distance
    (or drives forward if pinned near the rear wall) so fencers never freeze in a stalemate.
    """

    name = "CloseQuartersInfight"

    def __init__(
        self,
        target: TargetZone = TargetZone.TORSO,
        line_a: GuardLine = GuardLine.QUARTE,
        line_b: GuardLine = GuardLine.SIXTE,
        use_duck: bool = False,
        max_ticks: int = 14,
    ) -> None:
        super().__init__()
        self.target = target
        self.line_a = line_a
        self.line_b = line_b
        self.use_duck = use_duck
        self.max_ticks = max_ticks

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        dist = obs.distance_m
        if dist >= 1.72 or self.ticks + 1 >= self.max_ticks:
            return RawAction(
                footwork=Footwork.RETREAT if obs.rear_wall_margin_m > 1.20 else Footwork.IDLE,
                arm=Arm.NEUTRAL,
                line=self.line_a,
                stance=Stance.STANDARD,
            ), SkillStatus.DONE

        alt_line = self.line_a if ((self.ticks // 4) % 2 == 0) else self.line_b
        line, pitch, yaw = AimSolver.aim_at_zone(obs, self.target, line=alt_line)
        pinned = obs.rear_wall_margin_m < 1.15
        if self.ticks >= self.max_ticks - 5 and not pinned:
            fw = Footwork.RETREAT
            arm = Arm.EXTEND if obs.have_row else Arm.NEUTRAL
        elif dist < 1.32 and not pinned:
            fw = Footwork.RETREAT
            arm = Arm.RETRACT
        else:
            fw = Footwork.ADVANCE if (pinned or dist > 1.38) else Footwork.RETREAT
            arm = Arm.EXTEND
        st = Stance.DUCK if (self.use_duck and obs.my_stamina > 0.38 and self.ticks < 8) else Stance.DEEP
        return RawAction(
            footwork=fw,
            arm=arm,
            line=line,
            wrist_pitch=pitch,
            wrist_yaw=yaw,
            stance=st if obs.my_stamina > 0.30 else Stance.STANDARD,
        ), SkillStatus.RUNNING
