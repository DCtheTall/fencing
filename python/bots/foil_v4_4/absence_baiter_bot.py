"""AbsenceBaiterBot (Foil v2) — Alexander Choupenitch archetype (Absence-of-Blade Vacuum & Counter-Prep).

Firm slightly-curved blade (`0.3 cm`) with blistering speed (`13`) and agility (`13`).
Creates a true absence-of-blade vacuum alternating between `Octave` and `Seconde`, uses
micro-distance pull-shorts (`CheckStep`) to draw premature lunges (`ATTACK_NO`), snaps into
dynamic `ParryRiposte`, and punishes preparations with explosive `Fleche`, `Disengage`, and `Lunge`.
"""

from __future__ import annotations

from fencing_sdk.skills.neural_v1_adv import *
from fencing_sdk import (
    AimSolver,
    Arm,
    BeatAttack,
    BladeFirmness,
    CheckStep,
    Disengage,
    FencerAgent,
    FencerStats,
    Fleche,
    Footwork,
    GuardLine,
    Loadout,
    Lunge,
    ObservationView,
    ParryRiposte,
    RawAction,
    RowReason,
    Skill,
    StaminaRecover,
    Stance,
    TargetZone,
    Weapon,
)


class AbsenceBaiterBot(FencerAgent):
    """Archetype 4 (Foil): Alexander Choupenitch — Absence-of-Blade Counter-Attacker (Amber Gold shoes)."""

    name = "AbsenceBaiterBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.FOIL,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.FIRM,
                rest_arc_cm=0.3,
                initial_stance=Stance.STANDARD,
                stats=FencerStats.from_60pt(10, 6, 11, 11, 12, 10),
                shoe_color=(0.94, 0.68, 0.18),
            )
        )
        self._cooldown: int = 0
        self._bait_ticks: int = 0
        self._plan: str = "absence_pull"
        self._plan_timer: int = 0
        self._absence_line: GuardLine = GuardLine.OCTAVE

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if r < 0.34:
            self._plan = "absence_pull"
        elif r < 0.64:
            self._plan = "counter_prep"
        elif r < 0.84:
            self._plan = "disengage_burst"
        else:
            self._plan = "micro_check"
        self._plan_timer = int(self.rng.integers(22, 46))
        self._bait_ticks = int(self.rng.integers(0, 7))
        self._absence_line = GuardLine.OCTAVE if self.rng.random() < 0.60 else GuardLine.SECONDE

    def on_reset(self, seed: int, side: int) -> None:
        self._cooldown = 0
        self._pick_plan()

    def on_touch_reset(self, obs: ObservationView) -> None:
        self._cooldown = 0
        self._pick_plan()

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        if self._cooldown > 0:
            self._cooldown -= 1
        if self._plan_timer > 0:
            self._plan_timer -= 1
        else:
            self._pick_plan()

        dist = obs.distance_m
        pref_line = GuardLine.QUARTE if obs.same_handed else GuardLine.SIXTE

        # 1. Close infighting (`< 1.52 m`): ParryRiposte vs opp RoW, else step out or extend if pinned
        if dist < 1.52:
            if obs.opp_has_row and (not self.runner.is_busy or self.runner.active_name != "V1AdvInfightingPrimeQuinte"):
                return V1AdvInfightingPrimeQuinte(guard_choice=1.0, riposte_y=-0.05, duration_ticks=16)
            line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.TORSO, line=pref_line)
            pinned = obs.rear_wall_margin_m < 1.15
            return RawAction(
                footwork=self.safe_footwork(Footwork.ADVANCE if pinned else Footwork.RETREAT, obs),
                arm=Arm.EXTEND if (pinned or dist >= 1.32) else Arm.RETRACT,
                line=line,
                wrist_pitch=pitch,
                wrist_yaw=yaw,
                stance=Stance.DEEP if pinned else Stance.STANDARD,
            )

        # 2. Never abort our own lunge/flèche mid-drive when we have RoW
        if self.runner.is_busy and obs.my_footwork_code in (4, 5, 7) and not obs.opp_has_row:
            return None

        # 3. Punish opponent recovery immediately (attack-no!) with lightning Lunge/Fleche!
        if obs.opp_recovering and 1.52 <= dist <= 2.80 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(10, 15))
            if dist > 2.26 and obs.my_stamina > 0.36:
                return V1AdvFlecheBurst(target_y=-0.05, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=18)
            return Lunge(
                target=TargetZone.TORSO, depth=0.86, line=pref_line, stance=Stance.DEEP, pre_extend_ticks=1
            )

        # 4. Opponent holds Point-in-Line: advance and BeatAttack to break it!
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE:
            if not self.runner.is_busy:
                if dist <= 2.48:
                    self._cooldown = 12
                    return V1AdvBladeBeat(beat_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, intensity=0.90, duration_ticks=24)
                line, pitch, yaw = AimSolver.aim_at_point(obs, obs.opp_foible, line=pref_line)
                return RawAction(
                    footwork=self.safe_footwork(Footwork.ADVANCE, obs),
                    arm=Arm.NEUTRAL,
                    line=line,
                    wrist_pitch=pitch * 0.5,
                    wrist_yaw=yaw * 0.6,
                    stance=Stance.DEEP if obs.my_stamina > 0.42 else Stance.STANDARD,
                )
            return None

        # 5. Opponent has Right-of-Way: pull short with 13/13 speed if space allows, else crisp dynamic ParryRiposte!
        if obs.opp_has_row or (obs.opp_lunging and not obs.have_row):
            if obs.opp_lunging and dist > 2.08 and obs.rear_wall_margin_m > 1.50:
                if not self.runner.is_busy or self.runner.active_name != "V1AdvPullShort":
                    return V1AdvPullShort(counter_y=-0.04, counter_z=0.0, safety_margin_m=0.22, duration_ticks=16, footwork_only=False, abort_on_opp_row=True)
                return None
            if dist < 2.25:
                p_line = AimSolver.counter_opposition_line(obs)
                p_side = 1.0 if p_line == GuardLine.SIXTE else -1.0
                if obs.opp_tip_y < 0.58:
                    if not self.runner.is_busy or self.runner.active_name != "V1AdvLowLineSweepParry":
                        self._cooldown = 8
                        return V1AdvLowLineSweepParry(sweep_line=p_side, riposte_urgency=0.90, duration_ticks=16)
                    return None
                if dist < 1.84:
                    if not self.runner.is_busy or self.runner.active_name != "V1AdvExtendedCounterParry":
                        self._cooldown = 8
                        return V1AdvExtendedCounterParry(counter_side=p_side, riposte_urgency=0.92, duration_ticks=16)
                    return None
                if dist > 1.96 and obs.opp_arm_ext < 0.52:
                    if not self.runner.is_busy or self.runner.active_name != "V1AdvLowInvitationParry":
                        self._cooldown = 8
                        return V1AdvLowInvitationParry(invite_depth=0.75, riposte_urgency=0.90, duration_ticks=16)
                    return None
                if not self.runner.is_busy or self.runner.active_name != "V1AdvActiveParry":
                    self._cooldown = 8
                    return V1AdvActiveParry(parry_side=p_side, height_bias=0.0, riposte_urgency=0.90, duration_ticks=16)
                return None
            else:
                return RawAction(
                    footwork=self.safe_footwork(Footwork.RETREAT, obs),
                    arm=Arm.NEUTRAL,
                    line=self._absence_line,
                    wrist_pitch=-0.10,
                    wrist_yaw=0.10,
                    stance=Stance.STANDARD,
                )

        if self.runner.is_busy:
            return None

        # 5b. Stamina recovery in High stance (skip on La Belle / match point; recover earlier when safely ahead!)
        stam_thresh = 0.50 if obs.score_diff >= 3 else 0.44
        if obs.my_stamina < stam_thresh and dist > 2.26 and not obs.opp_has_row and not obs.is_la_belle and obs.opp_touches_to_win > 1:
            return StaminaRecover(resume_stamina=0.62, safe_dist_m=2.52, danger_dist_m=2.12, stance=Stance.HIGH, line=self._absence_line, max_ticks=32)

        # 5c. Score-aware urgency: trailing late or La Belle -> drop bait delay and seize priority!
        if (obs.is_la_belle or (obs.is_trailing and obs.opp_touches_to_win <= 4)) and 1.62 <= dist <= 2.48 and self._cooldown == 0 and not obs.opp_has_row:
            self._bait_ticks = 0
            if obs.is_la_belle and dist > 2.12:
                self._cooldown = 10
                return V1AdvFlecheBurst(target_y=-0.05, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=18)

        # 5c. Exploit fatigued opponent's sluggish preparation
        if self.tempo.opp_is_fatigued and 1.62 <= dist <= 2.48 and self._cooldown == 0 and obs.my_stamina > 0.42:
            self._cooldown = int(self.rng.integers(10, 14))
            if dist > 2.16 and obs.my_stamina > 0.56:
                return V1AdvFlecheBurst(target_y=-0.05, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=18)
            return Lunge(target=TargetZone.TORSO, depth=0.82, line=pref_line, stance=Stance.STANDARD if obs.my_stamina < 0.52 else Stance.DEEP, pre_extend_ticks=0)

        # 6. Choupenitch's RoW finish & absence/counter-prep bursts (1.52 - 2.52 m)
        if 1.52 <= dist <= 2.52 and self._cooldown == 0:
            if obs.have_row:
                self._cooldown = int(self.rng.integers(10, 14))
                if 1.72 <= dist <= 2.04 and self.rng.random() < 0.28:
                    return V1AdvAngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=16, abort_on_opp_row=True)
                return Lunge(
                    target=TargetZone.TORSO, depth=0.86, line=pref_line, stance=Stance.DEEP, pre_extend_ticks=0
                )

            # Explosive attack-in-preparation when opponent marches forward with relaxed arm!
            if (
                obs.opp_arm_ext < 0.36
                and obs.closing_speed_mps > 0.28
                and dist <= 2.48
                and (self._plan == "counter_prep" or self.rng.random() < 0.45)
            ):
                self._cooldown = int(self.rng.integers(11, 15))
                if dist <= 2.25:
                    return V1AdvAttackInPrep(snap_urgency=0.92, target_y=-0.04, duration_ticks=16, abort_on_opp_row=True)
                return V1AdvFlecheBurst(target_y=-0.05, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=18)

            if self._bait_ticks > 0 and dist > 2.02:
                self._bait_ticks -= 1
            else:
                self._cooldown = int(self.rng.integers(10, 15))
                self._bait_ticks = int(self.rng.integers(0, 5))
                if self._plan == "micro_check" and dist > 2.08 and self.rng.random() < 0.55:
                    self._cooldown = int(self.rng.integers(8, 12))
                    return CheckStep(forward_first=False, stance=Stance.DEEP)
                if self._plan == "disengage_burst":
                    return V1AdvAbsenceOfBlade(absence_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, entry_tempo=0.82, duration_ticks=18, abort_on_opp_row=True)
                roll = self.rng.random()
                if roll < 0.30 and obs.blade_gap_m < 0.36:
                    return V1AdvFalseBeatBait(bait_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, finish_y=-0.04, duration_ticks=16, abort_on_opp_row=True)
                if roll < 0.50 and dist > 2.12 and obs.my_stamina > 0.40:
                    return V1AdvFlecheBurst(target_y=-0.05, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=18)
                if roll < 0.78:
                    return V1AdvAbsenceOfBlade(absence_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, entry_tempo=0.82, duration_ticks=18, abort_on_opp_row=True)
                return V1AdvFeintDisengage(feint_line_bias=1.0 if pref_line == GuardLine.SIXTE else -1.0, target_y=-0.05, target_z=0.0, duration_ticks=18, abort_on_opp_row=True)

        # 7. Dynamic bouncy baiting in Octave/Seconde absence-of-blade vacuum (~2.26 m)
        bounce = 0.16 if ((self.tick // 18) % 2 == 0) else -0.14
        base_dist = 2.30 if self._plan == "absence_pull" else 2.22
        target_dist = base_dist + bounce
        fw = Footwork.IDLE
        if dist > target_dist + 0.10:
            fw = self.safe_footwork(Footwork.ADVANCE, obs)
        elif dist < target_dist - 0.10:
            fw = self.safe_footwork(Footwork.RETREAT, obs)

        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=self._absence_line,
            wrist_pitch=-0.10,
            wrist_yaw=0.10,
            stance=Stance.HIGH if (dist > 2.34 and obs.my_stamina < 0.72) else (Stance.DEEP if (dist < 2.22 and obs.my_stamina > 0.52) else Stance.STANDARD),
        )
