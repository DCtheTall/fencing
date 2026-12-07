"""PointControlBot (Foil v2) — Alessio Foconi archetype (Italian School Technician).

Extra-firm straight blade (`0.0 cm`) with strong torque (`13`) and agility (`12`).
Mixes Foconi's classical Italian Foil playbook: patient tempo checks (`CheckStep`),
razor-sharp dynamic `Sixte`/`Quarte` `ParryRiposte`, occasional close-range flick-ripostes,
structured `BeatAttack`, small `Disengage`, and surgical torso lunges.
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
    Flick,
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


class PointControlBot(FencerAgent):
    """Archetype 1 (Foil): Alessio Foconi — Point-Control Technician (Royal Blue shoes)."""

    name = "PointControlBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.FOIL,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.EXTRA_FIRM,
                rest_arc_cm=0.0,
                initial_stance=Stance.STANDARD,
                stats=FencerStats.from_60pt(13, 5, 9, 11, 12, 10),
                shoe_color=(0.22, 0.45, 0.92),
            )
        )
        self._cooldown: int = 0
        self._plan: str = "italian_tempo"
        self._plan_timer: int = 0
        self._delay_ticks: int = 0

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if r < 0.30:
            self._plan = "italian_tempo"
        elif r < 0.58:
            self._plan = "beat_pressure"
        elif r < 0.80:
            self._plan = "false_attack_check"
        else:
            self._plan = "disengage_snipe"
        self._plan_timer = int(self.rng.integers(24, 48))
        self._delay_ticks = int(self.rng.integers(0, 7))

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
        pref_line = GuardLine.SIXTE if obs.same_handed else GuardLine.QUARTE
        alt_line = GuardLine.QUARTE if pref_line == GuardLine.SIXTE else GuardLine.SIXTE

        # 1. Close infighting (`< 1.52 m`): tight Foconi ParryRiposte vs opp RoW, else active riposte/flick!
        if dist < 1.52:
            if obs.opp_has_row and (not self.runner.is_busy or self.runner.active_name != "V1AdvInfightingPrimeQuinte"):
                return V1AdvInfightingPrimeQuinte(guard_choice=1.0, riposte_y=-0.05, duration_ticks=16)
            if not self.runner.is_busy and dist >= 1.32 and obs.have_row and self._cooldown == 0:
                self._cooldown = 10
                return V1AdvInfightingRemise(target_y=-0.06, target_z=0.0, elbow_tuck=0.80, duration_ticks=16, abort_on_opp_row=True)
            line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.TORSO, line=GuardLine.QUARTE)
            pinned = obs.rear_wall_margin_m < 1.15
            return RawAction(
                footwork=self.safe_footwork(Footwork.ADVANCE if pinned else Footwork.RETREAT, obs),
                arm=Arm.EXTEND if (pinned or dist >= 1.32) else Arm.RETRACT,
                line=line,
                wrist_pitch=pitch,
                wrist_yaw=yaw,
                stance=Stance.DEEP if obs.my_stamina > 0.38 else Stance.STANDARD,
            )

        # 2. Never abort our own lunge mid-drive when we have RoW
        if self.runner.is_busy and obs.my_footwork_code in (4, 5, 7) and not obs.opp_has_row:
            return None

        # 3. Punish opponent recovery immediately (attack-no!) with surgical Lunge!
        if obs.opp_recovering and 1.52 <= dist <= 2.72 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(10, 15))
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

        # 5. Opponent has Right-of-Way: pull short if far, else crisp dynamic ParryRiposte!
        if obs.opp_has_row or (obs.opp_lunging and not obs.have_row):
            if obs.opp_lunging and dist > 2.08 and obs.rear_wall_margin_m > 1.45:
                if not self.runner.is_busy or self.runner.active_name != "V1AdvPullShort":
                    return V1AdvPullShort(counter_y=-0.04, counter_z=0.0, safety_margin_m=0.22, duration_ticks=16, footwork_only=False, abort_on_opp_row=True)
                return None
            if dist < 2.25:
                if not self.runner.is_busy or self.runner.active_name not in ("V1AdvActiveParry", "V1AdvCircularParry", "V1AdvLowInvitationParry", "V1AdvExtendedCounterParry"):
                    self._cooldown = 8
                    p_line = AimSolver.counter_opposition_line(obs)
                    p_side = 1.0 if p_line == GuardLine.SIXTE else -1.0
                    if dist < 1.86:
                        return V1AdvExtendedCounterParry(counter_side=p_side, riposte_urgency=0.92, duration_ticks=16)
                    if dist > 1.98 and obs.opp_arm_ext < 0.55:
                        return V1AdvLowInvitationParry(invite_depth=0.75, riposte_urgency=0.90, duration_ticks=16)
                    if dist > 1.86 and obs.opp_arm_ext >= 0.35:
                        return V1AdvCircularParry(sweep_dir=p_side, target_line=0.0, duration_ticks=16)
                    return V1AdvActiveParry(parry_side=p_side, height_bias=0.0, riposte_urgency=0.90, duration_ticks=16)
                return None
            else:
                line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.TORSO, line=pref_line)
                return RawAction(
                    footwork=self.safe_footwork(Footwork.RETREAT, obs),
                    arm=Arm.NEUTRAL,
                    line=line,
                    wrist_pitch=pitch * 0.5,
                    wrist_yaw=yaw * 0.5,
                    stance=Stance.DEEP if obs.my_stamina > 0.42 else Stance.STANDARD,
                )

        if self.runner.is_busy:
            return None

        # 5b. Italian tempo economy (skip recovery on La Belle / match point; recover earlier when safely ahead!)
        stam_thresh = 0.50 if obs.score_diff >= 3 else 0.44
        if obs.my_stamina < stam_thresh and dist > 2.24 and not obs.opp_has_row and not obs.is_la_belle and obs.opp_touches_to_win > 1:
            return StaminaRecover(resume_stamina=0.62, safe_dist_m=2.48, danger_dist_m=2.08, stance=Stance.HIGH, line=pref_line, max_ticks=32)

        # 5c. Score-aware urgency: trailing late or La Belle -> drop delay and seize priority with BeatAttack/Lunge!
        if (obs.is_la_belle or (obs.is_trailing and obs.opp_touches_to_win <= 4)) and 1.56 <= dist <= 2.40 and self._cooldown == 0 and not obs.opp_has_row:
            self._delay_ticks = 0

        # 5c. Exploit fatigued opponent slowdown with low-energy BeatAttack (no wasted lunge inside 1.94 m!)
        if self.tempo.opp_is_fatigued and 1.56 <= dist <= 2.38 and self._cooldown == 0 and obs.my_stamina > 0.36:
            self._cooldown = int(self.rng.integers(10, 14))
            if obs.blade_gap_m < 0.42:
                return V1AdvBladeBeat(beat_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, intensity=0.90, duration_ticks=18)
            return V1AdvPrecisionThrust(target_y=-0.05, target_z=0.0, commitment=0.90, duration_ticks=18, abort_on_opp_row=True)

        # 6. Foconi's mixed offensive neutral & RoW finishes (1.52 - 2.48 m, zero dead zone!)
        if 1.52 <= dist <= 2.48 and self._cooldown == 0:
            if obs.have_row:
                self._cooldown = int(self.rng.integers(10, 14))
                # Foconi's signature crisp riposte or close flick when opponent crowds inside 1.90 m
                if dist <= 1.88 and self.rng.random() < 0.25:
                    return V1AdvAngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=16, abort_on_opp_row=True)
                if dist <= 2.15 and self.rng.random() < 0.30:
                    return V1AdvPrecisionThrust(target_y=-0.05, target_z=0.0, commitment=0.92, duration_ticks=14, abort_on_opp_row=True)
                fin_line = pref_line if self.rng.random() < 0.65 else alt_line
                return Lunge(
                    target=TargetZone.TORSO, depth=0.86, line=fin_line, stance=Stance.DEEP, pre_extend_ticks=0
                )

            if self._delay_ticks > 0 and dist > 2.08:
                self._delay_ticks -= 1
            else:
                self._cooldown = int(self.rng.integers(9, 14))
                self._delay_ticks = int(self.rng.integers(0, 3))
                if self._plan == "false_attack_check" and dist > 2.12 and self.rng.random() < 0.40:
                    self._cooldown = int(self.rng.integers(7, 10))
                    return CheckStep(forward_first=True, stance=Stance.DEEP)
                if dist < 1.88 and obs.blade_gap_m < 0.40:
                    return V1AdvBladeBeat(beat_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, intensity=0.92, duration_ticks=18)
                if self._plan == "beat_pressure" and obs.blade_gap_m < 0.38:
                    return V1AdvBladeBeat(beat_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, intensity=0.92, duration_ticks=18)
                if self._plan == "disengage_snipe":
                    if obs.blade_gap_m < 0.28 and self.rng.random() < 0.45:
                        return V1AdvDerobementEvade(anchor_y=0.0, anchor_z=0.0, evasion_radius_m=0.18, duration_ticks=18, abort_on_opp_row=True)
                    return V1AdvFeintDisengage(feint_line_bias=1.0 if pref_line == GuardLine.SIXTE else -1.0, target_y=-0.05, target_z=0.0, duration_ticks=18, abort_on_opp_row=True)
                roll = self.rng.random()
                if roll < 0.36 and obs.blade_gap_m < 0.38:
                    return V1AdvCouleGlide(glide_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, drive_bias=0.88, duration_ticks=18, abort_on_opp_row=True)
                if roll < 0.56:
                    return V1AdvCoupeCutOver(target_y=-0.05, target_z=0.0, lift_clearance_m=0.16, duration_ticks=15, abort_on_opp_row=True)
                if roll < 0.78 and dist <= 2.18:
                    return V1AdvPrecisionThrust(target_y=-0.05, target_z=0.0, commitment=0.92, duration_ticks=14, abort_on_opp_row=True)
                return Lunge(
                    target=TargetZone.TORSO,
                    depth=0.86,
                    line=pref_line if self.rng.random() < 0.5 else alt_line,
                    stance=Stance.DEEP,
                    pre_extend_ticks=1,
                )

        # 7. Controlled Italian measure (~2.18 m) with subtle plan-driven spacing
        bounce = 0.14 if ((self.tick // 20) % 2 == 0) else -0.12
        base_dist = 2.24 if self._plan == "false_attack_check" else 2.16
        target_dist = base_dist + bounce
        fw = Footwork.IDLE
        if dist > target_dist + 0.10:
            fw = self.safe_footwork(Footwork.ADVANCE, obs)
        elif dist < target_dist - 0.10:
            fw = self.safe_footwork(Footwork.RETREAT, obs)

        idle_line = pref_line if self._plan != "disengage_snipe" else alt_line
        line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.TORSO, line=idle_line)
        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=line,
            wrist_pitch=pitch * 0.5,
            wrist_yaw=yaw * 0.5,
            stance=Stance.HIGH if (dist > 2.32 and obs.my_stamina < 0.72) else (Stance.DEEP if (dist < 2.20 and obs.my_stamina > 0.52) else Stance.STANDARD),
        )
