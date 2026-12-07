"""DynamicFlickerBot (Foil v2) — Cheung Ka-long archetype (Long-Range Floating Point & Flicks).

Flexible curved blade (`0.8 cm`) with blistering whip (`15/16`) and speed (`11`).
Combines Cheung Ka-long's floating-point compound marches, `Disengage` parry evasion,
situational over-the-guard `Flick`s in the sweet spot (`1.74–2.04 m`), tight close-pocket
ducking `ParryRiposte`, and crisp deep lunges onto the torso lamé.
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
    FeintDisengage,
    FencerAgent,
    FencerStats,
    Fleche,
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


class DynamicFlickerBot(FencerAgent):
    """Archetype 2 (Foil): Cheung Ka-long — Dynamic Flicker & Compound Marcher (Crimson Red shoes)."""

    name = "DynamicFlickerBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.FOIL,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.FLEXIBLE,
                rest_arc_cm=0.8,
                initial_stance=Stance.STANDARD,
                stats=FencerStats.from_60pt(8, 11, 10, 11, 10, 10),
                shoe_color=(0.90, 0.24, 0.28),
            )
        )
        self._cooldown: int = 0
        self._delay_ticks: int = 0
        self._plan: str = "compound_feint"
        self._plan_timer: int = 0
        self._close_ticks: int = 0
        self._breakout_ticks: int = 0

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if r < 0.32:
            self._plan = "compound_feint"
        elif r < 0.60:
            self._plan = "disengage_evade"
        elif r < 0.84:
            self._plan = "whip_flick_march"
        else:
            self._plan = "deep_lunge_late"
        self._plan_timer = int(self.rng.integers(20, 42))
        self._delay_ticks = int(self.rng.integers(0, 6))

    def on_reset(self, seed: int, side: int) -> None:
        self._cooldown = 0
        self._close_ticks = 0
        self._breakout_ticks = 0
        self._pick_plan()

    def on_touch_reset(self, obs: ObservationView) -> None:
        self._cooldown = 0
        self._close_ticks = 0
        self._breakout_ticks = 0
        self._pick_plan()

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        if self._cooldown > 0:
            self._cooldown -= 1
        if self._plan_timer > 0:
            self._plan_timer -= 1
        else:
            self._pick_plan()

        dist = obs.distance_m
        pref_line = GuardLine.QUARTE

        # 1. Close-quarters infighting (`< 1.56 m`): active flick/remise + clean stalemate breaker
        if self._breakout_ticks > 0:
            self._breakout_ticks -= 1
            if dist >= 1.85:
                self._breakout_ticks = 0
            else:
                line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.TORSO, line=pref_line)
                return RawAction(
                    footwork=self.safe_footwork(Footwork.RETREAT, obs),
                    arm=Arm.EXTEND if obs.have_row else Arm.NEUTRAL,
                    line=line,
                    wrist_pitch=pitch * 0.6,
                    wrist_yaw=yaw * 0.6,
                    stance=Stance.DEEP if obs.my_stamina > 0.36 else Stance.STANDARD,
                )

        if dist < 1.62:
            self._close_ticks += 1
            if obs.opp_has_row and (not self.runner.is_busy or self.runner.active_name != "V1AdvInfightingPrimeQuinte"):
                return V1AdvInfightingPrimeQuinte(guard_choice=1.0, riposte_y=-0.05, duration_ticks=16)
            # Stalemate breaker: Cheung prioritizes quick separation back to long-range striking measure
            if self._close_ticks >= 8:
                self._close_ticks = 0
                if obs.rear_wall_margin_m > 1.15:
                    self._breakout_ticks = 12
                    line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.TORSO, line=pref_line)
                    return RawAction(
                        footwork=self.safe_footwork(Footwork.RETREAT, obs),
                        arm=Arm.NEUTRAL,
                        line=line,
                        wrist_pitch=pitch * 0.5,
                        wrist_yaw=yaw * 0.5,
                        stance=Stance.STANDARD,
                    )
                if not self.runner.is_busy:
                    return V1AdvAngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=16, abort_on_opp_row=True)
            # Active infighting: neural angled flick / under-guard flick
            if not self.runner.is_busy and dist >= 1.32 and self._close_ticks in (2, 10):
                if self.rng.random() < 0.45:
                    return V1AdvUnderGuardFlick(low_target_y=-0.18, low_target_z=0.0, inversion_roll=0.5, duration_ticks=16, abort_on_opp_row=True)
                return V1AdvAngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=16, abort_on_opp_row=True)
            alt_close = GuardLine.SIXTE if ((self._close_ticks // 5) % 2 == 0) else GuardLine.QUARTE
            line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.TORSO, line=alt_close)
            if dist < 1.32 and obs.rear_wall_margin_m > 0.90:
                fw_close = self.safe_footwork(Footwork.RETREAT, obs)
                arm_close = Arm.RETRACT
            else:
                fw_close = self.safe_footwork(Footwork.ADVANCE if dist > 1.38 else Footwork.RETREAT, obs)
                arm_close = Arm.EXTEND
            return RawAction(
                footwork=fw_close,
                arm=arm_close,
                line=line,
                wrist_pitch=pitch,
                wrist_yaw=yaw,
                stance=Stance.DUCK if (obs.my_stamina > 0.40 and self._close_ticks < 10) else Stance.DEEP,
            )
        else:
            self._close_ticks = 0

        # 2. Never abort our own attack mid-drive when we have RoW
        if self.runner.is_busy and obs.my_footwork_code in (4, 5, 7) and not obs.opp_has_row:
            return None

        # 3. Punish opponent recovery immediately (attack-no!) with Fleche / Flick / Deep Lunge!
        if obs.opp_recovering and 1.56 <= dist <= 2.75 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(10, 14))
            if dist > 2.24 and obs.my_stamina > 0.36:
                return V1AdvFlecheBurst(target_y=-0.05, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=18)
            if dist <= 2.08 and self.rng.random() < 0.50:
                return V1AdvAngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=16, abort_on_opp_row=True)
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

        # 5. Opponent has Right-of-Way: pull short if far, else ducking dynamic ParryRiposte!
        if obs.opp_has_row or (obs.opp_lunging and not obs.have_row):
            if obs.opp_lunging and dist > 2.06 and obs.rear_wall_margin_m > 1.50:
                if not self.runner.is_busy or self.runner.active_name != "V1AdvPullShort":
                    return V1AdvPullShort(counter_y=-0.04, counter_z=0.0, safety_margin_m=0.22, duration_ticks=16, footwork_only=False, abort_on_opp_row=True)
                return None
            if dist < 2.28:
                if not self.runner.is_busy or self.runner.active_name not in ("V1AdvActiveParry", "V1AdvExtendedCounterParry"):
                    self._cooldown = 8
                    p_line = AimSolver.counter_opposition_line(obs)
                    p_side = 1.0 if p_line == GuardLine.SIXTE else -1.0
                    if dist < 1.92:
                        return V1AdvExtendedCounterParry(counter_side=p_side, riposte_urgency=0.92, duration_ticks=16)
                    return V1AdvActiveParry(parry_side=p_side, height_bias=0.0, riposte_urgency=0.92, duration_ticks=16)
                return None
            else:
                return RawAction(
                    footwork=self.safe_footwork(Footwork.RETREAT, obs),
                    arm=Arm.NEUTRAL,
                    line=GuardLine.OCTAVE,
                    wrist_pitch=-0.10,
                    wrist_yaw=0.10,
                    stance=Stance.DEEP if obs.my_stamina > 0.42 else Stance.STANDARD,
                )

        if self.runner.is_busy:
            return None

        # 5b. Bout-scale stamina recovery (skip on La Belle / match point; trigger slightly earlier when safely ahead!)
        stam_thresh = 0.50 if obs.score_diff >= 3 else 0.44
        if obs.my_stamina < stam_thresh and dist > 2.24 and not obs.opp_has_row and not obs.is_la_belle and obs.opp_touches_to_win > 1:
            return StaminaRecover(resume_stamina=0.62, safe_dist_m=2.48, danger_dist_m=2.10, stance=Stance.HIGH, line=GuardLine.OCTAVE, max_ticks=32)

        # 5c. Score-aware urgency: trailing late or La Belle -> commit decisively with neural flick!
        if (obs.is_la_belle or (obs.is_trailing and obs.opp_touches_to_win <= 4)) and 1.62 <= dist <= 2.38 and self._cooldown == 0 and not obs.opp_has_row:
            self._delay_ticks = 0
            if dist <= 2.08 and self.rng.random() < 0.50:
                self._cooldown = 10
                return V1AdvAngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=16, abort_on_opp_row=True)

        # 5c. Exploit observed opponent rushing or fatigue slowdown with Phase 1.5 specialty skills!
        if self.tempo.opp_is_rushing and not obs.have_row and 1.65 <= dist <= 2.34 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(10, 14))
            if obs.blade_gap_m < 0.40:
                return V1AdvFalseBeatBait(bait_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, finish_y=-0.04, duration_ticks=16, abort_on_opp_row=True)
            p_line = AimSolver.counter_opposition_line(obs)
            return V1AdvActiveParry(parry_side=1.0 if p_line == GuardLine.SIXTE else -1.0, height_bias=0.0, riposte_urgency=0.92, duration_ticks=16)
        if self.tempo.opp_is_fatigued and 1.62 <= dist <= 2.36 and self._cooldown == 0 and obs.my_stamina > 0.36:
            self._cooldown = int(self.rng.integers(10, 14))
            if dist <= 2.08 and (obs.my_stamina < 0.52 or self.rng.random() < 0.55):
                if self.rng.random() < 0.35:
                    return V1AdvUnderGuardFlick(low_target_y=-0.18, low_target_z=0.0, inversion_roll=0.5, duration_ticks=16, abort_on_opp_row=True)
                return V1AdvAngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=16, abort_on_opp_row=True)
            return Lunge(target=TargetZone.TORSO, depth=0.82, line=pref_line, stance=Stance.STANDARD if obs.my_stamina < 0.50 else Stance.DEEP, pre_extend_ticks=0)

        # 6. High-conversion RoW finishes & Cheung Ka-long neural flick / compound neutral (1.56 - 2.44 m)
        if 1.56 <= dist <= 2.44 and self._cooldown == 0:
            if obs.have_row:
                self._cooldown = int(self.rng.integers(11, 15))
                if 1.68 <= dist <= 2.08 and self.rng.random() < 0.35:
                    if self.rng.random() < 0.35:
                        return V1AdvUnderGuardFlick(low_target_y=-0.18, low_target_z=0.0, inversion_roll=0.5, duration_ticks=18, abort_on_opp_row=True)
                    return V1AdvAngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=18, abort_on_opp_row=True)
                if obs.blade_gap_m < 0.30 and self.rng.random() < 0.25:
                    return V1AdvFalseBeatBait(bait_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, finish_y=-0.04, duration_ticks=16, abort_on_opp_row=True)
                if obs.blade_gap_m < 0.28 and self.rng.random() < 0.28:
                    return V1AdvCoupeCutOver(target_y=-0.05, target_z=0.0, lift_clearance_m=0.16, duration_ticks=16, abort_on_opp_row=True)
                return Lunge(
                    target=TargetZone.TORSO, depth=0.86, line=pref_line, stance=Stance.DEEP, pre_extend_ticks=1
                )

            # Stop the crawl! Against a rushing opponent inside 2.05 m, snap Attack-in-Prep!
            if obs.closing_speed_mps > 0.35 and dist <= 2.15:
                self._cooldown = int(self.rng.integers(10, 14))
                return V1AdvAttackInPrep(snap_urgency=0.90, target_y=-0.04, duration_ticks=22, abort_on_opp_row=True)

            # Hidden-blade flick approach: tuck blade back/low in Octave (`Arm.RETRACT`) while
            # closing into flick sweet spot (`<= 2.02 m`) to completely deny high-torque beats!
            if self._plan == "whip_flick_march" and dist > 2.05:
                return RawAction(
                    footwork=self.safe_footwork(Footwork.ADVANCE, obs),
                    arm=Arm.RETRACT,
                    line=GuardLine.OCTAVE,
                    wrist_pitch=-0.28,
                    wrist_yaw=0.28,
                    stance=Stance.DEEP if obs.my_stamina > 0.42 else Stance.STANDARD,
                )

            if self._delay_ticks > 0:
                self._delay_ticks -= 1
            else:
                self._cooldown = int(self.rng.integers(11, 15))
                self._delay_ticks = int(self.rng.integers(0, 6))
                if self._plan == "whip_flick_march" and dist <= 2.02:
                    if self.rng.random() < 0.45:
                        return V1AdvUnderGuardFlick(low_target_y=-0.18, low_target_z=0.0, inversion_roll=0.5, duration_ticks=24, abort_on_opp_row=True)
                    return V1AdvAngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=24, abort_on_opp_row=True)
                if self._plan == "disengage_evade" and obs.blade_gap_m < 0.38:
                    return V1AdvCoupeCutOver(target_y=-0.05, target_z=0.0, lift_clearance_m=0.16, duration_ticks=24, abort_on_opp_row=True)
                if self._plan == "compound_feint" and dist <= 2.38:
                    return V1AdvFalseBeatBait(bait_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, finish_y=-0.05, duration_ticks=24, abort_on_opp_row=True)
                if self._plan == "deep_lunge_late" and dist > 2.18 and obs.my_stamina > 0.40 and self.rng.random() < 0.45:
                    return Fleche(target=TargetZone.TORSO, line=pref_line, stance=Stance.DEEP)
                if dist > 2.10 and self.rng.random() < 0.16:
                    self._cooldown = int(self.rng.integers(7, 11))
                    return CheckStep(forward_first=True, stance=Stance.DEEP)
                return Lunge(
                    target=TargetZone.TORSO, depth=0.86, line=pref_line, stance=Stance.DEEP, pre_extend_ticks=1
                )

        # 7. Dynamic floating-point march in Octave absence-of-blade (~2.08 m)
        bounce = 0.12 if ((self.tick // 16) % 2 == 0) else -0.10
        target_dist = 2.08 + bounce
        fw = Footwork.IDLE
        if dist > target_dist + 0.09:
            fw = self.safe_footwork(Footwork.ADVANCE, obs)
        elif dist < target_dist - 0.10:
            fw = self.safe_footwork(Footwork.RETREAT, obs)

        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=GuardLine.OCTAVE,
            wrist_pitch=-0.10,
            wrist_yaw=0.10,
            stance=Stance.HIGH if (dist > 2.30 and obs.my_stamina < 0.72) else (Stance.DEEP if (dist < 2.20 and obs.my_stamina > 0.52) else Stance.STANDARD),
        )
