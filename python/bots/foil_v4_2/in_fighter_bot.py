"""InFighterBot (Foil v2) — Lee Kiefer archetype (Distance-Stealing & Close-Quarters In-Fighter).

Flexible `0.9 cm` curved blade with max agility (`14`), whip (`12`), and efficiency (`11`).
Mixes Lee Kiefer's signature sudden distance-stealing advances, rapid direction reversals
(`CheckStep`), ducking dynamic `ParryRiposte`, and relentless close-pocket (`< 1.60 m`)
retracted-arm torso angulations and close flicks.
"""

from __future__ import annotations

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
    Flick,
    Footwork,
    GuardLine,
    Loadout,
    Lunge,
    NeuralActiveParry,
    NeuralAngledFlick,
    NeuralBladeBeat,
    NeuralCircularParry,
    NeuralCoupeCutOver,
    NeuralInfightingRemise,
    NeuralPullShort,
    NeuralYieldingParry,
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


class InFighterBot(FencerAgent):
    """Archetype 3 (Foil): Lee Kiefer — Close-Quarters In-Fighter (Emerald Green shoes)."""

    name = "InFighterBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.FOIL,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.FLEXIBLE,
                rest_arc_cm=0.9,
                initial_stance=Stance.DEEP,
                stats=FencerStats.from_60pt(8, 11, 7, 13, 12, 9),
                shoe_color=(0.20, 0.78, 0.46),
            )
        )
        self._cooldown: int = 0
        self._plan: str = "steal_distance"
        self._plan_timer: int = 0
        self._delay_ticks: int = 0
        self._close_ticks: int = 0
        self._breakout_ticks: int = 0

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if r < 0.34:
            self._plan = "steal_distance"
        elif r < 0.62:
            self._plan = "direction_reversal"
        elif r < 0.84:
            self._plan = "pocket_flick"
        else:
            self._plan = "crash_fleche"
        self._plan_timer = int(self.rng.integers(20, 40))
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

    def choose_pre_action_stance(self, obs: ObservationView) -> Stance:
        return Stance.HIGH if obs.my_stamina < 0.65 else Stance.STANDARD

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        if self._cooldown > 0:
            self._cooldown -= 1
        if self._plan_timer > 0:
            self._plan_timer -= 1
        else:
            self._pick_plan()

        dist = obs.distance_m
        pref_line = GuardLine.QUARTE

        # 1. Signature close-quarters infighting (`< 1.58 m`): active angulated finish + stalemate breaker
        if self._breakout_ticks > 0:
            self._breakout_ticks -= 1
            if dist >= 1.82:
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

        if dist < 1.58:
            self._close_ticks += 1
            if obs.opp_has_row and (not self.runner.is_busy or self.runner.active_name != "ParryRiposte"):
                return ParryRiposte(
                    parry_line=None,
                    riposte_target=TargetZone.TORSO,
                    use_duck=(obs.my_stamina > 0.36),
                    max_parry_ticks=7,
                    extend_on_parry=False,
                )
            # Stalemate breaker: after ~0.3s in close range without a touch, create space or force finish
            if self._close_ticks >= 18:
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
                    return NeuralInfightingRemise(target_y=-0.08, target_z=0.0, elbow_tuck=0.80, duration_ticks=20, abort_on_opp_row=True)
            # Active Kiefer pocket work: quick standing flick or alternating high/low close extension
            if not self.runner.is_busy and dist >= 1.32 and self._close_ticks in (2, 10):
                return NeuralInfightingRemise(target_y=-0.08, target_z=0.0, elbow_tuck=0.80, duration_ticks=20, abort_on_opp_row=True)
            alt_close = GuardLine.QUARTE if ((self._close_ticks // 5) % 2 == 0) else GuardLine.SEPTIME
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

        # 2. Never abort our own lunge mid-drive when we have RoW
        if self.runner.is_busy and obs.my_footwork_code in (4, 5, 7) and not obs.opp_has_row:
            return None

        # 3. Punish opponent recovery immediately (attack-no!) with Fleche or Deep Lunge!
        if obs.opp_recovering and 1.58 <= dist <= 2.75 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(10, 15))
            if dist > 2.22 and obs.my_stamina > 0.36:
                return Fleche(target=TargetZone.TORSO, line=pref_line, stance=Stance.DEEP)
            return Lunge(
                target=TargetZone.TORSO, depth=0.86, line=pref_line, stance=Stance.DEEP, pre_extend_ticks=1
            )

        # 4. Opponent holds Point-in-Line: advance and BeatAttack to break it!
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE:
            if not self.runner.is_busy:
                if dist <= 2.48:
                    self._cooldown = 12
                    return NeuralBladeBeat(beat_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, intensity=0.90, duration_ticks=24)
                line, pitch, yaw = AimSolver.aim_at_point(obs, obs.opp_foible, line=pref_line)
                return RawAction(
                    footwork=self.safe_footwork(Footwork.ADVANCE, obs),
                    arm=Arm.NEUTRAL,
                    line=line,
                    wrist_pitch=pitch * 0.5,
                    wrist_yaw=yaw * 0.6,
                    stance=Stance.DEEP if obs.my_stamina > 0.40 else Stance.STANDARD,
                )
            return None

        # 5. Opponent has Right-of-Way: pull short if far, else Ducking dynamic ParryRiposte!
        if obs.opp_has_row or (obs.opp_lunging and not obs.have_row):
            if obs.opp_lunging and dist > 2.08 and obs.rear_wall_margin_m > 1.45:
                if not self.runner.is_busy or self.runner.active_name != "NeuralPullShort":
                    return NeuralPullShort(counter_y=-0.04, counter_z=0.0, safety_margin_m=0.22, duration_ticks=16, footwork_only=True, target_zone=TargetZone.TORSO, blade_line=pref_line, arm_mode="auto", abort_on_opp_row=True)
                return None
            if dist < 2.28:
                if obs.blade_contact and obs.my_blade_deflection > 0.14:
                    if not self.runner.is_busy or self.runner.active_name != "NeuralYieldingParry":
                        self._cooldown = 8
                        return NeuralYieldingParry(cede_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, counter_y=-0.05, counter_z=0.0, duration_ticks=24)
                    return None
                if not self.runner.is_busy or self.runner.active_name not in ("NeuralActiveParry", "NeuralCircularParry"):
                    self._cooldown = 8
                    if dist > 1.82:
                        return NeuralCircularParry(sweep_dir=1.0 if pref_line == GuardLine.SIXTE else -1.0, target_line=0.0, duration_ticks=24)
                    return NeuralActiveParry(parry_side=1.0 if pref_line == GuardLine.SIXTE else -1.0, height_bias=0.0, riposte_urgency=0.90, duration_ticks=24)
                return None
            else:
                line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.TORSO, line=pref_line)
                return RawAction(
                    footwork=self.safe_footwork(Footwork.RETREAT, obs),
                    arm=Arm.NEUTRAL,
                    line=line,
                    wrist_pitch=pitch * 0.4,
                    wrist_yaw=yaw * 0.5,
                    stance=Stance.DEEP if obs.my_stamina > 0.40 else Stance.STANDARD,
                )

        if self.runner.is_busy:
            return None

        # 5b. Infighter leg economy (skip recovery on La Belle / match point; recover earlier when safely ahead!)
        stam_thresh = 0.48 if obs.score_diff >= 3 else 0.42
        if obs.my_stamina < stam_thresh and dist > 2.22 and not obs.opp_has_row and not obs.is_la_belle and obs.opp_touches_to_win > 1:
            return StaminaRecover(resume_stamina=0.60, safe_dist_m=2.45, danger_dist_m=2.06, stance=Stance.HIGH, line=GuardLine.SEPTIME, max_ticks=30)

        # 5c. Score-aware urgency: trailing late or La Belle -> drop delay and collapse pocket decisively!
        if (obs.is_la_belle or (obs.is_trailing and obs.opp_touches_to_win <= 4)) and 1.58 <= dist <= 2.38 and self._cooldown == 0 and not obs.opp_has_row:
            self._delay_ticks = 0

        # 5c. Exploit fatigued opponent by collapsing into Kiefer's pocket!
        if self.tempo.opp_is_fatigued and 1.58 <= dist <= 2.34 and self._cooldown == 0 and obs.my_stamina > 0.36:
            self._cooldown = int(self.rng.integers(10, 14))
            if dist <= 1.98:
                return Flick(target=TargetZone.TORSO, lunge=False, windup_ticks=2)
            return Lunge(target=TargetZone.TORSO, depth=0.86, line=pref_line, stance=Stance.DEEP, pre_extend_ticks=0)

        # 6. Kiefer's mixed distance-stealing & pocket-crashing neutral (1.58 - 2.48 m)
        if 1.58 <= dist <= 2.48 and self._cooldown == 0:
            if obs.have_row:
                self._cooldown = int(self.rng.integers(10, 14))
                if dist <= 1.98 and self.rng.random() < 0.32:
                    return Flick(target=TargetZone.TORSO, lunge=False, windup_ticks=2)
                return Lunge(
                    target=TargetZone.TORSO, depth=0.86, line=pref_line, stance=Stance.DEEP, pre_extend_ticks=0
                )

            if self._delay_ticks > 0:
                self._delay_ticks -= 1
            else:
                self._cooldown = int(self.rng.integers(11, 16))
                self._delay_ticks = int(self.rng.integers(0, 7))
                if self._plan == "direction_reversal" and dist > 2.02 and self.rng.random() < 0.55:
                    self._cooldown = int(self.rng.integers(7, 11))
                    return CheckStep(forward_first=bool(self.rng.random() < 0.45), stance=Stance.DEEP)
                if self._plan == "pocket_flick" and dist <= 2.08:
                    return NeuralAngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=24, abort_on_opp_row=True)
                if self._plan == "crash_fleche" and dist > 2.08 and obs.my_stamina > 0.38:
                    return Fleche(target=TargetZone.TORSO, line=pref_line, stance=Stance.DEEP)
                if self.rng.random() < 0.25:
                    return NeuralCoupeCutOver(target_y=-0.05, target_z=0.0, lift_clearance_m=0.16, duration_ticks=24, abort_on_opp_row=True)
                return Lunge(
                    target=TargetZone.TORSO, depth=0.86, line=pref_line, stance=Stance.DEEP, pre_extend_ticks=1
                )

        # 7. Sudden distance-stealing stalk in Septime (denies beats!) to collapse pocket (~1.96 m)
        target_dist = 1.92 if self._plan == "steal_distance" else 2.08
        fw = self.safe_footwork(Footwork.ADVANCE if dist > target_dist else Footwork.IDLE, obs)
        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=GuardLine.SEPTIME,
            wrist_pitch=-0.08,
            wrist_yaw=-0.08,
            stance=Stance.DEEP if obs.my_stamina > 0.40 else Stance.STANDARD,
        )
