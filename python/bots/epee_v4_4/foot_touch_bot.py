"""FootTouchBot (Épée v2) — Rubén Limardo archetype (Clinical Low-Line & Foot-Touch Chess).

Agile, patient distance manipulator with a firm, slightly curved (`0.7 cm`) blade.
Mixes Limardo's signature micro-bounces, CheckStep tempo probes, deceptive high-line
Quarte feints to lift the opponent's guard, and balanced low-line foot/ankle/flank lunges
timed to the opponent's forward half-step — all inside a hyper-safe defensive framework.
"""

from __future__ import annotations

from fencing_sdk.skills.neural_v1_adv import *
from fencing_sdk import (
    AimSolver,
    Arm,
    BladeFirmness,
    CheckStep,
    FeintDisengage,
    FencerAgent,
    FencerStats,
    Footwork,
    GuardLine,
    Loadout,
    Lunge,
    ObservationView,
    RawAction,
    Skill,
    StaminaRecover,
    Stance,
    TargetZone,
    Weapon,
)


class FootTouchBot(FencerAgent):
    """Archetype 7 (Épée): Rubén Limardo — Foot-Touch & Low-Line Specialist (Emerald Green shoes)."""

    name = "FootTouchBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.EPEE,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.FIRM,
                rest_arc_cm=0.7,
                initial_stance=Stance.STANDARD,
                stats=FencerStats.from_60pt(9, 7, 12, 13, 10, 9),
                shoe_color=(0.20, 0.78, 0.46),
            )
        )
        self._cooldown: int = 0
        self._feint_ticks: int = 0
        self._plan: str = "foot_snipe"
        self._plan_timer: int = 0
        self._bounce_period: int = 16

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if r < 0.34:
            self._plan = "foot_snipe"
        elif r < 0.62:
            self._plan = "high_feint_foot"
        elif r < 0.82:
            self._plan = "low_flank_counter"
        else:
            self._plan = "chess_bounce"
        self._plan_timer = int(self.rng.integers(24, 47))
        self._bounce_period = int(self.rng.integers(12, 23))

    def on_reset(self, seed: int, side: int) -> None:
        self._cooldown = 0
        self._feint_ticks = 0
        self._pick_plan()

    def on_touch_reset(self, obs: ObservationView) -> None:
        self._cooldown = 0
        self._feint_ticks = 0
        self._pick_plan()

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        if self._cooldown > 0:
            self._cooldown -= 1
        if self._plan_timer > 0:
            self._plan_timer -= 1
        else:
            self._pick_plan()

        dist = obs.distance_m
        hand_x = float(obs.opp_hand_pos[0])
        low_line = GuardLine.OCTAVE if obs.same_handed else GuardLine.SEPTIME
        match_line = AimSolver.counter_opposition_line(obs)

        # 1. Close infighting: duck + step back or extend if pinned
        if dist < 1.48:
            line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FLANK, line=low_line, flat_reach=True)
            pinned = obs.rear_wall_margin_m < 1.15
            return RawAction(
                footwork=self.safe_footwork(Footwork.ADVANCE if pinned else Footwork.RETREAT, obs),
                arm=Arm.EXTEND if (pinned or dist >= 1.30) else Arm.RETRACT,
                line=line,
                wrist_pitch=pitch,
                wrist_yaw=yaw,
                stance=Stance.DUCK if obs.my_stamina > 0.36 else Stance.STANDARD,
            )

        # 2. Never abort mid-lunge
        if self.runner.is_busy and obs.my_footwork_code in (4, 5, 7):
            return None

        # 3. Hyper-safe defense: when trailing, pull short at safe distance to avoid double-touch trades!
        need_single = obs.is_trailing and (obs.opp_touches_to_win <= 5 or obs.score_diff <= -2)
        if (
            obs.opp_lunging
            or obs.opp_footwork_code == 7
            or (obs.opp_arm_ext > 0.52 and obs.closing_speed_mps > 0.22)
        ) and dist < 2.74:
            is_fleche = obs.opp_footwork_code == 7 or obs.closing_speed_mps > 0.70
            if need_single and not obs.is_la_belle and not is_fleche and dist > 2.16 and obs.rear_wall_margin_m > 1.45:
                if not self.runner.is_busy or self.runner.active_name != "V1AdvPullShort":
                    return V1AdvPullShort(counter_y=-0.10, counter_z=0.0, safety_margin_m=0.22, duration_ticks=20, footwork_only=False)
                return None
            if obs.blade_contact and obs.my_blade_deflection > 0.14 and dist < 2.20:
                if not self.runner.is_busy or self.runner.active_name != "V1AdvYieldingParry":
                    return V1AdvYieldingParry(cede_side=1.0 if obs.same_handed else -1.0, counter_y=-0.08, counter_z=0.0, duration_ticks=24)
                return None
            if need_single and not obs.is_la_belle and not is_fleche and dist <= 2.16:
                if obs.opp_tip_y < 0.82:
                    if not self.runner.is_busy or self.runner.active_name != "V1AdvLowLineSweepParry":
                        return V1AdvLowLineSweepParry(sweep_line=1.0 if match_line == GuardLine.SIXTE else -1.0, riposte_urgency=0.90, duration_ticks=24)
                    return None
                if not self.runner.is_busy or self.runner.active_name != "V1AdvActiveParry":
                    return V1AdvActiveParry(parry_side=1.0 if match_line == GuardLine.SIXTE else -1.0, height_bias=0.0, riposte_urgency=0.90, duration_ticks=24)
                return None
            if obs.opp_lunging and dist < 2.20 and obs.opp_tip_y >= 0.90 and obs.my_stamina > 0.42 and not is_fleche:
                if not self.runner.is_busy or self.runner.active_name != "V1AdvEsquiveVoid":
                    return V1AdvEsquiveVoid(counter_y=-0.16, counter_z=0.0, duration_ticks=16, footwork_only=False)
                return None
            target = TargetZone.CHEST if (is_fleche and not obs.same_handed) else (TargetZone.FRONT_ARM if (need_single or hand_x >= 0.52) else TargetZone.CHEST)
            line, pitch, yaw = AimSolver.aim_at_zone(
                obs, target, line=match_line, lead_ticks=3.0 if is_fleche else 2.5, flat_reach=True
            )
            fw = self.safe_footwork(Footwork.RETREAT if dist < 2.44 else Footwork.IDLE, obs)
            stance = Stance.DUCK if (obs.my_stamina > 0.38 and dist < 2.20 and not is_fleche) else Stance.DEEP
            return RawAction(
                footwork=fw,
                arm=Arm.EXTEND,
                line=line,
                wrist_pitch=pitch,
                wrist_yaw=yaw,
                stance=stance,
            )

        if self.runner.is_busy:
            return None

        # 3b. Bout-scale stamina pacing (skip recovery on La Belle / match point!)
        if obs.my_stamina < 0.42 and dist > 2.26 and not obs.opp_lunging and not obs.is_la_belle and obs.opp_touches_to_win > 1:
            return StaminaRecover(resume_stamina=0.58, safe_dist_m=2.50, danger_dist_m=2.12, stance=Stance.HIGH, line=low_line, max_ticks=30)

        # 3c. Deceleration / flat-footed trap: stricter arm-retracted check when trailing to guarantee single light!
        if (
            (self.tempo.opp_is_stalling or self.tempo.opp_is_fatigued)
            and obs.opp_arm_ext < (0.28 if need_single else 0.38)
            and 1.92 <= dist <= 2.30
            and self._cooldown == 0
            and (obs.my_stamina > 0.40 or obs.is_la_belle)
        ):
            self._cooldown = int(self.rng.integers(12, 17))
            if self.rng.random() < 0.60:
                return V1AdvLimbStopHit(target_limb_idx=1.0, max_ext_depth=0.75, duration_ticks=18)
            return Lunge(target=TargetZone.FOOT, depth=0.82, line=low_line, stance=Stance.DEEP, pre_extend_ticks=0)

        # 4. Active high-line Quarte feint -> balanced Foot or Low-Flank lunge (opposition-protected in RvL)
        if self._feint_ticks > 0:
            self._feint_ticks -= 1
            if self._feint_ticks == 0 and dist <= 2.54:
                self._cooldown = int(self.rng.integers(13, 19))
                if not obs.same_handed and self.rng.random() < 0.60:
                    return Lunge(
                        target=TargetZone.CHEST if self.rng.random() < 0.55 else TargetZone.FRONT_ARM,
                        depth=0.78,
                        line=match_line,
                        stance=Stance.DEEP if obs.my_stamina > 0.36 else Stance.STANDARD,
                        flat_reach=True,
                        pre_extend_ticks=1,
                    )
                foot_prob = 0.50 if obs.same_handed else 0.25
                if dist <= 2.28 and obs.opp_arm_ext < 0.40 and self.rng.random() < foot_prob:
                    if self.rng.random() < 0.55:
                        return V1AdvLimbStopHit(target_limb_idx=1.0, max_ext_depth=0.75, duration_ticks=18)
                    return Lunge(
                        target=TargetZone.FOOT,
                        depth=0.84,
                        line=low_line,
                        stance=Stance.DEEP if obs.my_stamina > 0.36 else Stance.STANDARD,
                        pre_extend_ticks=1,
                    )
                if self.rng.random() < 0.40 and dist <= 2.28:
                    return V1AdvUnderGuardFlick(low_target_y=-0.20, low_target_z=0.0, inversion_roll=0.5, duration_ticks=18)
                return Lunge(
                    target=TargetZone.FLANK,
                    depth=0.78,
                    line=low_line if obs.same_handed else match_line,
                    stance=Stance.DEEP if obs.my_stamina > 0.36 else Stance.STANDARD,
                    flat_reach=True,
                    pre_extend_ticks=1,
                )
            line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=match_line, flat_reach=True)
            return RawAction(
                footwork=self.safe_footwork(Footwork.ADVANCE if dist > 2.12 else Footwork.IDLE, obs),
                arm=Arm.EXTEND,
                line=line,
                wrist_pitch=pitch,
                wrist_yaw=yaw,
                stance=Stance.DEEP if obs.my_stamina > 0.36 else Stance.STANDARD,
            )

        # 5. Punish opponent recovery immediately on the low line or foot
        if obs.opp_recovering and 1.70 <= dist <= 2.60 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(12, 18))
            if dist <= 2.32 and self.rng.random() < 0.50:
                return Lunge(target=TargetZone.FOOT, depth=0.84, line=low_line, stance=Stance.DEEP, pre_extend_ticks=1)
            return Lunge(
                target=TargetZone.FLANK, depth=0.75, line=low_line, stance=Stance.DEEP, flat_reach=True, pre_extend_ticks=1
            )

        # 6. Limardo's mixed neutral triggers in striking measure (1.94 - 2.42 m)
        if 1.94 <= dist <= 2.42 and self._cooldown == 0:
            # Opportunistic punish when opponent extends early (never dive to foot into extended blade!)
            if obs.opp_arm_ext > 0.48 and dist <= 2.36:
                self._cooldown = int(self.rng.integers(13, 19))
                if not obs.same_handed:
                    return Lunge(
                        target=TargetZone.FRONT_ARM if hand_x >= 0.54 else TargetZone.CHEST,
                        depth=0.72,
                        line=match_line,
                        stance=Stance.DEEP,
                        flat_reach=True,
                        pre_extend_ticks=1,
                    )
                if self.rng.random() < 0.55:
                    return V1AdvUnderGuardFlick(low_target_y=-0.20, low_target_z=0.0, inversion_roll=0.5, duration_ticks=18)
                return Lunge(
                    target=TargetZone.FLANK,
                    depth=0.76,
                    line=low_line,
                    stance=Stance.DEEP,
                    flat_reach=True,
                    pre_extend_ticks=1,
                )

            # Timed foot-snipe on opponent's forward half-step when their arm is NOT extended
            if (
                self._plan == "foot_snipe"
                and dist <= 2.28
                and obs.opp_arm_ext < 0.38
                and (obs.closing_speed_mps > 0.24 or float(obs.opp_hand_pos[1]) > 1.08)
                and self.rng.random() < (0.28 if obs.same_handed else 0.14)
            ):
                self._cooldown = int(self.rng.integers(14, 20))
                return Lunge(
                    target=TargetZone.FOOT,
                    depth=0.85,
                    line=low_line,
                    stance=Stance.DEEP if obs.my_stamina > 0.36 else Stance.STANDARD,
                    pre_extend_ticks=1,
                )

            # High-feint -> low dive
            if self._plan == "high_feint_foot" and dist <= 2.38 and self.rng.random() < 0.28:
                self._feint_ticks = int(self.rng.integers(3, 5))
                line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=match_line, flat_reach=True)
                return RawAction(
                    footwork=self.safe_footwork(Footwork.ADVANCE, obs),
                    arm=Arm.EXTEND,
                    line=line,
                    wrist_pitch=pitch,
                    wrist_yaw=yaw,
                    stance=Stance.DEEP if obs.my_stamina > 0.36 else Stance.STANDARD,
                )

            # Low-flank disengage counter
            if self._plan == "low_flank_counter" and dist <= 2.38 and self.rng.random() < 0.28:
                self._cooldown = int(self.rng.integers(12, 18))
                if self.rng.random() < 0.45:
                    return V1AdvFalseBeatBait(bait_side=-1.0, finish_y=-0.16, duration_ticks=24)
                return Lunge(
                    target=TargetZone.FLANK,
                    depth=0.78,
                    line=low_line,
                    stance=Stance.DEEP,
                    flat_reach=True,
                    pre_extend_ticks=1,
                )

            # Patient chess CheckStep outside immediate danger, or probe if inside
            if self._plan == "chess_bounce":
                if dist >= 2.26 and self.rng.random() < 0.16:
                    self._cooldown = int(self.rng.integers(10, 15))
                    return CheckStep(forward_first=bool(self.rng.random() < 0.7), stance=Stance.DEEP)
                if dist <= 2.24 and self.rng.random() < 0.22:
                    self._feint_ticks = 3
                    line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=match_line, flat_reach=True)
                    return RawAction(
                        footwork=self.safe_footwork(Footwork.ADVANCE, obs),
                        arm=Arm.EXTEND,
                        line=line,
                        wrist_pitch=pitch,
                        wrist_yaw=yaw,
                        stance=Stance.DEEP,
                    )

        # 7. Limardo's patient micro-bounces around 2.20 m in Deep stance
        bounce = 0.12 if ((self.tick // self._bounce_period) % 2 == 0) else -0.10
        base_dist = 2.22 if self._plan in ("foot_snipe", "chess_bounce") else 2.16
        target_dist = base_dist + bounce
        fw = Footwork.IDLE
        if dist > target_dist + 0.09:
            fw = self.safe_footwork(Footwork.ADVANCE, obs)
        elif dist < target_dist - 0.10:
            fw = self.safe_footwork(Footwork.RETREAT, obs)

        idle_line = GuardLine.SIXTE if (obs.same_handed and self._plan == "high_feint_foot") else GuardLine.QUARTE
        line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=idle_line, flat_reach=True)
        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=line,
            wrist_pitch=pitch * 0.4,
            wrist_yaw=yaw * 0.5,
            stance=Stance.DEEP if obs.my_stamina > 0.40 else Stance.STANDARD,
        )
