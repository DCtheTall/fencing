"""HandSniperBot (Épée v2) — Koki Kano archetype (French-Grip Counter-Offensive Tactician).

French-grip (+5.5 cm reach) sniper with an extra-firm blade, high regen & agility.
Mixes Kano's provocative neutral tactics: abrupt CheckStep distance probes, wrist/arm
"tinker" threats (half-lunges & quick flicks), occasional foot probes to pull guards down,
and second-intention forearm/chest counter-opposition against over-committed attacks.
"""

from __future__ import annotations

from fencing_sdk import (
    AimSolver,
    Arm,
    BladeFirmness,
    CheckStep,
    Disengage,
    FeintDisengage,
    FencerAgent,
    FencerStats,
    Flick,
    Footwork,
    GuardLine,
    Loadout,
    Lunge,
    NeuralActiveParry,
    NeuralMicroSpacing,
    NeuralPullShort,
    ObservationView,
    RawAction,
    Skill,
    StaminaRecover,
    Stance,
    TargetZone,
    Weapon,
)


class HandSniperBot(FencerAgent):
    """Archetype 5 (Épée): Koki Kano — French-Grip Hand-Sniping Counter-Attacker (Royal Blue shoes)."""

    name = "HandSniperBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.EPEE,
                left_handed=left_handed,
                french_grip=True,
                firmness=BladeFirmness.EXTRA_FIRM,
                rest_arc_cm=0.0,
                initial_stance=Stance.STANDARD,
                stats=FencerStats.from_60pt(12, 5, 10, 11, 11, 11),
                shoe_color=(0.22, 0.45, 0.92),
            )
        )
        self._cooldown: int = 0
        self._probe_ticks: int = 0
        self._plan: str = "snipe_check"
        self._plan_timer: int = 0
        self._bounce_period: int = 20

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if r < 0.30:
            self._plan = "snipe_check"
        elif r < 0.60:
            self._plan = "tinker_wrist"
        elif r < 0.80:
            self._plan = "patient_bait"
        else:
            self._plan = "toe_probe"
        self._plan_timer = int(self.rng.integers(24, 49))
        self._bounce_period = int(self.rng.integers(14, 27))

    def on_reset(self, seed: int, side: int) -> None:
        self._cooldown = 0
        self._probe_ticks = 0
        self._pick_plan()

    def on_touch_reset(self, obs: ObservationView) -> None:
        self._cooldown = 0
        self._probe_ticks = 0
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
        opp_line = AimSolver.counter_opposition_line(obs)
        low_line = GuardLine.OCTAVE if obs.same_handed else GuardLine.SEPTIME
        high_line = GuardLine.SIXTE if obs.same_handed else GuardLine.QUARTE

        # 1. Close-quarters infighting: duck + step back or extend if pinned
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

        # 2. Never abort our own lunge mid-drive
        if self.runner.is_busy and obs.my_footwork_code in (4, 5, 7):
            return None

        # 3. Kano's French-grip defense: when trailing, pull short to avoid double-touch trades!
        need_single = obs.is_trailing and (obs.opp_touches_to_win <= 5 or obs.score_diff <= -2)
        if (
            obs.opp_lunging
            or (obs.opp_arm_ext > 0.52 and obs.closing_speed_mps > 0.22)
            or (obs.opp_tip_y < 0.78 and obs.opp_arm_ext > 0.36 and dist < 2.62)
        ) and dist < 2.70:
            if need_single and not obs.is_la_belle and obs.opp_tip_y >= 0.78 and dist > 2.24 and obs.rear_wall_margin_m > 1.50:
                # Neural Group A #5 Pull-Short Whiff-Punish (full neural control)
                if not self.runner.is_busy or self.runner.active_name != "NeuralPullShort":
                    return NeuralPullShort(counter_y=-0.04, counter_z=0.0, safety_margin_m=0.22, duration_ticks=16, footwork_only=False)
                return None
            if need_single and not obs.is_la_belle and obs.opp_tip_y >= 0.78 and dist <= 2.24:
                if not self.runner.is_busy or self.runner.active_name != "NeuralActiveParry":
                    return NeuralActiveParry(parry_side=1.0 if opp_line == GuardLine.SIXTE else -1.0, height_bias=0.0, riposte_urgency=0.90, duration_ticks=24)
                return None
            if obs.opp_tip_y < 0.78:
                # Pull front foot back & punish exposed high chest/wrist with French-grip reach!
                target = TargetZone.FRONT_ARM if hand_x >= 0.48 else TargetZone.CHEST
            elif need_single:
                # Prefer shallow single-light wrist/arm target over risky body double!
                target = TargetZone.FRONT_ARM
            else:
                target = TargetZone.FRONT_ARM if hand_x >= 0.54 else TargetZone.CHEST
            line, pitch, yaw = AimSolver.aim_at_zone(
                obs, target, line=opp_line, lead_ticks=2.5, flat_reach=True
            )
            fw = self.safe_footwork(Footwork.RETREAT if dist < 2.46 else Footwork.IDLE, obs)
            stance = Stance.DUCK if (obs.my_stamina > 0.38 and dist < 2.18 and obs.opp_tip_y >= 0.78) else Stance.DEEP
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

        # 3b. French-grip energy-saving pacing (skip recovery on La Belle / match point!)
        if obs.my_stamina < 0.42 and dist > 2.26 and not obs.opp_lunging and not obs.is_la_belle and obs.opp_touches_to_win > 1:
            return StaminaRecover(resume_stamina=0.58, safe_dist_m=2.52, danger_dist_m=2.14, stance=Stance.HIGH, line=high_line, max_ticks=30)

        # 3c. Pressure fatigued opponent with French-grip reach snipe!
        if self.tempo.opp_is_fatigued and 1.98 <= dist <= 2.48 and self._cooldown == 0 and obs.my_stamina > 0.40:
            self._cooldown = int(self.rng.integers(12, 17))
            return Lunge(
                target=TargetZone.FRONT_ARM if hand_x >= 0.48 else TargetZone.FLANK,
                depth=0.68,
                line=opp_line if hand_x >= 0.48 else low_line,
                stance=Stance.DEEP,
                flat_reach=True,
                pre_extend_ticks=0,
            )

        # 4. Active second-intention probe -> varied Kano finish (forearm snipe, low flank, or disengage)
        if self._probe_ticks > 0:
            self._probe_ticks -= 1
            if self._probe_ticks == 0 and dist <= 2.58:
                self._cooldown = int(self.rng.integers(13, 21))
                roll = self.rng.random()
                if self._plan == "toe_probe" and dist <= 2.34 and roll < 0.60:
                    return Lunge(
                        target=TargetZone.FOOT, depth=0.80, line=low_line, stance=Stance.DEEP, pre_extend_ticks=1
                    )
                if roll < 0.45 and hand_x >= 0.50:
                    return Lunge(
                        target=TargetZone.FRONT_ARM,
                        depth=0.66,
                        line=opp_line,
                        stance=Stance.DEEP,
                        flat_reach=True,
                        pre_extend_ticks=1,
                    )
                if roll < 0.78:
                    return Lunge(
                        target=TargetZone.FLANK,
                        depth=0.78,
                        line=low_line,
                        stance=Stance.DEEP,
                        flat_reach=True,
                        pre_extend_ticks=1,
                    )
                return FeintDisengage(
                    feint_target=TargetZone.FRONT_ARM,
                    finish_target=TargetZone.CHEST,
                    feint_ticks=3,
                    lunge=True,
                )
            line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=opp_line, flat_reach=True)
            return RawAction(
                footwork=self.safe_footwork(Footwork.ADVANCE if dist > 2.14 else Footwork.IDLE, obs),
                arm=Arm.EXTEND,
                line=line,
                wrist_pitch=pitch,
                wrist_yaw=yaw,
                stance=Stance.DEEP,
            )

        # 5. Punish opponent recovery with crisp French-grip half-lunge
        if obs.opp_recovering and 1.72 <= dist <= 2.74 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(11, 17))
            tgt = TargetZone.FRONT_ARM if (dist > 2.24 or self.rng.random() < 0.55) else TargetZone.FLANK
            return Lunge(
                target=tgt,
                depth=0.68,
                line=opp_line if tgt == TargetZone.FRONT_ARM else low_line,
                stance=Stance.DEEP,
                flat_reach=True,
                pre_extend_ticks=1,
            )

        # 6. Mixed neutral triggers in French-grip sweet spot (1.92 - 2.48 m)
        if 1.92 <= dist <= 2.48 and self._cooldown == 0:
            # Yield to prise-de-fer blade pressure with tight low-line disengage or forearm snipe!
            if obs.blade_gap_m < 0.18 and dist <= 2.40 and self.rng.random() < 0.50:
                self._cooldown = int(self.rng.integers(11, 16))
                if hand_x >= 0.48:
                    return Lunge(
                        target=TargetZone.FRONT_ARM,
                        depth=0.64,
                        line=opp_line,
                        stance=Stance.DEEP,
                        flat_reach=True,
                        pre_extend_ticks=0,
                    )
                return Disengage(around="under", finish_target=TargetZone.FLANK, lunge=True)

            # Opportunistic French-grip arm/flank snipe when opponent extends early
            if obs.opp_arm_ext > 0.46 and dist <= 2.40:
                self._cooldown = int(self.rng.integers(13, 18))
                if self.rng.random() < 0.48 and hand_x >= 0.54:
                    return Lunge(
                        target=TargetZone.FRONT_ARM,
                        depth=0.66,
                        line=opp_line,
                        stance=Stance.DEEP,
                        flat_reach=True,
                        pre_extend_ticks=1,
                    )
                return Lunge(
                    target=TargetZone.FLANK,
                    depth=0.80,
                    line=low_line,
                    stance=Stance.DEEP,
                    flat_reach=True,
                    pre_extend_ticks=1,
                )

            if self._plan == "snipe_check" and dist > 2.22 and self.rng.random() < 0.16:
                self._cooldown = int(self.rng.integers(10, 15))
                if dist > 2.48:
                    return NeuralMicroSpacing(desired_dist_m=2.36, guard_height_bias=0.1, duration_ticks=12, footwork_only=False)
                return CheckStep(forward_first=True, stance=Stance.DEEP)

            if self._plan == "tinker_wrist" and dist <= 2.38 and self.rng.random() < 0.22:
                self._probe_ticks = int(self.rng.integers(3, 5))
                line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=opp_line, flat_reach=True)
                return RawAction(
                    footwork=self.safe_footwork(Footwork.ADVANCE, obs),
                    arm=Arm.EXTEND,
                    line=line,
                    wrist_pitch=pitch,
                    wrist_yaw=yaw,
                    stance=Stance.DEEP,
                )

            if self._plan == "toe_probe" and dist <= 2.34 and self.rng.random() < 0.20:
                self._probe_ticks = 3
                line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=opp_line, flat_reach=True)
                return RawAction(
                    footwork=self.safe_footwork(Footwork.ADVANCE, obs),
                    arm=Arm.EXTEND,
                    line=line,
                    wrist_pitch=pitch,
                    wrist_yaw=yaw,
                    stance=Stance.DEEP,
                )

            if self._plan == "patient_bait" and dist <= 2.36 and (obs.closing_speed_mps > 0.25 or self.rng.random() < 0.14):
                self._cooldown = int(self.rng.integers(13, 18))
                return Lunge(
                    target=TargetZone.FRONT_ARM if hand_x >= 0.54 else TargetZone.FLANK,
                    depth=0.68,
                    line=opp_line if hand_x >= 0.54 else low_line,
                    stance=Stance.DEEP,
                    flat_reach=True,
                    pre_extend_ticks=1,
                )

        # 7. Varied French-grip measure control with Kano's micro-hesitations
        base_dist = 2.28 if self._plan == "patient_bait" else 2.16
        if obs.rear_wall_margin_m < 1.6:
            base_dist -= 0.14
        bounce = 0.12 if ((self.tick // self._bounce_period) % 2 == 0) else -0.10
        target_dist = base_dist + bounce
        if dist > target_dist + 0.09:
            fw = self.safe_footwork(Footwork.ADVANCE, obs)
        elif dist < target_dist - 0.10:
            fw = self.safe_footwork(Footwork.RETREAT, obs)
        else:
            fw = Footwork.IDLE

        idle_line = high_line if self._plan in ("tinker_wrist", "snipe_check") else GuardLine.QUARTE
        line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=idle_line, flat_reach=True)
        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=line,
            wrist_pitch=pitch * 0.4,
            wrist_yaw=yaw * 0.5,
            stance=Stance.HIGH if (dist > 2.38 and obs.my_stamina < 0.72) else (Stance.DEEP if (dist < 2.22 and obs.my_stamina > 0.48) else Stance.STANDARD),
        )
