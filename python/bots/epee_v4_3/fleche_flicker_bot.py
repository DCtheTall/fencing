"""FlecheFlickerBot (Épée v2) — Romain Cannone archetype (Spatial Disruptor, Duck & Flèche/Flick).

Explosive speed (`15/16`) + whip (`14/16`) + flexible `0.95 cm` curved blade.
Mixes Cannone's unorthodox neutral disruption: dramatic low `Stance.DUCK` invitations
beneath the opponent's point, "broken-time" advance-and-freeze pauses before explosive
Flèche bursts from unexpected distances, and angled Whip-Flicks around the bell guard.
"""

from __future__ import annotations

from fencing_sdk.skills.neural_v1 import *
from fencing_sdk import (
    AimSolver,
    Arm,
    BladeFirmness,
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
    Skill,
    StaminaRecover,
    Stance,
    TargetZone,
    Weapon,
)


class FlecheFlickerBot(FencerAgent):
    """Archetype 8 (Épée): Romain Cannone — Flèche & Wrist-Flick Hunter (Amber Gold shoes)."""

    name = "FlecheFlickerBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.EPEE,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.FLEXIBLE,
                rest_arc_cm=0.95,
                initial_stance=Stance.STANDARD,
                stats=FencerStats.from_60pt(8, 12, 12, 10, 10, 8),
                shoe_color=(0.94, 0.68, 0.18),
            )
        )
        self._cooldown: int = 0
        self._feint_ticks: int = 0
        self._duck_invite_ticks: int = 0
        self._freeze_ticks: int = 0
        self._plan: str = "broken_time_fleche"
        self._plan_timer: int = 0

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if r < 0.30:
            self._plan = "broken_time_fleche"
        elif r < 0.56:
            self._plan = "duck_invitation"
        elif r < 0.80:
            self._plan = "whip_flick"
        else:
            self._plan = "feint_fleche"
        self._plan_timer = int(self.rng.integers(22, 45))

    def on_reset(self, seed: int, side: int) -> None:
        self._cooldown = 0
        self._feint_ticks = 0
        self._duck_invite_ticks = 0
        self._freeze_ticks = 0
        self._pick_plan()

    def on_touch_reset(self, obs: ObservationView) -> None:
        self._cooldown = 0
        self._feint_ticks = 0
        self._duck_invite_ticks = 0
        self._freeze_ticks = 0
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
        match_line = AimSolver.counter_opposition_line(obs)
        low_line = GuardLine.OCTAVE if obs.same_handed else GuardLine.SEPTIME
        high_line = GuardLine.SIXTE if obs.same_handed else GuardLine.QUARTE

        # 1. Close infighting: active ducking flank counter-hit or step back to hitting distance
        if dist < 1.48:
            self._duck_invite_ticks = 0
            self._freeze_ticks = 0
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

        # 2. NEVER abort our own Flèche or Lunge mid-flight!
        if self.runner.is_busy and obs.my_footwork_code in (4, 5, 7):
            return None

        # 3. Against incoming lunge/flèche: when trailing, avoid double-touch trades via pull-short or ParryRiposte!
        need_single = obs.is_trailing and (obs.opp_touches_to_win <= 5 or obs.score_diff <= -2)
        if (obs.opp_lunging or (obs.opp_arm_ext > 0.48 and obs.closing_speed_mps > 0.20)) and dist < 2.74:
            self._duck_invite_ticks = 0
            self._freeze_ticks = 0
            if obs.opp_tip_y < 0.72 and dist < 2.35:
                if not self.runner.is_busy or self.runner.active_name != "V1LowLineSweepParry":
                    return V1LowLineSweepParry(sweep_line=1.0 if match_line == GuardLine.SIXTE else -1.0, riposte_urgency=0.92, duration_ticks=16)
                return None
            if need_single and not obs.is_la_belle:
                if dist > 2.18 and obs.rear_wall_margin_m > 1.50:
                    # Neural Group A #5 Pull-Short Whiff-Punish
                    if not self.runner.is_busy or self.runner.active_name != "V1PullShort":
                        return V1PullShort(counter_y=-0.06, counter_z=0.0, safety_margin_m=0.20, duration_ticks=16)
                    return None
                if dist < 1.55:
                    if not self.runner.is_busy or self.runner.active_name != "V1InfightingPrimeQuinte":
                        return V1InfightingPrimeQuinte(guard_choice=1.0, riposte_y=-0.05, duration_ticks=16)
                    return None
                if not self.runner.is_busy or self.runner.active_name != "V1ExtendedCounterParry":
                    return V1ExtendedCounterParry(
                        counter_side=1.0 if match_line == GuardLine.SIXTE else -1.0,
                        riposte_urgency=0.90,
                        duration_ticks=16,
                    )
                return None
            if obs.opp_lunging and 1.80 <= dist <= 2.24 and obs.opp_tip_y >= 0.85 and obs.my_stamina > 0.40:
                if not self.runner.is_busy or self.runner.active_name != "V1EsquiveVoid":
                    return V1EsquiveVoid(counter_y=-0.14, counter_z=0.0, duration_ticks=20)
                return None
            # Punish low dives (foot hunters) immediately to high chest/hand!
            if obs.opp_tip_y < 0.78:
                target = TargetZone.FRONT_ARM if hand_x >= 0.48 else TargetZone.CHEST
            else:
                target = TargetZone.FRONT_ARM if hand_x >= 0.54 else TargetZone.CHEST
            line, pitch, yaw = AimSolver.aim_at_zone(
                obs, target, line=match_line, lead_ticks=2.5, flat_reach=True
            )
            fw = self.safe_footwork(Footwork.RETREAT if dist < 2.42 else Footwork.IDLE, obs)
            stance = Stance.DUCK if (obs.my_stamina > 0.38 and dist < 2.24) else Stance.DEEP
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
            return StaminaRecover(resume_stamina=0.58, safe_dist_m=2.52, danger_dist_m=2.12, line=low_line, max_ticks=30)

        # 3c. Exploit observed opponent slowdown / stalling with selective Cannone Flèche (avoid doubles when trailing!)
        if (
            (self.tempo.opp_is_fatigued or self.tempo.opp_is_stalling)
            and obs.opp_arm_ext < (0.30 if need_single else 0.44)
            and 2.02 <= dist <= 2.42
            and self._cooldown == 0
            and (obs.my_stamina > 0.50 or obs.is_la_belle)
        ):
            self._cooldown = int(self.rng.integers(14, 20))
            if dist >= 2.44:
                return V1FlecheBurst(target_y=-0.08, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=20)
            return Fleche(target=TargetZone.FLANK, line=match_line, flat_reach=True, stance=Stance.DEEP)

        # 4a. Cannone's dramatic low-duck invitation! (Always ready to snap counter-hit if opp bites!)
        if self._duck_invite_ticks > 0:
            self._duck_invite_ticks -= 1
            if obs.opp_arm_ext > 0.42 or obs.closing_speed_mps > 0.24:
                self._duck_invite_ticks = 0
                self._cooldown = int(self.rng.integers(12, 18))
                return Lunge(
                    target=TargetZone.FLANK, depth=0.74, line=low_line, stance=Stance.DUCK, flat_reach=True, pre_extend_ticks=1
                )
            if self._duck_invite_ticks == 0 or obs.my_stamina < 0.38:
                self._duck_invite_ticks = 0
                if dist <= 2.48 and obs.my_stamina > 0.36:
                    self._cooldown = int(self.rng.integers(13, 19))
                    if self.rng.random() < 0.55:
                        if dist >= 2.30:
                            return V1FlecheBurst(target_y=-0.08, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=20)
                        return Fleche(target=TargetZone.FLANK, line=low_line, flat_reach=True, stance=Stance.DEEP)
                    return Lunge(
                        target=TargetZone.FLANK, depth=0.74, line=low_line, stance=Stance.DEEP, flat_reach=True, pre_extend_ticks=1
                    )
            line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FLANK, line=low_line, flat_reach=True)
            return RawAction(
                footwork=self.safe_footwork(Footwork.RETREAT if dist < 2.18 else Footwork.IDLE, obs),
                arm=Arm.NEUTRAL,
                line=line,
                wrist_pitch=pitch * 0.5,
                wrist_yaw=yaw * 0.5,
                stance=Stance.DUCK,
            )

        # 4b. Cannone's broken-time freeze outside danger -> explosive Flèche burst!
        if self._freeze_ticks > 0:
            self._freeze_ticks -= 1
            if obs.opp_arm_ext > 0.44 or dist < 2.15:
                self._freeze_ticks = 0
            elif self._freeze_ticks == 0 and 2.05 <= dist <= 2.60 and obs.my_stamina > 0.34:
                self._cooldown = int(self.rng.integers(12, 17))
                if dist >= 2.44:
                    return V1FlecheBurst(target_y=-0.06, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=20)
                return Fleche(target=TargetZone.CHEST if obs.opp_tip_y < 0.80 else TargetZone.FLANK, line=match_line, flat_reach=True, stance=Stance.DEEP)
            line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=low_line, flat_reach=True)
            return RawAction(
                footwork=Footwork.IDLE,
                arm=Arm.NEUTRAL,
                line=line,
                wrist_pitch=pitch * 0.4,
                wrist_yaw=yaw * 0.4,
                stance=Stance.DEEP if obs.my_stamina > 0.40 else Stance.STANDARD,
            )

        # 4c. Active feint -> explosive Flèche or low-line / opposition Lunge
        if self._feint_ticks > 0:
            self._feint_ticks -= 1
            if self._feint_ticks == 0 and dist <= 2.65:
                self._cooldown = int(self.rng.integers(14, 21))
                fin_line = low_line if obs.same_handed else match_line
                fin_tgt = TargetZone.FLANK if obs.same_handed else (TargetZone.CHEST if self.rng.random() < 0.60 else TargetZone.FLANK)
                if obs.my_stamina > 0.40 and (dist > 2.28 or self.rng.random() < 0.50):
                    return Fleche(
                        target=fin_tgt, line=fin_line, flat_reach=True, stance=Stance.DEEP
                    )
                return Lunge(
                    target=fin_tgt,
                    depth=0.76,
                    line=fin_line,
                    stance=Stance.DEEP,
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

        # 5. Punish opponent recovery with explosive low-line Flèche!
        if obs.opp_recovering and 1.80 <= dist <= 2.95 and self._cooldown == 0 and obs.my_stamina > 0.30:
            self._cooldown = int(self.rng.integers(12, 18))
            if dist >= 2.44:
                return V1FlecheBurst(target_y=-0.08, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=20)
            return Fleche(target=TargetZone.FLANK, line=match_line, flat_reach=True, stance=Stance.DEEP)

        # 6. Cannone's mixed spatial-disruption triggers (1.92 - 2.62 m)
        if 1.92 <= dist <= 2.62 and self._cooldown == 0:
            # Opportunistic punish if opponent extends into our pocket
            if obs.opp_arm_ext > 0.46 and dist <= 2.38:
                self._cooldown = int(self.rng.integers(11, 16))
                if hand_x >= 0.50:
                    return Lunge(
                        target=TargetZone.FRONT_ARM,
                        depth=0.68,
                        line=match_line,
                        stance=Stance.DEEP,
                        flat_reach=True,
                        pre_extend_ticks=0,
                    )
                if dist <= 2.20 and obs.opp_arm_ext > 0.58 and self.rng.random() < 0.45:
                    return V1AngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=24)
                return Lunge(
                    target=TargetZone.FLANK,
                    depth=0.76,
                    line=low_line,
                    stance=Stance.DUCK if obs.my_stamina > 0.42 else Stance.DEEP,
                    flat_reach=True,
                    pre_extend_ticks=1,
                )

            if self._plan == "broken_time_fleche" and 2.30 <= dist <= 2.66 and obs.my_stamina > 0.42 and self.rng.random() < 0.24:
                self._freeze_ticks = int(self.rng.integers(2, 5))
                line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=low_line, flat_reach=True)
                return RawAction(
                    footwork=Footwork.IDLE,
                    arm=Arm.NEUTRAL,
                    line=line,
                    wrist_pitch=pitch * 0.4,
                    wrist_yaw=yaw * 0.4,
                    stance=Stance.DEEP,
                )

            if self._plan == "duck_invitation" and 2.22 <= dist <= 2.48 and obs.my_stamina > 0.44 and self.rng.random() < 0.22:
                self._duck_invite_ticks = int(self.rng.integers(4, 7))
                line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FLANK, line=low_line, flat_reach=True)
                return RawAction(
                    footwork=Footwork.IDLE,
                    arm=Arm.NEUTRAL,
                    line=line,
                    wrist_pitch=pitch * 0.5,
                    wrist_yaw=yaw * 0.5,
                    stance=Stance.DUCK,
                )

            if self._plan == "whip_flick" and dist <= 2.22 and obs.opp_arm_ext > 0.48 and self.rng.random() < 0.36:
                self._cooldown = int(self.rng.integers(12, 17))
                return V1AngledFlick(target_y=0.05, target_z=0.0, whip_angle=0.5, duration_ticks=24)

            if dist <= 2.38 and self.rng.random() < 0.26:
                if self._plan == "feint_fleche" and self.rng.random() < 0.40:
                    self._cooldown = int(self.rng.integers(13, 18))
                    return V1FeintDisengage(feint_line_bias=1.0 if obs.same_handed else -1.0, target_y=-0.10, target_z=0.0, duration_ticks=24)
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

        # 7. Arm-protected disguised spacing in Deep stance: Octave outside 2.36 m, Quarte/Sixte inside
        bounce = 0.14 if ((self.tick // 18) % 2 == 0) else -0.10
        base_dist = 2.20 if obs.my_stamina > 0.40 else 2.42
        target_dist = base_dist + bounce
        fw = Footwork.IDLE
        if dist > target_dist + 0.09:
            fw = self.safe_footwork(Footwork.ADVANCE, obs)
        elif dist < target_dist - 0.10:
            fw = self.safe_footwork(Footwork.RETREAT, obs)

        idle_line = low_line if dist > 2.36 else (high_line if self._plan == "broken_time_fleche" else GuardLine.QUARTE)
        line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=idle_line, flat_reach=True)
        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=line,
            wrist_pitch=pitch * 0.4,
            wrist_yaw=yaw * 0.5,
            stance=Stance.DEEP if (dist < 2.28 and obs.my_stamina > 0.46) else Stance.STANDARD,
        )
