"""PriseDeFerBot (Épée v2) — Yannick Borel archetype (Suffocating Pressure & Prise-de-Fer).

Maximum blade torque (`16/16`) + extra-firm blade in Deep stance. Traps opponents in a
"phone booth" of forward pressure, mixing single-tempo explosive Flèches, forte-on-foible
BindTransports (`Sixte -> Octave` / `Quarte -> Septime`), heavy BeatAttacks, and sudden
changes of engagement into Deep opposition lunges.
"""

from __future__ import annotations

from fencing_sdk.skills.neural_v1_adv import *
from fencing_sdk import (
    AimSolver,
    Arm,
    BeatAttack,
    BindTransport,
    BladeFirmness,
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
    Skill,
    StaminaRecover,
    Stance,
    TargetZone,
    Weapon,
)


class PriseDeFerBot(FencerAgent):
    """Archetype 6 (Épée): Yannick Borel — Prise-de-Fer Grinder (Crimson Red shoes)."""

    name = "PriseDeFerBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.EPEE,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.EXTRA_FIRM,
                rest_arc_cm=0.0,
                initial_stance=Stance.DEEP,
                stats=FencerStats.from_60pt(16, 5, 10, 8, 11, 10),
                shoe_color=(0.90, 0.24, 0.28),
            )
        )
        self._cooldown: int = 0
        self._press_ticks: int = 0
        self._plan: str = "phone_booth_bind"
        self._plan_timer: int = 0

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if r < 0.34:
            self._plan = "phone_booth_bind"
        elif r < 0.60:
            self._plan = "single_tempo_fleche"
        elif r < 0.82:
            self._plan = "beat_opposition"
        else:
            self._plan = "change_engagement"
        self._plan_timer = int(self.rng.integers(22, 43))

    def on_reset(self, seed: int, side: int) -> None:
        self._cooldown = 0
        self._press_ticks = 0
        self._pick_plan()

    def on_touch_reset(self, obs: ObservationView) -> None:
        self._cooldown = 0
        self._press_ticks = 0
        self._pick_plan()

    def choose_pre_action_stance(self, obs: ObservationView) -> Stance:
        return Stance.STANDARD if obs.my_stamina < 0.60 else Stance.DEEP

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        if self._cooldown > 0:
            self._cooldown -= 1
        if self._plan_timer > 0:
            self._plan_timer -= 1
        else:
            self._pick_plan()

        dist = obs.distance_m
        hand_x = float(obs.opp_hand_pos[0])
        primary_line = GuardLine.SIXTE if obs.same_handed else GuardLine.QUARTE
        alt_high = GuardLine.QUARTE if primary_line == GuardLine.SIXTE else GuardLine.SIXTE
        transport_line = GuardLine.OCTAVE if obs.same_handed else GuardLine.SEPTIME
        match_line = AimSolver.counter_opposition_line(obs)

        # 1. Close-quarters infighting: decisive flank remise or step back to hitting distance (never stalemate)
        if dist < 1.46:
            line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FLANK, line=transport_line, flat_reach=True)
            pinned = obs.rear_wall_margin_m < 1.15
            return RawAction(
                footwork=self.safe_footwork(Footwork.ADVANCE if pinned else Footwork.RETREAT, obs),
                arm=Arm.EXTEND if (pinned or dist >= 1.30) else Arm.RETRACT,
                line=line,
                wrist_pitch=pitch,
                wrist_yaw=yaw,
                stance=Stance.DEEP,
            )

        # 2. Never abort mid-lunge/flèche
        if self.runner.is_busy and obs.my_footwork_code in (4, 5, 7):
            return None

        # 3. Max-torque defense: when trailing, use tight ParryRiposte to lock out double touches!
        need_single = obs.is_trailing and (obs.opp_touches_to_win <= 5 or obs.score_diff <= -2)
        if (
            obs.opp_lunging
            or (obs.opp_arm_ext > 0.54 and obs.closing_speed_mps > 0.25)
            or (obs.opp_tip_y < 0.78 and obs.opp_arm_ext > 0.36 and dist < 2.60)
        ) and dist < 2.64:
            if dist < 2.38 and (obs.opp_tip_y < 0.72 or (need_single and not obs.is_la_belle) or obs.opp_lunging):
                if obs.opp_tip_y < 0.72:
                    if not self.runner.is_busy or self.runner.active_name != "V1AdvLowLineSweepParry":
                        return V1AdvLowLineSweepParry(sweep_line=1.0 if match_line == GuardLine.SIXTE else -1.0, riposte_urgency=0.92, duration_ticks=16)
                    return None
                if not self.runner.is_busy or self.runner.active_name != "V1AdvOppositionCounterShield":
                    return V1AdvOppositionCounterShield(
                        shield_side=1.0 if match_line == GuardLine.SIXTE else -1.0,
                        counter_y=-0.04,
                        duration_ticks=18,
                    )
                return None
            if obs.opp_tip_y < 0.78:
                # Punish downward foot dive straight into exposed high chest/wrist!
                target = TargetZone.CHEST if dist < 2.25 else TargetZone.FRONT_ARM
            else:
                target = TargetZone.FRONT_ARM if hand_x >= 0.56 else TargetZone.CHEST
            line, pitch, yaw = AimSolver.aim_at_zone(obs, target, line=match_line, lead_ticks=2.5, flat_reach=True)
            fw = self.safe_footwork(Footwork.RETREAT if dist < 2.38 else Footwork.IDLE, obs)
            return RawAction(
                footwork=fw,
                arm=Arm.EXTEND,
                line=line,
                wrist_pitch=pitch,
                wrist_yaw=yaw,
                stance=Stance.DUCK if (obs.my_stamina > 0.42 and dist < 2.16 and obs.opp_tip_y >= 0.78) else Stance.DEEP,
            )

        if self.runner.is_busy:
            return None

        # 3b. Bout-scale stamina pacing (skip recovery on La Belle / match point!)
        if obs.my_stamina < 0.42 and dist > 2.26 and not obs.opp_lunging and not obs.is_la_belle and obs.opp_touches_to_win > 1:
            return StaminaRecover(resume_stamina=0.58, safe_dist_m=2.48, danger_dist_m=2.10, stance=Stance.HIGH, line=primary_line, max_ticks=30)

        # 3c. Period-3 Prise-de-Fer domination: seize fatigued opponent's heavy blade with neural bind/beat!
        if self.tempo.opp_is_fatigued and dist <= 2.40 and self._cooldown == 0 and obs.my_stamina > 0.38:
            self._cooldown = int(self.rng.integers(12, 17))
            if obs.blade_gap_m < 0.30:
                return V1AdvPriseDeFer(transport_mode=1.0, side_bias=1.0 if obs.same_handed else -1.0, duration_ticks=32)
            return V1AdvBladeBeat(beat_side=1.0 if obs.same_handed else -1.0, intensity=0.90, duration_ticks=24)

        # 4. Active engagement press -> Neural Prise-de-Fer / Opposition Bind or Deep opposition lunge!
        if self._press_ticks > 0:
            self._press_ticks -= 1
            if self._press_ticks == 0 and dist <= 2.55:
                self._cooldown = int(self.rng.integers(13, 20))
                if obs.blade_gap_m < 0.28:
                    r_b = self.rng.random()
                    if r_b < 0.35:
                        return V1AdvCouleGlide(glide_side=1.0 if obs.same_handed else -1.0, drive_bias=0.88, duration_ticks=20)
                    if r_b < 0.70:
                        return V1AdvOppositionBind(bind_line=1.0 if obs.same_handed else -1.0, drive_pressure=0.90, duration_ticks=22)
                    return V1AdvPriseDeFer(transport_mode=1.0, side_bias=1.0 if obs.same_handed else -1.0, duration_ticks=24)
                if self._plan == "change_engagement":
                    return V1AdvDerobementEvade(anchor_y=0.0, anchor_z=0.0, evasion_radius_m=0.18, duration_ticks=24)
                return V1AdvPrecisionThrust(target_y=-0.10, target_z=0.0, commitment=0.90, duration_ticks=22)
            press_line = alt_high if self._plan == "change_engagement" else match_line
            line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=press_line, flat_reach=True)
            return RawAction(
                footwork=self.safe_footwork(Footwork.ADVANCE if dist > 2.04 else Footwork.IDLE, obs),
                arm=Arm.EXTEND,
                line=line,
                wrist_pitch=pitch,
                wrist_yaw=yaw,
                stance=Stance.DEEP,
            )

        # 5. Punish opponent recovery with Deep transported opposition lunge or Flèche
        if obs.opp_recovering and 1.65 <= dist <= 2.68 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(11, 17))
            if dist > 2.28 and obs.my_stamina > 0.38 and self.rng.random() < 0.50:
                return V1AdvFlecheBurst(target_y=-0.04, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=20, footwork_only=False)
            return Lunge(
                target=TargetZone.FLANK,
                depth=0.78,
                line=transport_line,
                stance=Stance.DEEP,
                flat_reach=True,
                pre_extend_ticks=1,
            )

        # 6. Borel's mixed offensive triggers inside phone-booth range (1.88 - 2.52 m)
        if 1.88 <= dist <= 2.52 and self._cooldown == 0:
            # Single-tempo explosive Flèche from tight phone-booth range when opponent relaxes arm
            if (
                self._plan == "single_tempo_fleche"
                and 1.98 <= dist <= 2.34
                and obs.opp_arm_ext < 0.40
                and obs.my_stamina > 0.42
                and self.rng.random() < 0.22
            ):
                self._cooldown = int(self.rng.integers(14, 20))
                tgt = TargetZone.FLANK if self.rng.random() < 0.60 else TargetZone.CHEST
                ln = transport_line if tgt == TargetZone.FLANK else primary_line
                return V1AdvFlecheBurst(target_y=-0.04, target_z=0.0, pass_side=1.0 if obs.same_handed else -1.0, duration_ticks=20, footwork_only=False)

            # Heavy 16/16 torque neural BladeBeat when blades are close
            if (
                self._plan == "beat_opposition"
                and dist <= 2.36
                and obs.blade_gap_m < 0.34
                and self.rng.random() < 0.32
            ):
                self._cooldown = int(self.rng.integers(13, 19))
                return V1AdvBladeBeat(beat_side=1.0 if obs.same_handed else -1.0, intensity=0.92, duration_ticks=18)

            # Immediate neural PriseDeFer / CouleGlide if opponent extends into our blade
            if obs.opp_arm_ext > 0.48 and dist <= 2.38:
                self._cooldown = int(self.rng.integers(14, 20))
                if obs.blade_gap_m < 0.32:
                    if self.rng.random() < 0.55:
                        return V1AdvPriseDeFer(transport_mode=1.0, side_bias=1.0 if obs.same_handed else -1.0, duration_ticks=22)
                    return V1AdvCouleGlide(glide_side=1.0 if obs.same_handed else -1.0, drive_bias=0.90, duration_ticks=20)
                return Lunge(
                    target=TargetZone.CHEST if self.rng.random() < 0.4 else TargetZone.FLANK,
                    depth=0.82,
                    line=primary_line if self.rng.random() < 0.4 else transport_line,
                    stance=Stance.DEEP,
                    flat_reach=True,
                    pre_extend_ticks=1,
                )

            # Committed tight engagement press (phone_booth_bind or change_engagement)
            if dist <= 2.34 and self.rng.random() < 0.22:
                self._press_ticks = int(self.rng.integers(3, 6))
                line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=match_line, flat_reach=True)
                return RawAction(
                    footwork=self.safe_footwork(Footwork.ADVANCE, obs),
                    arm=Arm.EXTEND,
                    line=line,
                    wrist_pitch=pitch,
                    wrist_yaw=yaw,
                    stance=Stance.DEEP,
                )

        # 7. Suffocating forward pressure ("phone booth"): tighter target measure than other épée bots
        base_dist = 2.02 if self._plan == "phone_booth_bind" else 2.14
        bounce = 0.08 if ((self.tick // 22) % 2 == 0) else -0.08
        target_dist = base_dist + bounce
        fw = Footwork.IDLE
        if dist > target_dist + 0.08:
            fw = self.safe_footwork(Footwork.ADVANCE, obs)
        elif dist < target_dist - 0.11:
            fw = self.safe_footwork(Footwork.RETREAT, obs)

        idle_line = primary_line if self._plan in ("phone_booth_bind", "beat_opposition") else alt_high
        line, pitch, yaw = AimSolver.aim_at_zone(obs, TargetZone.FRONT_ARM, line=idle_line, flat_reach=True)
        stance = Stance.DEEP if obs.my_stamina > 0.38 else Stance.STANDARD
        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=line,
            wrist_pitch=pitch * 0.4,
            wrist_yaw=yaw * 0.5,
            stance=stance,
        )
