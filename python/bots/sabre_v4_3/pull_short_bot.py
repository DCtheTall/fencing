"""PullShortBot (Sabre v2) — Áron Szilágyi archetype (Economy of Motion & Pull-Short Counter-Cutter).

Blistering agility (`15/16`) + speed (`13/16`) + firm blade.
Mixes Szilágyi's sharp braking / tempo checks mid-strip to make long attacks fall short
by inches, sudden middle-strip speed shifts (bursting forward or checking short to draw
premature extensions), crisp dynamic ParryRipostes, and instant counter-time cuts on recovery.
"""

from __future__ import annotations

from fencing_sdk.skills.neural_v1 import *
from fencing_sdk import (
    AimSolver,
    Arm,
    BeatAttack,
    BladeFirmness,
    CheckStep,
    FencerAgent,
    FencerStats,
    Footwork,
    GuardLine,
    Loadout,
    ObservationView,
    ParryRiposte,
    RawAction,
    RowReason,
    SabreCut,
    Skill,
    StaminaRecover,
    Stance,
    TargetZone,
    Weapon,
)


class PullShortBot(FencerAgent):
    """Archetype 10 (Sabre): Áron Szilágyi — Pull-Short Counter-Cutter (Crimson Red shoes)."""

    name = "PullShortBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.SABRE,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.FIRM,
                rest_arc_cm=0.0,
                initial_stance=Stance.STANDARD,
                stats=FencerStats.from_60pt(10, 7, 12, 13, 10, 8),
                shoe_color=(0.90, 0.24, 0.28),
            )
        )
        self._cooldown: int = 0
        self._plan: str = "pull_short_trap"
        self._plan_timer: int = 0

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if r < 0.36:
            self._plan = "pull_short_trap"
        elif r < 0.64:
            self._plan = "middle_burst"
        elif r < 0.84:
            self._plan = "check_brake"
        else:
            self._plan = "counter_time_flank"
        self._plan_timer = int(self.rng.integers(20, 42))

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

        # 1. Never abort our own SabreCut mid-swing when we have RoW
        if self.runner.is_busy and self.runner.active_name in ("SabreCut", "V1BoxLaunch") and not obs.opp_has_row:
            return None

        # 1b. Szilágyi middle-strip burst launch via V1BoxLaunch
        if dist >= 3.72 and self._plan == "middle_burst" and not obs.opp_has_row and obs.my_stamina > 0.65 and not self.runner.is_busy:
            return V1BoxLaunch(launch_intensity=0.88, initial_line_bias=0.0, duration_ticks=12)

        # 2. Signature Szilágyi pull-short payoff: instant counter-cut on opponent recovery!
        if obs.opp_recovering and dist <= 2.68 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(9, 13))
            roll = self.rng.random()
            zone = TargetZone.MASK if roll < 0.50 else (TargetZone.CHEST if roll < 0.82 else TargetZone.FLANK)
            return SabreCut(zone=zone, lunge=(dist > 1.65), stance=Stance.DEEP)

        # 3. Opponent holds Point-in-Line: advance and BeatAttack!
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE:
            if not self.runner.is_busy:
                if dist <= 2.38:
                    self._cooldown = 12
                    return V1BladeBeat(beat_side=-1.0, intensity=0.90, duration_ticks=24)
                line, pitch, yaw = AimSolver.aim_at_point(obs, obs.opp_foible, line=GuardLine.QUARTE)
                return RawAction(
                    footwork=self.safe_footwork(Footwork.ADVANCE, obs),
                    arm=Arm.NEUTRAL,
                    line=line,
                    wrist_pitch=pitch * 0.5,
                    wrist_yaw=yaw * 0.6,
                    stance=Stance.DEEP if obs.my_stamina > 0.42 else Stance.STANDARD,
                )
            return None

        # 4. Opponent has Right-of-Way: pull short with 15/13 agility/speed when lunging > 1.96 m, else ParryRiposte!
        if obs.opp_has_row or (obs.opp_lunging and not obs.have_row):
            if obs.opp_lunging and dist > 2.04 and obs.rear_wall_margin_m > 1.50:
                if not self.runner.is_busy or self.runner.active_name != "V1PullShort":
                    return V1PullShort(counter_y=0.0, counter_z=0.0, safety_margin_m=0.20, duration_ticks=16)
                return None
            if dist < 2.38:
                if not self.runner.is_busy or self.runner.active_name not in ("V1ActiveParry", "V1ExtendedCounterParry"):
                    self._cooldown = 6
                    if dist < 1.88:
                        return V1ExtendedCounterParry(counter_side=-1.0, riposte_urgency=0.95, duration_ticks=16)
                    return V1ActiveParry(parry_side=-1.0, height_bias=0.2, riposte_urgency=0.95, duration_ticks=16)
            else:
                return RawAction(
                    footwork=Footwork.IDLE,
                    arm=Arm.NEUTRAL,
                    line=GuardLine.QUARTE,
                    wrist_pitch=0.30,
                    wrist_yaw=-0.05,
                    stance=Stance.DEEP if obs.my_stamina > 0.42 else Stance.STANDARD,
                )
            return None

        if self.runner.is_busy:
            return None

        # 4b. Stamina conservation in High stance (skip on La Belle / match point!)
        stam_thresh = 0.42 if obs.score_diff >= 3 else 0.36
        if obs.my_stamina < stam_thresh and dist > 2.52 and not obs.opp_has_row and not obs.is_la_belle and obs.opp_touches_to_win > 1:
            return StaminaRecover(resume_stamina=0.55, safe_dist_m=2.65, danger_dist_m=2.34, stance=Stance.HIGH, line=GuardLine.QUARTE, max_ticks=24)

        # 4c. Score-aware La Belle / trailing late: zero hesitation, full-commitment burst or fatigue punish!
        if (obs.is_la_belle or (obs.is_trailing and obs.opp_touches_to_win <= 3)) and dist <= 2.38 and self._cooldown == 0 and not obs.opp_has_row:
            self._cooldown = 9
            return SabreCut(zone=TargetZone.MASK if self.rng.random() < 0.60 else TargetZone.FLANK, lunge=(dist > 1.65), feint_high=(dist <= 2.22), stance=Stance.DEEP)

        # 4c. Late-bout fatigue punish: step-cut without lunge when legs are low!
        if self.tempo.opp_is_fatigued and dist <= 2.38 and self._cooldown == 0 and obs.my_stamina > 0.36:
            self._cooldown = int(self.rng.integers(9, 13))
            use_lunge = dist > (1.92 if obs.my_stamina < 0.50 else 1.65)
            return SabreCut(zone=TargetZone.MASK if self.rng.random() < 0.55 else TargetZone.FLANK, lunge=use_lunge, feint_high=(dist <= 2.22), stance=Stance.STANDARD if obs.my_stamina < 0.48 else Stance.DEEP)

        # 5. Szilágyi's mixed neutral: RoW finish, sudden middle-strip burst, or counter-cut!
        if self._cooldown == 0:
            if obs.have_row and dist <= 2.42:
                self._cooldown = int(self.rng.integers(10, 14))
                if dist <= 2.26 and obs.opp_tip_y > 1.35 and self.rng.random() < 0.45:
                    return V1SabreCenterlineThrust(thrust_height=0.02, commitment=0.92, duration_ticks=16)
                if dist <= 2.26 and (obs.opp_tip_y > 1.35 or self.rng.random() < 0.25):
                    return V1SabreWhipOver(over_parry_target=0.5, whip_timing=0.0, duration_ticks=18)
                return V1EdgeCutArc(cut_zone_idx=0.0 if self.rng.random() < 0.62 else 1.0, approach_angle=0.0, duration_ticks=18)

            if self._plan == "middle_burst" and dist <= 2.38:
                self._cooldown = int(self.rng.integers(10, 14))
                if obs.opp_arm_ext < 0.35 and self.rng.random() < 0.45:
                    return V1AttackInPrep(snap_urgency=0.95, target_y=0.05, duration_ticks=20)
                return SabreCut(
                    zone=TargetZone.MASK if (not obs.same_handed or self.rng.random() < 0.65) else TargetZone.CHEST,
                    lunge=(dist > 1.65),
                    stance=Stance.DEEP,
                )

            if self._plan == "check_brake" and 2.24 <= dist <= 2.52 and self.rng.random() < 0.22:
                self._cooldown = int(self.rng.integers(7, 10))
                return CheckStep(forward_first=False, stance=Stance.DEEP)

            if dist <= 2.30:
                self._cooldown = int(self.rng.integers(10, 14))
                if (self._plan == "counter_time_flank" or (obs.opp_tip_y > 1.35 and self.rng.random() < 0.35)) and dist <= 2.26:
                    return V1SabreWhipOver(over_parry_target=0.5, whip_timing=0.0, duration_ticks=22)
                return V1EdgeCutArc(cut_zone_idx=0.0 if self.rng.random() < 0.65 else 1.0, approach_angle=0.0, duration_ticks=22)

        # 6. Dynamic middle-strip bait spacing (~2.30 m on trap, ~2.12 m on burst)
        target_hi = 2.26 if self._plan == "middle_burst" else 2.44
        target_lo = 2.04 if self._plan == "middle_burst" else 2.20
        fw = Footwork.IDLE
        if dist > target_hi:
            fw = self.safe_footwork(Footwork.ADVANCE, obs)
        elif dist < target_lo:
            fw = self.safe_footwork(Footwork.RETREAT, obs)

        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=GuardLine.QUARTE,
            wrist_pitch=0.30,
            wrist_yaw=-0.05,
            stance=Stance.DEEP if (dist < 2.45 and obs.my_stamina > 0.44) else Stance.STANDARD,
        )
