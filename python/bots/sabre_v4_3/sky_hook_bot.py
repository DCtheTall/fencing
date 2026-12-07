"""SkyHookBot (Sabre v2) — Eli Dershwitz archetype (Relentless Work Rate & Whip-Over Sky-Hooks).

Maximum wrist whip (`16/16`) + flexible blade.
Mixes Dershwitz's crisp high-line `Quarte`/`Prime` preparations with explosive overhead
sky-hook mask cuts, sweeping whip-over flank cuts (`feint_high=True`) around the guard,
fast direct chest cuts, high-prep tempo checks, and dynamic `ParryRiposte`.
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


class SkyHookBot(FencerAgent):
    """Archetype 12 (Sabre): Eli Dershwitz — Sky-Hook & Whip-Over Specialist (Amber Gold shoes)."""

    name = "SkyHookBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.SABRE,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.FLEXIBLE,
                rest_arc_cm=0.0,
                initial_stance=Stance.STANDARD,
                stats=FencerStats.from_60pt(8, 14, 10, 10, 10, 8),
                shoe_color=(0.94, 0.68, 0.18),
            )
        )
        self._cooldown: int = 0
        self._plan: str = "sky_hook_mask"
        self._plan_timer: int = 0

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if r < 0.54:
            self._plan = "sky_hook_mask"
        elif r < 0.78:
            self._plan = "whip_over_flank"
        elif r < 0.90:
            self._plan = "direct_chest"
        else:
            self._plan = "high_prep_check"
        self._plan_timer = int(self.rng.integers(20, 40))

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

        # 1b. Dershwitz relentless 4m-box launch via V1BoxLaunch
        if dist >= 3.55 and not obs.opp_has_row and obs.my_stamina > 0.45 and not self.runner.is_busy:
            return V1BoxLaunch(launch_intensity=0.90, initial_line_bias=0.0, duration_ticks=20)
        if 2.65 <= dist < 3.45 and obs.have_row and obs.my_stamina > 0.45 and not self.runner.is_busy and self._plan != "high_prep_check":
            return V1SabreShieldedMarch(march_tempo=0.88, shield_side=1.0 if obs.same_handed else -1.0, duration_ticks=14)

        # 2. Punish opponent recovery with explosive Sky-Hook head/flank cut!
        if obs.opp_recovering and dist <= 2.50 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(10, 14))
            zone = TargetZone.MASK if self.rng.random() < 0.65 else TargetZone.FLANK
            return SabreCut(zone=zone, lunge=(dist > 1.70), stance=Stance.DEEP)

        # 3. Opponent holds Point-in-Line: advance and BeatAttack!
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE:
            if not self.runner.is_busy:
                if dist <= 2.35:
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

        # 4. Opponent has Right-of-Way: pull short if lunging far, else immediate dynamic ParryRiposte!
        if obs.opp_has_row or (obs.opp_lunging and not obs.have_row):
            if obs.opp_lunging and dist > 2.06 and obs.rear_wall_margin_m > 1.50:
                if not self.runner.is_busy or self.runner.active_name != "V1SkyhookCounter":
                    return V1SkyhookCounter(arm_zone_bias=0.0, evasion_depth=0.85, duration_ticks=24)
                return None
            if dist < 2.38:
                if not self.runner.is_busy or self.runner.active_name not in ("V1ActiveParry", "V1ExtendedCounterParry"):
                    self._cooldown = 7
                    if dist < 2.10 and obs.opp_lunging:
                        return V1ExtendedCounterParry(counter_side=-1.0, riposte_urgency=0.95, duration_ticks=16)
                    return V1ActiveParry(parry_side=-1.0, height_bias=0.2, riposte_urgency=0.95, duration_ticks=16)
            else:
                return RawAction(
                    footwork=self.safe_footwork(Footwork.RETREAT if dist < 2.45 else Footwork.IDLE, obs),
                    arm=Arm.NEUTRAL,
                    line=GuardLine.QUARTE,
                    wrist_pitch=0.28,
                    wrist_yaw=-0.05,
                    stance=Stance.DEEP if obs.my_stamina > 0.42 else Stance.STANDARD,
                )

        if self.runner.is_busy:
            return None

        # 4b. Endurance pacing in High stance (skip on La Belle / match point!)
        stam_thresh = 0.42 if obs.score_diff >= 3 else 0.36
        if obs.my_stamina < stam_thresh and dist > 2.52 and not obs.opp_has_row and not obs.is_la_belle and obs.opp_touches_to_win > 1:
            return StaminaRecover(resume_stamina=0.55, safe_dist_m=2.65, danger_dist_m=2.34, stance=Stance.HIGH, line=GuardLine.QUARTE, max_ticks=24)

        # 4c. La Belle / trailing late: decisive compound whip-over sky-hook!
        if (obs.is_la_belle or (obs.is_trailing and obs.opp_touches_to_win <= 3)) and dist <= 2.30 and self._cooldown == 0 and not obs.opp_has_row:
            self._cooldown = 9
            return SabreCut(zone=TargetZone.FLANK if (obs.opp_tip_y > 1.32 and dist <= 2.24) else TargetZone.MASK, lunge=(dist > 1.66), feint_high=(obs.opp_tip_y > 1.32 and dist <= 2.24), stance=Stance.DEEP)

        # 4c. Punish fatigued defender with energy-efficient compound flank cut (step-cut if legs low!)
        if self.tempo.opp_is_fatigued and dist <= 2.28 and self._cooldown == 0 and obs.my_stamina > 0.36:
            self._cooldown = int(self.rng.integers(9, 13))
            use_lunge = dist > (1.88 if obs.my_stamina < 0.50 else 1.66)
            return SabreCut(zone=TargetZone.FLANK, lunge=use_lunge, feint_high=True, stance=Stance.STANDARD if obs.my_stamina < 0.48 else Stance.DEEP)

        # 5. Dershwitz's relentless compound whip-over & beat striking range (<= 2.32 m)
        strike_dist = 2.34 if obs.have_row else 2.24
        if dist <= strike_dist and self._cooldown == 0:
            if self._plan == "high_prep_check" and dist > 2.06 and not obs.have_row and self.rng.random() < 0.45:
                self._cooldown = int(self.rng.integers(6, 9))
                return CheckStep(forward_first=bool(self.rng.random() < 0.40), stance=Stance.DEEP)
            self._cooldown = int(self.rng.integers(9, 13))
            # Beat-attack to clear a waiting box parry guard when blades are close!
            if obs.blade_gap_m < 0.34 and dist <= 2.28 and self.rng.random() < 0.42:
                return V1FalseBeatBait(bait_side=-1.0, finish_y=0.0, duration_ticks=18)
            # Centerline point thrust under high Quinte guards!
            if obs.opp_tip_y > 1.35 and dist <= 2.26 and self.rng.random() < 0.40:
                return V1SabreCenterlineThrust(thrust_height=0.02, commitment=0.92, duration_ticks=16)
            # Compound feint-high -> whip-over flank cut beats high Quinte parries!
            if (self._plan == "whip_over_flank" or (obs.opp_tip_y > 1.35 and self.rng.random() < 0.55)) and dist <= 2.24:
                return V1SabreWhipOver(over_parry_target=0.5, whip_timing=0.0, duration_ticks=18)
            if self._plan == "direct_chest" and obs.same_handed:
                return V1EdgeCutArc(cut_zone_idx=1.0, approach_angle=0.0, duration_ticks=18)
            return V1EdgeCutArc(cut_zone_idx=0.0, approach_angle=0.0, duration_ticks=18)

        # 6. Relentless high-cocked Quarte pressure (~2.10 m)
        fw = self.safe_footwork(Footwork.ADVANCE if dist > 2.08 else Footwork.IDLE, obs)
        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=GuardLine.QUARTE,
            wrist_pitch=0.32,  # Cocked high for explosive 16/16-whip sky-hook!
            wrist_yaw=-0.05,
            stance=Stance.DEEP if (dist < 2.38 and obs.my_stamina > 0.45) else Stance.STANDARD,
        )
