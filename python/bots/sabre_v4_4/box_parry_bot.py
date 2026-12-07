"""BoxParryBot (Sabre v2) — Sandro Bazadze archetype (Physical 4m-Box Presence & Heavy Parries).

High blade torque (`14/16`) + extra-firm blade.
Mixes Bazadze's physical 4-meter box braking actions, stand-your-ground heavy `ParryRiposte`
(`retreat_on_parry=False`), adaptive `PointInLine` disruption, torque-powered `BeatAttack`,
and indirect flank/arm counter-cuts around the guard.
"""

from __future__ import annotations

from fencing_sdk.skills.neural_v1_adv import *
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


class BoxParryBot(FencerAgent):
    """Archetype 11 (Sabre): Sandro Bazadze — 4-Meter Box Parry-Riposter (Emerald Green shoes)."""

    name = "BoxParryBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.SABRE,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.EXTRA_FIRM,
                rest_arc_cm=0.0,
                initial_stance=Stance.STANDARD,
                stats=FencerStats.from_60pt(14, 8, 7, 11, 11, 9),
                shoe_color=(0.20, 0.78, 0.46),
            )
        )
        self._cooldown: int = 0
        self._plan: str = "box_brake"
        self._plan_timer: int = 0
        self._pil_allowed: bool = True

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if self._pil_allowed and r < 0.62:
            self._plan = "pil_disrupt"
        elif r < 0.80:
            self._plan = "box_brake"
        elif r < 0.90:
            self._plan = "indirect_flank"
        else:
            self._plan = "beat_cut"
        self._plan_timer = int(self.rng.integers(22, 44))

    def on_reset(self, seed: int, side: int) -> None:
        self._cooldown = 0
        self._pil_allowed = True
        self._pick_plan()

    def on_touch_reset(self, obs: ObservationView) -> None:
        self._cooldown = 0
        if self.consec_losses >= 2:
            self._pil_allowed = False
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
        if self.runner.is_busy and self.runner.active_name in ("SabreCut", "V1AdvBoxLaunch") and not obs.opp_has_row:
            return None

        # 1b. Bazadze commanding 4m-box launch via V1AdvBoxLaunch
        if dist >= 3.72 and self._plan != "pil_disrupt" and not obs.opp_has_row and obs.my_stamina > 0.65 and not self.runner.is_busy:
            return V1AdvBoxLaunch(launch_intensity=0.90, initial_line_bias=0.0, duration_ticks=12)

        # 2. Punish opponent recovery immediately!
        if obs.opp_recovering and dist <= 2.58 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(9, 13))
            return V1AdvEdgeCutArc(cut_zone_idx=0.0 if self.rng.random() < 0.60 else 1.0, approach_angle=0.0, duration_ticks=18)

        # 3. Opponent holds Point-in-Line: march in and BeatAttack with 14/16 torque!
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE:
            if not self.runner.is_busy:
                if dist <= 2.38:
                    self._cooldown = 12
                    return V1AdvBladeBeat(beat_side=-1.0, intensity=0.90, duration_ticks=24)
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

        # 4. Opponent has Right-of-Way: 4m box iron-wall ParryRiposte (wait out compound feints & snap riposte!)
        if obs.opp_has_row or (obs.opp_lunging and not obs.have_row):
            if dist < 2.42:
                if not self.runner.is_busy or self.runner.active_name not in ("V1AdvActiveParry", "V1AdvExtendedCounterParry", "V1AdvLowInvitationParry", "V1AdvLowLineSweepParry"):
                    self._cooldown = 6
                    if obs.opp_tip_y < 1.05:
                        return V1AdvLowLineSweepParry(sweep_line=-1.0, riposte_urgency=0.95, duration_ticks=16)
                    if dist > 2.08 and obs.opp_arm_ext < 0.55:
                        return V1AdvLowInvitationParry(invite_depth=0.70, riposte_urgency=0.95, duration_ticks=16)
                    if dist < 2.05:
                        return V1AdvExtendedCounterParry(counter_side=-1.0, riposte_urgency=0.95, duration_ticks=16)
                    return V1AdvActiveParry(parry_side=-1.0, height_bias=0.2, riposte_urgency=0.95, duration_ticks=16)
            elif self._plan == "pil_disrupt" and dist <= 2.90:
                if not self.runner.is_busy or self.runner.active_name != "V1AdvPointInLine":
                    return V1AdvPointInLine(threat_intensity=0.85, target_y_bias=0.05, duration_ticks=28)
            else:
                arm = Arm.EXTEND if self._plan == "pil_disrupt" else Arm.NEUTRAL
                return RawAction(
                    footwork=Footwork.IDLE,
                    arm=arm,
                    line=GuardLine.QUARTE,
                    wrist_pitch=0.05 if arm == Arm.EXTEND else 0.30,
                    wrist_yaw=0.0 if arm == Arm.EXTEND else -0.05,
                    stance=Stance.DEEP if obs.my_stamina > 0.42 else Stance.STANDARD,
                )
            return None

        if self.runner.is_busy:
            return None

        # 4b. Box stamina economy (skip on La Belle / match point; recover earlier when protecting a lead!)
        stam_thresh = 0.44 if obs.score_diff >= 3 else 0.36
        if obs.my_stamina < stam_thresh and dist > 2.52 and not obs.opp_has_row and not obs.is_la_belle and obs.opp_touches_to_win > 1:
            return StaminaRecover(resume_stamina=0.56, safe_dist_m=2.65, danger_dist_m=2.34, stance=Stance.HIGH, line=GuardLine.QUARTE, max_ticks=24)

        # 4c. La Belle / trailing late: decisive high-torque BeatAttack or direct mask cut!
        if (obs.is_la_belle or (obs.is_trailing and obs.opp_touches_to_win <= 3)) and dist <= 2.36 and self._cooldown == 0 and not obs.opp_has_row:
            self._cooldown = 9
            if obs.blade_gap_m < 0.36:
                return V1AdvBladeBeat(beat_side=-1.0, intensity=0.92, duration_ticks=18)
            return V1AdvEdgeCutArc(cut_zone_idx=0.0, approach_angle=0.0, duration_ticks=18)

        # 4c. Crush fatigued opponent's sluggish guard with heavy neural BladeBeat!
        if self.tempo.opp_is_fatigued and dist <= 2.36 and self._cooldown == 0 and obs.my_stamina > 0.36:
            self._cooldown = int(self.rng.integers(10, 14))
            if obs.blade_gap_m < 0.36:
                return V1AdvBladeBeat(beat_side=-1.0, intensity=0.92, duration_ticks=18)
            return V1AdvEdgeCutArc(cut_zone_idx=0.0, approach_angle=0.0, duration_ticks=18)

        # 5. Bazadze's mixed 4m-box offense: RoW finish, heavy BladeBeat, or direct/indirect cut!
        if ((obs.have_row and dist <= 2.40) or dist <= 2.34) and self._cooldown == 0:
            if self._plan == "beat_cut" and obs.blade_gap_m < 0.34:
                self._cooldown = int(self.rng.integers(11, 15))
                return V1AdvBladeBeat(beat_side=-1.0, intensity=0.92, duration_ticks=18)
            if self._plan == "indirect_flank" and (obs.have_row or dist <= 2.24):
                self._cooldown = int(self.rng.integers(10, 14))
                return V1AdvSabreWhipOver(over_parry_target=0.5, whip_timing=0.0, duration_ticks=18)
            self._cooldown = int(self.rng.integers(10, 14))
            if obs.opp_tip_y > 1.35 and self.rng.random() < 0.40:
                return V1AdvSabreCenterlineThrust(thrust_height=0.05, commitment=0.90, duration_ticks=16)
            return V1AdvEdgeCutArc(cut_zone_idx=0.0 if self.rng.random() < 0.65 else 1.0, approach_angle=0.0, duration_ticks=18)

        # 6. Physical 4m-box presence (mixing Point-in-Line threat with high-cocked box march)
        fw = self.safe_footwork(Footwork.ADVANCE if dist > 2.14 else Footwork.IDLE, obs)
        arm = Arm.EXTEND if (self._plan == "pil_disrupt" and dist > 2.28) else Arm.NEUTRAL
        return RawAction(
            footwork=fw,
            arm=arm,
            line=GuardLine.QUARTE,
            wrist_pitch=0.05 if arm == Arm.EXTEND else 0.30,
            wrist_yaw=0.0 if arm == Arm.EXTEND else -0.05,
            stance=Stance.DEEP if (dist < 2.45 and obs.my_stamina > 0.45) else Stance.STANDARD,
        )
