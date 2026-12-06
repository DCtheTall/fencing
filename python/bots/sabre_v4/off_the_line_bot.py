"""OffTheLineBot (Sabre v2) — Oh Sang-uk archetype (Explosive 4m Box & Patient Probing March).

Maximum movement speed (`16/16`) + flexible blade.
Mixes Oh Sang-uk's immediate off-the-line bursts with a patient, probing slower march
(refusing to over-commit until herding the defender or drawing their pull-short), plus
feint-high flank cuts, deep mask lunges, BeatAttacks vs Point-in-Line, and 16/16 pull-short defense.
"""

from __future__ import annotations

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
    NeuralBoxLaunch,
    NeuralPullShort,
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


class OffTheLineBot(FencerAgent):
    """Archetype 9 (Sabre): Oh Sang-uk — Explosive Off-the-Line & Probing March (Royal Blue shoes)."""

    name = "OffTheLineBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.SABRE,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.FLEXIBLE,
                rest_arc_cm=0.0,
                initial_stance=Stance.STANDARD,
                stats=FencerStats.from_60pt(7, 9, 15, 11, 10, 8),
                shoe_color=(0.22, 0.45, 0.92),
            )
        )
        self._cooldown: int = 0
        self._plan: str = "box_explosion"
        self._plan_timer: int = 0
        self._march_delay: int = 0

    def _pick_plan(self) -> None:
        r = self.rng.random()
        if r < 0.36:
            self._plan = "box_explosion"
        elif r < 0.68:
            self._plan = "patient_march"
        elif r < 0.86:
            self._plan = "feint_high_flank"
        else:
            self._plan = "check_burst"
        self._plan_timer = int(self.rng.integers(20, 42))
        self._march_delay = int(self.rng.integers(3, 10)) if self._plan == "patient_march" else 0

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
        if self.runner.is_busy and self.runner.active_name in ("SabreCut", "NeuralBoxLaunch") and not obs.opp_has_row:
            return None

        # 1b. Oh Sang-uk crisp 4m-box RoW launch via NeuralBoxLaunch (hands off to SabreCut at mid-box)
        if dist >= 3.65 and not obs.opp_has_row and obs.my_stamina > 0.58 and not self.runner.is_busy:
            return NeuralBoxLaunch(launch_intensity=0.95, initial_line_bias=0.0, duration_ticks=16)

        # 2. Punish opponent recovery immediately with explosive SabreCut!
        if obs.opp_recovering and dist <= 2.66 and self._cooldown == 0:
            self._cooldown = int(self.rng.integers(9, 13))
            zone = TargetZone.MASK if self.rng.random() < 0.65 else TargetZone.CHEST
            return SabreCut(zone=zone, lunge=(dist > 1.65), stance=Stance.DEEP)

        # 3. Opponent holds Point-in-Line: beat in Quarte!
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE:
            if not self.runner.is_busy:
                if dist <= 2.38:
                    self._cooldown = 12
                    return BeatAttack(finish_target=TargetZone.MASK, beat_line=GuardLine.QUARTE, lunge=True)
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

        # 4. Opponent has Right-of-Way: pull short with 16/16 speed if lunging far, else dynamic ParryRiposte!
        if obs.opp_has_row or (obs.opp_lunging and not obs.have_row):
            if obs.opp_lunging and dist > 2.06 and obs.rear_wall_margin_m > 1.50:
                if not self.runner.is_busy or self.runner.active_name != "NeuralPullShort":
                    return NeuralPullShort(counter_y=0.0, counter_z=0.0, safety_margin_m=0.22, duration_ticks=20)
                return None
            if dist < 2.38:
                if not self.runner.is_busy or self.runner.active_name != "ParryRiposte":
                    self._cooldown = 6
                    riposte_zone = TargetZone.MASK if self.rng.random() < 0.58 else TargetZone.CHEST
                    return ParryRiposte(
                        parry_line=None,
                        riposte_target=riposte_zone,
                        use_duck=False,
                        max_parry_ticks=12,
                        extend_on_parry=False,
                    )
            else:
                return RawAction(
                    footwork=self.safe_footwork(Footwork.RETREAT if dist < 2.48 else Footwork.IDLE, obs),
                    arm=Arm.NEUTRAL,
                    line=GuardLine.QUARTE,
                    wrist_pitch=0.30,
                    wrist_yaw=-0.05,
                    stance=Stance.DEEP if obs.my_stamina > 0.42 else Stance.STANDARD,
                )
            return None

        if self.runner.is_busy:
            return None

        # 4b. 15-touch box stamina pacing (skip on La Belle / match point!)
        stam_thresh = 0.42 if obs.score_diff >= 3 else 0.36
        if obs.my_stamina < stam_thresh and dist > 2.52 and not obs.opp_has_row and not obs.is_la_belle and obs.opp_touches_to_win > 1:
            return StaminaRecover(resume_stamina=0.55, safe_dist_m=2.65, danger_dist_m=2.34, stance=Stance.HIGH, line=GuardLine.QUARTE, max_ticks=24)

        # 4c. La Belle / trailing late: smooth, zero-hesitation 4m-box commitment!
        if (obs.is_la_belle or (obs.is_trailing and obs.opp_touches_to_win <= 3)) and dist <= 2.38 and self._cooldown == 0 and not obs.opp_has_row:
            self._march_delay = 0
            self._cooldown = 9
            return SabreCut(zone=TargetZone.MASK if (not obs.same_handed or self.rng.random() < 0.55) else TargetZone.FLANK, lunge=(dist > 1.65), feint_high=(dist <= 2.22), stance=Stance.DEEP)

        # 4c. Exploit fatigued defender with explosive compound flank/mask cut (save lunge if low!)
        if self.tempo.opp_is_fatigued and dist <= 2.36 and self._cooldown == 0 and obs.my_stamina > 0.36:
            self._cooldown = int(self.rng.integers(9, 13))
            use_lunge = dist > (1.88 if obs.my_stamina < 0.50 else 1.65)
            return SabreCut(zone=TargetZone.FLANK if dist <= 2.24 else TargetZone.MASK, lunge=use_lunge, feint_high=(dist <= 2.24), stance=Stance.STANDARD if obs.my_stamina < 0.48 else Stance.DEEP)

        # 5. Oh Sang-uk's mixed cutting triggers: explosive 4m burst, compound feint-flank, or patient march!
        strike_dist = 2.42 if obs.have_row else 2.32
        if dist <= strike_dist and self._cooldown == 0:
            if self._plan == "patient_march" and dist > 2.10 and self._march_delay > 0:
                self._march_delay -= 1
            elif self._plan == "check_burst" and dist > 2.12 and self.rng.random() < 0.42:
                self._cooldown = int(self.rng.integers(7, 10))
                return CheckStep(forward_first=True, stance=Stance.DEEP)
            else:
                self._cooldown = int(self.rng.integers(10, 14))
                self._march_delay = int(self.rng.integers(3, 8))
                # Break a waiting box-parry guard with BeatAttack or feint-high -> flank cut!
                beat_l = GuardLine.QUARTE if obs.same_handed else GuardLine.TIERCE
                if obs.blade_gap_m < 0.34 and dist <= 2.30 and self.rng.random() < 0.42:
                    return BeatAttack(finish_target=TargetZone.CHEST if not obs.same_handed else TargetZone.FLANK, beat_line=beat_l, lunge=True)
                if (self._plan == "feint_high_flank" or (obs.opp_tip_y > 1.35 and self.rng.random() < 0.45)) and dist <= 2.30:
                    return SabreCut(zone=TargetZone.FLANK if obs.same_handed else TargetZone.CHEST, lunge=(dist > 1.65), feint_high=True, stance=Stance.DEEP)
                roll = self.rng.random()
                zone = TargetZone.MASK if (not obs.same_handed or roll < 0.58) else (TargetZone.CHEST if roll < 0.85 else TargetZone.FLANK)
                return SabreCut(zone=zone, lunge=(dist > 1.68), stance=Stance.DEEP)

        # 6. Off-the-line sprint OR patient probing march (herding defender toward rear boundary!)
        if self._plan == "patient_march" and dist < 2.55 and (self.tick % 9) < 3:
            fw = Footwork.IDLE
        else:
            fw = self.safe_footwork(Footwork.ADVANCE if dist > 2.04 else Footwork.IDLE, obs)

        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=GuardLine.QUARTE if obs.same_handed else GuardLine.TIERCE,
            wrist_pitch=0.32,
            wrist_yaw=-0.05 if obs.same_handed else 0.08,
            stance=Stance.DEEP if (dist < 2.38 and obs.my_stamina > 0.45) else Stance.STANDARD,
        )
