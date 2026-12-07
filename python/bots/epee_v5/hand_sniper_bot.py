"""HandSniperBot (Epee v5) — Koki Kano archetype driven by 2 Hierarchical Tactical RL Skills."""

from __future__ import annotations

from fencing_sdk import (
    Arm,
    BladeFirmness,
    FencerAgent,
    FencerStats,
    Footwork,
    GuardLine,
    Loadout,
    ObservationView,
    RawAction,
    Skill,
    StaminaRecover,
    Stance,
    Weapon,
)
from fencing_sdk.skills.tactical_v5 import KanoSecondIntentionSnipe, KanoScoreAwareAntiDouble


class HandSniperBot(FencerAgent):
    name = "HandSniperBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.EPEE, left_handed=left_handed, french_grip=True, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(12, 5, 10, 11, 11, 11), shoe_color=(0.15, 0.35, 0.85)))

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        dist = obs.distance_m
        # Defensive / reactive tactical skill when opponent commits or we are trailing closely
        def_trigger = (
            obs.opp_lunging
            or (obs.opp_arm_ext > 0.50 and obs.closing_speed_mps > 0.22 and dist < 2.55)
            or (obs.is_trailing and obs.score_diff <= -2 and dist < 2.55)
        )
        if def_trigger:
            if not self.runner.is_busy or self.runner.active_name != "KanoScoreAwareAntiDouble":
                return KanoScoreAwareAntiDouble(loadout=self.loadout, duration_ticks=36)
            return None

        if self.runner.is_busy:
            return None

        if obs.my_stamina < 0.36 and dist > 2.40 and not obs.opp_lunging and not obs.is_la_belle:
            return StaminaRecover(resume_stamina=0.56, safe_dist_m=2.55, danger_dist_m=2.15, stance=Stance.HIGH, max_ticks=28)

        if dist <= 2.75:
            return KanoSecondIntentionSnipe(loadout=self.loadout, duration_ticks=44)

        return RawAction(
            footwork=self.safe_footwork(Footwork.ADVANCE, obs),
            arm=Arm.NEUTRAL,
            line=GuardLine.SIXTE if obs.same_handed else GuardLine.QUARTE,
            stance=Stance.DEEP if obs.my_stamina > 0.45 else Stance.STANDARD,
        )
