"""DynamicFlickerBot (Foil v5) — Cheung Ka-long archetype driven by 2 Hierarchical Tactical RL Skills."""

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
from fencing_sdk.skills.tactical_v5 import CheungFloatingPointMarch, CheungPocketBreakoutCounter


class DynamicFlickerBot(FencerAgent):
    name = "DynamicFlickerBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.FOIL, left_handed=left_handed, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.8, stats=FencerStats.from_60pt(8, 11, 10, 11, 10, 10), shoe_color=(0.85, 0.18, 0.18)))

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        dist = obs.distance_m
        if (obs.opp_has_row or (obs.opp_lunging and not obs.have_row)) and dist < 2.15:
            if not self.runner.is_busy or self.runner.active_name != "CheungPocketBreakoutCounter":
                return CheungPocketBreakoutCounter(loadout=self.loadout, duration_ticks=38)
            return None

        if self.runner.is_busy:
            return None

        if obs.my_stamina < 0.38 and dist > 2.35 and not obs.opp_has_row and not obs.is_la_belle:
            return StaminaRecover(resume_stamina=0.58, safe_dist_m=2.55, danger_dist_m=2.15, stance=Stance.HIGH, max_ticks=28)

        if dist <= 2.85:
            return CheungFloatingPointMarch(loadout=self.loadout, duration_ticks=52, abort_on_opp_row=False)

        return RawAction(
            footwork=self.safe_footwork(Footwork.ADVANCE, obs),
            arm=Arm.NEUTRAL,
            line=GuardLine.SIXTE if obs.same_handed else GuardLine.QUARTE,
            stance=Stance.DEEP if obs.my_stamina > 0.45 else Stance.STANDARD,
        )
