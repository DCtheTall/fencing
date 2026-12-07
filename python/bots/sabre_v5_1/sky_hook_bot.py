"""SkyHookBot (Sabre v5.1) — Eli Dershwitz archetype driven by 2 Hierarchical Tactical RL Skills."""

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
from fencing_sdk.skills.tactical_v5 import V51_SABRE_CKPT, DershwitzHighPrepWhipOver, DershwitzArmSnipeCounterCut


class SkyHookBot(FencerAgent):
    name = "SkyHookBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.SABRE, left_handed=left_handed, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.0, stats=FencerStats.from_60pt(8, 14, 10, 10, 10, 8), shoe_color=(0.18, 0.72, 0.35)))

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        dist = obs.distance_m
        if (obs.opp_has_row or (obs.opp_lunging and not obs.have_row)) and dist < 2.55:
            if not self.runner.is_busy or self.runner.active_name != "DershwitzArmSnipeCounterCut":
                return DershwitzArmSnipeCounterCut(loadout=self.loadout, ckpt_path=V51_SABRE_CKPT, duration_ticks=32)
            return None

        if self.runner.is_busy:
            return None

        if obs.my_stamina < 0.34 and dist > 2.55 and not obs.opp_has_row and not obs.is_la_belle:
            return StaminaRecover(resume_stamina=0.54, safe_dist_m=2.70, danger_dist_m=2.35, stance=Stance.HIGH, max_ticks=24)

        if dist <= 3.10:
            return DershwitzHighPrepWhipOver(loadout=self.loadout, ckpt_path=V51_SABRE_CKPT, duration_ticks=36, abort_on_opp_row=True)

        return RawAction(
            footwork=self.safe_footwork(Footwork.ADVANCE, obs),
            arm=Arm.NEUTRAL,
            line=GuardLine.QUARTE if obs.same_handed else GuardLine.TIERCE,
            wrist_pitch=0.30,
            stance=Stance.DEEP if obs.my_stamina > 0.45 else Stance.STANDARD,
        )
