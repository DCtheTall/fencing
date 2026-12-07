"""BoxParryBot (Sabre v5.1) — Sandro Bazadze archetype driven by 2 Hierarchical Tactical RL Skills."""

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
from fencing_sdk.skills.tactical_v5 import V51_SABRE_CKPT, BazadzeHeavyMarchPunish, BazadzeStandGroundBoxWall


class BoxParryBot(FencerAgent):
    name = "BoxParryBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.SABRE, left_handed=left_handed, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(14, 8, 7, 11, 11, 9), shoe_color=(0.90, 0.72, 0.12)))

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        dist = obs.distance_m
        if (obs.opp_has_row or (obs.opp_lunging and not obs.have_row)) and dist < 2.50:
            if not self.runner.is_busy or self.runner.active_name != "BazadzeStandGroundBoxWall":
                return BazadzeStandGroundBoxWall(loadout=self.loadout, ckpt_path=V51_SABRE_CKPT, duration_ticks=32)
            return None

        if self.runner.is_busy:
            return None

        if obs.my_stamina < 0.34 and dist > 2.55 and not obs.opp_has_row and not obs.is_la_belle:
            return StaminaRecover(resume_stamina=0.54, safe_dist_m=2.70, danger_dist_m=2.35, stance=Stance.HIGH, max_ticks=24)

        if dist <= 3.40:
            return BazadzeHeavyMarchPunish(loadout=self.loadout, ckpt_path=V51_SABRE_CKPT, duration_ticks=36, abort_on_opp_row=True)

        return RawAction(
            footwork=self.safe_footwork(Footwork.ADVANCE, obs),
            arm=Arm.NEUTRAL,
            line=GuardLine.QUARTE if obs.same_handed else GuardLine.TIERCE,
            wrist_pitch=0.30,
            stance=Stance.DEEP if obs.my_stamina > 0.45 else Stance.STANDARD,
        )
