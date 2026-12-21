"""DershwitzBot (Sabre v12.3 3-Tier Meta+Tactics Transformer) — Eli Dershwitz (1.83m) driven by 7.5 Hz Hierarchical Tactical RL Skills."""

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
    RowReason,
    Skill,
    StaminaRecover,
    Stance,
    Weapon,
)
from fencing_sdk.skills.neural_v1_v45 import V45BladeBeat
from fencing_sdk.skills.tactical_v5 import V123_META_SABRE_CKPT, V123_SABRE_CKPT, DershwitzArmSnipeCounterCut, DershwitzHighPrepWhipOver


class DershwitzBot(FencerAgent):
    name = "DershwitzBot"

    def __init__(self, left_handed: bool = False, height_m: float = 1.83) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.SABRE, left_handed=left_handed, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.0, stats=FencerStats.from_60pt(8, 14, 10, 10, 10, 8), height_m=height_m, shoe_color=(0.12, 0.72, 0.34), gender="male"), perception_delay_ticks=8, perspective_2d=True)

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        dist = obs.distance_m
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE and dist <= 2.38 and not self.runner.is_busy:
            return V45BladeBeat(beat_side=-1.0, intensity=0.88, duration_ticks=20)

        if (obs.opp_has_row or (obs.opp_lunging and not obs.have_row)) and dist < 2.60:
            if not self.runner.is_busy or self.runner.active_name != "DershwitzArmSnipeCounterCut":
                return DershwitzArmSnipeCounterCut(loadout=self.loadout, ckpt_path=V123_SABRE_CKPT, meta_ckpt_path=V123_META_SABRE_CKPT, duration_ticks=40, abort_on_have_row=True, urgent_flip=True)
            return None

        if self.runner.is_busy:
            return None

        if obs.my_stamina < 0.22 and dist > 3.15 and not obs.opp_has_row and not obs.is_la_belle:
            return StaminaRecover(resume_stamina=0.40, safe_dist_m=3.15, danger_dist_m=2.70, stance=Stance.HIGH, max_ticks=16)

        if dist <= 3.65:
            return DershwitzHighPrepWhipOver(loadout=self.loadout, ckpt_path=V123_SABRE_CKPT, meta_ckpt_path=V123_META_SABRE_CKPT, duration_ticks=44, abort_on_opp_row=True, urgent_flip=True)

        return RawAction(
            footwork=self.safe_footwork(Footwork.ADVANCE, obs),
            arm=Arm.NEUTRAL,
            line=GuardLine.QUARTE if obs.same_handed else GuardLine.TIERCE,
            wrist_pitch=0.30,
            stance=Stance.DEEP if obs.my_stamina > 0.45 else Stance.STANDARD,
        )
