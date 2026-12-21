"""BazadzeBot (Sabre v12.4 3-Tier Meta+Tactics Transformer) — Sandro Bazadze (1.86m) driven by 7.5 Hz Hierarchical Tactical RL Skills."""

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
from fencing_sdk.skills.tactical_v5 import V124_META_SABRE_CKPT, V124_SABRE_CKPT, BazadzeHeavyMarchPunish, BazadzeStandGroundBoxWall


class BazadzeBot(FencerAgent):
    name = "BazadzeBot"

    def __init__(self, left_handed: bool = False, height_m: float = 1.86) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.SABRE, left_handed=left_handed, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(14, 8, 7, 11, 11, 9), height_m=height_m, shoe_color=(0.95, 0.76, 0.1), gender="male"), perception_delay_ticks=8, perspective_2d=True)

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        dist = obs.distance_m
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE and dist <= 2.38 and not self.runner.is_busy:
            return V45BladeBeat(beat_side=-1.0, intensity=0.92, duration_ticks=20)

        if (obs.opp_has_row or (obs.opp_lunging and not obs.have_row)) and dist < 2.60:
            if not self.runner.is_busy or self.runner.active_name != "BazadzeStandGroundBoxWall":
                return BazadzeStandGroundBoxWall(loadout=self.loadout, ckpt_path=V124_SABRE_CKPT, meta_ckpt_path=V124_META_SABRE_CKPT, duration_ticks=40, abort_on_have_row=True, urgent_flip=True)
            return None

        if self.runner.is_busy:
            return None

        if obs.my_stamina < 0.22 and dist > 3.15 and not obs.opp_has_row and not obs.is_la_belle:
            return StaminaRecover(resume_stamina=0.40, safe_dist_m=3.15, danger_dist_m=2.70, stance=Stance.HIGH, max_ticks=16)

        if dist <= 3.75:
            return BazadzeHeavyMarchPunish(loadout=self.loadout, ckpt_path=V124_SABRE_CKPT, meta_ckpt_path=V124_META_SABRE_CKPT, duration_ticks=44, abort_on_opp_row=True, urgent_flip=True)

        return RawAction(
            footwork=self.safe_footwork(Footwork.ADVANCE, obs),
            arm=Arm.NEUTRAL,
            line=GuardLine.QUARTE if obs.same_handed else GuardLine.TIERCE,
            wrist_pitch=0.30,
            stance=Stance.DEEP if obs.my_stamina > 0.45 else Stance.STANDARD,
        )
