"""HeathcockBot (Sabre v12.4 3-Tier Meta+Tactics Transformer) — Colin Heathcock (1.85m, Medium) staccato 4m stutter-step & balestra."""

from __future__ import annotations

from fencing_sdk import (
    BladeFirmness,
    FencerAgent,
    FencerStats,
    Loadout,
    ObservationView,
    RawAction,
    RowReason,
    Skill,
    Weapon,
)
from fencing_sdk.skills.neural_v1_v45 import V45BladeBeat
from fencing_sdk.skills.tactical_v5 import V124_META_SABRE_CKPT, V124_SABRE_CKPT, HeathcockExplosiveBalestraFinish, HeathcockStutterBoxPrep


class HeathcockBot(FencerAgent):
    name = "HeathcockBot"

    def __init__(self, left_handed: bool = False, height_m: float = 1.85) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.SABRE, left_handed=left_handed, firmness=BladeFirmness.MEDIUM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(9, 8, 15, 12, 9, 7), height_m=height_m, shoe_color=(0.9, 0.18, 0.62), gender="male"), perception_delay_ticks=8, perspective_2d=True)

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        dist = obs.distance_m
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE and dist <= 2.40 and not self.runner.is_busy:
            return V45BladeBeat(beat_side=-1.0, intensity=0.90, duration_ticks=20)

        if dist <= 2.55:
            if not self.runner.is_busy or self.runner.active_name != "HeathcockExplosiveBalestraFinish":
                return HeathcockExplosiveBalestraFinish(loadout=self.loadout, ckpt_path=V124_SABRE_CKPT, meta_ckpt_path=V124_META_SABRE_CKPT, duration_ticks=40, urgent_flip=True)
            return None

        if self.runner.is_busy:
            return None

        return HeathcockStutterBoxPrep(loadout=self.loadout, ckpt_path=V124_SABRE_CKPT, meta_ckpt_path=V124_META_SABRE_CKPT, duration_ticks=40, urgent_flip=True)
