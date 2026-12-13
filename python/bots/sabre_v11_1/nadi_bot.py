"""NadiBot (Sabre v11.1 3-Tier Meta+Tactics Transformer) — Nedo Nadi (1.88m, R, Sciabola Italiana Point+Molinello)."""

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
from fencing_sdk.skills.tactical_v5 import (
    V111_META_SABRE_CKPT,
    V111_SABRE_CKPT,
    NadiSciabolaMolinelloPoint,
    NadiSciabolaParataArresto,
)


class NadiBot(FencerAgent):
    name = "NadiBot"

    def __init__(self, left_handed: bool = False, height_m: float = 1.88) -> None:
        super().__init__(
            loadout=Loadout(
                weapon=Weapon.SABRE,
                left_handed=left_handed,
                french_grip=False,
                firmness=BladeFirmness.FIRM,
                rest_arc_cm=0.0,
                stats=FencerStats.from_60pt(11, 9, 12, 11, 9, 8),
                height_m=height_m,
                shoe_color=(0.85, 0.70, 0.20),
                gender="male",
            ),
            perception_delay_ticks=8,
            perspective_2d=True,
        )

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        dist = obs.distance_m
        reach_pad = max(0.0, (self.loadout.height_m - 1.80) * 2.0)
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE and dist <= 2.38 + reach_pad and not self.runner.is_busy:
            return V45BladeBeat(beat_side=-1.0, intensity=0.90, duration_ticks=20)

        if obs.opp_has_row or dist <= 2.55 + reach_pad:
            if not self.runner.is_busy or self.runner.active_name != "NadiSciabolaParataArresto":
                return NadiSciabolaParataArresto(
                    loadout=self.loadout,
                    ckpt_path=V111_SABRE_CKPT,
                    meta_ckpt_path=V111_META_SABRE_CKPT,
                    duration_ticks=40,
                    urgent_flip=True,
                )
            return None

        if self.runner.is_busy:
            return None

        return NadiSciabolaMolinelloPoint(
            loadout=self.loadout,
            ckpt_path=V111_SABRE_CKPT,
            meta_ckpt_path=V111_META_SABRE_CKPT,
            duration_ticks=40,
            urgent_flip=True,
        )
