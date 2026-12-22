"""OhBot (Sabre v13.2 3-Tier Meta+Tactics Transformer) — Oh Sang-uk (1.92m) driven by 7.5 Hz Hierarchical Tactical RL Skills."""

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
from fencing_sdk.skills.tactical_v5 import V132_META_SABRE_CKPT, V132_SABRE_CKPT, OhDualGearBoxInit, OhHandednessCompoundFinish


class OhBot(FencerAgent):
    name = "OhBot"

    def __init__(self, left_handed: bool = False, height_m: float = 1.92) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.SABRE, left_handed=left_handed, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.0, stats=FencerStats.from_60pt(7, 9, 15, 11, 10, 8), height_m=height_m, shoe_color=(0.15, 0.35, 0.9), gender="male"), perception_delay_ticks=8, perspective_2d=True)

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        dist = obs.distance_m
        reach_pad = max(0.0, (self.loadout.height_m - 1.80) * 2.0)
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE and dist <= 2.38 + reach_pad and not self.runner.is_busy:
            return V45BladeBeat(beat_side=-1.0, intensity=0.90, duration_ticks=20)

        if dist <= 2.60 + reach_pad:
            if not self.runner.is_busy or self.runner.active_name != "OhHandednessCompoundFinish":
                return OhHandednessCompoundFinish(loadout=self.loadout, ckpt_path=V132_SABRE_CKPT, meta_ckpt_path=V132_META_SABRE_CKPT, duration_ticks=40, urgent_flip=True)
            return None

        if self.runner.is_busy:
            return None

        return OhDualGearBoxInit(loadout=self.loadout, ckpt_path=V132_SABRE_CKPT, meta_ckpt_path=V132_META_SABRE_CKPT, duration_ticks=40, urgent_flip=True)
