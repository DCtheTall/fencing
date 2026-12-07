"""OffTheLineBot (Sabre v5.1) — Oh Sang-uk archetype driven by 2 Hierarchical Tactical RL Skills."""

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
from fencing_sdk.skills.tactical_v5 import V51_SABRE_CKPT, OhDualGearBoxInit, OhHandednessCompoundFinish


class OffTheLineBot(FencerAgent):
    name = "OffTheLineBot"

    def __init__(self, left_handed: bool = False) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.SABRE, left_handed=left_handed, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.0, stats=FencerStats.from_60pt(7, 9, 15, 11, 10, 8), shoe_color=(0.15, 0.35, 0.85)))

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        dist = obs.distance_m
        if dist <= 2.60:
            if not self.runner.is_busy or self.runner.active_name != "OhHandednessCompoundFinish":
                return OhHandednessCompoundFinish(loadout=self.loadout, ckpt_path=V51_SABRE_CKPT, duration_ticks=36)
            return None

        if self.runner.is_busy:
            return None

        return OhDualGearBoxInit(loadout=self.loadout, ckpt_path=V51_SABRE_CKPT, duration_ticks=40)
