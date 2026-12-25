"""ShikineBot (Foil v14.1 3-Tier Meta+Tactics Transformer) — Takahiro Shikine (1.74m, R, Flex 2.0cm)."""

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
from fencing_sdk.skills.neural_v1_v45 import V45AngledFlick, V45BladeBeat
from fencing_sdk.skills.tactical_v5 import V141_FOIL_CKPT, V141_META_FOIL_CKPT, ShikineExplosiveFlickCounter, ShikineSlowCrawlMarch


class ShikineBot(FencerAgent):
    name = "ShikineBot"

    def __init__(self, left_handed: bool = False, height_m: float = 1.74) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.FOIL, left_handed=left_handed, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=2.0, stats=FencerStats.from_60pt(9, 10, 12, 13, 9, 7), height_m=height_m, shoe_color=(0.54, 0.22, 0.9), gender="male"), perception_delay_ticks=8, perspective_2d=True)
        self._reflex_cd: int = 0

    def on_reset(self, seed: int, side: int) -> None:
        self._reflex_cd = 0

    def on_touch_reset(self, obs: ObservationView) -> None:
        self._reflex_cd = 0

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        if self._reflex_cd > 0:
            self._reflex_cd -= 1
        dist = obs.distance_m
        temp = 0.0

        if self.runner.is_busy and getattr(self.runner.active, "is_finishing", False) and not obs.opp_has_row:
            return None

        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE and dist <= 2.58 and self._reflex_cd == 0:
            self._reflex_cd = 16
            return V45BladeBeat(beat_side=(1.0 if obs.same_handed else -1.0), intensity=0.90, duration_ticks=22)

        if obs.opp_recovering and dist <= 2.40 and not obs.opp_has_row and self._reflex_cd == 0:
            self._reflex_cd = 16
            return V45AngledFlick(duration_ticks=22)

        if (obs.opp_has_row or (obs.opp_lunging and not obs.have_row)) and dist < 2.35:
            if not self.runner.is_busy or self.runner.active_name != "ShikineExplosiveFlickCounter":
                return ShikineExplosiveFlickCounter(loadout=self.loadout, ckpt_path=V141_FOIL_CKPT, meta_ckpt_path=V141_META_FOIL_CKPT, duration_ticks=64, abort_on_have_row=True, temperature=temp, rng=self.rng)
            return None

        if self.runner.is_busy:
            return None

        if obs.my_stamina < (0.28 if obs.score_limit >= 10 else 0.14) and dist > 3.15 and not obs.opp_has_row and not obs.is_la_belle:
            return StaminaRecover(resume_stamina=0.46, safe_dist_m=2.85, danger_dist_m=2.35, stance=Stance.HIGH, max_ticks=20)

        if dist <= 3.85:
            return ShikineSlowCrawlMarch(loadout=self.loadout, ckpt_path=V141_FOIL_CKPT, meta_ckpt_path=V141_META_FOIL_CKPT, duration_ticks=72, abort_on_opp_row=True, temperature=temp, rng=self.rng)

        return RawAction(
            footwork=self.safe_footwork(Footwork.ADVANCE, obs),
            arm=Arm.NEUTRAL,
            line=GuardLine.SIXTE if obs.same_handed else GuardLine.QUARTE,
            stance=Stance.DEEP if obs.my_stamina > 0.45 else Stance.STANDARD,
        )
