"""CheungBot (Foil v13.2 3-Tier Meta+Tactics Transformer) — Cheung Ka Long (1.93m, L) driven by 2 Hierarchical Tactical RL Skills."""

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
from fencing_sdk.skills.tactical_v5 import V132_FOIL_CKPT, V132_META_FOIL_CKPT, CheungFloatingPointMarch, CheungPocketBreakoutCounter


class CheungBot(FencerAgent):
    name = "CheungBot"

    def __init__(self, left_handed: bool = True, height_m: float = 1.93) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.FOIL, left_handed=left_handed, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.8, stats=FencerStats.from_60pt(8, 11, 10, 11, 10, 10), height_m=height_m, shoe_color=(0.88, 0.16, 0.18), gender="male"), perception_delay_ticks=8, perspective_2d=True)
        self._reflex_cd: int = 0

    def on_reset(self, seed: int, side: int) -> None:
        self._reflex_cd = 0

    def on_touch_reset(self, obs: ObservationView) -> None:
        self._reflex_cd = 0

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        if self._reflex_cd > 0:
            self._reflex_cd -= 1
        dist = obs.distance_m
        reach_pad = max(0.0, (self.loadout.height_m - 1.80) * 1.5)
        temp = 0.0

        if self.runner.is_busy and getattr(self.runner.active, "is_finishing", False) and not obs.opp_has_row:
            return None

        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE and dist <= 2.40 + reach_pad and self._reflex_cd == 0:
            self._reflex_cd = 16
            return V45BladeBeat(beat_side=(1.0 if obs.same_handed else -1.0), intensity=0.88, duration_ticks=22)

        if self.loadout.height_m <= 1.84 and obs.opp_recovering and dist <= 2.42 and not obs.opp_has_row and self._reflex_cd == 0:
            self._reflex_cd = 16
            return V45AngledFlick(duration_ticks=22)

        if (obs.opp_has_row or (obs.opp_lunging and not obs.have_row)) and dist < 2.35 + reach_pad:
            if not self.runner.is_busy or self.runner.active_name != "CheungPocketBreakoutCounter":
                return CheungPocketBreakoutCounter(loadout=self.loadout, ckpt_path=V132_FOIL_CKPT, meta_ckpt_path=V132_META_FOIL_CKPT, duration_ticks=64, abort_on_have_row=True, temperature=temp, rng=self.rng)
            return None

        if self.runner.is_busy:
            return None

        if obs.my_stamina < (0.28 if obs.score_limit >= 10 else 0.14) and dist > 3.15 + reach_pad and not obs.opp_has_row and not obs.is_la_belle:
            return StaminaRecover(resume_stamina=0.46, safe_dist_m=2.85 + reach_pad, danger_dist_m=2.35 + reach_pad, stance=Stance.HIGH, max_ticks=20)

        if dist <= 3.85:
            return CheungFloatingPointMarch(loadout=self.loadout, ckpt_path=V132_FOIL_CKPT, meta_ckpt_path=V132_META_FOIL_CKPT, duration_ticks=72, abort_on_opp_row=True, temperature=temp, rng=self.rng)

        return RawAction(
            footwork=self.safe_footwork(Footwork.ADVANCE, obs),
            arm=Arm.NEUTRAL,
            line=GuardLine.SIXTE if obs.same_handed else GuardLine.QUARTE,
            stance=Stance.DEEP if obs.my_stamina > 0.45 else Stance.STANDARD,
        )
