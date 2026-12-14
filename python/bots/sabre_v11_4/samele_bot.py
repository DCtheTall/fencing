"""SameleBot (Sabre v11.4 3-Tier Meta+Tactics Transformer) — Luigi Samele (1.93m, L, Firm) southpaw counter-time & parry-riposte."""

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
from fencing_sdk.skills.tactical_v5 import V114_META_SABRE_CKPT, V114_SABRE_CKPT, SameleParryRipostePoint, SameleSouthpawCounterTime


class SameleBot(FencerAgent):
    name = "SameleBot"

    def __init__(self, left_handed: bool = True, height_m: float = 1.93) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.SABRE, left_handed=left_handed, firmness=BladeFirmness.FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(11, 10, 11, 11, 9, 8), height_m=height_m, shoe_color=(0.08, 0.78, 0.88), gender="male"), perception_delay_ticks=8, perspective_2d=True)

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        dist = obs.distance_m
        reach_pad = max(0.0, (self.loadout.height_m - 1.80) * 1.5)
        if obs.opp_has_row and obs.row_reason == RowReason.POINT_IN_LINE and dist <= 2.40 + reach_pad and not self.runner.is_busy:
            return V45BladeBeat(beat_side=-1.0, intensity=0.90, duration_ticks=20)

        if (obs.opp_has_row or (obs.opp_lunging and not obs.have_row)) and dist < 2.65 + reach_pad:
            if not self.runner.is_busy or self.runner.active_name != "SameleSouthpawCounterTime":
                return SameleSouthpawCounterTime(loadout=self.loadout, ckpt_path=V114_SABRE_CKPT, meta_ckpt_path=V114_META_SABRE_CKPT, duration_ticks=40, abort_on_have_row=True, urgent_flip=True)
            return None

        if self.runner.is_busy:
            return None

        if obs.my_stamina < 0.22 and dist > 3.15 + reach_pad and not obs.opp_has_row and not obs.is_la_belle:
            return StaminaRecover(resume_stamina=0.40, safe_dist_m=3.15 + reach_pad, danger_dist_m=2.70 + reach_pad, stance=Stance.HIGH, max_ticks=16)

        if dist <= 3.70 + reach_pad:
            return SameleParryRipostePoint(loadout=self.loadout, ckpt_path=V114_SABRE_CKPT, meta_ckpt_path=V114_META_SABRE_CKPT, duration_ticks=44, abort_on_opp_row=True, urgent_flip=True)

        return RawAction(
            footwork=self.safe_footwork(Footwork.ADVANCE, obs),
            arm=Arm.NEUTRAL,
            line=GuardLine.QUARTE if obs.same_handed else GuardLine.TIERCE,
            wrist_pitch=0.30,
            stance=Stance.DEEP if obs.my_stamina > 0.45 else Stance.STANDARD,
        )
