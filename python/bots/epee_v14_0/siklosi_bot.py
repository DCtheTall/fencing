"""SiklosiBot (Epee v14.0 3-Tier Meta+Tactics Transformer) — Gergely Siklosi (1.94m, R, Extra-Firm)."""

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
from fencing_sdk.skills.neural_v1_v45 import V45PrecisionThrust
from fencing_sdk.skills.tactical_v5 import V140_EPEE_CKPT, V140_META_EPEE_CKPT, SiklosiGeometricFortress, SiklosiSecondIntentionRiposte


class SiklosiBot(FencerAgent):
    name = "SiklosiBot"

    def __init__(self, left_handed: bool = False, height_m: float = 1.94) -> None:
        super().__init__(loadout=Loadout(weapon=Weapon.EPEE, left_handed=left_handed, french_grip=False, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(15, 6, 8, 10, 12, 9), height_m=height_m, shoe_color=(0.54, 0.22, 0.9), gender="male"), perception_delay_ticks=8, perspective_2d=True)
        self._reflex_cd: int = 0

    def on_reset(self, seed: int, side: int) -> None:
        self._reflex_cd = 0

    def on_touch_reset(self, obs: ObservationView) -> None:
        self._reflex_cd = 0

    def decide(self, obs: ObservationView) -> Skill | RawAction | None:
        if self._reflex_cd > 0:
            self._reflex_cd -= 1
        dist = obs.distance_m
        temp = 0.35 if self.consec_losses >= 1 else 0.42

        if self.runner.is_busy and getattr(self.runner.active, "is_finishing", False):
            return None

        if obs.opp_recovering and dist <= 2.45 and self._reflex_cd == 0:
            self._reflex_cd = 16
            return V45PrecisionThrust(duration_ticks=20)

        def_trigger = (
            obs.opp_lunging
            or (obs.opp_arm_ext > 0.48 and obs.closing_speed_mps > 0.20 and dist < 2.65)
        )
        if def_trigger:
            if not self.runner.is_busy or self.runner.active_name != "SiklosiGeometricFortress":
                return SiklosiGeometricFortress(loadout=self.loadout, ckpt_path=V140_EPEE_CKPT, meta_ckpt_path=V140_META_EPEE_CKPT, duration_ticks=180, urgent_flip=True, temperature=temp, rng=self.rng)
            return None

        if self.runner.is_busy:
            return None

        if obs.my_stamina < (0.30 if obs.score_limit >= 10 else 0.14) and dist > 2.85 and not obs.opp_lunging and not obs.is_la_belle:
            return StaminaRecover(resume_stamina=0.46, safe_dist_m=2.85, danger_dist_m=2.35, stance=Stance.HIGH, max_ticks=20)

        if dist <= 3.85:
            return SiklosiSecondIntentionRiposte(loadout=self.loadout, ckpt_path=V140_EPEE_CKPT, meta_ckpt_path=V140_META_EPEE_CKPT, duration_ticks=210, urgent_flip=True, temperature=temp, rng=self.rng)

        return RawAction(
            footwork=self.safe_footwork(Footwork.ADVANCE, obs),
            arm=Arm.NEUTRAL,
            line=GuardLine.SIXTE if obs.same_handed else GuardLine.QUARTE,
            stance=Stance.DEEP if obs.my_stamina > 0.45 else Stance.STANDARD,
        )
