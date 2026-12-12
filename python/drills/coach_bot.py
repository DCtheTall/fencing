"""Base class and registry for deterministic human-training coach bots (`coach:*`).

Coach bots run through the exact same `/api/bot/{select,reset,act}` bridge as live RL bots,
allowing any footwork, defensive bladework, or offensive bladework drill to pair the human
with a predictable, configurable fencing partner.
"""

from __future__ import annotations

from typing import Any

from fencing_sdk.agent import FencerAgent
from fencing_sdk.obs import ObservationView
from fencing_sdk.types import Arm, Footwork, GuardLine, Loadout, RawAction, Stance, Weapon


class DrillCoachBot(FencerAgent):
    """Base class for scripted fencing coach partners used in `?drill` mode."""

    coach_id: str = "coach:epee:base"
    label: str = "Coach"
    description: str = "Base scripted drill coach."

    def __init__(
        self,
        loadout: Loadout | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(loadout=loadout if loadout is not None else Loadout(), prevent_planting=False)
        self.options: dict[str, Any] = dict(options or {})
        self.rep_tick: int = 0

    def on_reset(self, seed: int, side: int) -> None:
        self.rep_tick = 0


class DistancePacerCoach(DrillCoachBot):
    """Simple test coach that steadily alternates slow advances and retreats in neutral Sixte.

    Designed to verify the `?drill` engine with a non-touch footwork drill ("Distance & Measure Hold").
    """

    coach_id = "coach:epee:distance_pacer"
    label = "Distance Pacer Coach"
    description = "Steadily alternates slow advances and retreats in neutral Sixte guard."

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(
            loadout=Loadout(weapon=Weapon.EPEE, height_m=1.80),
            options=options,
        )

    def decide(self, obs: ObservationView) -> RawAction:
        cycle_secs = max(1.0, float(self.options.get("cycleSecs", 3.6)))
        min_dist = float(self.options.get("minDistM", 1.75))
        max_dist = float(self.options.get("maxDistM", 2.65))

        elapsed = self.rep_tick / 60.0
        self.rep_tick += 1
        phase = (elapsed % cycle_secs) / cycle_secs

        dist_m = float(obs.distance_m)
        fw = Footwork.IDLE
        if phase < 0.35 and dist_m > min_dist:
            fw = Footwork.ADVANCE
        elif 0.50 <= phase < 0.85 and dist_m < max_dist and obs.rear_wall_margin_m > 0.9:
            fw = Footwork.RETREAT

        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=GuardLine.SIXTE,
            wrist_pitch=0.0,
            wrist_yaw=0.0,
            stance=Stance.STANDARD,
        )


COACH_REGISTRY: dict[str, type[DrillCoachBot]] = {
    DistancePacerCoach.coach_id: DistancePacerCoach,
}


def create_coach_bot(bot_id: str, options: dict[str, Any] | None = None) -> DrillCoachBot:
    cls = COACH_REGISTRY.get(bot_id)
    if cls is None:
        raise ValueError(f"Unknown coach botId: {bot_id}")
    return cls(options=options)
