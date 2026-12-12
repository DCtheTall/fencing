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
        poll_hz = max(1.0, float(self.options.get("pollHz", 30.0)))

        elapsed = self.rep_tick / poll_hz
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


class OpenLineTargetCoach(DrillCoachBot):
    """Basic offensive-drill coach that steps into lunge measure and presents an open high line.

    Holds a calm low-outside Octave guard without counterattacking so the human can practice
    extending first and finishing a clean single-light straight lunge.
    """

    coach_id = "coach:epee:open_line_target"
    label = "Open-Line Target Coach"
    description = "Steps into lunge measure (~2.15 m) and holds an open low-outside guard."

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(
            loadout=Loadout(weapon=Weapon.EPEE, height_m=1.80),
            options=options,
        )

    def decide(self, obs: ObservationView) -> RawAction:
        target_dist = float(self.options.get("targetDistM", 2.15))
        dist_m = float(obs.distance_m)
        self.rep_tick += 1

        fw = Footwork.IDLE
        if dist_m > target_dist + 0.12:
            fw = Footwork.ADVANCE
        elif dist_m < target_dist - 0.25 and obs.rear_wall_margin_m > 0.9:
            fw = Footwork.RETREAT

        return RawAction(
            footwork=fw,
            arm=Arm.RETRACT,
            line=GuardLine.OCTAVE,
            wrist_pitch=-0.25,
            wrist_yaw=0.25,
            stance=Stance.STANDARD,
        )


class StraightLungeFeederCoach(DrillCoachBot):
    """Basic defensive-drill coach that repeats a telegraphed straight extension + lunge.

    Pauses briefly so the human can set en-garde, closes into lunge measure, extends and
    lunges straight in Quarte, holds the finish briefly so the human can parry-riposte, then recovers.
    """

    coach_id = "coach:epee:straight_lunge_feeder"
    label = "Straight Lunge Feeder"
    description = "Delivers a telegraphed straight lunge every ~2.8 s, pausing for your parry-riposte."

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(
            loadout=Loadout(weapon=Weapon.EPEE, height_m=1.80),
            options=options,
        )

    def decide(self, obs: ObservationView) -> RawAction:
        cycle_secs = max(1.8, float(self.options.get("cycleSecs", 2.8)))
        poll_hz = max(1.0, float(self.options.get("pollHz", 30.0)))
        elapsed = self.rep_tick / poll_hz
        self.rep_tick += 1

        # Cycle layout (default 2.8 s):
        # 0.00 - 0.85 s: set measure (~2.18 m), neutral Sixte
        # 0.85 - 1.10 s: telegraph straight extension in Quarte
        # 1.10 - 1.65 s: drive & hold straight lunge (window to parry & riposte)
        # 1.65 - 2.80 s: recover & hold open for riposte before next cycle
        t = elapsed % cycle_secs
        dist_m = float(obs.distance_m)

        if t < 0.85:
            fw = Footwork.IDLE
            if dist_m > 2.25:
                fw = Footwork.ADVANCE
            elif dist_m < 1.95 and obs.rear_wall_margin_m > 0.9:
                fw = Footwork.RETREAT
            return RawAction(
                footwork=fw,
                arm=Arm.NEUTRAL,
                line=GuardLine.SIXTE,
                wrist_pitch=0.0,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )
        if t < 1.10:
            return RawAction(
                footwork=Footwork.ADVANCE if dist_m > 2.15 else Footwork.IDLE,
                arm=Arm.EXTEND,
                line=GuardLine.QUARTE,
                wrist_pitch=0.02,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )
        if t < 1.65:
            return RawAction(
                footwork=Footwork.LUNGE,
                arm=Arm.EXTEND,
                line=GuardLine.QUARTE,
                wrist_pitch=0.02,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )
        return RawAction(
            footwork=Footwork.RECOVER,
            arm=Arm.NEUTRAL,
            line=GuardLine.SIXTE,
            wrist_pitch=0.0,
            wrist_yaw=0.0,
            stance=Stance.STANDARD,
        )


COACH_REGISTRY: dict[str, type[DrillCoachBot]] = {
    DistancePacerCoach.coach_id: DistancePacerCoach,
    OpenLineTargetCoach.coach_id: OpenLineTargetCoach,
    StraightLungeFeederCoach.coach_id: StraightLungeFeederCoach,
}


def create_coach_bot(bot_id: str, options: dict[str, Any] | None = None) -> DrillCoachBot:
    cls = COACH_REGISTRY.get(bot_id)
    if cls is None:
        raise ValueError(f"Unknown coach botId: {bot_id}")
    return cls(options=options)
