"""Scripted fencing coach bots for interactive human training drills (`?drill` mode)."""

from drills.coach_bot import (
    COACH_REGISTRY,
    DistancePacerCoach,
    DrillCoachBot,
    OpenLineTargetCoach,
    StraightLungeFeederCoach,
    create_coach_bot,
)

__all__ = [
    "COACH_REGISTRY",
    "DistancePacerCoach",
    "DrillCoachBot",
    "OpenLineTargetCoach",
    "StraightLungeFeederCoach",
    "create_coach_bot",
]
