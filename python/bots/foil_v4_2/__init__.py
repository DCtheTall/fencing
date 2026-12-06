"""Foil v2 Archetypal Bots built on `fencing_sdk`."""

from bots.foil_v4_2.point_control_bot import PointControlBot
from bots.foil_v4_2.dynamic_flicker_bot import DynamicFlickerBot
from bots.foil_v4_2.in_fighter_bot import InFighterBot
from bots.foil_v4_2.absence_baiter_bot import AbsenceBaiterBot

ALL_FOIL_V2_BOTS = [
    PointControlBot,
    DynamicFlickerBot,
    InFighterBot,
    AbsenceBaiterBot,
]

__all__ = [
    "PointControlBot",
    "DynamicFlickerBot",
    "InFighterBot",
    "AbsenceBaiterBot",
    "ALL_FOIL_V2_BOTS",
]
