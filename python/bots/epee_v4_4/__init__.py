"""Épée v2 Archetypal Bots built on `fencing_sdk`."""

from bots.epee_v4_4.hand_sniper_bot import HandSniperBot
from bots.epee_v4_4.prise_de_fer_bot import PriseDeFerBot
from bots.epee_v4_4.foot_touch_bot import FootTouchBot
from bots.epee_v4_4.fleche_flicker_bot import FlecheFlickerBot

ALL_EPEE_V2_BOTS = [
    HandSniperBot,
    PriseDeFerBot,
    FootTouchBot,
    FlecheFlickerBot,
]

__all__ = [
    "HandSniperBot",
    "PriseDeFerBot",
    "FootTouchBot",
    "FlecheFlickerBot",
    "ALL_EPEE_V2_BOTS",
]
