"""Sabre v2 Archetypal Bots built on `fencing_sdk`."""

from bots.sabre_v4_4.off_the_line_bot import OffTheLineBot
from bots.sabre_v4_4.pull_short_bot import PullShortBot
from bots.sabre_v4_4.box_parry_bot import BoxParryBot
from bots.sabre_v4_4.sky_hook_bot import SkyHookBot

ALL_SABRE_V2_BOTS = [
    OffTheLineBot,
    PullShortBot,
    BoxParryBot,
    SkyHookBot,
]

__all__ = [
    "OffTheLineBot",
    "PullShortBot",
    "BoxParryBot",
    "SkyHookBot",
    "ALL_SABRE_V2_BOTS",
]
