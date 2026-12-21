"""Foil v12.4 27-Fencer Roster (8 Modern Olympians + Nedo Nadi Spoiler)."""

from .bianchi_bot import BianchiBot
from .cheung_bot import CheungBot
from .choupenitch_bot import ChoupenitchBot
from .errigo_bot import ErrigoBot
from .foconi_bot import FoconiBot
from .kiefer_bot import KieferBot
from .massialas_bot import MassialasBot
from .nadi_bot import NadiBot
from .shikine_bot import ShikineBot

ALL_FOIL_V124_BOTS = [FoconiBot, CheungBot, KieferBot, ChoupenitchBot, BianchiBot, MassialasBot, ErrigoBot, ShikineBot, NadiBot]
ALL_FOIL_V2_BOTS = ALL_FOIL_V124_BOTS
__all__ = ["FoconiBot", "CheungBot", "KieferBot", "ChoupenitchBot", "BianchiBot", "MassialasBot", "ErrigoBot", "ShikineBot", "NadiBot", "ALL_FOIL_V124_BOTS", "ALL_FOIL_V2_BOTS"]
