"""Foil v10.1 24-Olympian Roster (8 Modern Olympians)."""

from .bianchi_bot import BianchiBot
from .cheung_bot import CheungBot
from .choupenitch_bot import ChoupenitchBot
from .errigo_bot import ErrigoBot
from .foconi_bot import FoconiBot
from .kiefer_bot import KieferBot
from .massialas_bot import MassialasBot
from .shikine_bot import ShikineBot

ALL_FOIL_V101_BOTS = [FoconiBot, CheungBot, KieferBot, ChoupenitchBot, BianchiBot, MassialasBot, ErrigoBot, ShikineBot]
ALL_FOIL_V2_BOTS = ALL_FOIL_V101_BOTS
__all__ = ["FoconiBot", "CheungBot", "KieferBot", "ChoupenitchBot", "BianchiBot", "MassialasBot", "ErrigoBot", "ShikineBot", "ALL_FOIL_V101_BOTS", "ALL_FOIL_V2_BOTS"]
