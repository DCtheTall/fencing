"""Foil v8 18-Olympian Roster (6 Modern Olympians: Foconi, Cheung, Kiefer, Choupenitch, Bianchi, Massialas)."""

from .bianchi_bot import BianchiBot
from .cheung_bot import CheungBot
from .choupenitch_bot import ChoupenitchBot
from .foconi_bot import FoconiBot
from .kiefer_bot import KieferBot
from .massialas_bot import MassialasBot

ALL_FOIL_V8_BOTS = [FoconiBot, CheungBot, KieferBot, ChoupenitchBot, BianchiBot, MassialasBot]
ALL_FOIL_V2_BOTS = ALL_FOIL_V8_BOTS
__all__ = ["FoconiBot", "CheungBot", "KieferBot", "ChoupenitchBot", "BianchiBot", "MassialasBot", "ALL_FOIL_V8_BOTS", "ALL_FOIL_V2_BOTS"]
