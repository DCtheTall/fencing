"""Sabre v8 18-Olympian Roster (6 Modern Olympians: Oh, Szilagyi, Bazadze, Dershwitz, Heathcock, Samele)."""

from .bazadze_bot import BazadzeBot
from .dershwitz_bot import DershwitzBot
from .heathcock_bot import HeathcockBot
from .oh_bot import OhBot
from .samele_bot import SameleBot
from .szilagyi_bot import SzilagyiBot

ALL_SABRE_V8_BOTS = [OhBot, SzilagyiBot, BazadzeBot, DershwitzBot, HeathcockBot, SameleBot]
ALL_SABRE_V2_BOTS = ALL_SABRE_V8_BOTS
__all__ = ["OhBot", "SzilagyiBot", "BazadzeBot", "DershwitzBot", "HeathcockBot", "SameleBot", "ALL_SABRE_V8_BOTS", "ALL_SABRE_V2_BOTS"]
