"""Sabre v10.1 24-Olympian Roster (8 Modern Olympians)."""

from .apithy_bot import ApithyBot
from .bazadze_bot import BazadzeBot
from .dershwitz_bot import DershwitzBot
from .heathcock_bot import HeathcockBot
from .kharlan_bot import KharlanBot
from .oh_bot import OhBot
from .samele_bot import SameleBot
from .szilagyi_bot import SzilagyiBot

ALL_SABRE_V101_BOTS = [OhBot, SzilagyiBot, BazadzeBot, DershwitzBot, HeathcockBot, SameleBot, ApithyBot, KharlanBot]
ALL_SABRE_V2_BOTS = ALL_SABRE_V101_BOTS
__all__ = ["OhBot", "SzilagyiBot", "BazadzeBot", "DershwitzBot", "HeathcockBot", "SameleBot", "ApithyBot", "KharlanBot", "ALL_SABRE_V101_BOTS", "ALL_SABRE_V2_BOTS"]
