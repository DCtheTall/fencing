"""Sabre v14.0 27-Fencer Roster (8 Modern Olympians + Nedo Nadi Spoiler)."""

from .apithy_bot import ApithyBot
from .bazadze_bot import BazadzeBot
from .dershwitz_bot import DershwitzBot
from .heathcock_bot import HeathcockBot
from .kharlan_bot import KharlanBot
from .nadi_bot import NadiBot
from .oh_bot import OhBot
from .samele_bot import SameleBot
from .szilagyi_bot import SzilagyiBot

ALL_SABRE_V140_BOTS = [OhBot, SzilagyiBot, BazadzeBot, DershwitzBot, HeathcockBot, SameleBot, ApithyBot, KharlanBot, NadiBot]
ALL_SABRE_V2_BOTS = ALL_SABRE_V140_BOTS
__all__ = ["OhBot", "SzilagyiBot", "BazadzeBot", "DershwitzBot", "HeathcockBot", "SameleBot", "ApithyBot", "KharlanBot", "NadiBot", "ALL_SABRE_V140_BOTS", "ALL_SABRE_V2_BOTS"]
