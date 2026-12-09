"""Epee v8 18-Olympian Roster (6 Modern Olympians: Kano, Borel, Limardo, Cannone, Kong, Park)."""

from .borel_bot import BorelBot
from .cannone_bot import CannoneBot
from .kano_bot import KanoBot
from .kong_bot import KongBot
from .limardo_bot import LimardoBot
from .park_bot import ParkBot

ALL_EPEE_V8_BOTS = [KanoBot, BorelBot, LimardoBot, CannoneBot, KongBot, ParkBot]
ALL_EPEE_V2_BOTS = ALL_EPEE_V8_BOTS
__all__ = ["KanoBot", "BorelBot", "LimardoBot", "CannoneBot", "KongBot", "ParkBot", "ALL_EPEE_V8_BOTS", "ALL_EPEE_V2_BOTS"]
