"""Epee v10.1 24-Olympian Roster (8 Modern Olympians)."""

from .borel_bot import BorelBot
from .cannone_bot import CannoneBot
from .kano_bot import KanoBot
from .kong_bot import KongBot
from .limardo_bot import LimardoBot
from .mallo_bot import MalloBot
from .park_bot import ParkBot
from .siklosi_bot import SiklosiBot

ALL_EPEE_V101_BOTS = [KanoBot, BorelBot, LimardoBot, CannoneBot, KongBot, ParkBot, MalloBot, SiklosiBot]
ALL_EPEE_V2_BOTS = ALL_EPEE_V101_BOTS
__all__ = ["KanoBot", "BorelBot", "LimardoBot", "CannoneBot", "KongBot", "ParkBot", "MalloBot", "SiklosiBot", "ALL_EPEE_V101_BOTS", "ALL_EPEE_V2_BOTS"]
