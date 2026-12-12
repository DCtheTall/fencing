"""Epee v10.2 24-Olympian Roster (8 Modern Olympians)."""

from .borel_bot import BorelBot
from .cannone_bot import CannoneBot
from .kano_bot import KanoBot
from .kong_bot import KongBot
from .limardo_bot import LimardoBot
from .mallo_bot import MalloBot
from .park_bot import ParkBot
from .siklosi_bot import SiklosiBot

ALL_EPEE_V102_BOTS = [KanoBot, BorelBot, LimardoBot, CannoneBot, KongBot, ParkBot, MalloBot, SiklosiBot]
ALL_EPEE_V2_BOTS = ALL_EPEE_V102_BOTS
__all__ = ["KanoBot", "BorelBot", "LimardoBot", "CannoneBot", "KongBot", "ParkBot", "MalloBot", "SiklosiBot", "ALL_EPEE_V102_BOTS", "ALL_EPEE_V2_BOTS"]
