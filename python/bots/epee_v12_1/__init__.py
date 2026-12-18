"""Epee v12.1 27-Fencer Roster (8 Modern Olympians + Nedo Nadi Spoiler)."""

from .borel_bot import BorelBot
from .cannone_bot import CannoneBot
from .kano_bot import KanoBot
from .kong_bot import KongBot
from .limardo_bot import LimardoBot
from .mallo_bot import MalloBot
from .nadi_bot import NadiBot
from .park_bot import ParkBot
from .siklosi_bot import SiklosiBot

ALL_EPEE_V121_BOTS = [KanoBot, BorelBot, LimardoBot, CannoneBot, KongBot, ParkBot, MalloBot, SiklosiBot, NadiBot]
ALL_EPEE_V2_BOTS = ALL_EPEE_V121_BOTS
__all__ = ["KanoBot", "BorelBot", "LimardoBot", "CannoneBot", "KongBot", "ParkBot", "MalloBot", "SiklosiBot", "NadiBot", "ALL_EPEE_V121_BOTS", "ALL_EPEE_V2_BOTS"]
