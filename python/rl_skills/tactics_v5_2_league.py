"""v5.2 PFSP Self-Play League, 36 Archetype Style Bonuses, Stress Drills, and Live Best-Ckpt Validator."""

from __future__ import annotations

from collections import deque
import copy
from pathlib import Path
import tempfile
from typing import Sequence

import numpy as np
import torch

from fencing_sdk.eval.arena import run_match
from fencing_sdk.types import Weapon

# Compact option-category bitmasks for 0.8s tactical setup history
CAT_PARRY = 1 << 0
CAT_BIND = 1 << 1
CAT_ABSENCE = 1 << 2
CAT_PULL = 1 << 3
CAT_BEAT = 1 << 4
CAT_RETRACT = 1 << 5
CAT_FLOAT = 1 << 6
CAT_FREEZE = 1 << 7
CAT_FLICK = 1 << 8
CAT_FLECHE = 1 << 9
CAT_LOW = 1 << 10
CAT_WHIP = 1 << 11
CAT_HAND = 1 << 12
CAT_BREAKOUT = 1 << 13
CAT_DIRECT = 1 << 14


def _label_to_cat_mask(label: str) -> int:
    m = 0
    if "Parry" in label:
        m |= CAT_PARRY
    if "Bind" in label or "PriseDeFer" in label or "Coule" in label or "CounterBindOut" in label:
        m |= CAT_BIND
    if "Absence" in label:
        m |= CAT_ABSENCE
    if "PullShort" in label or "MicroRetreat" in label or "Esquive" in label:
        m |= CAT_PULL
    if "Beat" in label or "SweepParry" in label:
        m |= CAT_BEAT
    if "Retract" in label or "Infighting" in label or "CrashInJam" in label:
        m |= CAT_RETRACT
    if "Float" in label or "CheckFwd" in label or "ShieldedMarch" in label:
        m |= CAT_FLOAT
    if "Freeze" in label or "Duck" in label:
        m |= CAT_FREEZE
    if "Flick" in label:
        m |= CAT_FLICK
    if "Fleche" in label:
        m |= CAT_FLECHE
    if "Foot" in label:
        m |= CAT_LOW
    if "Whip" in label or "Skyhook" in label:
        m |= CAT_WHIP
    if "HandPick" in label or "LungeArm" in label:
        m |= CAT_HAND
    if "Breakout" in label:
        m |= CAT_BREAKOUT
    if "PrecisionThrust" in label or "LungeTorso" in label or "EdgeCutArc" in label or "SabreCutMask" in label:
        m |= CAT_DIRECT
    return m


class StyleBonusTracker:
    """Computes the 36 archetype style bonuses (3 per archetype, +0.10 each, capped at +0.25) strictly on `ep_scored`."""

    HIST_LEN = 4  # 4 x 5-Hz decisions = 0.8s rolling memory

    def __init__(self, num_envs: int, weapon_idx: int, slot_sid: np.ndarray, skills: Sequence) -> None:
        self.N = num_envs
        self.weapon_idx = weapon_idx
        self.slot_arch = (slot_sid // 2).astype(np.int64)  # 0..3 within weapon

        # Precompute option label -> bitmask lookup [num_skills, 10]
        self.opt_cat = np.zeros((len(skills), 10), dtype=np.int32)
        for s in skills:
            for j, opt in enumerate(s.options):
                self.opt_cat[s.local_id, j] = _label_to_cat_mask(opt.label)

        H = self.HIST_LEN
        self.ptr = np.zeros(num_envs, dtype=np.int64)
        self.h_bg = np.full((num_envs, H), 1.0, dtype=np.float32)
        self.h_tip_y = np.full((num_envs, H), 1.0, dtype=np.float32)
        self.h_wp = np.zeros((num_envs, H), dtype=np.float32)
        self.h_duck = np.zeros((num_envs, H), dtype=bool)
        self.h_dist = np.full((num_envs, H), 2.5, dtype=np.float32)
        self.h_line = np.zeros((num_envs, H), dtype=np.int32)
        self.h_arm = np.full((num_envs, H), 0.5, dtype=np.float32)
        self.h_cat = np.zeros((num_envs, H), dtype=np.int32)
        self.h_opp_rec = np.zeros((num_envs, H), dtype=bool)
        self.h_have_row = np.zeros((num_envs, H), dtype=bool)
        self.h_my_mom = np.zeros((num_envs, H), dtype=np.float32)
        self.h_opp_mom = np.zeros((num_envs, H), dtype=np.float32)
        self.h_my_vx = np.zeros((num_envs, H), dtype=np.float32)

    def reset_mask(self, done_idxs: np.ndarray) -> None:
        if len(done_idxs) == 0:
            return
        self.ptr[done_idxs] = 0
        self.h_bg[done_idxs] = 1.0
        self.h_tip_y[done_idxs] = 1.0
        self.h_wp[done_idxs] = 0.0
        self.h_duck[done_idxs] = False
        self.h_dist[done_idxs] = 2.5
        self.h_line[done_idxs] = 0
        self.h_arm[done_idxs] = 0.5
        self.h_cat[done_idxs] = 0
        self.h_opp_rec[done_idxs] = False
        self.h_have_row[done_idxs] = False
        self.h_my_mom[done_idxs] = 0.0
        self.h_opp_mom[done_idxs] = 0.0
        self.h_my_vx[done_idxs] = 0.0

    def record_decision(self, obs_p1: np.ndarray, slot_sid: np.ndarray, opt_idx: np.ndarray) -> None:
        idx = np.arange(self.N)
        p = self.ptr % self.HIST_LEN
        self.h_bg[idx, p] = np.linalg.norm(obs_p1[:, 21:24] - obs_p1[:, 36:39], axis=-1)
        self.h_tip_y[idx, p] = obs_p1[:, 22]
        self.h_wp[idx, p] = obs_p1[:, 14]
        self.h_duck[idx, p] = obs_p1[:, 52] > 0.75
        self.h_dist[idx, p] = obs_p1[:, 0] * 7.0
        self.h_line[idx, p] = np.round(obs_p1[:, 8] * 3.0).astype(np.int32)
        self.h_arm[idx, p] = obs_p1[:, 7]
        self.h_cat[idx, p] = self.opt_cat[slot_sid, opt_idx]
        self.h_opp_rec[idx, p] = np.round(obs_p1[:, 10] * 7.0).astype(np.int32) == 6
        self.h_have_row[idx, p] = obs_p1[:, 43] > 0.5
        self.h_my_vx[idx, p] = obs_p1[:, 3] * 5.0
        if obs_p1.shape[1] >= 71:
            self.h_my_mom[idx, p] = obs_p1[:, 69]
            self.h_opp_mom[idx, p] = obs_p1[:, 70]
        self.ptr += 1

    def compute_bonus(
        self,
        scored_mask: np.ndarray,
        obs_p1: np.ndarray,
        prev_p1: np.ndarray,
        slot_sid: np.ndarray,
        cur_opt: np.ndarray,
        dec_count: np.ndarray,
    ) -> np.ndarray:
        bonus = np.zeros(self.N, dtype=np.float32)
        idxs = np.flatnonzero(scored_mask)
        if len(idxs) == 0:
            return bonus

        for i in idxs:
            arch = int(self.slot_arch[i])
            o = obs_p1[i]
            dist = float(o[0]) * 7.0
            closing = float(o[1]) * 5.0
            my_x = float(o[2]) * 7.0
            my_vx = float(o[3]) * 5.0
            rear_wall = 7.0 + my_x
            opp_wall = 7.0 - (my_x + dist)
            arm_ext = float(o[7])
            opp_fw = int(round(float(o[10]) * 7.0))
            opp_arm = float(o[12])
            w_omega_p = abs(float(o[16]))
            w_omega_y = abs(float(o[17]))
            w_omega = max(w_omega_p, w_omega_y)
            tip_y = float(o[22])
            tip_spd = float(np.linalg.norm(o[21:24] - prev_p1[i, 21:24])) * 15.0
            have_row = float(o[43]) > 0.5
            s_diff = float(o[47] - o[48])
            opp_lunging = opp_fw in (4, 5)
            opp_rec = opp_fw == 6 or bool(np.any(self.h_opp_rec[i]))

            cat_any = int(np.bitwise_or.reduce(self.h_cat[i])) | int(self.opt_cat[slot_sid[i], cur_opt[i]])
            cat_cur = int(self.opt_cat[slot_sid[i], cur_opt[i]])
            min_bg = float(self.h_bg[i].min())
            max_bg = float(self.h_bg[i].max())
            max_tip_y = float(self.h_tip_y[i].max())
            max_wp = float(self.h_wp[i].max())
            any_duck = bool(np.any(self.h_duck[i]))
            min_dist = float(self.h_dist[i].min())
            max_dist = float(self.h_dist[i].max())
            min_arm = float(self.h_arm[i].min())
            line_changed = len(set(self.h_line[i].tolist())) > 1
            cur_my_mom = float(o[69]) if o.shape[0] >= 71 else 0.0
            cur_opp_mom = float(o[70]) if o.shape[0] >= 71 else 0.0
            max_my_mom = max(float(self.h_my_mom[i].max()), cur_my_mom)
            max_opp_mom = max(float(self.h_opp_mom[i].max()), cur_opp_mom)
            max_my_vx = max(float(self.h_my_vx[i].max()), my_vx)
            v7_surge = max_my_mom >= 0.50
            v7_leap_close = max_my_vx >= 2.20 and (max_dist - dist) >= 0.45
            v7_opp_mom_punish = max_opp_mom >= 0.45

            hits = 0
            if self.weapon_idx == 0:  # EPEE
                if arch == 0:  # HandSniperBot (Kano)
                    if dist >= 2.05 and ((cat_any & CAT_HAND) or (0.85 <= tip_y <= 1.25)):
                        hits += 1
                    if w_omega < 2.2 and arm_ext > 0.78:
                        hits += 1
                    if s_diff <= 0.01:  # clean single-light while trailing/tied
                        hits += 1
                elif arch == 1:  # PriseDeFerBot (Borel)
                    if min_bg < 0.24:
                        hits += 1
                    if cat_any & CAT_BIND:
                        hits += 1
                    if closing > 0.45 and dist < 2.00:
                        hits += 1
                elif arch == 2:  # FootTouchBot (Limardo)
                    if tip_y < 0.58 or (cat_any & CAT_LOW):
                        hits += 1
                    if max_tip_y > 1.12 and (tip_y < 0.75 or (cat_any & CAT_LOW)):
                        hits += 1
                    if closing > 0.40 or opp_rec:
                        hits += 1
                elif arch == 3:  # FlecheFlickerBot (Cannone)
                    if my_vx > 2.0 or (cat_any & CAT_FLECHE):
                        hits += 1
                    if (cat_any & CAT_FLICK) and (w_omega > 2.5 or tip_spd > 4.0):
                        hits += 1
                    if any_duck or (cat_any & CAT_FREEZE):
                        hits += 1
                elif arch == 4:  # KongBot (Vivian Kong — absorptive southpaw distance-trap)
                    if dist >= 1.90 and (opp_arm > 0.45 or opp_lunging):
                        hits += 1
                    if (cat_any & CAT_PARRY) or (cat_any & CAT_PULL):
                        hits += 1
                elif arch == 5:  # ParkBot (Park Sang-young — balestra reprise & infight piston)
                    if my_vx > 1.8 or (cat_any & CAT_FLECHE):
                        hits += 1
                    if dist < 1.65 or closing > 0.65:
                        hits += 1
                elif arch == 6:  # MalloBot (Auriane Mallo-Breton — centerline march & deep-lunge lockout)
                    if (cat_any & CAT_BIND) or (cat_any & CAT_BEAT):
                        hits += 1
                    if closing > 0.45 and dist < 2.15:
                        hits += 1
                elif arch == 7:  # SiklosiBot (Gergely Siklosi — tall geometric defensive fortress)
                    if (cat_any & CAT_PARRY) or min_bg < 0.24:
                        hits += 1
                    if abs(my_vx) < 1.1 and (opp_lunging or opp_arm > 0.50):
                        hits += 1
            elif self.weapon_idx == 1:  # FOIL
                if arch == 0:  # PointControlBot (Foconi)
                    if (min_bg < 0.22 or (cat_any & CAT_PARRY)) and have_row:
                        hits += 1
                    if w_omega < 2.4 and (cat_cur & CAT_DIRECT):
                        hits += 1
                    if 1.55 <= dist <= 2.25 and have_row:
                        hits += 1
                elif arch == 1:  # DynamicFlickerBot (Cheung)
                    if (cat_any & CAT_FLICK) and (w_omega > 2.2 or tip_spd > 3.5):
                        hits += 1
                    if dist >= 1.85 and have_row and (cat_any & CAT_FLOAT):
                        hits += 1
                    if (min_dist < 1.65 or opp_lunging) and (cat_any & CAT_BREAKOUT):
                        hits += 1
                elif arch == 2:  # InFighterBot (Kiefer)
                    if dist < 1.55:
                        hits += 1
                    if min_arm < 0.48 or (cat_any & CAT_RETRACT):
                        hits += 1
                    if closing > 0.90 and max_dist > 2.05 and dist < 1.70:
                        hits += 1
                elif arch == 3:  # AbsenceBaiterBot (Choupenitch)
                    if max_bg > 0.45 or (cat_any & CAT_ABSENCE):
                        hits += 1
                    if opp_arm > 0.45 or opp_lunging:
                        hits += 1
                    if dist >= 1.90:
                        hits += 1
                elif arch == 4:  # BianchiBot ("The Frogman" — deep-crouch duck void & infight)
                    if any_duck or dist < 1.60:
                        hits += 1
                    if (cat_any & CAT_FLICK) or (cat_any & CAT_RETRACT):
                        hits += 1
                elif arch == 5:  # MassialasBot (tall southpaw misura & counter-time)
                    if dist >= 1.85 and (cat_any & CAT_PARRY or opp_lunging):
                        hits += 1
                    if w_omega < 2.4 and (cat_cur & CAT_DIRECT):
                        hits += 1
                elif arch == 6:  # ErrigoBot (commanding blade-takeover steamroller)
                    if (cat_any & CAT_BEAT) or (cat_any & CAT_BIND):
                        hits += 1
                    if have_row and closing > 0.50:
                        hits += 1
                elif arch == 7:  # ShikineBot (slow crawl open-blade march -> explosive flick/coupe)
                    if (cat_any & CAT_ABSENCE) or (cat_any & CAT_FLICK):
                        hits += 1
                    if have_row and (w_omega > 2.2 or tip_spd > 3.5):
                        hits += 1
            else:  # SABRE
                if arch == 0:  # OffTheLineBot (Oh)
                    if dec_count[i] <= 7 and have_row:  # <= 1.4s fast box burst
                        hits += 1
                    if line_changed:
                        hits += 1
                    if my_vx > 1.9 and dist >= 1.85:
                        hits += 1
                elif arch == 1:  # PullShortBot (Szilagyi)
                    if opp_rec and (cat_any & CAT_PULL):
                        hits += 1
                    if rear_wall > 1.60 and (cat_any & CAT_PULL):
                        hits += 1
                    if (cat_cur & CAT_DIRECT) and have_row:
                        hits += 1
                elif arch == 2:  # BoxParryBot (Bazadze)
                    if (min_bg < 0.24 or (cat_any & CAT_PARRY)) and abs(my_vx) < 0.95:
                        hits += 1
                    if cat_any & CAT_BEAT:
                        hits += 1
                    if have_row and opp_wall < 3.20:
                        hits += 1
                elif arch == 3:  # SkyHookBot (Dershwitz)
                    if (cat_any & CAT_WHIP) and (w_omega_p > 2.0 or tip_spd > 4.0):
                        hits += 1
                    if max_wp > 0.28:
                        hits += 1
                    if (opp_lunging or opp_arm > 0.55) and dist >= 1.80:
                        hits += 1
                elif arch == 4:  # HeathcockBot (staccato 4m stutter-step & balestra)
                    if dec_count[i] <= 8 and have_row:
                        hits += 1
                    if my_vx > 1.8:
                        hits += 1
                elif arch == 5:  # SameleBot (tall southpaw counter-time & parry-riposte)
                    if (cat_any & CAT_PARRY) or min_bg < 0.24:
                        hits += 1
                    if (cat_cur & CAT_DIRECT) and have_row:
                        hits += 1
                elif arch == 6:  # ApithyBot (structured micro-distance pull & clean-line riposte)
                    if (cat_any & CAT_PULL) or (cat_any & CAT_PARRY):
                        hits += 1
                    if (cat_cur & CAT_DIRECT) and have_row:
                        hits += 1
                elif arch == 7:  # KharlanBot (compact prep-crasher & broken-time counter-cutter)
                    if (opp_arm > 0.45 or opp_lunging) and closing > 0.50:
                        hits += 1
                    if (cat_any & CAT_WHIP) or max_wp > 0.25:
                        hits += 1

            # v7 Momentum & Forward-Leap / Balestra / Reprise + v8 Infighting Archetype Bonuses
            g_line = int(round(float(o[8]) * 3.0))
            is_duck_now = float(o[52]) > 0.75
            opp_bl_now = float(o[50])
            my_fw_now = int(round(float(o[5]) * 7.0))
            v10_leap_now = (my_fw_now == 8) or (abs(float(o[3]) * 5.0) > 2.65)
            v8_pq_infight = dist < 1.50 and g_line in (4, 5) and arm_ext < 0.60
            v8_septime_duck = dist < 1.55 and is_duck_now and g_line == 2 and arm_ext < 0.65
            v8_arm_trap = dist < 1.45 and opp_bl_now > 0.14

            if self.weapon_idx == 0:  # EPEE
                if arch in (0, 1, 4, 7) and v7_opp_mom_punish:  # Kano, Borel, Kong, Siklosi
                    hits += 1
                if arch in (0, 2, 3, 5) and (v7_leap_close or v10_leap_now):  # Kano, Limardo, Cannone, Park
                    hits += 1
                if arch in (3, 5, 6) and v7_surge:  # Cannone, Park, Mallo
                    hits += 1
                if arch in (1, 5) and (v8_pq_infight or v8_arm_trap):  # Borel, Park
                    hits += 1
                if arch in (2, 4) and v8_septime_duck:  # Limardo, Kong
                    hits += 1
            elif self.weapon_idx == 1:  # FOIL
                opp_has_row_now = float(o[43]) < -0.5
                if arch in (1, 4, 6, 7) and v7_surge:  # Cheung, Bianchi, Errigo, Shikine
                    hits += 1
                if arch in (0, 2, 4, 7) and v7_leap_close and not opp_has_row_now:  # Foconi, Kiefer, Bianchi, Shikine
                    hits += 1
                if arch in (3, 5) and v7_opp_mom_punish:  # Choupenitch, Massialas
                    hits += 1
                # v8.2: Strictly gate Foil infighting & compact-closing bonuses on `not opp_has_row_now`
                # and combine into a single non-stacking bonus so Foilists never abandon RoW parries on defense.
                my_h_norm = float(o[67]) if len(o) >= 69 else 0.0
                opp_h_norm = float(o[68]) if len(o) >= 69 else 0.0
                compact_vs_tall = (opp_h_norm - my_h_norm) >= 0.30 and dist < 1.38
                if not opp_has_row_now and (
                    (arch in (0, 2, 4) and (v8_pq_infight or v8_septime_duck or v8_arm_trap))
                    or compact_vs_tall
                ):
                    hits += 1
            else:  # SABRE
                if arch in (0, 2, 3, 4, 7) and v7_surge:  # Oh, Bazadze, Dershwitz, Heathcock, Kharlan
                    hits += 1
                if arch in (1, 3, 5, 6) and (v7_opp_mom_punish or v10_leap_now):  # Szilagyi, Dershwitz, Samele, Apithy counter-time/leap-pull
                    hits += 1
                if arch == 7 and v7_leap_close:  # Kharlan compact prep-crash
                    hits += 1

            bonus[i] = min(0.25, 0.10 * hits)
        return bonus


class PFSPTracker:
    """Prioritized Fictitious Self-Play tracker weighted by `(skill_id, opp_arch, same_handed)` win rate."""

    def __init__(self, num_skills: int = 8) -> None:
        self.wr: dict[tuple[int, int, int], deque[float]] = {
            (s, a, h): deque(maxlen=40)
            for s in range(num_skills)
            for a in range(4)
            for h in (0, 1)
        }

    def record(self, sid: int, opp_sid: int, same_handed: bool, scored: float) -> None:
        self.wr[(sid, opp_sid // 2, 1 if same_handed else 0)].append(scored)

    def sample_opp_sid(self, sid: int, same_handed: bool, rng: np.random.Generator) -> int:
        h = 1 if same_handed else 0
        weights = np.zeros(4, dtype=np.float64)
        for a in range(4):
            dq = self.wr[(sid, a, h)]
            w = float(np.mean(dq)) if len(dq) >= 4 else 0.5
            weights[a] = (1.0 - w) ** 2 + 0.08
        weights /= weights.sum()
        opp_arch = int(rng.choice(4, p=weights))
        return opp_arch * 2 + int(rng.integers(0, 2))


def load_v44_bot_classes(weapon: Weapon) -> list[type]:
    if weapon == Weapon.EPEE:
        from bots.epee_v4_4 import FlecheFlickerBot, FootTouchBot, HandSniperBot, PriseDeFerBot
        return [HandSniperBot, PriseDeFerBot, FootTouchBot, FlecheFlickerBot]
    if weapon == Weapon.FOIL:
        from bots.foil_v4_4 import AbsenceBaiterBot, DynamicFlickerBot, InFighterBot, PointControlBot
        return [PointControlBot, DynamicFlickerBot, InFighterBot, AbsenceBaiterBot]
    from bots.sabre_v4_4 import BoxParryBot, OffTheLineBot, PullShortBot, SkyHookBot
    return [OffTheLineBot, PullShortBot, BoxParryBot, SkyHookBot]


def load_v8_anchor_bot_classes(weapon: Weapon) -> list[type]:
    """Prior-gen champion anchors for v8.2 Stage-2.2 anti-regression (v7.1 Epee, v8 Foil/Sabre)."""
    if weapon == Weapon.EPEE:
        from bots.epee_v7_1 import FlecheFlickerBot, FootTouchBot, HandSniperBot, PriseDeFerBot
        return [HandSniperBot, PriseDeFerBot, FootTouchBot, FlecheFlickerBot]
    if weapon == Weapon.FOIL:
        from bots.foil_v8 import CheungBot, ChoupenitchBot, FoconiBot, KieferBot
        return [FoconiBot, CheungBot, KieferBot, ChoupenitchBot]
    from bots.sabre_v8 import BazadzeBot, DershwitzBot, OhBot, SzilagyiBot
    return [OhBot, SzilagyiBot, BazadzeBot, DershwitzBot]


def load_v82_anchor_bot_classes(weapon: Weapon) -> list[type]:
    """v8.2 champion anchors for v9 Stage-2.2 anti-regression under persistent stamina."""
    if weapon == Weapon.EPEE:
        from bots.epee_v8_2 import BorelBot, KanoBot, LimardoBot, MalloBot
        return [KanoBot, BorelBot, LimardoBot, MalloBot]
    if weapon == Weapon.FOIL:
        from bots.foil_v8_2 import ChoupenitchBot, FoconiBot, KieferBot, MassialasBot
        return [FoconiBot, MassialasBot, ChoupenitchBot, KieferBot]
    from bots.sabre_v8_2 import ApithyBot, BazadzeBot, OhBot, SzilagyiBot
    return [BazadzeBot, ApithyBot, OhBot, SzilagyiBot]


def load_v52_bot_classes(weapon: Weapon) -> list[type]:
    if weapon == Weapon.EPEE:
        from bots.epee_v5_2 import FlecheFlickerBot, FootTouchBot, HandSniperBot, PriseDeFerBot
        return [HandSniperBot, PriseDeFerBot, FootTouchBot, FlecheFlickerBot]
    if weapon == Weapon.FOIL:
        from bots.foil_v5_2 import AbsenceBaiterBot, DynamicFlickerBot, InFighterBot, PointControlBot
        return [PointControlBot, DynamicFlickerBot, InFighterBot, AbsenceBaiterBot]
    from bots.sabre_v5_2 import BoxParryBot, OffTheLineBot, PullShortBot, SkyHookBot
    return [OffTheLineBot, PullShortBot, BoxParryBot, SkyHookBot]


def run_fast_live_validation(
    policy: torch.nn.Module,
    weapon_name: str,
    skills: Sequence,
    out_dir: Path,
    export_fn,
    blade_segments: int = 16,
    v6_mode: bool = False,
    val_vs_v12_4: bool = False,
    val_vs_v13_1: bool = False,
    val_vs_v13_2: bool = False,
    val_vs_v13_3: bool = False,
    val_vs_v14_0: bool = False,
    val_vs_v14_1: bool = False,
    fleche_enabled: bool = True,
    en_garde_v2_enabled: bool = False,
    offhand_v2_enabled: bool = False,
) -> tuple[float, float]:
    """Runs live validation bouts to pick best_policy (v14.2: vs v14.1; v14.1: vs v14.0; v14: vs v13.3; ...)."""
    import fencing_sdk.skills.tactical_v5 as tv5
    if val_vs_v12_4 or val_vs_v13_1 or val_vs_v13_2 or val_vs_v13_3 or val_vs_v14_0 or val_vs_v14_1:
        if val_vs_v14_1:
            from bots.fie_tournament_v14_1 import V141_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        elif val_vs_v14_0:
            from bots.fie_tournament_v14_0 import V140_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        elif val_vs_v13_3:
            from bots.fie_tournament_v13_3 import V133_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        elif val_vs_v13_2:
            from bots.fie_tournament_v13_2 import V132_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        elif val_vs_v13_1:
            from bots.fie_tournament_v13_1 import V131_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        else:
            from bots.fie_tournament_v12_4 import V124_BY_WEAPON as _VAL_BY_W, _apply_height_mode
        tmp = Path(tempfile.mkdtemp(prefix=f"v13_val_{weapon_name}_"))
        export_fn(policy, weapon_name, skills, tmp, quiet=True)
        ts_path = tmp / f"tactics_v6_{weapon_name}_policy.ts.pt"
        bots = _VAL_BY_W[weapon_name]
        wins = total = ind_sum = 0
        for b_i, cls in enumerate(bots):
            for b_lh, off in ((False, 0), (True, 50)):
                a = _apply_height_mode(cls(left_handed=False), "olympic")
                b = _apply_height_mode(cls(left_handed=b_lh), "olympic")
                orig_a = a.decide
                def _wrap_a(obs, _orig=orig_a, _ts=ts_path, _pi=(val_vs_v13_1 or val_vs_v13_2 or val_vs_v13_3 or val_vs_v14_0 or val_vs_v14_1)):
                    p_ck = tv5._FORCE_CKPT_OVERRIDE
                    p_pi = tv5._FORCE_PIL_INTERRUPT
                    tv5._FORCE_CKPT_OVERRIDE = _ts
                    if _pi:
                        tv5._FORCE_PIL_INTERRUPT = True
                    try:
                        return _orig(obs)
                    finally:
                        tv5._FORCE_CKPT_OVERRIDE = p_ck
                        tv5._FORCE_PIL_INTERRUPT = p_pi
                a.decide = _wrap_a
                tv5._BOUT_META_RUNTIMES.clear()
                res = run_match(
                    a, b, seed=16900 + b_i * 10 + off,
                    score_limit=10, bout_duration_secs=180.0, max_ticks=12000,
                    blade_segments=blade_segments, max_actions_per_sec=15,
                    persistent_stamina=True, high_fleche_cost=True,
                    footwork_v2_enabled=True, sticky_tip_enabled=True,
                    fleche_enabled=fleche_enabled,
                    en_garde_v2_enabled=en_garde_v2_enabled,
                    offhand_v2_enabled=offhand_v2_enabled,
                )
                if res.score_p1 > res.score_p2:
                    wins += 1
                ind_sum += (res.score_p1 - res.score_p2)
                total += 1
        return 100.0 * wins / max(total, 1), ind_sum / max(total, 1)

    from bots.fie_tournament_v5 import V5_BY_WEAPON
    from bots.sabre_v5_2 import ALL_SABRE_V2_BOTS as SABRE_V52_BOTS
    from bots.fie_tournament_v4_5 import V45_BY_WEAPON
    from bots.fie_tournament_v4_4 import V44_BY_WEAPON, V33_BY_WEAPON

    tmp = Path(tempfile.mkdtemp(prefix=f"{'v6' if v6_mode else 'v52'}_val_{weapon_name}_"))
    export_fn(policy, weapon_name, skills, tmp, quiet=True)
    ts_prefix = f"tactics_{'v6' if v6_mode else 'v5'}_{weapon_name}"
    ts_path = tmp / f"{ts_prefix}_policy.ts.pt"

    attr = {"epee": "V5_EPEE_CKPT", "foil": "V5_FOIL_CKPT", "sabre": "V5_SABRE_CKPT"}[weapon_name]
    prev_ckpt = getattr(tv5, attr)
    prev_v52_sabre = getattr(tv5, "V52_SABRE_CKPT", None)
    wins = 0
    total = 0
    ind_sum = 0
    try:
        v5_bots = SABRE_V52_BOTS if weapon_name == "sabre" else V5_BY_WEAPON[weapon_name]
        w_enum = {"epee": Weapon.EPEE, "foil": Weapon.FOIL, "sabre": Weapon.SABRE}[weapon_name]
        opp_sets = (
            (load_v52_bot_classes(w_enum), V45_BY_WEAPON[weapon_name], V44_BY_WEAPON[weapon_name])
            if v6_mode
            else (V45_BY_WEAPON[weapon_name], V44_BY_WEAPON[weapon_name], V33_BY_WEAPON[weapon_name])
        )
        for opp_idx, opp_bots in enumerate(opp_sets):
            for b_i, (c_new, c_old) in enumerate(zip(v5_bots, opp_bots)):
                for b_lh, off in ((False, 0), (True, 50)):
                    # Instantiate opponent cleanly without override, then wrap candidate a.decide()
                    # so any TacticalSkillV5 instantiated inside a.decide() loads candidate ts_path!
                    b = c_old(left_handed=b_lh)
                    a = c_new(left_handed=False)
                    orig_decide = a.decide
                    def _wrapped_decide(obs, _orig=orig_decide, _ts=ts_path):
                        prev_ov = tv5._FORCE_CKPT_OVERRIDE
                        tv5._FORCE_CKPT_OVERRIDE = _ts
                        try:
                            return _orig(obs)
                        finally:
                            tv5._FORCE_CKPT_OVERRIDE = prev_ov
                    a.decide = _wrapped_decide
                    # Apply v6 Olympic height to candidate a when validating v6
                    if v6_mode:
                        sk_lo = skills[b_i * 2].base_loadout
                        from dataclasses import replace as _dc_replace
                        a.loadout = _dc_replace(a.loadout, height_m=sk_lo.height_m)
                    res = run_match(
                        a, b, seed=16100 + opp_idx * 200 + b_i * 10 + off,
                        score_limit=10, bout_duration_secs=180.0, max_ticks=12000,
                        blade_segments=blade_segments, max_actions_per_sec=15,
                    )
                    if res.score_p1 > res.score_p2:
                        wins += 1
                    ind_sum += (res.score_p1 - res.score_p2)
                    total += 1
    finally:
        setattr(tv5, attr, prev_ckpt)
        if weapon_name == "sabre" and prev_v52_sabre is not None:
            tv5.V52_SABRE_CKPT = prev_v52_sabre

    return 100.0 * wins / max(total, 1), ind_sum / max(total, 1)
