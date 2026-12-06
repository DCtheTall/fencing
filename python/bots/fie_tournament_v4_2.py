"""FIE Tournament Runner for v4.2 Bots (Group A + Group B + Group C Neural Micro-Skills)."""

from __future__ import annotations

import argparse
import os
import sys

_PY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

from fencing_sdk.eval.arena import run_match
from bots.epee_v4_2 import ALL_EPEE_V2_BOTS as EPEE_V42_BOTS
from bots.foil_v4_2 import ALL_FOIL_V2_BOTS as FOIL_V42_BOTS
from bots.sabre_v4_2 import ALL_SABRE_V2_BOTS as SABRE_V42_BOTS
from bots.epee_v4_1 import ALL_EPEE_V2_BOTS as EPEE_V41_BOTS
from bots.foil_v4_1 import ALL_FOIL_V2_BOTS as FOIL_V41_BOTS
from bots.sabre_v4_1 import ALL_SABRE_V2_BOTS as SABRE_V41_BOTS
from bots.epee_v3_3.hand_sniper_bot import HandSniperBot as EpeeV33HandSniper
from bots.epee_v3_3.prise_de_fer_bot import PriseDeFerBot as EpeeV33PriseDeFer
from bots.epee_v3_3.foot_touch_bot import FootTouchBot as EpeeV33FootTouch
from bots.epee_v3_3.fleche_flicker_bot import FlecheFlickerBot as EpeeV33FlecheFlicker
from bots.foil_v3_3.point_control_bot import PointControlBot as FoilV33PointControl
from bots.foil_v3_3.dynamic_flicker_bot import DynamicFlickerBot as FoilV33DynamicFlicker
from bots.foil_v3_3.in_fighter_bot import InFighterBot as FoilV33InFighter
from bots.foil_v3_3.absence_baiter_bot import AbsenceBaiterBot as FoilV33AbsenceBaiter
from bots.sabre_v3_3.off_the_line_bot import OffTheLineBot as SabreV33OffTheLine
from bots.sabre_v3_3.pull_short_bot import PullShortBot as SabreV33PullShort
from bots.sabre_v3_3.box_parry_bot import BoxParryBot as SabreV33BoxParry
from bots.sabre_v3_3.sky_hook_bot import SkyHookBot as SabreV33SkyHook

EPEE_V33_BOTS = [EpeeV33HandSniper, EpeeV33PriseDeFer, EpeeV33FootTouch, EpeeV33FlecheFlicker]
FOIL_V33_BOTS = [FoilV33PointControl, FoilV33DynamicFlicker, FoilV33InFighter, FoilV33AbsenceBaiter]
SABRE_V33_BOTS = [SabreV33OffTheLine, SabreV33PullShort, SabreV33BoxParry, SabreV33SkyHook]

V42_BY_WEAPON = {"epee": EPEE_V42_BOTS, "foil": FOIL_V42_BOTS, "sabre": SABRE_V42_BOTS}
V41_BY_WEAPON = {"epee": EPEE_V41_BOTS, "foil": FOIL_V41_BOTS, "sabre": SABRE_V41_BOTS}
V33_BY_WEAPON = {"epee": EPEE_V33_BOTS, "foil": FOIL_V33_BOTS, "sabre": SABRE_V33_BOTS}


def run_mirror_suite(opp_label: str, opp_map: dict[str, list[type]], weapons: list[str], seed_base: int = 9800) -> None:
    tot_w = tot_l = tot_t = tot_ts = tot_tr = 0
    print(f"\n==================== v4.2 vs {opp_label} 15-TOUCH MIRRORS (15 aps) ====================")
    for w_idx, weapon in enumerate(weapons):
        w_w = w_l = w_t = w_ts = w_tr = 0
        print(f"\n--- {weapon.upper()} (v4.2 vs {opp_label}) ---")
        for b_idx, (c_new, c_old) in enumerate(zip(V42_BY_WEAPON[weapon], opp_map[weapon])):
            bw = bl = bt = bts = btr = 0
            for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                a = c_new(left_handed=False)
                b = c_old(left_handed=b_left)
                res = run_match(
                    a, b, seed=seed_base + w_idx * 100 + b_idx * 10 + off,
                    score_limit=15, bout_duration_secs=360.0, max_ticks=24000,
                    blade_segments=16, max_actions_per_sec=15,
                )
                s1, s2 = res.score_p1, res.score_p2
                bts += s1; btr += s2
                if s1 > s2: bw += 1; rt = "WIN "
                elif s2 > s1: bl += 1; rt = "LOSS"
                else: bt += 1; rt = "TIE "
                print(f"  [{tag}] v4.2 {a.name:18s} {s1:2d}-{s2:2d} {opp_label:4s} {b.name:18s} | {rt} | t={res.ticks/60:5.1f}s")
            w_w += bw; w_l += bl; w_t += bt; w_ts += bts; w_tr += btr
            print(f"    -> {c_new.name:18s}: {bw}-{bl}-{bt} | Ind={bts-btr:+3d}")
        tot_w += w_w; tot_l += w_l; tot_t += w_t; tot_ts += w_ts; tot_tr += w_tr
        print(f"  [{weapon.upper()} TOTAL] W-L-T={w_w}-{w_l}-{w_t} | TS={w_ts} TR={w_tr} Ind={w_ts-w_tr:+3d}")
    print(f"\n=== OVERALL v4.2 vs {opp_label}: W-L-T={tot_w}-{tot_l}-{tot_t} ({100*tot_w/max(tot_w+tot_l+tot_t,1):.1f}%) | TS={tot_ts} TR={tot_tr} Ind={tot_ts-tot_tr:+3d} ===")


def run_internal_replays(weapons: list[str]) -> None:
    seed_starts = {"epee": 10100, "foil": 10200, "sabre": 10300}
    for weapon in weapons:
        bots = V42_BY_WEAPON[weapon]
        out_dir = os.path.join(_PY_ROOT, "..", "replays", "v4_2", weapon)
        os.makedirs(out_dir, exist_ok=True)
        st = {c.name: {"v": 0, "m": 0, "ts": 0, "tr": 0} for c in bots}
        idx = 1
        print(f"\n=== {weapon.upper()} v4.2 ROUND-ROBIN (15-touch, RvR + RvL) ===")
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                    seed = seed_starts[weapon] + off + idx
                    a = bots[i](left_handed=False); b = bots[j](left_handed=b_left)
                    rpath = os.path.join(out_dir, f"V4_2_{a.name}_vs_{b.name}_{tag}_s{seed}.replay.json")
                    res = run_match(
                        a, b, seed=seed, score_limit=15, bout_duration_secs=360.0,
                        max_ticks=24000, blade_segments=16, max_actions_per_sec=15, replay_path=rpath,
                    )
                    s1, s2 = res.score_p1, res.score_p2
                    st[a.name]["m"] += 1; st[b.name]["m"] += 1
                    st[a.name]["ts"] += s1; st[a.name]["tr"] += s2
                    st[b.name]["ts"] += s2; st[b.name]["tr"] += s1
                    if s1 > s2: st[a.name]["v"] += 1
                    elif s2 > s1: st[b.name]["v"] += 1
                    print(f"  [{tag}] {a.name:18s} {s1:2d}-{s2:2d} {b.name:18s} | t={res.ticks/60:5.1f}s")
                idx += 1
        print("  Standings:", [(k, f"{d['v']}/{d['m']}", d["ts"] - d["tr"]) for k, d in sorted(st.items(), key=lambda kv: (kv[1]["v"], kv[1]["ts"] - kv[1]["tr"]), reverse=True)])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v4.2 (Group A+B+C) tournament & replays.")
    parser.add_argument("--weapons", nargs="+", default=["epee", "foil", "sabre"])
    parser.add_argument("--vs", nargs="+", default=[], choices=["v4.1", "v3.3"])
    parser.add_argument("--replays", action="store_true")
    args = parser.parse_args()

    if "v4.1" in args.vs:
        run_mirror_suite("v4.1", V41_BY_WEAPON, args.weapons, seed_base=9800)
    if "v3.3" in args.vs:
        run_mirror_suite("v3.3", V33_BY_WEAPON, args.weapons, seed_base=9900)
    if args.replays:
        run_internal_replays(args.weapons)


if __name__ == "__main__":
    main()
