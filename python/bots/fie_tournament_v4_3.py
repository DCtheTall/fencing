"""FIE Tournament Runner for v4.3 Bots (All 35 Stage-1 v1 Neural Micro-Skills, Full Neural)."""

from __future__ import annotations

import argparse
import os
import sys

_PY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

from fencing_sdk.eval.arena import run_match
from bots.epee_v4_3 import ALL_EPEE_V2_BOTS as EPEE_V43_BOTS
from bots.foil_v4_3 import ALL_FOIL_V2_BOTS as FOIL_V43_BOTS
from bots.sabre_v4_3 import ALL_SABRE_V2_BOTS as SABRE_V43_BOTS
from bots.epee_v4_2 import ALL_EPEE_V2_BOTS as EPEE_V42_BOTS
from bots.foil_v4_2 import ALL_FOIL_V2_BOTS as FOIL_V42_BOTS
from bots.sabre_v4_2 import ALL_SABRE_V2_BOTS as SABRE_V42_BOTS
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

V43_BY_WEAPON = {"epee": EPEE_V43_BOTS, "foil": FOIL_V43_BOTS, "sabre": SABRE_V43_BOTS}
V42_BY_WEAPON = {"epee": EPEE_V42_BOTS, "foil": FOIL_V42_BOTS, "sabre": SABRE_V42_BOTS}
V33_BY_WEAPON = {"epee": EPEE_V33_BOTS, "foil": FOIL_V33_BOTS, "sabre": SABRE_V33_BOTS}


def run_mirror_suite(opp_label: str, opp_map: dict[str, list[type]], weapons: list[str], seed_base: int = 10800) -> None:
    tot_w = tot_l = tot_t = tot_ts = tot_tr = 0
    print(f"\n==================== v4.3 vs {opp_label} 15-TOUCH MIRRORS (15 aps) ====================")
    for w_idx, weapon in enumerate(weapons):
        w_w = w_l = w_t = w_ts = w_tr = 0
        print(f"\n--- {weapon.upper()} (v4.3 vs {opp_label}) ---")
        for b_idx, (c_new, c_old) in enumerate(zip(V43_BY_WEAPON[weapon], opp_map[weapon])):
            bw = bl = bt = bts = btr = 0
            for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                a = c_new(left_handed=False); b = c_old(left_handed=b_left)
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
                print(f"  [{tag}] v4.3 {a.name:18s} {s1:2d}-{s2:2d} {opp_label:4s} {b.name:18s} | {rt} | t={res.ticks/60:5.1f}s")
            w_w += bw; w_l += bl; w_t += bt; w_ts += bts; w_tr += btr
            print(f"    -> {c_new.name:18s}: {bw}-{bl}-{bt} | Ind={bts-btr:+3d}")
        tot_w += w_w; tot_l += w_l; tot_t += w_t; tot_ts += w_ts; tot_tr += w_tr
        print(f"  [{weapon.upper()} TOTAL] W-L-T={w_w}-{w_l}-{w_t} | TS={w_ts} TR={w_tr} Ind={w_ts-w_tr:+3d}")
    print(f"\n=== OVERALL v4.3 vs {opp_label}: W-L-T={tot_w}-{tot_l}-{tot_t} ({100*tot_w/max(tot_w+tot_l+tot_t,1):.1f}%) | TS={tot_ts} TR={tot_tr} Ind={tot_ts-tot_tr:+3d} ===")


POULE_BASE_SEEDS = {"epee": 11001, "foil": 11101, "sabre": 11201}


def run_poules(weapons: list[str], max_aps: int = 15) -> dict[str, list[str]]:
    """4-fencer FIE Poules (5-touch, RvR + RvL) to seed DE bracket."""
    seedings: dict[str, list[str]] = {}
    for weapon in weapons:
        bots = V43_BY_WEAPON[weapon]
        base_seed = POULE_BASE_SEEDS[weapon]
        standings = {c.name: {"v": 0, "m": 0, "ts": 0, "tr": 0} for c in bots}
        print(f"\n==================== {weapon.upper()} v4.3 FIE POULES (5-Touch, RvR + RvL, {max_aps} aps) ====================")
        idx = 0
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                    a = bots[i](left_handed=False)
                    b = bots[j](left_handed=b_left)
                    seed = base_seed + off + idx
                    res = run_match(
                        a, b, seed=seed, score_limit=5, bout_duration_secs=180.0,
                        max_ticks=10800, blade_segments=16, max_actions_per_sec=max_aps,
                    )
                    s1, s2 = res.score_p1, res.score_p2
                    standings[a.name]["m"] += 1; standings[b.name]["m"] += 1
                    standings[a.name]["ts"] += s1; standings[a.name]["tr"] += s2
                    standings[b.name]["ts"] += s2; standings[b.name]["tr"] += s1
                    if s1 > s2:
                        standings[a.name]["v"] += 1; w = a.name
                    elif s2 > s1:
                        standings[b.name]["v"] += 1; w = b.name
                    else:
                        w = "TIE"
                    print(f"  [{tag}] {a.name:18s} {s1:2d}-{s2:2d} {b.name:18s} | W={w:18s} | t={res.ticks/60:5.1f}s | s={seed}")
                idx += 1
        ranked = sorted(
            standings.items(),
            key=lambda kv: (kv[1]["v"] / kv[1]["m"], kv[1]["ts"] - kv[1]["tr"], kv[1]["ts"]),
            reverse=True,
        )
        print(f"\n  {weapon.upper()} v4.3 POULE SEEDING (FIE V/M -> Indicator -> TS):")
        for rk, (nm, st) in enumerate(ranked, 1):
            vm = st["v"] / st["m"]
            ind = st["ts"] - st["tr"]
            print(f"    #{rk} {nm:18s}  V/M: {st['v']}/{st['m']} ({vm:.3f})  Ind: {ind:+3d}  TS: {st['ts']:2d}  TR: {st['tr']:2d}")
        seedings[weapon] = [nm for nm, _ in ranked]
    return seedings


def run_sim_batch(weapon: str, bot_name: str, bouts: int, seed_start: int, score_limit: int = 10, max_aps: int = 15) -> None:
    if bouts < 4:
        raise SystemExit("Budget rule: minimum of 4 simulated bouts at a time.")
    bots = V43_BY_WEAPON[weapon]
    by_name = {c.name: c for c in bots}
    target_cls = by_name[bot_name]
    opponents = [c for c in bots if c.name != bot_name]
    wins = losses = ties = ts = tr = 0
    print(f"\n--- v4.3 Mid-Season Batch: {bot_name} ({weapon}, {bouts} bouts, {score_limit}-touch, {max_aps} aps) ---")
    for k in range(bouts):
        opp_cls = opponents[k % len(opponents)]
        b_left = (k // len(opponents)) % 2 == 1
        tag = "RvL" if b_left else "RvR"
        a = target_cls(left_handed=False); b = opp_cls(left_handed=b_left)
        res = run_match(
            a, b, seed=seed_start + k, score_limit=score_limit,
            bout_duration_secs=360.0, max_ticks=24000, blade_segments=16, max_actions_per_sec=max_aps,
        )
        s1, s2 = res.score_p1, res.score_p2
        ts += s1; tr += s2
        if s1 > s2: wins += 1; rt = "WIN "
        elif s2 > s1: losses += 1; rt = "LOSS"
        else: ties += 1; rt = "TIE "
        print(f"  [{k+1:2d}/{bouts}] [{tag}] {a.name:18s} {s1:2d}-{s2:2d} {b.name:18s} | {rt} | t={res.ticks/60:5.1f}s")
    print(f"  Summary: W-L-T={wins}-{losses}-{ties} | TS={ts} TR={tr} Ind={ts-tr:+d}")


def run_de(weapon: str, seed_order: list[str], save_replays: bool = False, max_aps: int = 15) -> None:
    bots = V43_BY_WEAPON[weapon]
    base_seed = POULE_BASE_SEEDS[weapon]
    by_name = {c.name: c for c in bots}
    s1, s2, s3, s4 = [by_name[n] for n in seed_order]
    out_dir = os.path.join(_PY_ROOT, "..", "replays", "v4_3", weapon)
    if save_replays:
        os.makedirs(out_dir, exist_ok=True)

    def bout(a_cls: type, b_cls: type, label: str, tag_file: str, seed: int) -> tuple[type, type]:
        a = a_cls(left_handed=False); b = b_cls(left_handed=False)
        rpath = os.path.join(out_dir, f"DE_V4_3_{tag_file}_{a.name}_vs_{b.name}_s{seed}.replay.json") if save_replays else None
        res = run_match(
            a, b, seed=seed, score_limit=15, bout_duration_secs=540.0,
            max_ticks=36000, blade_segments=16, max_actions_per_sec=max_aps, replay_path=rpath,
        )
        p1, p2 = res.score_p1, res.score_p2
        winner, loser = (a_cls, b_cls) if p1 >= p2 else (b_cls, a_cls)
        print(f"  [{label:12s}] {a.name:18s} {p1:2d} - {p2:2d} {b.name:18s} | Winner: {winner.name:18s} | t={res.ticks/60:5.1f}s")
        return winner, loser

    print(f"\n==================== {weapon.upper()} v4.3 FIE DIRECT ELIMINATION (15-Touch, {max_aps} aps) ====================")
    w_sf1, l_sf1 = bout(s1, s4, "SF1 (#1v#4)", "SF1", base_seed + 501)
    w_sf2, l_sf2 = bout(s2, s3, "SF2 (#2v#3)", "SF2", base_seed + 502)
    gold, silver = bout(w_sf1, w_sf2, "GOLD FINAL", "GOLD", base_seed + 503)
    bronze, fourth = bout(l_sf1, l_sf2, "BRONZE BOUT", "BRONZE", base_seed + 504)
    print(f"\n  {weapon.upper()} v4.3 PODIUM: 1. {gold.name} (GOLD) | 2. {silver.name} (SILVER) | 3. {bronze.name} (BRONZE) | 4. {fourth.name}")


def run_internal_replays(weapons: list[str]) -> None:
    seed_starts = {"epee": 11100, "foil": 11200, "sabre": 11300}
    for weapon in weapons:
        bots = V43_BY_WEAPON[weapon]
        out_dir = os.path.join(_PY_ROOT, "..", "replays", "v4_3", weapon)
        os.makedirs(out_dir, exist_ok=True)
        st = {c.name: {"v": 0, "m": 0, "ts": 0, "tr": 0} for c in bots}
        idx = 1
        print(f"\n=== {weapon.upper()} v4.3 ROUND-ROBIN (15-touch, RvR + RvL) ===")
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                    seed = seed_starts[weapon] + off + idx
                    a = bots[i](left_handed=False); b = bots[j](left_handed=b_left)
                    rpath = os.path.join(out_dir, f"V4_3_{a.name}_vs_{b.name}_{tag}_s{seed}.replay.json")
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
    parser = argparse.ArgumentParser(description="Run v4.3 (35 v1 skills, full neural) tournament & replays.")
    parser.add_argument("--weapons", nargs="+", default=["epee", "foil", "sabre"])
    parser.add_argument("--poules", action="store_true")
    parser.add_argument("--sim", nargs=4, metavar=("WEAPON", "BOT", "BOUTS", "SEED"))
    parser.add_argument("--de", nargs=2, metavar=("WEAPON", "SEEDS_CSV"))
    parser.add_argument("--de-replays", action="store_true")
    parser.add_argument("--vs", nargs="+", default=[], choices=["v4.2", "v3.3"])
    parser.add_argument("--replays", action="store_true")
    args = parser.parse_args()

    if args.poules:
        run_poules(args.weapons)
    if args.sim:
        run_sim_batch(args.sim[0], args.sim[1], int(args.sim[2]), int(args.sim[3]))
    if args.de:
        run_de(args.de[0], [s.strip() for s in args.de[1].split(",")], save_replays=args.de_replays)
    if "v4.2" in args.vs:
        run_mirror_suite("v4.2", V42_BY_WEAPON, args.weapons, seed_base=10800)
    if "v3.3" in args.vs:
        run_mirror_suite("v3.3", V33_BY_WEAPON, args.weapons, seed_base=10900)
    if args.replays:
        run_internal_replays(args.weapons)


if __name__ == "__main__":
    main()
