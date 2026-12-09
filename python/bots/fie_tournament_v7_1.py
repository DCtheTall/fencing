"""FIE Tournament Runner for v7.1 3-Tier Meta+Tactics Transformer Bots (Olympic Variable Heights + v7.1 Stage-1.5 Skills + Stage-2.2 PFSP League)."""

from __future__ import annotations

import argparse
from dataclasses import replace as dc_replace
import os
import sys

_PY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

from fencing_sdk.eval.arena import run_match
from bots.fie_tournament_v5_2 import V5_BY_WEAPON as V52_BY_WEAPON
from bots.fie_tournament_v4_5 import V45_BY_WEAPON
from bots.fie_tournament_v4_4 import (
    V44_BY_WEAPON,
    V42_BY_WEAPON,
    V33_BY_WEAPON,
    POULE_ROUNDS,
    run_profiled_bout,
)
from bots.epee_v7_1 import ALL_EPEE_V2_BOTS as EPEE_V71_BOTS
from bots.foil_v7_1 import ALL_FOIL_V2_BOTS as FOIL_V71_BOTS
from bots.sabre_v7_1 import ALL_SABRE_V2_BOTS as SABRE_V71_BOTS

V71_BY_WEAPON = {"epee": EPEE_V71_BOTS, "foil": FOIL_V71_BOTS, "sabre": SABRE_V71_BOTS}
POULE_BASE_SEEDS = {"epee": 19001, "foil": 19101, "sabre": 19201}

OLYMPIC_HEIGHTS = {
    "HandSniperBot": 1.73,
    "PriseDeFerBot": 1.96,
    "FootTouchBot": 1.79,
    "FlecheFlickerBot": 1.80,
    "PointControlBot": 1.74,
    "DynamicFlickerBot": 1.93,
    "InFighterBot": 1.66,
    "AbsenceBaiterBot": 1.94,
    "OffTheLineBot": 1.92,
    "PullShortBot": 1.80,
    "BoxParryBot": 1.86,
    "SkyHookBot": 1.83,
}


def _apply_height_mode(bot, height_mode: str):
    if height_mode == "default":
        bot.loadout = dc_replace(bot.loadout, height_m=1.80)
    elif height_mode == "olympic":
        h = OLYMPIC_HEIGHTS.get(bot.name, 1.80)
        bot.loadout = dc_replace(bot.loadout, height_m=h)
    return bot


def run_poule_round(
    weapons: list[str],
    round_num: int,
    max_aps: int = 15,
    blade_segments: int = 8,
    height_mode: str = "olympic",
    save_replays: bool = False,
    show_telemetry: bool = True,
) -> None:
    pairs = POULE_ROUNDS[round_num - 1]
    for weapon in weapons:
        bots = V71_BY_WEAPON[weapon]
        base_seed = POULE_BASE_SEEDS[weapon]
        bot_tel: dict[str, dict[str, list[int]]] = {c.name: {} for c in bots}
        out_dir = os.path.join(_PY_ROOT, "..", "replays", "v7_1", weapon)
        if save_replays:
            os.makedirs(out_dir, exist_ok=True)
        print(f"\n==================== {weapon.upper()} v7.1 POULE ROUND {round_num}/3 (5-Touch, {height_mode}, {blade_segments}-seg) ====================")
        for p_i, (i, j) in enumerate(pairs):
            idx = (round_num - 1) * 2 + p_i
            for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                a = _apply_height_mode(bots[i](left_handed=False), height_mode)
                b = _apply_height_mode(bots[j](left_handed=b_left), height_mode)
                seed = base_seed + off + idx
                rpath = (
                    os.path.join(out_dir, f"POULE_V6_R{round_num}_{tag}_{a.name}_{a.loadout.height_m:.2f}m_vs_{b.name}_{b.loadout.height_m:.2f}m_s{seed}.replay.json")
                    if save_replays
                    else None
                )
                if save_replays:
                    res = run_match(
                        a, b, seed=seed, score_limit=5, bout_duration_secs=180.0,
                        max_ticks=10800, blade_segments=blade_segments, max_actions_per_sec=max_aps, replay_path=rpath,
                    )
                    sa, sb = {}, {}
                else:
                    res, sa, sb = run_profiled_bout(
                        a, b, seed=seed, score_limit=5, bout_duration_secs=180.0,
                        max_ticks=10800, blade_segments=blade_segments, max_actions_per_sec=max_aps,
                    )
                for nm, sd in ((a.name, sa), (b.name, sb)):
                    for sk, vals in sd.items():
                        cur = bot_tel[nm].setdefault(sk, [0, 0, 0, 0])
                        for k in range(4):
                            cur[k] += vals[k]
                s1, s2 = res.score_p1, res.score_p2
                w = a.name if s1 > s2 else (b.name if s2 > s1 else "TIE")
                print(
                    f"  [{tag}] {a.name:18s}({a.loadout.height_m:.2f}m) {s1:2d}-{s2:2d} "
                    f"{b.name:18s}({b.loadout.height_m:.2f}m) | W={w:18s} | t={res.ticks/60:5.1f}s | s={seed}"
                )
        if show_telemetry and not save_replays:
            print(f"  --- {weapon.upper()} Round {round_num} Scouting Telemetry (triggers / scored / hit) ---")
            for c in bots:
                items = [
                    f"{k}:{v[0]}({v[2]}/{v[3]})"
                    for k, v in sorted(bot_tel[c.name].items(), key=lambda kv: -kv[1][0])
                    if k != "NONE" and (v[0] >= 1 or v[2] > 0 or v[3] > 0)
                ]
                print(f"    {c.name:18s}: " + ", ".join(items[:8]))


def run_de(
    weapon: str,
    seed_order: list[str],
    save_replays: bool = False,
    max_aps: int = 15,
    blade_segments: int = 8,
    height_mode: str = "olympic",
) -> None:
    bots = V71_BY_WEAPON[weapon]
    base_seed = POULE_BASE_SEEDS[weapon]
    by_name = {c.name: c for c in bots}
    s1, s2, s3, s4 = [by_name[n] for n in seed_order]
    out_dir = os.path.join(_PY_ROOT, "..", "replays", "v7_1", weapon)
    if save_replays:
        os.makedirs(out_dir, exist_ok=True)

    def bout(a_cls: type, b_cls: type, label: str, tag_file: str, seed: int) -> tuple[type, type]:
        a = _apply_height_mode(a_cls(left_handed=False), height_mode)
        b = _apply_height_mode(b_cls(left_handed=False), height_mode)
        rpath = (
            os.path.join(out_dir, f"DE_V71_V6_{tag_file}_{a.name}_{a.loadout.height_m:.2f}m_vs_{b.name}_{b.loadout.height_m:.2f}m_s{seed}.replay.json")
            if save_replays
            else None
        )
        res = run_match(
            a, b, seed=seed, score_limit=15, bout_duration_secs=540.0,
            max_ticks=36000, blade_segments=blade_segments, max_actions_per_sec=max_aps, replay_path=rpath,
        )
        p1, p2 = res.score_p1, res.score_p2
        winner, loser = (a_cls, b_cls) if p1 >= p2 else (b_cls, a_cls)
        print(
            f"  [{label:12s}] {a.name:18s}({a.loadout.height_m:.2f}m) {p1:2d} - {p2:2d} "
            f"{b.name:18s}({b.loadout.height_m:.2f}m) | Winner: {winner.name:18s} | t={res.ticks/60:5.1f}s"
        )
        return winner, loser

    print(f"\n==================== {weapon.upper()} v7.1 FIE DIRECT ELIMINATION (15-Touch, {height_mode}, {blade_segments}-seg) ====================")
    w_sf1, l_sf1 = bout(s1, s4, "SF1 (#1v#4)", "SF1", base_seed + 501)
    w_sf2, l_sf2 = bout(s2, s3, "SF2 (#2v#3)", "SF2", base_seed + 502)
    gold, silver = bout(w_sf1, w_sf2, "GOLD FINAL", "GOLD", base_seed + 503)
    bronze, fourth = bout(l_sf1, l_sf2, "BRONZE BOUT", "BRONZE", base_seed + 504)
    print(f"\n  {weapon.upper()} v7.1 PODIUM: 1. {gold.name} (GOLD) | 2. {silver.name} (SILVER) | 3. {bronze.name} (BRONZE) | 4. {fourth.name}")


def run_mirror_suite(
    opp_label: str,
    opp_map: dict[str, list[type]],
    weapons: list[str],
    seed_base: int,
    blade_segments: int = 8,
    height_mode: str = "olympic",
    save_replays: bool = False,
) -> tuple[int, int, int]:
    tot_w = tot_l = tot_t = tot_ts = tot_tr = 0
    print(f"\n==================== v7.1 vs {opp_label} 15-TOUCH MIRRORS ({height_mode}, {blade_segments}-seg) ====================")
    for w_idx, weapon in enumerate(weapons):
        w_w = w_l = w_t = w_ts = w_tr = 0
        out_dir = os.path.join(_PY_ROOT, "..", "replays", "v7_1", weapon)
        if save_replays:
            os.makedirs(out_dir, exist_ok=True)
        print(f"\n--- {weapon.upper()} (v7.1 vs {opp_label}, {height_mode}) ---")
        for b_idx, (c_new, c_old) in enumerate(zip(V71_BY_WEAPON[weapon], opp_map[weapon])):
            bw = bl = bt = bts = btr = 0
            for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                a = _apply_height_mode(c_new(left_handed=False), height_mode)
                b = _apply_height_mode(c_old(left_handed=b_left), height_mode)
                seed = seed_base + w_idx * 100 + b_idx * 10 + off
                rpath = (
                    os.path.join(out_dir, f"MIRROR_V71_vs_{opp_label}_{tag}_{a.name}_{a.loadout.height_m:.2f}m_s{seed}.replay.json")
                    if save_replays
                    else None
                )
                res = run_match(
                    a, b, seed=seed, score_limit=15, bout_duration_secs=360.0,
                    max_ticks=24000, blade_segments=blade_segments, max_actions_per_sec=15, replay_path=rpath,
                )
                s1, s2 = res.score_p1, res.score_p2
                bts += s1; btr += s2
                if s1 > s2: bw += 1; rt = "WIN "
                elif s2 > s1: bl += 1; rt = "LOSS"
                else: bt += 1; rt = "TIE "
                print(
                    f"  [{tag}] v7.1 {a.name:18s}({a.loadout.height_m:.2f}m) {s1:2d}-{s2:2d} "
                    f"{opp_label:4s} {b.name:18s}({b.loadout.height_m:.2f}m) | {rt} | t={res.ticks/60:5.1f}s"
                )
            w_w += bw; w_l += bl; w_t += bt; w_ts += bts; w_tr += btr
            print(f"    -> {c_new.name:18s}: {bw}-{bl}-{bt} (Ind {bts-btr:+3d})")
        tot_w += w_w; tot_l += w_l; tot_t += w_t; tot_ts += w_ts; tot_tr += w_tr
        print(f"  {weapon.upper()} SUBTOTAL vs {opp_label}: {w_w}-{w_l}-{w_t} (Ind {w_ts-w_tr:+4d})")
    print(f"\n>>> OVERALL v7.1 vs {opp_label} ({height_mode}): {tot_w}-{tot_l}-{tot_t} ({100*tot_w/max(tot_w+tot_l+tot_t,1):.1f}%, Ind {tot_ts-tot_tr:+4d}) <<<")
    return tot_w, tot_l, tot_ts - tot_tr


def run_round_robin_15(
    weapons: list[str],
    save_replays: bool = False,
    max_aps: int = 15,
    blade_segments: int = 8,
    height_mode: str = "olympic",
) -> dict[str, list[str]]:
    """Full 15-touch round-robin (6 pairs x RvR & RvL = 12 bouts/weapon), returning DE seed order per weapon."""
    seed_orders: dict[str, list[str]] = {}
    for weapon in weapons:
        bots = V71_BY_WEAPON[weapon]
        base_seed = POULE_BASE_SEEDS[weapon] + 400
        out_dir = os.path.join(_PY_ROOT, "..", "replays", "v7_1", weapon)
        if save_replays:
            os.makedirs(out_dir, exist_ok=True)
        standings = {c.name: [0, 0, 0, 0] for c in bots}  # W, L, TS, TR
        print(f"\n==================== {weapon.upper()} v7.1 15-TOUCH ROUND ROBIN ({height_mode}, {blade_segments}-seg) ====================")
        pair_idx = 0
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                pair_idx += 1
                for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                    a = _apply_height_mode(bots[i](left_handed=False), height_mode)
                    b = _apply_height_mode(bots[j](left_handed=b_left), height_mode)
                    seed = base_seed + off + pair_idx
                    rpath = (
                        os.path.join(out_dir, f"V71_{a.name}_vs_{b.name}_{tag}_s{seed}.replay.json")
                        if save_replays
                        else None
                    )
                    res = run_match(
                        a, b, seed=seed, score_limit=15, bout_duration_secs=540.0,
                        max_ticks=36000, blade_segments=blade_segments, max_actions_per_sec=max_aps, replay_path=rpath,
                    )
                    s1, s2 = res.score_p1, res.score_p2
                    standings[a.name][2] += s1; standings[a.name][3] += s2
                    standings[b.name][2] += s2; standings[b.name][3] += s1
                    if s1 >= s2:
                        standings[a.name][0] += 1; standings[b.name][1] += 1; w = a.name
                    else:
                        standings[b.name][0] += 1; standings[a.name][1] += 1; w = b.name
                    print(
                        f"  [{tag}] {a.name:18s}({a.loadout.height_m:.2f}m) {s1:2d}-{s2:2d} "
                        f"{b.name:18s}({b.loadout.height_m:.2f}m) | W={w:18s} | t={res.ticks/60:5.1f}s | s={seed}"
                    )
        ranked = sorted(standings.items(), key=lambda kv: (kv[1][0], kv[1][2] - kv[1][3], kv[1][2]), reverse=True)
        print(f"  --- {weapon.upper()} v7.1 Round-Robin Standings ---")
        for rk, (nm, (w, l, ts, tr)) in enumerate(ranked, 1):
            print(f"    #{rk} {nm:18s} ({OLYMPIC_HEIGHTS.get(nm, 1.80):.2f}m): {w}-{l} (Ind {ts-tr:+3d}, TS {ts})")
        seed_orders[weapon] = [nm for nm, _ in ranked]
    return seed_orders


def main() -> None:
    p = argparse.ArgumentParser(description="v7.1 FIE Tournament & Cross-Generation Benchmark")
    p.add_argument("--weapons", nargs="+", default=["epee", "foil", "sabre"], choices=["epee", "foil", "sabre"])
    p.add_argument("--poule-round", type=int, default=0, choices=[0, 1, 2, 3])
    p.add_argument("--round-robin", action="store_true", help="Run 15-touch round-robin (12 bouts/weapon) for standings & replays")
    p.add_argument("--de", action="store_true")
    p.add_argument("--save-replays", action="store_true")
    p.add_argument("--blade-segments", type=int, default=8)
    p.add_argument("--height-mode", type=str, default="olympic", choices=["olympic", "default"])
    p.add_argument("--compare", type=str, default="", choices=["", "v5_2", "v4_5", "v4_4", "v4_2", "v3_3", "all"])
    args = p.parse_args()

    rr_orders: dict[str, list[str]] = {}
    if args.poule_round in (1, 2, 3):
        run_poule_round(
            args.weapons, args.poule_round,
            blade_segments=args.blade_segments, height_mode=args.height_mode, save_replays=args.save_replays,
        )
    if args.round_robin:
        rr_orders = run_round_robin_15(
            args.weapons, save_replays=args.save_replays,
            blade_segments=args.blade_segments, height_mode=args.height_mode,
        )
    if args.de:
        for w in args.weapons:
            order = rr_orders.get(w) or [c.name for c in V71_BY_WEAPON[w]]
            run_de(w, order, save_replays=args.save_replays, blade_segments=args.blade_segments, height_mode=args.height_mode)
    if args.compare:
        suites = [
            ("v5_2", V52_BY_WEAPON, 18000),
            ("v4_5", V45_BY_WEAPON, 18500),
            ("v4_4", V44_BY_WEAPON, 19000),
            ("v4_2", V42_BY_WEAPON, 19500),
            ("v3_3", V33_BY_WEAPON, 20000),
        ]
        for lbl, omap, sb in suites:
            if args.compare in (lbl, "all"):
                run_mirror_suite(
                    lbl, omap, args.weapons, sb,
                    blade_segments=args.blade_segments, height_mode=args.height_mode,
                    save_replays=(args.save_replays and lbl == "v5_2"),
                )


if __name__ == "__main__":
    main()
