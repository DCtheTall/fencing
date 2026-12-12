"""FIE Tournament & Cross-Gen Benchmark Runner for v11 24-Modern-Olympian Bots (8 per weapon).

Tournament format:
  - 8-fencer Group Stage (28 bouts/weapon, authentic Olympic handedness & heights)
  - 3 rounds of Direct Elimination (Quarterfinals #1v#8, #4v#5, #3v#6, #2v#7 -> Semifinals -> Gold & Bronze)
"""

from __future__ import annotations

import argparse
from dataclasses import replace as dc_replace
import os
import sys

_PY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

from fencing_sdk.eval.arena import run_match
import fencing_sdk.skills.tactical_v5 as tv5
from bots.fie_tournament_v10_2 import V102_BY_WEAPON
from bots.fie_tournament_v10_1 import V101_BY_WEAPON
from bots.fie_tournament_v10 import V10_BY_WEAPON
from bots.fie_tournament_v9_2 import V92_BY_WEAPON
from bots.fie_tournament_v9_1 import V91_BY_WEAPON
from bots.fie_tournament_v9 import V9_BY_WEAPON
from bots.fie_tournament_v8_2 import V82_BY_WEAPON
from bots.fie_tournament_v8_1 import V81_BY_WEAPON
from bots.fie_tournament_v8 import V8_BY_WEAPON
from bots.fie_tournament_v7_1 import V71_BY_WEAPON
from bots.fie_tournament_v7 import V7_BY_WEAPON
from bots.fie_tournament_v5_2 import V5_BY_WEAPON as V52_BY_WEAPON
from bots.fie_tournament_v4_5 import V45_BY_WEAPON
from bots.fie_tournament_v4_4 import V44_BY_WEAPON, V42_BY_WEAPON, V33_BY_WEAPON
from bots.epee_v11 import ALL_EPEE_V11_BOTS as EPEE_V11_BOTS
from bots.foil_v11 import ALL_FOIL_V11_BOTS as FOIL_V11_BOTS
from bots.sabre_v11 import ALL_SABRE_V11_BOTS as SABRE_V11_BOTS

V11_BY_WEAPON = {"epee": EPEE_V11_BOTS, "foil": FOIL_V11_BOTS, "sabre": SABRE_V11_BOTS}
POULE_BASE_SEEDS = {"epee": 25001, "foil": 25101, "sabre": 25201}

OLYMPIC_HEIGHTS = {
    # Epee (8)
    "KanoBot": 1.73, "BorelBot": 1.96, "LimardoBot": 1.79, "CannoneBot": 1.80,
    "KongBot": 1.78, "ParkBot": 1.77, "MalloBot": 1.83, "SiklosiBot": 1.94,
    # Foil (8)
    "FoconiBot": 1.74, "CheungBot": 1.93, "KieferBot": 1.66, "ChoupenitchBot": 1.94,
    "BianchiBot": 1.78, "MassialasBot": 1.89, "ErrigoBot": 1.80, "ShikineBot": 1.74,
    # Sabre (8)
    "OhBot": 1.92, "SzilagyiBot": 1.80, "BazadzeBot": 1.86, "DershwitzBot": 1.83,
    "HeathcockBot": 1.85, "SameleBot": 1.93, "ApithyBot": 1.78, "KharlanBot": 1.73,
    # Legacy names
    "HandSniperBot": 1.73, "PriseDeFerBot": 1.96, "FootTouchBot": 1.79, "FlecheFlickerBot": 1.80,
    "PointControlBot": 1.74, "DynamicFlickerBot": 1.93, "InFighterBot": 1.66, "AbsenceBaiterBot": 1.94,
    "OffTheLineBot": 1.92, "PullShortBot": 1.80, "BoxParryBot": 1.86, "SkyHookBot": 1.83,
}


def _apply_height_mode(bot, height_mode: str):
    if height_mode == "default":
        bot.loadout = dc_replace(bot.loadout, height_m=1.80)
    elif height_mode == "olympic":
        h = OLYMPIC_HEIGHTS.get(bot.name, bot.loadout.height_m)
        bot.loadout = dc_replace(bot.loadout, height_m=h)
    return bot


def run_group_stage(
    weapons: list[str],
    save_replays: bool = False,
    max_aps: int = 15,
    blade_segments: int = 8,
    height_mode: str = "olympic",
    score_limit: int = 15,
    replay_subdir: str = "v11",
    tag_prefix: str = "V101_GRP",
) -> dict[str, list[str]]:
    """8-Olympian single round-robin group stage (28 bouts/weapon using authentic Olympic handedness)."""
    seed_orders: dict[str, list[str]] = {}
    for weapon in weapons:
        bots = V11_BY_WEAPON[weapon]
        base_seed = POULE_BASE_SEEDS[weapon] + 400
        out_dir = os.path.join(_PY_ROOT, "..", "replays", replay_subdir, weapon)
        if save_replays:
            os.makedirs(out_dir, exist_ok=True)
        standings = {c.name: [0, 0, 0, 0] for c in bots}  # W, L, TS, TR
        print(f"\n==================== {weapon.upper()} v11 8-OLYMPIAN GROUP STAGE ({score_limit}-Touch, {height_mode}, {blade_segments}-seg) ====================")
        pair_idx = 0
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                pair_idx += 1
                a = _apply_height_mode(bots[i](), height_mode)
                b = _apply_height_mode(bots[j](), height_mode)
                seed = base_seed + pair_idx
                h_tag = ("L" if a.loadout.left_handed else "R") + "v" + ("L" if b.loadout.left_handed else "R")
                rpath = (
                    os.path.join(out_dir, f"{tag_prefix}_{a.name}_vs_{b.name}_{h_tag}_s{seed}.replay.json")
                    if save_replays
                    else None
                )
                res = run_match(
                    a, b, seed=seed, score_limit=score_limit, bout_duration_secs=540.0 if score_limit == 15 else 180.0,
                    max_ticks=36000 if score_limit == 15 else 10800,
                    blade_segments=blade_segments, max_actions_per_sec=max_aps, replay_path=rpath,
                )
                s1, s2 = res.score_p1, res.score_p2
                standings[a.name][2] += s1; standings[a.name][3] += s2
                standings[b.name][2] += s2; standings[b.name][3] += s1
                if s1 >= s2:
                    standings[a.name][0] += 1; standings[b.name][1] += 1; w = a.name
                else:
                    standings[b.name][0] += 1; standings[a.name][1] += 1; w = b.name
                print(
                    f"  [{h_tag}] {a.name:15s}({a.loadout.height_m:.2f}m) {s1:2d}-{s2:2d} "
                    f"{b.name:15s}({b.loadout.height_m:.2f}m) | W={w:15s} | t={res.ticks/60:5.1f}s | s={seed}"
                )
        ranked = sorted(standings.items(), key=lambda kv: (kv[1][0], kv[1][2] - kv[1][3], kv[1][2]), reverse=True)
        print(f"  --- {weapon.upper()} v11 Group Stage Standings ---")
        for rk, (nm, (w, l, ts, tr)) in enumerate(ranked, 1):
            print(f"    #{rk} {nm:15s} ({OLYMPIC_HEIGHTS.get(nm, 1.80):.2f}m): {w}-{l} (Ind {ts-tr:+3d}, TS {ts})")
        seed_orders[weapon] = [nm for nm, _ in ranked]
    return seed_orders


def run_de(
    weapon: str,
    seed_order: list[str],
    save_replays: bool = False,
    max_aps: int = 15,
    blade_segments: int = 8,
    height_mode: str = "olympic",
) -> None:
    """8-Olympian 3-Round FIE Direct Elimination (QF: #1v#8, #4v#5, #3v#6, #2v#7 -> SF -> Gold & Bronze)."""
    bots = V11_BY_WEAPON[weapon]
    base_seed = POULE_BASE_SEEDS[weapon]
    by_name = {c.name: c for c in bots}
    s1, s2, s3, s4, s5, s6, s7, s8 = [by_name[n] for n in seed_order[:8]]
    out_dir = os.path.join(_PY_ROOT, "..", "replays", "v11", weapon)
    if save_replays:
        os.makedirs(out_dir, exist_ok=True)

    def bout(a_cls: type, b_cls: type, label: str, tag_file: str, seed: int) -> tuple[type, type]:
        a = _apply_height_mode(a_cls(), height_mode)
        b = _apply_height_mode(b_cls(), height_mode)
        h_tag = ("L" if a.loadout.left_handed else "R") + "v" + ("L" if b.loadout.left_handed else "R")
        rpath = (
            os.path.join(out_dir, f"DE_V101_{tag_file}_{a.name}_{a.loadout.height_m:.2f}m_vs_{b.name}_{b.loadout.height_m:.2f}m_{h_tag}_s{seed}.replay.json")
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
            f"  [{label:14s}] {a.name:15s}({a.loadout.height_m:.2f}m) {p1:2d} - {p2:2d} "
            f"{b.name:15s}({b.loadout.height_m:.2f}m) | Winner: {winner.name:15s} | t={res.ticks/60:5.1f}s"
        )
        return winner, loser

    print(f"\n==================== {weapon.upper()} v11 8-OLYMPIAN DIRECT ELIMINATION (3 Rounds, 15-Touch, {height_mode}) ====================")
    w_qf1, _ = bout(s1, s8, "QF1 (#1v#8)", "QF1", base_seed + 501)
    w_qf2, _ = bout(s4, s5, "QF2 (#4v#5)", "QF2", base_seed + 502)
    w_qf3, _ = bout(s3, s6, "QF3 (#3v#6)", "QF3", base_seed + 503)
    w_qf4, _ = bout(s2, s7, "QF4 (#2v#7)", "QF4", base_seed + 504)
    w_sf1, l_sf1 = bout(w_qf1, w_qf2, "SF1 (QF1vQF2)", "SF1", base_seed + 505)
    w_sf2, l_sf2 = bout(w_qf3, w_qf4, "SF2 (QF3vQF4)", "SF2", base_seed + 506)
    gold, silver = bout(w_sf1, w_sf2, "GOLD FINAL", "GOLD", base_seed + 507)
    bronze, fourth = bout(l_sf1, l_sf2, "BRONZE BOUT", "BRONZE", base_seed + 508)
    print(f"\n  {weapon.upper()} v11 PODIUM: 1. {gold.name} (GOLD) | 2. {silver.name} (SILVER) | 3. {bronze.name} (BRONZE) | 4. {fourth.name}")


def run_mirror_suite(
    opp_label: str,
    opp_map: dict[str, list[type]],
    weapons: list[str],
    seed_base: int,
    blade_segments: int = 8,
    height_mode: str = "olympic",
    save_replays: bool = False,
    score_limit: int = 15,
) -> tuple[int, int, int]:
    """Compare v11 Olympians head-to-head against prior generations on exact legacy seeds."""
    tot_w = tot_l = tot_t = tot_ts = tot_tr = 0
    print(f"\n==================== v11 vs {opp_label} {score_limit}-TOUCH MIRRORS ({height_mode}, persistent_stamina=True, {blade_segments}-seg) ====================")
    for w_idx, weapon in enumerate(weapons):
        w_w = w_l = w_t = w_ts = w_tr = 0
        out_dir = os.path.join(_PY_ROOT, "..", "replays", "v11", weapon)
        if save_replays:
            os.makedirs(out_dir, exist_ok=True)
        n_cmp = min(len(V11_BY_WEAPON[weapon]), len(opp_map[weapon]))
        print(f"\n--- {weapon.upper()} (v9 vs {opp_label}, {height_mode}, {n_cmp} bots) ---")
        for b_idx, (c_new, c_old) in enumerate(zip(V11_BY_WEAPON[weapon][:n_cmp], opp_map[weapon][:n_cmp])):
            bw = bl = bt = bts = btr = 0
            for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                a = _apply_height_mode(c_new(left_handed=False), height_mode)
                b = _apply_height_mode(c_old(left_handed=b_left), height_mode)
                seed = seed_base + w_idx * 100 + b_idx * 10 + off
                rpath = (
                    os.path.join(out_dir, f"MIRROR_V10_vs_{opp_label}_{tag}_{a.name}_{a.loadout.height_m:.2f}m_s{seed}.replay.json")
                    if save_replays
                    else None
                )
                res = run_match(
                    a, b, seed=seed, score_limit=score_limit, bout_duration_secs=360.0 if score_limit >= 15 else 180.0,
                    max_ticks=24000 if score_limit >= 15 else 10800, blade_segments=blade_segments, max_actions_per_sec=15, replay_path=rpath, persistent_stamina=True,
                )
                s1, s2 = res.score_p1, res.score_p2
                bts += s1; btr += s2
                if s1 > s2: bw += 1; rt = "WIN "
                elif s2 > s1: bl += 1; rt = "LOSS"
                else: bt += 1; rt = "TIE "
                print(
                    f"  [{tag}] v11 {a.name:15s}({a.loadout.height_m:.2f}m) {s1:2d}-{s2:2d} "
                    f"{opp_label:4s} {b.name:18s}({b.loadout.height_m:.2f}m) | {rt} | t={res.ticks/60:5.1f}s"
                )
            w_w += bw; w_l += bl; w_t += bt; w_ts += bts; w_tr += btr
            print(f"    -> {c_new.name:15s}: {bw}-{bl}-{bt} (Ind {bts-btr:+3d})")
        tot_w += w_w; tot_l += w_l; tot_t += w_t; tot_ts += w_ts; tot_tr += w_tr
        print(f"  {weapon.upper()} SUBTOTAL vs {opp_label}: {w_w}-{w_l}-{w_t} (Ind {w_ts-w_tr:+4d})")
    print(f"\n>>> OVERALL v11 vs {opp_label} ({height_mode}): {tot_w}-{tot_l}-{tot_t} ({100*tot_w/max(tot_w+tot_l+tot_t,1):.1f}%, Ind {tot_ts-tot_tr:+4d}) <<<")
    return tot_w, tot_l, tot_ts - tot_tr


def main() -> None:
    p = argparse.ArgumentParser(description="v9 24-Olympian FIE Tournament & Cross-Generation Benchmark")
    p.add_argument("--weapons", nargs="+", default=["epee", "foil", "sabre"], choices=["epee", "foil", "sabre"])
    p.add_argument("--group-stage", action="store_true", help="Run 15-touch 8-Olympian group stage (28 bouts/weapon)")
    p.add_argument("--poule-5", action="store_true", help="Run 5-touch 8-Olympian FIE poule group stage")
    p.add_argument("--rr-15", action="store_true", help="Run separate 15-touch 8-Olympian round-robin saved to replays/v10_rr15/")
    p.add_argument("--score-limit", type=int, default=15, help="Score limit for --compare mirrors (5 or 15)")
    p.add_argument("--de", action="store_true", help="Run 8-Olympian 3-round FIE DE bracket (8 bouts/weapon)")
    p.add_argument("--save-replays", action="store_true")
    p.add_argument("--blade-segments", type=int, default=8)
    p.add_argument("--height-mode", type=str, default="olympic", choices=["olympic", "default"])
    p.add_argument("--no-meta", action="store_true", help="Disable Tier-3 Meta-Transformer on v11 bots")
    p.add_argument("--compare", type=str, default="", choices=["", "v10_2", "v10_1", "v10", "v9_2", "v9_1", "v9", "v8_2", "v8_1", "v8", "v7_1", "v7", "v5_2", "v4_5", "v4_4", "v4_2", "v3_3", "all", "crossgen"])
    args = p.parse_args()

    if args.no_meta:
        for attr in ("V11_META_EPEE_CKPT", "V11_META_FOIL_CKPT", "V11_META_SABRE_CKPT"):
            setattr(tv5, attr, None)
        import bots.epee_v11 as _ev81, bots.foil_v11 as _fv81, bots.sabre_v11 as _sv81
        for pkg in (_ev81, _fv81, _sv81):
            for mod_name in list(sys.modules):
                if mod_name.startswith(pkg.__name__ + "."):
                    m = sys.modules[mod_name]
                    for attr in ("V11_META_EPEE_CKPT", "V11_META_FOIL_CKPT", "V11_META_SABRE_CKPT"):
                        if hasattr(m, attr):
                            setattr(m, attr, None)

    rr_orders: dict[str, list[str]] = {}
    if args.group_stage or args.poule_5:
        rr_orders = run_group_stage(
            args.weapons, save_replays=args.save_replays,
            blade_segments=args.blade_segments, height_mode=args.height_mode,
            score_limit=5 if args.poule_5 else 15,
            replay_subdir="v11", tag_prefix="V11_POULE5" if args.poule_5 else "V11_GRP",
        )
    if args.rr_15:
        run_group_stage(
            args.weapons, save_replays=args.save_replays,
            blade_segments=args.blade_segments, height_mode=args.height_mode,
            score_limit=15, replay_subdir="v11_rr15", tag_prefix="V11_RR15",
        )
    if args.de:
        for w in args.weapons:
            order = rr_orders.get(w) or [c.name for c in V11_BY_WEAPON[w]]
            run_de(w, order, save_replays=args.save_replays, blade_segments=args.blade_segments, height_mode=args.height_mode)
    if args.compare:
        suites = [
            ("v10_2", V102_BY_WEAPON, 28500),
            ("v10_1", V101_BY_WEAPON, 27500),
            ("v10", V10_BY_WEAPON, 26500),
            ("v9_2", V92_BY_WEAPON, 25500),
            ("v9_1", V91_BY_WEAPON, 24500),
            ("v9", V9_BY_WEAPON, 23500),
            ("v8_2", V82_BY_WEAPON, 22500),
            ("v8_1", V81_BY_WEAPON, 21500),
            ("v8", V8_BY_WEAPON, 20500),
            ("v7_1", V71_BY_WEAPON, 19500),
            ("v7", V7_BY_WEAPON, 19000),
            ("v5_2", V52_BY_WEAPON, 18000),
            ("v4_5", V45_BY_WEAPON, 18500),
            ("v4_4", V44_BY_WEAPON, 19000),
            ("v4_2", V42_BY_WEAPON, 19500),
            ("v3_3", V33_BY_WEAPON, 20000),
        ]
        cg_set = {"v5_2", "v4_5", "v4_4", "v4_2", "v3_3"}
        grand_w = grand_l = grand_ind = 0
        for lbl, omap, sb in suites:
            if args.compare == lbl or (args.compare == "all") or (args.compare == "crossgen" and lbl in cg_set):
                w, l, ind = run_mirror_suite(lbl, omap, args.weapons, sb, blade_segments=args.blade_segments, height_mode=args.height_mode, save_replays=args.save_replays, score_limit=args.score_limit)
                grand_w += w; grand_l += l; grand_ind += ind
        if args.compare in ("all", "crossgen"):
            tot = max(grand_w + grand_l, 1)
            print(f"\n================ GRAND TOTAL ({args.compare}, {args.height_mode}): {grand_w}-{grand_l} ({100*grand_w/tot:.1f}%, Ind {grand_ind:+4d}) ================")


if __name__ == "__main__":
    main()
