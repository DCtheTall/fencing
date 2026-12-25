"""FIE Tournament & Cross-Gen Benchmark Runner for v14.1 27-Fencer Bots (9 per weapon: 8 Modern Olympians + Nedo Nadi Spoiler).

Tournament format:
  - 9-fencer Group Stage (36 bouts/weapon, authentic Olympic handedness & heights)
  - 9-fencer Direct Elimination: #8 vs #9 Play-In -> Quarterfinals (#1vW(8v9), #4v#5, #3v#6, #2v#7) -> Semifinals -> Gold & Bronze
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
from bots.fie_tournament_v13_3 import V133_BY_WEAPON
from bots.fie_tournament_v13_2 import V132_BY_WEAPON
from bots.fie_tournament_v13_1 import V131_BY_WEAPON
from bots.fie_tournament_v12_4 import V124_BY_WEAPON
from bots.fie_tournament_v12_3 import V123_BY_WEAPON
from bots.fie_tournament_v12_2 import V122_BY_WEAPON
from bots.fie_tournament_v12_1 import V121_BY_WEAPON
from bots.fie_tournament_v12 import V12_BY_WEAPON
from bots.fie_tournament_v11_4 import V114_BY_WEAPON
from bots.fie_tournament_v11_3 import V113_BY_WEAPON
from bots.fie_tournament_v11_2 import V112_BY_WEAPON
from bots.fie_tournament_v11_1 import V111_BY_WEAPON
from bots.fie_tournament_v11 import V11_BY_WEAPON
from bots.fie_tournament_v10_2 import V102_BY_WEAPON
from bots.fie_tournament_v10_1 import V101_BY_WEAPON
from bots.fie_tournament_v10 import V10_BY_WEAPON
from bots.fie_tournament_v9_2 import V92_BY_WEAPON
from bots.fie_tournament_v7 import V7_BY_WEAPON
from bots.epee_v14_1 import ALL_EPEE_V141_BOTS as EPEE_V141_BOTS
from bots.foil_v14_1 import ALL_FOIL_V141_BOTS as FOIL_V141_BOTS
from bots.sabre_v14_1 import ALL_SABRE_V141_BOTS as SABRE_V141_BOTS

V141_BY_WEAPON = {"epee": EPEE_V141_BOTS, "foil": FOIL_V141_BOTS, "sabre": SABRE_V141_BOTS}
POULE_BASE_SEEDS = {"epee": 27001, "foil": 27101, "sabre": 27201}

OLYMPIC_HEIGHTS = {
    # Epee (9)
    "KanoBot": 1.73, "BorelBot": 1.96, "LimardoBot": 1.79, "CannoneBot": 1.80,
    "KongBot": 1.78, "ParkBot": 1.77, "MalloBot": 1.83, "SiklosiBot": 1.94, "NadiBot": 1.88,
    # Foil (9)
    "FoconiBot": 1.74, "CheungBot": 1.93, "KieferBot": 1.66, "ChoupenitchBot": 1.94,
    "BianchiBot": 1.78, "MassialasBot": 1.89, "ErrigoBot": 1.80, "ShikineBot": 1.74,
    # Sabre (9)
    "OhBot": 1.92, "SzilagyiBot": 1.80, "BazadzeBot": 1.86, "DershwitzBot": 1.83,
    "HeathcockBot": 1.85, "SameleBot": 1.93, "ApithyBot": 1.78, "KharlanBot": 1.73,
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
    replay_subdir: str = "v12",
    tag_prefix: str = "V114_GRP",
) -> dict[str, list[str]]:
    """9-Fencer single round-robin group stage (36 bouts/weapon using authentic Olympic handedness)."""
    seed_orders: dict[str, list[str]] = {}
    for weapon in weapons:
        bots = V141_BY_WEAPON[weapon]
        base_seed = POULE_BASE_SEEDS[weapon] + 600
        out_dir = os.path.join(_PY_ROOT, "..", "replays", replay_subdir, weapon)
        if save_replays:
            os.makedirs(out_dir, exist_ok=True)
        standings = {c.name: [0, 0, 0, 0] for c in bots}
        print(f"\n==================== {weapon.upper()} v14.1 9-FENCER GROUP STAGE ({score_limit}-Touch, {height_mode}, {blade_segments}-seg) ====================")
        pair_idx = 0
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                pair_idx += 1
                a = _apply_height_mode(bots[i](), height_mode)
                b = _apply_height_mode(bots[j](), height_mode)
                if (not a.loadout.left_handed) and b.loadout.left_handed:
                    a, b = b, a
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
                    blade_segments=blade_segments, max_actions_per_sec=max_aps, replay_path=rpath, fleche_enabled=False, en_garde_v2_enabled=True, offhand_v2_enabled=True,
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
        print(f"  --- {weapon.upper()} v14.1 Group Stage Standings ---")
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
    """9-Fencer FIE Direct Elimination (#8 vs #9 Play-In -> QF -> SF -> Gold & Bronze)."""
    bots = V141_BY_WEAPON[weapon]
    base_seed = POULE_BASE_SEEDS[weapon]
    by_name = {c.name: c for c in bots}
    seeds = [by_name[n] for n in seed_order[:9]]
    s1, s2, s3, s4, s5, s6, s7, s8, s9 = seeds
    out_dir = os.path.join(_PY_ROOT, "..", "replays", "v14_1", weapon)
    if save_replays:
        os.makedirs(out_dir, exist_ok=True)

    def bout(a_cls: type, b_cls: type, label: str, tag_file: str, seed: int) -> tuple[type, type]:
        a = _apply_height_mode(a_cls(), height_mode)
        b = _apply_height_mode(b_cls(), height_mode)
        if (not a.loadout.left_handed) and b.loadout.left_handed:
            a, b = b, a
            a_cls, b_cls = b_cls, a_cls
        h_tag = ("L" if a.loadout.left_handed else "R") + "v" + ("L" if b.loadout.left_handed else "R")
        rpath = (
            os.path.join(out_dir, f"DE_V141_{tag_file}_{a.name}_{a.loadout.height_m:.2f}m_vs_{b.name}_{b.loadout.height_m:.2f}m_{h_tag}_s{seed}.replay.json")
            if save_replays
            else None
        )
        res = run_match(
            a, b, seed=seed, score_limit=15, bout_duration_secs=540.0,
            max_ticks=36000, blade_segments=blade_segments, max_actions_per_sec=max_aps, replay_path=rpath, fleche_enabled=False, en_garde_v2_enabled=True, offhand_v2_enabled=True,
        )
        p1, p2 = res.score_p1, res.score_p2
        winner, loser = (a_cls, b_cls) if p1 >= p2 else (b_cls, a_cls)
        print(
            f"  [{label:14s}] {a.name:15s}({a.loadout.height_m:.2f}m) {p1:2d} - {p2:2d} "
            f"{b.name:15s}({b.loadout.height_m:.2f}m) | Winner: {winner.name:15s} | t={res.ticks/60:5.1f}s"
        )
        return winner, loser

    print(f"\n==================== {weapon.upper()} v14.1 9-FENCER DIRECT ELIMINATION (Play-In + 3 Rounds, 15-Touch, {height_mode}) ====================")
    w_pi, _ = bout(s8, s9, "PLAY-IN (#8v#9)", "PLAYIN", base_seed + 500)
    w_qf1, _ = bout(s1, w_pi, "QF1 (#1vPI)", "QF1", base_seed + 501)
    w_qf2, _ = bout(s4, s5, "QF2 (#4v#5)", "QF2", base_seed + 502)
    w_qf3, _ = bout(s3, s6, "QF3 (#3v#6)", "QF3", base_seed + 503)
    w_qf4, _ = bout(s2, s7, "QF4 (#2v#7)", "QF4", base_seed + 504)
    w_sf1, l_sf1 = bout(w_qf1, w_qf2, "SF1 (QF1vQF2)", "SF1", base_seed + 505)
    w_sf2, l_sf2 = bout(w_qf3, w_qf4, "SF2 (QF3vQF4)", "SF2", base_seed + 506)
    gold, silver = bout(w_sf1, w_sf2, "GOLD FINAL", "GOLD", base_seed + 507)
    bronze, fourth = bout(l_sf1, l_sf2, "BRONZE BOUT", "BRONZE", base_seed + 508)
    print(f"\n  {weapon.upper()} v14.1 PODIUM: 1. {gold.name} (GOLD) | 2. {silver.name} (SILVER) | 3. {bronze.name} (BRONZE) | 4. {fourth.name}")


def run_mirror_suite(
    opp_label: str,
    opp_map: dict[str, list[type]],
    weapons: list[str],
    seed_base: int,
    blade_segments: int = 8,
    height_mode: str = "olympic",
    save_replays: bool = False,
    score_limit: int = 15,
    fair_2d: bool = False,
    high_fleche_cost: bool = True,
) -> tuple[int, int, int]:
    """Compare v14.1's Olympians head-to-head against prior generations."""
    tot_w = tot_l = tot_t = tot_ts = tot_tr = 0
    mode_tag = "FAIR-2D" if fair_2d else "NATIVE"
    fc_tag = "NEW-FLECHE(0.090)" if high_fleche_cost else "OLD-FLECHE(0.048)"
    print(f"\n==================== v14.1 vs {opp_label} {score_limit}-TOUCH MIRRORS ({mode_tag}, {fc_tag}, {height_mode}, {blade_segments}-seg) ====================")
    for w_idx, weapon in enumerate(weapons):
        w_w = w_l = w_t = w_ts = w_tr = 0
        n_cmp = min(len(V141_BY_WEAPON[weapon]), len(opp_map[weapon]))
        print(f"\n--- {weapon.upper()} (v14.1 vs {opp_label}, {mode_tag}, {n_cmp} bots) ---")
        for b_idx, (c_new, c_old) in enumerate(zip(V141_BY_WEAPON[weapon][:n_cmp], opp_map[weapon][:n_cmp])):
            bw = bl = bt = bts = btr = 0
            for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                a = _apply_height_mode(c_new(left_handed=False), height_mode)
                b = _apply_height_mode(c_old(left_handed=b_left), height_mode)
                if fair_2d:
                    b.perception_delay_ticks = 8
                    b.perspective_2d = True
                seed = seed_base + w_idx * 100 + b_idx * 10 + off
                res = run_match(
                    a, b, seed=seed, score_limit=score_limit, bout_duration_secs=360.0 if score_limit >= 15 else 180.0,
                    max_ticks=24000 if score_limit >= 15 else 10800, blade_segments=blade_segments, max_actions_per_sec=15, persistent_stamina=True,
                    high_fleche_cost=high_fleche_cost, fleche_enabled=False, en_garde_v2_enabled=True, offhand_v2_enabled=True,
                )
                s1, s2 = res.score_p1, res.score_p2
                bts += s1; btr += s2
                if s1 > s2: bw += 1; rt = "WIN "
                elif s2 > s1: bl += 1; rt = "LOSS"
                else: bt += 1; rt = "TIE "
                print(
                    f"  [{tag}] v14.1 {a.name:15s}({a.loadout.height_m:.2f}m) {s1:2d}-{s2:2d} "
                    f"{opp_label:5s} {b.name:18s}({b.loadout.height_m:.2f}m) | {rt} | t={res.ticks/60:5.1f}s"
                )
            w_w += bw; w_l += bl; w_t += bt; w_ts += bts; w_tr += btr
            print(f"    -> {c_new.name:15s}: {bw}-{bl}-{bt} (Ind {bts-btr:+3d})")
        tot_w += w_w; tot_l += w_l; tot_t += w_t; tot_ts += w_ts; tot_tr += w_tr
        print(f"  {weapon.upper()} SUBTOTAL vs {opp_label}: {w_w}-{w_l}-{w_t} (Ind {w_ts-w_tr:+4d})")
    print(f"\n>>> OVERALL v14.1 vs {opp_label} ({mode_tag}, {height_mode}): {tot_w}-{tot_l}-{tot_t} ({100*tot_w/max(tot_w+tot_l+tot_t,1):.1f}%, Ind {tot_ts-tot_tr:+4d}) <<<")
    return tot_w, tot_l, tot_ts - tot_tr


def main() -> None:
    p = argparse.ArgumentParser(description="v14.1 27-Fencer FIE Tournament & Cross-Generation Benchmark")
    p.add_argument("--weapons", nargs="+", default=["epee", "foil", "sabre"], choices=["epee", "foil", "sabre"])
    p.add_argument("--group-stage", action="store_true", help="Run 15-touch 9-fencer group stage (36 bouts/weapon)")
    p.add_argument("--poule-5", action="store_true", help="Run 5-touch 9-fencer FIE poule group stage")
    p.add_argument("--rr-15", action="store_true", help="Run separate 15-touch 9-fencer round-robin saved to replays/v14_1_rr15/")
    p.add_argument("--score-limit", type=int, default=15, help="Score limit for --compare mirrors (5 or 15)")
    p.add_argument("--de", action="store_true", help="Run 9-fencer FIE DE bracket (Play-In + 3 rounds, 9 bouts/weapon)")
    p.add_argument("--save-replays", action="store_true")
    p.add_argument("--blade-segments", type=int, default=8)
    p.add_argument("--height-mode", type=str, default="olympic", choices=["olympic", "default"])
    p.add_argument("--no-meta", action="store_true", help="Disable Tier-3 Meta-Transformer on v14.1 bots")
    p.add_argument("--fair-2d", action="store_true", help="Force perspective_2d=True & 133ms delay on legacy opponent during --compare")
    p.add_argument("--old-fleche-cost", action="store_true", help="Benchmark under old v12 stamina rules (high_fleche_cost=False: fleche=0.048, leap=0.030)")
    p.add_argument("--compare", type=str, default="", choices=["", "v13_3", "v13_2", "v13_1", "v12_4", "v12_3", "v12_2", "v12_1", "v12", "v11_4", "v11_3", "v11_2", "v11_1", "v11", "v10_2", "v10_1", "v10", "v9_2", "v7"])
    args = p.parse_args()

    if args.no_meta:
        for attr in ("V141_META_EPEE_CKPT", "V141_META_FOIL_CKPT", "V141_META_SABRE_CKPT"):
            setattr(tv5, attr, None)
        import bots.epee_v14_1 as _ev, bots.foil_v14_1 as _fv, bots.sabre_v14_1 as _sv
        for pkg in (_ev, _fv, _sv):
            for mod_name in list(sys.modules):
                if mod_name.startswith(pkg.__name__ + "."):
                    m = sys.modules[mod_name]
                    for attr in ("V141_META_EPEE_CKPT", "V141_META_FOIL_CKPT", "V141_META_SABRE_CKPT"):
                        if hasattr(m, attr):
                            setattr(m, attr, None)

    seed_orders: dict[str, list[str]] = {w: [c.name for c in V141_BY_WEAPON[w]] for w in args.weapons}
    if args.poule_5:
        seed_orders = run_group_stage(
            args.weapons, save_replays=args.save_replays, blade_segments=args.blade_segments,
            height_mode=args.height_mode, score_limit=5, replay_subdir="v14_1", tag_prefix="V141_POULE",
        )
    elif args.group_stage:
        seed_orders = run_group_stage(
            args.weapons, save_replays=args.save_replays, blade_segments=args.blade_segments,
            height_mode=args.height_mode, score_limit=15, replay_subdir="v14_1", tag_prefix="V141_GRP",
        )
    if args.de:
        for w in args.weapons:
            run_de(w, seed_orders[w], save_replays=args.save_replays, blade_segments=args.blade_segments, height_mode=args.height_mode)
    if args.rr_15:
        run_group_stage(
            args.weapons, save_replays=args.save_replays, blade_segments=args.blade_segments,
            height_mode=args.height_mode, score_limit=15, replay_subdir="v14_1_rr15", tag_prefix="V141_RR15",
        )
    if args.compare:
        comp_map = {
            "v13_3": ("v13.3", V133_BY_WEAPON, 91330),
            "v13_2": ("v13.2", V132_BY_WEAPON, 91320),
            "v13_1": ("v13.1", V131_BY_WEAPON, 91310),
            "v12_4": ("v12.4", V124_BY_WEAPON, 91240),
            "v12_3": ("v12.3", V123_BY_WEAPON, 91230),
            "v12_2": ("v12.2", V122_BY_WEAPON, 91220),
            "v12_1": ("v12.1", V121_BY_WEAPON, 91210),
            "v12": ("v12", V12_BY_WEAPON, 91200),
            "v11_4": ("v11.4", V114_BY_WEAPON, 91140),
            "v11_3": ("v11.3", V113_BY_WEAPON, 91130),
            "v11_2": ("v11.2", V112_BY_WEAPON, 91120),
            "v11_1": ("v11.1", V111_BY_WEAPON, 91110),
            "v11": ("v11", V11_BY_WEAPON, 91100),
            "v10_2": ("v10.2", V102_BY_WEAPON, 91020),
            "v10_1": ("v10.1", V101_BY_WEAPON, 91010),
            "v10": ("v10", V10_BY_WEAPON, 91000),
            "v9_2": ("v9.2", V92_BY_WEAPON, 90920),
            "v7": ("v7", V7_BY_WEAPON, 90700),
        }
        lbl, omap, sbase = comp_map[args.compare]
        run_mirror_suite(
            lbl, omap, args.weapons, seed_base=sbase, blade_segments=args.blade_segments,
            height_mode=args.height_mode, save_replays=args.save_replays, score_limit=args.score_limit, fair_2d=args.fair_2d,
            high_fleche_cost=not args.old_fleche_cost,
        )


if __name__ == "__main__":
    main()
