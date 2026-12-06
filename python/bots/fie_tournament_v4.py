"""FIE Tournament & Scouting Runner for v4 Bots (Group A Neural Footwork Skills Edition)."""

from __future__ import annotations

import argparse
import os
import sys

_PY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

from fencing_sdk.eval.arena import run_match
from bots.epee_v4 import ALL_EPEE_V2_BOTS as EPEE_V4_BOTS
from bots.foil_v4 import ALL_FOIL_V2_BOTS as FOIL_V4_BOTS
from bots.sabre_v4 import ALL_SABRE_V2_BOTS as SABRE_V4_BOTS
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

WEAPON_BOTS = {
    "epee": (EPEE_V4_BOTS, 8501),
    "foil": (FOIL_V4_BOTS, 8601),
    "sabre": (SABRE_V4_BOTS, 8701),
}

WEAPON_V33_BOTS = {
    "epee": EPEE_V33_BOTS,
    "foil": FOIL_V33_BOTS,
    "sabre": SABRE_V33_BOTS,
}


def run_preseason(
    weapon: str,
    bot_name: str,
    bouts: int = 6,
    seed_start: int = 8400,
    score_limit: int = 10,
    max_aps: int = 15,
    include_mirror: bool = False,
) -> None:
    """Phase 0 Pre-Season: pits `v4` bot against `v3.3` field (and optional `v3.3` mirror)."""
    v4_bots, _ = WEAPON_BOTS[weapon]
    v33_bots = WEAPON_V33_BOTS[weapon]
    v4_by_name = {c.name: c for c in v4_bots}
    v33_by_name = {c.name: c for c in v33_bots}
    if bot_name not in v4_by_name:
        raise SystemExit(f"Unknown bot {bot_name} for {weapon}.")

    v4_cls = v4_by_name[bot_name]
    v33_self = v33_by_name[bot_name]
    opponents = [c for c in v33_bots if c.name != bot_name]
    if include_mirror:
        opponents.append(v33_self)

    def eval_candidate(cand_cls: type, label: str) -> tuple[int, int, int, int, int]:
        w = l = t = ts = tr = 0
        for k in range(bouts):
            opp_cls = opponents[k % len(opponents)]
            b_left = (k // len(opponents)) % 2 == 1
            tag = "RvL" if b_left else "RvR"
            a = cand_cls(left_handed=False)
            b = opp_cls(left_handed=b_left)
            res = run_match(
                a, b,
                seed=seed_start + k,
                score_limit=score_limit,
                bout_duration_secs=360.0,
                max_ticks=24000,
                blade_segments=16,
                max_actions_per_sec=max_aps,
            )
            s1, s2 = res.score_p1, res.score_p2
            ts += s1
            tr += s2
            if s1 > s2:
                w += 1
                rt = "WIN "
            elif s2 > s1:
                l += 1
                rt = "LOSS"
            else:
                t += 1
                rt = "TIE "
            if label == "v4":
                print(f"  [{k+1:2d}/{bouts}] [{tag}] v4 {a.name:18s} {s1:2d}-{s2:2d} v3.3 {b.name:18s} | {rt} | t={res.ticks/60:5.1f}s")
        return w, l, t, ts, tr

    print(f"\n--- v4 Pre-Season: {bot_name} ({weapon}, {bouts} bouts vs v3.3, {score_limit}-touch, {max_aps} aps) ---")
    w4, l4, t4, ts4, tr4 = eval_candidate(v4_cls, "v4")
    w3, l3, t3, ts3, tr3 = eval_candidate(v33_self, "v3.3")
    ind4, ind3 = ts4 - tr4, ts3 - tr3
    print(f"  v4   Summary: W-L-T={w4}-{l4}-{t4} | TS={ts4:3d} TR={tr4:3d} Ind={ind4:+3d}")
    print(f"  v3.3 Baseline: W-L-T={w3}-{l3}-{t3} | TS={ts3:3d} TR={tr3:3d} Ind={ind3:+3d}")
    print(f"  Delta (v4 - v3.3): dWins={w4-w3:+d} | dInd={ind4-ind3:+d}")


def run_poules(weapon: str, max_aps: int = 15) -> None:
    bots, base_seed = WEAPON_BOTS[weapon]
    standings = {c.name: {"v": 0, "m": 0, "ts": 0, "tr": 0} for c in bots}

    print(f"\n==================== {weapon.upper()} v4 FIE POULES (5-Touch, RvR + RvL, {max_aps} aps) ====================")
    idx = 0
    for i in range(len(bots)):
        for j in range(i + 1, len(bots)):
            for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                a = bots[i](left_handed=False)
                b = bots[j](left_handed=b_left)
                seed = base_seed + off + idx
                res = run_match(
                    a, b,
                    seed=seed,
                    score_limit=5,
                    bout_duration_secs=180.0,
                    max_ticks=10800,
                    blade_segments=16,
                    max_actions_per_sec=max_aps,
                )
                s1, s2 = res.score_p1, res.score_p2
                standings[a.name]["m"] += 1
                standings[b.name]["m"] += 1
                standings[a.name]["ts"] += s1
                standings[a.name]["tr"] += s2
                standings[b.name]["ts"] += s2
                standings[b.name]["tr"] += s1
                if s1 > s2:
                    standings[a.name]["v"] += 1
                    w = a.name
                elif s2 > s1:
                    standings[b.name]["v"] += 1
                    w = b.name
                else:
                    w = "TIE"
                print(
                    f"  [{tag}] {a.name:18s} {s1:2d}-{s2:2d} {b.name:18s} | "
                    f"W={w:18s} | t={res.ticks/60:5.1f}s | s={seed}"
                )
            idx += 1

    print(f"\n  {weapon.upper()} v4 POULE SEEDING (FIE V/M -> Indicator -> TS):")
    ranked = sorted(
        standings.items(),
        key=lambda kv: (kv[1]["v"] / kv[1]["m"], kv[1]["ts"] - kv[1]["tr"], kv[1]["ts"]),
        reverse=True,
    )
    for rk, (nm, st) in enumerate(ranked, 1):
        vm = st["v"] / st["m"]
        ind = st["ts"] - st["tr"]
        print(f"    #{rk} {nm:18s}  V/M: {st['v']}/{st['m']} ({vm:.3f})  Ind: {ind:+3d}  TS: {st['ts']:2d}  TR: {st['tr']:2d}")


def run_sim_batch(weapon: str, bot_name: str, bouts: int, seed_start: int, score_limit: int = 10, max_aps: int = 15) -> None:
    if bouts < 4:
        raise SystemExit("Budget rule: minimum of 4 simulated bouts at a time.")
    bots, _ = WEAPON_BOTS[weapon]
    by_name = {c.name: c for c in bots}
    if bot_name not in by_name:
        raise SystemExit(f"Unknown bot {bot_name} for {weapon}.")
    target_cls = by_name[bot_name]
    opponents = [c for c in bots if c.name != bot_name]

    wins = losses = ties = ts = tr = 0
    print(f"\n--- v4 Mid-Season Batch: {bot_name} ({weapon}, {bouts} bouts, {score_limit}-touch, {max_aps} aps) ---")
    for k in range(bouts):
        opp_cls = opponents[k % len(opponents)]
        b_left = (k // len(opponents)) % 2 == 1
        tag = "RvL" if b_left else "RvR"
        a = target_cls(left_handed=False)
        b = opp_cls(left_handed=b_left)
        seed = seed_start + k
        res = run_match(
            a, b,
            seed=seed,
            score_limit=score_limit,
            bout_duration_secs=360.0,
            max_ticks=24000,
            blade_segments=16,
            max_actions_per_sec=max_aps,
        )
        s1, s2 = res.score_p1, res.score_p2
        ts += s1
        tr += s2
        if s1 > s2:
            wins += 1
            res_tag = "WIN "
        elif s2 > s1:
            losses += 1
            res_tag = "LOSS"
        else:
            ties += 1
            res_tag = "TIE "
        print(f"  [{k+1:2d}/{bouts}] [{tag}] {a.name:18s} {s1:2d}-{s2:2d} {b.name:18s} | {res_tag} | t={res.ticks/60:5.1f}s")
    print(f"  Summary: W-L-T={wins}-{losses}-{ties} | TS={ts} TR={tr} Ind={ts-tr:+d}")


def run_de(weapon: str, seed_order: list[str], max_aps: int = 15) -> None:
    bots, base_seed = WEAPON_BOTS[weapon]
    by_name = {c.name: c for c in bots}
    s1, s2, s3, s4 = [by_name[n] for n in seed_order]

    def bout(a_cls: type, b_cls: type, label: str, seed: int) -> tuple[type, type]:
        a = a_cls(left_handed=False)
        b = b_cls(left_handed=False)
        res = run_match(
            a, b,
            seed=seed,
            score_limit=15,
            bout_duration_secs=540.0,
            max_ticks=32400,
            blade_segments=16,
            max_actions_per_sec=max_aps,
        )
        p1, p2 = res.score_p1, res.score_p2
        winner, loser = (a_cls, b_cls) if p1 >= p2 else (b_cls, a_cls)
        print(
            f"  [{label:12s}] {a.name:18s} {p1:2d} - {p2:2d} {b.name:18s} | "
            f"Winner: {winner.name:18s} | t={res.ticks/60:5.1f}s"
        )
        return winner, loser

    print(f"\n==================== {weapon.upper()} v4 FIE DIRECT ELIMINATION (15-Touch, {max_aps} aps) ====================")
    w_sf1, l_sf1 = bout(s1, s4, "SF1 (#1v#4)", base_seed + 501)
    w_sf2, l_sf2 = bout(s2, s3, "SF2 (#2v#3)", base_seed + 502)
    gold, silver = bout(w_sf1, w_sf2, "GOLD FINAL", base_seed + 503)
    bronze, fourth = bout(l_sf1, l_sf2, "BRONZE BOUT", base_seed + 504)
    print(f"\n  {weapon.upper()} v4 PODIUM: 1. {gold.name} (GOLD) | 2. {silver.name} (SILVER) | 3. {bronze.name} (BRONZE) | 4. {fourth.name}")


def run_final_replays(out_rel: str, max_aps: int = 15) -> None:
    repo_root = os.path.dirname(_PY_ROOT)
    base_dir = os.path.join(repo_root, out_rel)
    for weapon, (bots, base_seed) in WEAPON_BOTS.items():
        out_dir = os.path.join(base_dir, weapon)
        os.makedirs(out_dir, exist_ok=True)
        standings = {c.name: {"wins": 0, "losses": 0, "ties": 0, "ts": 0, "tr": 0} for c in bots}
        print(f"\n==================== {weapon.upper()} v4 FINAL 15-TOUCH REPLAYS ({max_aps} aps) ====================")
        match_idx = 0
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                    a = bots[i](left_handed=False)
                    b = bots[j](left_handed=b_left)
                    seed = base_seed + 800 + off + match_idx
                    fname = f"V4_{a.name}_vs_{b.name}_{tag}_s{seed}.replay.json"
                    rpath = os.path.join(out_dir, fname)
                    res = run_match(
                        a, b,
                        seed=seed,
                        score_limit=15,
                        bout_duration_secs=540.0,
                        max_ticks=32400,
                        replay_path=rpath,
                        blade_segments=16,
                        max_actions_per_sec=max_aps,
                    )
                    s1, s2 = res.score_p1, res.score_p2
                    standings[a.name]["ts"] += s1
                    standings[a.name]["tr"] += s2
                    standings[b.name]["ts"] += s2
                    standings[b.name]["tr"] += s1
                    if s1 > s2:
                        standings[a.name]["wins"] += 1
                        standings[b.name]["losses"] += 1
                        w = a.name
                    elif s2 > s1:
                        standings[b.name]["wins"] += 1
                        standings[a.name]["losses"] += 1
                        w = b.name
                    else:
                        standings[a.name]["ties"] += 1
                        standings[b.name]["ties"] += 1
                        w = "TIE"
                    print(
                        f"  [{tag}] {a.name:18s} {s1:2d} - {s2:2d} {b.name:18s} | "
                        f"W: {w:18s} | t={res.ticks/60:5.1f}s | {fname}"
                    )
                match_idx += 1

        print(f"\n  {weapon.upper()} v4 Combined Standings (RvR + RvL):")
        ranked = sorted(
            standings.items(),
            key=lambda kv: (kv[1]["wins"], kv[1]["ts"] - kv[1]["tr"], kv[1]["ts"]),
            reverse=True,
        )
        for rk, (nm, st) in enumerate(ranked, 1):
            ind = st["ts"] - st["tr"]
            print(
                f"    {rk}. {nm:18s}  W-L-T: {st['wins']}-{st['losses']}-{st['ties']}  "
                f"TS: {st['ts']:2d}  TR: {st['tr']:2d}  Ind: {ind:+3d}"
            )


def run_cross_version_diff(max_aps: int = 15) -> None:
    """Head-to-head v4 vs v3.3 mirror & cross-field benchmark (15-touch, RvR + RvL)."""
    print(f"\n==================== CROSS-VERSION BENCHMARK: v4 vs v3.3 (15-Touch, {max_aps} aps) ====================")
    tot_w = tot_l = tot_t = tot_ts = tot_tr = 0
    for weapon, (v4_bots, base_seed) in WEAPON_BOTS.items():
        v33_by = {c.name: c for c in WEAPON_V33_BOTS[weapon]}
        print(f"\n--- {weapon.upper()} v4 vs v3.3 Mirror Matchups (RvR + RvL) ---")
        ww = wl = wt = wts = wtr = 0
        for idx, v4_cls in enumerate(v4_bots):
            v33_cls = v33_by[v4_cls.name]
            bw = bl = bt = bts = btr = 0
            for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                res = run_match(
                    v4_cls(left_handed=False),
                    v33_cls(left_handed=b_left),
                    seed=base_seed + 900 + off + idx,
                    score_limit=15,
                    bout_duration_secs=540.0,
                    max_ticks=32400,
                    blade_segments=16,
                    max_actions_per_sec=max_aps,
                )
                bts += res.score_p1
                btr += res.score_p2
                if res.score_p1 > res.score_p2:
                    bw += 1
                elif res.score_p2 > res.score_p1:
                    bl += 1
                else:
                    bt += 1
            ww += bw; wl += bl; wt += bt; wts += bts; wtr += btr
            print(f"  {v4_cls.name:18s} (v4 vs v3.3): W-L-T={bw}-{bl}-{bt} | TS={bts:2d} TR={btr:2d} Ind={bts-btr:+3d}")
        tot_w += ww; tot_l += wl; tot_t += wt; tot_ts += wts; tot_tr += wtr
        print(f"  {weapon.upper()} Total: W-L-T={ww}-{wl}-{wt} | Ind={wts-wtr:+d}")
    print(f"\nOVERALL v4 vs v3.3 Mirror: W-L-T={tot_w}-{tot_l}-{tot_t} ({tot_w/max(1,tot_w+tot_l+tot_t)*100:.1f}%) | Ind={tot_ts-tot_tr:+d}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("preseason")
    p_pre.add_argument("--weapon", required=True, choices=["epee", "foil", "sabre"])
    p_pre.add_argument("--bot", required=True)
    p_pre.add_argument("--bouts", type=int, default=6)
    p_pre.add_argument("--seed", type=int, default=8400)
    p_pre.add_argument("--score-limit", type=int, default=10)
    p_pre.add_argument("--max-aps", type=int, default=15)
    p_pre.add_argument("--include-mirror", action="store_true")

    p_poules = sub.add_parser("poules")
    p_poules.add_argument("--weapon", required=True, choices=["epee", "foil", "sabre"])
    p_poules.add_argument("--max-aps", type=int, default=15)

    p_sim = sub.add_parser("sim")
    p_sim.add_argument("--weapon", required=True, choices=["epee", "foil", "sabre"])
    p_sim.add_argument("--bot", required=True)
    p_sim.add_argument("--bouts", type=int, required=True)
    p_sim.add_argument("--seed", type=int, required=True)
    p_sim.add_argument("--score-limit", type=int, default=10)
    p_sim.add_argument("--max-aps", type=int, default=15)

    p_de = sub.add_parser("de")
    p_de.add_argument("--weapon", required=True, choices=["epee", "foil", "sabre"])
    p_de.add_argument("--seeds", required=True)
    p_de.add_argument("--max-aps", type=int, default=15)

    p_rep = sub.add_parser("replays")
    p_rep.add_argument("--out", default="replays/v4")
    p_rep.add_argument("--max-aps", type=int, default=15)

    p_diff = sub.add_parser("diff")
    p_diff.add_argument("--max-aps", type=int, default=15)

    args = parser.parse_args()
    if args.cmd == "preseason":
        run_preseason(args.weapon, args.bot, args.bouts, args.seed, args.score_limit, args.max_aps, args.include_mirror)
    elif args.cmd == "poules":
        run_poules(args.weapon, args.max_aps)
    elif args.cmd == "sim":
        run_sim_batch(args.weapon, args.bot, args.bouts, args.seed, args.score_limit, args.max_aps)
    elif args.cmd == "de":
        run_de(args.weapon, [s.strip() for s in args.seeds.split(",")], args.max_aps)
    elif args.cmd == "replays":
        run_final_replays(args.out, args.max_aps)
    elif args.cmd == "diff":
        run_cross_version_diff(args.max_aps)


if __name__ == "__main__":
    main()
