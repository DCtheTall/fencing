"""FIE Tournament & Scouting Runner for v2.1 Bots (Poules, Budgeted Sim Batches, DE, Final Replays).

Usage:
  .venv/bin/python python/bots/fie_tournament_v2_1.py poules --weapon epee
  .venv/bin/python python/bots/fie_tournament_v2_1.py sim --weapon epee --bot HandSniperBot --bouts 8 --seed 4100
  .venv/bin/python python/bots/fie_tournament_v2_1.py de --weapon epee --seeds HandSniperBot,PriseDeFerBot,FootTouchBot,FlecheFlickerBot
  .venv/bin/python python/bots/fie_tournament_v2_1.py replays --out replays/v2_1
"""

from __future__ import annotations

import argparse
import os
import sys

_PY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

from fencing_sdk.eval.arena import run_match
from bots.epee_v2_1 import ALL_EPEE_V2_BOTS as EPEE_BOTS
from bots.foil_v2_1 import ALL_FOIL_V2_BOTS as FOIL_BOTS
from bots.sabre_v2_1 import ALL_SABRE_V2_BOTS as SABRE_BOTS

WEAPON_BOTS = {
    "epee": (EPEE_BOTS, 4001),
    "foil": (FOIL_BOTS, 4101),
    "sabre": (SABRE_BOTS, 4201),
}


def run_poules(weapon: str, max_aps: int = 15) -> None:
    bots, base_seed = WEAPON_BOTS[weapon]
    standings = {c.name: {"v": 0, "m": 0, "ts": 0, "tr": 0} for c in bots}
    h2h: dict[tuple[str, str], list[str]] = {}

    print(f"\n==================== {weapon.upper()} FIE POULES (5-Touch, RvR + RvL, {max_aps} aps) ====================")
    idx = 0
    for i in range(len(bots)):
        for j in range(i + 1, len(bots)):
            for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                a = bots[i](left_handed=False)
                b = bots[j](left_handed=b_left)
                seed = base_seed + off + idx
                res = run_match(
                    a,
                    b,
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
                h2h.setdefault((a.name, b.name), []).append(f"{tag}:{s1}-{s2}({res.ticks/60:.1f}s)")
                print(
                    f"  [{tag}] {a.name:18s} {s1:2d}-{s2:2d} {b.name:18s} | "
                    f"W={w:18s} | t={res.ticks/60:5.1f}s | s={seed}"
                )
            idx += 1

    print(f"\n  {weapon.upper()} POULE SEEDING (FIE V/M -> Indicator -> TS):")
    ranked = sorted(
        standings.items(),
        key=lambda kv: (kv[1]["v"] / kv[1]["m"], kv[1]["ts"] - kv[1]["tr"], kv[1]["ts"]),
        reverse=True,
    )
    for rk, (nm, st) in enumerate(ranked, 1):
        vm = st["v"] / st["m"]
        ind = st["ts"] - st["tr"]
        print(f"    #{rk} {nm:18s}  V/M: {st['v']}/{st['m']} ({vm:.3f})  Ind: {ind:+3d}  TS: {st['ts']:2d}  TR: {st['tr']:2d}")


def run_sim_batch(weapon: str, bot_name: str, bouts: int, seed_start: int, max_aps: int = 15) -> None:
    if bouts < 4:
        raise SystemExit("Budget rule: minimum of 4 simulated bouts at a time.")
    bots, _ = WEAPON_BOTS[weapon]
    by_name = {c.name: c for c in bots}
    if bot_name not in by_name:
        raise SystemExit(f"Unknown bot {bot_name} for {weapon}. Choices: {list(by_name)}")
    target_cls = by_name[bot_name]
    opponents = [c for c in bots if c.name != bot_name]

    wins = losses = ties = ts = tr = 0
    print(f"\n--- Mid-Season Training Batch: {bot_name} ({weapon}, {bouts} bouts, 5-touch, {max_aps} aps) ---")
    for k in range(bouts):
        opp_cls = opponents[k % len(opponents)]
        b_left = (k // len(opponents)) % 2 == 1
        tag = "RvL" if b_left else "RvR"
        a = target_cls(left_handed=False)
        b = opp_cls(left_handed=b_left)
        seed = seed_start + k
        res = run_match(
            a,
            b,
            seed=seed,
            score_limit=5,
            bout_duration_secs=180.0,
            max_ticks=10800,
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
        print(f"  [{k+1:2d}/{bouts}] [{tag}] {a.name:18s} {s1}-{s2} {b.name:18s} | {res_tag} | t={res.ticks/60:5.1f}s")
    print(f"  Summary: W-L-T={wins}-{losses}-{ties} | TS={ts} TR={tr} Ind={ts-tr:+d}")


def run_de(weapon: str, seed_order: list[str], max_aps: int = 15) -> None:
    bots, base_seed = WEAPON_BOTS[weapon]
    by_name = {c.name: c for c in bots}
    s1, s2, s3, s4 = [by_name[n] for n in seed_order]

    def bout(a_cls: type, b_cls: type, label: str, seed: int) -> tuple[type, type]:
        a = a_cls(left_handed=False)
        b = b_cls(left_handed=False)
        res = run_match(
            a,
            b,
            seed=seed,
            score_limit=15,
            bout_duration_secs=540.0,
            max_ticks=36000,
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

    print(f"\n==================== {weapon.upper()} FIE DIRECT ELIMINATION (15-Touch, {max_aps} aps) ====================")
    w_sf1, l_sf1 = bout(s1, s4, "SF1 (#1v#4)", base_seed + 501)
    w_sf2, l_sf2 = bout(s2, s3, "SF2 (#2v#3)", base_seed + 502)
    gold, silver = bout(w_sf1, w_sf2, "GOLD FINAL", base_seed + 503)
    bronze, fourth = bout(l_sf1, l_sf2, "BRONZE BOUT", base_seed + 504)
    print(f"\n  {weapon.upper()} PODIUM: 1. {gold.name} (GOLD) | 2. {silver.name} (SILVER) | 3. {bronze.name} (BRONZE) | 4. {fourth.name}")


def run_final_replays(out_rel: str, max_aps: int = 15) -> None:
    repo_root = os.path.dirname(_PY_ROOT)
    base_dir = os.path.join(repo_root, out_rel)
    for weapon, (bots, base_seed) in WEAPON_BOTS.items():
        out_dir = os.path.join(base_dir, weapon)
        os.makedirs(out_dir, exist_ok=True)
        standings = {c.name: {"wins": 0, "losses": 0, "ties": 0, "ts": 0, "tr": 0} for c in bots}
        print(f"\n==================== {weapon.upper()} v2.1 FINAL 15-TOUCH REPLAYS ({max_aps} aps) ====================")
        match_idx = 0
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                    a = bots[i](left_handed=False)
                    b = bots[j](left_handed=b_left)
                    seed = base_seed + 800 + off + match_idx
                    fname = f"V21_{a.name}_vs_{b.name}_{tag}_s{seed}.replay.json"
                    rpath = os.path.join(out_dir, fname)
                    res = run_match(
                        a,
                        b,
                        seed=seed,
                        score_limit=15,
                        bout_duration_secs=540.0,
                        max_ticks=36000,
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

        print(f"\n  {weapon.upper()} v2.1 Combined Standings (RvR + RvL):")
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


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_poules = sub.add_parser("poules")
    p_poules.add_argument("--weapon", required=True, choices=["epee", "foil", "sabre"])
    p_poules.add_argument("--max-aps", type=int, default=15)

    p_sim = sub.add_parser("sim")
    p_sim.add_argument("--weapon", required=True, choices=["epee", "foil", "sabre"])
    p_sim.add_argument("--bot", required=True)
    p_sim.add_argument("--bouts", type=int, required=True)
    p_sim.add_argument("--seed", type=int, required=True)
    p_sim.add_argument("--max-aps", type=int, default=15)

    p_de = sub.add_parser("de")
    p_de.add_argument("--weapon", required=True, choices=["epee", "foil", "sabre"])
    p_de.add_argument("--seeds", required=True, help="Comma-separated 4 bot names in seed order #1..#4")
    p_de.add_argument("--max-aps", type=int, default=15)

    p_rep = sub.add_parser("replays")
    p_rep.add_argument("--out", default="replays/v2_1")
    p_rep.add_argument("--max-aps", type=int, default=15)

    args = parser.parse_args()
    if args.cmd == "poules":
        run_poules(args.weapon, args.max_aps)
    elif args.cmd == "sim":
        run_sim_batch(args.weapon, args.bot, args.bouts, args.seed, args.max_aps)
    elif args.cmd == "de":
        run_de(args.weapon, [s.strip() for s in args.seeds.split(",")], args.max_aps)
    elif args.cmd == "replays":
        run_final_replays(args.out, args.max_aps)


if __name__ == "__main__":
    main()
