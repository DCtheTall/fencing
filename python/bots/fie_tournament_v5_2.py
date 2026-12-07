"""FIE Tournament Runner for v5.2 Bots (24 Hierarchical Archetype Tactical RL Skills)."""

from __future__ import annotations

import argparse
import os
import sys

_PY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

from fencing_sdk.eval.arena import run_match
from bots.fie_tournament_v5_1 import V5_BY_WEAPON as V51_BY_WEAPON
from bots.fie_tournament_v5 import V5_BY_WEAPON as V50_BY_WEAPON
from bots.fie_tournament_v4_5 import V45_BY_WEAPON
from bots.fie_tournament_v4_4 import (
    V44_BY_WEAPON,
    V43_BY_WEAPON,
    V42_BY_WEAPON,
    V33_BY_WEAPON,
    POULE_ROUNDS,
    run_profiled_bout,
)
from bots.epee_v5_2 import ALL_EPEE_V2_BOTS as EPEE_V5_BOTS
from bots.foil_v5_2 import ALL_FOIL_V2_BOTS as FOIL_V5_BOTS
from bots.sabre_v5_2 import ALL_SABRE_V2_BOTS as SABRE_V5_BOTS

V5_BY_WEAPON = {"epee": EPEE_V5_BOTS, "foil": FOIL_V5_BOTS, "sabre": SABRE_V5_BOTS}
POULE_BASE_SEEDS = {"epee": 14001, "foil": 14101, "sabre": 14201}


def run_poule_round(weapons: list[str], round_num: int, max_aps: int = 15, show_telemetry: bool = True) -> None:
    pairs = POULE_ROUNDS[round_num - 1]
    for weapon in weapons:
        bots = V5_BY_WEAPON[weapon]
        base_seed = POULE_BASE_SEEDS[weapon]
        bot_tel: dict[str, dict[str, list[int]]] = {c.name: {} for c in bots}
        print(f"\n==================== {weapon.upper()} v5.2 POULE ROUND {round_num}/3 (5-Touch, RvR + RvL) ====================")
        for p_i, (i, j) in enumerate(pairs):
            idx = (round_num - 1) * 2 + p_i
            for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                a = bots[i](left_handed=False)
                b = bots[j](left_handed=b_left)
                seed = base_seed + off + idx
                res, sa, sb = run_profiled_bout(
                    a, b, seed=seed, score_limit=5, bout_duration_secs=180.0,
                    max_ticks=10800, blade_segments=16, max_actions_per_sec=max_aps,
                )
                for nm, sd in ((a.name, sa), (b.name, sb)):
                    for sk, vals in sd.items():
                        cur = bot_tel[nm].setdefault(sk, [0, 0, 0, 0])
                        for k in range(4):
                            cur[k] += vals[k]
                s1, s2 = res.score_p1, res.score_p2
                w = a.name if s1 > s2 else (b.name if s2 > s1 else "TIE")
                print(f"  [{tag}] {a.name:18s} {s1:2d}-{s2:2d} {b.name:18s} | W={w:18s} | t={res.ticks/60:5.1f}s | s={seed}")
        if show_telemetry:
            print(f"  --- {weapon.upper()} Round {round_num} Scouting Telemetry (triggers / scored / hit) ---")
            for c in bots:
                items = [
                    f"{k}:{v[0]}({v[2]}/{v[3]})"
                    for k, v in sorted(bot_tel[c.name].items(), key=lambda kv: -kv[1][0])
                    if k != "NONE" and (v[0] >= 1 or v[2] > 0 or v[3] > 0)
                ]
                print(f"    {c.name:18s}: " + ", ".join(items[:8]))


def run_de(weapon: str, seed_order: list[str], save_replays: bool = False, max_aps: int = 15) -> None:
    bots = V5_BY_WEAPON[weapon]
    base_seed = POULE_BASE_SEEDS[weapon]
    by_name = {c.name: c for c in bots}
    s1, s2, s3, s4 = [by_name[n] for n in seed_order]
    out_dir = os.path.join(_PY_ROOT, "..", "replays", "v5_2", weapon)
    if save_replays:
        os.makedirs(out_dir, exist_ok=True)

    def bout(a_cls: type, b_cls: type, label: str, tag_file: str, seed: int) -> tuple[type, type]:
        a = a_cls(left_handed=False)
        b = b_cls(left_handed=False)
        rpath = os.path.join(out_dir, f"DE_V5_2_{tag_file}_{a.name}_vs_{b.name}_s{seed}.replay.json") if save_replays else None
        res = run_match(
            a, b, seed=seed, score_limit=15, bout_duration_secs=540.0,
            max_ticks=36000, blade_segments=16, max_actions_per_sec=max_aps, replay_path=rpath,
        )
        p1, p2 = res.score_p1, res.score_p2
        winner, loser = (a_cls, b_cls) if p1 >= p2 else (b_cls, a_cls)
        print(f"  [{label:12s}] {a.name:18s} {p1:2d} - {p2:2d} {b.name:18s} | Winner: {winner.name:18s} | t={res.ticks/60:5.1f}s")
        return winner, loser

    print(f"\n==================== {weapon.upper()} v5.2 FIE DIRECT ELIMINATION (15-Touch, {max_aps} aps) ====================")
    w_sf1, l_sf1 = bout(s1, s4, "SF1 (#1v#4)", "SF1", base_seed + 501)
    w_sf2, l_sf2 = bout(s2, s3, "SF2 (#2v#3)", "SF2", base_seed + 502)
    gold, silver = bout(w_sf1, w_sf2, "GOLD FINAL", "GOLD", base_seed + 503)
    bronze, fourth = bout(l_sf1, l_sf2, "BRONZE BOUT", "BRONZE", base_seed + 504)
    print(f"\n  {weapon.upper()} v5.2 PODIUM: 1. {gold.name} (GOLD) | 2. {silver.name} (SILVER) | 3. {bronze.name} (BRONZE) | 4. {fourth.name}")


def run_mirror_suite(opp_label: str, opp_map: dict[str, list[type]], weapons: list[str], seed_base: int) -> None:
    tot_w = tot_l = tot_t = tot_ts = tot_tr = 0
    print(f"\n==================== v5.2 vs {opp_label} 15-TOUCH MIRRORS (15 aps) ====================")
    for w_idx, weapon in enumerate(weapons):
        w_w = w_l = w_t = w_ts = w_tr = 0
        print(f"\n--- {weapon.upper()} (v5.2 vs {opp_label}) ---")
        for b_idx, (c_new, c_old) in enumerate(zip(V5_BY_WEAPON[weapon], opp_map[weapon])):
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
                print(f"  [{tag}] v5.2   {a.name:18s} {s1:2d}-{s2:2d} {opp_label:4s} {b.name:18s} | {rt} | t={res.ticks/60:5.1f}s")
            w_w += bw; w_l += bl; w_t += bt; w_ts += bts; w_tr += btr
            print(f"    -> {c_new.name:18s}: {bw}-{bl}-{bt} | Ind={bts-btr:+3d}")
        tot_w += w_w; tot_l += w_l; tot_t += w_t; tot_ts += w_ts; tot_tr += w_tr
        print(f"  [{weapon.upper()} TOTAL] W-L-T={w_w}-{w_l}-{w_t} | TS={w_ts} TR={w_tr} Ind={w_ts-w_tr:+3d}")
    print(f"\n=== OVERALL v5.2 vs {opp_label}: W-L-T={tot_w}-{tot_l}-{tot_t} ({100*tot_w/max(tot_w+tot_l+tot_t,1):.1f}%) | TS={tot_ts} TR={tot_tr} Ind={tot_ts-tot_tr:+3d} ===")


def run_internal_replays(weapons: list[str]) -> None:
    seed_starts = {"epee": 14400, "foil": 14500, "sabre": 14600}
    for weapon in weapons:
        bots = V5_BY_WEAPON[weapon]
        out_dir = os.path.join(_PY_ROOT, "..", "replays", "v5_2", weapon)
        os.makedirs(out_dir, exist_ok=True)
        st = {c.name: {"v": 0, "m": 0, "ts": 0, "tr": 0} for c in bots}
        idx = 1
        print(f"\n=== {weapon.upper()} v5.2 ROUND-ROBIN (15-touch, RvR + RvL) ===")
        for i in range(len(bots)):
            for j in range(i + 1, len(bots)):
                for tag, b_left, off in (("RvR", False, 0), ("RvL", True, 50)):
                    seed = seed_starts[weapon] + off + idx
                    a = bots[i](left_handed=False); b = bots[j](left_handed=b_left)
                    rpath = os.path.join(out_dir, f"V5_2_{a.name}_vs_{b.name}_{tag}_s{seed}.replay.json")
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
    parser = argparse.ArgumentParser(description="Run v5.2 FIE tournament, replays, and benchmarks.")
    parser.add_argument("--weapons", nargs="+", default=["epee", "foil", "sabre"])
    parser.add_argument("--poule-round", type=int, choices=[1, 2, 3])
    parser.add_argument("--de", nargs=2, metavar=("WEAPON", "SEEDS_CSV"))
    parser.add_argument("--de-replays", action="store_true")
    parser.add_argument("--vs", nargs="+", default=[], choices=["v5.1", "v5", "v4.5", "v4.4", "v4.3", "v4.2", "v3.3"])
    parser.add_argument("--replays", action="store_true")
    args = parser.parse_args()

    if args.poule_round is not None:
        run_poule_round(args.weapons, args.poule_round)
    if args.de:
        run_de(args.de[0], [s.strip() for s in args.de[1].split(",")], save_replays=args.de_replays)
    if "v5.1" in args.vs:
        run_mirror_suite("v5.1", V51_BY_WEAPON, args.weapons, seed_base=14600)
    if "v5" in args.vs:
        run_mirror_suite("v5", V50_BY_WEAPON, args.weapons, seed_base=14650)
    if "v4.5" in args.vs:
        run_mirror_suite("v4.5", V45_BY_WEAPON, args.weapons, seed_base=14700)
    if "v4.4" in args.vs:
        run_mirror_suite("v4.4", V44_BY_WEAPON, args.weapons, seed_base=14750)
    if "v4.3" in args.vs:
        run_mirror_suite("v4.3", V43_BY_WEAPON, args.weapons, seed_base=14800)
    if "v4.2" in args.vs:
        run_mirror_suite("v4.2", V42_BY_WEAPON, args.weapons, seed_base=14850)
    if "v3.3" in args.vs:
        run_mirror_suite("v3.3", V33_BY_WEAPON, args.weapons, seed_base=14900)
    if args.replays:
        run_internal_replays(args.weapons)


if __name__ == "__main__":
    main()
