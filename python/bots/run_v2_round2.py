"""Run v2 Round 2: 15-touch DE round-robin bouts (both RvR and RvL) for all 3 weapons.

Generates 2 replays per matchup (1 same-handed RvR + 1 opposite-handed RvL) = 12 replays per weapon
(36 replays total), saved under:
  - replays/v2_round2/epee/
  - replays/v2_round2/foil/
  - replays/v2_round2/sabre/
"""

from __future__ import annotations

import argparse
import os
import sys

_PY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PY_ROOT not in sys.path:
    sys.path.insert(0, _PY_ROOT)

from fencing_sdk.eval.arena import run_match
from bots.epee_v2 import ALL_EPEE_V2_BOTS
from bots.foil_v2 import ALL_FOIL_V2_BOTS
from bots.sabre_v2 import ALL_SABRE_V2_BOTS


def run_weapon_pool(
    weapon: str,
    bot_classes: list[type],
    base_seed: int,
    out_dir: str,
    max_actions_per_sec: int | None = None,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    standings: dict[str, dict[str, int]] = {
        cls.name: {"wins": 0, "losses": 0, "ties": 0, "ts": 0, "tr": 0} for cls in bot_classes
    }

    aps_tag = f", {max_actions_per_sec} aps" if max_actions_per_sec is not None else ""
    print(f"\n==================== {weapon.upper()} v2 ROUND 2 (15-Touch DE: RvR & RvL{aps_tag}) ====================")
    match_idx = 0
    for i in range(len(bot_classes)):
        for j in range(i + 1, len(bot_classes)):
            for handed_tag, b_left, seed_off in (("RvR", False, 0), ("RvL", True, 50)):
                a = bot_classes[i](left_handed=False)
                b = bot_classes[j](left_handed=b_left)
                seed = base_seed + seed_off + match_idx
                fname = f"R2_{a.name}_vs_{b.name}_{handed_tag}_s{seed}.replay.json"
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
                    max_actions_per_sec=max_actions_per_sec,
                )

                s1, s2 = res.score_p1, res.score_p2
                standings[a.name]["ts"] += s1
                standings[a.name]["tr"] += s2
                standings[b.name]["ts"] += s2
                standings[b.name]["tr"] += s1
                if s1 > s2:
                    standings[a.name]["wins"] += 1
                    standings[b.name]["losses"] += 1
                    winner = a.name
                elif s2 > s1:
                    standings[b.name]["wins"] += 1
                    standings[a.name]["losses"] += 1
                    winner = b.name
                else:
                    standings[a.name]["ties"] += 1
                    standings[b.name]["ties"] += 1
                    winner = "TIE"

                print(
                    f"  [{handed_tag}] {a.name:18s} {s1:2d} - {s2:2d} {b.name:18s} | "
                    f"Winner: {winner:18s} | t={res.ticks / 60:5.1f}s | {fname}"
                )
            match_idx += 1

    print(f"\n  {weapon.upper()} Round 2 Combined Standings (RvR + RvL):")
    ranked = sorted(
        standings.items(),
        key=lambda kv: (kv[1]["wins"], kv[1]["ts"] - kv[1]["tr"], kv[1]["ts"]),
        reverse=True,
    )
    for rank, (name, st) in enumerate(ranked, start=1):
        ind = st["ts"] - st["tr"]
        print(
            f"    {rank}. {name:18s}  W-L-T: {st['wins']}-{st['losses']}-{st['ties']}  "
            f"TS: {st['ts']:2d}  TR: {st['tr']:2d}  Ind: {ind:+3d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v2 Round 2 15-touch DE round-robins (RvR & RvL).")
    parser.add_argument("--max-aps", type=int, default=None, help="Rolling 1-second action-change cap (e.g. 15).")
    parser.add_argument("--out", type=str, default=None, help="Output directory relative to repo root.")
    args = parser.parse_args()

    repo_root = os.path.dirname(_PY_ROOT)
    rel_out = args.out if args.out else ("replays/v2_round2_15aps" if args.max_aps == 15 else "replays/v2_round2")
    base_dir = os.path.join(repo_root, rel_out)
    run_weapon_pool("epee", ALL_EPEE_V2_BOTS, 3001, os.path.join(base_dir, "epee"), args.max_aps)
    run_weapon_pool("foil", ALL_FOIL_V2_BOTS, 3101, os.path.join(base_dir, "foil"), args.max_aps)
    run_weapon_pool("sabre", ALL_SABRE_V2_BOTS, 3201, os.path.join(base_dir, "sabre"), args.max_aps)


if __name__ == "__main__":
    main()
