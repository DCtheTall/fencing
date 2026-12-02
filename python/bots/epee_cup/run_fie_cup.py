"""FIE 4-Fencer Épée Cup runner (Pool stage -> FIE seeding -> Semifinals -> Final).

Supports staged execution so coaches can make mid-tournament adjustments:
  - `--stage pool-r12`: Pool Rounds 1 & 2 (4 bouts)
  - `--stage pool-r3`:  Pool Round 3 (2 bouts) + FIE seeding (V/M > Indicator > TS)
  - `--stage semis`:    DE Semifinals (#1 vs #4, #2 vs #3, 15 touches + FIE Priority)
  - `--stage final`:    DE Championship Final (15 touches + FIE Priority)
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import sim_py

from bots.base import BaseFencerBot, action_dict_to_vec

BOT_SPECS = [
    ("AlphaBot", "bots.epee_cup.alpha_bot", "AlphaBot"),
    ("BetaBot", "bots.epee_cup.beta_bot", "BetaBot"),
    ("GammaBot", "bots.epee_cup.gamma_bot", "GammaBot"),
    ("DeltaBot", "bots.epee_cup.delta_bot", "DeltaBot"),
]


@dataclass
class BoutRecord:
    stage: str
    bout_id: str
    p1: str
    p2: str
    seed: int
    score_limit: int
    p1_score: int
    p2_score: int
    winner: str
    priority_holder: str | None
    ticks: int
    double_touches: int
    avg_distance: float
    p1_avg_com: float
    p2_avg_com: float
    replay_path: str
    mp4_path: str | None = None


def load_bot(name: str) -> BaseFencerBot:
    for bot_name, mod_path, cls_name in BOT_SPECS:
        if bot_name == name:
            mod = importlib.import_module(mod_path)
            importlib.reload(mod)
            return getattr(mod, cls_name)()
    raise ValueError(f"Unknown bot: {name}")


def _reset_bot(bot: BaseFencerBot, side: int, seed: int) -> None:
    try:
        bot.reset(side, "epee")
    except TypeError:
        bot.reset(seed)  # type: ignore[call-arg]


def _act_vec(bot: BaseFencerBot, obs_vec: np.ndarray) -> np.ndarray:
    res = bot.act(obs_vec)
    if isinstance(res, dict):
        return action_dict_to_vec(res)
    return np.asarray(res, dtype=np.float32)


def run_fie_bout(
    stage: str,
    bout_id: str,
    p1_name: str,
    p2_name: str,
    seed: int,
    score_limit: int,
    bout_duration_secs: float,
    out_dir: str,
    render_mp4: bool = False,
) -> BoutRecord:
    b1 = load_bot(p1_name)
    b2 = load_bot(p2_name)
    _reset_bot(b1, 0, seed)
    _reset_bot(b2, 1, seed ^ 0xA5A5)

    env = sim_py.ParallelFencingEnv(
        num_envs=1,
        weapon="epee",
        seed=seed,
        score_limit=score_limit,
        bout_duration_secs=bout_duration_secs,
        auto_reset=False,
        record_replays=True,
    )
    obs = env.reset()
    actions = np.zeros((1, 2, 5), dtype=np.float32)

    # Budget: regulation + 60s priority + touch-pause buffer
    max_ticks = int((bout_duration_secs + 60.0) * 60) + 1800
    prev_scores = (0, 0)
    double_touches = 0
    dist_sum = 0.0
    p1_com_sum = 0.0
    p2_com_sum = 0.0
    ticks = 0

    for t in range(1, max_ticks + 1):
        ticks = t
        dist_sum += float(obs[0, 0, 0]) * 7.0
        p1_com_sum += abs(float(obs[0, 0, 4]))
        p2_com_sum += abs(float(obs[0, 1, 4]))

        actions[0, 0] = _act_vec(b1, obs[0, 0])
        actions[0, 1] = _act_vec(b2, obs[0, 1])
        obs, _rew, dones, _info = env.step(actions)
        cur_scores = env.scores(0)
        if cur_scores[0] > prev_scores[0] and cur_scores[1] > prev_scores[1]:
            double_touches += 1
        prev_scores = cur_scores
        if bool(dones[0]):
            break

    s1, s2 = env.scores(0)
    w_idx = env.winner(0)
    prio_idx = env.priority_fencer(0)
    if w_idx == 0:
        winner = p1_name
    elif w_idx == 1:
        winner = p2_name
    else:
        winner = p1_name if s1 >= s2 else p2_name

    prio_holder = p1_name if prio_idx == 0 else (p2_name if prio_idx == 1 else None)

    os.makedirs(out_dir, exist_ok=True)
    replay_path = os.path.join(out_dir, f"{bout_id}_{p1_name}_vs_{p2_name}_s{seed}.replay.json")
    with open(replay_path, "wb") as f:
        f.write(bytes(env.export_replay(0)))

    mp4_path: str | None = None
    if render_mp4:
        mp4_path = replay_path.replace(".replay.json", ".mp4")
        cli_bin = os.path.abspath("target/release/sim-cli")
        if os.path.exists(cli_bin):
            subprocess.run(
                [
                    cli_bin,
                    "render",
                    "--replay",
                    replay_path,
                    "--out",
                    mp4_path,
                    "--p1-name",
                    p1_name,
                    "--p2-name",
                    p2_name,
                ],
                check=True,
            )

    return BoutRecord(
        stage=stage,
        bout_id=bout_id,
        p1=p1_name,
        p2=p2_name,
        seed=seed,
        score_limit=score_limit,
        p1_score=int(s1),
        p2_score=int(s2),
        winner=winner,
        priority_holder=prio_holder,
        ticks=ticks,
        double_touches=double_touches,
        avg_distance=round(dist_sum / max(1, ticks), 3),
        p1_avg_com=round(p1_com_sum / max(1, ticks), 3),
        p2_avg_com=round(p2_com_sum / max(1, ticks), 3),
        replay_path=replay_path,
        mp4_path=mp4_path,
    )


def compute_fie_pool_table(pool_bouts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {
        name: {"bot": name, "v": 0, "m": 0, "ts": 0, "tr": 0} for name, _, _ in BOT_SPECS
    }
    for b in pool_bouts:
        p1, p2 = b["p1"], b["p2"]
        stats[p1]["m"] += 1
        stats[p2]["m"] += 1
        stats[p1]["ts"] += b["p1_score"]
        stats[p1]["tr"] += b["p2_score"]
        stats[p2]["ts"] += b["p2_score"]
        stats[p2]["tr"] += b["p1_score"]
        if b["winner"] == p1:
            stats[p1]["v"] += 1
        elif b["winner"] == p2:
            stats[p2]["v"] += 1

    rows = []
    for row in stats.values():
        m = max(1, row["m"])
        row["vm"] = round(row["v"] / m, 4)
        row["ind"] = row["ts"] - row["tr"]
        rows.append(row)

    # FIE seeding priority: Win Ratio (V/M) > Indicator (TS - TR) > Touches Scored (TS)
    rows.sort(key=lambda r: (r["vm"], r["ind"], r["ts"]), reverse=True)
    for idx, r in enumerate(rows, start=1):
        r["seed"] = idx
    return rows


def load_state(state_path: str) -> dict[str, Any]:
    if os.path.exists(state_path):
        with open(state_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"pool_bouts": [], "seeding": [], "semis": [], "final": None}


def save_state(state_path: str, state: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="FIE 4-Fencer Épée Cup Runner")
    parser.add_argument("--stage", required=True, choices=["pool-r12", "pool-r3", "semis", "final"])
    parser.add_argument("--out-dir", default="replays/epee_v0.0")
    parser.add_argument("--render-mp4", action="store_true")
    args = parser.parse_args()

    state_path = os.path.join(args.out_dir, "state.json")
    state = load_state(state_path)

    if args.stage == "pool-r12":
        state = {"pool_bouts": [], "seeding": [], "semis": [], "final": None}
        pairings = [
            ("P_R1_B1", "AlphaBot", "BetaBot", 2001),
            ("P_R1_B2", "GammaBot", "DeltaBot", 2002),
            ("P_R2_B1", "AlphaBot", "GammaBot", 2003),
            ("P_R2_B2", "BetaBot", "DeltaBot", 2004),
        ]
        for bid, p1, p2, seed in pairings:
            rec = run_fie_bout(
                "pool", bid, p1, p2, seed, score_limit=5, bout_duration_secs=180.0,
                out_dir=args.out_dir, render_mp4=args.render_mp4,
            )
            state["pool_bouts"].append(asdict(rec))
            print(f"[{bid}] {p1} {rec.p1_score}-{rec.p2_score} {p2} -> WINNER: {rec.winner}"
                  f"{f' (PRIORITY: {rec.priority_holder})' if rec.priority_holder else ''}"
                  f" | ticks={rec.ticks} dbl={rec.double_touches} avg_dist={rec.avg_distance}m")
        table = compute_fie_pool_table(state["pool_bouts"])
        print("\n=== Standings After Pool Rounds 1-2 ===")
        for r in table:
            print(f"  #{r['seed']} {r['bot']:10s} | V/M:{r['v']}/{r['m']} ({r['vm']:.2f}) | Ind:{r['ind']:+3d} | TS:{r['ts']:2d} TR:{r['tr']:2d}")

    elif args.stage == "pool-r3":
        pairings = [
            ("P_R3_B1", "AlphaBot", "DeltaBot", 2005),
            ("P_R3_B2", "BetaBot", "GammaBot", 2006),
        ]
        for bid, p1, p2, seed in pairings:
            rec = run_fie_bout(
                "pool", bid, p1, p2, seed, score_limit=5, bout_duration_secs=180.0,
                out_dir=args.out_dir, render_mp4=args.render_mp4,
            )
            state["pool_bouts"].append(asdict(rec))
            print(f"[{bid}] {p1} {rec.p1_score}-{rec.p2_score} {p2} -> WINNER: {rec.winner}"
                  f"{f' (PRIORITY: {rec.priority_holder})' if rec.priority_holder else ''}"
                  f" | ticks={rec.ticks} dbl={rec.double_touches} avg_dist={rec.avg_distance}m")
        table = compute_fie_pool_table(state["pool_bouts"])
        state["seeding"] = table
        print("\n=== Final FIE Pool Seeding (V/M > Ind > TS) ===")
        for r in table:
            print(f"  Seed #{r['seed']} {r['bot']:10s} | V/M:{r['v']}/{r['m']} ({r['vm']:.2f}) | Ind:{r['ind']:+3d} | TS:{r['ts']:2d} TR:{r['tr']:2d}")

    elif args.stage == "semis":
        seeding = state["seeding"]
        assert len(seeding) == 4, "Run pool-r3 first to compute seeding"
        s1, s2, s3, s4 = [r["bot"] for r in seeding]
        state["semis"] = []
        for bid, p1, p2, seed in [("DE_SF1", s1, s4, 3001), ("DE_SF2", s2, s3, 3002)]:
            rec = run_fie_bout(
                "semi", bid, p1, p2, seed, score_limit=15, bout_duration_secs=180.0,
                out_dir=args.out_dir, render_mp4=args.render_mp4,
            )
            state["semis"].append(asdict(rec))
            print(f"[{bid}] {p1} {rec.p1_score}-{rec.p2_score} {p2} -> WINNER: {rec.winner}"
                  f"{f' (PRIORITY: {rec.priority_holder})' if rec.priority_holder else ''}"
                  f" | ticks={rec.ticks} dbl={rec.double_touches} avg_dist={rec.avg_distance}m")

    elif args.stage == "final":
        semis = state["semis"]
        assert len(semis) == 2, "Run semis first"
        f1 = semis[0]["winner"]
        f2 = semis[1]["winner"]
        rec = run_fie_bout(
            "final", "DE_FINAL", f1, f2, 4001, score_limit=15, bout_duration_secs=180.0,
            out_dir=args.out_dir, render_mp4=args.render_mp4,
        )
        state["final"] = asdict(rec)
        print(f"[DE_FINAL] {f1} {rec.p1_score}-{rec.p2_score} {f2} -> CHAMPION: {rec.winner}"
              f"{f' (PRIORITY: {rec.priority_holder})' if rec.priority_holder else ''}"
              f" | ticks={rec.ticks} dbl={rec.double_touches} avg_dist={rec.avg_distance}m")

    save_state(state_path, state)


if __name__ == "__main__":
    main()
