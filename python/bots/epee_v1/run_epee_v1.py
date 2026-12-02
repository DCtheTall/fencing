"""FIE 4-Fencer Épée Cup (`epee_v1`) runner on v1 breaking physics:
  - 10-segment tapered elastic blade (`blade_segments=10`)
  - Exact-Jacobian smooth blade-on-blade binds & resting contact
  - Exact FIE double-touch non-increment at (score_limit - 1) and Priority Minute
  - Real FIE rear piste-boundary touch penalty (±7.0 m out-of-bounds awards opponent a touch)

Stages:
  --stage pool-r1 | pool-r2 | pool-r3 | semis | final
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

BLADE_SEGMENTS = 10

BOT_SPECS = [
    ("HeliosBot", "bots.epee_v1.helios_bot", "HeliosBot"),
    ("SeleneBot", "bots.epee_v1.selene_bot", "SeleneBot"),
    ("OrionBot", "bots.epee_v1.orion_bot", "OrionBot"),
    ("NyxBot", "bots.epee_v1.nyx_bot", "NyxBot"),
]

# 4-fencer round-robin schedule (3 rounds x 2 bouts = 6 bouts)
POOL_ROUNDS: list[list[tuple[int, int]]] = [
    [(0, 1), (2, 3)],  # R1: Helios vs Selene, Orion vs Nyx
    [(0, 2), (1, 3)],  # R2: Helios vs Orion, Selene vs Nyx
    [(0, 3), (1, 2)],  # R3: Helios vs Nyx, Selene vs Orion
]


@dataclass
class BoutRecord:
    stage: str
    bout_id: str
    p1: str
    p2: str
    seed: int
    blade_segments: int
    score_limit: int
    p1_score: int
    p2_score: int
    winner: str
    priority_holder: str | None
    ticks: int
    double_touches: int
    p1_oob_losses: int
    p2_oob_losses: int
    avg_distance: float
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
        blade_segments=BLADE_SEGMENTS,
    )
    obs = env.reset()
    actions = np.zeros((1, 2, 5), dtype=np.float32)

    max_ticks = int((bout_duration_secs + 60.0) * 60) + 1800
    prev_scores = (0, 0)
    prev_phase = 0
    double_touches = 0
    p1_oob_losses = 0
    p2_oob_losses = 0
    dist_sum = 0.0
    ticks = 0

    for t in range(1, max_ticks + 1):
        ticks = t
        dist_sum += float(obs[0, 0, 0]) * 7.0
        p1_x_norm = float(obs[0, 0, 2])
        p2_x_norm = float(obs[0, 1, 2])

        actions[0, 0] = _act_vec(b1, obs[0, 0])
        actions[0, 1] = _act_vec(b2, obs[0, 1])
        obs, _rew, dones, _info = env.step(actions)
        cur_scores = env.scores(0)
        cur_phase = int(round(float(obs[0, 0, 47]) * 4.0))

        # Detect double touches (simultaneous score increment, or non-incrementing TouchScored transition)
        p1_inc = cur_scores[0] > prev_scores[0]
        p2_inc = cur_scores[1] > prev_scores[1]
        if p1_inc and p2_inc:
            double_touches += 1
        elif cur_phase == 2 and prev_phase != 2 and cur_scores == prev_scores:
            double_touches += 1
        elif p2_inc and not p1_inc and abs(p1_x_norm) > 0.96:
            p1_oob_losses += 1
        elif p1_inc and not p2_inc and abs(p2_x_norm) > 0.96:
            p2_oob_losses += 1

        prev_scores = cur_scores
        prev_phase = cur_phase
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
        blade_segments=BLADE_SEGMENTS,
        score_limit=score_limit,
        p1_score=int(s1),
        p2_score=int(s2),
        winner=winner,
        priority_holder=prio_holder,
        ticks=ticks,
        double_touches=double_touches,
        p1_oob_losses=p1_oob_losses,
        p2_oob_losses=p2_oob_losses,
        avg_distance=round(dist_sum / max(1, ticks), 3),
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
    return {"blade_segments": BLADE_SEGMENTS, "pool_bouts": [], "seeding": [], "semis": [], "final": None}


def save_state(state_path: str, state: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def print_table(title: str, table: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    for r in table:
        print(
            f"  Seed #{r['seed']} {r['bot']:10s} | V/M:{r['v']}/{r['m']} ({r['vm']:.2f}) "
            f"| Ind:{r['ind']:+3d} | TS:{r['ts']:2d} TR:{r['tr']:2d}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="FIE 4-Fencer Épée Cup (epee_v1, 10-seg v1 physics)")
    parser.add_argument("--stage", required=True, choices=["pool-r1", "pool-r2", "pool-r3", "semis", "final"])
    parser.add_argument("--out-dir", default="replays/epee_v1")
    parser.add_argument("--render-mp4", action="store_true")
    args = parser.parse_args()

    state_path = os.path.join(args.out_dir, "state.json")
    state = load_state(state_path)
    names = [s[0] for s in BOT_SPECS]

    if args.stage.startswith("pool-r"):
        r_num = int(args.stage.replace("pool-r", ""))
        if r_num == 1:
            state = {"blade_segments": BLADE_SEGMENTS, "pool_bouts": [], "seeding": [], "semis": [], "final": None}
        else:
            prefix = f"P_R{r_num}_"
            state["pool_bouts"] = [b for b in state["pool_bouts"] if not b["bout_id"].startswith(prefix)]

        for b_idx, (i1, i2) in enumerate(POOL_ROUNDS[r_num - 1], start=1):
            p1, p2 = names[i1], names[i2]
            bid = f"P_R{r_num}_B{b_idx}"
            seed = 8000 + r_num * 10 + b_idx
            rec = run_fie_bout(
                "pool", bid, p1, p2, seed, score_limit=5, bout_duration_secs=180.0,
                out_dir=args.out_dir, render_mp4=args.render_mp4,
            )
            state["pool_bouts"].append(asdict(rec))
            oob_str = f" oob=({rec.p1_oob_losses},{rec.p2_oob_losses})" if (rec.p1_oob_losses or rec.p2_oob_losses) else ""
            print(
                f"[{bid}] {p1} {rec.p1_score}-{rec.p2_score} {p2} -> WINNER: {rec.winner}"
                f"{f' (PRIORITY: {rec.priority_holder})' if rec.priority_holder else ''}"
                f" | ticks={rec.ticks} dbl={rec.double_touches}{oob_str} avg_dist={rec.avg_distance}m"
            )

        table = compute_fie_pool_table(state["pool_bouts"])
        if r_num == 3:
            state["seeding"] = table
            print_table("Final 4-Fencer FIE Pool Seeding (V/M > Ind > TS)", table)
        else:
            print_table(f"Standings After Pool Round {r_num}/3", table)

    elif args.stage == "semis":
        seeding = state["seeding"]
        assert len(seeding) == 4, "Run pool-r3 first"
        s1, s2, s3, s4 = [r["bot"] for r in seeding]
        state["semis"] = []
        for bid, p1, p2, seed in [("DE_SF1", s1, s4, 9001), ("DE_SF2", s2, s3, 9002)]:
            rec = run_fie_bout(
                "semi", bid, p1, p2, seed, score_limit=15, bout_duration_secs=180.0,
                out_dir=args.out_dir, render_mp4=args.render_mp4,
            )
            state["semis"].append(asdict(rec))
            oob_str = f" oob=({rec.p1_oob_losses},{rec.p2_oob_losses})" if (rec.p1_oob_losses or rec.p2_oob_losses) else ""
            print(
                f"[{bid}] {p1} {rec.p1_score}-{rec.p2_score} {p2} -> WINNER: {rec.winner}"
                f"{f' (PRIORITY: {rec.priority_holder})' if rec.priority_holder else ''}"
                f" | ticks={rec.ticks} dbl={rec.double_touches}{oob_str} avg_dist={rec.avg_distance}m"
            )

    elif args.stage == "final":
        semis = state["semis"]
        assert len(semis) == 2, "Run semis first"
        f1, f2 = semis[0]["winner"], semis[1]["winner"]
        rec = run_fie_bout(
            "final", "DE_FINAL", f1, f2, 9501, score_limit=15, bout_duration_secs=180.0,
            out_dir=args.out_dir, render_mp4=args.render_mp4,
        )
        state["final"] = asdict(rec)
        oob_str = f" oob=({rec.p1_oob_losses},{rec.p2_oob_losses})" if (rec.p1_oob_losses or rec.p2_oob_losses) else ""
        print(
            f"[DE_FINAL] {f1} {rec.p1_score}-{rec.p2_score} {f2} -> CHAMPION: {rec.winner}"
            f"{f' (PRIORITY: {rec.priority_holder})' if rec.priority_holder else ''}"
            f" | ticks={rec.ticks} dbl={rec.double_touches}{oob_str} avg_dist={rec.avg_distance}m"
        )

    save_state(state_path, state)


if __name__ == "__main__":
    main()
