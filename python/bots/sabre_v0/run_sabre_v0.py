"""FIE 6-Fencer Sabre Tournament (`sabre_v0` — Phase 7.1.2 10-segment FIE Sabre).

Format:
- 6 isolated pure-Python heuristic bots (`RazeBot`, `ValkBot`, `ZephBot`, `KoraBot`, `MakoBot`, `NeraBot`)
- 5-round Berger round-robin Pool (15 bouts, 5 touches, 3:00 + 1:00 Priority, `weapon="sabre"`, `blade_segments=10`)
- Top 4 advance by FIE seeding (`V/M > Indicator > TS`) to 15-touch DE Semifinals (`#1 vs #4`, `#2 vs #3`) & Final
- Headless 1280x720 60fps MP4 rendering via `target/release/sim-cli render` with `HASH VERIFIED` parity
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

BLADE_SEGMENTS = 10
WEAPON = "sabre"

BOT_SPECS: list[tuple[str, str, str]] = [
    ("RazeBot", "bots.sabre_v0.raze_bot", "RazeBot"),
    ("ValkBot", "bots.sabre_v0.valk_bot", "ValkBot"),
    ("ZephBot", "bots.sabre_v0.zeph_bot", "ZephBot"),
    ("KoraBot", "bots.sabre_v0.kora_bot", "KoraBot"),
    ("MakoBot", "bots.sabre_v0.mako_bot", "MakoBot"),
    ("NeraBot", "bots.sabre_v0.nera_bot", "NeraBot"),
]

# 5-round Berger round-robin schedule for 6 fencers (indices 0..5)
POOL_ROUNDS: list[list[tuple[int, int]]] = [
    [(0, 5), (1, 4), (2, 3)],  # R1: Raze vs Nera, Valk vs Mako, Zeph vs Kora
    [(0, 4), (5, 3), (1, 2)],  # R2: Raze vs Mako, Nera vs Kora, Valk vs Zeph
    [(0, 3), (4, 2), (5, 1)],  # R3: Raze vs Kora, Mako vs Zeph, Nera vs Valk
    [(0, 2), (3, 1), (4, 5)],  # R4: Raze vs Zeph, Kora vs Valk, Mako vs Nera
    [(0, 1), (2, 5), (3, 4)],  # R5: Raze vs Valk, Zeph vs Nera, Kora vs Mako
]


@dataclass
class BoutRecord:
    stage: str
    bout_id: str
    p1: str
    p2: str
    seed: int
    weapon: str
    blade_segments: int
    score_limit: int
    p1_score: int
    p2_score: int
    winner: str
    priority_holder: str | None
    ticks: int
    simultaneous_halts: int
    p1_oob_losses: int
    p2_oob_losses: int
    avg_distance: float
    final_hash: str
    replay_path: str
    mp4_path: str | None = None


def load_bot(bot_name: str) -> Any:
    for name, mod_path, cls_name in BOT_SPECS:
        if name == bot_name:
            mod = importlib.import_module(mod_path)
            importlib.reload(mod)
            return getattr(mod, cls_name)()
    raise ValueError(f"Unknown bot: {bot_name}")


def _reset_bot(bot: Any, side: int, seed: int) -> None:
    try:
        bot.reset(side=side, weapon=WEAPON)
    except TypeError:
        try:
            bot.reset(side, WEAPON)
        except TypeError:
            try:
                bot.reset(seed)
            except TypeError:
                bot.reset()


def _act_vec(bot: Any, obs_row: np.ndarray) -> np.ndarray:
    out = bot.act(obs_row)
    if isinstance(out, dict):
        return np.array(
            [
                float(out.get("footwork", 0)),
                float(out.get("arm", 0)),
                float(out.get("guard_line", out.get("line", 1))),
                float(out.get("pitch", out.get("wrist_pitch", 0.0))),
                float(out.get("yaw", out.get("wrist_yaw", 0.0))),
            ],
            dtype=np.float32,
        )
    arr = np.asarray(out, dtype=np.float32).reshape(-1)
    if arr.shape[0] != 5 or not np.all(np.isfinite(arr)):
        return np.zeros(5, dtype=np.float32)
    return arr


def run_fie_bout(
    stage: str,
    bout_id: str,
    p1_name: str,
    p2_name: str,
    seed: int,
    score_limit: int,
    bout_duration_secs: float,
    out_dir: str,
    render_mp4: bool,
) -> BoutRecord:
    b1 = load_bot(p1_name)
    b2 = load_bot(p2_name)
    _reset_bot(b1, 0, seed)
    _reset_bot(b2, 1, seed ^ 0x9E37_79B9)

    env = sim_py.ParallelFencingEnv(
        num_envs=1,
        weapon=WEAPON,
        score_limit=score_limit,
        bout_duration_secs=bout_duration_secs,
        seed=seed,
        auto_reset=False,
        record_replays=True,
        blade_segments=BLADE_SEGMENTS,
    )
    obs = env.reset()
    actions = np.zeros((1, 2, 5), dtype=np.float32)

    max_ticks = int((bout_duration_secs + 60.0) * 60) + 1800
    prev_scores = (0, 0)
    prev_phase = 0
    simultaneous_halts = 0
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

        # Detect non-scoring halts (simultaneous) and OOB losses
        if cur_phase == 2 and prev_phase != 2:
            if cur_scores == prev_scores:
                simultaneous_halts += 1
            elif cur_scores[1] > prev_scores[1] and cur_scores[0] == prev_scores[0] and abs(p1_x_norm) > 0.96:
                p1_oob_losses += 1
            elif cur_scores[0] > prev_scores[0] and cur_scores[1] == prev_scores[1] and abs(p2_x_norm) > 0.96:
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
        weapon=WEAPON,
        blade_segments=BLADE_SEGMENTS,
        score_limit=score_limit,
        p1_score=int(s1),
        p2_score=int(s2),
        winner=winner,
        priority_holder=prio_holder,
        ticks=ticks,
        simultaneous_halts=simultaneous_halts,
        p1_oob_losses=p1_oob_losses,
        p2_oob_losses=p2_oob_losses,
        avg_distance=round(dist_sum / max(1, ticks), 3),
        final_hash=env.state_hash(0),
        replay_path=replay_path,
        mp4_path=mp4_path,
    )


def compute_fie_pool_table(bouts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    stats: dict[str, dict[str, Any]] = {
        name: {"bot": name, "v": 0, "m": 0, "ts": 0, "tr": 0}
        for name, _, _ in BOT_SPECS
    }
    for b in bouts:
        p1, p2 = b["p1"], b["p2"]
        s1, s2 = int(b["p1_score"]), int(b["p2_score"])
        stats[p1]["m"] += 1
        stats[p2]["m"] += 1
        stats[p1]["ts"] += s1
        stats[p1]["tr"] += s2
        stats[p2]["ts"] += s2
        stats[p2]["tr"] += s1
        if b["winner"] == p1:
            stats[p1]["v"] += 1
        else:
            stats[p2]["v"] += 1

    rows = []
    for row in stats.values():
        m = max(1, row["m"])
        row["vm"] = round(row["v"] / m, 4)
        row["ind"] = row["ts"] - row["tr"]
        rows.append(row)

    rows.sort(key=lambda r: (-r["vm"], -r["ind"], -r["ts"], r["bot"]))
    for idx, r in enumerate(rows, start=1):
        r["seed"] = idx
    return rows


def load_state(state_path: str) -> dict[str, Any]:
    if os.path.exists(state_path):
        with open(state_path, encoding="utf-8") as f:
            return json.load(f)
    return {
        "weapon": WEAPON,
        "blade_segments": BLADE_SEGMENTS,
        "pool_bouts": [],
        "seeding": [],
        "semis": [],
        "final": None,
    }


def save_state(state_path: str, state: dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(state_path), exist_ok=True)
    with open(state_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def print_table(title: str, table: list[dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    for r in table:
        q = " [Q]" if r["seed"] <= 4 else ""
        print(
            f"  Seed #{r['seed']} {r['bot']:10s} | V/M:{r['v']}/{r['m']} ({r['vm']:.2f}) "
            f"| Ind:{r['ind']:+3d} | TS:{r['ts']:2d} TR:{r['tr']:2d}{q}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="FIE 6-Fencer Sabre Tournament (sabre_v0, Phase 7.1.2)")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["pool-r1", "pool-r2", "pool-r3", "pool-r4", "pool-r5", "semis", "final"],
    )
    parser.add_argument("--out-dir", default="replays/sabre_v0")
    parser.add_argument("--render-mp4", action="store_true")
    args = parser.parse_args()

    state_path = os.path.join(args.out_dir, "state.json")
    state = load_state(state_path)
    names = [s[0] for s in BOT_SPECS]

    if args.stage.startswith("pool-r"):
        r_num = int(args.stage.replace("pool-r", ""))
        if r_num == 1:
            state = {
                "weapon": WEAPON,
                "blade_segments": BLADE_SEGMENTS,
                "pool_bouts": [],
                "seeding": [],
                "semis": [],
                "final": None,
            }
        else:
            prefix = f"P_R{r_num}_"
            state["pool_bouts"] = [b for b in state["pool_bouts"] if not b["bout_id"].startswith(prefix)]

        for b_idx, (i1, i2) in enumerate(POOL_ROUNDS[r_num - 1], start=1):
            p1, p2 = names[i1], names[i2]
            bid = f"P_R{r_num}_B{b_idx}"
            seed = 15000 + r_num * 10 + b_idx
            rec = run_fie_bout(
                "pool",
                bid,
                p1,
                p2,
                seed,
                score_limit=5,
                bout_duration_secs=180.0,
                out_dir=args.out_dir,
                render_mp4=args.render_mp4,
            )
            state["pool_bouts"].append(asdict(rec))
            oob_str = (
                f" oob=({rec.p1_oob_losses},{rec.p2_oob_losses})"
                if (rec.p1_oob_losses or rec.p2_oob_losses)
                else ""
            )
            print(
                f"[{bid}] {p1} {rec.p1_score}-{rec.p2_score} {p2} -> WINNER: {rec.winner}"
                f"{f' (PRIORITY: {rec.priority_holder})' if rec.priority_holder else ''}"
                f" | ticks={rec.ticks} sim_halts={rec.simultaneous_halts}{oob_str} avg_dist={rec.avg_distance}m"
            )

        table = compute_fie_pool_table(state["pool_bouts"])
        if r_num == 5:
            state["seeding"] = table
            print_table("Final 6-Fencer FIE Sabre Pool Seeding (Top 4 to DE)", table)
        else:
            print_table(f"Standings After Pool Round {r_num}/5", table)

    elif args.stage == "semis":
        seeding = state["seeding"]
        assert len(seeding) == 6, "Run pool-r5 first"
        s1, s2, s3, s4 = [r["bot"] for r in seeding[:4]]
        state["semis"] = []
        for bid, p1, p2, seed in [("DE_SF1", s1, s4, 16001), ("DE_SF2", s2, s3, 16002)]:
            rec = run_fie_bout(
                "semi",
                bid,
                p1,
                p2,
                seed,
                score_limit=15,
                bout_duration_secs=180.0,
                out_dir=args.out_dir,
                render_mp4=args.render_mp4,
            )
            state["semis"].append(asdict(rec))
            oob_str = (
                f" oob=({rec.p1_oob_losses},{rec.p2_oob_losses})"
                if (rec.p1_oob_losses or rec.p2_oob_losses)
                else ""
            )
            print(
                f"[{bid}] {p1} {rec.p1_score}-{rec.p2_score} {p2} -> WINNER: {rec.winner}"
                f"{f' (PRIORITY: {rec.priority_holder})' if rec.priority_holder else ''}"
                f" | ticks={rec.ticks} sim_halts={rec.simultaneous_halts}{oob_str} avg_dist={rec.avg_distance}m"
            )

    elif args.stage == "final":
        semis = state["semis"]
        assert len(semis) == 2, "Run semis first"
        f1, f2 = semis[0]["winner"], semis[1]["winner"]
        rec = run_fie_bout(
            "final",
            "DE_FINAL",
            f1,
            f2,
            16501,
            score_limit=15,
            bout_duration_secs=180.0,
            out_dir=args.out_dir,
            render_mp4=args.render_mp4,
        )
        state["final"] = asdict(rec)
        oob_str = (
            f" oob=({rec.p1_oob_losses},{rec.p2_oob_losses})"
            if (rec.p1_oob_losses or rec.p2_oob_losses)
            else ""
        )
        print(
            f"[DE_FINAL] {f1} {rec.p1_score}-{rec.p2_score} {f2} -> CHAMPION: {rec.winner}"
            f"{f' (PRIORITY: {rec.priority_holder})' if rec.priority_holder else ''}"
            f" | ticks={rec.ticks} sim_halts={rec.simultaneous_halts}{oob_str} avg_dist={rec.avg_distance}m"
        )

    save_state(state_path, state)


if __name__ == "__main__":
    main()
