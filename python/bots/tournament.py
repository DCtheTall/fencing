"""Round-robin Python bot tournament runner with `.replay.json` export."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import sim_py

# Allow running directly as `python python/bots/tournament.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bots.base import BaseFencerBot, action_dict_to_vec
from bots.examples import AggressiveLungerBot, FlickBot, IdleBot, ParryRiposteBot


def run_match(
    bot1: BaseFencerBot,
    bot2: BaseFencerBot,
    weapon: str = "epee",
    seed: int = 42,
    score_limit: int = 5,
    max_ticks: int = 1800,
    record_replay: bool = False,
    blade_segments: int = 4,
) -> tuple[tuple[int, int], bytes | None, str]:
    env = sim_py.ParallelFencingEnv(
        num_envs=1,
        weapon=weapon,
        seed=seed,
        score_limit=score_limit,
        bout_duration_secs=max_ticks / 60.0,
        auto_reset=False,
        record_replays=record_replay,
        blade_segments=blade_segments,
    )
    obs = env.reset()
    bot1.reset(0, weapon)
    bot2.reset(1, weapon)

    acts = np.zeros((1, 2, 5), dtype=np.float32)
    for _ in range(max_ticks):
        acts[0, 0] = action_dict_to_vec(bot1.act(obs[0, 0]))
        acts[0, 1] = action_dict_to_vec(bot2.act(obs[0, 1]))
        obs, _rew, dones, _info = env.step(acts)
        if bool(dones[0]):
            break

    scores = env.scores(0)
    replay_bytes = bytes(env.export_replay(0)) if record_replay else None
    return scores, replay_bytes, env.state_hash(0)


def run_tournament(
    weapon: str = "epee",
    seeds: int = 2,
    score_limit: int = 5,
    max_ticks: int = 1200,
    export_dir: str | None = None,
    blade_segments: int = 4,
) -> dict[str, dict[str, int]]:
    bot_factories = [IdleBot, AggressiveLungerBot, ParryRiposteBot, FlickBot]
    stats: dict[str, dict[str, int]] = {
        cls.name: {"wins": 0, "draws": 0, "losses": 0, "tf": 0, "ta": 0}
        for cls in bot_factories
    }

    out_path = Path(export_dir) if export_dir else None
    if out_path:
        out_path.mkdir(parents=True, exist_ok=True)

    for i, c1 in enumerate(bot_factories):
        for j, c2 in enumerate(bot_factories):
            if i == j:
                continue
            for s in range(seeds):
                seed = 1000 + s
                b1, b2 = c1(), c2()
                save = out_path is not None and s == 0
                (sc1, sc2), rbytes, _h = run_match(
                    b1,
                    b2,
                    weapon=weapon,
                    seed=seed,
                    score_limit=score_limit,
                    max_ticks=max_ticks,
                    record_replay=save,
                    blade_segments=blade_segments,
                )
                stats[c1.name]["tf"] += sc1
                stats[c1.name]["ta"] += sc2
                stats[c2.name]["tf"] += sc2
                stats[c2.name]["ta"] += sc1
                if sc1 > sc2:
                    stats[c1.name]["wins"] += 1
                    stats[c2.name]["losses"] += 1
                elif sc2 > sc1:
                    stats[c2.name]["wins"] += 1
                    stats[c1.name]["losses"] += 1
                else:
                    stats[c1.name]["draws"] += 1
                    stats[c2.name]["draws"] += 1

                if save and rbytes is not None and out_path is not None:
                    fname = f"{c1.name}_vs_{c2.name}_s{seed}.replay.json"
                    (out_path / fname).write_bytes(rbytes)

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Python fencer bot round-robin tournament.")
    parser.add_argument("--weapon", default="epee", choices=["epee", "foil", "sabre"])
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--score-limit", type=int, default=5)
    parser.add_argument("--max-ticks", type=int, default=1200)
    parser.add_argument("--export-replays", default=None)
    parser.add_argument(
        "--blade-segments",
        type=int,
        default=4,
        help="Elastic blade segments per fencer (1..32, default 4 = reference physics).",
    )
    args = parser.parse_args()

    stats = run_tournament(
        weapon=args.weapon,
        seeds=args.seeds,
        score_limit=args.score_limit,
        max_ticks=args.max_ticks,
        export_dir=args.export_replays,
        blade_segments=args.blade_segments,
    )
    print(f"=== Python Bot Tournament ({args.weapon}, blade_segments={args.blade_segments}) ===")
    for name, s in sorted(stats.items(), key=lambda kv: (-kv[1]["wins"], -(kv[1]["tf"] - kv[1]["ta"]))):
        print(f"  {name:20s} | W:{s['wins']} D:{s['draws']} L:{s['losses']} | TF:{s['tf']} TA:{s['ta']}")


if __name__ == "__main__":
    main()
