"""Automated tests for `sim_py`, `fencer_env`, `bots`, `train_selfplay`, and cross-target determinism."""

from __future__ import annotations

import subprocess
from pathlib import Path
import numpy as np
import sim_py

from fencer_env import FencingGymEnv, benchmark_throughput
from bots.tournament import run_match, run_tournament
from bots.examples import AggressiveLungerBot, ParryRiposteBot
from train_selfplay import train


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_parallel_env_shapes_and_throughput() -> None:
    env = sim_py.ParallelFencingEnv(num_envs=64, weapon="epee", seed=42)
    obs = env.reset()
    assert obs.shape == (64, 2, sim_py.OBS_DIM)
    assert np.all(np.isfinite(obs))

    actions = np.zeros((64, 2, 5), dtype=np.float32)
    actions[:, :, 2] = 1.0  # Sixte
    obs2, rew, dones, info = env.step(actions)
    assert obs2.shape == (64, 2, sim_py.OBS_DIM)
    assert sim_py.OBS_DIM == 51
    assert rew.shape == (64, 2)
    assert dones.shape == (64,)
    assert info["scores"].shape == (64, 2)
    assert info["row_owner"].shape == (64,)
    assert info["row_reason"].shape == (64,)
    assert info["bind_loss"].shape == (64, 2)

    sps = benchmark_throughput(num_envs=64, steps=100)
    assert sps > 1000.0, f"expected high Rayon throughput, got {sps:.1f} env-steps/sec"


def test_cross_target_determinism_sim_py_to_sim_cli(tmp_path: Path) -> None:
    """A match stepped in Python (`sim-py`) exported to `.replay.json` must verify bit-exact in `sim-cli`."""
    _scores, rbytes, py_hash = run_match(
        AggressiveLungerBot(),
        ParryRiposteBot(),
        weapon="epee",
        seed=777,
        score_limit=5,
        max_ticks=240,
        record_replay=True,
    )
    assert rbytes is not None
    replay_file = tmp_path / "cross_target.replay.json"
    replay_file.write_bytes(rbytes)

    cli_bin = REPO_ROOT / "target" / "release" / "sim-cli"
    assert cli_bin.exists(), f"sim-cli release binary missing at {cli_bin}"
    proc = subprocess.run(
        [str(cli_bin), "verify", "--replay", str(replay_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "VERIFIED OK" in proc.stdout
    assert py_hash in proc.stdout


def test_ten_segment_blade_cross_target_determinism(tmp_path: Path) -> None:
    """A 10-segment blade match from `sim-py` records its segment count and verifies in `sim-cli`."""
    env = sim_py.ParallelFencingEnv(num_envs=2, seed=5, blade_segments=10)
    assert env.blade_segments == 10
    obs = env.reset()
    assert obs.shape == (2, 2, sim_py.OBS_DIM)  # observation size is independent of segments

    _scores, rbytes, py_hash = run_match(
        AggressiveLungerBot(),
        ParryRiposteBot(),
        seed=778,
        max_ticks=600,
        record_replay=True,
        blade_segments=10,
    )
    assert rbytes is not None and b'"bladeSegments":10' in rbytes
    _s4, _r4, hash4 = run_match(AggressiveLungerBot(), ParryRiposteBot(), seed=778, max_ticks=600)
    assert hash4 != py_hash

    replay_file = tmp_path / "ten_segments.replay.json"
    replay_file.write_bytes(rbytes)
    cli_bin = REPO_ROOT / "target" / "release" / "sim-cli"
    proc = subprocess.run(
        [str(cli_bin), "verify", "--replay", str(replay_file)], capture_output=True, text=True, check=True
    )
    assert "blade_segments=10" in proc.stdout and py_hash in proc.stdout

    try:
        sim_py.ParallelFencingEnv(num_envs=1, blade_segments=0)
    except ValueError:
        pass
    else:
        raise AssertionError("blade_segments=0 must be rejected")


def test_gymnasium_wrapper_and_tournament(tmp_path: Path) -> None:
    gym_env = FencingGymEnv(weapon="epee", seed=12, score_limit=3, record_replays=True)
    obs, info = gym_env.reset()
    assert obs.shape == (sim_py.OBS_DIM,)
    assert len(info["state_hash"]) == 16
    obs2, rew, term, trunc, _info2 = gym_env.step(np.array([1.0, 1.0, 1.0, 0.0, 0.0], dtype=np.float32))
    assert obs2.shape == (sim_py.OBS_DIM,)
    assert isinstance(rew, float)
    assert not trunc

    stats = run_tournament(seeds=1, score_limit=3, max_ticks=300, export_dir=str(tmp_path))
    assert len(stats) == 4
    assert any(tmp_path.glob("*.replay.json"))


def test_selfplay_ppo_smoke() -> None:
    metrics = train(num_envs=8, rollout_steps=32, updates=2, seed=99)
    assert metrics["total_steps"] == 512.0
    assert np.isfinite(metrics["vloss"])


def test_foil_row_observations_and_cross_target_determinism(tmp_path: Path) -> None:
    env = sim_py.ParallelFencingEnv(
        num_envs=1,
        weapon="foil",
        score_limit=5,
        bout_duration_secs=180.0,
        seed=909,
        record_replays=True,
        blade_segments=10,
    )
    obs = env.reset()
    assert obs[0, 0, 42] == 1.0  # Weapon::Foil
    assert obs[0, 0, 43] == 0.0  # Neutral RoW at en-garde

    # P1 attacks forward with extended arm while P2 stays idle -> P1 must own RoW (+1.0 / -1.0)
    actions = np.zeros((1, 2, 5), dtype=np.float32)
    actions[0, 0] = [1.0, 1.0, 1.0, 0.0, 0.0]  # Advance, Extend, Sixte
    saw_p1_row = False
    for _ in range(30):
        obs, _rew, dones, info = env.step(actions)
        if (
            obs[0, 0, 43] == 1.0
            and obs[0, 1, 43] == -1.0
            and abs(float(obs[0, 0, 48]) - 0.4) < 1e-5  # RowReason::Attack = 2 / 5
            and env.row_owner(0) == 0
            and int(info["row_owner"][0]) == 0
            and int(info["row_reason"][0]) == 2
        ):
            saw_p1_row = True
        if bool(dones[0]):
            break
    assert saw_p1_row, "Foil RoW must populate obs[43], obs[48], info['row_owner'], and info['row_reason']"

    py_hash = env.state_hash(0)
    replay_file = tmp_path / "foil_ten_seg.replay.json"
    replay_file.write_bytes(bytes(env.export_replay(0)))
    cli_bin = REPO_ROOT / "target" / "release" / "sim-cli"
    proc = subprocess.run(
        [str(cli_bin), "verify", "--replay", str(replay_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert py_hash in proc.stdout and "blade_segments=10" in proc.stdout


def test_parallel_env_default_auto_reset_false_preserves_terminal_state() -> None:
    """`ParallelFencingEnv` defaults to `auto_reset=False` so finished bouts preserve scores/phase."""
    env = sim_py.ParallelFencingEnv(num_envs=1, weapon="epee", seed=77, score_limit=1)
    env.reset()
    # Drive P1 straight off the back of the piste (-7.0 m) to trigger a fast 1-touch terminal bout.
    retreat = np.zeros((1, 2, 5), dtype=np.float32)
    retreat[0, 0, 0] = 2.0  # Retreat
    finished = False
    for _ in range(600):
        obs, _rew, dones, info = env.step(retreat)
        if bool(dones[0]):
            finished = True
            assert env.scores(0) == (0, 1)
            assert int(info["scores"][0, 1]) == 1
            assert abs(float(obs[0, 0, 47]) - 1.0) < 1e-5  # MatchPhase::MatchOver = 4/4
            break
    assert finished, "expected bout to terminate via rear-boundary penalty"


def test_sabre_row_quinte_fleche_ban_and_cross_target_determinism(tmp_path: Path) -> None:
    env = sim_py.ParallelFencingEnv(
        num_envs=1,
        weapon="sabre",
        score_limit=5,
        bout_duration_secs=180.0,
        seed=919,
        record_replays=True,
        blade_segments=10,
    )
    obs = env.reset()
    assert obs[0, 0, 42] == 2.0  # Weapon::Sabre
    assert obs[0, 0, 43] == 0.0  # Neutral RoW at en-garde

    # P1 advances + extends while P2 tries banned Fleche (5) and holds Quinte (4)
    actions = np.zeros((1, 2, 5), dtype=np.float32)
    actions[0, 0] = [1.0, 1.0, 1.0, 0.0, 0.0]  # Advance, Extend, Sixte
    actions[0, 1] = [5.0, 0.0, 4.0, 0.0, 0.0]  # Banned Fleche, Neutral, Quinte (5)
    saw_p1_row = False
    for _ in range(25):
        obs, _rew, dones, info = env.step(actions)
        # P2 must never enter FootworkState::Fleche (code 7 -> 1.0)
        assert float(obs[0, 1, 5]) < 0.99, "Sabre must ban offensive flèche"
        assert abs(float(obs[0, 1, 8]) - (4.0 / 3.0)) < 1e-4, "GuardLine::Quinte (4) must be selectable"
        if (
            obs[0, 0, 43] == 1.0
            and obs[0, 1, 43] == -1.0
            and abs(float(obs[0, 0, 48]) - 0.4) < 1e-5
            and int(info["row_owner"][0]) == 0
        ):
            saw_p1_row = True
        if bool(dones[0]):
            break
    assert saw_p1_row, "Sabre RoW must populate obs[43], obs[48], and info['row_owner']"

    py_hash = env.state_hash(0)
    replay_file = tmp_path / "sabre_ten_seg.replay.json"
    replay_file.write_bytes(bytes(env.export_replay(0)))
    cli_bin = REPO_ROOT / "target" / "release" / "sim-cli"
    proc = subprocess.run(
        [str(cli_bin), "verify", "--replay", str(replay_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert py_hash in proc.stdout and "blade_segments=10" in proc.stdout
