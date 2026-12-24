"""End-to-end test suite for `fencing_sdk` (bot authoring, skills, RL adapters, arena, loadouts)."""

from __future__ import annotations

import json
import numpy as np
import pytest

from fencing_sdk import (
    AimSolver,
    BatchObservationView,
    BeatAttack,
    BladeFirmness,
    FencerAgent,
    FencerStats,
    FencingGymEnv,
    FencingRLVecEnv,
    GuardLine,
    HoldMeasure,
    Loadout,
    Lunge,
    OBS_DIM,
    ObservationView,
    OpponentPool,
    ParryRiposte,
    Raw6DAdapter,
    SabreCut,
    SkillOptionAdapter,
    Stance,
    StopHit,
    TacticalContinuousAdapter,
    TargetZone,
    Weapon,
    run_match,
    run_round_robin,
)


class _AggressorBot(FencerAgent):
    name = "AggressorTest"

    def decide(self, obs: ObservationView):
        if self.runner.is_running:
            return None
        if obs.distance_m > 2.25:
            return HoldMeasure(target_dist_m=1.95, stance=Stance.DEEP, duration_ticks=10)
        if obs.weapon == Weapon.SABRE:
            return SabreCut(zone=TargetZone.MASK, lunge=True)
        if obs.weapon == Weapon.FOIL:
            return Lunge(target=TargetZone.CHEST, depth=0.90, line=GuardLine.QUARTE)
        return BeatAttack(finish_target=TargetZone.TORSO, lunge=True)


class _CounterBot(FencerAgent):
    name = "CounterTest"

    def decide(self, obs: ObservationView):
        if obs.incoming_threat_speed > 2.5 and obs.distance_m < 2.2:
            if obs.weapon == Weapon.EPEE and self.loadout.french_grip:
                return StopHit(target=TargetZone.HAND, retreat=True)
            return ParryRiposte(use_duck=(obs.my_stamina > 0.45))
        if self.runner.is_running:
            return None
        if obs.distance_m < 1.8:
            return Lunge(target=TargetZone.TORSO, depth=0.75)
        return HoldMeasure(target_dist_m=2.10, stance=Stance.STANDARD, duration_ticks=10)


def test_zero_sum_stats_projection():
    s = FencerStats.normalized([1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    w = np.array([1.20, 1.00, 1.30, 1.00, 0.80, 0.70])
    assert abs(float(np.dot(w, s.to_list()))) < 1e-9
    assert all(-1.0 - 1e-9 <= v <= 1.0 + 1e-9 for v in s.to_list())


def test_observation_view_and_aim_solver():
    env = FencingRLVecEnv(num_envs=4, loadout=Loadout(weapon=Weapon.EPEE), seed=7)
    obs = env.reset()
    assert obs.shape == (4, OBS_DIM)
    batch = BatchObservationView(obs)
    assert np.allclose(batch.distance_m, 4.0, atol=0.1)
    assert np.all(batch.same_handed)
    assert np.allclose(batch.my_stamina, 1.0)

    v0 = batch.at(0)
    line, pitch, yaw = AimSolver.aim_at_zone(v0, TargetZone.HAND)
    assert -1.0 <= pitch <= 1.0
    assert -1.0 <= yaw <= 1.0
    assert line == v0.my_line


@pytest.mark.parametrize("weapon", [Weapon.EPEE, Weapon.FOIL, Weapon.SABRE])
def test_agent_match_and_replay_export(tmp_path, weapon: Weapon):
    a1 = _AggressorBot(
        Loadout(
            weapon=weapon,
            firmness=BladeFirmness.FIRM,
            stats=FencerStats.normalized([0.5, 0.2, 0.4, 0.2, -0.8, -0.7]),
        )
    )
    a2 = _CounterBot(
        Loadout(
            weapon=weapon,
            left_handed=True,
            french_grip=(weapon == Weapon.EPEE),
            firmness=BladeFirmness.FLEXIBLE,
            rest_arc_cm=0.5,
        )
    )
    rpath = tmp_path / f"test_{weapon.value}.replay.json"
    tel = run_match(a1, a2, seed=101, score_limit=3, max_ticks=3600, replay_path=str(rpath))
    assert tel.ticks > 0
    assert tel.score_p1 + tel.score_p2 > 0
    data = json.loads(rpath.read_text())
    assert data["weapon"] == weapon.value
    # Opposite-handed bouts always place the left-handed fencer on P1 (left) and right-handed on P2 (right)
    assert data["p1LeftHanded"] is True
    assert data.get("p2LeftHanded", False) is False
    if weapon == Weapon.EPEE:
        assert data["p1FrenchGrip"] is True


def test_round_robin():
    bots = [
        _AggressorBot(Loadout(weapon=Weapon.EPEE)),
        _CounterBot(Loadout(weapon=Weapon.EPEE, french_grip=True)),
        _CounterBot(Loadout(weapon=Weapon.EPEE, left_handed=True)),
    ]
    res = run_round_robin(bots, base_seed=200, score_limit=2)
    assert len(res) == 3
    assert all(r.ticks > 0 for r in res)


@pytest.mark.parametrize(
    "adapter_cls",
    [Raw6DAdapter, TacticalContinuousAdapter, SkillOptionAdapter],
)
def test_rl_adapters_and_vec_env(adapter_cls):
    pool = OpponentPool([lambda _s: _CounterBot(Loadout(weapon=Weapon.FOIL))], seed=11)
    env = FencingRLVecEnv(
        num_envs=8,
        loadout=Loadout(weapon=Weapon.FOIL, firmness=BladeFirmness.FLEXIBLE),
        opponent_loadout=Loadout(weapon=Weapon.FOIL, firmness=BladeFirmness.EXTRA_FIRM),
        action_adapter=adapter_cls(),
        opponent_pool=pool,
        seed=11,
        score_limit=3,
    )
    obs = env.reset()
    assert obs.shape == (8, OBS_DIM)
    rng = np.random.default_rng(0)
    for _ in range(10):
        acts = np.stack([env.action_space.sample() for _ in range(8)], axis=0)
        obs, rew, done, info = env.step(acts)
        assert obs.shape == (8, OBS_DIM)
        assert rew.shape == (8,)
        assert done.shape == (8,)
        assert np.all(np.isfinite(obs))
        assert np.all(np.isfinite(rew))


def test_gym_env_single_agent():
    env = FencingGymEnv(
        loadout=Loadout(weapon=Weapon.EPEE, french_grip=True),
        action_adapter=TacticalContinuousAdapter(frame_skip=4),
        seed=99,
        score_limit=3,
    )
    obs, info = env.reset()
    assert obs.shape == (OBS_DIM,)
    assert "state_hash" in info
    obs, rew, term, trunc, info = env.step(env.action_space.sample())
    assert obs.shape == (OBS_DIM,)
    assert isinstance(rew, float)
    assert not trunc
