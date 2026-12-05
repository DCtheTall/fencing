"""Pluggable RL ActionAdapters: `Raw6DAdapter` (60 Hz), `TacticalContinuousAdapter` (15 Hz), `SkillOptionAdapter`."""

from __future__ import annotations

from abc import ABC, abstractmethod
import gymnasium as gym
import numpy as np

from fencing_sdk.aim import AimSolver
from fencing_sdk.obs import ObservationView
from fencing_sdk.skills import (
    BeatAttack,
    Disengage,
    FeintDisengage,
    Fleche,
    Flick,
    HoldMeasure,
    Lunge,
    ParryRiposte,
    PointInLine,
    SabreCut,
    Skill,
    SkillRunner,
    StopHit,
)
from fencing_sdk.types import Arm, Footwork, GuardLine, RawAction, Stance, TargetZone, Weapon


class ActionAdapter(ABC):
    """Maps an RL policy's action into 6-float 60 Hz motor vectors for `sim_py`."""

    frame_skip: int = 1

    @property
    @abstractmethod
    def action_space(self) -> gym.Space:
        """Gymnasium action space exposed to RL algorithms."""

    def reset(self, num_envs: int = 1) -> None:
        """Reset any internal per-env skill runners."""

    @abstractmethod
    def decode_step(self, env_idx: int, action: np.ndarray, obs: ObservationView, substep: int) -> np.ndarray:
        """Return 6-float `sim_py` action vector for `env_idx` at `substep in 0..frame_skip`."""


class Raw6DAdapter(ActionAdapter):
    """Direct 6-dim continuous/hybrid action space `[fw, arm, line, pitch, yaw, stance]` at 60 Hz."""

    def __init__(self, frame_skip: int = 1) -> None:
        self.frame_skip = max(1, frame_skip)
        self._space = gym.spaces.Box(
            low=np.array([0.0, 0.0, 0.0, -1.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([5.0, 2.0, 7.0, 1.0, 1.0, 3.0], dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def action_space(self) -> gym.Space:
        return self._space

    def decode_step(self, env_idx: int, action: np.ndarray, obs: ObservationView, substep: int) -> np.ndarray:
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        out = np.zeros(6, dtype=np.float32)
        out[0] = np.clip(np.round(a[0]), 0.0, 5.0)
        out[1] = np.clip(np.round(a[1]), 0.0, 2.0)
        out[2] = np.clip(np.round(a[2]), 0.0, 7.0)
        out[3] = np.clip(a[3], -1.0, 1.0)
        out[4] = np.clip(a[4], -1.0, 1.0)
        out[5] = np.clip(np.round(a[5]), 0.0, 3.0) if len(a) >= 6 else 0.0
        return out


class TacticalContinuousAdapter(ActionAdapter):
    """Recommended 15 Hz (`frame_skip=4`) continuous tactical action space.

    8-float continuous Box in `[-1, 1]^8`:
      `a[0]`: footwork intent (`<-0.3` retreat, `[-0.3,0.3]` idle, `>0.3` advance)
      `a[1]`: explosive trigger (`>0.65` Lunge, `<-0.65` Flèche/Recover)
      `a[2]`: stance target (`<-0.5` High, `[-0.5,0.0)` Std, `[0.0,0.5)` Deep, `>=0.5` Duck)
      `a[3]`: blade mode (`<-0.5` Guard/Retract, `[-0.5,0.1)` Neutral, `[0.1,0.55)` Extend+Aim, `>=0.55` Parry/Beat)
      `a[4]`: guard line preference (`-1..+1` mapped smoothly to Quarte/Sixte/Septime/Octave/Quinte/Tierce)
      `a[5]`: target vertical aim offset `dy` (`±0.45 m`)
      `a[6]`: target lateral aim offset `dz` (`±0.35 m`)
      `a[7]`: hand/mask focus (`<-0.45` Hand, `[-0.45,0.45]` Torso, `>0.45` Mask)
    """

    def __init__(self, frame_skip: int = 4) -> None:
        self.frame_skip = max(1, frame_skip)
        self._space = gym.spaces.Box(low=-1.0, high=1.0, shape=(8,), dtype=np.float32)

    @property
    def action_space(self) -> gym.Space:
        return self._space

    def decode_step(self, env_idx: int, action: np.ndarray, obs: ObservationView, substep: int) -> np.ndarray:
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)

        # 1. Footwork & explosives
        if a[1] > 0.65:
            fw = Footwork.LUNGE
        elif a[1] < -0.65:
            fw = Footwork.RECOVER if obs.weapon == Weapon.SABRE else Footwork.FLECHE
        elif a[0] > 0.30:
            fw = Footwork.ADVANCE
        elif a[0] < -0.30:
            fw = Footwork.RETREAT
        else:
            fw = Footwork.IDLE

        # 2. Stance target
        if a[2] < -0.50:
            stance = Stance.HIGH
        elif a[2] < 0.0:
            stance = Stance.STANDARD
        elif a[2] < 0.50:
            stance = Stance.DEEP
        else:
            stance = Stance.DUCK

        # 3. Guard line
        if a[3] >= 0.55:
            line = AimSolver.best_parry_line(obs)
            arm = Arm.NEUTRAL
            _, pitch, yaw = AimSolver.aim_at_point(obs, obs.opp_foible, line=line)
        else:
            if obs.weapon == Weapon.SABRE:
                lines = (GuardLine.QUARTE, GuardLine.TIERCE, GuardLine.QUINTE, GuardLine.SECONDE)
            else:
                lines = (GuardLine.QUARTE, GuardLine.SIXTE, GuardLine.SEPTIME, GuardLine.OCTAVE)
            idx = min(len(lines) - 1, max(0, int((float(a[4]) + 1.0) * 0.5 * len(lines))))
            line = lines[idx]
            if a[3] < -0.50:
                arm = Arm.RETRACT
            elif a[3] < 0.10:
                arm = Arm.NEUTRAL
            else:
                arm = Arm.EXTEND

            zone = TargetZone.HAND if a[7] < -0.45 else (TargetZone.MASK if a[7] > 0.45 else TargetZone.TORSO)
            line, pitch, yaw = AimSolver.aim_at_zone(
                obs, zone, line=line, lead_ticks=2.0, offset_yz=(float(a[5]) * 0.45, float(a[6]) * 0.35)
            )

        return RawAction(
            footwork=fw, arm=arm, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=stance
        ).to_vec()


class SkillOptionAdapter(ActionAdapter):
    """Hierarchical / BC-friendly skill-selection adapter (12 skills + 3 continuous params at 15 Hz)."""

    NUM_SKILLS = 12

    def __init__(self, frame_skip: int = 4) -> None:
        self.frame_skip = max(1, frame_skip)
        self._runners: list[SkillRunner] = [SkillRunner()]
        self._space = gym.spaces.Box(
            low=np.array([0.0, -1.0, -1.0, -1.0], dtype=np.float32),
            high=np.array([float(self.NUM_SKILLS - 1), 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

    @property
    def action_space(self) -> gym.Space:
        return self._space

    def reset(self, num_envs: int = 1) -> None:
        self._runners = [SkillRunner() for _ in range(max(1, num_envs))]

    def _build_skill(self, skill_id: int, p0: float, p1: float, p2: float, obs: ObservationView) -> Skill:
        zone = TargetZone.HAND if p0 < -0.45 else (TargetZone.MASK if p0 > 0.45 else TargetZone.TORSO)
        offset = (p1 * 0.25, p2 * 0.25)
        if skill_id == 0:
            return HoldMeasure(target_dist_m=2.0 + 0.6 * p0, duration_ticks=self.frame_skip)
        if skill_id == 1:
            return Lunge(target=zone, depth=0.5 + 0.45 * p1, offset_yz=offset)
        if skill_id == 2:
            return Fleche(target=zone, offset_yz=offset)
        if skill_id == 3:
            return Disengage(around="under" if p1 <= 0.0 else "over", finish_target=zone, lunge=p2 > 0.0)
        if skill_id == 4:
            return BeatAttack(finish_target=zone, lunge=p2 >= -0.2)
        if skill_id == 5:
            return ParryRiposte(riposte_target=zone, use_duck=False)
        if skill_id == 6:
            return ParryRiposte(riposte_target=zone, use_duck=True)
        if skill_id == 7:
            return FeintDisengage(feint_target=TargetZone.TORSO, finish_target=zone, lunge=p2 >= 0.0)
        if skill_id == 8:
            return Flick(target=zone, lunge=p2 > 0.3)
        if skill_id == 9:
            return StopHit(target=zone, retreat=p1 >= 0.0, use_duck=p2 > 0.5)
        if skill_id == 10:
            return PointInLine(target=zone, duration_ticks=self.frame_skip * 2)
        return SabreCut(zone=zone, lunge=p2 >= 0.0)

    def decode_step(self, env_idx: int, action: np.ndarray, obs: ObservationView, substep: int) -> np.ndarray:
        while env_idx >= len(self._runners):
            self._runners.append(SkillRunner())
        runner = self._runners[env_idx]
        if substep == 0:
            a = np.asarray(action, dtype=np.float32).reshape(-1)
            skill_id = int(np.clip(np.round(a[0]), 0, self.NUM_SKILLS - 1))
            p0 = float(np.clip(a[1], -1.0, 1.0)) if len(a) > 1 else 0.0
            p1 = float(np.clip(a[2], -1.0, 1.0)) if len(a) > 2 else 0.0
            p2 = float(np.clip(a[3], -1.0, 1.0)) if len(a) > 3 else 0.0
            runner.set_skill(self._build_skill(skill_id, p0, p1, p2, obs))
        return runner.step(obs).to_vec()
