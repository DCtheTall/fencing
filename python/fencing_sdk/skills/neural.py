"""Frozen TorchScript neural micro-skill wrappers compatible with `fencing_sdk.Skill` and `SkillRunner`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence
import numpy as np
import torch

from fencing_sdk.aim import AimSolver
from fencing_sdk.obs import ObservationView
from fencing_sdk.skills.base import Skill, SkillStatus
from fencing_sdk.types import Arm, Footwork, GuardLine, RawAction, Stance, TargetZone, Weapon

_REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FOOTWORK_CKPT = (
    _REPO_ROOT
    / "checkpoints"
    / "skills_v0_footwork_evasion"
    / "skills_v0_footwork_evasion_policy.ts.pt"
)
_WEAPON_TO_IDX = {"epee": 0, "foil": 1, "sabre": 2}


@lru_cache(maxsize=8)
def _load_ts_model(path_str: str) -> torch.jit.ScriptModule:
    torch.set_num_threads(1)
    model = torch.jit.load(path_str, map_location="cpu")
    model.eval()
    return model


def _compute_kinematic_single(obs: np.ndarray, prev_obs: np.ndarray, dt: float) -> np.ndarray:
    """Computes the exact 76-dim augmented ego observation used during Stage 1 RL training."""
    my_vx = float(obs[3]) * 5.0
    d_arm = (float(obs[7]) - float(prev_obs[7])) / max(dt, 1e-4)
    hilt_vx = my_vx + d_arm * 0.55

    my_tip_vel = obs[55:58] * 15.0
    opp_tip_vel = obs[58:61] * 15.0

    hand_rel = my_tip_vel.copy()
    hand_rel[0] -= hilt_vx
    hand_rel /= 15.0

    threat_rel = opp_tip_vel.copy()
    threat_rel[0] -= my_vx
    threat_rel /= 15.0

    opp_tip_dist = np.array([float(np.linalg.norm(obs[39:42]))], dtype=np.float32)
    incoming_spd = np.array([float(-threat_rel[0])], dtype=np.float32)
    blade_gap = np.array([float(np.linalg.norm(obs[21:24] - obs[36:39]))], dtype=np.float32)

    return np.concatenate(
        [obs, hand_rel, threat_rel, opp_tip_dist, incoming_spd, blade_gap]
    ).astype(np.float32, copy=False)


class NeuralFootworkSkill(Skill):
    """Base `Skill` executing a frozen Group A (`skills_v0_footwork_evasion`) policy at 15 Hz.

    Holds each predicted `RawAction` for `frame_skip=4` ticks so it strictly respects the
    15 aps tournament `ActionRateLimiter` and runs deterministically on CPU.
    """

    name: str = "NeuralFootworkSkill"
    NUM_SKILLS: int = 6
    HIDDEN_DIM: int = 192
    FRAME_SKIP: int = 4

    def __init__(
        self,
        local_skill_id: int,
        goal: Sequence[float],
        duration_ticks: int = 28,
        min_stamina: float = 0.22,
        footwork_only: bool = False,
        target_zone: TargetZone | None = None,
        blade_line: GuardLine | None = None,
        arm_mode: str = "auto",
        abort_on_opp_row: bool = False,
        skill_level: float = 1.0,
        seed: int = 0,
        ckpt_path: Path | str = DEFAULT_FOOTWORK_CKPT,
    ) -> None:
        super().__init__()
        self.local_skill_id = int(local_skill_id)
        g = np.zeros(6, dtype=np.float32)
        n = min(6, len(goal))
        g[:n] = np.asarray(goal[:n], dtype=np.float32)
        self.goal = g
        self.duration_ticks = max(4, int(duration_ticks))
        self.min_stamina = float(min_stamina)
        self.footwork_only = bool(footwork_only)
        self.target_zone = target_zone
        self.blade_line = blade_line
        self.arm_mode = arm_mode  # "auto", "extend", "neutral", "neural"
        self.abort_on_opp_row = bool(abort_on_opp_row)
        self.skill_level = float(np.clip(skill_level, 0.0, 1.0))
        self._eff_frame_skip = int(round(self.FRAME_SKIP + (1.0 - self.skill_level) * 6.0))
        self._rng = np.random.default_rng(seed)
        self._model = _load_ts_model(str(ckpt_path))
        self._h = torch.zeros(1, 1, self.HIDDEN_DIM, dtype=torch.float32)
        self._prev_raw: np.ndarray | None = None
        self._cached = RawAction()
        self._skill_oh = np.zeros(self.NUM_SKILLS, dtype=np.float32)
        self._skill_oh[self.local_skill_id] = 1.0

    def reset(self) -> None:
        super().reset()
        self._h.zero_()
        self._prev_raw = None

    def _should_abort(self, obs: ObservationView) -> bool:
        if obs.my_stamina < self.min_stamina and self.ticks >= 4:
            return True
        if self.abort_on_opp_row and obs.opp_has_row and obs.distance_m < 2.25 and self.ticks >= 2:
            return True
        return False

    def step(self, obs: ObservationView) -> tuple[RawAction, SkillStatus]:
        if self.ticks % self._eff_frame_skip == 0:
            prev = obs.raw if self._prev_raw is None else self._prev_raw
            kin = _compute_kinematic_single(obs.raw, prev, dt=self._eff_frame_skip / 60.0)
            self._prev_raw = obs.raw.copy()

            w_oh = np.zeros(3, dtype=np.float32)
            w_oh[_WEAPON_TO_IDX.get(obs.weapon.value, 0)] = 1.0

            x = torch.from_numpy(
                np.concatenate([kin, w_oh, self._skill_oh, self.goal])[None, :]
            )
            is_sabre = torch.tensor([obs.weapon == Weapon.SABRE], dtype=torch.bool)
            with torch.inference_mode():
                act, self._h = self._model(x, self._h, is_sabre)
            v = act[0].numpy()

            fw = Footwork(max(0, min(5, int(round(float(v[0]))))))
            if obs.weapon == Weapon.SABRE and fw == Footwork.FLECHE:
                fw = Footwork.LUNGE
            stance = Stance(max(0, min(3, int(round(float(v[5]))))))

            if self.footwork_only:
                zone = self.target_zone
                if zone is None:
                    zone = TargetZone.TORSO if obs.weapon == Weapon.FOIL else (TargetZone.MASK if obs.weapon == Weapon.SABRE else TargetZone.CHEST)
                chosen_line = self.blade_line if self.blade_line is not None else (
                    AimSolver.counter_opposition_line(obs) if obs.weapon == Weapon.EPEE else obs.my_line
                )
                line, pitch, yaw = AimSolver.aim_at_zone(
                    obs, zone, line=chosen_line, lead_ticks=2.5, flat_reach=(obs.weapon == Weapon.EPEE)
                )
                if self.arm_mode == "extend":
                    arm = Arm.EXTEND
                elif self.arm_mode == "neutral":
                    arm = Arm.NEUTRAL
                elif self.arm_mode == "neural":
                    arm = Arm(max(0, min(2, int(round(float(v[1]))))))
                else:
                    arm = Arm.EXTEND if fw in (Footwork.LUNGE, Footwork.FLECHE) else Arm.NEUTRAL
                pitch = float(np.clip(round(pitch * 25.0) / 25.0, -1.0, 1.0))
                yaw = float(np.clip(round(yaw * 25.0) / 25.0, -1.0, 1.0))
            else:
                arm = Arm(max(0, min(2, int(round(float(v[1]))))))
                line = GuardLine(max(0, min(7, int(round(float(v[2]))))))
                # Quantize wrist slightly (0.04) to avoid unnecessary 15 aps budget churn
                pitch = float(np.clip(round(float(v[3]) * 25.0) / 25.0, -1.0, 1.0))
                yaw = float(np.clip(round(float(v[4]) * 25.0) / 25.0, -1.0, 1.0))

            if self.skill_level < 0.999:
                imp = 1.0 - self.skill_level
                # Execution hesitation & aim jitter proportional to (1 - skill_level)
                if self._rng.random() < 0.40 * imp:
                    fw = Footwork.IDLE
                if not self.footwork_only:
                    pitch = float(np.clip(pitch + self._rng.normal(0.0, 0.25 * imp), -1.0, 1.0))
                    yaw = float(np.clip(yaw + self._rng.normal(0.0, 0.25 * imp), -1.0, 1.0))

            self._cached = RawAction(
                footwork=fw, arm=arm, line=line, wrist_pitch=pitch, wrist_yaw=yaw, stance=stance
            )

        done = (self.ticks + 1 >= self.duration_ticks) or self._should_abort(obs)
        return self._cached, (SkillStatus.DONE if done else SkillStatus.RUNNING)


class NeuralMicroSpacing(NeuralFootworkSkill):
    """#1 Micro_Spacing_Footwork: adaptive distance & threat-aligned guard tracking."""

    name = "NeuralMicroSpacing"

    def __init__(
        self,
        desired_dist_m: float = 2.20,
        guard_height_bias: float = 0.0,
        duration_ticks: int = 20,
        min_stamina: float = 0.25,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=0,
            goal=(float(np.clip(desired_dist_m, 1.75, 2.75)), float(np.clip(guard_height_bias, -1.0, 1.0))),
            duration_ticks=duration_ticks,
            min_stamina=min_stamina,
            **kwargs,
        )


class NeuralPullShort(NeuralFootworkSkill):
    """#5 Pull_Short_Whiff_Punish: explosive pull-short evasion into immediate counter-lunge/cut."""

    name = "NeuralPullShort"

    def __init__(
        self,
        counter_y: float = -0.05,
        counter_z: float = 0.0,
        safety_margin_m: float = 0.20,
        duration_ticks: int = 28,
        min_stamina: float = 0.22,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=1,
            goal=(counter_y, counter_z, safety_margin_m),
            duration_ticks=duration_ticks,
            min_stamina=min_stamina,
            **kwargs,
        )


class NeuralBoxLaunch(NeuralFootworkSkill):
    """#11 Box_Explosive_Launch: frame-1 off-the-line Sabre/Foil Right-of-Way burst."""

    name = "NeuralBoxLaunch"

    def __init__(
        self,
        launch_intensity: float = 0.90,
        initial_line_bias: float = 0.0,
        duration_ticks: int = 24,
        min_stamina: float = 0.20,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=2,
            goal=(launch_intensity, initial_line_bias),
            duration_ticks=duration_ticks,
            min_stamina=min_stamina,
            **kwargs,
        )


class NeuralFlecheBurst(NeuralFootworkSkill):
    """#14 Fleche_Crossing_Burst: straight-arm high-velocity Épée/Foil flèche burst."""

    name = "NeuralFlecheBurst"

    def __init__(
        self,
        target_y: float = -0.05,
        target_z: float = 0.0,
        pass_side: float = 1.0,
        duration_ticks: int = 24,
        min_stamina: float = 0.24,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=3,
            goal=(target_y, target_z, pass_side),
            duration_ticks=duration_ticks,
            min_stamina=min_stamina,
            **kwargs,
        )


class NeuralEsquiveVoid(NeuralFootworkSkill):
    """#15 Esquive_Counter_Void: passata-sotto Duck evasion with simultaneous counter-hit."""

    name = "NeuralEsquiveVoid"

    def __init__(
        self,
        counter_y: float = -0.14,
        counter_z: float = 0.0,
        duration_ticks: int = 24,
        min_stamina: float = 0.24,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=4,
            goal=(1.0, counter_y, counter_z),
            duration_ticks=duration_ticks,
            min_stamina=min_stamina,
            **kwargs,
        )


class NeuralSkyhookCounter(NeuralFootworkSkill):
    """#25 Sabre_Skyhook_Arm_Counter: evasive snap-cut onto marching Sabre attacker's forearm/wrist."""

    name = "NeuralSkyhookCounter"

    def __init__(
        self,
        arm_zone_bias: float = 0.0,
        evasion_depth: float = 0.80,
        duration_ticks: int = 24,
        min_stamina: float = 0.22,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=5,
            goal=(arm_zone_bias, evasion_depth),
            duration_ticks=duration_ticks,
            min_stamina=min_stamina,
            **kwargs,
        )
