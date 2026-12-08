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
DEFAULT_BLADE_DEFENSE_CKPT = (
    _REPO_ROOT
    / "checkpoints"
    / "skills_v0_blade_defense"
    / "skills_v0_blade_defense_policy.ts.pt"
)
DEFAULT_OFFENSE_CKPT = (
    _REPO_ROOT
    / "checkpoints"
    / "skills_v0_offense_execution"
    / "skills_v0_offense_execution_policy.ts.pt"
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
        # Backward-compat with 67-dim (v0/v1/v4.5) and 69-dim (v6+) TorchScript checkpoints
        self._obs_dim = 67
        try:
            first_w = next(p for p in self._model.parameters() if p.ndim == 1)
            # in_dim = obs_dim + 9 (kinematics) + 3 (weapon) + NUM_SKILLS + 6 (goal)
            inferred = int(first_w.shape[0]) - (9 + 3 + self.NUM_SKILLS + 6)
            if inferred in (67, 69):
                self._obs_dim = inferred
        except StopIteration:
            pass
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
            raw = obs.raw[: self._obs_dim]
            prev = raw if self._prev_raw is None else self._prev_raw
            kin = _compute_kinematic_single(raw, prev, dt=self._eff_frame_skip / 60.0)
            self._prev_raw = raw.copy()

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


# ---------------------------------------------------------------------------
# Group B — Blade Defense & Contact (7 skills, 16-segment blade)
# ---------------------------------------------------------------------------


class NeuralBladeDefenseSkill(NeuralFootworkSkill):
    """Base `Skill` executing a frozen Group B (`skills_v0_blade_defense`) policy at 15 Hz."""

    name: str = "NeuralBladeDefenseSkill"
    NUM_SKILLS: int = 7
    HIDDEN_DIM: int = 192
    FRAME_SKIP: int = 4

    def __init__(
        self,
        local_skill_id: int,
        goal: Sequence[float],
        duration_ticks: int = 36,
        min_stamina: float = 0.20,
        ckpt_path: Path | str = DEFAULT_BLADE_DEFENSE_CKPT,
        **kwargs,
    ) -> None:
        kwargs.setdefault("footwork_only", False)
        super().__init__(
            local_skill_id=local_skill_id,
            goal=goal,
            duration_ticks=duration_ticks,
            min_stamina=min_stamina,
            ckpt_path=ckpt_path,
            **kwargs,
        )


class NeuralActiveParry(NeuralBladeDefenseSkill):
    """#2 Active_Parry_Deflect: active parry deflection with immediate riposte."""

    name = "NeuralActiveParry"

    def __init__(
        self,
        parry_side: float = 1.0,
        height_bias: float = 0.0,
        riposte_urgency: float = 0.85,
        duration_ticks: int = 32,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=0,
            goal=(parry_side, height_bias, riposte_urgency),
            duration_ticks=duration_ticks,
            **kwargs,
        )


class NeuralBladeBeat(NeuralBladeDefenseSkill):
    """#4 Blade_Beat_Takeover: crisp blade beat to seize Right-of-Way / clear line."""

    name = "NeuralBladeBeat"

    def __init__(
        self,
        beat_side: float = 1.0,
        intensity: float = 0.85,
        duration_ticks: int = 32,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=1,
            goal=(beat_side, intensity),
            duration_ticks=duration_ticks,
            **kwargs,
        )


class NeuralOppositionBind(NeuralBladeDefenseSkill):
    """#8 Opposition_Bind_Drive: diagonal forte-on-foible opposition bind & drive."""

    name = "NeuralOppositionBind"

    def __init__(
        self,
        bind_line: float = 1.0,
        drive_pressure: float = 0.85,
        duration_ticks: int = 44,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=2,
            goal=(bind_line, drive_pressure),
            duration_ticks=duration_ticks,
            **kwargs,
        )


class NeuralPointInLine(NeuralBladeDefenseSkill):
    """#9 Point_In_Line_Hold: steady extended Point-in-Line threat resisting beats."""

    name = "NeuralPointInLine"

    def __init__(
        self,
        threat_intensity: float = 0.80,
        target_y_bias: float = 0.0,
        duration_ticks: int = 40,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=3,
            goal=(threat_intensity, target_y_bias),
            duration_ticks=duration_ticks,
            **kwargs,
        )


class NeuralCircularParry(NeuralBladeDefenseSkill):
    """#16 Circular_Counter_Parry: circular counter-parry catching feint-disengages."""

    name = "NeuralCircularParry"

    def __init__(
        self,
        sweep_dir: float = 1.0,
        target_line: float = 0.0,
        duration_ticks: int = 32,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=4,
            goal=(sweep_dir, target_line),
            duration_ticks=duration_ticks,
            **kwargs,
        )


class NeuralPriseDeFer(NeuralBladeDefenseSkill):
    """#17 Prise_De_Fer_Transport: continuous blade-taking transport (envelopment/croisé)."""

    name = "NeuralPriseDeFer"

    def __init__(
        self,
        transport_mode: float = 1.0,
        side_bias: float = 0.5,
        duration_ticks: int = 48,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=5,
            goal=(transport_mode, side_bias),
            duration_ticks=duration_ticks,
            **kwargs,
        )


class NeuralYieldingParry(NeuralBladeDefenseSkill):
    """#26 Yielding_Parry_Cede: cede under heavy bind pressure and slip counter-riposte."""

    name = "NeuralYieldingParry"

    def __init__(
        self,
        cede_side: float = 1.0,
        counter_y: float = -0.05,
        counter_z: float = 0.0,
        duration_ticks: int = 36,
        **kwargs,
    ) -> None:
        super().__init__(
            local_skill_id=6,
            goal=(cede_side, counter_y, counter_z),
            duration_ticks=duration_ticks,
            **kwargs,
        )


# ---------------------------------------------------------------------------
# Group C — Offensive Point, Flick & Edge Execution (11 skills, 16-segment)
# ---------------------------------------------------------------------------


class NeuralOffenseSkill(NeuralFootworkSkill):
    """Base `Skill` executing a frozen Group C (`skills_v0_offense_execution`) policy at 15 Hz."""

    name: str = "NeuralOffenseSkill"
    NUM_SKILLS: int = 11
    HIDDEN_DIM: int = 256
    FRAME_SKIP: int = 4

    def __init__(
        self,
        local_skill_id: int,
        goal: Sequence[float],
        duration_ticks: int = 28,
        min_stamina: float = 0.20,
        ckpt_path: Path | str = DEFAULT_OFFENSE_CKPT,
        **kwargs,
    ) -> None:
        kwargs.setdefault("footwork_only", False)
        super().__init__(
            local_skill_id=local_skill_id,
            goal=goal,
            duration_ticks=duration_ticks,
            min_stamina=min_stamina,
            ckpt_path=ckpt_path,
            **kwargs,
        )


class NeuralFeintDisengage(NeuralOffenseSkill):
    """#3 Feint_Disengage_Evade: feint line A then disengage cleanly around opponent parry."""

    name = "NeuralFeintDisengage"

    def __init__(self, feint_line_bias: float = 1.0, target_y: float = -0.05, target_z: float = 0.0, duration_ticks: int = 28, **kwargs) -> None:
        super().__init__(local_skill_id=0, goal=(feint_line_bias, target_y, target_z), duration_ticks=duration_ticks, **kwargs)


class NeuralPrecisionThrust(NeuralOffenseSkill):
    """#6 Precision_Thrust_360: direct high-velocity point thrust to goal `(y, z)`."""

    name = "NeuralPrecisionThrust"

    def __init__(self, target_y: float = -0.05, target_z: float = 0.0, commitment: float = 0.90, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(local_skill_id=1, goal=(target_y, target_z, commitment), duration_ticks=duration_ticks, **kwargs)


class NeuralAngledFlick(NeuralOffenseSkill):
    """#7 Angled_Flick_Thrust: elastic curved wrist flick whipping over/around guard."""

    name = "NeuralAngledFlick"

    def __init__(self, target_y: float = 0.05, target_z: float = 0.0, whip_angle: float = 0.5, duration_ticks: int = 28, **kwargs) -> None:
        super().__init__(local_skill_id=2, goal=(target_y, target_z, whip_angle), duration_ticks=duration_ticks, **kwargs)


class NeuralLimbStopHit(NeuralOffenseSkill):
    """#10 Limb_Stop_Hit_Snipe: shallow-distance stop-hit snipe onto advancing arm/wrist."""

    name = "NeuralLimbStopHit"

    def __init__(self, target_limb_idx: float = 0.0, max_ext_depth: float = 0.65, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(local_skill_id=3, goal=(target_limb_idx, max_ext_depth), duration_ticks=duration_ticks, **kwargs)


class NeuralEdgeCutArc(NeuralOffenseSkill):
    """#12 Edge_Cut_Arc_360: high-velocity Sabre tangential cutting arc around guard."""

    name = "NeuralEdgeCutArc"

    def __init__(self, cut_zone_idx: float = 0.0, approach_angle: float = 0.0, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(local_skill_id=4, goal=(cut_zone_idx, approach_angle), duration_ticks=duration_ticks, **kwargs)


class NeuralCoupeCutOver(NeuralOffenseSkill):
    """#18 Coupe_Cut_Over_Entry: cut-over clearing opponent tip before dropping into target."""

    name = "NeuralCoupeCutOver"

    def __init__(self, target_y: float = -0.05, target_z: float = 0.0, lift_clearance_m: float = 0.16, duration_ticks: int = 28, **kwargs) -> None:
        super().__init__(local_skill_id=5, goal=(target_y, target_z, lift_clearance_m), duration_ticks=duration_ticks, **kwargs)


class NeuralInfightingRemise(NeuralOffenseSkill):
    """#19 Infighting_Close_Remise: tucked-elbow close-quarters remise before corps-à-corps."""

    name = "NeuralInfightingRemise"

    def __init__(self, target_y: float = -0.08, target_z: float = 0.0, elbow_tuck: float = 0.75, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(local_skill_id=6, goal=(target_y, target_z, elbow_tuck), duration_ticks=duration_ticks, **kwargs)


class NeuralDerobementEvade(NeuralOffenseSkill):
    """#20 Derobement_Blade_Evade: evade sweeping beats/prises-de-fer while maintaining threat."""

    name = "NeuralDerobementEvade"

    def __init__(self, anchor_y: float = 0.0, anchor_z: float = 0.0, evasion_radius_m: float = 0.18, duration_ticks: int = 28, **kwargs) -> None:
        super().__init__(local_skill_id=7, goal=(anchor_y, anchor_z, evasion_radius_m), duration_ticks=duration_ticks, **kwargs)


class NeuralEpeeHandPick(NeuralOffenseSkill):
    """#22 Epee_Bell_Guard_Hand_Pick: long-range Épée wrist/forearm pick clearing bell guard."""

    name = "NeuralEpeeHandPick"

    def __init__(self, hand_sector: float = 0.0, guard_clearance_m: float = 0.10, duration_ticks: int = 28, **kwargs) -> None:
        super().__init__(local_skill_id=8, goal=(hand_sector, guard_clearance_m), duration_ticks=duration_ticks, **kwargs)


class NeuralUnderGuardFlick(NeuralOffenseSkill):
    """#23 Under_Guard_Flank_Flick: inverted upward flick underneath an elevated guard."""

    name = "NeuralUnderGuardFlick"

    def __init__(self, low_target_y: float = -0.20, low_target_z: float = 0.0, inversion_roll: float = 0.5, duration_ticks: int = 28, **kwargs) -> None:
        super().__init__(local_skill_id=9, goal=(low_target_y, low_target_z, inversion_roll), duration_ticks=duration_ticks, **kwargs)


class NeuralSabreWhipOver(NeuralOffenseSkill):
    """#24 Sabre_Whip_Over_Parry_Cut: elastic foible whip-over cut beating Quinte/Tierce parries."""

    name = "NeuralSabreWhipOver"

    def __init__(self, over_parry_target: float = 0.5, whip_timing: float = 0.0, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(local_skill_id=10, goal=(over_parry_target, whip_timing), duration_ticks=duration_ticks, **kwargs)
