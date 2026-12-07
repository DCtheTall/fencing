"""Frozen TorchScript wrappers for the 35 Stage-1 `v1` (and Phase 1.5 adversarial) neural skills.

All 35 skills run on 16-segment elastic blades at 15 Hz (`frame_skip=4`).
Kept separate from `neural.py` (`v0`) so `v4.3` (`v1`) and `v4.2` (`v0`) bots can compete head-to-head
in the same process without checkpoint/dimension collisions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence
import numpy as np

from fencing_sdk.skills.neural import NeuralFootworkSkill

_REPO_ROOT = Path(__file__).resolve().parents[3]
V1_A_CKPT = _REPO_ROOT / "checkpoints" / "skills_v1_footwork_evasion" / "skills_v1_footwork_evasion_policy.ts.pt"
V1_B_CKPT = _REPO_ROOT / "checkpoints" / "skills_v1_blade_defense" / "skills_v1_blade_defense_policy.ts.pt"
V1_C_CKPT = _REPO_ROOT / "checkpoints" / "skills_v1_offense_execution" / "skills_v1_offense_execution_policy.ts.pt"


# ---------------------------------------------------------------------------
# Group A v1 — Footwork, Distance & Evasion (7 skills, h=192, 16-seg)
# ---------------------------------------------------------------------------


class NeuralFootworkV1(NeuralFootworkSkill):
    name: str = "NeuralFootworkV1"
    NUM_SKILLS: int = 7
    HIDDEN_DIM: int = 192

    def __init__(self, local_skill_id: int, goal: Sequence[float], duration_ticks: int = 28, ckpt_path: Path | str = V1_A_CKPT, **kwargs) -> None:
        kwargs.setdefault("footwork_only", False)
        super().__init__(local_skill_id=local_skill_id, goal=goal, duration_ticks=duration_ticks, ckpt_path=ckpt_path, **kwargs)


class V1MicroSpacing(NeuralFootworkV1):
    name = "V1MicroSpacing"
    def __init__(self, desired_dist_m: float = 2.20, guard_height_bias: float = 0.0, duration_ticks: int = 20, **kwargs) -> None:
        super().__init__(0, (float(np.clip(desired_dist_m, 1.75, 2.75)), float(np.clip(guard_height_bias, -1.0, 1.0))), duration_ticks, **kwargs)


class V1PullShort(NeuralFootworkV1):
    name = "V1PullShort"
    def __init__(self, counter_y: float = -0.05, counter_z: float = 0.0, safety_margin_m: float = 0.22, duration_ticks: int = 20, **kwargs) -> None:
        super().__init__(1, (counter_y, counter_z, safety_margin_m), duration_ticks, **kwargs)


class V1BoxLaunch(NeuralFootworkV1):
    name = "V1BoxLaunch"
    def __init__(self, launch_intensity: float = 0.90, initial_line_bias: float = 0.0, duration_ticks: int = 16, **kwargs) -> None:
        super().__init__(2, (launch_intensity, initial_line_bias), duration_ticks, **kwargs)


class V1FlecheBurst(NeuralFootworkV1):
    name = "V1FlecheBurst"
    def __init__(self, target_y: float = -0.06, target_z: float = 0.0, pass_side: float = 1.0, duration_ticks: int = 20, **kwargs) -> None:
        super().__init__(3, (target_y, target_z, pass_side), duration_ticks, **kwargs)


class V1EsquiveVoid(NeuralFootworkV1):
    name = "V1EsquiveVoid"
    def __init__(self, counter_y: float = -0.14, counter_z: float = 0.0, duration_ticks: int = 20, **kwargs) -> None:
        super().__init__(4, (1.0, counter_y, counter_z), duration_ticks, **kwargs)


class V1SkyhookCounter(NeuralFootworkV1):
    name = "V1SkyhookCounter"
    def __init__(self, arm_zone_bias: float = 0.0, evasion_depth: float = 0.85, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(5, (arm_zone_bias, evasion_depth), duration_ticks, **kwargs)


class V1SabreShieldedMarch(NeuralFootworkV1):
    """#27 Sabre_Shielded_March_Advance: knuckle-bow occluded march holding RoW vs arm counters."""
    name = "V1SabreShieldedMarch"
    def __init__(self, march_tempo: float = 0.85, shield_side: float = 1.0, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(6, (march_tempo, shield_side), duration_ticks, **kwargs)


# ---------------------------------------------------------------------------
# Group B v1 — Blade Defense & Contact (12 skills, h=256, 16-seg)
# ---------------------------------------------------------------------------


class NeuralBladeDefenseV1(NeuralFootworkSkill):
    name: str = "NeuralBladeDefenseV1"
    NUM_SKILLS: int = 12
    HIDDEN_DIM: int = 256

    def __init__(self, local_skill_id: int, goal: Sequence[float], duration_ticks: int = 24, ckpt_path: Path | str = V1_B_CKPT, **kwargs) -> None:
        kwargs.setdefault("footwork_only", False)
        super().__init__(local_skill_id=local_skill_id, goal=goal, duration_ticks=duration_ticks, ckpt_path=ckpt_path, **kwargs)

    def _should_abort(self, obs) -> bool:
        if super()._should_abort(obs):
            return True
        # Release defensive lock cleanly if opponent pulled out of measure without RoW
        if self.ticks >= 8 and not obs.opp_has_row and not obs.opp_lunging and obs.distance_m > 2.42:
            return True
        return False


class V1ActiveParry(NeuralBladeDefenseV1):
    name = "V1ActiveParry"
    def __init__(self, parry_side: float = 1.0, height_bias: float = 0.0, riposte_urgency: float = 0.90, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(0, (parry_side, height_bias, riposte_urgency), duration_ticks, **kwargs)


class V1BladeBeat(NeuralBladeDefenseV1):
    name = "V1BladeBeat"
    def __init__(self, beat_side: float = 1.0, intensity: float = 0.90, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(1, (beat_side, intensity), duration_ticks, **kwargs)


class V1OppositionBind(NeuralBladeDefenseV1):
    name = "V1OppositionBind"
    def __init__(self, bind_line: float = 1.0, drive_pressure: float = 0.90, duration_ticks: int = 32, **kwargs) -> None:
        super().__init__(2, (bind_line, drive_pressure), duration_ticks, **kwargs)


class V1PointInLine(NeuralBladeDefenseV1):
    name = "V1PointInLine"
    def __init__(self, threat_intensity: float = 0.85, target_y_bias: float = 0.0, duration_ticks: int = 28, **kwargs) -> None:
        super().__init__(3, (threat_intensity, target_y_bias), duration_ticks, **kwargs)


class V1CircularParry(NeuralBladeDefenseV1):
    name = "V1CircularParry"
    def __init__(self, sweep_dir: float = 1.0, target_line: float = 0.0, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(4, (sweep_dir, target_line), duration_ticks, **kwargs)


class V1PriseDeFer(NeuralBladeDefenseV1):
    name = "V1PriseDeFer"
    def __init__(self, transport_mode: float = 1.0, side_bias: float = 1.0, duration_ticks: int = 36, **kwargs) -> None:
        super().__init__(5, (transport_mode, side_bias), duration_ticks, **kwargs)


class V1YieldingParry(NeuralBladeDefenseV1):
    name = "V1YieldingParry"
    def __init__(self, cede_side: float = 1.0, counter_y: float = -0.05, counter_z: float = 0.0, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(6, (cede_side, counter_y, counter_z), duration_ticks, **kwargs)


class V1LowInvitationParry(NeuralBladeDefenseV1):
    """#28 Low_Invitation_Parry_Riposte."""
    name = "V1LowInvitationParry"
    def __init__(self, invite_depth: float = 0.75, riposte_urgency: float = 0.90, duration_ticks: int = 28, **kwargs) -> None:
        super().__init__(7, (invite_depth, riposte_urgency), duration_ticks, **kwargs)


class V1InfightingPrimeQuinte(NeuralBladeDefenseV1):
    """#29 Infighting_Prime_Quinte_Parry."""
    name = "V1InfightingPrimeQuinte"
    def __init__(self, guard_choice: float = 1.0, riposte_y: float = -0.05, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(8, (guard_choice, riposte_y), duration_ticks, **kwargs)


class V1OppositionCounterShield(NeuralBladeDefenseV1):
    """#30 Opposition_Counter_Hit_Shield."""
    name = "V1OppositionCounterShield"
    def __init__(self, shield_side: float = 1.0, counter_y: float = -0.04, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(9, (shield_side, counter_y), duration_ticks, **kwargs)


class V1LowLineSweepParry(NeuralBladeDefenseV1):
    """#31 Low_Line_Sweep_Parry_Riposte."""
    name = "V1LowLineSweepParry"
    def __init__(self, sweep_line: float = 1.0, riposte_urgency: float = 0.90, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(10, (sweep_line, riposte_urgency), duration_ticks, **kwargs)


class V1ExtendedCounterParry(NeuralBladeDefenseV1):
    """#32 Extended_Counter_Parry_Riposte."""
    name = "V1ExtendedCounterParry"
    def __init__(self, counter_side: float = 1.0, riposte_urgency: float = 0.90, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(11, (counter_side, riposte_urgency), duration_ticks, **kwargs)


# ---------------------------------------------------------------------------
# Group C v1 — Offensive Point, Flick & Edge Execution (16 skills, h=256, 16-seg)
# ---------------------------------------------------------------------------


class NeuralOffenseV1(NeuralFootworkSkill):
    name: str = "NeuralOffenseV1"
    NUM_SKILLS: int = 16
    HIDDEN_DIM: int = 256

    def __init__(self, local_skill_id: int, goal: Sequence[float], duration_ticks: int = 24, ckpt_path: Path | str = V1_C_CKPT, **kwargs) -> None:
        kwargs.setdefault("footwork_only", False)
        super().__init__(local_skill_id=local_skill_id, goal=goal, duration_ticks=duration_ticks, ckpt_path=ckpt_path, **kwargs)


class V1FeintDisengage(NeuralOffenseV1):
    name = "V1FeintDisengage"
    def __init__(self, feint_line_bias: float = 1.0, target_y: float = -0.05, target_z: float = 0.0, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(0, (feint_line_bias, target_y, target_z), duration_ticks, **kwargs)


class V1PrecisionThrust(NeuralOffenseV1):
    name = "V1PrecisionThrust"
    def __init__(self, target_y: float = -0.05, target_z: float = 0.0, commitment: float = 0.90, duration_ticks: int = 22, **kwargs) -> None:
        super().__init__(1, (target_y, target_z, commitment), duration_ticks, **kwargs)


class V1AngledFlick(NeuralOffenseV1):
    name = "V1AngledFlick"
    def __init__(self, target_y: float = 0.05, target_z: float = 0.0, whip_angle: float = 0.5, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(2, (target_y, target_z, whip_angle), duration_ticks, **kwargs)


class V1LimbStopHit(NeuralOffenseV1):
    name = "V1LimbStopHit"
    def __init__(self, target_limb_idx: float = 0.0, max_ext_depth: float = 0.65, duration_ticks: int = 20, **kwargs) -> None:
        super().__init__(3, (target_limb_idx, max_ext_depth), duration_ticks, **kwargs)


class V1EdgeCutArc(NeuralOffenseV1):
    name = "V1EdgeCutArc"
    def __init__(self, cut_zone_idx: float = 0.0, approach_angle: float = 0.0, duration_ticks: int = 22, **kwargs) -> None:
        super().__init__(4, (cut_zone_idx, approach_angle), duration_ticks, **kwargs)


class V1CoupeCutOver(NeuralOffenseV1):
    name = "V1CoupeCutOver"
    def __init__(self, target_y: float = -0.05, target_z: float = 0.0, lift_clearance_m: float = 0.16, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(5, (target_y, target_z, lift_clearance_m), duration_ticks, **kwargs)


class V1InfightingRemise(NeuralOffenseV1):
    name = "V1InfightingRemise"
    def __init__(self, target_y: float = -0.08, target_z: float = 0.0, elbow_tuck: float = 0.80, duration_ticks: int = 20, **kwargs) -> None:
        super().__init__(6, (target_y, target_z, elbow_tuck), duration_ticks, **kwargs)


class V1DerobementEvade(NeuralOffenseV1):
    name = "V1DerobementEvade"
    def __init__(self, anchor_y: float = 0.0, anchor_z: float = 0.0, evasion_radius_m: float = 0.18, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(7, (anchor_y, anchor_z, evasion_radius_m), duration_ticks, **kwargs)


class V1EpeeHandPick(NeuralOffenseV1):
    name = "V1EpeeHandPick"
    def __init__(self, hand_sector: float = 0.0, guard_clearance_m: float = 0.10, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(8, (hand_sector, guard_clearance_m), duration_ticks, **kwargs)


class V1UnderGuardFlick(NeuralOffenseV1):
    name = "V1UnderGuardFlick"
    def __init__(self, low_target_y: float = -0.20, low_target_z: float = 0.0, inversion_roll: float = 0.5, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(9, (low_target_y, low_target_z, inversion_roll), duration_ticks, **kwargs)


class V1SabreWhipOver(NeuralOffenseV1):
    name = "V1SabreWhipOver"
    def __init__(self, over_parry_target: float = 0.5, whip_timing: float = 0.0, duration_ticks: int = 22, **kwargs) -> None:
        super().__init__(10, (over_parry_target, whip_timing), duration_ticks, **kwargs)


class V1AbsenceOfBlade(NeuralOffenseV1):
    """#33 Absence_Of_Blade_Entry."""
    name = "V1AbsenceOfBlade"
    def __init__(self, absence_side: float = 1.0, entry_tempo: float = 0.80, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(11, (absence_side, entry_tempo), duration_ticks, **kwargs)


class V1AttackInPrep(NeuralOffenseV1):
    """#34 Attack_In_Prep_Snap."""
    name = "V1AttackInPrep"
    def __init__(self, snap_urgency: float = 0.90, target_y: float = 0.0, duration_ticks: int = 22, **kwargs) -> None:
        super().__init__(12, (snap_urgency, target_y), duration_ticks, **kwargs)


class V1FalseBeatBait(NeuralOffenseV1):
    """#35 False_Beat_Bait_Entry."""
    name = "V1FalseBeatBait"
    def __init__(self, bait_side: float = 1.0, finish_y: float = -0.05, duration_ticks: int = 24, **kwargs) -> None:
        super().__init__(13, (bait_side, finish_y), duration_ticks, **kwargs)


class V1CouleGlide(NeuralOffenseV1):
    """#36 Coule_Glide_Pressure_Entry."""
    name = "V1CouleGlide"
    def __init__(self, glide_side: float = 1.0, drive_bias: float = 0.85, duration_ticks: int = 28, **kwargs) -> None:
        super().__init__(14, (glide_side, drive_bias), duration_ticks, **kwargs)


class V1SabreCenterlineThrust(NeuralOffenseV1):
    """#37 Sabre_Centerline_Point_Thrust."""
    name = "V1SabreCenterlineThrust"
    def __init__(self, thrust_height: float = 0.05, commitment: float = 0.90, duration_ticks: int = 20, **kwargs) -> None:
        super().__init__(15, (thrust_height, commitment), duration_ticks, **kwargs)
