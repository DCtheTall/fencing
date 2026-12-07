"""Frozen TorchScript wrappers for the 35 Phase 1.5 `v4.5` (u=5000 speed-bonus + fast-lunge parry) skills.

Points to `checkpoints/skills_v1_adversarial_v4_5/skills_v1_*/*_policy.ts.pt`.
Kept separate from `neural_v1_adv.py` (`v4.4`), `neural_v1.py` (`v4.3`), and `neural.py` (`v4.2`)
so all generations can compete head-to-head in the same process without checkpoint collisions.
"""

from __future__ import annotations

from pathlib import Path

from fencing_sdk.skills.neural_v1 import (
    V1AbsenceOfBlade,
    V1ActiveParry,
    V1AngledFlick,
    V1AttackInPrep,
    V1BladeBeat,
    V1BoxLaunch,
    V1CircularParry,
    V1CouleGlide,
    V1CoupeCutOver,
    V1DerobementEvade,
    V1EdgeCutArc,
    V1EpeeHandPick,
    V1EsquiveVoid,
    V1ExtendedCounterParry,
    V1FalseBeatBait,
    V1FeintDisengage,
    V1FlecheBurst,
    V1InfightingPrimeQuinte,
    V1InfightingRemise,
    V1LimbStopHit,
    V1LowInvitationParry,
    V1LowLineSweepParry,
    V1MicroSpacing,
    V1OppositionBind,
    V1OppositionCounterShield,
    V1PointInLine,
    V1PrecisionThrust,
    V1PriseDeFer,
    V1PullShort,
    V1SabreCenterlineThrust,
    V1SabreShieldedMarch,
    V1SabreWhipOver,
    V1SkyhookCounter,
    V1UnderGuardFlick,
    V1YieldingParry,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]
_V45_ROOT = _REPO_ROOT / "checkpoints" / "skills_v1_adversarial_v4_5"
V45_A_CKPT = _V45_ROOT / "skills_v1_footwork_evasion" / "skills_v1_footwork_evasion_policy.ts.pt"
V45_B_CKPT = _V45_ROOT / "skills_v1_blade_defense" / "skills_v1_blade_defense_policy.ts.pt"
V45_C_CKPT = _V45_ROOT / "skills_v1_offense_execution" / "skills_v1_offense_execution_policy.ts.pt"


def _bind_v45(base_cls: type, v45_name: str, ckpt: Path) -> type:
    class _V45Wrapper(base_cls):
        name = v45_name

        def __init__(self, *args, **kwargs) -> None:
            kwargs.setdefault("ckpt_path", ckpt)
            super().__init__(*args, **kwargs)

    _V45Wrapper.__name__ = v45_name
    _V45Wrapper.__qualname__ = v45_name
    return _V45Wrapper


# Group A (7 skills)
V45MicroSpacing = _bind_v45(V1MicroSpacing, "V45MicroSpacing", V45_A_CKPT)
V45PullShort = _bind_v45(V1PullShort, "V45PullShort", V45_A_CKPT)
V45BoxLaunch = _bind_v45(V1BoxLaunch, "V45BoxLaunch", V45_A_CKPT)
V45FlecheBurst = _bind_v45(V1FlecheBurst, "V45FlecheBurst", V45_A_CKPT)
V45EsquiveVoid = _bind_v45(V1EsquiveVoid, "V45EsquiveVoid", V45_A_CKPT)
V45SkyhookCounter = _bind_v45(V1SkyhookCounter, "V45SkyhookCounter", V45_A_CKPT)
V45SabreShieldedMarch = _bind_v45(V1SabreShieldedMarch, "V45SabreShieldedMarch", V45_A_CKPT)

# Group B (12 skills)
V45ActiveParry = _bind_v45(V1ActiveParry, "V45ActiveParry", V45_B_CKPT)
V45BladeBeat = _bind_v45(V1BladeBeat, "V45BladeBeat", V45_B_CKPT)
V45OppositionBind = _bind_v45(V1OppositionBind, "V45OppositionBind", V45_B_CKPT)
V45PointInLine = _bind_v45(V1PointInLine, "V45PointInLine", V45_B_CKPT)
V45CircularParry = _bind_v45(V1CircularParry, "V45CircularParry", V45_B_CKPT)
V45PriseDeFer = _bind_v45(V1PriseDeFer, "V45PriseDeFer", V45_B_CKPT)
V45YieldingParry = _bind_v45(V1YieldingParry, "V45YieldingParry", V45_B_CKPT)
V45LowInvitationParry = _bind_v45(V1LowInvitationParry, "V45LowInvitationParry", V45_B_CKPT)
V45InfightingPrimeQuinte = _bind_v45(V1InfightingPrimeQuinte, "V45InfightingPrimeQuinte", V45_B_CKPT)
V45OppositionCounterShield = _bind_v45(V1OppositionCounterShield, "V45OppositionCounterShield", V45_B_CKPT)
V45LowLineSweepParry = _bind_v45(V1LowLineSweepParry, "V45LowLineSweepParry", V45_B_CKPT)
V45ExtendedCounterParry = _bind_v45(V1ExtendedCounterParry, "V45ExtendedCounterParry", V45_B_CKPT)

# Group C (16 skills)
V45FeintDisengage = _bind_v45(V1FeintDisengage, "V45FeintDisengage", V45_C_CKPT)
V45PrecisionThrust = _bind_v45(V1PrecisionThrust, "V45PrecisionThrust", V45_C_CKPT)
V45AngledFlick = _bind_v45(V1AngledFlick, "V45AngledFlick", V45_C_CKPT)
V45LimbStopHit = _bind_v45(V1LimbStopHit, "V45LimbStopHit", V45_C_CKPT)
V45EdgeCutArc = _bind_v45(V1EdgeCutArc, "V45EdgeCutArc", V45_C_CKPT)
V45CoupeCutOver = _bind_v45(V1CoupeCutOver, "V45CoupeCutOver", V45_C_CKPT)
V45InfightingRemise = _bind_v45(V1InfightingRemise, "V45InfightingRemise", V45_C_CKPT)
V45DerobementEvade = _bind_v45(V1DerobementEvade, "V45DerobementEvade", V45_C_CKPT)
V45EpeeHandPick = _bind_v45(V1EpeeHandPick, "V45EpeeHandPick", V45_C_CKPT)
V45UnderGuardFlick = _bind_v45(V1UnderGuardFlick, "V45UnderGuardFlick", V45_C_CKPT)
V45SabreWhipOver = _bind_v45(V1SabreWhipOver, "V45SabreWhipOver", V45_C_CKPT)
V45AbsenceOfBlade = _bind_v45(V1AbsenceOfBlade, "V45AbsenceOfBlade", V45_C_CKPT)
V45AttackInPrep = _bind_v45(V1AttackInPrep, "V45AttackInPrep", V45_C_CKPT)
V45FalseBeatBait = _bind_v45(V1FalseBeatBait, "V45FalseBeatBait", V45_C_CKPT)
V45CouleGlide = _bind_v45(V1CouleGlide, "V45CouleGlide", V45_C_CKPT)
V45SabreCenterlineThrust = _bind_v45(V1SabreCenterlineThrust, "V45SabreCenterlineThrust", V45_C_CKPT)

__all__ = [
    "V45_A_CKPT",
    "V45_B_CKPT",
    "V45_C_CKPT",
    "V45MicroSpacing",
    "V45PullShort",
    "V45BoxLaunch",
    "V45FlecheBurst",
    "V45EsquiveVoid",
    "V45SkyhookCounter",
    "V45SabreShieldedMarch",
    "V45ActiveParry",
    "V45BladeBeat",
    "V45OppositionBind",
    "V45PointInLine",
    "V45CircularParry",
    "V45PriseDeFer",
    "V45YieldingParry",
    "V45LowInvitationParry",
    "V45InfightingPrimeQuinte",
    "V45OppositionCounterShield",
    "V45LowLineSweepParry",
    "V45ExtendedCounterParry",
    "V45FeintDisengage",
    "V45PrecisionThrust",
    "V45AngledFlick",
    "V45LimbStopHit",
    "V45EdgeCutArc",
    "V45CoupeCutOver",
    "V45InfightingRemise",
    "V45DerobementEvade",
    "V45EpeeHandPick",
    "V45UnderGuardFlick",
    "V45SabreWhipOver",
    "V45AbsenceOfBlade",
    "V45AttackInPrep",
    "V45FalseBeatBait",
    "V45CouleGlide",
    "V45SabreCenterlineThrust",
]
