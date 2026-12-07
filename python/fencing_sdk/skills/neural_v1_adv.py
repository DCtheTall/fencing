"""Frozen TorchScript wrappers for the 35 Phase 1.5 Adversarially Co-Trained `v1` neural skills (`v4.4`).

Points to `checkpoints/skills_v1_adversarial/skills_v1_*/*_policy.ts.pt` (update=3000).
Kept separate from `neural_v1.py` (`v4.3`) and `neural.py` (`v4.2`) so `v4.4`, `v4.3`, `v4.2`,
and `v3.3` bots can compete head-to-head in the same process without checkpoint collisions.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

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
_ADV_ROOT = _REPO_ROOT / "checkpoints" / "skills_v1_adversarial"
V1_ADV_A_CKPT = _ADV_ROOT / "skills_v1_footwork_evasion" / "skills_v1_footwork_evasion_policy.ts.pt"
V1_ADV_B_CKPT = _ADV_ROOT / "skills_v1_blade_defense" / "skills_v1_blade_defense_policy.ts.pt"
V1_ADV_C_CKPT = _ADV_ROOT / "skills_v1_offense_execution" / "skills_v1_offense_execution_policy.ts.pt"


def _bind_adv(base_cls: type, adv_name: str, ckpt: Path) -> type:
    class _AdvWrapper(base_cls):
        name = adv_name

        def __init__(self, *args, **kwargs) -> None:
            kwargs.setdefault("ckpt_path", ckpt)
            super().__init__(*args, **kwargs)

    _AdvWrapper.__name__ = adv_name
    _AdvWrapper.__qualname__ = adv_name
    return _AdvWrapper


# Group A (7 skills)
V1AdvMicroSpacing = _bind_adv(V1MicroSpacing, "V1AdvMicroSpacing", V1_ADV_A_CKPT)
V1AdvPullShort = _bind_adv(V1PullShort, "V1AdvPullShort", V1_ADV_A_CKPT)
V1AdvBoxLaunch = _bind_adv(V1BoxLaunch, "V1AdvBoxLaunch", V1_ADV_A_CKPT)
V1AdvFlecheBurst = _bind_adv(V1FlecheBurst, "V1AdvFlecheBurst", V1_ADV_A_CKPT)
V1AdvEsquiveVoid = _bind_adv(V1EsquiveVoid, "V1AdvEsquiveVoid", V1_ADV_A_CKPT)
V1AdvSkyhookCounter = _bind_adv(V1SkyhookCounter, "V1AdvSkyhookCounter", V1_ADV_A_CKPT)
V1AdvSabreShieldedMarch = _bind_adv(V1SabreShieldedMarch, "V1AdvSabreShieldedMarch", V1_ADV_A_CKPT)

# Group B (12 skills)
V1AdvActiveParry = _bind_adv(V1ActiveParry, "V1AdvActiveParry", V1_ADV_B_CKPT)
V1AdvBladeBeat = _bind_adv(V1BladeBeat, "V1AdvBladeBeat", V1_ADV_B_CKPT)
V1AdvOppositionBind = _bind_adv(V1OppositionBind, "V1AdvOppositionBind", V1_ADV_B_CKPT)
V1AdvPointInLine = _bind_adv(V1PointInLine, "V1AdvPointInLine", V1_ADV_B_CKPT)
V1AdvCircularParry = _bind_adv(V1CircularParry, "V1AdvCircularParry", V1_ADV_B_CKPT)
V1AdvPriseDeFer = _bind_adv(V1PriseDeFer, "V1AdvPriseDeFer", V1_ADV_B_CKPT)
V1AdvYieldingParry = _bind_adv(V1YieldingParry, "V1AdvYieldingParry", V1_ADV_B_CKPT)
V1AdvLowInvitationParry = _bind_adv(V1LowInvitationParry, "V1AdvLowInvitationParry", V1_ADV_B_CKPT)
V1AdvInfightingPrimeQuinte = _bind_adv(V1InfightingPrimeQuinte, "V1AdvInfightingPrimeQuinte", V1_ADV_B_CKPT)
V1AdvOppositionCounterShield = _bind_adv(V1OppositionCounterShield, "V1AdvOppositionCounterShield", V1_ADV_B_CKPT)
V1AdvLowLineSweepParry = _bind_adv(V1LowLineSweepParry, "V1AdvLowLineSweepParry", V1_ADV_B_CKPT)
V1AdvExtendedCounterParry = _bind_adv(V1ExtendedCounterParry, "V1AdvExtendedCounterParry", V1_ADV_B_CKPT)

# Group C (16 skills)
V1AdvFeintDisengage = _bind_adv(V1FeintDisengage, "V1AdvFeintDisengage", V1_ADV_C_CKPT)
V1AdvPrecisionThrust = _bind_adv(V1PrecisionThrust, "V1AdvPrecisionThrust", V1_ADV_C_CKPT)
V1AdvAngledFlick = _bind_adv(V1AngledFlick, "V1AdvAngledFlick", V1_ADV_C_CKPT)
V1AdvLimbStopHit = _bind_adv(V1LimbStopHit, "V1AdvLimbStopHit", V1_ADV_C_CKPT)
V1AdvEdgeCutArc = _bind_adv(V1EdgeCutArc, "V1AdvEdgeCutArc", V1_ADV_C_CKPT)
V1AdvCoupeCutOver = _bind_adv(V1CoupeCutOver, "V1AdvCoupeCutOver", V1_ADV_C_CKPT)
V1AdvInfightingRemise = _bind_adv(V1InfightingRemise, "V1AdvInfightingRemise", V1_ADV_C_CKPT)
V1AdvDerobementEvade = _bind_adv(V1DerobementEvade, "V1AdvDerobementEvade", V1_ADV_C_CKPT)
V1AdvEpeeHandPick = _bind_adv(V1EpeeHandPick, "V1AdvEpeeHandPick", V1_ADV_C_CKPT)
V1AdvUnderGuardFlick = _bind_adv(V1UnderGuardFlick, "V1AdvUnderGuardFlick", V1_ADV_C_CKPT)
V1AdvSabreWhipOver = _bind_adv(V1SabreWhipOver, "V1AdvSabreWhipOver", V1_ADV_C_CKPT)
V1AdvAbsenceOfBlade = _bind_adv(V1AbsenceOfBlade, "V1AdvAbsenceOfBlade", V1_ADV_C_CKPT)
V1AdvAttackInPrep = _bind_adv(V1AttackInPrep, "V1AdvAttackInPrep", V1_ADV_C_CKPT)
V1AdvFalseBeatBait = _bind_adv(V1FalseBeatBait, "V1AdvFalseBeatBait", V1_ADV_C_CKPT)
V1AdvCouleGlide = _bind_adv(V1CouleGlide, "V1AdvCouleGlide", V1_ADV_C_CKPT)
V1AdvSabreCenterlineThrust = _bind_adv(V1SabreCenterlineThrust, "V1AdvSabreCenterlineThrust", V1_ADV_C_CKPT)

__all__ = [
    "V1_ADV_A_CKPT",
    "V1_ADV_B_CKPT",
    "V1_ADV_C_CKPT",
    "V1AdvMicroSpacing",
    "V1AdvPullShort",
    "V1AdvBoxLaunch",
    "V1AdvFlecheBurst",
    "V1AdvEsquiveVoid",
    "V1AdvSkyhookCounter",
    "V1AdvSabreShieldedMarch",
    "V1AdvActiveParry",
    "V1AdvBladeBeat",
    "V1AdvOppositionBind",
    "V1AdvPointInLine",
    "V1AdvCircularParry",
    "V1AdvPriseDeFer",
    "V1AdvYieldingParry",
    "V1AdvLowInvitationParry",
    "V1AdvInfightingPrimeQuinte",
    "V1AdvOppositionCounterShield",
    "V1AdvLowLineSweepParry",
    "V1AdvExtendedCounterParry",
    "V1AdvFeintDisengage",
    "V1AdvPrecisionThrust",
    "V1AdvAngledFlick",
    "V1AdvLimbStopHit",
    "V1AdvEdgeCutArc",
    "V1AdvCoupeCutOver",
    "V1AdvInfightingRemise",
    "V1AdvDerobementEvade",
    "V1AdvEpeeHandPick",
    "V1AdvUnderGuardFlick",
    "V1AdvSabreWhipOver",
    "V1AdvAbsenceOfBlade",
    "V1AdvAttackInPrep",
    "V1AdvFalseBeatBait",
    "V1AdvCouleGlide",
    "V1AdvSabreCenterlineThrust",
]
