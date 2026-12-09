#!/usr/bin/env python3
"""v6 Foil Archetype Tactical RL Trainer (8 skills: 2 per archetype x 4 Olympians).

v6 upgrades over v5.2:
  - Olympic biomechanical heights (`height_m`: Foconi 1.74m, Cheung 1.93m, Kiefer 1.66m, Choupenitch 1.94m)
    with +/- 3 cm height jitter, +/- 1 blade firmness jitter, +/- 1 60-pt stat jitter, and +/- 0.15 cm rest_arc jitter.
  - Frozen v6 Stage-1.5 micro-skills (8/13/16) with #38 Crash_In_Jam_Evade (signature compact Kiefer/Foconi
    counter-weapon against tall fencers) and #39 Counter_Attack_Bind_Out (single-light counter without RoW).
  - Live v5.2 + v4.5 + v4.4 + PFSP self-play league opponent pool and live validation.

Example (Stage-2 pretrain -> Stage-2.2 PFSP League):
    .venv/bin/python python/rl_skills/tactics_v6_foil_rl.py --updates 1500 --device auto
    .venv/bin/python python/rl_skills/tactics_v6_foil_rl.py --league --resume-from checkpoints/tactics_v8_foil/latest.pt --out-dir checkpoints/tactics_v6_league_foil --updates 1500 --device auto
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import BladeFirmness, FencerStats, Loadout, Weapon
from rl_skills.tactics_v5_common import (
    ATOM_ABSENCE_BOUNCE,
    ATOM_ADVANCE_GUARD,
    ATOM_CHECK_BACK,
    ATOM_CHECK_FWD,
    ATOM_LUNGE_TORSO,
    ATOM_RETRACT_CLOSE,
    ATOM_RETREAT_GUARD,
    ATOM_STAMINA_RECOVER,
    OptionSpec,
    TacticalSkillSpec,
    train_weapon_tactics,
)

# Exact Olympic Foil archetype loadouts, 60-pt stats, and biomechanical heights
FOCONI_STATS = (13, 5, 9, 11, 12, 10)
FOCONI_LO = Loadout(weapon=Weapon.FOIL, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, height_m=1.74, stats=FencerStats.from_60pt(*FOCONI_STATS))

CHEUNG_STATS = (8, 11, 10, 11, 10, 10)
CHEUNG_LO = Loadout(weapon=Weapon.FOIL, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.8, height_m=1.93, stats=FencerStats.from_60pt(*CHEUNG_STATS))

KIEFER_STATS = (8, 11, 7, 13, 12, 9)
KIEFER_LO = Loadout(weapon=Weapon.FOIL, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.9, height_m=1.66, stats=FencerStats.from_60pt(*KIEFER_STATS))

CHOUPENITCH_STATS = (10, 6, 11, 11, 12, 10)
CHOUPENITCH_LO = Loadout(weapon=Weapon.FOIL, firmness=BladeFirmness.FIRM, rest_arc_cm=0.3, height_m=1.94, stats=FencerStats.from_60pt(*CHOUPENITCH_STATS))

FOIL_V8_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = (
    # 0: PointControlBot (Alessio Foconi, 1.74m) — 5A
    TacticalSkillSpec(
        local_id=0,
        name="Foconi_Italian_RoW_March",
        archetype="PointControlBot",
        base_loadout=FOCONI_LO,
        base_stats_60=FOCONI_STATS,
        dist_lo=1.60,
        dist_hi=2.60,
        max_decisions=20,
        options=(
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("B", 1, (1.0, 0.92), "V6BladeBeat"),
            OptionSpec("C", 14, (1.0, 0.88), "V6CouleGlide"),
            OptionSpec("C", 0, (1.0, -0.05, 0.0), "V6FeintDisengage"),
            OptionSpec("C", 7, (0.0, 0.0, 0.18), "V6DerobementEvade"),
            OptionSpec("C", 5, (-0.05, 0.0, 0.16), "V6CoupeCutOver"),
            OptionSpec("C", 1, (-0.05, 0.0, 0.92), "V6PrecisionThrust"),
            OptionSpec("A", 7, (1.0, 1.34), "V6CrashInJam"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
        ),
    ),
    # 1: PointControlBot (Alessio Foconi, 1.74m) — 5B
    TacticalSkillSpec(
        local_id=1,
        name="Foconi_Classical_ParryRiposte_Matrix",
        archetype="PointControlBot",
        base_loadout=FOCONI_LO,
        base_stats_60=FOCONI_STATS,
        dist_lo=1.45,
        dist_hi=2.35,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("A", 1, (-0.04, 0.0, 0.22), "V6PullShort"),
            OptionSpec("B", 7, (0.75, 0.90), "V6LowInvitationParry"),
            OptionSpec("B", 4, (1.0, 0.0), "V6CircularParry"),
            OptionSpec("B", 0, (1.0, 0.0, 0.92), "V6ActiveParry"),
            OptionSpec("B", 11, (1.0, 0.92), "V6ExtendedCounterParry"),
            OptionSpec("B", 12, (1.0, 0.80), "V6CounterBindOut"),
            OptionSpec("C", 16, (0.0, -0.10), "V8OverheadPrimeQuinteInfight"),
            OptionSpec("C", 6, (-0.06, 0.0, 0.80), "V6InfightingRemise"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 2: DynamicFlickerBot (Cheung Ka-long, 1.93m) — 6A
    TacticalSkillSpec(
        local_id=2,
        name="Cheung_FloatingPoint_CompoundMarch",
        archetype="DynamicFlickerBot",
        base_loadout=CHEUNG_LO,
        base_stats_60=CHEUNG_STATS,
        dist_lo=1.65,
        dist_hi=2.55,
        max_decisions=20,
        options=(
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceFloat"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("C", 2, (0.05, 0.0, 0.5), "V6AngledFlick"),
            OptionSpec("C", 9, (-0.18, 0.0, 0.5), "V6UnderGuardFlick"),
            OptionSpec("C", 5, (-0.05, 0.0, 0.16), "V6CoupeCutOver"),
            OptionSpec("C", 13, (1.0, -0.04), "V6FalseBeatBait"),
            OptionSpec("A", 3, (-0.05, 0.0, 1.0), "V6FlecheBurst"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
        ),
    ),
    # 3: DynamicFlickerBot (Cheung Ka-long, 1.93m) — 6B
    TacticalSkillSpec(
        local_id=3,
        name="Cheung_PocketBreakout_Counter",
        archetype="DynamicFlickerBot",
        base_loadout=CHEUNG_LO,
        base_stats_60=CHEUNG_STATS,
        dist_lo=1.35,
        dist_hi=2.25,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatBreakout"),
            OptionSpec("A", 1, (-0.04, 0.0, 0.22), "V6PullShort"),
            OptionSpec("B", 4, (1.0, 0.0), "V6CircularParry"),
            OptionSpec("B", 11, (1.0, 0.92), "V6ExtendedCounterParry"),
            OptionSpec("B", 12, (1.0, 0.80), "V6CounterBindOut"),
            OptionSpec("C", 16, (0.0, -0.10), "V8OverheadPrimeQuinteInfight"),
            OptionSpec("B", 0, (1.0, 0.0, 0.92), "V6ActiveParry"),
            OptionSpec("C", 2, (0.05, 0.0, 0.5), "V6AngledFlick"),
            OptionSpec("C", 9, (-0.18, 0.0, 0.5), "V6UnderGuardFlick"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
        ),
    ),
    # 4: InFighterBot (Lee Kiefer, 1.66m) — 7A
    TacticalSkillSpec(
        local_id=4,
        name="Kiefer_DistanceSteal_Collapse",
        archetype="InFighterBot",
        base_loadout=KIEFER_LO,
        base_stats_60=KIEFER_STATS,
        dist_lo=1.60,
        dist_hi=2.60,
        max_decisions=20,
        options=(
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceBurst"),
            OptionSpec("A", 7, (1.0, 1.32), "V6CrashInJam"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("B", 1, (1.0, 0.92), "V6BladeBeat"),
            OptionSpec("C", 0, (1.0, -0.05, 0.0), "V6FeintDisengage"),
            OptionSpec("C", 5, (-0.05, 0.0, 0.16), "V6CoupeCutOver"),
            OptionSpec("A", 3, (-0.05, 0.0, 1.0), "V6FlecheBurst"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("B", 4, (1.0, 0.0), "V6CircularParry"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
        ),
    ),
    # 5: InFighterBot (Lee Kiefer, 1.66m) — 7B
    TacticalSkillSpec(
        local_id=5,
        name="Kiefer_ClosePocket_Infight",
        archetype="InFighterBot",
        base_loadout=KIEFER_LO,
        base_stats_60=KIEFER_STATS,
        dist_lo=1.25,
        dist_hi=1.75,
        max_decisions=16,
        is_defensive=True,
        options=(
            OptionSpec("A", 7, (1.0, 1.30), "V6CrashInJam"),
            OptionSpec("C", 16, (0.0, -0.10), "V8OverheadPrimeQuinteInfight"),
            OptionSpec("B", 6, (1.0, -0.05, 0.0), "V6YieldingParry"),
            OptionSpec("B", 11, (1.0, 0.92), "V6ExtendedCounterParry"),
            OptionSpec("B", 4, (1.0, 0.0), "V6CircularParry"),
            OptionSpec("C", 6, (-0.08, 0.0, 0.80), "V6InfightingRemise"),
            OptionSpec("C", 9, (-0.18, 0.0, 0.5), "V6UnderGuardFlick"),
            OptionSpec("C", 2, (0.05, 0.0, 0.5), "V6AngledFlick"),
            OptionSpec("ATOM", ATOM_RETRACT_CLOSE, label="RetractClose"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="Breakout"),
        ),
    ),
    # 6: AbsenceBaiterBot (Alexander Choupenitch, 1.94m) — 8A
    TacticalSkillSpec(
        local_id=6,
        name="Choupenitch_Handedness_AbsenceTrap",
        archetype="AbsenceBaiterBot",
        base_loadout=CHOUPENITCH_LO,
        base_stats_60=CHOUPENITCH_STATS,
        dist_lo=1.70,
        dist_hi=2.75,
        max_decisions=20,
        is_defensive=True,
        options=(
            OptionSpec("ATOM", ATOM_ABSENCE_BOUNCE, label="AbsenceBounce"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
            OptionSpec("A", 1, (-0.04, 0.0, 0.22), "V6PullShort"),
            OptionSpec("B", 12, (1.0, 0.80), "V6CounterBindOut"),
            OptionSpec("B", 7, (0.75, 0.90), "V6LowInvitationParry"),
            OptionSpec("B", 0, (1.0, 0.0, 0.92), "V6ActiveParry"),
            OptionSpec("B", 11, (1.0, 0.92), "V6ExtendedCounterParry"),
            OptionSpec("B", 4, (1.0, 0.0), "V6CircularParry"),
            OptionSpec("C", 16, (0.0, -0.10), "V8OverheadPrimeQuinteInfight"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
        ),
    ),
    # 7: AbsenceBaiterBot (Alexander Choupenitch, 1.94m) — 8B
    TacticalSkillSpec(
        local_id=7,
        name="Choupenitch_CounterPrep_Punish",
        archetype="AbsenceBaiterBot",
        base_loadout=CHOUPENITCH_LO,
        base_stats_60=CHOUPENITCH_STATS,
        dist_lo=1.60,
        dist_hi=2.60,
        max_decisions=18,
        options=(
            OptionSpec("C", 12, (0.92, -0.04), "V6AttackInPrep"),
            OptionSpec("C", 11, (1.0, 0.82), "V6AbsenceOfBlade"),
            OptionSpec("C", 13, (1.0, -0.04), "V6FalseBeatBait"),
            OptionSpec("B", 12, (1.0, 0.75), "V6CounterBindOut"),
            OptionSpec("A", 3, (-0.05, 0.0, 1.0), "V6FlecheBurst"),
            OptionSpec("C", 2, (0.05, 0.0, 0.5), "V6AngledFlick"),
            OptionSpec("C", 0, (1.0, -0.05, 0.0), "V6FeintDisengage"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_ABSENCE_BOUNCE, label="AbsenceBounce"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
)


# --- v8 New Modern Olympians (#5 Guillaume Bianchi "Frogman", #6 Alexander Massialas) ---
_BIANCHI_STATS = (11, 7, 14, 12, 10, 6)
_BIANCHI_LOADOUT = Loadout(weapon=Weapon.FOIL, left_handed=False, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=2.5, stats=FencerStats.from_60pt(*_BIANCHI_STATS), height_m=1.78, shoe_color=(0.15, 0.80, 0.35))

_MASSIALAS_STATS = (13, 8, 10, 11, 10, 8)
_MASSIALAS_LOADOUT = Loadout(weapon=Weapon.FOIL, left_handed=True, firmness=BladeFirmness.FIRM, rest_arc_cm=0.5, stats=FencerStats.from_60pt(*_MASSIALAS_STATS), height_m=1.89, shoe_color=(0.80, 0.20, 0.20))

FOIL_V8_TACTICAL_SKILLS = FOIL_V8_TACTICAL_SKILLS + (
    TacticalSkillSpec(
        local_id=8,
        name="BianchiFrogmanDuckVoid",
        archetype="BianchiBot",
        base_loadout=_BIANCHI_LOADOUT,
        base_stats_60=_BIANCHI_STATS,
        dist_lo=1.35,
        dist_hi=2.35,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("A", 10, (1.0, 0.05), "V8DeepCrouchDuckVoid"),
            OptionSpec("C", 17, (0.95, 0.10), "V8LowSeptimeDuckInfight"),
            OptionSpec("B", 13, (1.0, 0.90), "V8SwordArmBladeTrap"),
            OptionSpec("A", 4, (1.0, 0.0, 0.0), "V6EsquiveVoid"),
            OptionSpec("A", 7, (1.0, 1.25), "V6CrashInJam"),
            OptionSpec("C", 9, (-0.20, 0.0, 0.5), "V6UnderGuardFlankFlick"),
            OptionSpec("C", 2, (0.10, 0.0, 0.6), "V6AngledFlick"),
            OptionSpec("C", 7, (0.0, 0.0, 0.20), "V6DerobementEvade"),
            OptionSpec("ATOM", ATOM_RETRACT_CLOSE, label="RetractClose"),
            OptionSpec("ATOM", ATOM_ABSENCE_BOUNCE, label="AbsenceBounce"),
        ),
    ),
    TacticalSkillSpec(
        local_id=9,
        name="BianchiAerialInfightBurst",
        archetype="BianchiBot",
        base_loadout=_BIANCHI_LOADOUT,
        base_stats_60=_BIANCHI_STATS,
        dist_lo=1.10,
        dist_hi=2.15,
        max_decisions=18,
        is_defensive=False,
        options=(
            OptionSpec("C", 17, (0.95, 0.05), "V8LowSeptimeDuckInfight"),
            OptionSpec("C", 16, (1.0, -0.15), "V8OverheadPrimeQuinteInfight"),
            OptionSpec("B", 13, (-1.0, 0.90), "V8SwordArmBladeTrap"),
            OptionSpec("A", 10, (-1.0, 0.10), "V8DeepCrouchDuckVoid"),
            OptionSpec("A", 8, (0.05, 0.90), "V8BalestraBurst"),
            OptionSpec("C", 2, (0.05, 0.0, 0.7), "V6AngledFlick"),
            OptionSpec("C", 6, (0.0, 0.0, 0.95), "V6InfightingRemise"),
            OptionSpec("C", 11, (1.0, 0.85), "V6AbsenceEntry"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
        ),
    ),
    TacticalSkillSpec(
        local_id=10,
        name="MassialasSouthpawMisura",
        archetype="MassialasBot",
        base_loadout=_MASSIALAS_LOADOUT,
        base_stats_60=_MASSIALAS_STATS,
        dist_lo=1.90,
        dist_hi=2.85,
        max_decisions=20,
        is_defensive=True,
        options=(
            OptionSpec("B", 15, (0.0, 0.70), "V8SouthpawAngledLine"),
            OptionSpec("B", 3, (0.0, 0.0), "V6PointInLine"),
            OptionSpec("B", 14, (1.0, 0.90), "V8CounterTimeParry"),
            OptionSpec("A", 1, (2.25, 0.85), "V6PullShortWhiff"),
            OptionSpec("B", 0, (0.0, 0.90, 0.95), "V6ActiveParry"),
            OptionSpec("B", 4, (0.0, 0.90), "V6CircularCounterParry"),
            OptionSpec("C", 1, (0.0, 0.0, 0.95), "V6PrecisionThrust"),
            OptionSpec("B", 12, (1.0, 0.85), "V6CounterBindOut"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
        ),
    ),
    TacticalSkillSpec(
        local_id=11,
        name="MassialasPrecisionCounterTime",
        archetype="MassialasBot",
        base_loadout=_MASSIALAS_LOADOUT,
        base_stats_60=_MASSIALAS_STATS,
        dist_lo=1.65,
        dist_hi=2.55,
        max_decisions=18,
        is_defensive=False,
        options=(
            OptionSpec("B", 14, (-1.0, 0.90), "V8CounterTimeParry"),
            OptionSpec("C", 1, (0.0, 0.0, 0.95), "V6PrecisionThrust"),
            OptionSpec("B", 2, (1.0, 0.85), "V6OppositionBind"),
            OptionSpec("C", 14, (1.0, 0.80), "V6CouleGlide"),
            OptionSpec("C", 0, (1.0, 0.0, 0.0), "V6FeintDisengage"),
            OptionSpec("A", 9, (0.65, 1.0), "V8StutterStepGather"),
            OptionSpec("C", 18, (0.05, 0.85), "V8ForwardRepriseChain"),
            OptionSpec("B", 15, (0.0, 0.60), "V8SouthpawAngledLine"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
        ),
    ),
)


if __name__ == "__main__":
    train_weapon_tactics(Weapon.FOIL, FOIL_V8_TACTICAL_SKILLS, "checkpoints/tactics_v8_foil", v6_mode=True)
