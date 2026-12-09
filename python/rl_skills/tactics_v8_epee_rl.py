#!/usr/bin/env python3
"""v6 Épée Archetype Tactical RL Trainer (8 skills: 2 per archetype x 4 Olympians).

v6 upgrades over v5.2:
  - Olympic biomechanical heights (`height_m`: Kano 1.73m, Borel 1.96m, Limardo 1.79m, Cannone 1.80m)
    with +/- 3 cm height jitter, +/- 1 blade firmness jitter, +/- 1 60-pt stat jitter, and +/- 0.15 cm rest_arc jitter.
  - Frozen v6 Stage-1.5 micro-skills (8/13/16) with #38 Crash_In_Jam_Evade and #39 Counter_Attack_Bind_Out
    wired into the archetype palettes.
  - Live v5.2 + v4.5 + v4.4 + PFSP self-play league opponent pool and live validation.

Example (Stage-2 pretrain -> Stage-2.2 PFSP League):
    .venv/bin/python python/rl_skills/tactics_v6_epee_rl.py --updates 1500 --device auto
    .venv/bin/python python/rl_skills/tactics_v6_epee_rl.py --league --resume-from checkpoints/tactics_v8_epee/latest.pt --out-dir checkpoints/tactics_v6_league_epee --updates 1500 --device auto
"""

from __future__ import annotations

from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from fencing_sdk.types import BladeFirmness, FencerStats, Loadout, Weapon
from rl_skills.tactics_v5_common import (
    ATOM_ADVANCE_GUARD,
    ATOM_CHECK_BACK,
    ATOM_CHECK_FWD,
    ATOM_DUCK_INVITE,
    ATOM_IDLE_FREEZE,
    ATOM_LUNGE_ARM,
    ATOM_LUNGE_FOOT,
    ATOM_LUNGE_TORSO,
    ATOM_RETRACT_CLOSE,
    ATOM_RETREAT_GUARD,
    ATOM_STAMINA_RECOVER,
    OptionSpec,
    TacticalSkillSpec,
    train_weapon_tactics,
)

# Exact Olympic Épée archetype loadouts, 60-pt stats, and biomechanical heights
KANO_STATS = (12, 5, 10, 11, 11, 11)
KANO_LO = Loadout(weapon=Weapon.EPEE, french_grip=True, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, height_m=1.73, stats=FencerStats.from_60pt(*KANO_STATS))

BOREL_STATS = (16, 5, 10, 8, 11, 10)
BOREL_LO = Loadout(weapon=Weapon.EPEE, french_grip=False, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, height_m=1.96, stats=FencerStats.from_60pt(*BOREL_STATS))

LIMARDO_STATS = (9, 7, 12, 13, 10, 9)
LIMARDO_LO = Loadout(weapon=Weapon.EPEE, french_grip=False, firmness=BladeFirmness.FIRM, rest_arc_cm=0.7, height_m=1.79, stats=FencerStats.from_60pt(*LIMARDO_STATS))

CANNONE_STATS = (8, 12, 12, 10, 10, 8)
CANNONE_LO = Loadout(weapon=Weapon.EPEE, french_grip=False, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.95, height_m=1.80, stats=FencerStats.from_60pt(*CANNONE_STATS))

EPEE_V8_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = (
    # 0: HandSniperBot (Koki Kano, 1.73m) — 1A
    TacticalSkillSpec(
        local_id=0,
        name="Kano_SecondIntention_Snipe",
        archetype="HandSniperBot",
        base_loadout=KANO_LO,
        base_stats_60=KANO_STATS,
        dist_lo=1.95,
        dist_hi=2.65,
        max_decisions=18,
        options=(
            OptionSpec("A", 0, (2.28, 0.0), "V6MicroSpacing"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("C", 8, (0.0, 0.10), "V6EpeeHandPick"),
            OptionSpec("C", 3, (0.0, 0.65), "V6LimbStopHit"),
            OptionSpec("C", 12, (0.90, -0.04), "V6AttackInPrep"),
            OptionSpec("C", 0, (1.0, -0.05, 0.0), "V6FeintDisengage"),
            OptionSpec("A", 7, (1.0, 1.34), "V6CrashInJam"),
            OptionSpec("ATOM", ATOM_LUNGE_ARM, label="LungeArm"),
            OptionSpec("ATOM", ATOM_LUNGE_FOOT, label="LungeFoot"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 1: HandSniperBot (Koki Kano, 1.73m) — 1B
    TacticalSkillSpec(
        local_id=1,
        name="Kano_ScoreAware_AntiDouble_Defense",
        archetype="HandSniperBot",
        base_loadout=KANO_LO,
        base_stats_60=KANO_STATS,
        dist_lo=1.80,
        dist_hi=2.55,
        max_decisions=16,
        is_defensive=True,
        options=(
            OptionSpec("A", 1, (-0.04, 0.0, 0.22), "V6PullShort"),
            OptionSpec("B", 9, (1.0, -0.04), "V6OppositionCounterShield"),
            OptionSpec("B", 12, (1.0, 0.80), "V6CounterBindOut"),
            OptionSpec("B", 10, (1.0, 0.92), "V6LowLineSweepParry"),
            OptionSpec("B", 0, (1.0, 0.0, 0.92), "V6ActiveParry"),
            OptionSpec("B", 11, (1.0, 0.92), "V6ExtendedCounterParry"),
            OptionSpec("C", 8, (0.0, 0.10), "V6EpeeHandPick"),
            OptionSpec("C", 3, (0.0, 0.65), "V6LimbStopHit"),
            OptionSpec("ATOM", ATOM_LUNGE_ARM, label="LungeArm"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 2: PriseDeFerBot (Yannick Borel, 1.96m) — 2A
    TacticalSkillSpec(
        local_id=2,
        name="Borel_PhoneBooth_BindChain",
        archetype="PriseDeFerBot",
        base_loadout=BOREL_LO,
        base_stats_60=BOREL_STATS,
        dist_lo=1.75,
        dist_hi=2.50,
        max_decisions=18,
        options=(
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("C", 14, (1.0, 0.88), "V6CouleGlide"),
            OptionSpec("B", 1, (1.0, 0.92), "V6BladeBeat"),
            OptionSpec("B", 2, (1.0, 0.90), "V6OppositionBind"),
            OptionSpec("B", 5, (1.0, 1.0), "V6PriseDeFer"),
            OptionSpec("C", 7, (0.0, 0.0, 0.18), "V6DerobementEvade"),
            OptionSpec("C", 1, (-0.08, 0.0, 0.92), "V6PrecisionThrust"),
            OptionSpec("B", 12, (1.0, 0.75), "V6CounterBindOut"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 3: PriseDeFerBot (Yannick Borel, 1.96m) — 2B
    TacticalSkillSpec(
        local_id=3,
        name="Borel_SingleTempo_Ambush",
        archetype="PriseDeFerBot",
        base_loadout=BOREL_LO,
        base_stats_60=BOREL_STATS,
        dist_lo=1.85,
        dist_hi=2.65,
        max_decisions=18,
        options=(
            OptionSpec("A", 3, (-0.05, 0.0, 1.0), "V6FlecheBurst"),
            OptionSpec("B", 9, (1.0, -0.04), "V6OppositionCounterShield"),
            OptionSpec("B", 12, (1.0, 0.80), "V6CounterBindOut"),
            OptionSpec("B", 10, (1.0, 0.92), "V6LowLineSweepParry"),
            OptionSpec("B", 5, (1.0, 1.0), "V6PriseDeFer"),
            OptionSpec("C", 1, (-0.08, 0.0, 0.92), "V6PrecisionThrust"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 4: FootTouchBot (Ruben Limardo, 1.79m) — 3A
    TacticalSkillSpec(
        local_id=4,
        name="Limardo_HighFeint_LowDive",
        archetype="FootTouchBot",
        base_loadout=LIMARDO_LO,
        base_stats_60=LIMARDO_STATS,
        dist_lo=1.90,
        dist_hi=2.50,
        max_decisions=18,
        options=(
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_LUNGE_FOOT, label="LungeFoot"),
            OptionSpec("C", 3, (1.0, 0.75), "V6LimbStopHitFoot"),
            OptionSpec("C", 9, (-0.20, 0.0, 0.5), "V6UnderGuardFlick"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_LUNGE_ARM, label="LungeArm"),
            OptionSpec("C", 13, (1.0, -0.10), "V6FalseBeatBait"),
            OptionSpec("B", 10, (1.0, 0.92), "V6LowLineSweepParry"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 5: FootTouchBot (Ruben Limardo, 1.79m) — 3B
    TacticalSkillSpec(
        local_id=5,
        name="Limardo_TempoChess_Trap",
        archetype="FootTouchBot",
        base_loadout=LIMARDO_LO,
        base_stats_60=LIMARDO_STATS,
        dist_lo=2.00,
        dist_hi=2.80,
        max_decisions=20,
        is_defensive=True,
        options=(
            OptionSpec("A", 0, (2.30, -0.2), "V6MicroSpacing"),
            OptionSpec("A", 7, (1.0, 1.34), "V6CrashInJam"),
            OptionSpec("B", 7, (0.75, 0.92), "V6LowInvitationParry"),
            OptionSpec("B", 6, (1.0, -0.05, 0.0), "V6YieldingParry"),
            OptionSpec("A", 1, (-0.06, 0.0, 0.22), "V6PullShort"),
            OptionSpec("A", 4, (1.0, -0.14, 0.0), "V6EsquiveVoid"),
            OptionSpec("C", 9, (-0.20, 0.0, 0.5), "V6UnderGuardFlick"),
            OptionSpec("ATOM", ATOM_LUNGE_FOOT, label="LungeFoot"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 6: FlecheFlickerBot (Romain Cannone, 1.80m) — 4A
    TacticalSkillSpec(
        local_id=6,
        name="Cannone_BrokenTime_Fleche",
        archetype="FlecheFlickerBot",
        base_loadout=CANNONE_LO,
        base_stats_60=CANNONE_STATS,
        dist_lo=2.00,
        dist_hi=2.70,
        max_decisions=18,
        options=(
            OptionSpec("ATOM", ATOM_IDLE_FREEZE, label="IdleFreeze"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("A", 3, (-0.06, 0.0, 1.0), "V6FlecheBurst"),
            OptionSpec("C", 2, (0.04, 0.0, 0.5), "V6AngledFlick"),
            OptionSpec("C", 0, (1.0, -0.06, 0.0), "V6FeintDisengage"),
            OptionSpec("A", 7, (1.0, 1.34), "V6CrashInJam"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("A", 1, (-0.06, 0.0, 0.20), "V6PullShort"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    # 7: FlecheFlickerBot (Romain Cannone, 1.80m) — 4B
    TacticalSkillSpec(
        local_id=7,
        name="Cannone_DuckVoid_CounterTrap",
        archetype="FlecheFlickerBot",
        base_loadout=CANNONE_LO,
        base_stats_60=CANNONE_STATS,
        dist_lo=1.65,
        dist_hi=2.45,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("ATOM", ATOM_DUCK_INVITE, label="DuckInvite"),
            OptionSpec("A", 4, (1.0, -0.14, 0.0), "V6EsquiveVoid"),
            OptionSpec("C", 2, (0.04, 0.0, 0.5), "V6AngledFlick"),
            OptionSpec("C", 9, (-0.18, 0.0, 0.5), "V6UnderGuardFlick"),
            OptionSpec("B", 12, (1.0, 0.80), "V6CounterBindOut"),
            OptionSpec("C", 16, (0.0, -0.10), "V8OverheadPrimeQuinteInfight"),
            OptionSpec("B", 11, (1.0, 0.92), "V6ExtendedCounterParry"),
            OptionSpec("A", 3, (-0.08, 0.0, 1.0), "V6FlecheBurst"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
)


# --- v8 New Modern Olympians (#5 Vivian Kong, #6 Park Sang-young) ---
_KONG_STATS = (11, 8, 12, 11, 10, 8)
_KONG_LOADOUT = Loadout(weapon=Weapon.EPEE, left_handed=True, french_grip=False, firmness=BladeFirmness.FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*_KONG_STATS), height_m=1.78, shoe_color=(0.85, 0.15, 0.30))

_PARK_STATS = (11, 9, 14, 10, 9, 7)
_PARK_LOADOUT = Loadout(weapon=Weapon.EPEE, left_handed=False, french_grip=False, firmness=BladeFirmness.FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*_PARK_STATS), height_m=1.77, shoe_color=(0.15, 0.70, 0.85))

EPEE_V8_TACTICAL_SKILLS = EPEE_V8_TACTICAL_SKILLS + (
    TacticalSkillSpec(
        local_id=8,
        name="KongSouthpawAbsorbTrap",
        archetype="KongBot",
        base_loadout=_KONG_LOADOUT,
        base_stats_60=_KONG_STATS,
        dist_lo=1.95,
        dist_hi=2.85,
        max_decisions=20,
        is_defensive=True,
        options=(
            OptionSpec("B", 15, (0.0, 0.75), "V8SouthpawAngledLine"),
            OptionSpec("B", 14, (1.0, 0.85), "V8CounterTimeParry"),
            OptionSpec("A", 1, (2.25, 0.85), "V6PullShortWhiff"),
            OptionSpec("C", 8, (0.0, 0.15), "V6EpeeHandPick"),
            OptionSpec("C", 3, (0.0, 0.0, 0.90), "V6LimbStopHit"),
            OptionSpec("B", 9, (1.0, 0.0), "V6OppositionCounterShield"),
            OptionSpec("B", 12, (1.0, 0.80), "V6CounterBindOut"),
            OptionSpec("C", 17, (0.85, 0.05), "V8LowSeptimeDuckInfight"),
            OptionSpec("A", 10, (1.0, 0.0), "V8DeepCrouchDuckVoid"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
    TacticalSkillSpec(
        local_id=9,
        name="KongClutchCounterSurge",
        archetype="KongBot",
        base_loadout=_KONG_LOADOUT,
        base_stats_60=_KONG_STATS,
        dist_lo=1.55,
        dist_hi=2.45,
        max_decisions=18,
        is_defensive=False,
        options=(
            OptionSpec("B", 15, (0.0, 0.65), "V8SouthpawAngledLine"),
            OptionSpec("C", 1, (0.0, 0.0, 0.95), "V6PrecisionThrust"),
            OptionSpec("C", 8, (0.0, 0.12), "V6EpeeHandPick"),
            OptionSpec("A", 8, (0.05, 0.90), "V8BalestraBurst"),
            OptionSpec("C", 17, (0.90, 0.0), "V8LowSeptimeDuckInfight"),
            OptionSpec("B", 13, (1.0, 0.85), "V8SwordArmBladeTrap"),
            OptionSpec("C", 0, (1.0, 0.0, 0.0), "V6FeintDisengage"),
            OptionSpec("B", 14, (-1.0, 0.90), "V8CounterTimeParry"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
        ),
    ),
    TacticalSkillSpec(
        local_id=10,
        name="ParkBalestraReprisePiston",
        archetype="ParkBot",
        base_loadout=_PARK_LOADOUT,
        base_stats_60=_PARK_STATS,
        dist_lo=2.05,
        dist_hi=3.05,
        max_decisions=18,
        is_defensive=False,
        options=(
            OptionSpec("A", 8, (0.05, 0.95), "V8BalestraBurst"),
            OptionSpec("C", 18, (0.05, 0.95), "V8ForwardRepriseChain"),
            OptionSpec("A", 3, (0.0, 0.0, 1.0), "V6FlecheBurst"),
            OptionSpec("C", 12, (0.90, 0.0), "V6AttackInPrep"),
            OptionSpec("C", 1, (0.0, 0.0, 0.95), "V6PrecisionThrust"),
            OptionSpec("C", 0, (1.0, 0.0, 0.0), "V6FeintDisengage"),
            OptionSpec("A", 7, (1.0, 1.30), "V6CrashInJam"),
            OptionSpec("B", 1, (1.0, 0.85), "V6BladeBeat"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_LUNGE_TORSO, label="LungeTorso"),
        ),
    ),
    TacticalSkillSpec(
        local_id=11,
        name="ParkInfightPrimeArmTrap",
        archetype="ParkBot",
        base_loadout=_PARK_LOADOUT,
        base_stats_60=_PARK_STATS,
        dist_lo=1.10,
        dist_hi=1.95,
        max_decisions=16,
        is_defensive=False,
        options=(
            OptionSpec("C", 16, (0.0, -0.10), "V8OverheadPrimeQuinteInfight"),
            OptionSpec("C", 16, (1.0, -0.15), "V8OverheadQuinteInfight"),
            OptionSpec("B", 13, (1.0, 0.90), "V8SwordArmBladeTrap"),
            OptionSpec("C", 6, (0.0, 0.0, 0.95), "V6InfightingRemise"),
            OptionSpec("C", 18, (0.0, 0.90), "V8ForwardRepriseChain"),
            OptionSpec("C", 17, (0.85, 0.05), "V8LowSeptimeDuckInfight"),
            OptionSpec("A", 7, (-1.0, 1.25), "V6CrashInJam"),
            OptionSpec("B", 0, (0.0, 0.90, 0.95), "V6ActiveParry"),
            OptionSpec("ATOM", ATOM_RETRACT_CLOSE, label="RetractClose"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
        ),
    ),
)


if __name__ == "__main__":
    train_weapon_tactics(Weapon.EPEE, EPEE_V8_TACTICAL_SKILLS, "checkpoints/tactics_v8_epee", v6_mode=True)
