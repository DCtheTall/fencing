#!/usr/bin/env python3
"""v6 Sabre Archetype Tactical RL Trainer (8 skills: 2 per archetype x 4 Olympians).

v6 upgrades over v5.2:
  - Olympic biomechanical heights (`height_m`: Oh 1.92m, Szilagyi 1.80m, Bazadze 1.86m, Dershwitz 1.83m)
    with +/- 3 cm height jitter, +/- 1 blade firmness jitter, and +/- 1 60-pt stat jitter.
  - Frozen v6 Stage-1.5 micro-skills (8/13/16) with #38 Crash_In_Jam_Evade and #39 Counter_Attack_Bind_Out
    wired into the Sabre tactical palettes.
  - Supports 7.5 Hz (`--decision-every 2`) + 30 Hz live-bot stepping + live v5.2/v4.5/v4.4 PFSP league.

Example (Stage-2 pretrain -> Stage-2.2 PFSP League):
    .venv/bin/python python/rl_skills/tactics_v6_sabre_rl.py --decision-every 2 --updates 1500 --device auto
    .venv/bin/python python/rl_skills/tactics_v6_sabre_rl.py --league --decision-every 2 --resume-from checkpoints/tactics_v8_sabre/latest.pt --out-dir checkpoints/tactics_v6_league_sabre --updates 1500 --device auto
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
    ATOM_IDLE_FREEZE,
    ATOM_RETREAT_GUARD,
    ATOM_SABRE_CUT_FLANK,
    ATOM_SABRE_CUT_MASK,
    ATOM_STAMINA_RECOVER,
    OptionSpec,
    TacticalSkillSpec,
    train_weapon_tactics,
)

# Exact Olympic Sabre archetype loadouts, 60-pt stats, and biomechanical heights
OH_STATS = (7, 9, 15, 11, 10, 8)
OH_LO = Loadout(weapon=Weapon.SABRE, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.0, height_m=1.92, stats=FencerStats.from_60pt(*OH_STATS))

SZILAGYI_STATS = (10, 7, 12, 13, 10, 8)
SZILAGYI_LO = Loadout(weapon=Weapon.SABRE, firmness=BladeFirmness.FIRM, rest_arc_cm=0.0, height_m=1.80, stats=FencerStats.from_60pt(*SZILAGYI_STATS))

BAZADZE_STATS = (14, 8, 7, 11, 11, 9)
BAZADZE_LO = Loadout(weapon=Weapon.SABRE, firmness=BladeFirmness.EXTRA_FIRM, rest_arc_cm=0.0, height_m=1.86, stats=FencerStats.from_60pt(*BAZADZE_STATS))

DERSHWITZ_STATS = (8, 14, 10, 10, 10, 8)
DERSHWITZ_LO = Loadout(weapon=Weapon.SABRE, firmness=BladeFirmness.FLEXIBLE, rest_arc_cm=0.0, height_m=1.83, stats=FencerStats.from_60pt(*DERSHWITZ_STATS))

SABRE_V8_TACTICAL_SKILLS: tuple[TacticalSkillSpec, ...] = (
    # 0: OffTheLineBot (Oh Sang-uk, 1.92m) — 9A
    TacticalSkillSpec(
        local_id=0,
        name="Oh_DualGear_4mBox_Init",
        archetype="OffTheLineBot",
        base_loadout=OH_LO,
        base_stats_60=OH_STATS,
        dist_lo=2.30,
        dist_hi=4.00,
        max_decisions=16,
        options=(
            OptionSpec("A", 2, (0.95, 0.0), "V6BoxLaunch"),
            OptionSpec("A", 6, (0.88, 1.0), "V6SabreShieldedMarch"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("ATOM", ATOM_IDLE_FREEZE, label="MarchPause"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("C", 10, (0.5, 0.0), "V6SabreWhipOver"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("A", 1, (0.0, 0.0, 0.22), "V6PullShort"),
        ),
    ),
    # 1: OffTheLineBot (Oh Sang-uk, 1.92m) — 9B
    TacticalSkillSpec(
        local_id=1,
        name="Oh_Handedness_CompoundFinish",
        archetype="OffTheLineBot",
        base_loadout=OH_LO,
        base_stats_60=OH_STATS,
        dist_lo=1.60,
        dist_hi=2.45,
        max_decisions=14,
        options=(
            OptionSpec("B", 1, (-1.0, 0.92), "V6BladeBeat"),
            OptionSpec("C", 10, (0.5, 0.0), "V6SabreWhipOver"),
            OptionSpec("C", 15, (0.05, 0.92), "V6SabreCenterlineThrust"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("C", 12, (0.95, 0.05), "V6AttackInPrep"),
            OptionSpec("B", 12, (-1.0, 0.80), "V6CounterBindOut"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("B", 0, (-1.0, 0.2, 0.95), "V6ActiveParry"),
            OptionSpec("B", 11, (-1.0, 0.95), "V6ExtendedCounterParry"),
        ),
    ),
    # 2: PullShortBot (Aron Szilagyi, 1.80m) — 10A
    TacticalSkillSpec(
        local_id=2,
        name="Szilagyi_RazorEdge_PullShort",
        archetype="PullShortBot",
        base_loadout=SZILAGYI_LO,
        base_stats_60=SZILAGYI_STATS,
        dist_lo=1.85,
        dist_hi=2.90,
        max_decisions=16,
        is_defensive=True,
        options=(
            OptionSpec("A", 1, (0.0, 0.0, 0.20), "V6PullShort"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="MicroRetreat"),
            OptionSpec("B", 11, (-1.0, 0.95), "V6ExtendedCounterParry"),
            OptionSpec("B", 0, (-1.0, 0.2, 0.95), "V6ActiveParry"),
            OptionSpec("B", 12, (-1.0, 0.80), "V6CounterBindOut"),
            OptionSpec("A", 5, (0.0, 0.85), "V6SkyhookCounter"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
        ),
    ),
    # 3: PullShortBot (Aron Szilagyi, 1.80m) — 10B
    TacticalSkillSpec(
        local_id=3,
        name="Szilagyi_AntiBox_Disruptor",
        archetype="PullShortBot",
        base_loadout=SZILAGYI_LO,
        base_stats_60=SZILAGYI_STATS,
        dist_lo=1.75,
        dist_hi=2.65,
        max_decisions=15,
        options=(
            OptionSpec("C", 12, (0.95, 0.05), "V6AttackInPrep"),
            OptionSpec("B", 1, (-1.0, 0.92), "V6BladeBeat"),
            OptionSpec("C", 15, (0.02, 0.92), "V6SabreCenterlineThrust"),
            OptionSpec("C", 10, (0.5, 0.0), "V6SabreWhipOver"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("A", 7, (-1.0, 1.35), "V6CrashInJam"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("B", 11, (-1.0, 0.95), "V6ExtendedCounterParry"),
            OptionSpec("A", 1, (0.0, 0.0, 0.20), "V6PullShort"),
        ),
    ),
    # 4: BoxParryBot (Sandro Bazadze, 1.86m) — 11A
    TacticalSkillSpec(
        local_id=4,
        name="Bazadze_StandGround_BoxWall",
        archetype="BoxParryBot",
        base_loadout=BAZADZE_LO,
        base_stats_60=BAZADZE_STATS,
        dist_lo=1.65,
        dist_hi=2.55,
        max_decisions=15,
        is_defensive=True,
        options=(
            OptionSpec("B", 11, (-1.0, 0.95), "V6ExtendedCounterParry"),
            OptionSpec("B", 0, (-1.0, 0.2, 0.95), "V6ActiveParry"),
            OptionSpec("B", 10, (-1.0, 0.95), "V6LowLineSweepParry"),
            OptionSpec("B", 7, (0.70, 0.95), "V6LowInvitationParry"),
            OptionSpec("B", 3, (0.85, 0.05), "V6PointInLine"),
            OptionSpec("B", 4, (-1.0, 0.0), "V6CircularParry"),
            OptionSpec("A", 7, (-1.0, 1.35), "V6CrashInJam"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_IDLE_FREEZE, label="HoldGround"),
        ),
    ),
    # 5: BoxParryBot (Sandro Bazadze, 1.86m) — 11B
    TacticalSkillSpec(
        local_id=5,
        name="Bazadze_HeavyMarch_Punish",
        archetype="BoxParryBot",
        base_loadout=BAZADZE_LO,
        base_stats_60=BAZADZE_STATS,
        dist_lo=1.75,
        dist_hi=3.20,
        max_decisions=16,
        options=(
            OptionSpec("A", 2, (0.90, 0.0), "V6BoxLaunch"),
            OptionSpec("B", 1, (-1.0, 0.92), "V6BladeBeat"),
            OptionSpec("C", 15, (0.05, 0.92), "V6SabreCenterlineThrust"),
            OptionSpec("C", 10, (0.5, 0.0), "V6SabreWhipOver"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("B", 3, (0.85, 0.05), "V6PointInLine"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("B", 11, (-1.0, 0.95), "V6ExtendedCounterParry"),
            OptionSpec("ATOM", ATOM_STAMINA_RECOVER, label="StaminaRecover"),
        ),
    ),
    # 6: SkyHookBot (Eli Dershwitz, 1.83m) — 12A
    TacticalSkillSpec(
        local_id=6,
        name="Dershwitz_HighPrep_WhipOver",
        archetype="SkyHookBot",
        base_loadout=DERSHWITZ_LO,
        base_stats_60=DERSHWITZ_STATS,
        dist_lo=1.75,
        dist_hi=2.85,
        max_decisions=15,
        options=(
            OptionSpec("A", 6, (0.88, 1.0), "V6SabreShieldedMarch"),
            OptionSpec("C", 13, (-1.0, 0.0), "V6FalseBeatBait"),
            OptionSpec("C", 10, (0.5, 0.0), "V6SabreWhipOver"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("C", 15, (0.02, 0.92), "V6SabreCenterlineThrust"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("A", 2, (0.90, 0.0), "V6BoxLaunch"),
        ),
    ),
    # 7: SkyHookBot (Eli Dershwitz, 1.83m) — 12B
    TacticalSkillSpec(
        local_id=7,
        name="Dershwitz_ArmSnipe_CounterCut",
        archetype="SkyHookBot",
        base_loadout=DERSHWITZ_LO,
        base_stats_60=DERSHWITZ_STATS,
        dist_lo=1.65,
        dist_hi=2.70,
        max_decisions=15,
        is_defensive=True,
        options=(
            OptionSpec("A", 5, (0.0, 0.85), "V6SkyhookCounter"),
            OptionSpec("B", 12, (-1.0, 0.80), "V6CounterBindOut"),
            OptionSpec("B", 11, (-1.0, 0.95), "V6ExtendedCounterParry"),
            OptionSpec("B", 0, (-1.0, 0.2, 0.95), "V6ActiveParry"),
            OptionSpec("A", 1, (0.0, 0.0, 0.20), "V6PullShort"),
            OptionSpec("C", 10, (0.5, 0.0), "V6SabreWhipOver"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
        ),
    ),
)


# --- v8 New Modern Olympians (#5 Colin Heathcock, #6 Luigi Samele) ---
_HEATHCOCK_STATS = (9, 8, 15, 12, 9, 7)
_HEATHCOCK_LOADOUT = Loadout(weapon=Weapon.SABRE, left_handed=False, firmness=BladeFirmness.MEDIUM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*_HEATHCOCK_STATS), height_m=1.85, shoe_color=(0.95, 0.55, 0.10))

_SAMELE_STATS = (11, 10, 11, 11, 9, 8)
_SAMELE_LOADOUT = Loadout(weapon=Weapon.SABRE, left_handed=True, firmness=BladeFirmness.FIRM, rest_arc_cm=0.0, stats=FencerStats.from_60pt(*_SAMELE_STATS), height_m=1.93, shoe_color=(0.20, 0.55, 0.90))

SABRE_V8_TACTICAL_SKILLS = SABRE_V8_TACTICAL_SKILLS + (
    TacticalSkillSpec(
        local_id=8,
        name="HeathcockStutterBoxPrep",
        archetype="HeathcockBot",
        base_loadout=_HEATHCOCK_LOADOUT,
        base_stats_60=_HEATHCOCK_STATS,
        dist_lo=2.35,
        dist_hi=3.35,
        max_decisions=16,
        is_defensive=False,
        options=(
            OptionSpec("A", 9, (0.75, 1.0), "V8StutterStepGather"),
            OptionSpec("A", 8, (0.10, 0.95), "V8BalestraBurst"),
            OptionSpec("A", 2, (1.0, 0.95), "V6BoxLaunch"),
            OptionSpec("C", 18, (0.05, 0.95), "V8ForwardRepriseChain"),
            OptionSpec("C", 12, (0.95, 0.0), "V6AttackInPrep"),
            OptionSpec("A", 6, (0.85, 1.0), "V6ShieldedMarch"),
            OptionSpec("A", 1, (2.30, 0.85), "V6PullShortWhiff"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("ATOM", ATOM_ADVANCE_GUARD, label="AdvanceGuard"),
            OptionSpec("ATOM", ATOM_CHECK_FWD, label="CheckFwd"),
        ),
    ),
    TacticalSkillSpec(
        local_id=9,
        name="HeathcockExplosiveBalestraFinish",
        archetype="HeathcockBot",
        base_loadout=_HEATHCOCK_LOADOUT,
        base_stats_60=_HEATHCOCK_STATS,
        dist_lo=1.70,
        dist_hi=2.65,
        max_decisions=16,
        is_defensive=False,
        options=(
            OptionSpec("A", 8, (0.10, 0.95), "V8BalestraBurst"),
            OptionSpec("C", 18, (0.10, 0.95), "V8ForwardRepriseChain"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("C", 10, (0.5, 0.0), "V6SabreWhipOver"),
            OptionSpec("C", 15, (0.10, 0.95), "V6SabreCenterlineThrust"),
            OptionSpec("C", 0, (1.0, 0.0, 0.0), "V6FeintDisengage"),
            OptionSpec("A", 9, (0.60, -1.0), "V8StutterStepGather"),
            OptionSpec("B", 1, (1.0, 0.90), "V6BladeBeat"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_FLANK, label="SabreCutFlank"),
        ),
    ),
    TacticalSkillSpec(
        local_id=10,
        name="SameleSouthpawCounterTime",
        archetype="SameleBot",
        base_loadout=_SAMELE_LOADOUT,
        base_stats_60=_SAMELE_STATS,
        dist_lo=2.05,
        dist_hi=3.05,
        max_decisions=18,
        is_defensive=True,
        options=(
            OptionSpec("B", 14, (1.0, 0.95), "V8CounterTimeParry"),
            OptionSpec("B", 0, (0.0, 0.90, 0.95), "V6ActiveParry"),
            OptionSpec("B", 11, (1.0, 0.92), "V6ExtendedCounterParry"),
            OptionSpec("B", 7, (0.75, 0.90), "V6LowInvParryRiposte"),
            OptionSpec("A", 1, (2.35, 0.85), "V6PullShortWhiff"),
            OptionSpec("C", 15, (0.10, 0.95), "V6SabreCenterlineThrust"),
            OptionSpec("B", 12, (1.0, 0.85), "V6CounterBindOut"),
            OptionSpec("A", 5, (0.0, 0.85), "V6SkyHookArmCounter"),
            OptionSpec("ATOM", ATOM_RETREAT_GUARD, label="RetreatGuard"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
        ),
    ),
    TacticalSkillSpec(
        local_id=11,
        name="SameleParryRipostePoint",
        archetype="SameleBot",
        base_loadout=_SAMELE_LOADOUT,
        base_stats_60=_SAMELE_STATS,
        dist_lo=1.70,
        dist_hi=2.65,
        max_decisions=18,
        is_defensive=False,
        options=(
            OptionSpec("B", 14, (-1.0, 0.95), "V8CounterTimeParry"),
            OptionSpec("C", 15, (0.05, 0.95), "V6SabreCenterlineThrust"),
            OptionSpec("B", 1, (1.0, 0.90), "V6BladeBeat"),
            OptionSpec("C", 4, (0.0, 0.0), "V6EdgeCutArc"),
            OptionSpec("A", 6, (0.80, 1.0), "V6ShieldedMarch"),
            OptionSpec("C", 12, (0.90, 0.0), "V6AttackInPrep"),
            OptionSpec("B", 10, (1.0, 0.90), "V6LowSweepParry"),
            OptionSpec("C", 18, (0.05, 0.90), "V8ForwardRepriseChain"),
            OptionSpec("ATOM", ATOM_SABRE_CUT_MASK, label="SabreCutMask"),
            OptionSpec("ATOM", ATOM_CHECK_BACK, label="CheckBack"),
        ),
    ),
)


if __name__ == "__main__":
    train_weapon_tactics(Weapon.SABRE, SABRE_V8_TACTICAL_SKILLS, "checkpoints/tactics_v8_sabre", v6_mode=True)
