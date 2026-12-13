"""Base class and registry for deterministic human-training coach bots (`coach:*`).

Coach bots run through the exact same `/api/bot/{select,reset,act}` bridge as live RL bots,
allowing any footwork, defensive bladework, or offensive bladework drill to pair the human
with a predictable, configurable fencing partner.
"""

from __future__ import annotations

from typing import Any

from fencing_sdk.agent import FencerAgent
from fencing_sdk.obs import ObservationView
from fencing_sdk.types import Arm, Footwork, GuardLine, Loadout, RawAction, Stance, Weapon


def _parse_weapon_option(options: dict[str, Any] | None, default: Weapon = Weapon.EPEE) -> Weapon:
    if not options:
        return default
    raw = str(options.get("weapon", "")).strip().lower()
    if raw == "foil":
        return Weapon.FOIL
    if raw == "sabre":
        return Weapon.SABRE
    if raw == "epee":
        return Weapon.EPEE
    return default


class DrillCoachBot(FencerAgent):
    """Base class for scripted fencing coach partners used in `?drill` mode."""

    coach_id: str = "coach:epee:base"
    label: str = "Coach"
    description: str = "Base scripted drill coach."

    def __init__(
        self,
        loadout: Loadout | None = None,
        options: dict[str, Any] | None = None,
    ) -> None:
        opts = dict(options or {})
        base_loadout = loadout if loadout is not None else Loadout()
        resolved_weapon = _parse_weapon_option(opts, base_loadout.weapon)
        # Canonical drill coach physique: Nedo Nadi (1.88 m, male model, white shoes)
        coach_height_m = float(opts.get("heightM", 1.88))
        coach_gender = str(opts.get("gender", "male"))
        coach_shoe = base_loadout.shoe_color
        base_loadout = Loadout(
            weapon=resolved_weapon,
            height_m=coach_height_m,
            left_handed=base_loadout.left_handed,
            french_grip=base_loadout.french_grip if resolved_weapon == Weapon.EPEE else False,
            firmness=base_loadout.firmness,
            rest_arc_cm=base_loadout.rest_arc_cm,
            stats=base_loadout.stats,
            shoe_color=coach_shoe,
            gender=coach_gender,
        )
        super().__init__(loadout=base_loadout, prevent_planting=False)
        self.options: dict[str, Any] = opts
        self.rep_tick: int = 0
        self._neutral_line: GuardLine = (
            GuardLine.TIERCE if self.loadout.weapon == Weapon.SABRE else GuardLine.SIXTE
        )

    def on_reset(self, seed: int, side: int) -> None:
        self.rep_tick = 0


class DistancePacerCoach(DrillCoachBot):
    """Simple test coach that steadily alternates slow advances and retreats in neutral Sixte.

    Designed to verify the `?drill` engine with a non-touch footwork drill ("Distance & Measure Hold").
    """

    coach_id = "coach:epee:distance_pacer"
    label = "Distance Pacer Coach"
    description = "Steadily alternates slow advances and retreats in neutral Sixte guard."

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(
            loadout=Loadout(weapon=Weapon.EPEE, height_m=1.80),
            options=options,
        )

    def decide(self, obs: ObservationView) -> RawAction:
        cycle_secs = max(1.0, float(self.options.get("cycleSecs", 3.6)))
        min_dist = float(self.options.get("minDistM", 2.15))
        max_dist = float(self.options.get("maxDistM", 3.00))
        poll_hz = max(1.0, float(self.options.get("pollHz", 30.0)))

        elapsed = self.rep_tick / poll_hz
        self.rep_tick += 1
        phase = (elapsed % cycle_secs) / cycle_secs

        dist_m = float(obs.distance_m)
        fw = Footwork.IDLE
        if phase < 0.35 and dist_m > min_dist:
            fw = Footwork.ADVANCE
        elif 0.50 <= phase < 0.85 and dist_m < max_dist and obs.rear_wall_margin_m > 0.9:
            fw = Footwork.RETREAT

        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=self._neutral_line,
            wrist_pitch=0.0,
            wrist_yaw=0.0,
            stance=Stance.STANDARD,
        )


class OpenLineTargetCoach(DrillCoachBot):
    """Basic offensive-drill coach that steps into lunge measure and presents an open high line.

    Holds a calm low-outside Octave guard without counterattacking so the human can practice
    extending first and finishing a clean single-light straight lunge.
    """

    coach_id = "coach:epee:open_line_target"
    label = "Open-Line Target Coach"
    description = "Steps into lunge measure (~2.15 m) and holds an open low-outside guard."

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(
            loadout=Loadout(weapon=Weapon.EPEE, height_m=1.80),
            options=options,
        )

    def decide(self, obs: ObservationView) -> RawAction:
        target_dist = float(self.options.get("targetDistM", 2.15))
        dist_m = float(obs.distance_m)
        self.rep_tick += 1

        fw = Footwork.IDLE
        if dist_m > target_dist + 0.12:
            fw = Footwork.ADVANCE
        elif dist_m < target_dist - 0.25 and obs.rear_wall_margin_m > 0.9:
            fw = Footwork.RETREAT

        return RawAction(
            footwork=fw,
            arm=Arm.RETRACT,
            line=GuardLine.OCTAVE,
            wrist_pitch=-0.25,
            wrist_yaw=0.25,
            stance=Stance.STANDARD,
        )


class StraightLungeFeederCoach(DrillCoachBot):
    """Basic defensive-drill coach that repeats a telegraphed straight extension + lunge.

    Pauses briefly so the human can set en-garde, closes into lunge measure, extends and
    lunges straight in Quarte, holds the finish briefly so the human can parry-riposte, then recovers.
    """

    coach_id = "coach:epee:straight_lunge_feeder"
    label = "Straight Lunge Feeder"
    description = "Delivers a telegraphed straight lunge every ~2.8 s, pausing for your parry-riposte."

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(
            loadout=Loadout(weapon=Weapon.EPEE, height_m=1.80),
            options=options,
        )

    def decide(self, obs: ObservationView) -> RawAction:
        cycle_secs = max(1.8, float(self.options.get("cycleSecs", 2.8)))
        poll_hz = max(1.0, float(self.options.get("pollHz", 30.0)))
        elapsed = self.rep_tick / poll_hz
        self.rep_tick += 1

        # Cycle layout (default 2.8 s):
        # 0.00 - 0.85 s: set measure (~2.18 m), neutral Sixte
        # 0.85 - 1.10 s: telegraph straight extension in Quarte
        # 1.10 - 1.65 s: drive & hold straight lunge (window to parry & riposte)
        # 1.65 - 2.80 s: recover & hold open for riposte before next cycle
        t = elapsed % cycle_secs
        dist_m = float(obs.distance_m)

        if t < 0.85:
            fw = Footwork.IDLE
            if dist_m > 2.25:
                fw = Footwork.ADVANCE
            elif dist_m < 1.95 and obs.rear_wall_margin_m > 0.9:
                fw = Footwork.RETREAT
            return RawAction(
                footwork=fw,
                arm=Arm.NEUTRAL,
                line=GuardLine.SIXTE,
                wrist_pitch=0.0,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )
        if t < 1.10:
            return RawAction(
                footwork=Footwork.ADVANCE if dist_m > 2.15 else Footwork.IDLE,
                arm=Arm.EXTEND,
                line=GuardLine.QUARTE,
                wrist_pitch=0.02,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )
        if t < 1.65:
            return RawAction(
                footwork=Footwork.LUNGE,
                arm=Arm.EXTEND,
                line=GuardLine.QUARTE,
                wrist_pitch=0.02,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )
        return RawAction(
            footwork=Footwork.RECOVER,
            arm=Arm.NEUTRAL,
            line=GuardLine.SIXTE,
            wrist_pitch=0.0,
            wrist_yaw=0.0,
            stance=Stance.STANDARD,
        )


class StaticDummyCoach(DrillCoachBot):
    """Passive stationary partner for Stage 0 biomechanics, guard, stance, and wrist-aiming drills.

    Holds a calm neutral guard without advancing, retreating, or counterattacking so the human
    can isolate footwork balance, leaps, guard transitions, and point control.
    """

    coach_id = "coach:epee:static_dummy"
    label = "Static Target Dummy"
    description = "Holds a stationary, neutral en-garde posture with no opponent pressure."

    def __init__(
        self,
        weapon: Weapon = Weapon.EPEE,
        options: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            loadout=Loadout(weapon=weapon, height_m=1.80),
            options=options,
        )

    def decide(self, obs: ObservationView) -> RawAction:
        self.rep_tick += 1
        return RawAction(
            footwork=Footwork.IDLE,
            arm=Arm.NEUTRAL,
            line=self._neutral_line,
            wrist_pitch=0.0,
            wrist_yaw=0.0,
            stance=Stance.STANDARD,
        )


class StaticDummyFoilCoach(StaticDummyCoach):
    coach_id = "coach:foil:static_dummy"
    label = "Static Foil Target"

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(weapon=Weapon.FOIL, options=options)


class StaticDummySabreCoach(StaticDummyCoach):
    coach_id = "coach:sabre:static_dummy"
    label = "Static Sabre Target"

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(weapon=Weapon.SABRE, options=options)


class BeatFeederCoach(DrillCoachBot):
    """Steps into measure and executes a telegraphed blade beat in Quarte/Sixte every ~2.6 s.

    Used for Stage 1.2 ("Disengage Around the Beat").
    """

    coach_id = "coach:epee:beat_feeder"
    label = "Blade-Beat Feeder"
    description = "Steps into measure and hunts your blade with a telegraphed Sixte/Quarte beat."

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(
            loadout=Loadout(weapon=Weapon.EPEE, height_m=1.80),
            options=options,
        )

    def decide(self, obs: ObservationView) -> RawAction:
        cycle_secs = max(1.8, float(self.options.get("cycleSecs", 2.6)))
        poll_hz = max(1.0, float(self.options.get("pollHz", 30.0)))
        elapsed = self.rep_tick / poll_hz
        self.rep_tick += 1

        t = elapsed % cycle_secs
        dist_m = float(obs.distance_m)

        # 0.00 - 0.80 s: set measure (~2.10 m) in Sixte
        # 0.80 - 1.35 s: extend and sweep across to Quarte to beat the human's blade
        # 1.35 - 2.60 s: pause open in Quarte so the human's disengage-lunge can finish cleanly
        if t < 0.80:
            fw = Footwork.IDLE
            if dist_m > 2.22:
                fw = Footwork.ADVANCE
            elif dist_m < 1.92 and obs.rear_wall_margin_m > 0.9:
                fw = Footwork.RETREAT
            return RawAction(
                footwork=fw,
                arm=Arm.NEUTRAL,
                line=GuardLine.SIXTE,
                wrist_pitch=0.0,
                wrist_yaw=0.15,
                stance=Stance.STANDARD,
            )
        if t < 1.35:
            return RawAction(
                footwork=Footwork.ADVANCE if dist_m > 2.05 else Footwork.IDLE,
                arm=Arm.EXTEND,
                line=GuardLine.QUARTE,
                wrist_pitch=0.0,
                wrist_yaw=-0.55,
                stance=Stance.STANDARD,
            )
        return RawAction(
            footwork=Footwork.IDLE,
            arm=Arm.NEUTRAL,
            line=GuardLine.QUARTE,
            wrist_pitch=-0.10,
            wrist_yaw=-0.35,
            stance=Stance.STANDARD,
        )


class SabreHeadCutFeederCoach(DrillCoachBot):
    """Telegraphed Sabre overhead/head cut feeder for Quinte (5) parry-riposte practice."""

    coach_id = "coach:sabre:head_cut_feeder"
    label = "Sabre Head-Cut Feeder"
    description = "Telegraphs a high overhead lunge cut every ~2.8 s for Quinte (5) parry-riposte."

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(
            loadout=Loadout(weapon=Weapon.SABRE, height_m=1.80),
            options=options,
        )

    def decide(self, obs: ObservationView) -> RawAction:
        cycle_secs = max(1.8, float(self.options.get("cycleSecs", 2.8)))
        poll_hz = max(1.0, float(self.options.get("pollHz", 30.0)))
        elapsed = self.rep_tick / poll_hz
        self.rep_tick += 1

        t = elapsed % cycle_secs
        dist_m = float(obs.distance_m)

        if t < 0.85:
            fw = Footwork.IDLE
            if dist_m > 2.25:
                fw = Footwork.ADVANCE
            elif dist_m < 1.95 and obs.rear_wall_margin_m > 0.9:
                fw = Footwork.RETREAT
            return RawAction(
                footwork=fw,
                arm=Arm.NEUTRAL,
                line=GuardLine.TIERCE,
                wrist_pitch=0.15,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )
        if t < 1.15:
            return RawAction(
                footwork=Footwork.ADVANCE if dist_m > 2.15 else Footwork.IDLE,
                arm=Arm.EXTEND,
                line=GuardLine.QUARTE,
                wrist_pitch=0.90,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )
        if t < 1.65:
            return RawAction(
                footwork=Footwork.LUNGE,
                arm=Arm.EXTEND,
                line=GuardLine.QUARTE,
                wrist_pitch=0.32,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )
        return RawAction(
            footwork=Footwork.RECOVER,
            arm=Arm.RETRACT,
            line=GuardLine.TIERCE,
            wrist_pitch=0.0,
            wrist_yaw=0.25,
            stance=Stance.STANDARD,
        )


class HighGuardFlickTargetCoach(DrillCoachBot):
    """Holds a raised Prime shield guard at ~1.92 m to block straight thrusts and invite wrist flicks."""

    coach_id = "coach:epee:high_guard_flick_target"
    label = "High-Guard Flick Target"
    description = "Holds a raised protective Prime guard at ~1.92 m that blocks straight thrusts — flick over/around the bell."

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(
            loadout=Loadout(weapon=Weapon.EPEE, height_m=1.80),
            options=options,
        )

    def decide(self, obs: ObservationView) -> RawAction:
        target_dist = float(self.options.get("targetDistM", 1.92))
        dist_m = float(obs.distance_m)
        self.rep_tick += 1

        fw = Footwork.IDLE
        if dist_m > target_dist + 0.12:
            fw = Footwork.ADVANCE
        elif dist_m < target_dist - 0.16 and obs.rear_wall_margin_m > 0.9:
            fw = Footwork.RETREAT

        return RawAction(
            footwork=fw,
            arm=Arm.NEUTRAL,
            line=GuardLine.PRIME,
            wrist_pitch=0.15,
            wrist_yaw=-0.15,
            stance=Stance.STANDARD,
        )


class ExtendedSixteBindCoach(DrillCoachBot):
    """Holds a steady extended point-in-line in Sixte (~2.15 m) for Prise de Fer / Bind practice."""

    coach_id = "coach:epee:extended_sixte_target"
    label = "Extended Sixte Target"
    description = "Holds a threatening extended blade in Sixte (~2.15 m) — take the blade before closing."

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(
            loadout=Loadout(weapon=Weapon.EPEE, height_m=1.80),
            options=options,
        )

    def decide(self, obs: ObservationView) -> RawAction:
        target_dist = float(self.options.get("targetDistM", 2.15))
        dist_m = float(obs.distance_m)
        self.rep_tick += 1

        fw = Footwork.IDLE
        if dist_m > target_dist + 0.14:
            fw = Footwork.ADVANCE
        elif dist_m < target_dist - 0.35 and obs.rear_wall_margin_m > 0.9:
            fw = Footwork.RETREAT

        return RawAction(
            footwork=fw,
            arm=Arm.EXTEND,
            line=GuardLine.SIXTE,
            wrist_pitch=0.02,
            wrist_yaw=0.0,
            stance=Stance.STANDARD,
        )


class MarchingLungerCoach(DrillCoachBot):
    """Marches steadily forward and launches a lunge when distance closes below ~2.18 m.

    Used for Stage 1.6 ("Tempo-Break & Distance Trap"): player pulls distance to make the
    lunge fall short, then punishes the recovery window.
    """

    coach_id = "coach:epee:marching_lunger"
    label = "Marching Lunger Coach"
    description = "Marches steadily forward and commits to a lunge at ~2.18 m, then recovers open."

    def __init__(self, options: dict[str, Any] | None = None) -> None:
        super().__init__(
            loadout=Loadout(weapon=Weapon.EPEE, height_m=1.80),
            options=options,
        )
        self._phase: str = "march"
        self._phase_ticks: int = 0

    def on_reset(self, seed: int, side: int) -> None:
        super().on_reset(seed, side)
        self._phase = "march"
        self._phase_ticks = 0

    def decide(self, obs: ObservationView) -> RawAction:
        poll_hz = max(1.0, float(self.options.get("pollHz", 30.0)))
        trigger_dist = float(self.options.get("triggerDistM", 2.18))
        dist_m = float(obs.distance_m)
        self.rep_tick += 1
        self._phase_ticks += 1
        phase_secs = self._phase_ticks / poll_hz

        if self._phase == "march":
            if dist_m <= trigger_dist and self.rep_tick > int(0.4 * poll_hz):
                self._phase = "telegraph"
                self._phase_ticks = 0
            return RawAction(
                footwork=Footwork.ADVANCE,
                arm=Arm.NEUTRAL,
                line=GuardLine.SIXTE,
                wrist_pitch=0.0,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )

        if self._phase == "telegraph":
            if phase_secs >= 0.20:
                self._phase = "lunge"
                self._phase_ticks = 0
            return RawAction(
                footwork=Footwork.ADVANCE,
                arm=Arm.EXTEND,
                line=GuardLine.SIXTE,
                wrist_pitch=0.02,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )

        if self._phase == "lunge":
            if phase_secs >= 0.48:
                self._phase = "recover"
                self._phase_ticks = 0
            return RawAction(
                footwork=Footwork.LUNGE,
                arm=Arm.EXTEND,
                line=GuardLine.SIXTE,
                wrist_pitch=0.02,
                wrist_yaw=0.0,
                stance=Stance.STANDARD,
            )

        # recover window (~1.35 s open for the human's punish)
        if phase_secs >= 1.35:
            self._phase = "march"
            self._phase_ticks = 0
        return RawAction(
            footwork=Footwork.RECOVER,
            arm=Arm.RETRACT,
            line=GuardLine.OCTAVE,
            wrist_pitch=-0.20,
            wrist_yaw=0.15,
            stance=Stance.STANDARD,
        )


COACH_REGISTRY: dict[str, type[DrillCoachBot]] = {
    StaticDummyCoach.coach_id: StaticDummyCoach,
    StaticDummyFoilCoach.coach_id: StaticDummyFoilCoach,
    StaticDummySabreCoach.coach_id: StaticDummySabreCoach,
    DistancePacerCoach.coach_id: DistancePacerCoach,
    OpenLineTargetCoach.coach_id: OpenLineTargetCoach,
    BeatFeederCoach.coach_id: BeatFeederCoach,
    StraightLungeFeederCoach.coach_id: StraightLungeFeederCoach,
    SabreHeadCutFeederCoach.coach_id: SabreHeadCutFeederCoach,
    HighGuardFlickTargetCoach.coach_id: HighGuardFlickTargetCoach,
    ExtendedSixteBindCoach.coach_id: ExtendedSixteBindCoach,
    MarchingLungerCoach.coach_id: MarchingLungerCoach,
}


def create_coach_bot(bot_id: str, options: dict[str, Any] | None = None) -> DrillCoachBot:
    cls = COACH_REGISTRY.get(bot_id)
    if cls is None:
        raise ValueError(f"Unknown coach botId: {bot_id}")
    return cls(options=options)
