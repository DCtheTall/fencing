"""BetaBot — Coach Beta's Olympic Épée Heuristic Fencer Bot (v4).

Design Philosophy ("Olympic Épée: Forearm Sniper & Pull-Short Counter-Time"):
1. Exact 3D Geometric Aiming: Computes target pitch/yaw in the ego blade frame
   for opponent forearm (bypassing the 0.068m bell guard onto the forearm
   capsule), chest, and front thigh, compensating for guard-line offsets and
   low-line pitch bias while staying below the CoM swing-instability deadzone.
2. Golden Rule 1 — Shallow Half-Lunge Forearm Snipe (2.15-2.62m): When an
   opponent extends their arm in measure, launches a crisp 6-tick half-lunge
   (or standing snipe at 2.00-2.22m) at their forearm from an angled line,
   keeping torso distance > 2.00m so their point falls short while ours scores
   a clean single light, then recovers immediately (0.55x recovery time).
3. Golden Rule 2 — Anti-Double Discipline: Never deep-lunges or flèches into
   an already-extended opponent blade. Reserves explosive chest Lunges/Flèches
   for vulnerable states (LungeHold, Recovering, off-balance) or unextended
   opponents (opp_arm < 0.55).
4. Golden Rule 3 — Pull-Short Stop-Hit & Riposte: On opponent LungeDrive or
   Fleche, retreats cleanly while aiming an opposition stop-hit at their
   protruding forearm (scoring >40ms ahead of lockout) or making them fall
   short, then instantly cancels retreat into a punish Lunge/Flèche on
   LungeHold/Recovering.
5. FIE Score & Clock Management: Adapts measure, bait frequency, and pressure
   to score differential and remaining bout clock.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Constants mirrored from crates/sim-core/src/{fencer,blade}.rs
PISTE_HALF_LENGTH = 7.0
MAX_WRIST_PITCH = 0.85
MAX_WRIST_YAW = 0.85

# Footwork action codes
FW_IDLE = 0
FW_ADVANCE = 1
FW_RETREAT = 2
FW_LUNGE = 3
FW_RECOVER = 4
FW_FLECHE = 5

# Arm action codes
ARM_NEUTRAL = 0
ARM_EXTEND = 1
ARM_RETRACT = 2

# Guard line codes
LINE_QUARTE = 0   # High inside (4):  y=+0.02, lat=-0.15
LINE_SIXTE = 1    # High outside (6): y=+0.02, lat=+0.16
LINE_SEPTIME = 2  # Low inside (7):   y=-0.34, lat=-0.16
LINE_OCTAVE = 3   # Low outside (8):  y=-0.34, lat=+0.18

# Observed footwork state codes (obs[5]*7, obs[10]*7)
ST_ENGARDE = 0
ST_STEP_REACH = 1
ST_STEP_CLOSE = 2
ST_PLANTING = 3
ST_LUNGE_DRIVE = 4
ST_LUNGE_HOLD = 5
ST_RECOVERING = 6
ST_FLECHE = 7

_LINE_OFFSETS = (
    (0.02, -0.15),   # Quarte
    (0.02, 0.16),    # Sixte
    (-0.34, -0.16),  # Septime
    (-0.34, 0.18),   # Octave
)

_LOW_LINE_PITCH = (0.04, 0.04, -0.14, -0.14)


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


class BetaBot(BaseFencerBot):
    """Olympic Épée heuristic bot: forearm sniper, pull-short counter-time, and FIE tactics."""

    name = "BetaBot"

    def __init__(self) -> None:
        self._seed: int = 0
        self._rng_state: int = 0x9E3779B97F4A7C15
        self._tick: int = 0
        self._bout_tick: int = 0
        self._prev_phase: int = 0

        # Tactical state machine
        self._mode: str = "probe"  # probe, bait, attack
        self._mode_ticks: int = 0
        self._lunge_ticks: int = 0
        self._shallow_lunge: bool = False
        self._pref_line: int = LINE_QUARTE
        self._attack_line: int = LINE_QUARTE
        self._target_zone: str = "chest"  # chest, arm, leg
        self._step_timer: int = 0
        self._step_dir: int = FW_IDLE
        self._bait_cooldown: int = 0
        self._snipe_cooldown: int = 0

        # Smoothed wrist command (keeps omega below 4.5 rad/s stability deadzone)
        self._cmd_pitch: float = 0.0
        self._cmd_yaw: float = 0.0

        # Adaptive opponent telemetry
        self._opp_lunge_count: int = 0
        self._prev_opp_fw: int = ST_ENGARDE
        self._opp_reactive_hits: int = 0

    def _next_u32(self) -> int:
        x = self._rng_state & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 12) & 0xFFFFFFFFFFFFFFFF
        x ^= (x << 25) & 0xFFFFFFFFFFFFFFFF
        x ^= (x >> 27) & 0xFFFFFFFFFFFFFFFF
        self._rng_state = x
        return ((x * 0x2545F4914F6CDD1D) & 0xFFFFFFFFFFFFFFFF) >> 32

    def _rand_unit(self) -> float:
        return self._next_u32() / 4294967296.0

    def reset(
        self,
        side: int = 0,
        weapon: str = "epee",
        *,
        seed: int | None = None,
    ) -> None:
        actual_seed = int(seed if seed is not None else side)
        self._seed = actual_seed
        s = (actual_seed ^ 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF
        if s == 0:
            s = 0x9E3779B97F4A7C15
        self._rng_state = s
        self._tick = 0
        self._prev_phase = 0
        self._opp_lunge_count = 0
        self._prev_opp_fw = ST_ENGARDE
        self._opp_reactive_hits = 0
        self._reset_exchange()

    def _reset_exchange(self) -> None:
        self._bout_tick = 0
        self._mode = "probe"
        self._mode_ticks = 0
        self._lunge_ticks = 0
        self._shallow_lunge = False
        self._pref_line = LINE_QUARTE if (self._next_u32() & 1) == 0 else LINE_SIXTE
        self._attack_line = self._pref_line
        self._target_zone = "chest"
        self._step_timer = 0
        self._step_dir = FW_IDLE
        self._bait_cooldown = 12
        self._snipe_cooldown = 0
        self._cmd_pitch = 0.0
        self._cmd_yaw = 0.0

    def _aim_at_rel_point(
        self,
        tx: float,
        ty: float,
        tz: float,
        line: int,
        max_delta: float = 0.24,
    ) -> tuple[float, float]:
        tx_safe = max(tx, 0.18)
        horiz = math.hypot(tx_safe, tz)
        pitch_rad = math.atan2(ty, horiz)
        yaw_rad = math.atan2(tz, tx_safe)

        low_bias = _LOW_LINE_PITCH[line]
        raw_pitch = _clamp((pitch_rad - low_bias) / MAX_WRIST_PITCH, -0.95, 0.95)
        raw_yaw = _clamp(yaw_rad / MAX_WRIST_YAW, -0.95, 0.95)

        dp = _clamp(raw_pitch - self._cmd_pitch, -max_delta, max_delta)
        dy = _clamp(raw_yaw - self._cmd_yaw, -max_delta, max_delta)
        self._cmd_pitch = _clamp(self._cmd_pitch + dp, -0.95, 0.95)
        self._cmd_yaw = _clamp(self._cmd_yaw + dy, -0.95, 0.95)
        return self._cmd_pitch, self._cmd_yaw

    def _estimate_my_guard(self, my_fw: int, my_arm: float, my_line: int) -> tuple[float, float, float]:
        if my_fw in (ST_LUNGE_DRIVE, ST_LUNGE_HOLD):
            hip_y = 0.60 if self._shallow_lunge else 0.54
            sh_x = 0.28 if self._shallow_lunge else 0.32
        elif my_fw == ST_FLECHE:
            hip_y = 0.80
            sh_x = 0.34
        else:
            hip_y = 0.84
            sh_x = 0.21
        sh_y = hip_y + 0.49
        sh_z = 0.105
        reach = 0.06 + (0.585 - 0.06) * _clamp(my_arm, 0.0, 1.0)
        ly, llat = _LINE_OFFSETS[my_line]
        return (sh_x + reach, sh_y + ly, sh_z + llat)

    def _target_rel_from_guard(
        self,
        zone: str,
        dist: float,
        my_fw: int,
        my_arm: float,
        target_line: int,
        opp_fw: int,
        obs: np.ndarray,
    ) -> tuple[float, float, float]:
        gx, gy, gz = self._estimate_my_guard(my_fw, my_arm, target_line)

        if zone == "arm":
            n1x, n1y, n1z = float(obs[30]), float(obs[31]), float(obs[32])
            n2x, n2y, n2z = float(obs[33]), float(obs[34]), float(obs[35])
            ogx = n1x - (n2x - n1x)
            ogy = n1y - (n2y - n1y)
            ogz = n1z - (n2z - n1z)
            # Aim onto forearm capsule 0.16m behind opponent's bell guard
            tx = ogx + 0.16
            ty = ogy - 0.02
            tz = ogz * 0.90
            if 0.35 < tx < dist - 0.10:
                return (tx, ty, tz)

        if opp_fw in (ST_LUNGE_DRIVE, ST_LUNGE_HOLD):
            opp_hip_y = 0.54
            opp_torso_x = dist - 0.12
            chest_offset_y = 0.36
        elif opp_fw == ST_FLECHE:
            opp_hip_y = 0.80
            opp_torso_x = dist - 0.14
            chest_offset_y = 0.34
        else:
            opp_hip_y = 0.84
            opp_torso_x = dist - 0.04
            chest_offset_y = 0.34

        if zone == "leg":
            tx = (dist - 0.28) - gx
            ty = (opp_hip_y - 0.22) - gy
            tz = 0.04 - gz
            return (tx, ty, tz)

        tx = opp_torso_x - gx
        ty = (opp_hip_y + chest_offset_y) - gy
        tz = 0.0 - gz
        return (tx, ty, tz)

    def _choose_opposition_line(self, opp_line: int, opp_mid_y: float) -> int:
        if opp_line in (LINE_SEPTIME, LINE_OCTAVE) or opp_mid_y < -0.22:
            return LINE_SEPTIME if opp_line == LINE_OCTAVE else LINE_OCTAVE
        return LINE_QUARTE

    def _choose_open_attack_line(self, opp_line: int) -> int:
        r = self._next_u32() % 10
        if opp_line == LINE_QUARTE:
            return LINE_SIXTE if r < 7 else LINE_OCTAVE
        if opp_line == LINE_SIXTE:
            return LINE_QUARTE if r < 7 else LINE_SEPTIME
        if opp_line == LINE_SEPTIME:
            return LINE_SIXTE if r < 6 else LINE_QUARTE
        return LINE_QUARTE if r < 7 else LINE_SIXTE

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1

        dist = float(obs[0]) * PISTE_HALF_LENGTH
        closing_vel = float(obs[1]) * 5.0
        my_x = float(obs[2]) * PISTE_HALF_LENGTH
        my_vx = float(obs[3]) * 5.0
        my_com = float(obs[4])
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])

        opp_com = float(obs[9])
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_cd = float(obs[11])
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        opp_mid_y = float(obs[34])

        clock_norm = float(obs[45])
        score_diff = int(round(float(obs[46]) * 15.0))
        phase = int(round(float(obs[47]) * 4.0))

        if phase != 0:
            self._prev_phase = phase
            return np.array([FW_IDLE, ARM_NEUTRAL, LINE_QUARTE, 0.0, 0.0], dtype=np.float32)
        if self._prev_phase != 0:
            self._prev_phase = 0
            self._reset_exchange()

        self._bout_tick += 1
        self._mode_ticks += 1
        if self._bait_cooldown > 0:
            self._bait_cooldown -= 1
        if self._snipe_cooldown > 0:
            self._snipe_cooldown -= 1

        if opp_fw in (ST_LUNGE_DRIVE, ST_FLECHE) and self._prev_opp_fw not in (ST_LUNGE_DRIVE, ST_FLECHE):
            self._opp_lunge_count += 1
            if self._mode == "bait":
                self._opp_reactive_hits += 1
        self._prev_opp_fw = opp_fw

        protect_lead = (score_diff >= 2) or (score_diff >= 1 and clock_norm < 0.35)
        need_score = (score_diff <= -1 and clock_norm < 0.55) or (score_diff <= -2)
        near_back_edge = my_x < -5.3

        # ------------------------------------------------------------------
        # 1. ACTIVE LUNGE / FLÈCHE / RECOVERY MANAGEMENT
        # ------------------------------------------------------------------
        if my_fw == ST_LUNGE_HOLD:
            # Recover IMMEDIATELY on tick 1 of LungeHold so we never hang exposed!
            line = self._choose_opposition_line(opp_line, opp_mid_y)
            tx, ty, tz = self._target_rel_from_guard(
                "chest", dist, my_fw, my_arm, line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, line, max_delta=0.22)
            self._mode = "probe"
            self._mode_ticks = 0
            self._lunge_ticks = 0
            self._shallow_lunge = False
            return np.array([FW_RECOVER, ARM_EXTEND, line, p, y], dtype=np.float32)

        if my_fw == ST_LUNGE_DRIVE:
            self._lunge_ticks += 1
            line = self._attack_line
            zone = self._target_zone
            tx, ty, tz = self._target_rel_from_guard(
                zone, dist, my_fw, 1.0, line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, line, max_delta=0.28)
            # Shallow half-lunge for forearm snipe, OR abort deep lunge early ONLY if opponent
            # is actively retreating away (avoids 1.65x slow recovery punished by Flèche!).
            if self._shallow_lunge:
                keep_driving = self._lunge_ticks < 6 and dist > 2.04
            elif self._lunge_ticks >= 9 and closing_vel < -0.15:
                keep_driving = False
            else:
                keep_driving = dist > 1.38
            fw = FW_LUNGE if keep_driving else FW_IDLE
            return np.array([fw, ARM_EXTEND, line, p, y], dtype=np.float32)

        if my_fw == ST_FLECHE:
            line = self._attack_line
            zone = self._target_zone
            tx, ty, tz = self._target_rel_from_guard(
                zone, dist, my_fw, 1.0, line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, line, max_delta=0.28)
            return np.array([FW_IDLE, ARM_EXTEND, line, p, y], dtype=np.float32)

        if my_fw == ST_RECOVERING:
            self._lunge_ticks = 0
            self._shallow_lunge = False
            # Always aim straight at opponent CHEST in Quarte opposition while recovering
            # (prevents close-range arm-aim pitch spikes and punishes recovery Flèches!).
            line = self._choose_opposition_line(opp_line, opp_mid_y)
            tx, ty, tz = self._target_rel_from_guard(
                "chest", dist, my_fw, my_arm, line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, line, max_delta=0.26)
            return np.array([FW_IDLE, ARM_EXTEND if dist < 2.55 else ARM_NEUTRAL, line, p, y], dtype=np.float32)

        self._lunge_ticks = 0
        self._shallow_lunge = False

        # ------------------------------------------------------------------
        # 2. PUNISH VULNERABLE OPPONENT (Clean Single-Light Riposte!)
        # ------------------------------------------------------------------
        opp_vulnerable = (
            opp_fw in (ST_LUNGE_HOLD, ST_RECOVERING)
            or opp_com > 0.58
            or (opp_cd > 0.08 and opp_arm < 0.72 and dist < 2.55)
        )
        if opp_vulnerable and my_cd <= 0.0 and my_com < 0.54 and 1.25 < dist < 2.85:
            line = self._choose_open_attack_line(opp_line)
            # If opponent is still extended in LungeHold, snipe their forearm from safe range;
            # if Recovering or unextended, drive cleanly into chest!
            if opp_fw == ST_LUNGE_HOLD and opp_arm > 0.75 and dist > 2.08:
                zone = "arm"
                self._shallow_lunge = True
                fw = FW_LUNGE
            else:
                zone = "chest"
                self._shallow_lunge = False
                fw = FW_FLECHE if (dist > 2.35 and not protect_lead) else FW_LUNGE
            self._attack_line = line
            self._target_zone = zone
            self._mode = "attack"
            self._mode_ticks = 0
            tx, ty, tz = self._target_rel_from_guard(
                zone, dist, ST_LUNGE_DRIVE, 1.0, line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, line, max_delta=0.30)
            return np.array([fw, ARM_EXTEND, line, p, y], dtype=np.float32)

        # ------------------------------------------------------------------
        # 3. GOLDEN RULE 3: PULL-SHORT STOP-HIT ON INCOMING LUNGE / FLÈCHE
        # ------------------------------------------------------------------
        opp_attacking = (
            opp_fw in (ST_LUNGE_DRIVE, ST_FLECHE)
            or (closing_vel > 1.75 and opp_arm > 0.72 and dist < 2.45)
        )
        if opp_attacking and dist < 2.75:
            opp_close_line = self._choose_opposition_line(opp_line, opp_mid_y)
            # Aim at opponent's protruding forearm while retreating -> lands >40ms BEFORE
            # their tip can reach our retreating torso!
            zone = "arm" if (dist > 1.92 and opp_arm > 0.65) else "chest"
            if not near_back_edge:
                fw = FW_RETREAT
            else:
                fw = FW_LUNGE if (my_cd <= 0.0 and dist < 2.25) else FW_IDLE
                if fw == FW_LUNGE:
                    self._attack_line = opp_close_line
                    self._target_zone = zone

            tx, ty, tz = self._target_rel_from_guard(
                zone, dist, my_fw, 1.0, opp_close_line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, opp_close_line, max_delta=0.28)
            self._mode = "probe"
            self._mode_ticks = 0
            return np.array([fw, ARM_EXTEND, opp_close_line, p, y], dtype=np.float32)

        # ------------------------------------------------------------------
        # 4. TOO CLOSE (< 1.45m): Break distance cleanly
        # ------------------------------------------------------------------
        if dist < 1.45:
            line = self._choose_opposition_line(opp_line, opp_mid_y)
            fw = FW_RETREAT if not near_back_edge else FW_IDLE
            tx, ty, tz = self._target_rel_from_guard(
                "chest", dist, my_fw, my_arm, line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, line, max_delta=0.20)
            return np.array([fw, ARM_EXTEND, line, p, y], dtype=np.float32)

        # ------------------------------------------------------------------
        # 5. PRE-RETREAT BAIT (Draws reactive lunges into empty air!)
        # ------------------------------------------------------------------
        if self._mode == "bait":
            if self._mode_ticks <= 5:
                fw = FW_RETREAT if not near_back_edge else FW_IDLE
                line = self._pref_line
                tx, ty, tz = self._target_rel_from_guard(
                    "chest", dist, my_fw, 0.90, line, opp_fw, obs
                )
                p, y = self._aim_at_rel_point(tx, ty, tz, line, max_delta=0.22)
                return np.array([fw, ARM_EXTEND, line, p, y], dtype=np.float32)
            elif self._mode_ticks <= 16:
                fw = FW_RETREAT if (dist < 2.40 and not near_back_edge) else FW_IDLE
                line = self._choose_opposition_line(opp_line, opp_mid_y)
                tx, ty, tz = self._target_rel_from_guard(
                    "chest", dist, my_fw, my_arm, line, opp_fw, obs
                )
                p, y = self._aim_at_rel_point(tx, ty, tz, line, max_delta=0.20)
                return np.array([fw, ARM_NEUTRAL, line, p, y], dtype=np.float32)
            else:
                self._mode = "probe"
                self._mode_ticks = 0
                self._bait_cooldown = 22

        # ------------------------------------------------------------------
        # 6. GOLDEN RULE 1: FOREARM SNIPE & ANTI-MARCHING STOP-HIT WALL
        # ------------------------------------------------------------------
        opp_extended = opp_arm > 0.62
        opp_closing = closing_vel > 0.35 or opp_fw in (ST_STEP_REACH, ST_STEP_CLOSE)

        # Anti-marching stop-hit wall: if opponent marches forward with a bent/neutral arm
        # (arm < 0.50) into 1.70-2.12m, our extended arm is ~0.30m longer than theirs ->
        # extend straight into their chest while holding/micro-retreating for a clean single light!
        if (
            opp_arm < 0.50
            and opp_closing
            and 1.70 <= dist <= 2.12
            and self._mode == "probe"
        ):
            wall_line = LINE_QUARTE
            fw = FW_RETREAT if (dist < 2.02 and not near_back_edge) else FW_IDLE
            tx, ty, tz = self._target_rel_from_guard(
                "chest", dist, my_fw, 1.0, wall_line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, wall_line, max_delta=0.28)
            return np.array([fw, ARM_EXTEND, wall_line, p, y], dtype=np.float32)

        # If opponent is CLOSING with an extended arm in [1.92, 2.42]:
        # NEVER lunge into them (that causes doubles!). Micro-retreat while aiming
        # at their protruding forearm so they impale their arm onto our point
        # while their tip falls short of our retreating torso!
        if opp_arm > 0.65 and opp_closing and 1.92 <= dist <= 2.42 and not near_back_edge:
            snipe_line = LINE_SIXTE if opp_line == LINE_QUARTE else LINE_QUARTE
            tx, ty, tz = self._target_rel_from_guard(
                "arm", dist, my_fw, 1.0, snipe_line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, snipe_line, max_delta=0.26)
            return np.array([FW_RETREAT, ARM_EXTEND, snipe_line, p, y], dtype=np.float32)

        # Shallow half-lunge forearm snipe ONLY when opponent is stationary (not closing!)
        if (
            opp_arm > 0.68
            and not opp_closing
            and 2.24 <= dist <= 2.62
            and my_cd <= 0.0
            and my_com < 0.48
            and self._snipe_cooldown == 0
            and self._mode == "probe"
        ):
            # Angled line clears opponent's 0.068m bell guard and hits forearm capsule!
            snipe_line = LINE_SIXTE if opp_line == LINE_QUARTE else LINE_QUARTE
            self._attack_line = snipe_line
            self._target_zone = "arm"
            self._shallow_lunge = True
            self._mode = "attack"
            self._mode_ticks = 0
            self._snipe_cooldown = 22
            tx, ty, tz = self._target_rel_from_guard(
                "arm", dist, ST_LUNGE_DRIVE, 1.0, snipe_line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, snipe_line, max_delta=0.28)
            return np.array([FW_LUNGE, ARM_EXTEND, snipe_line, p, y], dtype=np.float32)

        # Standing/retreating forearm snipe when opponent is extended at 1.96-2.24m (ZERO lunge risk!)
        if opp_arm > 0.72 and 1.96 <= dist < 2.24 and not near_back_edge:
            snipe_line = LINE_SIXTE if opp_line == LINE_QUARTE else LINE_QUARTE
            tx, ty, tz = self._target_rel_from_guard(
                "arm", dist, my_fw, 1.0, snipe_line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, snipe_line, max_delta=0.24)
            return np.array([FW_RETREAT, ARM_EXTEND, snipe_line, p, y], dtype=np.float32)

        # ------------------------------------------------------------------
        # 7. GOLDEN RULE 2: MEASURE CONTROL, BAIT & CLEAN OFFENSE
        # ------------------------------------------------------------------
        if need_score:
            ideal_min, ideal_max = (2.20, 2.50) if opp_extended else (2.06, 2.34)
        elif protect_lead:
            ideal_min, ideal_max = 2.30, 2.72
        else:
            ideal_min, ideal_max = (2.22, 2.54) if opp_extended else (2.12, 2.42)

        # Pre-retreat bait against non-extended / reactive opponents
        if (
            self._bait_cooldown == 0
            and 1.94 <= dist <= 2.24
            and my_com < 0.45
            and not near_back_edge
            and not opp_extended
            and (self._opp_lunge_count >= 1 or self._bout_tick > 30)
        ):
            roll = self._rand_unit()
            bait_prob = 0.72 if self._opp_reactive_hits > 0 else 0.55
            if roll < bait_prob:
                self._mode = "bait"
                self._mode_ticks = 0
                tx, ty, tz = self._target_rel_from_guard(
                    "chest", dist, my_fw, 0.85, self._pref_line, opp_fw, obs
                )
                p, y = self._aim_at_rel_point(tx, ty, tz, self._pref_line, max_delta=0.22)
                return np.array([FW_RETREAT, ARM_EXTEND, self._pref_line, p, y], dtype=np.float32)
            else:
                self._bait_cooldown = 16

        # Explosive chest Lunge ONLY when opponent is NOT holding an extended point
        # AND NOT actively closing at us (prevents walking/flèching into counter-attacks!).
        attack_interval = 24 if need_score else (48 if protect_lead else 34)
        if (
            not opp_extended
            and not opp_closing
            and self._mode_ticks >= attack_interval
            and 1.92 <= dist <= 2.48
            and my_cd <= 0.0
            and my_com < 0.48
        ):
            atk_line = self._choose_open_attack_line(opp_line)
            zone = "leg" if (atk_line in (LINE_SEPTIME, LINE_OCTAVE) and dist < 2.20) else "chest"
            # Reserve Flèche for trapped/recovering opponents or desperate late-clock attacks;
            # use controlled Lunge on open floor so we can recover immediately if needed.
            use_fleche = need_score and clock_norm < 0.25 and 2.15 <= dist <= 2.48
            fw = FW_FLECHE if use_fleche else FW_LUNGE
            self._attack_line = atk_line
            self._target_zone = zone
            self._shallow_lunge = False
            self._mode = "attack"
            self._mode_ticks = 0
            tx, ty, tz = self._target_rel_from_guard(
                zone, dist, ST_LUNGE_DRIVE, 1.0, atk_line, opp_fw, obs
            )
            p, y = self._aim_at_rel_point(tx, ty, tz, atk_line, max_delta=0.30)
            return np.array([fw, ARM_EXTEND, atk_line, p, y], dtype=np.float32)

        # Broken-tempo footwork
        if self._step_timer > 0:
            self._step_timer -= 1
            fw = self._step_dir
        else:
            if dist > ideal_max + 0.35:
                self._step_dir = FW_ADVANCE
                self._step_timer = 10 + (self._next_u32() % 7)
                fw = FW_ADVANCE
            elif dist > ideal_max:
                self._step_dir = FW_ADVANCE
                self._step_timer = 4 + (self._next_u32() % 5)
                fw = FW_ADVANCE
            elif dist < ideal_min and not near_back_edge:
                self._step_dir = FW_RETREAT
                self._step_timer = 4 + (self._next_u32() % 5)
                fw = FW_RETREAT
            else:
                roll = self._next_u32() % 10
                if roll < 2:
                    self._step_dir = FW_ADVANCE
                    self._step_timer = 3
                elif roll < 5 and not near_back_edge:
                    self._step_dir = FW_RETREAT
                    self._step_timer = 3
                else:
                    self._step_dir = FW_IDLE
                    self._step_timer = 5 + (self._next_u32() % 6)
                fw = self._step_dir

        if self._bout_tick % 38 == 0:
            self._pref_line = LINE_QUARTE if self._pref_line == LINE_SIXTE else LINE_SIXTE
        line = self._pref_line
        arm = ARM_EXTEND if (dist < 1.85) else ARM_NEUTRAL

        tx, ty, tz = self._target_rel_from_guard(
            "chest", dist, my_fw, my_arm, line, opp_fw, obs
        )
        p, y = self._aim_at_rel_point(tx, ty, tz, line, max_delta=0.16)
        return np.array([fw, arm, line, p, y], dtype=np.float32)
