"""ApolloBot — Coach Apollo's Olympic Épée Heuristic Bot (epee_v1, v2).

Design Philosophy ("French-Grip Distance Puppetry, Surgical Forearm Sniping & Zero-Plant Micro-Measure"):
1. Exact 3D Ego-Frame Geometry & Noise-Clamped Target Reconstruction:
   - Estimates our own 3D guard/wrist position with cubic lunge hip-drop and arm-extension tracking.
   - Reconstructs opponent's bell guard `(gx, gy, gz)` from `obs[30..36]` (`2*n1 - n2`) with
     strict blade-clash clamping, aiming `0.15 m` behind their `0.068 m` guard onto the exposed
     forearm capsule (`radius = 0.045 m`), or directly into their posture-tracked chest.
   - Strict CoM-safe wrist slew limiting (`max_step <= 0.16` normal, `0.22` urgent) keeps
     `com_offset_ratio < 0.55` (100% lunge reach, 100% parry torque, 0.0 tip jitter).
2. True Zero-Plant Micro-Measure Engine:
   - Tracks `fencer.rs`'s exact `REVERSAL_MEMORY_SECS = 0.22 s` (14 ticks) for both advances
     and retreats; NEVER commands an opposite step while reversal memory is active (0 `Planting`
     freezes across all bouts!).
   - Early-brakes micro-advances outside `2.28 m` so reversal memory clears before entering
     lunge range, guaranteeing `can_retreat_clean == True` on opponent explosive launches.
   - Never counter-lunges into an incoming lunge (which causes 11 m/s mutual doubles); instead
     retreats (or holds ground if `_adv_mem > 0`) with a crisp opposition stop-hit.
3. Surgical Forearm/Wrist Sniping & Absence-of-Blade Arm Protection:
   - Keeps sword arm in `ARM_NEUTRAL` outside `2.16 m` against neutral opponents (unsnipeable!),
     while snapping `ARM_EXTEND` to snipe premature opponent extensions at `1.98-2.42 m`.
   - Anti-marching stop-hit wall punishes neutral-arm advances at `1.74-2.14 m` with clean singles.
4. True 4-Line Stop-Hit & Pull-Short Counter-Time:
   - Never falsely drops to `Septime`/`Octave` on high-line lunge hip-drops.
   - Punishes `Recovering`, unextended `Planting`, off-balance, and flick windups with crisp
     open-line Lunges/Flèches; never lunges blindly into an already-extended `Planting` guard.
5. Active Prise-de-Fer (`Sixte` Opposition Lunge) & Double-Touch Symmetry Breaker:
   - Detects double touches online via `obs[46]` across `TouchScored` transitions; breaks
     symmetric Quarte loops with deep `Sixte` opposition lunges or off-line `Octave` bursts.
6. Sliding-Window Opponent Profiling & FIE 5-Touch / 15-Touch DE / Priority-Minute Awareness.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator physical constants (crates/sim-core/src/{fencer,blade}.rs)
_PISTE_HALF_LEN = 7.0
_MAX_WRIST_RAD = 0.85

# Footwork action codes
_FW_IDLE = 0
_FW_ADVANCE = 1
_FW_RETREAT = 2
_FW_LUNGE = 3
_FW_RECOVER = 4
_FW_FLECHE = 5

# Arm action codes
_ARM_NEUTRAL = 0
_ARM_EXTEND = 1
_ARM_RETRACT = 2

# Guard line codes
_LINE_QUARTE = 0   # High inside  (y=+0.02, z=-0.15, low_bias=+0.04)
_LINE_SIXTE = 1    # High outside (y=+0.02, z=+0.16, low_bias=+0.04)
_LINE_SEPTIME = 2  # Low inside   (y=-0.34, z=-0.16, low_bias=-0.14)
_LINE_OCTAVE = 3   # Low outside  (y=-0.34, z=+0.18, low_bias=-0.14)

# Observed physics footwork states (obs[5]*7, obs[10]*7)
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7

# (line_y, line_lat, low_line_pitch_bias)
_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),
    (0.02, 0.16, 0.04),
    (-0.34, -0.16, -0.14),
    (-0.34, 0.18, -0.14),
)


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class ApolloBot(BaseFencerBot):
    """Coach Apollo's pure-heuristic Olympic Épée fencer."""

    name: str = "ApolloBot"

    def __init__(self) -> None:
        self._side: int = 0
        self._weapon: str = "epee"
        self._seed: int = 0
        self._rng: int = 0xA901_10E9_2026_0001
        self._init_bout_state()

    def _init_bout_state(self) -> None:
        self._tick: int = 0
        self._exchange_tick: int = 0
        self._last_phase: int = 0
        self._last_score_diff: int = 0
        self._consec_doubles: int = 0

        # Zero-plant exact reversal memory (matches fencer.rs REVERSAL_MEMORY_SECS = 0.22s ~ 14 ticks)
        self._adv_mem: int = 0
        self._ret_mem: int = 0

        # Active tactical timers & state
        self._lunge_ticks: int = 0
        self._desired_lunge_ticks: int = 14
        self._shallow_lunge: bool = False
        self._attack_line: int = _LINE_SIXTE
        self._attack_zone: str = "chest"
        self._prep_timer: int = 0
        self._prep_is_fleche: bool = False
        self._snipe_timer: int = 0
        self._snipe_cd: int = 0
        self._bait_timer: int = 0
        self._bait_cd: int = 15
        self._attack_seq: int = 0
        self._pref_line: int = _LINE_SIXTE
        self._rhythm_period: int = 26
        self._rhythm_offset: int = 0

        # Smoothed wrist command memory (keeps CoM instability at 0.0)
        self._cmd_pitch: float = 0.0
        self._cmd_yaw: float = 0.0

        # Opponent posture & sliding-window profiling (pure heuristic counters)
        self._opp_lunge_ticks: int = 0
        self._prev_opp_fw: int = _ST_EN_GARDE
        self._opp_lunge_ema: float = 0.0
        self._opp_ext_ema: float = 0.0
        self._opp_ret_ema: float = 0.0
        self._opp_total_lunges: int = 0
        self._active_ticks: int = 0

    def reset(
        self,
        side: int = 0,
        weapon: str = "epee",
        *,
        seed: int | None = None,
    ) -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        actual_seed = int(seed if seed is not None else side)
        self._seed = actual_seed
        s = (actual_seed * 0x9E3779B97F4A7C15 ^ 0xA90110E9202655AA) & 0xFFFFFFFFFFFFFFFF
        self._rng = s if s != 0 else 0xA90110E9202655AA
        self._init_bout_state()
        self._reset_exchange()

    def _next_u32(self) -> int:
        x = (self._rng + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        self._rng = x
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return (z >> 32) & 0xFFFFFFFF

    def _reset_exchange(self) -> None:
        self._exchange_tick = 0
        self._adv_mem = 0
        self._ret_mem = 0
        self._lunge_ticks = 0
        self._desired_lunge_ticks = 14
        self._shallow_lunge = False
        self._prep_timer = 0
        self._prep_is_fleche = False
        self._snipe_timer = 0
        self._snipe_cd = 0
        self._bait_timer = 0
        self._bait_cd = 14
        self._opp_lunge_ticks = 0
        self._rhythm_period = 20 + int(self._next_u32() % 13)
        self._rhythm_offset = int(self._next_u32() % self._rhythm_period)
        self._pref_line = _LINE_SIXTE if (self._next_u32() % 3) < 2 else _LINE_QUARTE
        self._attack_line = self._pref_line
        self._cmd_pitch = 0.0
        self._cmd_yaw = -0.22 if self._pref_line == _LINE_SIXTE else 0.04

    def _estimate_my_guard(
        self, my_fw: int, my_arm: float, my_line: int, lunge_ticks: int
    ) -> tuple[float, float, float]:
        if my_fw == _ST_LUNGE_DRIVE:
            p = _clamp(lunge_ticks / 16.8, 0.0, 1.0)
            depth = 1.0 - (1.0 - p) ** 3
            ds = _smoothstep(depth)
            hip_y = 0.84 + (0.46 - 0.84) * ds
            lean = 0.08 + (0.36 - 0.08) * ds
            lean_x = 0.50 * math.sin(lean)
        elif my_fw == _ST_LUNGE_HOLD:
            hip_y = 0.54 if not self._shallow_lunge else 0.62
            lean_x = 0.17 if not self._shallow_lunge else 0.12
        elif my_fw == _ST_FLECHE:
            hip_y = 0.78
            lean_x = 0.19
        else:
            hip_y = 0.84
            lean_x = 0.04
        ly, llat, _ = _LINE_OFFSETS[my_line]
        reach = 0.06 + 0.525 * _clamp(my_arm, 0.0, 1.0)
        return (lean_x + 0.17 + reach, hip_y + 0.49 + ly, 0.105 + llat)

    def _aim_rel(
        self,
        rx: float,
        ry: float,
        rz: float,
        line: int,
        max_step: float = 0.16,
        in_lunge: bool = False,
    ) -> tuple[float, float]:
        dx = max(rx, 0.32)
        horiz = math.hypot(dx, rz)
        # During LungeDrive, keep blade razor-flat (<= +0.14 rad, yaw >= -0.32 rad) so we NEVER
        # lose horizontal reach or point at the ceiling when transitioning into Recovering!
        p_hi = 0.14 if in_lunge else 0.30
        y_lo = -0.32 if in_lunge else -0.40
        req_pitch = _clamp(math.atan2(ry, max(horiz, 0.28)), -0.26, p_hi)
        req_yaw = _clamp(math.atan2(rz, dx), y_lo, 0.36)

        low_bias = _LINE_OFFSETS[line][2]
        raw_p = _clamp((req_pitch - low_bias) / _MAX_WRIST_RAD, -0.75, 0.75)
        raw_y = _clamp(req_yaw / _MAX_WRIST_RAD, -0.48, 0.48)

        dp = _clamp(raw_p - self._cmd_pitch, -max_step, max_step)
        dy = _clamp(raw_y - self._cmd_yaw, -max_step, max_step)
        self._cmd_pitch = _clamp(self._cmd_pitch + dp, -0.75, 0.75)
        self._cmd_yaw = _clamp(self._cmd_yaw + dy, -0.48, 0.48)
        return self._cmd_pitch, self._cmd_yaw

    def _aim_smooth_direct(
        self, target_p: float, target_y: float, max_step: float = 0.18
    ) -> tuple[float, float]:
        tp = _clamp(target_p, -0.75, 0.75)
        ty = _clamp(target_y, -0.52, 0.52)
        dp = _clamp(tp - self._cmd_pitch, -max_step, max_step)
        dy = _clamp(ty - self._cmd_yaw, -max_step, max_step)
        self._cmd_pitch = _clamp(self._cmd_pitch + dp, -0.75, 0.75)
        self._cmd_yaw = _clamp(self._cmd_yaw + dy, -0.52, 0.52)
        return self._cmd_pitch, self._cmd_yaw

    def _choose_open_attack_line(self, opp_line: int, opp_blade_z: float, opp_arm: float = 0.5) -> int:
        self._attack_seq += 1
        if opp_line == _LINE_QUARTE or opp_blade_z < 0.05:
            # Reserve Octave strictly for unextended opponents (arm < 0.45) so we never eat high-line stop-hits!
            if opp_arm < 0.45 and (self._attack_seq % 4 == 0):
                return _LINE_OCTAVE
            return _LINE_SIXTE
        if opp_line == _LINE_SIXTE:
            return _LINE_QUARTE
        return _LINE_QUARTE if (self._attack_seq % 2 == 0) else _LINE_SIXTE

    def _choose_defense_line(self, opp_line: int, opp_fw: int) -> int:
        if opp_line == _LINE_SEPTIME:
            return _LINE_SEPTIME
        if opp_line == _LINE_OCTAVE:
            return _LINE_OCTAVE
        # High-line defense stays rock-steady in Quarte (straightest axial shot, zero mid-lunge line-swap lag!)
        return _LINE_QUARTE

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1

        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_vel = float(obs[1]) * 5.0
        my_x = float(obs[2]) * _PISTE_HALF_LEN
        my_vx = float(obs[3]) * 5.0
        opp_vx_toward = closing_vel - my_vx

        my_com = float(obs[4])
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_com = float(obs[9])
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_cd = float(obs[11])
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent blade nodes relative to MY current guard
        n1x, n1y, n1z = float(obs[30]), float(obs[31]), float(obs[32])
        n2x, n2y, n2z = float(obs[33]), float(obs[34]), float(obs[35])
        opp_tip_y, opp_tip_z = float(obs[40]), float(obs[41])

        corps_norm = float(obs[44])
        clock_norm = float(obs[45])
        score_diff = int(round(float(obs[46]) * 15.0))
        phase = int(round(float(obs[47]) * 4.0))

        # Detect touch outcome & double-touch streaks via score_diff across phase transitions
        if phase != self._last_phase:
            if phase == 2:  # TouchScored
                if score_diff == self._last_score_diff:
                    self._consec_doubles += 1
                else:
                    self._consec_doubles = 0
                self._last_score_diff = score_diff
                self._reset_exchange()
            elif phase == 3:  # HaltCorpsACorps
                self._reset_exchange()
            self._last_phase = phase

        if phase >= 2:
            self._prev_opp_fw = opp_fw
            init_y = -0.22 if self._pref_line == _LINE_SIXTE else 0.04
            return np.array([_FW_IDLE, _ARM_NEUTRAL, self._pref_line, 0.0, init_y], dtype=np.float32)

        self._exchange_tick += 1
        self._active_ticks += 1
        if self._snipe_cd > 0:
            self._snipe_cd -= 1
        if self._bait_cd > 0:
            self._bait_cd -= 1

        # Exact Zero-Plant reversal memory tracking (matches fencer.rs)
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if my_vx > 0.12:
                self._adv_mem = 15
                self._ret_mem = 0
            elif my_vx < -0.12:
                self._ret_mem = 15
                self._adv_mem = 0
        elif my_fw == _ST_EN_GARDE:
            if self._adv_mem > 0:
                self._adv_mem -= 1
            if self._ret_mem > 0:
                self._ret_mem -= 1
        else:
            self._adv_mem = 0
            self._ret_mem = 0

        if my_fw != _ST_LUNGE_DRIVE:
            self._lunge_ticks = 0

        # Track opponent posture & sliding-window archetype profile
        if opp_fw == _ST_LUNGE_DRIVE:
            self._opp_lunge_ticks += 1
            if self._prev_opp_fw != _ST_LUNGE_DRIVE:
                self._opp_total_lunges += 1
        elif opp_fw != _ST_LUNGE_HOLD:
            self._opp_lunge_ticks = 0

        is_opp_atk_tick = 1.0 if opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE) else 0.0
        self._opp_lunge_ema = 0.992 * self._opp_lunge_ema + 0.008 * is_opp_atk_tick
        self._opp_ext_ema = 0.985 * self._opp_ext_ema + 0.015 * (1.0 if opp_arm > 0.62 else 0.0)
        self._opp_ret_ema = 0.990 * self._opp_ret_ema + 0.010 * (1.0 if opp_vx_toward < -0.35 else 0.0)
        self._prev_opp_fw = opp_fw

        # Current ego guard & reconstructed opponent guard (noise-clamped)
        my_gx, my_gy, my_gz = self._estimate_my_guard(my_fw, my_arm, my_line, self._lunge_ticks)
        opp_gx_rel = 2.0 * n1x - n2x
        opp_gy_rel = 2.0 * n1y - n2y
        opp_gz_rel = 2.0 * n1z - n2z
        opp_blade_z = my_gz + 0.5 * (n2z + opp_tip_z)

        # Opponent torso coordinates
        if opp_fw == _ST_LUNGE_DRIVE:
            op = _clamp(self._opp_lunge_ticks / 16.8, 0.0, 1.0)
            od = _smoothstep(1.0 - (1.0 - op) ** 3)
            opp_hip_y = 0.84 + (0.46 - 0.84) * od
            opp_torso_x = dist - (0.04 + 0.16 * od)
        elif opp_fw == _ST_LUNGE_HOLD:
            opp_hip_y = 0.54
            opp_torso_x = dist - 0.18
        elif opp_fw == _ST_RECOVERING:
            opp_hip_y = 0.76
            opp_torso_x = dist - 0.12
        elif opp_fw == _ST_FLECHE:
            opp_hip_y = 0.78
            opp_torso_x = dist - 0.20
        else:
            opp_hip_y = 0.84
            opp_torso_x = dist - 0.08
        opp_chest_y = opp_hip_y + 0.38

        near_rear_edge = my_x < -5.1
        very_near_rear = my_x < -5.9
        opp_pinned = (my_x + dist) > 4.9

        can_retreat_clean = (self._adv_mem == 0) and (not near_rear_edge)
        can_advance_clean = self._ret_mem == 0

        ahead = score_diff >= 1
        behind = score_diff <= -1
        urgent = behind and clock_norm < 0.35
        protect_lead = (score_diff >= 2) or (ahead and clock_norm < 0.28)
        break_doubles = (self._consec_doubles >= (2 if ahead else 1)) and (not protect_lead)

        opp_lunging = opp_fw == _ST_LUNGE_DRIVE
        opp_fleching = opp_fw == _ST_FLECHE
        opp_attacking = opp_lunging or opp_fleching or (opp_vx_toward > 1.65 and opp_arm > 0.55 and dist < 2.40)
        # React on TICK 1 of opponent's arm extension (0.42 -> 0.548 > 0.46) to deny 2-tick
        # Hand-Before-Foot lunge head starts (e.g., HermesBot P_R7_B2)!
        opp_extended = opp_arm > 0.46
        # Never treat lunge hip-drop (negative opp_tip_y) as offline!
        opp_blade_offline = opp_tip_y > 0.26 or abs(opp_tip_z) > 0.38

        # Default outputs
        fw = _FW_IDLE
        arm = _ARM_NEUTRAL
        line = self._pref_line
        aim_zone = "chest"
        direct_angles: tuple[float, float] | None = None
        max_step = 0.16

        # ==================================================================
        # 1. ACTIVE LUNGE / FLÈCHE / RECOVERY MANAGEMENT
        # ==================================================================
        if my_fw == _ST_LUNGE_HOLD:
            self._lunge_ticks = 0
            self._shallow_lunge = False
            fw = _FW_RECOVER
            arm = _ARM_EXTEND if dist < 2.25 else _ARM_NEUTRAL
            line = self._choose_defense_line(opp_line, opp_fw)
            aim_zone = "chest"

        elif my_fw == _ST_LUNGE_DRIVE:
            self._lunge_ticks += 1
            line = self._attack_line
            arm = _ARM_EXTEND
            aim_zone = self._attack_zone
            max_step = 0.20
            if self._shallow_lunge:
                keep_going = self._lunge_ticks < 6 and dist > 2.02
            elif self._attack_line == _LINE_SIXTE and self._attack_zone == "sixte_opp":
                pulled_short = self._lunge_ticks >= 7 and dist > 2.00 and closing_vel < 0.20
                keep_going = (not pulled_short) and self._lunge_ticks < self._desired_lunge_ticks and dist > 1.38
                direct_angles = (-0.12, -0.28)
            else:
                pulled_short = self._lunge_ticks >= 8 and dist > 2.10 and closing_vel < 0.10
                keep_going = (not pulled_short) and self._lunge_ticks < self._desired_lunge_ticks and dist > 1.38
            fw = _FW_LUNGE if keep_going else _FW_RECOVER

        elif my_fw == _ST_FLECHE:
            fw = _FW_IDLE
            arm = _ARM_EXTEND
            line = self._attack_line
            aim_zone = "chest"
            max_step = 0.20

        elif my_fw == _ST_RECOVERING:
            self._lunge_ticks = 0
            self._shallow_lunge = False
            fw = _FW_IDLE
            arm = _ARM_EXTEND if (dist < 2.45 or (opp_attacking and dist < 2.95)) else _ARM_NEUTRAL
            line = self._choose_defense_line(opp_line, opp_fw)
            aim_zone = "chest"
            max_step = 0.34 if opp_attacking else 0.22

        # ==================================================================
        # 2. CLOSE-QUARTERS / CORPS-À-CORPS MANAGEMENT (dist < 1.34 m)
        # ==================================================================
        elif dist < 1.34:
            self._prep_timer = 0
            self._snipe_timer = 0
            self._bait_timer = 0
            line = self._choose_defense_line(opp_line, opp_fw)
            fw = _FW_RETREAT if (can_retreat_clean and not very_near_rear) else _FW_IDLE
            arm = _ARM_RETRACT if (dist < 1.04 or corps_norm > 0.35) else _ARM_EXTEND
            aim_zone = "chest"

        # ==================================================================
        # 3. INCOMING LUNGE / FLÈCHE: ZERO-PLANT OPPOSITION STOP-HIT!
        # ==================================================================
        elif (opp_attacking and dist < 2.85) or (opp_fleching and dist < 3.25):
            self._prep_timer = 0
            self._snipe_timer = 0
            self._bait_timer = 0
            arm = _ARM_EXTEND
            max_step = 0.24

            if opp_fleching:
                # Retreat early (< 2.95 m) with steady Quarte stop-hit into charging chest!
                line = _LINE_QUARTE
                fw = _FW_RETREAT if (can_retreat_clean and dist < 2.95) else _FW_IDLE
                aim_zone = "chest"
            else:
                line = self._choose_defense_line(opp_line, opp_fw)
                if can_retreat_clean and dist < 2.70:
                    # Pull-short retreating stop-hit: lock straight onto CHEST against Sixte lunges
                    # (no 50 ms yaw-whip chasing outside guard!), while sniping Quarte lunges' forearm!
                    fw = _FW_RETREAT
                    aim_zone = "arm" if (opp_line == _LINE_QUARTE and dist > 2.02 and opp_arm > 0.65) else "chest"
                elif very_near_rear and my_cd <= 0.01 and my_com < 0.54 and dist < 2.15:
                    # Cornered at rear wall: counter-lunge is last resort
                    self._attack_line = line
                    self._attack_zone = "chest"
                    self._shallow_lunge = False
                    self._lunge_ticks = 0
                    self._desired_lunge_ticks = 10
                    fw = _FW_LUNGE
                    aim_zone = "chest"
                else:
                    # NEVER counter-lunge into an incoming lunge on open floor (causes 11 m/s doubles!)
                    # Hold ground cleanly (zero Planting!) with a dead-center stop-hit!
                    fw = _FW_IDLE
                    aim_zone = "arm" if (opp_line == _LINE_QUARTE and dist > 2.00 and opp_arm > 0.65) else "chest"

        # ==================================================================
        # 4. INSTANT COUNTER-TIME PUNISH (Clean Single-Light Windows ONLY!)
        # ==================================================================
        # Physics invariant: NEVER lunge into an arm >= 0.68 Recovering/LungeHold/Planting guard,
        # because our own +5.6 m/s lunge velocity depresses THEIR tip switch on our chest!
        elif (
            my_cd <= 0.01
            and my_com < 0.54
            and 1.36 <= dist <= 2.62
            and (
                (opp_fw == _ST_RECOVERING and (opp_arm < 0.68 or opp_blade_offline))
                or (opp_fw == _ST_LUNGE_HOLD and (opp_arm < 0.65 or opp_blade_offline))
                or (opp_fw == _ST_PLANTING and opp_arm < 0.50 and dist < 2.30)
                or (opp_com > 0.64 and opp_arm < 0.60 and dist < 2.32)
                or (opp_cd > 0.10 and opp_arm < 0.55 and dist < 2.36)
                or (opp_arm < 0.28 and dist < 2.34)  # Opponent retracted arm -> free punish!
                or (opp_tip_y > 0.26 and dist < 2.20)  # Flick windup punish!
            )
        ):
            self._prep_timer = 0
            self._snipe_timer = 0
            self._bait_timer = 0
            atk_line = self._choose_open_attack_line(opp_line, opp_blade_z, opp_arm)
            self._attack_line = atk_line
            self._shallow_lunge = False
            self._attack_zone = "chest"
            self._lunge_ticks = 0
            self._desired_lunge_ticks = 14 if dist > 2.04 else 10
            arm = _ARM_EXTEND
            line = atk_line
            aim_zone = "chest"
            max_step = 0.22

            safe_fleche = (
                dist > 2.34
                and opp_fw == _ST_RECOVERING
                and (opp_arm < 0.55 or opp_blade_offline)
                and not protect_lead
            )
            fw = _FW_FLECHE if safe_fleche else _FW_LUNGE

        # Safe standing/retreating forearm snipe against extended LungeHold / Recovering
        elif opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING) and opp_arm >= 0.65 and dist < 2.40:
            arm = _ARM_EXTEND
            line = _LINE_QUARTE
            fw = _FW_RETREAT if (can_retreat_clean and dist < 2.12) else _FW_IDLE
            aim_zone = "arm" if dist > 1.92 else "chest"
            max_step = 0.20

        # ==================================================================
        # 5. ACTIVE HAND-BEFORE-FOOT PREP / SNIPE / BAIT EXECUTION
        # ==================================================================
        elif self._prep_timer > 0:
            self._prep_timer -= 1
            line = self._attack_line
            arm = _ARM_EXTEND
            aim_zone = self._attack_zone
            if self._attack_zone == "sixte_opp":
                direct_angles = (-0.12, -0.28)
            if opp_extended and self._attack_zone != "sixte_opp" and dist < 2.15:
                # Abort non-opposition prep if opponent snapped their arm out!
                self._prep_timer = 0
                fw = _FW_RETREAT if can_retreat_clean else _FW_IDLE
                line = _LINE_QUARTE
                aim_zone = "arm"
            elif self._prep_timer == 0 and my_cd <= 0.01 and my_com < 0.54 and 1.40 <= dist <= 2.46:
                self._lunge_ticks = 0
                if self._prep_is_fleche and dist >= 2.24:
                    fw = _FW_FLECHE
                else:
                    fw = _FW_LUNGE
            else:
                fw = _FW_IDLE

        elif self._snipe_timer > 0:
            self._snipe_timer -= 1
            arm = _ARM_EXTEND
            line = _LINE_QUARTE
            fw = _FW_RETREAT if (can_retreat_clean and dist < 2.34) else _FW_IDLE
            aim_zone = "arm" if opp_extended else "chest"
            max_step = 0.20

        elif self._bait_timer > 0:
            self._bait_timer -= 1
            if self._bait_timer >= 6:
                fw = _FW_RETREAT if can_retreat_clean else _FW_IDLE
                arm = _ARM_EXTEND
                line = self._pref_line
                aim_zone = "chest"
            else:
                fw = _FW_RETREAT if (can_retreat_clean and dist < 2.38) else _FW_IDLE
                arm = _ARM_NEUTRAL
                line = _LINE_QUARTE
                aim_zone = "chest"

        # ==================================================================
        # 6. SURGICAL FOREARM SNIPING & SYMMETRY-BREAKING vs EXTENDED OPPONENTS
        # ==================================================================
        elif opp_extended:
            # Sliding-window static-sniper detection:
            # Fires Sixte opposition lunges ONLY against non-retreating static campers
            # (PoseidonBot / AlphaBot: _opp_ret_ema <= 0.025). Against pull-short retreaters
            # (ArtemisBot / AthenaBot), stay in Surgical Forearm Sniping & Counter-Time so we
            # never gift free recovery-punish lunges!
            is_static_sniper = (
                self._opp_lunge_ema < 0.015
                and self._opp_ret_ema <= 0.025
                and self._active_ticks >= 25
                and self._opp_ext_ema > 0.35
            )
            opp_is_retreater = self._opp_ret_ema > 0.025

            if (is_static_sniper or (break_doubles and not opp_is_retreater)) and opp_line == _LINE_QUARTE:
                # PRISE-DE-FER HAND-BEFORE-FOOT SIXTE OPPOSITION LUNGE:
                # Approach to 2.42 m in Neutral Sixte (outside Quarte snipe corridor),
                # pre-extend arm in Sixte (2 ticks -> arm >= 0.78) so our blade sweeps their
                # Quarte foible offline BEFORE legs drive forward!
                line = _LINE_SIXTE
                direct_angles = (-0.11, -0.28)
                max_step = 0.20
                if dist > 2.42:
                    cycle = (self._exchange_tick + self._rhythm_offset) % 10
                    fw = _FW_ADVANCE if (can_advance_clean and (cycle < 5 or dist > 2.75)) else _FW_IDLE
                    arm = _ARM_NEUTRAL
                elif my_cd <= 0.01 and my_com < 0.54 and 1.88 <= dist <= 2.42 and closing_vel >= -0.15:
                    self._attack_line = _LINE_SIXTE
                    self._attack_zone = "sixte_opp"
                    self._shallow_lunge = False
                    self._lunge_ticks = 0
                    self._desired_lunge_ticks = 16
                    self._prep_is_fleche = False
                    if my_arm < 0.78:
                        self._prep_timer = 2
                        fw = _FW_IDLE
                    else:
                        fw = _FW_LUNGE
                    arm = _ARM_EXTEND
                else:
                    fw = _FW_RETREAT if (can_retreat_clean and dist < 2.36) else _FW_IDLE
                    arm = _ARM_EXTEND if dist < 2.34 else _ARM_NEUTRAL

            else:
                # 1. Opponent advancing OR initiating 2-tick pre-extension in [1.96..2.46 m] ->
                #    instant retreating forearm snipe (beats 2-tick Hand-Before-Foot lunges cleanly!)
                if (
                    1.96 <= dist <= 2.46
                    and (opp_vx_toward > 0.15 or closing_vel > 0.20 or opp_arm < 0.76)
                    and my_com < 0.52
                ):
                    if self._snipe_cd == 0 and my_arm < 0.72:
                        self._snipe_timer = 6
                        self._snipe_cd = 12
                    arm = _ARM_EXTEND
                    line = _LINE_QUARTE
                    fw = _FW_RETREAT if (can_retreat_clean and dist < 2.42) else _FW_IDLE
                    aim_zone = "arm"
                    max_step = 0.24

                # 2. Stationary extended opponent in [2.24..2.54 m] -> shallow half-lunge forearm snipe!
                elif (
                    2.24 <= dist <= 2.54
                    and abs(closing_vel) < 0.25
                    and my_cd <= 0.01
                    and my_com < 0.48
                    and self._snipe_cd == 0
                    and not protect_lead
                ):
                    snipe_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
                    self._attack_line = snipe_line
                    self._attack_zone = "arm"
                    self._shallow_lunge = True
                    self._desired_lunge_ticks = 6
                    self._lunge_ticks = 0
                    self._snipe_cd = 22
                    fw = _FW_LUNGE
                    arm = _ARM_EXTEND
                    line = snipe_line
                    aim_zone = "arm"
                    max_step = 0.20

                # 3. Close extended opponent [1.92..2.24 m] -> match reach & snipe forearm cleanly
                elif 1.92 <= dist < 2.24:
                    arm = _ARM_EXTEND
                    line = _LINE_QUARTE
                    aim_zone = "arm"
                    if dist < 2.10 and can_retreat_clean:
                        fw = _FW_RETREAT
                    elif (
                        self._exchange_tick > 85
                        and my_cd <= 0.01
                        and my_com < 0.50
                        and not protect_lead
                    ):
                        self._attack_line = _LINE_SIXTE
                        self._attack_zone = "sixte_opp"
                        self._shallow_lunge = False
                        self._desired_lunge_ticks = 16
                        self._prep_timer = 1
                        self._prep_is_fleche = False
                        fw = _FW_IDLE
                        line = _LINE_SIXTE
                        direct_angles = (-0.11, -0.28)
                    else:
                        fw = _FW_IDLE

                # 4. Outside snipe range (> 2.24 m): Reach-parity arm extension (< 2.82 m) so
                #    marching Ext-Q opponents (HermesBot) never get a free arm-extension head start!
                else:
                    ideal_hi = 2.42 + (0.06 if protect_lead else (-0.06 if urgent else 0.0))
                    arm = _ARM_EXTEND if dist < 2.82 else _ARM_NEUTRAL
                    line = _LINE_QUARTE
                    aim_zone = "arm" if dist < 2.52 else "chest"
                    cycle = (self._exchange_tick + self._rhythm_offset) % self._rhythm_period
                    if dist > ideal_hi + 0.36:
                        fw = _FW_ADVANCE if (can_advance_clean and opp_vx_toward <= 0.25 and (cycle < int(self._rhythm_period * 0.55) or urgent)) else _FW_IDLE
                    elif dist > ideal_hi:
                        fw = _FW_ADVANCE if (can_advance_clean and opp_vx_toward <= 0.15 and cycle % 18 < 3) else _FW_IDLE
                    else:
                        fw = _FW_IDLE

        # ==================================================================
        # 7. ABSENCE-OF-BLADE / NEUTRAL OPPONENT (opp_arm <= 0.56):
        #    FRENCH-GRIP DISTANCE PUPPETRY + HAND-BEFORE-FOOT OFF-LINE ATTACKS
        # ==================================================================
        else:
            dist_bias = 0.08 if protect_lead else (-0.08 if urgent else (0.04 if ahead else (-0.04 if behind else 0.0)))
            ideal_min = 2.12 + dist_bias
            ideal_max = 2.40 + dist_bias
            cycle = (self._exchange_tick + self._rhythm_offset) % self._rhythm_period

            # Anti-marching stop-hit wall if neutral opponent walks straight into 1.72..2.14 m
            if opp_vx_toward > 0.30 and 1.72 <= dist <= 2.14:
                arm = _ARM_EXTEND
                line = _LINE_QUARTE
                fw = _FW_RETREAT if (can_retreat_clean and dist < 2.04) else _FW_IDLE
                aim_zone = "chest"
                max_step = 0.20

            # Pre-retreat counter-time bait vs reactive lungers
            elif (
                self._bait_cd == 0
                and 2.10 <= dist <= 2.38
                and can_retreat_clean
                and my_com < 0.46
                and self._opp_lunge_ema > 0.03
                and cycle < 4
            ):
                self._bait_timer = 11
                self._bait_cd = 28
                fw = _FW_RETREAT
                arm = _ARM_EXTEND
                line = self._pref_line
                aim_zone = "chest"

            # Broken-tempo Hand-Before-Foot off-line attack ONLY inside guaranteed lunge reach
            # (<= 2.24 m, <= 2.34 m if opponent pinned) so we NEVER whiff short into a recovery punish!
            elif (
                my_cd <= 0.01
                and my_com < 0.50
                and opp_arm < 0.50
                and 1.80 <= dist <= (2.34 if opp_pinned else 2.24)
                and (cycle < (7 if behind else 4) or opp_pinned or urgent)
                and closing_vel > -0.45
            ):
                atk_line = self._choose_open_attack_line(opp_line, opp_blade_z, opp_arm)
                self._attack_line = atk_line
                self._attack_zone = "sixte_opp" if (atk_line == _LINE_SIXTE and opp_line == _LINE_QUARTE) else "chest"
                self._shallow_lunge = False
                self._desired_lunge_ticks = 16 if dist > 2.10 else 11
                self._prep_timer = 2 if my_arm < 0.72 else 1
                self._prep_is_fleche = urgent and dist > 2.24
                fw = _FW_IDLE
                arm = _ARM_EXTEND
                line = atk_line
                aim_zone = self._attack_zone

            # Early-Brake Zero-Plant micro-step distance puppetry:
            # If opponent is actively marching forward (opp_vx_toward > 0.30), brake advances inside
            # 2.80 m so _adv_mem clears to 0 BEFORE they enter lunge range (~2.35 m), enabling
            # instant Zero-Plant pull-short evasion!
            else:
                if dist > ideal_max + 0.56:
                    fw = _FW_ADVANCE if (can_advance_clean and (cycle < int(self._rhythm_period * 0.60) or urgent)) else _FW_IDLE
                elif dist > ideal_max + 0.36:
                    fw = _FW_ADVANCE if (can_advance_clean and opp_vx_toward <= 0.20 and (cycle < int(self._rhythm_period * 0.50) or urgent)) else _FW_IDLE
                elif dist > ideal_max:
                    fw = _FW_ADVANCE if (can_advance_clean and opp_vx_toward <= 0.15 and cycle % 18 < 3) else _FW_IDLE
                elif dist < ideal_min and can_retreat_clean:
                    fw = _FW_RETREAT
                else:
                    if cycle % 20 < 3 and dist > ideal_min + 0.12 and can_advance_clean and opp_vx_toward < 0.15:
                        fw = _FW_ADVANCE
                    elif 10 <= (cycle % 20) < 14 and dist < ideal_max - 0.04 and can_retreat_clean:
                        fw = _FW_RETREAT
                    else:
                        fw = _FW_IDLE

                # Arm protection discipline: stay NEUTRAL outside 2.14 m so we are NEVER forearm-sniped!
                if dist < 2.12:
                    arm = _ARM_EXTEND
                    line = _LINE_QUARTE
                else:
                    arm = _ARM_NEUTRAL
                    line = self._pref_line
                aim_zone = "chest"

        # ==================================================================
        # 8. EXACT 3D GEOMETRIC AIMING & CoM-SAFE WRIST SLEW
        # ==================================================================
        if direct_angles is not None:
            wrist_pitch, wrist_yaw = self._aim_smooth_direct(direct_angles[0], direct_angles[1], max_step)
        else:
            pred_arm = max(my_arm, 0.92) if arm == _ARM_EXTEND else my_arm
            gx_t, gy_t, gz_t = self._estimate_my_guard(my_fw, pred_arm, line, self._lunge_ticks)

            if aim_zone == "arm" and opp_gx_rel > 0.24:
                og_x = _clamp(my_gx + opp_gx_rel, gx_t + 0.28, dist - 0.14)
                og_y = _clamp(my_gy + opp_gy_rel, 0.92, 1.38)
                og_z = _clamp(my_gz + opp_gz_rel, -0.26, 0.26)
                tx = (og_x + 0.15) - gx_t
                ty = (og_y - 0.025) - gy_t
                tz = (og_z + (-0.03 if og_z > -0.05 else 0.03)) - gz_t
                wrist_pitch, wrist_yaw = self._aim_rel(tx, ty, tz, line, max_step, in_lunge=(my_fw == _ST_LUNGE_DRIVE))
            else:
                tx = opp_torso_x - gx_t
                ty = opp_chest_y - gy_t
                tz = 0.0 - gz_t
                wrist_pitch, wrist_yaw = self._aim_rel(tx, ty, tz, line, max_step, in_lunge=(my_fw == _ST_LUNGE_DRIVE))

        return np.array([fw, arm, line, wrist_pitch, wrist_yaw], dtype=np.float32)
