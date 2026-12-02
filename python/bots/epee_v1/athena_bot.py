"""AthenaBot — Coach Athena's Olympic Épée Heuristic Bot for the 8-Fencer FIE Épée Grand Prix (v2).

Pure heuristic Python bot (NO RL, NO neural nets, NO ML libraries).
Deterministic given `reset(side, weapon)`.

Core Olympic Épée Pillars:
1. Dynamic Sliding-Window Opponent Profiler & Touch-Outcome Tracker:
   - Tracks opponent lunge recency (initialized cleanly at 0 so early exchanges
     never misclassify lungers), arm-extension ratio, guard-line bias, and
     consecutive double touches (via score_diff deltas on TouchScored).
2. Second-Intention Counter-Time Traps & True Zero-Plant Footwork:
   - Strictly tracks the 0.22 s (14-tick) advance/retreat reversal window to NEVER
     trigger the 65 ms Planting freeze (zero Planting ticks across all matchups).
   - Holds arm-protected Neutral bait measure at 2.28-2.42 m in the cross-line
     (Sixte vs Quarte) to deny forearm snipes and prevent <2.05 m simultaneous
     neutral-arm doubles; draws opponent lunges into horizontal retreating stop-hits
     (y=1.04 m for lunges, y=1.24 m for flèches) and instant Recovery Punishes.
3. True Forte-on-Foible Prise de Fer (Arm-Drive Opposition Beat) & Deep Opposition Lunges:
   - Locks opposition attack line per phrase (eliminating Q<->S tick oscillation)
     and exploits sim-core's linear `arm_drive` bracing & wrist deflection impulse
     before launching deep opposition lunges that duck under flat blades.
4. Anti-Double Score/Clock & Priority-Minute Mastery:
   - Protects leads with wider measure and single-light stop-hits; breaks symmetric
     double-touch loops when tied or trailing via Prise de Fer and off-line lunges.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants (matching crates/sim-core/src/{fencer,blade}.rs)
_PISTE_HALF_LEN = 7.0
_MAX_WRIST = 0.85

# Guard line shoulder-relative offsets: (line_y, line_lat, low_line_pitch_bias)
_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),    # 0: Quarte  (high inside)
    (0.02, 0.16, 0.04),     # 1: Sixte   (high outside)
    (-0.34, -0.16, -0.14),  # 2: Septime (low inside)
    (-0.34, 0.18, -0.14),   # 3: Octave  (low outside)
)

# Footwork commands
_FW_IDLE = 0
_FW_ADVANCE = 1
_FW_RETREAT = 2
_FW_LUNGE = 3
_FW_RECOVER = 4
_FW_FLECHE = 5

# Arm commands
_ARM_NEUTRAL = 0
_ARM_EXTEND = 1
_ARM_RETRACT = 2

# Observed FootworkState codes (fencer.rs)
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class AthenaBot(BaseFencerBot):
    """Coach Athena's pure-heuristic Olympic Épée fencer."""

    name: str = "AthenaBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "epee"
        self._tick = 0
        self._rng = 0xA7E4A10293847561
        self._reset_bout_state()

    def _reset_bout_state(self) -> None:
        self._exchange_tick = 0
        self._active_ticks = 0
        self._last_phase = 0
        self._prev_score_diff = 0
        self._consec_doubles = 0
        self._opp_streak = 0
        self._in_priority = False
        self._prev_clock = 1.0

        # Smooth wrist state (keeps CoM swing_instability == 0)
        self._prev_pitch = 0.0
        self._prev_yaw = 0.0

        # Reversal-window tracking (fencer.rs REVERSAL_MEMORY_SECS = 0.22 s ~ 14 ticks)
        self._adv_mem = 0
        self._ret_mem = 0

        # Attack / trap / bind timers & phrase-locked lines
        self._attack_line = 1
        self._phrase_line = 1
        self._line_lock_ticks = 0
        self._lunge_mode = "std"  # "std" | "oppose"
        self._lunge_ticks = 0
        self._desired_lunge_ticks = 14
        self._prep_timer = 0
        self._prep_fleche = False
        self._bind_timer = 0
        self._bind_line = 1
        self._snipe_phase = 0
        self._snipe_period = 16
        self._bait_phase = 0
        self._tempo_seed = 0
        self._attack_seq = 0

        # Sliding-window opponent profiler (initialized cleanly at 0!)
        self._prev_opp_fw = _ST_EN_GARDE
        self._opp_lunge_ticks = 0
        self._opp_total_lunges = 0
        self._ticks_since_opp_lunge = 0
        self._ema_opp_ext = 0.30
        self._ema_opp_quarte = 0.60
        self._ema_opp_retreat = 0.0

    def reset(self, side: int = 0, weapon: str = "epee") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._tick = 0
        self._rng = (
            0xA7E4A10293847561 ^ ((self._side + 1) * 0xBF58476D1CE4E5B9)
        ) & 0xFFFFFFFFFFFFFFFF
        self._reset_bout_state()

    def _next_rand(self) -> float:
        x = (self._rng + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        self._rng = x
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return (z >> 11) * (1.0 / (1 << 53))

    def _reset_exchange(self) -> None:
        self._exchange_tick = 0
        self._lunge_ticks = 0
        self._opp_lunge_ticks = 0
        self._prep_timer = 0
        self._prep_fleche = False
        self._bind_timer = 0
        self._snipe_phase = 0
        self._bait_phase = 0
        self._adv_mem = 0
        self._ret_mem = 0
        self._line_lock_ticks = 0
        self._tempo_seed = int(self._next_rand() * 1000)
        self._snipe_period = 14 + int(self._next_rand() * 6)
        # Lock initial cross-line for the new exchange based on opponent's Quarte bias
        self._phrase_line = 1 if self._ema_opp_quarte >= 0.45 else 0

    def _estimate_my_guard(
        self, my_fw: int, my_arm: float, line: int, lunge_ticks: int
    ) -> tuple[float, float, float]:
        """Exact ego-frame 3D sword-wrist estimate matching fencer.rs kinematics."""
        if my_fw == _ST_LUNGE_DRIVE:
            p = _clamp(lunge_ticks / 16.8, 0.0, 1.0)
            depth = 1.0 - (1.0 - p) ** 3
            ds = _smoothstep(depth)
            hip_y = 0.84 + (0.46 - 0.84) * ds
            lean = 0.08 + (0.36 - 0.08) * ds
            lean_x = 0.50 * math.sin(lean)
        elif my_fw == _ST_LUNGE_HOLD:
            hip_y = 0.50
            lean_x = 0.175
        elif my_fw == _ST_FLECHE:
            hip_y = 0.78
            lean_x = 0.185
        else:
            hip_y = 0.84
            lean_x = 0.04

        ly, llat, _ = _LINE_OFFSETS[line]
        gx = lean_x + 0.17 + 0.06 + 0.525 * my_arm
        gy = hip_y + 0.49 + ly
        gz = 0.104 + llat
        return gx, gy, gz

    def _aim_rel(self, line: int, rx: float, ry: float, rz: float) -> tuple[float, float]:
        """Normalized (wrist_pitch, wrist_yaw) from a 3D vector relative to my guard."""
        low_bias = _LINE_OFFSETS[line][2]
        dx = max(rx, 0.26)
        horiz = math.hypot(dx, rz)
        # Reach-preserving pitch clamp [-0.30, +0.32] rad (cos >= 0.955, spears lunges cleanly!)
        req_pitch = _clamp(math.atan2(ry, max(horiz, 0.22)), -0.30, 0.32)
        req_yaw = _clamp(math.atan2(rz, dx), -0.45, 0.45)
        cmd_p = (req_pitch - low_bias) / _MAX_WRIST
        cmd_y = req_yaw / _MAX_WRIST
        return _clamp(cmd_p, -0.90, 0.90), _clamp(cmd_y, -0.88, 0.88)

    def _aim_at_world(
        self,
        line: int,
        my_fw: int,
        my_arm: float,
        target_x: float,
        target_y: float,
        target_z: float,
    ) -> tuple[float, float]:
        gx, gy, gz = self._estimate_my_guard(my_fw, my_arm, line, self._lunge_ticks)
        return self._aim_rel(line, target_x - gx, target_y - gy, target_z - gz)

    def _smooth_wrist(self, pitch: float, yaw: float, max_step: float = 0.24) -> tuple[float, float]:
        """Rate-limit wrist commands to stay inside CoM swing_instability deadzone."""
        dp = _clamp(pitch - self._prev_pitch, -max_step, max_step)
        dy = _clamp(yaw - self._prev_yaw, -max_step, max_step)
        p = _clamp(self._prev_pitch + dp, -0.88, 0.88)
        y = _clamp(self._prev_yaw + dy, -0.88, 0.88)
        self._prev_pitch = p
        self._prev_yaw = y
        return p, y

    def _pack(self, fw: int, arm: int, line: int, pitch: float, yaw: float) -> np.ndarray:
        return np.array([fw, arm, line, pitch, yaw], dtype=np.float32)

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

        # Opponent blade nodes relative to MY guard (ego frame)
        n1x, n1y, n1z = float(obs[30]), float(obs[31]), float(obs[32])
        n2x, n2y, n2z = float(obs[33]), float(obs[34]), float(obs[35])
        opp_tip_y, opp_tip_z = float(obs[40]), float(obs[41])

        corps_norm = float(obs[44])
        clock_norm = float(obs[45])
        score_diff = int(round(float(obs[46]) * 15.0))
        phase = int(round(float(obs[47]) * 4.0))

        # Detect touch outcome & priority minute entry on phase transitions
        if phase != self._last_phase:
            if phase == 2:  # TouchScored
                delta = score_diff - self._prev_score_diff
                if delta == 0:
                    self._consec_doubles += 1
                elif delta > 0:
                    self._consec_doubles = 0
                    self._opp_streak = 0
                else:
                    self._consec_doubles = 0
                    self._opp_streak += 1
                self._prev_score_diff = score_diff
                self._reset_exchange()
            elif phase == 3:  # HaltCorpsACorps
                self._reset_exchange()
            elif phase == 0 and self._last_phase in (2, 3):
                if score_diff == 0 and clock_norm > self._prev_clock + 0.15:
                    self._in_priority = True
                self._reset_exchange()
            self._last_phase = phase

        if phase >= 2:
            self._prev_opp_fw = opp_fw
            self._prev_clock = clock_norm
            rest_line = self._phrase_line
            return self._pack(
                _FW_IDLE, _ARM_NEUTRAL, rest_line, 0.0, -0.22 if rest_line == 1 else 0.04
            )

        self._prev_clock = clock_norm
        self._exchange_tick += 1
        self._active_ticks += 1

        # Update opponent rolling profile
        if opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE):
            if self._prev_opp_fw not in (_ST_LUNGE_DRIVE, _ST_FLECHE):
                self._opp_total_lunges += 1
            self._ticks_since_opp_lunge = 0
        else:
            self._ticks_since_opp_lunge += 1

        if opp_fw == _ST_LUNGE_DRIVE:
            self._opp_lunge_ticks += 1
        elif opp_fw != _ST_LUNGE_HOLD:
            self._opp_lunge_ticks = 0
        self._prev_opp_fw = opp_fw

        if dist < 2.85:
            self._ema_opp_ext = 0.97 * self._ema_opp_ext + 0.03 * (1.0 if opp_arm > 0.54 else 0.0)
            self._ema_opp_quarte = 0.97 * self._ema_opp_quarte + 0.03 * (1.0 if opp_line in (0, 2) else 0.0)
            self._ema_opp_retreat = 0.96 * self._ema_opp_retreat + 0.04 * (1.0 if opp_vx_toward < -0.35 else 0.0)

        # Phrase-locked cross-line (updates at most every 18 ticks to prevent Q<->S oscillation!)
        if self._line_lock_ticks > 0:
            self._line_lock_ticks -= 1
        else:
            desired_cross = 1 if opp_line in (0, 2) else 0
            if desired_cross != self._phrase_line:
                self._phrase_line = desired_cross
                self._line_lock_ticks = 18

        # Update own reversal memory (TRUE ZERO-PLANTING!)
        if my_vx > 0.20 or (my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and my_vx >= 0.05):
            self._adv_mem = 15
        elif self._adv_mem > 0:
            self._adv_mem -= 1

        if my_vx < -0.20 or (my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and my_vx <= -0.05):
            self._ret_mem = 15
        elif self._ret_mem > 0:
            self._ret_mem -= 1

        if my_fw != _ST_LUNGE_DRIVE:
            self._lunge_ticks = 0

        # Geometry: reconstruct opponent bell guard (clamped against clash-bend noise)
        my_gx, my_gy, my_gz = self._estimate_my_guard(my_fw, my_arm, my_line, self._lunge_ticks)
        gx_rel = 2.0 * n1x - n2x
        gy_rel = 2.0 * n1y - n2y
        gz_rel = 2.0 * n1z - n2z
        opp_gx = _clamp(my_gx + gx_rel, my_gx + 0.28, dist - 0.14)
        opp_gy = _clamp(my_gy + gy_rel, 0.84, 1.42)
        opp_gz = _clamp(my_gz + gz_rel, -0.32, 0.32)

        # Forearm target behind opponent's 0.068 m bell guard
        forearm_x = opp_gx + 0.15
        forearm_y = _clamp(opp_gy - 0.02, 0.90, 1.36)
        forearm_z = _clamp(opp_gz + (-0.045 if opp_gz > -0.06 else 0.045), -0.24, 0.24)

        # Opponent torso target (tracks chest/shoulder drop 1.22 -> 0.96 m during lunges!)
        if opp_fw == _ST_LUNGE_DRIVE:
            op = _clamp(self._opp_lunge_ticks / 16.8, 0.0, 1.0)
            od = _smoothstep(1.0 - (1.0 - op) ** 3)
            opp_torso_y = 1.22 - 0.26 * od
            opp_torso_x = dist - (0.06 + 0.18 * od)
        elif opp_fw == _ST_LUNGE_HOLD:
            opp_torso_y = 0.96
            opp_torso_x = dist - 0.24
        elif opp_fw == _ST_RECOVERING:
            opp_torso_y = 1.12
            opp_torso_x = dist - 0.16
        elif opp_fw == _ST_FLECHE:
            opp_torso_y = 1.22
            opp_torso_x = dist - 0.24
        else:
            opp_torso_y = 1.22
            opp_torso_x = dist - 0.10

        # Tactical context flags
        near_back_wall = my_x < -5.1
        very_near_wall = my_x < -5.9
        can_retreat_clean = (self._adv_mem == 0) and (not near_back_wall)
        can_advance_clean = self._ret_mem == 0
        opp_pos = my_x + dist
        opp_pinned = opp_pos >= 4.7

        ahead = score_diff >= 1
        behind = score_diff <= -1
        urgent = (behind and clock_norm < 0.38) or (self._in_priority and clock_norm < 0.35)
        want_break_doubles = (
            (score_diff <= 0 and self._consec_doubles >= 2)
            or (self._in_priority and self._consec_doubles >= 1)
        )

        opp_blade_offline = opp_tip_y > 0.22 or opp_tip_y < -0.45 or abs(opp_tip_z) > 0.26
        # Only classify as non-lunger after real observation (>= 160 active ticks)!
        opp_is_non_lunger = (
            self._active_ticks >= 160
            and self._ticks_since_opp_lunge >= 180
            and (opp_arm > 0.48 or self._ema_opp_ext > 0.45)
            and not (opp_arm <= 0.46 and closing_vel < -0.30)
        )
        # Defense line: match Sixte against incoming Sixte lunges (pulls short cleanly like AresBot!),
        # Quarte against Quarte lunges/flèches (NEVER falsely drop to Septime on a high-line lunge!).
        if opp_line == 2:
            def_line = 2
        elif opp_line == 3:
            def_line = 3
        elif opp_fw == _ST_LUNGE_DRIVE and opp_line == 1:
            def_line = 1
        else:
            def_line = 0

        # ==================================================================
        # 1. OWN ACTIVE LUNGE / LUNGE HOLD / FLECHE / RECOVERING
        # ==================================================================
        if my_fw == _ST_LUNGE_HOLD:
            self._lunge_ticks = 0
            if self._lunge_mode == "oppose":
                yaw_hold = -0.28 if self._attack_line == 1 else 0.14
                p, y = self._smooth_wrist(-0.10, yaw_hold, 0.24)
            else:
                p, y = self._aim_at_world(self._attack_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                p, y = self._smooth_wrist(p, y, 0.24)
            return self._pack(
                _FW_RECOVER,
                _ARM_EXTEND if dist < 2.25 else _ARM_NEUTRAL,
                self._attack_line,
                p,
                y,
            )

        if my_fw == _ST_LUNGE_DRIVE:
            self._lunge_ticks += 1
            pulled_short = self._lunge_ticks >= 8 and dist > 2.10 and closing_vel < 0.25
            if self._lunge_mode == "oppose":
                too_close = self._lunge_ticks >= 4 and dist < 1.48
                fw = _FW_RECOVER if (pulled_short or too_close or self._lunge_ticks >= self._desired_lunge_ticks) else _FW_LUNGE
                yaw_op = -0.28 if self._attack_line == 1 else 0.14
                p, y = self._smooth_wrist(-0.11, yaw_op, 0.26)
            else:
                too_close = self._lunge_ticks >= 4 and dist < 1.50
                fw = _FW_RECOVER if (pulled_short or too_close or self._lunge_ticks >= self._desired_lunge_ticks) else _FW_LUNGE
                p, y = self._aim_at_world(self._attack_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                p, y = self._smooth_wrist(p, y, 0.24)
            return self._pack(fw, _ARM_EXTEND, self._attack_line, p, y)

        if my_fw == _ST_FLECHE:
            p, y = self._aim_at_world(self._attack_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.24)
            return self._pack(_FW_IDLE, _ARM_EXTEND, self._attack_line, p, y)

        if my_fw == _ST_RECOVERING:
            arm = _ARM_EXTEND if dist < 2.35 else _ARM_NEUTRAL
            p, y = self._aim_at_world(def_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.22)
            return self._pack(_FW_IDLE, arm, def_line, p, y)

        # ==================================================================
        # 2. CLOSE QUARTERS / CORPS-A-CORPS (dist < 1.32 m)
        # ==================================================================
        if dist < 1.32:
            fw = _FW_RETREAT if (can_retreat_clean and not very_near_wall) else _FW_IDLE
            arm = _ARM_RETRACT if (dist < 1.06 or corps_norm > 0.30) else _ARM_EXTEND
            p, y = self._aim_at_world(0, my_fw, my_arm, max(dist - 0.10, 0.55), opp_torso_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.22)
            return self._pack(fw, arm, 0, p, y)

        # ==================================================================
        # 3. INCOMING LUNGE / FLECHE: ZERO-PLANTING HORIZONTAL STOP-HIT!
        # ==================================================================
        opp_attacking = (
            opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE)
            or (closing_vel > 1.75 and opp_arm > 0.60 and dist < 2.42)
        )
        if opp_attacking and dist < 3.00:
            self._prep_timer = 0
            self._bind_timer = 0
            line = def_line
            if opp_fw == _ST_FLECHE:
                fw = _FW_RETREAT if (can_retreat_clean and dist < 2.60) else _FW_IDLE
            elif can_retreat_clean:
                fw = _FW_RETREAT if dist < 2.65 else _FW_IDLE
            else:
                # NEVER freeze in Planting! Only counter-lunge at point-blank (<2.02m);
                # at >=2.02m hold FW_IDLE + ARM_EXTEND so our torso stays back and we beat 40ms lockout!
                if opp_fw == _ST_LUNGE_DRIVE and my_cd <= 0.01 and my_com < 0.52 and dist < 2.02:
                    self._attack_line = 0
                    self._lunge_mode = "std"
                    self._lunge_ticks = 0
                    self._desired_lunge_ticks = 10
                    fw = _FW_LUNGE
                else:
                    fw = _FW_IDLE
            p, y = self._aim_at_world(line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.26)
            return self._pack(fw, _ARM_EXTEND, line, p, y)

        # ==================================================================
        # 4. INSTANT RECOVERY / VULNERABILITY PUNISH (Zero-Double Single Light!)
        # ==================================================================
        opp_safe_punish = (
            opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING)
            or (opp_fw == _ST_PLANTING and opp_arm <= 0.55 and dist < 2.35)
            or (opp_cd > 0.08 and opp_arm <= 0.55)
            or (opp_com > 0.68 and opp_arm <= 0.58)
        )
        if opp_safe_punish and my_cd <= 0.01 and my_com < 0.95 and 1.35 <= dist <= 2.60:
            self._prep_timer = 0
            self._bind_timer = 0
            self._attack_line = 0
            self._lunge_mode = "std"
            self._lunge_ticks = 0
            self._desired_lunge_ticks = 14 if dist > 2.02 else 9
            safe_fleche = (
                dist > 2.30
                and opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING)
                and (opp_arm < 0.62 or opp_blade_offline or ahead)
            )
            fw = _FW_FLECHE if safe_fleche else _FW_LUNGE
            p, y = self._aim_at_world(0, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.28)
            return self._pack(fw, _ARM_EXTEND, 0, p, y)

        # ==================================================================
        # 5. ACTIVE 2-STAGE PRISE DE FER (Arm-Drive Cross-Line Beat -> Opposition Lunge!)
        # ==================================================================
        if self._bind_timer > 0:
            self._bind_timer -= 1
            yaw_bind = -0.26 if self._bind_line == 1 else 0.14
            p, y = self._smooth_wrist(-0.10, yaw_bind, 0.24)
            if self._bind_timer == 0 and my_cd <= 0.01 and my_com < 0.54 and 1.65 <= dist <= 2.48:
                self._attack_line = self._bind_line
                self._lunge_mode = "oppose"
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 16
                return self._pack(_FW_LUNGE, _ARM_EXTEND, self._bind_line, p, y)
            return self._pack(_FW_IDLE, _ARM_EXTEND, self._bind_line, p, y)

        # ==================================================================
        # 6. ACTIVE ARM-FIRST LUNGE PREPARATION (Hand-Before-Foot!)
        # ==================================================================
        if self._prep_timer > 0:
            # Abort lunge if opponent suddenly launches an attack or closes fast into our blade!
            if opp_vx_toward > 0.55 and dist < 2.30:
                self._prep_timer = 0
                p, y = self._aim_at_world(0, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                p, y = self._smooth_wrist(p, y, 0.26)
                fw = _FW_RETREAT if (can_retreat_clean and dist < 2.25) else _FW_IDLE
                return self._pack(fw, _ARM_EXTEND, 0, p, y)

            self._prep_timer -= 1
            if self._attack_line == 1:
                p, y = self._smooth_wrist(-0.11, -0.26, 0.24)
            else:
                p, y = self._aim_at_world(self._attack_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                p, y = self._smooth_wrist(p, y, 0.24)
            if self._prep_timer == 0 and my_cd <= 0.01 and my_com < 0.54 and dist <= 2.55:
                self._lunge_mode = "oppose" if self._attack_line == 1 else "std"
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 16 if self._attack_line == 1 else (14 if dist > 2.00 else 10)
                use_fleche = (urgent and dist > 2.15) or (self._prep_fleche and dist > 1.95)
                self._prep_fleche = False
                fw = _FW_FLECHE if use_fleche else _FW_LUNGE
                return self._pack(fw, _ARM_EXTEND, self._attack_line, p, y)
            return self._pack(_FW_IDLE, _ARM_EXTEND, self._attack_line, p, y)

        # ==================================================================
        # 7. DEEP CROSS-LINE OPPOSITION LUNGE vs NON-LUNGING SNIPER
        #    + UNIVERSAL ANTI-DOUBLE LOOP BREAKER (Works vs Neutral Lungers too!)
        # ==================================================================
        opp_active_lunger = self._opp_total_lunges > 0 and self._ticks_since_opp_lunge < 210
        if want_break_doubles and opp_arm <= 0.52 and self._ema_opp_retreat <= 0.10 and self._exchange_tick < 90:
            # Break neutral-arm lunge double loops: brake early at 2.58m so _adv_mem == 0,
            # invite their lunge with Neutral guard, then pull short & Recovery-Punish cleanly!
            p_t, y_t = self._aim_at_world(0, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            p_t, y_t = self._smooth_wrist(p_t, y_t, 0.24)
            if dist > 2.66:
                fw_t = _FW_ADVANCE if (can_advance_clean and (self._exchange_tick % 12 < 4)) else _FW_IDLE
                return self._pack(fw_t, _ARM_NEUTRAL, 0, p_t, y_t)
            if dist < 2.26 and can_retreat_clean:
                return self._pack(_FW_RETREAT, _ARM_EXTEND, 0, p_t, y_t)
            return self._pack(_FW_IDLE, _ARM_NEUTRAL, 0, p_t, y_t)

        if opp_is_non_lunger or (want_break_doubles and opp_arm > 0.52):
            atk_line = self._phrase_line
            yaw_op = -0.28 if atk_line == 1 else 0.14
            p, y = self._smooth_wrist(-0.11, yaw_op, 0.24)
            if dist > 2.42:
                fw = _FW_ADVANCE if (can_advance_clean and ((self._exchange_tick + self._tempo_seed) % 10 < 6 or dist > 2.75)) else _FW_IDLE
                return self._pack(fw, _ARM_NEUTRAL, atk_line, p, y)
            if my_cd <= 0.01 and my_com < 0.54 and 1.82 <= dist <= 2.42:
                if want_break_doubles and dist < 2.34:
                    self._bind_line = atk_line
                    self._bind_timer = 3
                    return self._pack(_FW_IDLE, _ARM_EXTEND, atk_line, p, y)
                self._attack_line = atk_line
                self._lunge_mode = "oppose"
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 17
                return self._pack(_FW_LUNGE, _ARM_EXTEND, atk_line, p, y)
            fw = _FW_RETREAT if (can_retreat_clean and dist < 2.25) else _FW_IDLE
            return self._pack(fw, _ARM_NEUTRAL, atk_line, p, y)

        # ==================================================================
        # 8. EXTENDED OPPONENT: FOREARM SNIPING + PRISE DE FER MIX-UP
        # ==================================================================
        dist_bias = 0.06 if ahead else (-0.05 if urgent else 0.0)
        snipe_lo = 2.08 + dist_bias
        snipe_hi = 2.42 + dist_bias

        if opp_arm > 0.48:
            # If opponent is flick-winding high, aim at chest; else snipe forearm behind bell guard!
            if opp_tip_y > 0.24:
                p, y = self._aim_at_world(0, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            else:
                p, y = self._aim_at_world(0, my_fw, my_arm, forearm_x, forearm_y, forearm_z)
            p, y = self._smooth_wrist(p, y, 0.22)

            if dist > snipe_hi:
                # Brake early at 2.42m with short micro-steps so we NEVER walk onto an extended point!
                fw = _FW_ADVANCE if (can_advance_clean and ((self._exchange_tick + self._tempo_seed) % 18 < 3 or dist > 2.85)) else _FW_IDLE
                arm = _ARM_EXTEND if dist < 2.75 else _ARM_NEUTRAL
                self._snipe_phase = 0
            elif dist < snipe_lo:
                if not can_retreat_clean and my_cd <= 0.01 and my_com < 0.50:
                    self._attack_line = self._phrase_line
                    self._lunge_mode = "oppose"
                    self._lunge_ticks = 0
                    self._desired_lunge_ticks = 12
                    yaw_op = -0.26 if self._attack_line == 1 else 0.14
                    p, y = self._smooth_wrist(-0.11, yaw_op, 0.24)
                    return self._pack(_FW_LUNGE, _ARM_EXTEND, self._attack_line, p, y)
                fw = _FW_RETREAT if can_retreat_clean else _FW_IDLE
                arm = _ARM_EXTEND
                self._snipe_phase = 0
            else:
                self._snipe_phase += 1
                if self._snipe_phase >= self._snipe_period:
                    self._snipe_phase = 0
                    self._snipe_period = 14 + int(self._next_rand() * 6)

                if self._snipe_phase < 4:
                    # NEVER walk forward into an extended blade inside 2.40 m! Keep can_retreat_clean True!
                    fw = _FW_IDLE
                    arm = _ARM_EXTEND
                elif self._snipe_phase < 10:
                    fw = _FW_IDLE
                    arm = _ARM_EXTEND
                    # Proactive Prise de Fer Beat-Lunge when tied/trailing or stalled!
                    if (
                        self._snipe_phase == 7
                        and my_cd <= 0.01
                        and my_com < 0.50
                        and dist < 2.34
                        and closing_vel > -0.25
                        and (urgent or self._exchange_tick > 100 or (not ahead and (self._exchange_tick + self._tempo_seed) % 3 == 0))
                    ):
                        self._bind_line = self._phrase_line
                        self._bind_timer = 2
                        yaw_b = -0.26 if self._bind_line == 1 else 0.14
                        p, y = self._smooth_wrist(-0.10, yaw_b, 0.24)
                        return self._pack(_FW_IDLE, _ARM_EXTEND, self._bind_line, p, y)
                else:
                    fw = _FW_RETREAT if (can_retreat_clean and dist < 2.36) else _FW_IDLE
                    arm = _ARM_EXTEND if (opp_arm > 0.62 or dist < 2.32) else _ARM_NEUTRAL

            return self._pack(fw, arm, 0, p, y)

        # ==================================================================
        # 9. NEUTRAL / PASSIVE OPPONENT: COUNTER-TIME IN PREP & HAND-BEFORE-FOOT!
        # ==================================================================
        t = self._exchange_tick + self._tempo_seed
        opp_retreating = closing_vel < -0.30
        opp_advancing_in = opp_vx_toward > 0.25

        # Counter-Time Stop-Hit in Preparation: when opponent marches into [1.96..2.42 m]
        # with Neutral arm, NEVER lunge foot-first into them — extend cleanly in Quarte
        # and hold/retreat so they walk onto our extended point >40ms ahead of lockout!
        if opp_advancing_in and 1.96 <= dist <= 2.42:
            p_s, y_s = self._aim_at_world(0, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            p_s, y_s = self._smooth_wrist(p_s, y_s, 0.26)
            fw_s = _FW_RETREAT if (can_retreat_clean and dist < 2.26) else _FW_IDLE
            return self._pack(fw_s, _ARM_EXTEND, 0, p_s, y_s)

        # Punish stationary Neutral Sixte Preparation (e.g. PoseidonBot paused in ID N S at 2.12..2.42 m):
        # Their guard is off-center in Sixte with retracted arm -> fire crisp 2-tick Hand-Before-Foot
        # Quarte Lunge straight down the open centerline before their Sixte lunge fires!
        if (
            opp_line == 1
            and opp_arm <= 0.48
            and 2.12 <= dist <= 2.42
            and my_cd <= 0.01
            and my_com < 0.50
            and not opp_retreating
        ):
            self._attack_line = 0
            self._prep_timer = 2
            p_q, y_q = self._aim_at_world(0, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            p_q, y_q = self._smooth_wrist(p_q, y_q, 0.26)
            return self._pack(_FW_IDLE, _ARM_EXTEND, 0, p_q, y_q)

        # Hold Neutral guard in phrase cross-line (Sixte vs Quarte) to deny forearm snipes
        guard_line = self._phrase_line
        if guard_line == 1:
            p, y = self._smooth_wrist(-0.11, -0.24, 0.20)
        else:
            p, y = self._aim_at_world(0, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.20)

        # Anti-Turtle Flèche Hunter (crushes passive backpedaling turtles like HeraBot!):
        # When opponent is retreating with Neutral/retracted arm (or heavy retreat EMA / pinned),
        # fire a direct instant Quarte Flèche BEFORE they can extend a retreating stop-hit!
        opp_is_turtle = (
            (opp_retreating and 1.95 <= dist <= 2.50)
            or (self._ema_opp_retreat > 0.14 and 2.00 <= dist <= 2.50)
            or (opp_pinned and 2.05 <= dist <= 2.50)
        )
        if opp_is_turtle and opp_arm <= 0.48 and my_cd <= 0.01 and my_com < 0.52:
            self._attack_line = 0
            p_f, y_f = self._aim_at_world(0, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            p_f, y_f = self._smooth_wrist(p_f, y_f, 0.28)
            return self._pack(_FW_FLECHE, _ARM_EXTEND, 0, p_f, y_f)

        if opp_retreating and not opp_pinned:
            fw = _FW_ADVANCE if (can_advance_clean and dist > 2.00) else _FW_IDLE
            return self._pack(fw, _ARM_NEUTRAL, guard_line, p, y)

        # Early-Brake Zero-Plant Bait: brake continuous advance at 2.95 m so _adv_mem clears
        # BEFORE entering 2.45 m lunge range, guaranteeing clean retreating stop-hits!
        bait_dist = 2.24 if opp_pinned else 2.30
        if dist > bait_dist:
            self._bait_phase = (self._bait_phase + 1) % 21
            if dist > 2.95:
                should_step = True
            else:
                # Inside 2.95 m: crisp 3-tick micro-step + 18-tick pause (always clears 15-tick _adv_mem!)
                should_step = self._bait_phase < 3
            fw = _FW_ADVANCE if (can_advance_clean and should_step) else _FW_IDLE
            return self._pack(fw, _ARM_NEUTRAL, guard_line, p, y)

        if dist < 1.96 and can_retreat_clean:
            p_r, y_r = self._aim_at_world(0, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            p_r, y_r = self._smooth_wrist(p_r, y_r, 0.24)
            return self._pack(_FW_RETREAT, _ARM_EXTEND, 0, p_r, y_r)

        # Inside [1.96 .. 2.28 m] vs stationary/retreating Neutral opponent:
        # Against active lungers, avoid speculative long lunges they can pull short & punish!
        max_neutral_lunge_dist = 2.22 if (opp_active_lunger and not urgent and not opp_pinned) else 2.28
        if (
            my_cd <= 0.01
            and my_com < 0.50
            and dist <= max_neutral_lunge_dist
            and (t % 12 < 5 or opp_pinned or urgent)
        ):
            self._attack_seq += 1
            self._attack_line = guard_line if (self._attack_seq % 2 == 0) else 0
            self._prep_timer = 2 if opp_pinned else 3
            if self._attack_line == 1:
                p_a, y_a = self._smooth_wrist(-0.11, -0.26, 0.24)
            else:
                p_a, y_a = self._aim_at_world(0, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                p_a, y_a = self._smooth_wrist(p_a, y_a, 0.24)
            return self._pack(_FW_IDLE, _ARM_EXTEND, self._attack_line, p_a, y_a)

        return self._pack(_FW_IDLE, _ARM_NEUTRAL, guard_line, p, y)
