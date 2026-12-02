"""ArtemisBot — Coach Artemis's Olympic Épée Heuristic Bot (v3).

Design Philosophy ("The Hunter: Multi-Line Disengage, Feint-in-Tempo & Low-Line Specialist"):
1. Exact 3D Multi-Zone Kinematic Aiming: Computes exact ego-frame (wrist_pitch, wrist_yaw)
   for forearm (0.16m behind opponent's 0.068m bell guard), torso (tracking cubic lunge
   hip-drop), and front thigh/knee (0.26m closer than torso, unguarded by high guards),
   with CoM-safe wrist slew limiting (`max_step <= 0.22`).
2. Feint-in-Tempo & Multi-Line Disengage:
   - Off-Line Anti-March Wall: Never walks Neutral-vs-Neutral into <2.18m double-touch range.
     When an opponent marches in Neutral Quarte, holds/micro-retreats with an extended Sixte
     or Octave point (keeping our arm 22–24cm outside / 36cm below their blade) for clean
     single-light stop-hits.
   - High-Line Feint-in-Tempo -> Low-Line Octave (3) / Septime (2) Thigh-Knee Deep Lunge
     and Deep Sixte (1) Opposition Lunge with randomized broken-tempo launch delays.
   - Cross-Line Prise-de-Fer Beat (Quarte <-> Sixte linear arm-drive sweep) -> Disengage.
3. 4-Way Rotating Double-Touch Breaker: Detects consecutive double touches in real time
   and rotates across 4 distinct symmetry-breaking tactics (Counter-Time Pull-Short Bait,
   Low-Line Octave Thigh Lunge, Deep Sixte Opposition Lunge, and Cross-Line Beat-Disengage)
   so ArtemisBot NEVER locks into a symmetric double-touch loop.
4. True Zero-Planting Footwork Discipline: Tracks the 0.22s (15-tick) advance/retreat
   reversal window and NEVER triggers the 65ms STATE_PLANTING freeze in strike range.
5. FIE 5-Touch Pool, 15-Touch DE & Priority Minute Score/Clock Management.

Pure Python heuristic (no ML/RL/trained weights). Deterministic given `reset(...)`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Physics constants mirrored from crates/sim-core/src/{fencer,blade}.rs
_PISTE_HALF_LEN = 7.0
_MAX_WRIST = 0.85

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
LINE_QUARTE = 0   # High inside  (y=+0.02, z=-0.15, low_pitch=+0.04)
LINE_SIXTE = 1    # High outside (y=+0.02, z=+0.16, low_pitch=+0.04)
LINE_SEPTIME = 2  # Low inside   (y=-0.34, z=-0.16, low_pitch=-0.14)
LINE_OCTAVE = 3   # Low outside  (y=-0.34, z=+0.18, low_pitch=-0.14)

# Observed FootworkState codes (obs[5]*7, obs[10]*7)
ST_EN_GARDE = 0
ST_STEP_REACH = 1
ST_STEP_CLOSE = 2
ST_PLANTING = 3
ST_LUNGE_DRIVE = 4
ST_LUNGE_HOLD = 5
ST_RECOVERING = 6
ST_FLECHE = 7

# Exact shoulder-relative guard offsets: (line_y, line_lat, low_line_pitch_bias)
_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),    # Quarte
    (0.02, 0.16, 0.04),     # Sixte
    (-0.34, -0.16, -0.14),  # Septime
    (-0.34, 0.18, -0.14),   # Octave
)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class ArtemisBot(BaseFencerBot):
    """Coach Artemis's pure-heuristic Olympic Épée fencer."""

    name: str = "ArtemisBot"

    def __init__(self) -> None:
        self._side: int = 0
        self._weapon: str = "epee"
        self._seed: int = 0
        self._rng: int = 0xA47E_3150_2026_0001
        self._init_bout()

    def _init_bout(self) -> None:
        self._tick: int = 0
        self._phrase_tick: int = 0
        self._last_phase: int = 0
        self._last_score_diff: int = 0
        self._consec_doubles: int = 0
        self._breaker_idx: int = 0

        # Active tactical mode:
        # "NEUTRAL", "FEINT_LOW", "FEINT_BAIT", "PRE_LUNGE", "BEAT_DISENGAGE"
        self._mode: str = "NEUTRAL"
        self._mode_timer: int = 0
        self._feint_line: int = LINE_SIXTE
        self._attack_line: int = LINE_OCTAVE
        self._attack_zone: str = "thigh"  # "torso", "forearm", "thigh"
        self._desired_lunge_ticks: int = 16
        self._lunge_ticks: int = 0
        self._opp_lunge_ticks: int = 0
        self._attack_cd: int = 0
        self._feint_cd: int = 0
        self._bait_cd: int = 0
        self._attack_seq: int = 0
        self._snipe_phase: int = 0
        self._snipe_period: int = 16
        self._launch_delay: int = 0

        # Zero-plant reversal memory (matches REVERSAL_MEMORY_SECS = 0.22s ~ 14 ticks)
        self._adv_mem: int = 0
        self._ret_mem: int = 0

        # Smoothed wrist command memory (keeps CoM instability < 0.55)
        self._cmd_pitch: float = -0.08
        self._cmd_yaw: float = 0.04
        self._cur_line_obs: int = LINE_QUARTE

        # Sliding-window online opponent profiling (pure heuristic)
        self._active_ticks: int = 0
        self._opp_prev_fw: int = ST_EN_GARDE
        self._opp_lunge_ema: float = 0.0
        self._opp_ext_ema: float = 0.0
        self._opp_quarte_ema: float = 0.5
        self._opp_mirror_ema: float = 0.0
        self._rhythm_period: int = 28
        self._rhythm_offset: int = 0

    def reset(self, side: int = 0, weapon: str = "epee", seed: int | None = None) -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._seed = int(seed) if seed is not None else int(side)
        s = (self._seed ^ 0xA47E_3150_9E37_79B9) & 0xFFFFFFFFFFFFFFFF
        self._rng = s if s != 0 else 0xA47E_3150_2026_0001
        self._init_bout()
        self._next_phrase()

    def _rand_u32(self) -> int:
        x = (self._rng + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        self._rng = x
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return ((z ^ (z >> 31)) >> 32) & 0xFFFFFFFF

    def _next_phrase(self) -> None:
        self._phrase_tick = 0
        self._mode = "NEUTRAL"
        self._mode_timer = 0
        self._lunge_ticks = 0
        self._opp_lunge_ticks = 0
        self._attack_cd = 0
        self._feint_cd = 6 + int(self._rand_u32() % 6)
        self._bait_cd = 8 + int(self._rand_u32() % 8)
        self._snipe_phase = 0
        self._snipe_period = 14 + int(self._rand_u32() % 7)
        self._launch_delay = int(self._rand_u32() % 9)
        self._adv_mem = 0
        self._ret_mem = 0
        self._rhythm_period = 22 + int(self._rand_u32() % 14)
        self._rhythm_offset = int(self._rand_u32() % self._rhythm_period)

    def _estimate_my_guard(
        self, my_fw: int, my_arm: float, line: int, lunge_ticks: int
    ) -> tuple[float, float, float]:
        """Exact 3D ego-frame position (x_from_my_root, y, z) of our wrist/guard."""
        if my_fw == ST_LUNGE_DRIVE:
            p = _clamp(lunge_ticks / 16.8, 0.0, 1.0)
            depth = 1.0 - (1.0 - p) ** 3
            ds = _smoothstep(depth)
            hip_y = 0.84 + (0.46 - 0.84) * ds
            lean = 0.08 + (0.36 - 0.08) * ds
            lean_x = 0.50 * math.sin(lean)
        elif my_fw == ST_LUNGE_HOLD:
            hip_y = 0.52
            lean_x = 0.17
        elif my_fw == ST_FLECHE:
            hip_y = 0.78
            lean_x = 0.19
        else:
            hip_y = 0.84
            lean_x = 0.04

        chest_y = hip_y + 0.49
        ly, llat, _ = _LINE_OFFSETS[line]
        reach = 0.06 + (0.585 - 0.06) * _clamp(my_arm, 0.0, 1.0)
        return (lean_x + 0.17 + reach, chest_y + ly, 0.104 + llat)

    def _aim_at_rel(
        self,
        dx: float,
        dy: float,
        dz: float,
        line: int,
        max_step: float = 0.20,
        pitch_lo: float = -0.36,
        pitch_hi: float = 0.34,
    ) -> tuple[float, float]:
        """Convert 3D relative vector from our guard to CoM-safe normalized (pitch, yaw)."""
        dx_s = max(0.26, dx)
        horiz = math.hypot(dx_s, dz)
        req_p = _clamp(math.atan2(dy, max(0.22, horiz)), pitch_lo, pitch_hi)
        req_y = _clamp(math.atan2(dz, dx_s), -0.46, 0.46)

        low_bias = _LINE_OFFSETS[line][2]
        tgt_p = _clamp((req_p - low_bias) / _MAX_WRIST, -0.88, 0.88)
        tgt_y = _clamp(req_y / _MAX_WRIST, -0.88, 0.88)

        dp = _clamp(tgt_p - self._cmd_pitch, -max_step, max_step)
        dy_c = _clamp(tgt_y - self._cmd_yaw, -max_step, max_step)
        self._cmd_pitch = _clamp(self._cmd_pitch + dp, -0.88, 0.88)
        self._cmd_yaw = _clamp(self._cmd_yaw + dy_c, -0.88, 0.88)
        return self._cmd_pitch, self._cmd_yaw

    def _slew_direct(self, tgt_p: float, tgt_y: float, max_step: float = 0.20) -> tuple[float, float]:
        dp = _clamp(tgt_p - self._cmd_pitch, -max_step, max_step)
        dy_c = _clamp(tgt_y - self._cmd_yaw, -max_step, max_step)
        self._cmd_pitch = _clamp(self._cmd_pitch + dp, -0.88, 0.88)
        self._cmd_yaw = _clamp(self._cmd_yaw + dy_c, -0.88, 0.88)
        return self._cmd_pitch, self._cmd_yaw

    def _target_vec(
        self,
        zone: str,
        dist: float,
        my_fw: int,
        my_arm: float,
        line: int,
        opp_fw: int,
        opp_gx_rel: float,
        opp_gy_rel: float,
        opp_gz_rel: float,
        gx_cur: float,
        gy_cur: float,
        gz_cur: float,
    ) -> tuple[float, float, float]:
        """Compute exact 3D target vector (dx, dy, dz) from our guard in the chosen line."""
        gx_t, gy_t, gz_t = self._estimate_my_guard(my_fw, my_arm, line, self._lunge_ticks)

        if zone == "forearm" and opp_gx_rel > 0.20:
            # obs[30..36] is ALREADY exact 3D relative to MY guard!
            # Only apply line-change offset if switching lines; zero arm-ramp error when staying in line!
            ly_cur, lz_cur, _ = _LINE_OFFSETS[self._cur_line_obs]
            ly_tgt, lz_tgt, _ = _LINE_OFFSETS[line]
            fx = max(opp_gx_rel + 0.16, 0.35)
            fy = _clamp(opp_gy_rel - 0.03 + (ly_cur - ly_tgt), -0.10, 0.04)
            fz = _clamp(opp_gz_rel + (-0.05 if opp_gz_rel > -0.08 else 0.05) + (lz_cur - lz_tgt), -0.24, 0.18)
            return (fx, fy, fz)

        if opp_fw == ST_LUNGE_DRIVE:
            op = _clamp(self._opp_lunge_ticks / 16.8, 0.0, 1.0)
            od = _smoothstep(1.0 - (1.0 - op) ** 3)
            opp_hip_y = 0.84 + (0.46 - 0.84) * od
            opp_lean_x = 0.04 + 0.14 * od
        elif opp_fw == ST_LUNGE_HOLD:
            opp_hip_y = 0.52
            opp_lean_x = 0.17
        elif opp_fw == ST_RECOVERING:
            opp_hip_y = 0.72
            opp_lean_x = 0.10
        elif opp_fw == ST_FLECHE:
            opp_hip_y = 0.78
            opp_lean_x = 0.19
        else:
            opp_hip_y = 0.84
            opp_lean_x = 0.04

        if zone == "thigh":
            tx = (dist - 0.26) - gx_t
            ty = (opp_hip_y - 0.20) - gy_t
            tz = -0.06 - gz_t
            return (tx, ty, tz)

        tx = (dist - opp_lean_x - 0.06) - gx_t
        ty = (opp_hip_y + 0.36) - gy_t
        tz = 0.0 - gz_t
        return (tx, ty, tz)

    def _choose_disengage_attack(
        self, opp_line: int, opp_is_mirror: bool, force_low: bool = False
    ) -> tuple[int, str, int]:
        """Choose (attack_line, target_zone, desired_lunge_ticks) for multi-line disengage."""
        self._attack_seq += 1
        seq = self._attack_seq

        if opp_is_mirror:
            return (LINE_SIXTE if opp_line == LINE_QUARTE else LINE_QUARTE, "torso", 15)

        if force_low and opp_line in (LINE_QUARTE, LINE_SIXTE):
            return (LINE_SEPTIME if opp_line == LINE_SIXTE else LINE_OCTAVE, "thigh", 16)

        if opp_line == LINE_QUARTE:
            mod = seq % 3
            if mod == 0:
                return (LINE_OCTAVE, "thigh", 16)
            if mod == 1:
                return (LINE_SIXTE, "torso", 17)
            return (LINE_OCTAVE, "torso", 16)
        elif opp_line == LINE_SIXTE:
            mod = seq % 3
            if mod == 0:
                return (LINE_SEPTIME, "thigh", 16)
            if mod == 1:
                return (LINE_QUARTE, "torso", 15)
            return (LINE_OCTAVE, "thigh", 16)
        else:
            return (LINE_SIXTE if opp_line == LINE_SEPTIME else LINE_QUARTE, "torso", 15)

    def _pack(self, fw: int, arm: int, line: int, pitch: float, yaw: float) -> np.ndarray:
        if fw == FW_ADVANCE:
            self._adv_mem = 15
        elif self._adv_mem > 0:
            self._adv_mem -= 1

        if fw == FW_RETREAT:
            self._ret_mem = 15
        elif self._ret_mem > 0:
            self._ret_mem -= 1

        return np.array(
            [
                float(fw),
                float(arm),
                float(line),
                float(_clamp(pitch, -1.0, 1.0)),
                float(_clamp(yaw, -1.0, 1.0)),
            ],
            dtype=np.float32,
        )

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
        self._cur_line_obs = my_line

        opp_com = float(obs[9])
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_cd = float(obs[11])
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent blade nodes relative to MY guard (ego frame)
        n1x, n1y, n1z = float(obs[30]), float(obs[31]), float(obs[32])
        n2x, n2y, n2z = float(obs[33]), float(obs[34]), float(obs[35])
        opp_tip_y, opp_tip_z = float(obs[40]), float(obs[41])

        opp_gx_rel = 2.0 * n1x - n2x
        opp_gy_rel = 2.0 * n1y - n2y
        opp_gz_rel = 2.0 * n1z - n2z

        corps_norm = float(obs[44])
        clock_norm = float(obs[45])
        score_diff = int(round(float(obs[46]) * 15.0))
        phase = int(round(float(obs[47]) * 4.0))

        if my_vx > 0.25 and my_fw in (ST_STEP_REACH, ST_STEP_CLOSE):
            self._adv_mem = 15
        if my_vx < -0.25 and my_fw in (ST_STEP_REACH, ST_STEP_CLOSE):
            self._ret_mem = 15

        # Phase transition handling & Double-Touch Streak detection
        if phase != self._last_phase:
            if phase == 2:  # TouchScored
                if score_diff == self._last_score_diff:
                    self._consec_doubles += 1
                    self._breaker_idx = (self._breaker_idx + 1) % 4
                else:
                    self._consec_doubles = 0
                self._last_score_diff = score_diff
                self._next_phrase()
            elif phase == 3:
                self._next_phrase()
            self._last_phase = phase

        if phase >= 2:
            self._opp_prev_fw = opp_fw
            return np.array([FW_IDLE, ARM_NEUTRAL, LINE_QUARTE, -0.06, 0.04], dtype=np.float32)

        self._phrase_tick += 1
        self._active_ticks += 1
        if self._attack_cd > 0:
            self._attack_cd -= 1
        if self._feint_cd > 0:
            self._feint_cd -= 1
        if self._bait_cd > 0:
            self._bait_cd -= 1

        # Sliding-window online opponent profiling
        alpha = 0.012
        new_lunge = 1.0 if (opp_fw in (ST_LUNGE_DRIVE, ST_FLECHE) and self._opp_prev_fw not in (ST_LUNGE_DRIVE, ST_FLECHE)) else 0.0
        self._opp_lunge_ema = self._opp_lunge_ema * 0.995 + new_lunge
        self._opp_ext_ema = (1.0 - alpha) * self._opp_ext_ema + alpha * (1.0 if opp_arm > 0.56 else 0.0)
        self._opp_quarte_ema = (1.0 - alpha) * self._opp_quarte_ema + alpha * (1.0 if opp_line == LINE_QUARTE else 0.0)
        # Only measure true line-mirroring when WE are NOT in Quarte (prevents Quarte-only bots
        # like GammaBot/DeltaBot from being misclassified as mirror bots!)
        if my_line != LINE_QUARTE:
            self._opp_mirror_ema = (1.0 - 0.06) * self._opp_mirror_ema + 0.06 * (1.0 if opp_line == my_line else 0.0)
        self._opp_prev_fw = opp_fw

        if my_fw != ST_LUNGE_DRIVE:
            self._lunge_ticks = 0
        if opp_fw == ST_LUNGE_DRIVE:
            self._opp_lunge_ticks += 1
        elif opp_fw != ST_LUNGE_HOLD:
            self._opp_lunge_ticks = 0

        gx_cur, gy_cur, gz_cur = self._estimate_my_guard(my_fw, my_arm, my_line, self._lunge_ticks)
        opp_blade_z = gz_cur + 0.5 * (n2z + opp_tip_z)

        # TRUE low-line threat: ONLY drop to low-line opposition if opponent is actively
        # attacking/extending in a low line (NOT merely resting in Neutral Octave like HeraBot!)
        opp_is_low_guard = opp_line in (LINE_SEPTIME, LINE_OCTAVE)
        opp_low_threat = opp_is_low_guard and (opp_arm > 0.62) and (opp_tip_y < -0.22)
        if opp_blade_z < 0.08:
            oppose_line = LINE_SEPTIME if opp_low_threat else LINE_QUARTE
        else:
            oppose_line = LINE_OCTAVE if opp_low_threat else LINE_SIXTE

        near_rear = my_x < -5.1
        very_near_rear = my_x < -5.9
        can_retreat_clean = (self._adv_mem == 0) and (not near_rear)
        can_advance_clean = (self._ret_mem == 0)

        # Score & clock FIE modulation
        leading = score_diff >= 1
        urgent = (score_diff <= -1 and clock_norm < 0.35) or (score_diff <= -3)
        # Break double-touch loops immediately after 1 double when tied/trailing (works vs ALL guards!)
        break_doubles = self._consec_doubles >= (2 if leading else 1)

        opp_lunging = opp_fw == ST_LUNGE_DRIVE
        opp_lunge_hold = opp_fw == ST_LUNGE_HOLD
        opp_fleching = opp_fw == ST_FLECHE
        opp_recovering = opp_fw == ST_RECOVERING
        # React on the VERY FIRST tick opponent extends past Neutral (0.42 -> >0.45) to eliminate reach deficit!
        opp_extended = opp_arm > 0.45
        opp_attacking = opp_lunging or opp_fleching or (opp_vx_toward > 1.65 and opp_arm > 0.62 and dist < 2.45)
        opp_blade_offline = opp_tip_y > 0.24 or opp_tip_y < -0.50 or abs(opp_tip_z) > 0.28
        opp_is_mirror = (self._active_ticks > 40) and (self._opp_mirror_ema > 0.65)
        opp_is_pure_sniper = (self._active_ticks > 45) and (self._opp_lunge_ema < 0.20) and (self._opp_ext_ema > 0.28)

        # ------------------------------------------------------------------
        # 1. OWN ACTIVE LUNGE / FLECHE / RECOVERY EXECUTION
        # ------------------------------------------------------------------
        if my_fw == ST_LUNGE_HOLD:
            self._mode = "NEUTRAL"
            self._lunge_ticks = 0
            line = oppose_line
            dx, dy, dz = self._target_vec(
                "torso", dist, my_fw, my_arm, line, opp_fw,
                opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
            )
            p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.22)
            return self._pack(FW_RECOVER, ARM_EXTEND if dist < 2.55 else ARM_NEUTRAL, line, p, y)

        if my_fw == ST_LUNGE_DRIVE:
            self._lunge_ticks += 1
            line = self._attack_line
            zone = self._attack_zone
            # Abort early if opponent is pulling short -> 0.55x ultra-fast recovery denies punish!
            pulled_short = self._lunge_ticks >= 6 and dist > 2.02 and closing_vel < 0.10
            keep_driving = (not pulled_short) and (self._lunge_ticks < self._desired_lunge_ticks) and (dist > 1.28)
            fw = FW_LUNGE if keep_driving else FW_IDLE
            if line == LINE_SIXTE and zone == "torso":
                p, y = self._slew_direct(-0.12, -0.28, max_step=0.22)
            else:
                dx, dy, dz = self._target_vec(
                    zone, dist, my_fw, 1.0, line, opp_fw,
                    opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                )
                p_lo = -0.44 if zone == "thigh" else -0.36
                p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.22, pitch_lo=p_lo)
            return self._pack(fw, ARM_EXTEND, line, p, y)

        if my_fw == ST_FLECHE:
            line = self._attack_line
            dx, dy, dz = self._target_vec(
                self._attack_zone, dist, my_fw, 1.0, line, opp_fw,
                opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
            )
            p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.22)
            return self._pack(FW_IDLE, ARM_EXTEND, line, p, y)

        if my_fw == ST_RECOVERING:
            self._mode = "NEUTRAL"
            # Match opponent's attack line (Sixte vs Sixte, Quarte vs Quarte) to deny recovery punishes!
            line = oppose_line
            dx, dy, dz = self._target_vec(
                "torso", dist, my_fw, my_arm, line, opp_fw,
                opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
            )
            p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.22)
            return self._pack(FW_IDLE, ARM_EXTEND if dist < 2.55 else ARM_NEUTRAL, line, p, y)

        # ------------------------------------------------------------------
        # 2. CLOSE-QUARTERS / CORPS-A-CORPS MANAGEMENT (dist < 1.32m)
        # ------------------------------------------------------------------
        if dist < 1.32:
            self._mode = "NEUTRAL"
            fw = FW_RETREAT if (can_retreat_clean and not very_near_rear) else FW_IDLE
            arm = ARM_RETRACT if (corps_norm > 0.25 or dist < 1.02) else ARM_EXTEND
            line = oppose_line
            dx, dy, dz = self._target_vec(
                "torso", dist, my_fw, my_arm, line, opp_fw,
                opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
            )
            p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.20)
            return self._pack(fw, arm, line, p, y)

        # ------------------------------------------------------------------
        # 3. ZERO-PLANT STOP-HIT & COUNTER-TIME vs INCOMING LUNGE / FLECHE
        # ------------------------------------------------------------------
        if (opp_attacking and dist < 2.85) or (opp_fleching and dist < 3.20):
            self._mode = "NEUTRAL"
            # Straight Quarte (0) is the fastest axial stop-hit corridor vs BOTH Quarte & Sixte lunges/flèches!
            line = oppose_line if opp_low_threat else LINE_QUARTE
            if opp_fleching:
                # Start retreating stop-hit early vs 4.6 m/s Flèches (up to 2.85m)!
                fw = FW_RETREAT if (can_retreat_clean and dist < 2.85) else FW_IDLE
                zone = "torso"
            elif can_retreat_clean and dist < 2.58:
                fw = FW_RETREAT
                zone = "forearm" if (dist > 2.15 and opp_extended) else "torso"
            else:
                fw = FW_IDLE
                zone = "torso"

            dx, dy, dz = self._target_vec(
                zone, dist, my_fw, 1.0, line, opp_fw,
                opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
            )
            p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.22)
            return self._pack(fw, ARM_EXTEND, line, p, y)

        # ------------------------------------------------------------------
        # 4. INSTANT VULNERABILITY PUNISH (Recovering, LungeHold, Planting, Off-Balance, Flick)
        # ------------------------------------------------------------------
        opp_vulnerable = (
            opp_recovering
            or opp_lunge_hold
            or (opp_fw == ST_PLANTING and dist < 2.40)
            or opp_com > 0.65
            or (opp_tip_y > 0.28 and dist < 2.22)
            or (opp_cd > 0.09 and opp_arm < 0.72 and dist < 2.48)
        )
        if opp_vulnerable and my_cd <= 0.01 and my_com < 0.54 and 1.32 < dist < 2.65:
            self._mode = "NEUTRAL"
            if (opp_lunge_hold or opp_fw == ST_PLANTING) and opp_extended and not opp_blade_offline:
                # Attack OFF-LINE (Sixte opposition or Octave thigh) to bypass their extended Quarte point!
                if opp_line == LINE_QUARTE:
                    atk_line = LINE_SIXTE if (self._attack_seq % 2 == 0) else LINE_OCTAVE
                    zone = "torso" if atk_line == LINE_SIXTE else "thigh"
                else:
                    atk_line = LINE_QUARTE
                    zone = "torso"
                self._attack_seq += 1
                fw = FW_LUNGE
                self._desired_lunge_ticks = 14 if dist > 2.00 else 10
            else:
                atk_line = LINE_QUARTE
                zone = "torso"
                use_fleche = dist > 2.34 and (opp_recovering or not opp_extended or opp_blade_offline)
                fw = FW_FLECHE if use_fleche else FW_LUNGE
                self._desired_lunge_ticks = 14 if dist > 2.02 else 9

            self._attack_line = atk_line
            self._attack_zone = zone
            self._lunge_ticks = 0
            if atk_line == LINE_SIXTE and zone == "torso":
                p, y = self._slew_direct(-0.11, -0.28, max_step=0.24)
            else:
                dx, dy, dz = self._target_vec(
                    zone, dist, ST_LUNGE_DRIVE, 1.0, atk_line, opp_fw,
                    opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                )
                p_lo = -0.44 if zone == "thigh" else -0.36
                p, y = self._aim_at_rel(dx, dy, dz, atk_line, max_step=0.24, pitch_lo=p_lo)
            return self._pack(fw, ARM_EXTEND, atk_line, p, y)

        # ------------------------------------------------------------------
        # 5. ACTIVE COMMITTED MODES: FEINT_BAIT, BEAT_DISENGAGE, FEINT_LOW, PRE_LUNGE
        # ------------------------------------------------------------------
        if self._mode == "FEINT_BAIT":
            self._mode_timer += 1
            if self._mode_timer <= 4:
                fw = FW_RETREAT if can_retreat_clean else FW_IDLE
                line = LINE_QUARTE
                dx, dy, dz = self._target_vec(
                    "torso", dist, my_fw, 0.90, line, opp_fw,
                    opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                )
                p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.20)
                return self._pack(fw, ARM_EXTEND, line, p, y)
            elif self._mode_timer <= 11:
                fw = FW_RETREAT if (can_retreat_clean and dist < 2.40) else FW_IDLE
                line = LINE_QUARTE
                dx, dy, dz = self._target_vec(
                    "torso", dist, my_fw, my_arm, line, opp_fw,
                    opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                )
                p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.18)
                return self._pack(fw, ARM_NEUTRAL, line, p, y)
            else:
                self._mode = "NEUTRAL"
                self._bait_cd = 22

        if self._mode == "BEAT_DISENGAGE":
            # 2-tick cross-line arm-drive sweep (Prise de Fer) -> Disengage Lunge!
            self._mode_timer += 1
            if self._mode_timer <= 2:
                beat_line = LINE_QUARTE if self._feint_line == LINE_SIXTE else LINE_SIXTE
                dx, dy, dz = self._target_vec(
                    "torso", dist, my_fw, 1.0, beat_line, opp_fw,
                    opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                )
                p, y = self._aim_at_rel(dx, dy, dz, beat_line, max_step=0.22)
                return self._pack(FW_IDLE, ARM_EXTEND, beat_line, p, y)
            else:
                self._mode = "NEUTRAL"
                self._feint_cd = 18
                if my_cd <= 0.01 and my_com < 0.52 and 1.65 <= dist <= 2.38 and closing_vel > -0.30:
                    atk_line, zone, lunge_t = self._choose_disengage_attack(opp_line, opp_is_mirror, force_low=True)
                    self._attack_line = atk_line
                    self._attack_zone = zone
                    self._desired_lunge_ticks = lunge_t
                    self._lunge_ticks = 0
                    self._attack_cd = 12
                    dx, dy, dz = self._target_vec(
                        zone, dist, ST_LUNGE_DRIVE, 1.0, atk_line, opp_fw,
                        opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                    )
                    p, y = self._aim_at_rel(dx, dy, dz, atk_line, max_step=0.22, pitch_lo=-0.44)
                    return self._pack(FW_LUNGE, ARM_EXTEND, atk_line, p, y)

        if self._mode == "FEINT_LOW":
            self._mode_timer += 1
            if closing_vel < -0.35 or dist > 2.40:
                self._mode = "NEUTRAL"
                self._feint_cd = 14
            elif self._mode_timer <= 2 and my_arm < 0.72:
                line = self._feint_line
                dx, dy, dz = self._target_vec(
                    "torso", dist, my_fw, 1.0, line, opp_fw,
                    opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                )
                p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.20)
                return self._pack(FW_IDLE, ARM_EXTEND, line, p, y)
            else:
                self._mode = "NEUTRAL"
                self._feint_cd = 18
                if my_cd <= 0.01 and my_com < 0.52 and 1.65 <= dist <= 2.38:
                    atk_line, zone, lunge_t = self._choose_disengage_attack(
                        opp_line, opp_is_mirror, force_low=(opp_line in (LINE_QUARTE, LINE_SIXTE) and dist >= 2.02 and (self._attack_seq % 2 == 0))
                    )
                    self._attack_line = atk_line
                    self._attack_zone = zone
                    self._desired_lunge_ticks = lunge_t
                    self._lunge_ticks = 0
                    self._attack_cd = 12
                    if atk_line == LINE_SIXTE and zone == "torso":
                        p, y = self._slew_direct(-0.11, -0.28, max_step=0.22)
                    else:
                        dx, dy, dz = self._target_vec(
                            zone, dist, ST_LUNGE_DRIVE, 1.0, atk_line, opp_fw,
                            opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                        )
                        p_lo = -0.44 if zone == "thigh" else -0.36
                        p, y = self._aim_at_rel(dx, dy, dz, atk_line, max_step=0.22, pitch_lo=p_lo)
                    return self._pack(FW_LUNGE, ARM_EXTEND, atk_line, p, y)

        if self._mode == "PRE_LUNGE":
            self._mode_timer += 1
            if closing_vel < -0.35 or dist > 2.38:
                self._mode = "NEUTRAL"
            elif my_arm >= 0.72 or self._mode_timer >= 3:
                self._mode = "NEUTRAL"
                self._lunge_ticks = 0
                self._attack_cd = 12
                line = self._attack_line
                zone = self._attack_zone
                dx, dy, dz = self._target_vec(
                    zone, dist, ST_LUNGE_DRIVE, 1.0, line, opp_fw,
                    opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                )
                p_lo = -0.44 if zone == "thigh" else -0.36
                p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.22, pitch_lo=p_lo)
                return self._pack(FW_LUNGE, ARM_EXTEND, line, p, y)
            else:
                line = self._attack_line
                dx, dy, dz = self._target_vec(
                    self._attack_zone, dist, my_fw, 1.0, line, opp_fw,
                    opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                )
                p_lo = -0.44 if self._attack_zone == "thigh" else -0.36
                p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.20, pitch_lo=p_lo)
                return self._pack(FW_IDLE, ARM_EXTEND, line, p, y)

        # ------------------------------------------------------------------
        # 6A. 4-WAY ROTATING DOUBLE-TOUCH BREAKER (Never lock into symmetric loops!)
        # ------------------------------------------------------------------
        if break_doubles and not opp_is_mirror:
            # Never stall >160 ticks in Strategy 0 bait; rotate immediately into active low-line disengage!
            if self._breaker_idx == 0 and self._phrase_tick > 160:
                self._breaker_idx = 1
            strat = self._breaker_idx
            if strat == 0:
                # Strategy 0: Counter-Time Pull-Short Bait in Quarte (covers centerline vs aggressive lungers!)
                if can_retreat_clean and 1.98 <= dist <= 2.42 and self._bait_cd == 0:
                    self._mode = "FEINT_BAIT"
                    self._mode_timer = 0
                    dx, dy, dz = self._target_vec(
                        "torso", dist, my_fw, 0.90, LINE_QUARTE, opp_fw,
                        opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                    )
                    p, y = self._aim_at_rel(dx, dy, dz, LINE_QUARTE, max_step=0.20)
                    return self._pack(FW_RETREAT, ARM_EXTEND, LINE_QUARTE, p, y)
                # Hold outside 2.24m with arm protected in Neutral Quarte (ready for centerline stop-hit!)
                fw = FW_RETREAT if (can_retreat_clean and dist < 2.22) else (
                    FW_ADVANCE if (can_advance_clean and dist > 2.48) else FW_IDLE
                )
                p, y = self._slew_direct(-0.10, 0.04, max_step=0.20)
                return self._pack(fw, ARM_EXTEND if dist < 2.16 else ARM_NEUTRAL, LINE_QUARTE, p, y)

            elif strat == 3:
                # Strategy 3: Cross-Line Prise-de-Fer Beat -> Low-Line Disengage!
                if dist > 2.30:
                    fw = FW_ADVANCE if (can_advance_clean and (self._phrase_tick % 10 < 5 or dist > 2.65)) else FW_IDLE
                    p, y = self._slew_direct(-0.10, -0.26, max_step=0.20)
                    return self._pack(fw, ARM_NEUTRAL, LINE_SIXTE, p, y)
                if my_cd <= 0.01 and my_com < 0.52 and self._feint_cd == 0 and 1.85 <= dist <= 2.30:
                    self._mode = "BEAT_DISENGAGE"
                    self._mode_timer = 0
                    self._feint_line = LINE_SIXTE if opp_line == LINE_QUARTE else LINE_QUARTE
                    dx, dy, dz = self._target_vec(
                        "torso", dist, my_fw, 1.0, self._feint_line, opp_fw,
                        opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                    )
                    p, y = self._aim_at_rel(dx, dy, dz, self._feint_line, max_step=0.20)
                    return self._pack(FW_IDLE, ARM_EXTEND, self._feint_line, p, y)
                fw = FW_RETREAT if (can_retreat_clean and dist < 2.10) else FW_IDLE
                return self._pack(fw, ARM_NEUTRAL, LINE_SIXTE, self._cmd_pitch, self._cmd_yaw)

            else:
                # Strategy 1 (Octave/Septime Thigh Lunge) & Strategy 2 (Opposition Lunge)
                # Always approach off-line from opponent's guard!
                approach_line = LINE_QUARTE if opp_line == LINE_SIXTE else LINE_SIXTE
                app_yaw = 0.04 if approach_line == LINE_QUARTE else -0.26
                target_dist = 2.40 if opp_is_low_guard else (2.34 if strat == 2 else 2.28)
                if dist > target_dist:
                    fw = FW_ADVANCE if (can_advance_clean and ((self._phrase_tick + self._rhythm_offset) % 10 < 6 or dist > 2.68)) else FW_IDLE
                    p, y = self._slew_direct(-0.10, app_yaw, max_step=0.20)
                    return self._pack(fw, ARM_NEUTRAL, approach_line, p, y)
                if self._launch_delay > 0 and not opp_is_low_guard:
                    self._launch_delay -= 1
                    p, y = self._slew_direct(-0.10, app_yaw, max_step=0.20)
                    return self._pack(FW_IDLE, ARM_NEUTRAL, approach_line, p, y)
                if my_cd <= 0.01 and my_com < 0.52 and 1.78 <= dist <= target_dist and closing_vel > -0.30:
                    if strat == 1:
                        if opp_is_low_guard:
                            # Opponent is ALREADY low (Octave/Septime) -> punish HIGH line!
                            atk_line = LINE_QUARTE if opp_line == LINE_OCTAVE else LINE_SIXTE
                            zone = "torso"
                            lunge_t = 15
                        else:
                            atk_line = LINE_SEPTIME if opp_line == LINE_SIXTE else LINE_OCTAVE
                            zone = "thigh"
                            lunge_t = 16
                    else:
                        atk_line = LINE_SIXTE if opp_line == LINE_QUARTE else LINE_QUARTE
                        zone = "torso"
                        lunge_t = 17
                    self._attack_line = atk_line
                    self._attack_zone = zone
                    self._desired_lunge_ticks = lunge_t
                    self._lunge_ticks = 0
                    self._launch_delay = 3 + int(self._rand_u32() % 8)
                    if atk_line == LINE_SIXTE and zone == "torso":
                        p, y = self._slew_direct(-0.11, -0.28, max_step=0.22)
                    else:
                        dx, dy, dz = self._target_vec(
                            zone, dist, ST_LUNGE_DRIVE, 1.0, atk_line, opp_fw,
                            opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                        )
                        p, y = self._aim_at_rel(dx, dy, dz, atk_line, max_step=0.22, pitch_lo=-0.44)
                    return self._pack(FW_LUNGE, ARM_EXTEND, atk_line, p, y)
                fw = FW_RETREAT if (can_retreat_clean and dist < 2.15) else FW_IDLE
                return self._pack(fw, ARM_NEUTRAL, LINE_SIXTE, self._cmd_pitch, self._cmd_yaw)

        # ------------------------------------------------------------------
        # 6B. MODE A: MULTI-LINE DISENGAGE & DEEP SIXTE OPPOSITION vs PURE SNIPERS
        # ------------------------------------------------------------------
        if opp_is_pure_sniper and not opp_is_mirror:
            if dist > 2.16:
                fw = FW_ADVANCE if (can_advance_clean and ((self._phrase_tick + self._rhythm_offset) % 10 < 6 or dist > 2.60)) else FW_IDLE
                p, y = self._slew_direct(-0.10, -0.26, max_step=0.20)
                return self._pack(fw, ARM_NEUTRAL, LINE_SIXTE, p, y)
            if my_cd <= 0.01 and my_com < 0.52 and 1.75 <= dist <= 2.16 and closing_vel > -0.20:
                # Prefer Deep Sixte (1) Opposition Lunge vs high Quarte pull-short snipers (ducks under!)
                if opp_line == LINE_QUARTE and (self._attack_seq % 3 != 0):
                    self._attack_seq += 1
                    atk_line, zone, lunge_t = LINE_SIXTE, "torso", 17
                else:
                    atk_line, zone, lunge_t = self._choose_disengage_attack(opp_line, False)
                self._attack_line = atk_line
                self._attack_zone = zone
                self._desired_lunge_ticks = lunge_t
                self._lunge_ticks = 0
                if atk_line == LINE_SIXTE and zone == "torso":
                    p, y = self._slew_direct(-0.11, -0.28, max_step=0.22)
                else:
                    dx, dy, dz = self._target_vec(
                        zone, dist, ST_LUNGE_DRIVE, 1.0, atk_line, opp_fw,
                        opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                    )
                    p_lo = -0.44 if zone == "thigh" else -0.36
                    p, y = self._aim_at_rel(dx, dy, dz, atk_line, max_step=0.22, pitch_lo=p_lo)
                return self._pack(FW_LUNGE, ARM_EXTEND, atk_line, p, y)
            fw = FW_RETREAT if (can_retreat_clean and dist < 2.20) else FW_IDLE
            return self._pack(fw, ARM_NEUTRAL, LINE_SIXTE, self._cmd_pitch, self._cmd_yaw)

        # ------------------------------------------------------------------
        # 6C. MODE B: REACH-PARITY FOREARM SNIPER vs EXTENDED OPPONENTS
        # ------------------------------------------------------------------
        snipe_lo = 2.06 + (0.06 if leading else (-0.06 if urgent else 0.0))
        snipe_hi = 2.42 + (0.04 if leading else (-0.06 if urgent else 0.0))

        if opp_extended:
            line = LINE_QUARTE
            zone = "torso" if opp_tip_y > 0.24 else "forearm"
            dx, dy, dz = self._target_vec(
                zone, dist, my_fw, max(my_arm, 0.85), line, opp_fw,
                opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
            )
            p, y = self._aim_at_rel(dx, dy, dz, line, max_step=0.20)

            if dist > snipe_hi:
                fw = FW_ADVANCE if (can_advance_clean and ((self._phrase_tick + self._rhythm_offset) % 12 < 5 or dist > 2.80)) else FW_IDLE
                arm = ARM_EXTEND if dist < 2.86 else ARM_NEUTRAL
                self._snipe_phase = 0
            elif dist < snipe_lo:
                fw = FW_RETREAT if can_retreat_clean else FW_IDLE
                arm = ARM_EXTEND
                self._snipe_phase = 0
            else:
                self._snipe_phase += 1
                if self._snipe_phase >= self._snipe_period:
                    self._snipe_phase = 0
                    self._snipe_period = 14 + int(self._rand_u32() % 6)

                if self._snipe_phase < 5:
                    fw = FW_ADVANCE if (can_advance_clean and dist > (2.28 if leading else 2.24)) else FW_IDLE
                    arm = ARM_EXTEND
                elif self._snipe_phase < 10:
                    fw = FW_IDLE
                    arm = ARM_EXTEND
                    if (
                        self._snipe_phase == 7
                        and dist < 2.26
                        and closing_vel > -0.15
                        and my_cd <= 0.01
                        and my_com < 0.48
                        and self._feint_cd == 0
                        and ((self._phrase_tick + self._rhythm_offset) % 3 == 0 or urgent)
                    ):
                        atk_line, atk_zone, lunge_t = self._choose_disengage_attack(opp_line, opp_is_mirror)
                        self._attack_line = atk_line
                        self._attack_zone = atk_zone
                        self._desired_lunge_ticks = min(14, lunge_t)
                        self._lunge_ticks = 0
                        self._feint_cd = 18
                        dx2, dy2, dz2 = self._target_vec(
                            atk_zone, dist, ST_LUNGE_DRIVE, 1.0, atk_line, opp_fw,
                            opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                        )
                        p_lo = -0.44 if atk_zone == "thigh" else -0.36
                        p2, y2 = self._aim_at_rel(dx2, dy2, dz2, atk_line, max_step=0.22, pitch_lo=p_lo)
                        return self._pack(FW_LUNGE, ARM_EXTEND, atk_line, p2, y2)
                else:
                    fw = FW_RETREAT if (can_retreat_clean and dist < 2.34) else FW_IDLE
                    arm = ARM_EXTEND if opp_arm > 0.68 else ARM_NEUTRAL

            return self._pack(fw, arm, line, p, y)

        # ------------------------------------------------------------------
        # 7. ABSENCE-OF-BLADE / NEUTRAL OPPONENT (opp_arm <= 0.50)
        # ------------------------------------------------------------------
        t = self._phrase_tick + self._rhythm_offset
        opp_pos = my_x + dist
        opp_pinned = opp_pos >= 4.7
        opp_retreating = closing_vel < -0.30
        opp_marching = (opp_vx_toward > 0.25 or opp_fw in (ST_STEP_REACH, ST_STEP_CLOSE)) and not opp_retreating

        # High-Line Counter vs Low-Guard Neutral Marcher (e.g. Octave-guard marchers):
        # Strike FIRST over their low guard from 2.18–2.38m BEFORE their lunge trigger, OR
        # pull-short retreat at <=2.28m so their snap-lunge falls short (zero double-touch loops!).
        if opp_is_low_guard and opp_marching and 1.90 <= dist <= 2.38:
            hi_line = LINE_SIXTE if (self._attack_seq % 2 == 0) else LINE_QUARTE
            if (
                2.16 <= dist <= 2.38
                and my_cd <= 0.01
                and my_com < 0.50
                and ((t % 10 < 4) or break_doubles)
            ):
                self._attack_seq += 1
                self._attack_line = hi_line
                self._attack_zone = "torso"
                self._desired_lunge_ticks = 16
                self._lunge_ticks = 0
                if hi_line == LINE_SIXTE:
                    p, y = self._slew_direct(-0.11, -0.28, max_step=0.24)
                else:
                    dx, dy, dz = self._target_vec(
                        "torso", dist, ST_LUNGE_DRIVE, 1.0, hi_line, opp_fw,
                        opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
                    )
                    p, y = self._aim_at_rel(dx, dy, dz, hi_line, max_step=0.24)
                return self._pack(FW_LUNGE, ARM_EXTEND, hi_line, p, y)
            fw = FW_RETREAT if (can_retreat_clean and dist < 2.30) else FW_IDLE
            dx, dy, dz = self._target_vec(
                "torso", dist, my_fw, 1.0, LINE_QUARTE, opp_fw,
                opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
            )
            p, y = self._aim_at_rel(dx, dy, dz, LINE_QUARTE, max_step=0.22)
            return self._pack(fw, ARM_EXTEND, LINE_QUARTE, p, y)

        # Off-Line Anti-March Wall: NEVER walk Neutral-vs-Neutral into <2.12m double-touch zone!
        # Extend in Sixte (22cm outside their Quarte) while holding/micro-retreating!
        if opp_marching and 1.85 <= dist <= 2.14 and not opp_is_mirror:
            wall_line = LINE_SIXTE if opp_line == LINE_QUARTE else LINE_QUARTE
            fw = FW_RETREAT if (can_retreat_clean and dist < 2.08) else FW_IDLE
            dx, dy, dz = self._target_vec(
                "torso", dist, my_fw, 1.0, wall_line, opp_fw,
                opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
            )
            p, y = self._aim_at_rel(dx, dy, dz, wall_line, max_step=0.22)
            return self._pack(fw, ARM_EXTEND, wall_line, p, y)

        # Counter-Time Pre-Retreat Feint Bait against reactive lungers
        if (
            self._bait_cd == 0
            and can_retreat_clean
            and 1.98 <= dist <= 2.28
            and my_com < 0.48
            and not opp_pinned
            and (t % 28 < 3)
        ):
            self._mode = "FEINT_BAIT"
            self._mode_timer = 0
            dx, dy, dz = self._target_vec(
                "torso", dist, my_fw, 0.90, LINE_SIXTE, opp_fw,
                opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
            )
            p, y = self._aim_at_rel(dx, dy, dz, LINE_SIXTE, max_step=0.20)
            return self._pack(FW_RETREAT, ARM_EXTEND, LINE_SIXTE, p, y)

        dx, dy, dz = self._target_vec(
            "torso", dist, my_fw, my_arm, LINE_QUARTE, opp_fw,
            opp_gx_rel, opp_gy_rel, opp_gz_rel, gx_cur, gy_cur, gz_cur,
        )
        p, y = self._aim_at_rel(dx, dy, dz, LINE_QUARTE, max_step=0.18)

        adv_brake = 2.44 if leading else (2.26 if opp_pinned else 2.34)
        if opp_retreating and not opp_pinned:
            fw = FW_ADVANCE if (can_advance_clean and dist > (2.08 if leading else 1.98)) else FW_IDLE
            arm = ARM_EXTEND if dist < 2.20 else ARM_NEUTRAL
        elif dist > adv_brake:
            # Brake advances early (2.44m when leading, 2.34m neutral) so reversal_window clears
            # and can_retreat_clean is READY before opponent Sixte/Quarte snap lunges trigger!
            fw = FW_ADVANCE if (can_advance_clean and (t % 12 < 5 or dist > 2.68)) else FW_IDLE
            arm = ARM_NEUTRAL
        elif dist < 1.62 and can_retreat_clean:
            fw = FW_RETREAT
            arm = ARM_EXTEND
        else:
            if (
                my_cd <= 0.01
                and my_com < 0.50
                and self._attack_cd == 0
                and dist <= 2.28
                and (t % 16 < 4 or opp_pinned or urgent)
            ):
                if self._feint_cd == 0 and not opp_pinned and dist > 1.88:
                    self._mode = "FEINT_LOW"
                    self._mode_timer = 0
                    self._feint_line = LINE_SIXTE if opp_line == LINE_QUARTE else LINE_QUARTE
                    return self._pack(FW_IDLE, ARM_EXTEND, self._feint_line, p, y)
                else:
                    atk_line, atk_zone, lunge_t = self._choose_disengage_attack(opp_line, opp_is_mirror)
                    self._mode = "PRE_LUNGE"
                    self._mode_timer = 0
                    self._attack_line = atk_line
                    self._attack_zone = atk_zone
                    self._desired_lunge_ticks = lunge_t
                    return self._pack(FW_IDLE, ARM_EXTEND, atk_line, p, y)
            fw = FW_ADVANCE if (can_advance_clean and t % 20 < 3 and dist > 2.18) else FW_IDLE
            # Keep point live inside 2.24m so we NEVER get caught 1-tick late by a 2.20m snap lunge!
            arm = ARM_EXTEND if dist < 2.24 else ARM_NEUTRAL

        return self._pack(fw, arm, LINE_QUARTE, p, y)
