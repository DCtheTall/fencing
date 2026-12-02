"""SeleneBot — Coach Selene's Pure-Heuristic Olympic Épée Bot (`epee_v1`, 10-segment v1 physics).

Design Philosophy ("Lunar Counter-Time, Smooth-Bind Prise de Fer & Boundary Mastery"):
Synthesized from 3 tactical seeds tuned specifically for v1 breaking physics (`blade_segments=10`,
exact-Jacobian smooth blade-on-blade binds with 2.5x arm-drive bracing, ±7.0 m rear piste-boundary
touch penalty, and FIE 4-4 / 14-14 / Priority double-touch non-increment):

1. Boundary-Safe Zero-Plant French-Grip Counter-Time (Seed 2 Backbone):
   - Exact 15-tick `REVERSAL_MEMORY_SECS` (`0.22 s`) tracking guarantees `0` `Planting` freezes.
   - Hard Rear-Boundary Safety Shield disables retreats below `my_pos < -5.55 m` and shifts to
     active forward counter-opposition below `-6.10 m`, guaranteeing `0` self-OOB losses.
   - Flat Horizontal Reach Discipline (`pitch_lo = -0.18 rad`, `cos(pitch) >= 0.98`) in all
     high-line defense, recovery, and attack states; matching-line counter-opposition (`Sixte` vs
     `Sixte`, `Quarte` vs `Quarte`) defeats deep opposition lunges cleanly.
   - Surgical forearm sniping (`1.98–2.48 m`) with `ARM_NEUTRAL` arm protection out of measure,
     2-tick Hand-Before-Foot Half-Lunge ambushes against truly neutral marchers (`opp_arm <= 0.36`),
     anti-impale cross-line recovery punishes down to `1.65 m`, and `< 1.48 m` `ARM_RETRACT`
     close-quarters infighting.
2. Selective Smooth-Bind Prise de Fer & Active Piste-Edge Push (Seed 1):
   - Exploits v1's smooth zero-bounce steel sliding and `1/(1 + 2.5*arm_drive)` bracing via a
     closed-loop 2-stage `Quarte <-> Sixte` linear arm-drive bind, releasing flat opposition lunges
     or flèches only upon verified physical tip displacement (`|n4_z|`, `|n4_y|`, `opp_tip_vz`).
   - Actively crowds opponents inside their rear warning zone (`opp_pos > 4.60 m`) to force
     free rear-boundary touches (`+7.0 m`) or panic lunges into our counter-time trap.
3. Multi-Line `Septime` Disengage & Online Single-Light Adaptation (Seed 3):
   - Unlocks Hand-Before-Foot `Septime (2)` low-inside thigh lunges against heavy `Sixte`-only
     defenders (`_opp_sixte_ema > 0.52`, `_opp_low_ema < 0.12`).
   - Tracks single-light lunge losses and consecutive doubles online via `obs[46]` across
     `TouchScored` transitions, throttling deep lunges if punished and breaking standoffs/doubles
     dynamically with clock- and score-aware pacing.

Pure Python heuristic ONLY (zero ML/RL/trained weights). Deterministic given `reset()`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade,obs}.rs
_PISTE_HALF_LEN = 7.0
_MAX_WRIST = 0.85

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

# Observed FootworkState codes (fencer.rs)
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


class SeleneBot(BaseFencerBot):
    """Coach Selene's pure-heuristic Olympic Épée fencer for v1 10-segment physics."""

    name: str = "SeleneBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "epee"
        self._rng = 0x5E1E_AE20_26F1_E001
        self._reset_bout_state()

    def _reset_bout_state(self) -> None:
        self._tick = 0
        self._exchange_tick = 0
        self._last_phase = 0
        self._prev_dist = 4.0
        self._prev_score_diff = 0.0
        self._consec_doubles = 0
        self._consec_losses = 0
        self._lunge_loss_count = 0
        self._was_recent_lunge = 0

        # Wrist smoothing (keeps CoM swing_instability == 0)
        self._prev_pitch = 0.0
        self._prev_yaw = 0.0

        # Zero-planting reversal memory (REVERSAL_MEMORY_SECS = 0.22s ~ 14 ticks)
        self._adv_mem = 0
        self._ret_mem = 0

        # Lunge & attack state
        self._my_lunge_ticks = 0
        self._target_lunge_ticks = 14
        self._attack_line = _LINE_SIXTE
        self._attack_zone = "chest"
        self._attack_opp_yaw = 0.0

        # Smooth Prise-de-Fer Bind state machine
        self._bind_stage = 0
        self._bind_timer = 0
        self._bind_prep_line = _LINE_QUARTE
        self._bind_finish_line = _LINE_SIXTE
        self._bind_cd = 0

        # Hand-first prep state
        self._pre_lunge_ticks = 0
        self._pre_lunge_line = _LINE_SIXTE
        self._pre_lunge_fleche = False
        self._pre_lunge_zone = "chest"
        self._pre_lunge_depth = 14
        self._pre_lunge_opp_yaw = 0.0

        # Opponent profiling (sliding-window EMAs)
        self._phrase_idx = 0
        self._step_period = 24
        self._step_offset = 0
        self._opp_prev_fw = _ST_EN_GARDE
        self._opp_lunge_ticks = 0
        self._opp_lunge_ema = 0.0
        self._opp_ext_ema = 0.35
        self._opp_sixte_ema = 0.40
        self._opp_ret_ema = 0.0
        self._opp_low_ema = 0.0
        self._septime_cd = 0
        self._sniper_atk_idx = 0
        self._opp_tip_prev_z = 0.0
        self._opp_tip_prev_y = 0.0

    def reset(self, side: int = 0, weapon: str = "epee") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._rng = (
            0x5E1E_AE20_26F1_E001 ^ (self._side * 0x9E37_79B9_7F4A_7C15)
        ) & 0xFFFF_FFFF_FFFF_FFFF
        self._reset_bout_state()
        self._next_phrase()

    def _next_rand(self) -> float:
        x = (self._rng + 0x9E37_79B9_7F4A_7C15) & 0xFFFF_FFFF_FFFF_FFFF
        self._rng = x
        z = ((x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF_FFFF
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & 0xFFFF_FFFF_FFFF_FFFF
        z = z ^ (z >> 31)
        return (z >> 11) * (1.0 / (1 << 53))

    def _next_phrase(self) -> None:
        self._phrase_idx += 1
        self._exchange_tick = 0
        self._adv_mem = 0
        self._ret_mem = 0
        self._my_lunge_ticks = 0
        self._bind_stage = 0
        self._bind_timer = 0
        self._bind_cd = 0
        self._pre_lunge_ticks = 0
        self._was_recent_lunge = 0
        r = self._next_rand()
        self._step_period = 20 + int(r * 10.0)
        self._step_offset = int(self._next_rand() * self._step_period)

    def _estimate_my_guard(
        self, my_fw: int, my_arm: float, line: int
    ) -> tuple[float, float, float]:
        if my_fw == _ST_LUNGE_DRIVE:
            p = _clamp(self._my_lunge_ticks / 16.8, 0.0, 1.0)
            depth = 1.0 - (1.0 - p) ** 3
            ds = _smoothstep(depth)
            hip_y = 0.84 - 0.38 * ds
            lean = 0.08 + 0.28 * ds
            shoulder_x = 0.50 * math.sin(lean) + 0.17
        elif my_fw == _ST_LUNGE_HOLD:
            hip_y = 0.50
            shoulder_x = 0.34
        elif my_fw == _ST_FLECHE:
            hip_y = 0.78
            shoulder_x = 0.35
        else:
            hip_y = 0.84
            shoulder_x = 0.21

        ly, llat, _ = _LINE_OFFSETS[line]
        wrist_x = shoulder_x + 0.06 + 0.525 * my_arm
        wrist_y = hip_y + 0.49 + ly
        wrist_z = 0.105 + llat
        return wrist_x, wrist_y, wrist_z

    def _aim_rel(
        self,
        line: int,
        rx: float,
        ry: float,
        rz: float,
        pitch_lo: float = -0.18,
        pitch_hi: float = 0.20,
        yaw_bias: float = 0.0,
    ) -> tuple[float, float]:
        _, _, low_bias = _LINE_OFFSETS[line]
        dx = max(rx, 0.28)
        horiz = math.hypot(dx, rz)
        desired_pitch = _clamp(math.atan2(ry, max(horiz, 0.22)), pitch_lo, pitch_hi)
        desired_yaw = _clamp(math.atan2(rz, dx) + yaw_bias, -0.58, 0.58)
        cmd_p = (desired_pitch - low_bias) / _MAX_WRIST
        cmd_y = desired_yaw / _MAX_WRIST
        return _clamp(cmd_p, -0.95, 0.95), _clamp(cmd_y, -0.95, 0.95)

    def _aim_world(
        self,
        line: int,
        my_fw: int,
        my_arm: float,
        tx: float,
        ty: float,
        tz: float,
        pitch_lo: float = -0.18,
        pitch_hi: float = 0.20,
        yaw_bias: float = 0.0,
    ) -> tuple[float, float]:
        gx, gy, gz = self._estimate_my_guard(my_fw, my_arm, line)
        return self._aim_rel(line, tx - gx, ty - gy, tz - gz, pitch_lo, pitch_hi, yaw_bias)

    def _smooth_wrist(
        self, pitch: float, yaw: float, max_step: float = 0.22
    ) -> tuple[float, float]:
        dp = _clamp(pitch - self._prev_pitch, -max_step, max_step)
        dy = _clamp(yaw - self._prev_yaw, -max_step, max_step)
        p = _clamp(self._prev_pitch + dp, -0.95, 0.95)
        y = _clamp(self._prev_yaw + dy, -0.95, 0.95)
        self._prev_pitch = p
        self._prev_yaw = y
        return p, y

    def _emit(
        self,
        fw: int,
        arm: int,
        line: int,
        pitch: float,
        yaw: float,
        max_step: float = 0.22,
    ) -> dict[str, float | int]:
        if fw == _FW_ADVANCE:
            self._adv_mem = max(self._adv_mem, 15)
        elif fw == _FW_RETREAT:
            self._ret_mem = max(self._ret_mem, 15)
        p, y = self._smooth_wrist(pitch, yaw, max_step)
        return {
            "footwork": int(fw),
            "arm": int(arm),
            "line": int(line),
            "wrist_pitch": float(p),
            "wrist_yaw": float(y),
        }

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1

        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_vel = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * _PISTE_HALF_LEN
        opp_pos = my_pos + dist
        my_vx = float(obs[3]) * 5.0
        opp_vx = my_vx - closing_vel  # >0 = opponent retreating, <0 = opponent advancing

        my_com = float(obs[4])
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_com = float(obs[9])
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent blade nodes relative to MY guard
        n1_x, n1_y, n1_z = float(obs[30]), float(obs[31]), float(obs[32])
        n2_x, n2_y, n2_z = float(obs[33]), float(obs[34]), float(obs[35])
        n4_x, n4_y, n4_z = float(obs[39]), float(obs[40]), float(obs[41])

        clock_norm = float(obs[45])
        score_diff = float(obs[46]) * 15.0
        phase = int(round(float(obs[47]) * 4.0))

        # Handle non-active phases (TouchScored / Halt / MatchOver)
        if phase >= 2:
            if self._last_phase < 2:
                if phase == 2:
                    delta = score_diff - self._prev_score_diff
                    if abs(delta) < 0.25:
                        self._consec_doubles += 1
                    elif delta < -0.5:
                        self._consec_doubles = 0
                        self._consec_losses += 1
                        if self._was_recent_lunge > 0:
                            self._lunge_loss_count += 1
                    else:
                        self._consec_doubles = 0
                        self._consec_losses = 0
                        if self._lunge_loss_count > 0:
                            self._lunge_loss_count -= 1
                self._prev_score_diff = score_diff
                self._next_phrase()
            self._last_phase = phase
            self._prev_dist = dist
            return self._emit(_FW_IDLE, _ARM_NEUTRAL, _LINE_SIXTE, 0.0, -0.16, 0.16)

        if self._last_phase >= 2 or (dist - self._prev_dist) > 1.25:
            self._next_phrase()
        self._last_phase = phase
        self._prev_dist = dist
        self._exchange_tick += 1

        # Decay timers
        if self._bind_cd > 0:
            self._bind_cd -= 1
        if self._septime_cd > 0:
            self._septime_cd -= 1
        if self._was_recent_lunge > 0:
            self._was_recent_lunge -= 1

        # Track zero-plant reversal memory (REVERSAL_MEMORY_SECS = 0.22 s -> 15 ticks)
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if my_vx > 0.15:
                self._adv_mem = 15
            elif my_vx < -0.15:
                self._ret_mem = 15
        else:
            if self._adv_mem > 0:
                self._adv_mem -= 1
            if self._ret_mem > 0:
                self._ret_mem -= 1

        if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD, _ST_RECOVERING):
            self._was_recent_lunge = 28

        if my_fw == _ST_LUNGE_DRIVE:
            self._my_lunge_ticks += 1
        else:
            self._my_lunge_ticks = 0

        if opp_fw == _ST_LUNGE_DRIVE:
            self._opp_lunge_ticks += 1
        else:
            self._opp_lunge_ticks = 0

        # Online sliding-window opponent profiling
        a = 0.012
        self._opp_lunge_ema = (1.0 - a) * self._opp_lunge_ema + a * (
            1.0 if opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE) else 0.0
        )
        self._opp_ext_ema = (1.0 - a) * self._opp_ext_ema + a * (
            1.0 if opp_arm > 0.55 else 0.0
        )
        self._opp_sixte_ema = (1.0 - a) * self._opp_sixte_ema + a * (
            1.0 if opp_line == _LINE_SIXTE else 0.0
        )
        self._opp_ret_ema = (1.0 - a) * self._opp_ret_ema + a * (
            1.0 if opp_vx > 0.35 else 0.0
        )
        self._opp_low_ema = (1.0 - a) * self._opp_low_ema + a * (
            1.0 if opp_line in (_LINE_SEPTIME, _LINE_OCTAVE) else 0.0
        )
        self._opp_prev_fw = opp_fw

        # Opponent blade tip velocity / displacement
        opp_tip_vz = (n4_z - self._opp_tip_prev_z) * 60.0
        self._opp_tip_prev_z = n4_z
        self._opp_tip_prev_y = n4_y

        # Rear-boundary safety & opponent cornering (v1 ±7.0 m penalty!)
        near_own_rear = my_pos < -5.55
        critical_own_rear = my_pos < -6.10
        opp_in_warning = opp_pos > 4.65
        opp_at_edge = opp_pos > 5.35

        can_retreat = (self._adv_mem == 0) and (not near_own_rear)
        can_advance = self._ret_mem == 0

        # Reconstruct opponent guard & body targets in ego frame
        est_gx = _clamp(2.0 * n1_x - n2_x, max(0.25, dist - 1.55), dist - 0.10)
        est_gy = _clamp(2.0 * n1_y - n2_y, -0.35, 0.35)
        est_gz = _clamp(2.0 * n1_z - n2_z, -0.45, 0.45)

        if opp_fw == _ST_LUNGE_DRIVE:
            op = _clamp(self._opp_lunge_ticks / 16.8, 0.0, 1.0)
            ods = _smoothstep(1.0 - (1.0 - op) ** 3)
            opp_torso_x = dist - 0.16 * ods
            opp_torso_y = 1.16 - 0.30 * ods
        elif opp_fw == _ST_LUNGE_HOLD:
            opp_torso_x = dist - 0.14
            opp_torso_y = 0.90
        elif opp_fw == _ST_RECOVERING:
            opp_torso_x = dist - 0.04
            opp_torso_y = 1.04
        elif opp_fw == _ST_FLECHE:
            opp_torso_x = dist - 0.18
            opp_torso_y = 1.12
        else:
            opp_torso_x = dist
            opp_torso_y = 1.18

        opp_thigh_x = max(0.35, dist - 0.26)
        opp_thigh_y = 0.64

        opp_extended = opp_arm > 0.44
        opp_high_line = opp_line in (_LINE_QUARTE, _LINE_SIXTE)
        tip_displaced = (
            abs(n4_z) > 0.19
            or abs(n4_y) > 0.20
            or abs(opp_tip_vz) > 1.8
            or opp_arm < 0.52
        )
        standoff = self._exchange_tick > (100 if score_diff < 0.0 else 130)
        need_initiative = standoff or (score_diff < 0.0) or (clock_norm < 0.20 and score_diff <= 0.0)
        suppress_deep_lunges = self._lunge_loss_count >= 2
        opp_is_quarte_sniper = (
            self._tick > 60
            and self._opp_lunge_ema < 0.015
            and self._opp_sixte_ema < 0.28
        )

        # =====================================================================
        # PRIORITY 0: Close-quarters infighting (< 1.48 m) -> ARM_RETRACT
        # =====================================================================
        if dist < 1.48:
            infight_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            p, y = self._aim_world(
                infight_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.20, 0.20
            )
            fw = _FW_RETREAT if (can_retreat and my_fw not in (_ST_LUNGE_DRIVE, _ST_FLECHE)) else _FW_IDLE
            if my_fw == _ST_LUNGE_HOLD:
                fw = _FW_RECOVER
            return self._emit(fw, _ARM_RETRACT, infight_line, p, y, 0.22)

        # =====================================================================
        # PRIORITY 1: Active Self-Lunge / Flèche / Recovery Completion
        # =====================================================================
        if my_fw == _ST_LUNGE_DRIVE:
            arm_cmd = _ARM_RETRACT if dist < 1.52 else _ARM_EXTEND
            if self._attack_zone == "thigh" and self._attack_line in (_LINE_SEPTIME, _LINE_OCTAVE):
                p, y = self._aim_world(
                    self._attack_line, my_fw, my_arm, opp_thigh_x, opp_thigh_y, 0.0, -0.34, 0.12
                )
            else:
                p, y = self._aim_world(
                    self._attack_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0,
                    -0.18, 0.18, self._attack_opp_yaw
                )
            if self._my_lunge_ticks >= self._target_lunge_ticks:
                return self._emit(_FW_RECOVER, arm_cmd, self._attack_line, p, y, 0.22)
            return self._emit(_FW_LUNGE, arm_cmd, self._attack_line, p, y, 0.22)

        if my_fw == _ST_LUNGE_HOLD:
            arm_cmd = _ARM_RETRACT if dist < 1.52 else _ARM_EXTEND
            def_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            p, y = self._aim_world(
                def_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.18, 0.18
            )
            return self._emit(_FW_RECOVER, arm_cmd, def_line, p, y, 0.22)

        if my_fw == _ST_FLECHE:
            arm_cmd = _ARM_RETRACT if dist < 1.50 else _ARM_EXTEND
            p, y = self._aim_world(
                self._attack_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0,
                -0.18, 0.18, self._attack_opp_yaw
            )
            return self._emit(_FW_IDLE, arm_cmd, self._attack_line, p, y, 0.22)

        if my_fw == _ST_RECOVERING:
            def_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            p, y = self._aim_world(
                def_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.18, 0.18
            )
            return self._emit(_FW_IDLE, _ARM_EXTEND, def_line, p, y, 0.22)

        # =====================================================================
        # PRIORITY 2: Active Defense vs Incoming Lunge / Flèche
        # =====================================================================
        if opp_fw == _ST_FLECHE and dist < 3.25:
            def_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            p, y = self._aim_world(
                def_line, my_fw, my_arm, opp_torso_x, max(opp_torso_y, 1.04), 0.0, -0.10, 0.16
            )
            fw = _FW_RETREAT if (can_retreat and dist > 1.72) else _FW_IDLE
            return self._emit(fw, _ARM_EXTEND, def_line, p, y, 0.22)

        if opp_fw == _ST_LUNGE_DRIVE and dist < 2.95:
            if opp_line == _LINE_SIXTE:
                def_line = _LINE_SIXTE
            elif opp_line in (_LINE_SEPTIME, _LINE_OCTAVE):
                def_line = _LINE_OCTAVE if opp_line == _LINE_OCTAVE else _LINE_SEPTIME
            else:
                def_line = _LINE_QUARTE

            p_lo = -0.30 if def_line in (_LINE_SEPTIME, _LINE_OCTAVE) else -0.10
            p, y = self._aim_world(
                def_line, my_fw, my_arm, opp_torso_x, max(opp_torso_y, 1.02), 0.0, p_lo, 0.16
            )
            fw = _FW_RETREAT if (can_retreat and dist > 1.65) else _FW_IDLE
            return self._emit(fw, _ARM_EXTEND, def_line, p, y, 0.22)

        # =====================================================================
        # PRIORITY 3: Instant Recovery / Planting / Off-Balance Punish
        # =====================================================================
        opp_vulnerable = (
            opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING, _ST_PLANTING)
            or opp_com > 0.62
        )
        if opp_vulnerable and my_cd <= 0.02 and dist < 3.05:
            if opp_arm > 0.65:
                punish_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
                if opp_fw == _ST_PLANTING and dist < 2.05:
                    p, y = self._aim_rel(
                        punish_line, est_gx + 0.14, max(est_gy, -0.14), est_gz, -0.18, 0.18
                    )
                    return self._emit(_FW_IDLE, _ARM_EXTEND, punish_line, p, y, 0.22)
                if 1.65 <= dist <= 2.48:
                    self._attack_line = punish_line
                    self._attack_zone = "chest"
                    self._attack_opp_yaw = -0.06 if punish_line == _LINE_SIXTE else 0.05
                    self._target_lunge_ticks = 11 if dist < 2.05 else 15
                    p, y = self._aim_world(
                        punish_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0,
                        -0.18, 0.18, self._attack_opp_yaw
                    )
                    return self._emit(_FW_LUNGE, _ARM_EXTEND, punish_line, p, y, 0.22)
            else:
                punish_line = _LINE_QUARTE if opp_line != _LINE_QUARTE else _LINE_SIXTE
                if dist <= 2.48:
                    self._attack_line = punish_line
                    self._attack_zone = "chest"
                    self._attack_opp_yaw = 0.0
                    self._target_lunge_ticks = 11 if dist < 2.00 else 15
                    p, y = self._aim_world(
                        punish_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.18, 0.18
                    )
                    return self._emit(_FW_LUNGE, _ARM_EXTEND, punish_line, p, y, 0.22)
                elif dist <= 2.95 and opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING):
                    self._attack_line = punish_line
                    self._attack_zone = "chest"
                    self._attack_opp_yaw = 0.0
                    p, y = self._aim_world(
                        punish_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.18, 0.18
                    )
                    return self._emit(_FW_FLECHE, _ARM_EXTEND, punish_line, p, y, 0.22)

        # =====================================================================
        # PRIORITY 4: Active Pre-Lunge & Smooth-Bind State Machines
        # =====================================================================
        if self._pre_lunge_ticks > 0:
            self._pre_lunge_ticks -= 1
            if self._pre_lunge_zone == "thigh":
                p, y = self._aim_world(
                    self._pre_lunge_line, my_fw, my_arm, opp_thigh_x, opp_thigh_y, 0.0, -0.34, 0.12
                )
            else:
                p, y = self._aim_world(
                    self._pre_lunge_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0,
                    -0.18, 0.18, self._pre_lunge_opp_yaw
                )
            # Abort half-lunge ambush if opponent snapped their arm out during our prep!
            if (
                self._pre_lunge_zone == "chest"
                and self._pre_lunge_depth <= 8
                and opp_arm > 0.62
                and dist > 1.95
            ):
                self._pre_lunge_ticks = 0
                return self._emit(_FW_IDLE, _ARM_EXTEND, self._pre_lunge_line, p, y, 0.22)

            if self._pre_lunge_ticks == 0 and dist < 2.75:
                self._attack_line = self._pre_lunge_line
                self._attack_zone = self._pre_lunge_zone
                self._attack_opp_yaw = self._pre_lunge_opp_yaw
                self._target_lunge_ticks = self._pre_lunge_depth
                fw_go = _FW_FLECHE if self._pre_lunge_fleche else _FW_LUNGE
                return self._emit(fw_go, _ARM_EXTEND, self._pre_lunge_line, p, y, 0.22)
            return self._emit(_FW_IDLE, _ARM_EXTEND, self._pre_lunge_line, p, y, 0.22)

        if self._bind_stage > 0:
            self._bind_timer += 1
            if dist > 2.78 or self._bind_timer > 10:
                self._bind_stage = 0
                self._bind_timer = 0
                self._bind_cd = 20
            elif self._bind_stage == 1:
                p, y = self._aim_world(
                    self._bind_prep_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.18, 0.18
                )
                if self._bind_timer >= 2:
                    self._bind_stage = 2
                    self._bind_timer = 0
                # Never walk with extended arm into a stationary arm=1.00 point during stage 1!
                fw_b = _FW_ADVANCE if (can_advance and dist > 2.22 and opp_arm < 0.65) else _FW_IDLE
                return self._emit(fw_b, _ARM_EXTEND, self._bind_prep_line, p, y, 0.22)
            elif self._bind_stage == 2:
                yaw_b = -0.07 if self._bind_finish_line == _LINE_SIXTE else 0.06
                p, y = self._aim_world(
                    self._bind_finish_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0,
                    -0.18, 0.18, yaw_b
                )
                if self._bind_timer >= 2 and tip_displaced:
                    self._bind_stage = 0
                    self._bind_timer = 0
                    self._bind_cd = 26
                    self._attack_line = self._bind_finish_line
                    self._attack_zone = "chest"
                    self._attack_opp_yaw = yaw_b
                    self._target_lunge_ticks = 14
                    use_fleche = (
                        2.08 <= dist <= 2.62
                        and opp_vx >= -0.20
                        and (opp_arm < 0.68 or abs(n4_z) > 0.24 or opp_line in (_LINE_SEPTIME, _LINE_OCTAVE))
                        and (suppress_deep_lunges or self._consec_doubles >= 1 or opp_in_warning)
                    )
                    fw_go = _FW_FLECHE if use_fleche else _FW_LUNGE
                    return self._emit(fw_go, _ARM_EXTEND, self._bind_finish_line, p, y, 0.22)
                if self._bind_timer >= 5:
                    # Verified-displacement abort: opponent point never moved off-axis -> don't impale!
                    self._bind_stage = 0
                    self._bind_timer = 0
                    self._bind_cd = 24
                    fw_ab = _FW_RETREAT if can_retreat else _FW_IDLE
                    return self._emit(fw_ab, _ARM_EXTEND, self._bind_finish_line, p, y, 0.22)
                return self._emit(_FW_IDLE, _ARM_EXTEND, self._bind_finish_line, p, y, 0.22)

        # =====================================================================
        # PRIORITY 5: Critical Rear-Boundary Survival (my_pos < -6.10 m)
        # =====================================================================
        if critical_own_rear and dist < 2.65:
            esc_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
            p, y = self._aim_world(
                esc_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.18, 0.18
            )
            if my_cd <= 0.02 and dist < 2.35 and opp_arm < 0.62:
                self._attack_line = esc_line
                self._attack_zone = "chest"
                self._attack_opp_yaw = 0.0
                self._target_lunge_ticks = 12
                return self._emit(_FW_LUNGE, _ARM_EXTEND, esc_line, p, y, 0.22)
            fw_esc = _FW_ADVANCE if (can_advance and dist > 2.05) else _FW_IDLE
            return self._emit(fw_esc, _ARM_EXTEND, esc_line, p, y, 0.22)

        # =====================================================================
        # PRIORITY 6: Strike-Range Counter-Time, Multi-Line Disengage & Smooth Binds
        # =====================================================================
        if dist < 2.54:
            # 6A. 2-Tick Hand-Before-Foot Half-Lunge Ambush vs TRULY Neutral Marcher
            if (
                opp_arm <= 0.36
                and opp_vx < -0.25
                and 1.88 <= dist <= 2.42
                and my_cd <= 0.02
                and not suppress_deep_lunges
                and score_diff < 3.0
            ):
                ambush_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
                self._pre_lunge_ticks = 2
                self._pre_lunge_line = ambush_line
                self._pre_lunge_fleche = False
                self._pre_lunge_zone = "chest"
                self._pre_lunge_depth = 7
                self._pre_lunge_opp_yaw = -0.06 if ambush_line == _LINE_SIXTE else 0.05
                p, y = self._aim_world(
                    ambush_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0,
                    -0.18, 0.18, self._pre_lunge_opp_yaw
                )
                return self._emit(_FW_IDLE, _ARM_EXTEND, ambush_line, p, y, 0.22)

            # 6A2. Anti-Sniper Deep Sixte Opposition / Octave Thigh Disengage vs Pure Quarte Non-Lungers
            if (
                my_cd <= 0.02
                and not suppress_deep_lunges
                and opp_is_quarte_sniper
                and opp_line == _LINE_QUARTE
                and (score_diff <= 0.0 or standoff)
                and 1.94 <= dist <= 2.40
                and opp_vx >= -0.20
                and self._exchange_tick > 35
                and (self._exchange_tick % 40 < 8)
            ):
                # Against a locked-out arm>=0.72 Quarte stall with 0% low defense, duck underneath
                # with Octave (3) low-outside thigh lunge; otherwise alternate Sixte / Octave.
                self._sniper_atk_idx += 1
                use_low = (self._opp_low_ema < 0.04) and (
                    opp_arm >= 0.72 or (self._sniper_atk_idx % 2 == 0)
                )
                if use_low:
                    self._pre_lunge_ticks = 1
                    self._pre_lunge_line = _LINE_OCTAVE
                    self._pre_lunge_fleche = False
                    self._pre_lunge_zone = "thigh"
                    self._pre_lunge_depth = 13
                    self._pre_lunge_opp_yaw = 0.0
                    p, y = self._aim_world(
                        _LINE_QUARTE, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.14, 0.16
                    )
                    return self._emit(_FW_IDLE, _ARM_EXTEND, _LINE_QUARTE, p, y, 0.22)
                elif opp_arm < 0.72:
                    self._pre_lunge_ticks = 2
                    self._pre_lunge_line = _LINE_SIXTE
                    self._pre_lunge_fleche = False
                    self._pre_lunge_zone = "chest"
                    self._pre_lunge_depth = 15
                    self._pre_lunge_opp_yaw = -0.09
                    p, y = self._aim_world(
                        _LINE_SIXTE, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0,
                        -0.14, 0.16, -0.09
                    )
                    return self._emit(_FW_IDLE, _ARM_EXTEND, _LINE_SIXTE, p, y, 0.22)

            # 6B. Multi-Line Septime Thigh Disengage vs Heavy Sixte-Only Defenders (0% low defense)
            if (
                my_cd <= 0.02
                and self._septime_cd == 0
                and not suppress_deep_lunges
                and self._opp_sixte_ema > 0.62
                and self._opp_low_ema < 0.04
                and 1.86 <= dist <= 2.38
                and (need_initiative or self._consec_doubles >= 1 or (opp_extended and opp_vx >= -0.15 and self._exchange_tick > 85))
                and (self._exchange_tick % 55 < 10)
            ):
                self._septime_cd = 65
                self._pre_lunge_ticks = 1
                self._pre_lunge_line = _LINE_SEPTIME
                self._pre_lunge_fleche = False
                self._pre_lunge_zone = "thigh"
                self._pre_lunge_depth = 12
                self._pre_lunge_opp_yaw = 0.0
                p, y = self._aim_world(
                    _LINE_SIXTE, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.18, 0.18
                )
                return self._emit(_FW_IDLE, _ARM_EXTEND, _LINE_SIXTE, p, y, 0.22)

            # 6C. Selective Smooth-Bind Prise de Fer (Standoff / Double Breaker / Warning Zone)
            if (
                opp_extended
                and opp_high_line
                and self._bind_cd == 0
                and my_cd <= 0.02
                and 1.94 <= dist <= 2.46
                and opp_vx >= -0.20
                and (need_initiative or self._consec_doubles >= 1 or opp_in_warning)
            ):
                self._bind_stage = 1
                self._bind_timer = 0
                self._bind_prep_line = opp_line
                self._bind_finish_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
                p, y = self._aim_world(
                    self._bind_prep_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.18, 0.18
                )
                return self._emit(_FW_IDLE, _ARM_EXTEND, self._bind_prep_line, p, y, 0.22)

            # 6D. Surgical Forearm Sniping vs Extended Opponent (with double-touch symmetry break!)
            if opp_extended:
                # Break 2.40..2.54 m arm=1.00 clock-stalls by stepping in safely with ARM_NEUTRAL!
                if dist > 2.40 and (standoff or score_diff < 0.0 or clock_norm < 0.25) and can_advance:
                    return self._emit(_FW_ADVANCE, _ARM_NEUTRAL, _LINE_SIXTE, 0.0, -0.18, 0.20)
                if self._consec_doubles >= 1 and opp_line == _LINE_QUARTE:
                    snipe_line = _LINE_SIXTE
                else:
                    snipe_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
                p, y = self._aim_rel(
                    snipe_line, est_gx + 0.14, _clamp(est_gy, -0.14, 0.16), est_gz, -0.10, 0.16
                )
                if (opp_vx < -0.10 or self._consec_doubles >= 1) and can_retreat and dist < 2.42 and not opp_in_warning:
                    fw_s = _FW_RETREAT
                elif opp_in_warning and can_advance and dist > 2.08 and opp_arm < 0.62:
                    fw_s = _FW_ADVANCE
                else:
                    fw_s = _FW_IDLE
                return self._emit(fw_s, _ARM_EXTEND, snipe_line, p, y, 0.22)

            # 6E. Close Neutral Standoff (< 2.20 m) -> Live Point!
            if dist < 2.20:
                hold_line = _LINE_SIXTE if self._opp_sixte_ema > 0.55 else _LINE_QUARTE
                p, y = self._aim_world(
                    hold_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.18, 0.18
                )
                if (opp_in_warning or standoff) and can_advance and dist > 1.98:
                    fw_c = _FW_ADVANCE
                elif opp_vx < -0.20 and can_retreat:
                    fw_c = _FW_RETREAT
                else:
                    fw_c = _FW_IDLE
                return self._emit(fw_c, _ARM_EXTEND, hold_line, p, y, 0.22)

        # =====================================================================
        # PRIORITY 7: Out-of-Measure Footwork, Piste-Edge Push & Absence-of-Blade
        # =====================================================================
        pref_line = _LINE_SIXTE if (self._phrase_idx % 2 == 0) else _LINE_QUARTE
        p, y = self._aim_world(
            pref_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0, -0.18, 0.18
        )

        if opp_at_edge:
            target_dist = 2.06
            arm_out = _ARM_EXTEND if dist < 2.75 else _ARM_NEUTRAL
        elif opp_in_warning:
            target_dist = 2.18
            arm_out = _ARM_EXTEND if dist < 2.68 else _ARM_NEUTRAL
        elif standoff or (clock_norm < 0.20 and score_diff <= 0.0):
            target_dist = 2.24
            arm_out = _ARM_EXTEND if (dist < 2.72 and opp_extended) else _ARM_NEUTRAL
        elif opp_is_quarte_sniper:
            target_dist = 2.44 if score_diff > 0.0 else 2.28
            arm_out = _ARM_EXTEND if ((dist < 2.68 and opp_extended) or (dist < 2.60 and opp_vx < -0.22)) else _ARM_NEUTRAL
        elif score_diff < 0.0:
            target_dist = 2.38
            arm_out = _ARM_EXTEND if ((dist < 2.78 and opp_extended) or (dist < 2.62 and opp_vx < -0.22)) else _ARM_NEUTRAL
        else:
            # French-grip micro-measure: early-brake at 2.52 m so _adv_mem clears!
            target_dist = 2.52
            arm_out = _ARM_EXTEND if ((dist < 2.78 and opp_extended) or (dist < 2.62 and opp_vx < -0.22)) else _ARM_NEUTRAL

        # Early-brake anti-march guard: never advance into a marching opponent inside 3.00 m
        # so _adv_mem stays 0 and pull-short retreats are 100% ready!
        opp_marching_in = (opp_vx < -0.15) and (dist < 3.00) and (not opp_at_edge)
        in_step_window = ((self._exchange_tick + self._step_offset) % self._step_period) < 7
        if dist > target_dist + 0.14 and can_advance and not opp_marching_in:
            if dist > 3.05 or in_step_window or opp_in_warning or standoff or opp_is_quarte_sniper:
                # Anti-walk-in forearm protection: NEVER advance with extended arm straight into
                # a stationary extended point at 2.25..2.75 m (their stationary tip triggers first!)
                adv_arm = _ARM_NEUTRAL if (opp_arm > 0.62 and dist >= 2.22) else arm_out
                return self._emit(_FW_ADVANCE, adv_arm, pref_line, p, y, 0.18)
        elif dist < target_dist - 0.18 and can_retreat and not opp_in_warning and not standoff:
            return self._emit(_FW_RETREAT, arm_out, pref_line, p, y, 0.18)

        return self._emit(_FW_IDLE, arm_out, pref_line, p, y, 0.18)
