"""AresBot — Coach Ares's Pure-Heuristic Olympic Épée Bot (`epee_v1` Grand Prix).

Design Philosophy (Coach Ares):
1. High-Line Linear Arm-Drive Prise de Fer (Quarte -> Sixte & Sixte -> Quarte):
   Exploits `sim-core`'s `arm_drive` bracing and linear wrist-deflection physics by
   driving `guard_line` horizontally across the opponent's extended foible with
   full high-line horizontal reach (`line_y = +0.02`, zero diagonal reach loss)
   and ZERO CoM `swing_instability`. Against extended `Quarte` guards, snaps
   `Quarte -> Sixte` (`+5.0 m/s` outside opposition bind-lunge / bind-flèche);
   against `Sixte` guards, snaps `Sixte -> Quarte` (`-5.0 m/s` inside bind).
2. Early-Brake Counter-Time & Straight-Line Stop-Hit Defense:
   Uses micro-step approach rhythm (`<= 2.62 m` probe window) and exact
   `REVERSAL_MEMORY_SECS` (`0.22 s`) tracking (`0` Planting ticks). Pulls incoming
   lunges short with maximum-reach retreating `Quarte` forearm stop-hits (or
   `Sixte` opposition if unable to retreat against a `Sixte` lunge), stops all
   Flèches with straight `Quarte` reach, and immediately punishes `LungeHold` /
   `Recovering` / `Planting` with instant Lunges (`<= 2.34 m`) or `4.6 m/s`
   Punish Flèches (`2.34–3.05 m`).
3. Compound Flèche Pressure & Close-Quarters Infighting Retraction:
   Launches `4.6 m/s` Flèches for long-range recovery punishes, confirmed Prise de
   Fer binds, and stationary/retreating opponents (`opp_vx >= -0.20`). Immediately
   retracts (`ARM_RETRACT`) inside `1.48 m` so our `0.88 m` blade pulls back onto
   the opponent's chest for clean infighting touches instead of overshooting.
4. Exact 3D Ego-Frame Geometry & CoM Balance Preservation:
   Clamps reconstructed opponent guard coordinates against blade-bend noise, aims
   at solid center-mass torso/forearm elevation, punishes Flick windups immediately,
   and rate-limits wrist deltas (`com_offset_ratio < 0.55`).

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


class AresBot(BaseFencerBot):
    """Coach Ares's pure-heuristic Olympic Épée fencer (`epee_v1`)."""

    name: str = "AresBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "epee"
        self._rng = 0xA4E5_2026_F1E0_0001
        self._reset_bout_state()

    def _reset_bout_state(self) -> None:
        self._tick = 0
        self._exchange_tick = 0
        self._last_phase = 0
        self._prev_dist = 4.0
        self._prev_score_diff = 0.0
        self._consec_doubles = 0

        # Wrist smoothing (keeps CoM swing_instability == 0)
        self._prev_pitch = 0.0
        self._prev_yaw = 0.0

        # Zero-planting reversal memory (REVERSAL_MEMORY_SECS = 0.22s ~ 14 ticks)
        self._adv_mem = 0
        self._ret_mem = 0

        # Lunge & bind state machines
        self._my_lunge_ticks = 0
        self._target_lunge_ticks = 14
        self._attack_line = _LINE_SIXTE

        # High-Line Prise de Fer Bind state machine
        self._bind_stage = 0
        self._bind_timer = 0
        self._bind_prep_line = _LINE_QUARTE
        self._bind_finish_line = _LINE_SIXTE
        self._bind_cd = 0

        # Hand-first pre-lunge trigger
        self._pre_lunge_ticks = 0
        self._pre_lunge_line = _LINE_SIXTE
        self._pre_lunge_fleche = False

        # Bait / probe counter-time timer at 2.22..2.62 m
        self._probe_ticks = 0

        # Phrase rhythm & opponent profiling
        self._phrase_idx = 0
        self._step_period = 24
        self._step_offset = 0
        self._opp_prev_fw = _ST_EN_GARDE
        self._opp_lunge_count = 0
        self._opp_fleche_count = 0
        self._opp_ext_ema = 0.3
        self._opp_quarte_ema = 0.5
        self._opp_retreat_ticks = 0

    def reset(self, side: int = 0, weapon: str = "epee") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._rng = (
            0xA4E5_2026_F1E0_0001 ^ (self._side * 0x9E37_79B9_7F4A_7C15)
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
        self._probe_ticks = 0
        self._opp_retreat_ticks = 0
        r = self._next_rand()
        self._step_period = 20 + int(r * 10.0)
        self._step_offset = int(self._next_rand() * self._step_period)

    def _estimate_my_guard(
        self, my_fw: int, my_arm: float, line: int
    ) -> tuple[float, float, float]:
        """Estimate (x_from_root, y, z) of our sword wrist in ego frame."""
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
        self, line: int, rx: float, ry: float, rz: float,
        pitch_lo: float = -0.34, pitch_hi: float = 0.34,
    ) -> tuple[float, float]:
        """Compute normalized (wrist_pitch, wrist_yaw) from a 3D vector relative to MY guard."""
        _, _, low_bias = _LINE_OFFSETS[line]
        dx = max(rx, 0.28)
        horiz = math.hypot(dx, rz)
        desired_pitch = _clamp(math.atan2(ry, max(horiz, 0.22)), pitch_lo, pitch_hi)
        desired_yaw = _clamp(math.atan2(rz, dx), -0.56, 0.56)
        cmd_p = (desired_pitch - low_bias) / _MAX_WRIST
        cmd_y = desired_yaw / _MAX_WRIST
        return _clamp(cmd_p, -0.95, 0.95), _clamp(cmd_y, -0.95, 0.95)

    def _aim_world(
        self, line: int, my_fw: int, my_arm: float,
        tx: float, ty: float, tz: float,
    ) -> tuple[float, float]:
        """Aim point-on at target (tx, ty, tz) in ego frame (x from my root)."""
        gx, gy, gz = self._estimate_my_guard(my_fw, my_arm, line)
        return self._aim_rel(line, tx - gx, ty - gy, tz - gz)

    def _smooth_wrist(
        self, pitch: float, yaw: float, max_step: float = 0.22
    ) -> tuple[float, float]:
        """Rate-limit wrist deltas so CoM swing_instability remains zero."""
        dp = _clamp(pitch - self._prev_pitch, -max_step, max_step)
        dy = _clamp(yaw - self._prev_yaw, -max_step, max_step)
        p = _clamp(self._prev_pitch + dp, -0.95, 0.95)
        y = _clamp(self._prev_yaw + dy, -0.95, 0.95)
        self._prev_pitch = p
        self._prev_yaw = y
        return p, y

    def _emit(
        self, fw: int, arm: int, line: int, pitch: float, yaw: float,
        max_step: float = 0.22,
    ) -> dict[str, float | int]:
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

        # Unpack 48-float ego observation
        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_vel = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * _PISTE_HALF_LEN
        my_vx = float(obs[3]) * 5.0
        opp_vx = my_vx - closing_vel  # >0 means opponent moving away (retreating)

        my_com = float(obs[4])
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent blade nodes relative to MY guard (ego frame)
        n1_x, n1_y, n1_z = float(obs[30]), float(obs[31]), float(obs[32])
        n2_x, n2_y, n2_z = float(obs[33]), float(obs[34]), float(obs[35])
        n4_x, n4_y, n4_z = float(obs[39]), float(obs[40]), float(obs[41])

        score_diff = float(obs[46]) * 15.0
        phase = int(round(float(obs[47]) * 4.0))

        # Detect touch / halt / reset
        if phase >= 2:
            if self._last_phase < 2:
                if phase == 2:
                    if abs(score_diff - self._prev_score_diff) < 0.25:
                        self._consec_doubles += 1
                    else:
                        self._consec_doubles = 0
                self._prev_score_diff = score_diff
                self._next_phrase()
            self._last_phase = phase
            self._prev_dist = dist
            return self._emit(_FW_IDLE, _ARM_NEUTRAL, _LINE_SIXTE, 0.0, -0.18, 0.16)

        if self._last_phase >= 2 or (dist - self._prev_dist) > 1.25:
            self._next_phrase()
        self._last_phase = phase
        self._prev_dist = dist
        self._exchange_tick += 1

        if self._bind_cd > 0:
            self._bind_cd -= 1

        # Update Zero-Planting Reversal Memory (REVERSAL_MEMORY_SECS = 0.22s ~ 14 ticks)
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if my_vx > 0.15:
                self._adv_mem = 15
                self._ret_mem = 0
            elif my_vx < -0.15:
                self._ret_mem = 15
                self._adv_mem = 0
        else:
            if self._adv_mem > 0:
                self._adv_mem -= 1
            if self._ret_mem > 0:
                self._ret_mem -= 1

        can_retreat_clean = (
            self._adv_mem == 0
            and not (my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and my_vx > 0.05)
        )
        can_advance_clean = (
            self._ret_mem == 0
            and not (my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and my_vx < -0.05)
        )

        # Track own lunge ticks
        if my_fw == _ST_LUNGE_DRIVE:
            self._my_lunge_ticks += 1
        elif my_fw != _ST_LUNGE_HOLD:
            self._my_lunge_ticks = 0

        # Online opponent profiling
        if opp_fw == _ST_LUNGE_DRIVE and self._opp_prev_fw != _ST_LUNGE_DRIVE:
            self._opp_lunge_count += 1
        if opp_fw == _ST_FLECHE and self._opp_prev_fw != _ST_FLECHE:
            self._opp_fleche_count += 1
        self._opp_prev_fw = opp_fw
        self._opp_ext_ema = 0.985 * self._opp_ext_ema + 0.015 * (1.0 if opp_arm > 0.56 else 0.0)
        self._opp_quarte_ema = 0.985 * self._opp_quarte_ema + 0.015 * (1.0 if opp_line == _LINE_QUARTE else 0.0)
        if opp_vx > 0.25:
            self._opp_retreat_ticks += 1
        else:
            self._opp_retreat_ticks = max(0, self._opp_retreat_ticks - 2)

        # Reconstruct opponent bell guard relative to MY guard (clamped against bend noise)
        opp_g_x = _clamp(2.0 * n1_x - n2_x, max(dist - 1.15, 0.15), max(dist - 0.12, 0.35))
        opp_g_y = _clamp(2.0 * n1_y - n2_y, -0.52, 0.42)
        opp_g_z = _clamp(2.0 * n1_z - n2_z, -0.52, 0.52)

        # Calibrated center-mass torso/upper-chest elevation (keeps blade flat for max horizontal reach)
        if opp_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD):
            opp_torso_y = 1.02
            opp_torso_x = max(dist - 0.14, 0.35)
        elif opp_fw == _ST_RECOVERING:
            opp_torso_y = 1.02
            opp_torso_x = max(dist - 0.08, 0.35)
        elif opp_fw == _ST_FLECHE:
            opp_torso_y = 1.09
            opp_torso_x = max(dist - 0.22, 0.35)
        else:
            opp_torso_y = 1.08
            opp_torso_x = max(dist - 0.08, 0.35)

        w_step = 0.15 if my_com > 0.42 else 0.22
        avoid_doubles = (self._consec_doubles >= 1 and score_diff <= 1.5)
        near_rear_wall = my_pos < -5.45
        opp_pos = my_pos + dist  # opponent piste x (+7.0 = opponent's rear wall)
        opp_pinned = opp_pos > 5.25
        opp_is_lunger = self._opp_lunge_count >= 1

        # =====================================================================
        # PRIORITY 0: Active Lunge / Flèche / Recovery Execution + Infighting Retract
        # =====================================================================
        if my_fw == _ST_LUNGE_HOLD:
            arm_c = _ARM_RETRACT if dist < 1.48 else _ARM_EXTEND
            p, y = self._aim_world(self._attack_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            return self._emit(_FW_RECOVER, arm_c, self._attack_line, p, y, w_step)

        if my_fw == _ST_LUNGE_DRIVE:
            if self._my_lunge_ticks >= 4 and opp_vx > 0.30 and dist > 2.26:
                p, y = self._aim_world(self._attack_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_RECOVER, _ARM_EXTEND, self._attack_line, p, y, w_step)
            if self._my_lunge_ticks >= self._target_lunge_ticks:
                p, y = self._aim_world(self._attack_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_RECOVER, _ARM_EXTEND, self._attack_line, p, y, w_step)
            p, y = self._aim_world(self._attack_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            return self._emit(_FW_LUNGE, _ARM_EXTEND, self._attack_line, p, y, w_step)

        if my_fw == _ST_FLECHE:
            p, y = self._aim_world(self._attack_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            return self._emit(_FW_FLECHE, _ARM_EXTEND, self._attack_line, p, y, w_step)

        if my_fw == _ST_RECOVERING:
            arm_c = _ARM_RETRACT if dist < 1.48 else _ARM_EXTEND
            def_line = _LINE_QUARTE
            p, y = self._aim_world(def_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            return self._emit(_FW_IDLE, arm_c, def_line, p, y, w_step)

        # Close-quarters infighting (< 1.48 m): RETRACT arm so our 0.88 m blade hits their chest!
        if dist < 1.48:
            self._bind_stage = 0
            self._pre_lunge_ticks = 0
            p, y = self._aim_world(_LINE_QUARTE, my_fw, 0.0, opp_torso_x, opp_torso_y, 0.0)
            fw = _FW_RETREAT if (can_retreat_clean and not near_rear_wall and dist < 1.10) else _FW_IDLE
            return self._emit(fw, _ARM_RETRACT, _LINE_QUARTE, p, y, w_step)

        # =====================================================================
        # PRIORITY 1: Emergency Defense vs Incoming Flèche & Lunge
        # =====================================================================
        if opp_fw == _ST_FLECHE and dist < 3.60:
            self._bind_stage = 0
            self._pre_lunge_ticks = 0
            self._probe_ticks = 0
            def_line = _LINE_QUARTE  # maximum straight horizontal reach
            p, y = self._aim_world(def_line, my_fw, my_arm, opp_torso_x, 1.09, 0.0)
            fw = _FW_RETREAT if (can_retreat_clean and not near_rear_wall and dist > 1.45) else _FW_IDLE
            return self._emit(fw, _ARM_EXTEND, def_line, p, y, w_step)

        if opp_fw == _ST_LUNGE_DRIVE and dist < 2.95:
            self._bind_stage = 0
            self._pre_lunge_ticks = 0
            self._probe_ticks = 0
            if opp_line in (_LINE_SEPTIME, _LINE_OCTAVE):
                def_line = _LINE_OCTAVE if opp_line == _LINE_OCTAVE else _LINE_SEPTIME
            elif opp_line == _LINE_SIXTE:
                # ALWAYS match Sixte vs Sixte lunges so their outside opposition cannot
                # sweep our Quarte blade offline, and aim straight at their exposed chest!
                def_line = _LINE_SIXTE
            else:
                def_line = _LINE_QUARTE

            if opp_line != _LINE_SIXTE and opp_arm > 0.58 and dist > 1.65:
                # Clamp vertical aim to >= -0.18 m so blade stays flat (cos(pitch) >= 0.98)
                # for maximum horizontal reach into lunging forearm/upper-chest/mask!
                p, y = self._aim_rel(
                    def_line, opp_g_x + 0.14, _clamp(opp_g_y, -0.18, 0.08), opp_g_z,
                    pitch_lo=-0.20, pitch_hi=0.24,
                )
            else:
                p, y = self._aim_world(def_line, my_fw, my_arm, opp_torso_x, 1.04, 0.0)

            fw = _FW_RETREAT if (can_retreat_clean and not near_rear_wall and dist > 1.50) else _FW_IDLE
            return self._emit(fw, _ARM_EXTEND, def_line, p, y, w_step)

        # =====================================================================
        # PRIORITY 2: Instant Punish (Recovering / LungeHold / Planting / Flick Windup)
        # =====================================================================
        if opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING, _ST_PLANTING) and my_cd <= 0.0:
            self._bind_stage = 0
            self._pre_lunge_ticks = 0
            self._probe_ticks = 0
            pun_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
            if dist <= 2.34:
                self._attack_line = pun_line
                self._target_lunge_ticks = 14
                p, y = self._aim_world(pun_line, _ST_LUNGE_DRIVE, 1.0, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_LUNGE, _ARM_EXTEND, pun_line, p, y, w_step)
            if dist <= 3.05 and opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING):
                self._attack_line = pun_line
                p, y = self._aim_world(pun_line, _ST_FLECHE, 1.0, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_FLECHE, _ARM_EXTEND, pun_line, p, y, w_step)

        # Punish Flick windup (tip raised > 0.20 m) or wild lateral swing immediately!
        opp_tip_wild = (n4_y > 0.20 or n4_y < -0.34 or abs(n4_z) > 0.30) and dist <= 2.36
        if opp_tip_wild and my_cd <= 0.0 and my_com < 0.50:
            self._bind_stage = 0
            self._pre_lunge_ticks = 0
            atk_line = _LINE_QUARTE
            self._attack_line = atk_line
            self._target_lunge_ticks = 13
            p, y = self._aim_world(atk_line, _ST_LUNGE_DRIVE, 1.0, opp_torso_x, opp_torso_y, 0.0)
            return self._emit(_FW_LUNGE, _ARM_EXTEND, atk_line, p, y, w_step)

        # =====================================================================
        # PRIORITY 3: High-Line Linear Arm-Drive Prise de Fer Bind & Pre-Lunge
        # =====================================================================
        if self._bind_stage > 0:
            self._bind_timer += 1
            if dist > 2.75 or dist < 1.48 or my_cd > 0.0:
                self._bind_stage = 0
            elif self._bind_stage == 1:
                p, y = self._aim_world(self._bind_prep_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                self._bind_stage = 2
                self._bind_timer = 0
                return self._emit(_FW_IDLE, _ARM_NEUTRAL, self._bind_prep_line, p, y, w_step)
            elif self._bind_stage == 2:
                fl = self._bind_finish_line
                tip_displaced = (abs(n4_z) > 0.22 or abs(n4_y) > 0.22)
                if self._bind_timer >= 2 or (self._bind_timer >= 1 and tip_displaced):
                    self._bind_stage = 0
                    self._bind_cd = 18
                    self._attack_line = fl
                    # NEVER Flèche into an extended point unless tip is visibly displaced!
                    if (tip_displaced or (opp_arm < 0.52 and (dist > 2.22 or opp_vx > 0.25))) and opp_vx >= -0.25:
                        pf, yf = self._aim_world(fl, _ST_FLECHE, 1.0, opp_torso_x, opp_torso_y, 0.0)
                        return self._emit(_FW_FLECHE, _ARM_EXTEND, fl, pf, yf, w_step)
                    self._target_lunge_ticks = 9 if opp_arm > 0.54 else 14
                    pl, yl = self._aim_world(fl, _ST_LUNGE_DRIVE, 1.0, opp_torso_x, opp_torso_y, 0.0)
                    return self._emit(_FW_LUNGE, _ARM_EXTEND, fl, pl, yl, w_step)
                p, y = self._aim_world(fl, my_fw, 1.0, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_IDLE, _ARM_EXTEND, fl, p, y, w_step)

        if self._pre_lunge_ticks > 0:
            self._pre_lunge_ticks -= 1
            pl_line = self._pre_lunge_line
            if dist > 2.65 or my_cd > 0.0:
                self._pre_lunge_ticks = 0
            elif self._pre_lunge_ticks == 0:
                self._attack_line = pl_line
                if (self._pre_lunge_fleche or dist > 2.22 or opp_vx > 0.25) and opp_vx >= -0.20:
                    pf, yf = self._aim_world(pl_line, _ST_FLECHE, 1.0, opp_torso_x, opp_torso_y, 0.0)
                    return self._emit(_FW_FLECHE, _ARM_EXTEND, pl_line, pf, yf, w_step)
                self._target_lunge_ticks = 14
                pl, yl = self._aim_world(pl_line, _ST_LUNGE_DRIVE, 1.0, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_LUNGE, _ARM_EXTEND, pl_line, pl, yl, w_step)
            else:
                p, y = self._aim_world(pl_line, my_fw, 1.0, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_IDLE, _ARM_EXTEND, pl_line, p, y, w_step)

        # =====================================================================
        # PRIORITY 4: Triggering Prise de Fer Binds, Bait-Pull-Short & Compound Attacks
        # =====================================================================
        if dist < 1.72:
            def_line = _LINE_QUARTE
            p, y = self._aim_world(def_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            fw = _FW_RETREAT if (can_retreat_clean and not near_rear_wall) else _FW_IDLE
            return self._emit(fw, _ARM_EXTEND, def_line, p, y, w_step)

        # Zone A: Extended Opponent -> Straight Quarte Forearm Snipe & High-Line Prise de Fer Bind
        if dist <= 2.50 and opp_arm > 0.54:
            self._probe_ticks = 0
            # Snipe protruding forearm in straight Quarte (maximum horizontal reach) while
            # staying ready to retreat-stop-hit any 2.24 m lunge!
            if 2.16 <= dist <= 2.48:
                snipe_line = _LINE_QUARTE if opp_line in (_LINE_QUARTE, _LINE_SEPTIME) else _LINE_SIXTE
                p, y = self._aim_rel(snipe_line, opp_g_x + 0.14, _clamp(opp_g_y - 0.03, -0.32, 0.12), opp_g_z)
                adv_mod = 12 if (opp_vx > 0.15 or opp_pinned) else 16
                if dist > 2.28 and can_advance_clean and (self._exchange_tick % adv_mod < 4):
                    fw = _FW_ADVANCE
                elif dist < 2.20 and can_retreat_clean and not near_rear_wall and not opp_pinned:
                    fw = _FW_RETREAT
                else:
                    fw = _FW_IDLE
                return self._emit(fw, _ARM_EXTEND, snipe_line, p, y, w_step)

            if self._bind_cd == 0 and my_cd <= 0.0 and dist >= 1.88 and dist < 2.16 and (
                not (opp_arm > 0.85 and opp_vx <= 0.15) or (opp_pinned and self._exchange_tick > 180)
            ):
                # High-Line Quarte <-> Sixte (full horizontal reach, zero Octave reach loss)
                if opp_line in (_LINE_QUARTE, _LINE_SEPTIME):
                    self._bind_prep_line = _LINE_QUARTE
                    self._bind_finish_line = _LINE_SIXTE
                else:
                    self._bind_prep_line = _LINE_SIXTE
                    self._bind_finish_line = _LINE_QUARTE

                if my_line == self._bind_prep_line:
                    self._bind_stage = 2
                    self._bind_timer = 1
                    fl = self._bind_finish_line
                    p, y = self._aim_world(fl, my_fw, 1.0, opp_torso_x, opp_torso_y, 0.0)
                    return self._emit(_FW_IDLE, _ARM_EXTEND, fl, p, y, w_step)
                self._bind_stage = 1
                self._bind_timer = 1
                p, y = self._aim_world(self._bind_prep_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_IDLE, _ARM_NEUTRAL, self._bind_prep_line, p, y, w_step)

            def_line = _LINE_QUARTE if opp_line == _LINE_QUARTE else _LINE_SIXTE
            p, y = self._aim_rel(def_line, opp_g_x + 0.14, _clamp(opp_g_y - 0.03, -0.32, 0.12), opp_g_z)
            fw = _FW_RETREAT if (can_retreat_clean and not near_rear_wall and not opp_pinned) else _FW_IDLE
            return self._emit(fw, _ARM_EXTEND, def_line, p, y, w_step)

        # Zone B: Neutral Opponent — True-Range Strike (<= 2.22 m)
        if dist <= 2.22 and opp_arm <= 0.54:
            self._probe_ticks = 0
            if my_cd > 0.0:
                # Lunge on cooldown inside strike range: NEVER fall through to ARM_NEUTRAL!
                p, y = self._aim_world(_LINE_QUARTE, my_fw, 1.0, opp_torso_x, 1.04, 0.0)
                fw = _FW_RETREAT if (can_retreat_clean and not near_rear_wall) else _FW_IDLE
                return self._emit(fw, _ARM_EXTEND, _LINE_QUARTE, p, y, w_step)
            # Against low-line Octave/Septime or Sixte guards, fire straight high-line Quarte
            # (maximum horizontal reach over their dropped guard!); against Quarte, use Sixte.
            if opp_line in (_LINE_OCTAVE, _LINE_SEPTIME, _LINE_SIXTE):
                atk_line = _LINE_QUARTE
            else:
                atk_line = _LINE_SIXTE if (self._opp_quarte_ema > 0.50 or opp_line == _LINE_QUARTE) else _LINE_QUARTE
            self._pre_lunge_ticks = 1
            self._pre_lunge_line = atk_line
            self._pre_lunge_fleche = (opp_vx > 0.22 and not opp_pinned)
            p, y = self._aim_world(atk_line, my_fw, 1.0, opp_torso_x, opp_torso_y, 0.0)
            return self._emit(_FW_IDLE, _ARM_EXTEND, atk_line, p, y, w_step)

        # Zone C: Early-Brake Bait & Live-Point Probe Window (2.22 .. 2.62 m)
        if 2.22 < dist <= 2.62 and opp_arm <= 0.54:
            self._probe_ticks += 1
            # Anti-Turtle Wall-Pinning: if opponent is retreating or pinned at rear wall,
            # march them down steadily instead of stalling in a probe wait!
            if (opp_vx > 0.20 or opp_pinned) and can_advance_clean:
                march_line = _LINE_QUARTE if opp_line in (_LINE_OCTAVE, _LINE_SEPTIME) else _LINE_SIXTE
                arm_m = _ARM_EXTEND if (opp_pinned and dist <= 2.38) else _ARM_NEUTRAL
                p, y = self._aim_world(march_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_ADVANCE, arm_m, march_line, p, y, w_step)

            # Against a closing/lunging opponent inside 2.48 m, hold a LIVE Quarte point
            # (ARM_EXTEND) with clean retreat readiness so we stop-hit their lunge >40 ms early!
            if dist <= 2.48 and (opp_is_lunger or opp_vx < -0.25):
                p, y = self._aim_world(_LINE_QUARTE, my_fw, 1.0, opp_torso_x, 1.02, 0.0)
                return self._emit(_FW_IDLE, _ARM_EXTEND, _LINE_QUARTE, p, y, w_step)

            wait_limit = 16 if opp_is_lunger else 10
            guard_line = _LINE_QUARTE if opp_line in (_LINE_OCTAVE, _LINE_SEPTIME) else (
                _LINE_SIXTE if (self._opp_quarte_ema > 0.45 or opp_line == _LINE_QUARTE) else _LINE_QUARTE
            )

            if self._probe_ticks <= wait_limit:
                arm_cmd = _ARM_EXTEND if (6 <= self._probe_ticks <= 7 and dist > 2.38) else _ARM_NEUTRAL
                p, y = self._aim_world(guard_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_IDLE, arm_cmd, guard_line, p, y, w_step)

            if (
                my_cd <= 0.0
                and dist <= 2.50
                and opp_vx >= -0.20
                and ((self._phrase_idx + self._consec_doubles) % 2 == 1)
            ):
                self._probe_ticks = 0
                self._attack_line = guard_line
                pf, yf = self._aim_world(guard_line, _ST_FLECHE, 1.0, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_FLECHE, _ARM_EXTEND, guard_line, pf, yf, w_step)

            if self._probe_ticks <= wait_limit + 4 and can_advance_clean:
                p, y = self._aim_world(guard_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
                return self._emit(_FW_ADVANCE, _ARM_NEUTRAL, guard_line, p, y, w_step)

            self._probe_ticks = 0
            p, y = self._aim_world(guard_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            return self._emit(_FW_IDLE, _ARM_NEUTRAL, guard_line, p, y, w_step)

        self._probe_ticks = 0

        # Zone D: Steady Wall-March vs Retreating Turtles (> 2.62 m)
        if 2.62 < dist <= 3.10 and opp_arm < 0.50 and self._opp_retreat_ticks >= 10 and can_advance_clean:
            march_line = _LINE_QUARTE if opp_line in (_LINE_OCTAVE, _LINE_SEPTIME) else _LINE_SIXTE
            p, y = self._aim_world(march_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)
            return self._emit(_FW_ADVANCE, _ARM_NEUTRAL, march_line, p, y, w_step)

        # =====================================================================
        # PRIORITY 5: Measure Control & Protected Approach (> 2.62 m)
        # =====================================================================
        guard_line = _LINE_SIXTE if (self._opp_quarte_ema > 0.45 or opp_line == _LINE_QUARTE) else _LINE_QUARTE
        p, y = self._aim_world(guard_line, my_fw, my_arm, opp_torso_x, opp_torso_y, 0.0)

        cycle = (self._exchange_tick + self._step_offset) % self._step_period
        if dist > 3.05:
            fw = _FW_ADVANCE if (can_advance_clean and cycle < int(self._step_period * 0.60)) else _FW_IDLE
        else:
            fw = _FW_ADVANCE if (can_advance_clean and cycle < 4) else _FW_IDLE

        return self._emit(fw, _ARM_NEUTRAL, guard_line, p, y, w_step)
