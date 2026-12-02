"""HephaestusBot — Coach Hephaestus's Olympic Épée Heuristic Bot for epee_v1 (v3).

Design Philosophy ("The Forge"):
1. 4-Line Opposition Fortress:
   - Separates true low-line attacks (Septime/Octave) from normal lunge hip-drop
     so we never drop high-line guard during a high-line lunge.
   - Matches incoming attack lines (Quarte, Sixte, Septime, Octave) with 3D
     point-on geometric opposition, reach-preserving pitch clamps, and zero-plant
     footwork (never counter-lunging blindly into incoming lunges).
2. Active Linear-Drive Blade-Beat Ripostes ("Anvil & Hammer"):
   - Exploits sim-core's `arm_drive` linear impulse and forte-beats-foible leverage
     (`collision.rs`): extends on the opposite side of an extended opponent's
     blade at overlap distance (`1.92–2.34 m`), then snaps `guard_line` across
     their foible (`Sixte -> Quarte` or `Quarte -> Sixte`, 0 CoM swing penalty,
     up to ~0.70 m lateral deflection!).
   - True Olympic beat-and-check discipline: ONLY launches the follow-up lunge
     when `obs[30..42]` confirms physical blade deflection (`|opp_tip_z| > 0.22`
     or `|tip_dz| > 0.08`).
3. Reach-Parity Forearm Sniping & Safe Recovery Punishing:
   - Never lunges blindly into an undeflected extended point (even during
     opponent `Recovering`/`LungeHold` if `opp_arm >= 0.72`!).
   - Snipes extended forearms (`2.04–2.42 m`) by targeting `+0.16 m` behind the
     reconstructed bell guard (`2*n1 - n2`) while micro-retreating on closing.
4. Piste-Edge Wall Pinning & Zero-Planting Discipline:
   - Herds retreating/passive opponents to their rear edge (`opp_x > 4.6 m`),
     neutralizing pull-short defense before launching Hand-Before-Foot 4-line
     attacks (`Sixte`/`Octave`/`Quarte`) and wall-pin flèches.
   - Strictly enforces `REVERSAL_MEMORY_SECS` (`0.22 s`) across all modes.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants (crates/sim-core/src/{fencer,blade}.rs)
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
_LINE_QUARTE = 0   # High inside  (y=+0.02, lat=-0.15, low_bias=+0.04)
_LINE_SIXTE = 1    # High outside (y=+0.02, lat=+0.16, low_bias=+0.04)
_LINE_SEPTIME = 2  # Low inside   (y=-0.34, lat=-0.16, low_bias=-0.14)
_LINE_OCTAVE = 3   # Low outside  (y=-0.34, lat=+0.18, low_bias=-0.14)

# Observed FootworkState codes (obs[5]*7, obs[10]*7)
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7

# Exact shoulder-relative guard offsets: (line_y, line_lat, low_line_pitch_bias)
_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),    # 0: Quarte
    (0.02, 0.16, 0.04),     # 1: Sixte
    (-0.34, -0.16, -0.14),  # 2: Septime
    (-0.34, 0.18, -0.14),   # 3: Octave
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


class HephaestusBot(BaseFencerBot):
    """Coach Hephaestus's pure-heuristic Olympic Épée fencer."""

    name: str = "HephaestusBot"

    def __init__(self) -> None:
        self._side: int = 0
        self._weapon: str = "epee"
        self._seed: int = 0
        self._rng: int = 0xD1B54A32D192ED03
        self._reset_bout_state()

    def _reset_bout_state(self) -> None:
        self._tick: int = 0
        self._exchange_tick: int = 0
        self._last_phase: int = 0
        self._prev_score_diff: int = 0

        # Touch outcome & online adaptation
        self._consec_doubles: int = 0
        self._consec_losses: int = 0
        self._tactic_rotate: int = 0

        # Sliding-window opponent archetype profiling
        self._prev_opp_fw: int = _ST_EN_GARDE
        self._opp_lunge_ema: float = 0.0
        self._opp_ext_ema: float = 0.0
        self._opp_quarte_ema: float = 0.5
        self._opp_total_lunges: int = 0
        self._active_ticks: int = 0

        # Zero-plant footwork reversal memory (REVERSAL_MEMORY_SECS = 0.22s ~ 14 ticks)
        self._adv_mem: int = 0
        self._ret_mem: int = 0

        # Active action state machine
        self._mode: str = "IDLE"  # IDLE, BEAT_SETUP, BEAT_SWEEP, PRE_LUNGE
        self._mode_timer: int = 0
        self._beat_start_line: int = _LINE_SIXTE
        self._beat_end_line: int = _LINE_QUARTE
        self._attack_line: int = _LINE_QUARTE
        self._lunge_ticks: int = 0
        self._desired_lunge_ticks: int = 13
        self._opp_lunge_ticks: int = 0
        self._beat_cd: int = 0
        self._snipe_phase: int = 0
        self._snipe_period: int = 16

        # Smoothed wrist command memory (keeps CoM swing_instability == 0)
        self._cmd_pitch: float = 0.0
        self._cmd_yaw: float = 0.0
        self._prev_opp_tip_z: float = 0.0
        self._prev_opp_tip_y: float = 0.0
        self._tempo_seed: int = 0
        self._pref_line: int = _LINE_SIXTE

    def reset(self, side: int = 0, weapon: str = "epee", *, seed: int | None = None) -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        actual_seed = int(seed if seed is not None else side)
        self._seed = actual_seed
        s = (actual_seed ^ 0x9E3779B97F4A7C15 ^ (self._side * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
        self._rng = s if s != 0 else 0xD1B54A32D192ED03
        self._reset_bout_state()
        self._tempo_seed = int(self._next_u32() % 97)
        self._snipe_period = 14 + int(self._next_u32() % 6)
        self._pref_line = _LINE_SIXTE

    def _next_u32(self) -> int:
        x = (self._rng + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        self._rng = x
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return (z >> 32) & 0xFFFFFFFF

    def _reset_exchange(self, score_diff: int) -> None:
        ds = score_diff - self._prev_score_diff
        if ds == 0:
            self._consec_doubles += 1
        elif ds > 0:
            self._consec_doubles = 0
            self._consec_losses = 0
        else:
            self._consec_doubles = 0
            self._consec_losses += 1
            if self._consec_losses >= 2:
                self._tactic_rotate += 1
                self._consec_losses = 0
        self._prev_score_diff = score_diff

        self._exchange_tick = 0
        self._mode = "IDLE"
        self._mode_timer = 0
        self._lunge_ticks = 0
        self._opp_lunge_ticks = 0
        self._adv_mem = 0
        self._ret_mem = 0
        self._beat_cd = 4
        self._snipe_phase = 0
        self._tempo_seed = int(self._next_u32() % 97)
        self._snipe_period = 14 + int(self._next_u32() % 6)
        self._pref_line = _LINE_SIXTE if ((self._tactic_rotate + self._tempo_seed) % 3 != 0) else _LINE_QUARTE

    def _estimate_my_guard(
        self, my_fw: int, my_arm: float, line: int, lunge_ticks: int
    ) -> tuple[float, float, float]:
        """Exact 3D ego-frame guard position (x_from_root, y, z) matching fencer.rs."""
        if my_fw == _ST_LUNGE_DRIVE:
            p = _clamp(lunge_ticks / 16.8, 0.0, 1.0)
            depth = 1.0 - (1.0 - p) ** 3
            ds = _smoothstep(depth)
            hip_y = 0.84 + (0.46 - 0.84) * ds
            lean = 0.08 + (0.36 - 0.08) * ds
            sh_x = 0.50 * math.sin(lean) + 0.17
        elif my_fw == _ST_LUNGE_HOLD:
            hip_y = 0.52
            sh_x = 0.34
        elif my_fw == _ST_FLECHE:
            hip_y = 0.79
            sh_x = 0.35
        else:
            hip_y = 0.84
            sh_x = 0.21
        ly, llat, _ = _LINE_OFFSETS[line]
        reach = 0.06 + 0.525 * _clamp(my_arm, 0.0, 1.0)
        return sh_x + reach, hip_y + 0.49 + ly, 0.105 + llat

    def _aim_rel(
        self,
        line: int,
        rx: float,
        ry: float,
        rz: float,
        max_step: float = 0.26,
        min_pitch_rad: float = -0.26,
    ) -> tuple[float, float]:
        """Convert 3D relative target vector from guard to CoM-safe normalized (pitch, yaw)."""
        _, _, low_bias = _LINE_OFFSETS[line]
        dx = max(rx, 0.28)
        horiz = math.hypot(dx, rz)
        req_pitch = _clamp(math.atan2(ry, max(horiz, 0.24)), min_pitch_rad, 0.34)
        req_yaw = _clamp(math.atan2(rz, dx), -0.46, 0.46)
        tp = _clamp((req_pitch - low_bias) / _MAX_WRIST, -0.88, 0.88)
        ty = _clamp(req_yaw / _MAX_WRIST, -0.88, 0.88)
        return self._smooth_wrist(tp, ty, max_step)

    def _smooth_wrist(self, tp: float, ty: float, max_step: float) -> tuple[float, float]:
        dp = _clamp(tp - self._cmd_pitch, -max_step, max_step)
        dy = _clamp(ty - self._cmd_yaw, -max_step, max_step)
        self._cmd_pitch = _clamp(self._cmd_pitch + dp, -0.88, 0.88)
        self._cmd_yaw = _clamp(self._cmd_yaw + dy, -0.88, 0.88)
        return self._cmd_pitch, self._cmd_yaw

    def _emit(self, fw: int, arm: int, line: int, pitch: float, yaw: float) -> np.ndarray:
        if fw == _FW_ADVANCE:
            self._adv_mem = 15
        elif fw == _FW_RETREAT:
            self._ret_mem = 15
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

        opp_com = float(obs[9])
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_cd = float(obs[11])
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent 3D blade nodes relative to MY guard
        n1x, n1y, n1z = float(obs[30]), float(obs[31]), float(obs[32])
        n2x, n2y, n2z = float(obs[33]), float(obs[34]), float(obs[35])
        opp_tip_y, opp_tip_z = float(obs[40]), float(obs[41])

        corps_norm = float(obs[44])
        clock_norm = float(obs[45])
        score_diff = int(round(float(obs[46]) * 15.0))
        phase = int(round(float(obs[47]) * 4.0))

        # Non-Fence phases
        if phase >= 2:
            if self._last_phase < 2:
                self._reset_exchange(score_diff)
            self._last_phase = phase
            self._prev_opp_fw = opp_fw
            p, y = self._smooth_wrist(-0.04, -0.22 if self._pref_line == _LINE_SIXTE else 0.04, 0.16)
            return np.array([_FW_IDLE, _ARM_NEUTRAL, self._pref_line, p, y], dtype=np.float32)

        self._last_phase = phase
        self._exchange_tick += 1
        self._active_ticks += 1
        if self._beat_cd > 0:
            self._beat_cd -= 1

        # Zero-plant reversal memory
        if my_vx > 0.20 or (my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and my_vx > 0.05):
            self._adv_mem = 15
        elif self._adv_mem > 0:
            self._adv_mem -= 1

        if my_vx < -0.20 or (my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and my_vx < -0.05):
            self._ret_mem = 15
        elif self._ret_mem > 0:
            self._ret_mem -= 1

        # Track lunge ticks
        if my_fw != _ST_LUNGE_DRIVE:
            self._lunge_ticks = 0
        if opp_fw == _ST_LUNGE_DRIVE:
            self._opp_lunge_ticks += 1
        elif opp_fw != _ST_LUNGE_HOLD:
            self._opp_lunge_ticks = 0

        # Sliding-window opponent profiling
        if opp_fw == _ST_LUNGE_DRIVE and self._prev_opp_fw != _ST_LUNGE_DRIVE:
            self._opp_total_lunges += 1
            self._opp_lunge_ema = min(1.0, self._opp_lunge_ema + 0.35)
        else:
            self._opp_lunge_ema *= 0.994
        self._opp_ext_ema = 0.985 * self._opp_ext_ema + 0.015 * (1.0 if opp_arm > 0.58 else 0.0)
        self._opp_quarte_ema = 0.985 * self._opp_quarte_ema + 0.015 * (1.0 if opp_line == _LINE_QUARTE else 0.0)
        self._prev_opp_fw = opp_fw

        # Blade deflection velocity detection
        tip_dz = opp_tip_z - self._prev_opp_tip_z
        self._prev_opp_tip_z = opp_tip_z
        self._prev_opp_tip_y = opp_tip_y

        gx, gy, gz = self._estimate_my_guard(my_fw, my_arm, my_line, self._lunge_ticks)

        # Opponent posture geometry
        if opp_fw == _ST_LUNGE_DRIVE:
            op = _clamp(self._opp_lunge_ticks / 16.8, 0.0, 1.0)
            od = _smoothstep(1.0 - (1.0 - op) ** 3)
            opp_hip_y = 0.84 + (0.46 - 0.84) * od
            opp_torso_x = dist - (0.08 + 0.18 * od)
        elif opp_fw == _ST_LUNGE_HOLD:
            opp_hip_y = 0.52
            opp_torso_x = dist - 0.25
        elif opp_fw == _ST_RECOVERING:
            opp_hip_y = 0.68
            opp_torso_x = dist - 0.18
        elif opp_fw == _ST_FLECHE:
            opp_hip_y = 0.79
            opp_torso_x = dist - 0.24
        else:
            opp_hip_y = 0.84
            opp_torso_x = dist - 0.10
        opp_torso_y = opp_hip_y + 0.38

        # True 4-line classification (immune to lunge hip-drop!)
        opp_blade_world_y = gy + 0.5 * (n2y + opp_tip_y)
        opp_blade_world_z = gz + 0.5 * (n2z + opp_tip_z)
        opp_true_low = (opp_line in (_LINE_SEPTIME, _LINE_OCTAVE)) or (
            opp_blade_world_y < opp_hip_y + 0.16 and opp_fw not in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD)
        )

        # 4-Line Fortress Opposition Selection
        if opp_true_low:
            oppose_line = _LINE_SEPTIME if (opp_line == _LINE_SEPTIME or opp_blade_world_z < 0.08) else _LINE_OCTAVE
        elif opp_line == _LINE_SIXTE and (opp_fw == _ST_LUNGE_DRIVE or opp_blade_world_z > 0.12):
            oppose_line = _LINE_SIXTE
        else:
            oppose_line = _LINE_QUARTE

        # Reconstruct opponent guard & exposed forearm (noise-clamped, calibrated to forearm capsule!)
        opp_gx_rel = 2.0 * n1x - n2x
        opp_gy_rel = 2.0 * n1y - n2y
        opp_gz_rel = 2.0 * n1z - n2z
        forearm_x = _clamp(opp_gx_rel + 0.16, 0.35, max(0.40, dist - gx - 0.08))
        forearm_y = _clamp(opp_gy_rel - 0.035, -0.10, 0.03)
        forearm_z = _clamp(opp_gz_rel + (-0.05 if opp_gz_rel > -0.08 else 0.05), -0.22, 0.16)

        # Spatial / Wall-Pinning awareness
        opp_x = my_x + dist
        near_back_wall = my_x < -5.2
        very_near_back_wall = my_x < -6.0
        opp_wall_pinned = opp_x > 4.6
        can_retreat_clean = (self._adv_mem == 0) and (not near_back_wall)
        can_advance_clean = self._ret_mem == 0

        # Score & Clock state
        ahead = score_diff >= 1
        behind = score_diff <= -1
        protect_lead = (score_diff >= 2) or (score_diff >= 1 and clock_norm < 0.25)
        urgent = (behind and clock_norm < 0.35) or (score_diff <= -3)

        # Confirmed physical blade deflection (TRUE world-centerline coordinates, NEVER 1-tick noise!)
        opp_tip_world_y = gy + opp_tip_y
        opp_tip_world_z = gz + opp_tip_z
        opp_blade_wide = (
            opp_tip_world_y > 1.56
            or (opp_tip_world_y < 0.72 and not opp_true_low and opp_fw not in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD))
            or abs(opp_tip_world_z) > 0.36
        )
        opp_blade_deflected = opp_blade_wide or (self._mode == "BEAT_SWEEP" and abs(tip_dz) > 0.11)

        def aim_torso(line: int, arm_pred: float, fw_pred: int, max_step: float = 0.26) -> tuple[float, float]:
            gx_t, gy_t, gz_t = self._estimate_my_guard(fw_pred, arm_pred, line, self._lunge_ticks)
            min_p = -0.20 if fw_pred == _ST_LUNGE_DRIVE else -0.26
            p_out, y_out = self._aim_rel(line, opp_torso_x - gx_t, opp_torso_y - gy_t, -gz_t, max_step, min_pitch_rad=min_p)
            # During high-line lunges, keep point level/slightly down (p <= -0.06) so it drives into chest!
            if fw_pred == _ST_LUNGE_DRIVE and line in (_LINE_QUARTE, _LINE_SIXTE) and p_out > -0.06:
                p_out = -0.06
                self._cmd_pitch = -0.06
            return p_out, y_out

        def aim_arm(line: int, max_step: float = 0.26) -> tuple[float, float]:
            # Inside 1.96m, NEVER aim at noisy reconstructed guard; go straight to torso!
            if dist < 1.96:
                return aim_torso(line, max(my_arm, 0.90), my_fw, max_step)
            if line == my_line and opp_gx_rel > 0.25:
                return self._aim_rel(line, forearm_x, forearm_y, forearm_z, max_step)
            gx_t, gy_t, gz_t = self._estimate_my_guard(my_fw, max(my_arm, 0.90), line, self._lunge_ticks)
            ogx_w = _clamp(gx + opp_gx_rel, gx_t + 0.25, dist - 0.14)
            ogy_w = _clamp(gy + opp_gy_rel, 0.85, 1.40)
            ogz_w = _clamp(gz + opp_gz_rel, -0.32, 0.32)
            return self._aim_rel(line, (ogx_w + 0.16) - gx_t, (ogy_w - 0.035) - gy_t, ogz_w - gz_t, max_step)

        # ==================================================================
        # 1. ACTIVE LUNGE / FLECHE / RECOVERY EXECUTION
        # ==================================================================
        if my_fw == _ST_LUNGE_HOLD:
            self._lunge_ticks = 0
            self._mode = "IDLE"
            p, y = aim_torso(oppose_line, my_arm, my_fw, 0.24)
            return self._emit(_FW_RECOVER, _ARM_EXTEND if dist < 2.25 else _ARM_NEUTRAL, oppose_line, p, y)

        if my_fw == _ST_LUNGE_DRIVE:
            self._lunge_ticks += 1
            if self._mode == "SIXTE_OPP":
                fw = _FW_LUNGE if (self._lunge_ticks < self._desired_lunge_ticks and dist > 1.35) else _FW_RECOVER
                p, y = self._smooth_wrist(-0.12, -0.28, 0.28)
                return self._emit(fw, _ARM_EXTEND, _LINE_SIXTE, p, y)
            pulled_short = self._lunge_ticks >= 5 and dist > 2.02 and closing_vel < 0.35
            fw = _FW_RECOVER if (pulled_short or self._lunge_ticks >= self._desired_lunge_ticks or dist < 1.35) else _FW_LUNGE
            p, y = aim_torso(self._attack_line, 1.0, my_fw, 0.28)
            return self._emit(fw, _ARM_EXTEND, self._attack_line, p, y)

        if my_fw == _ST_FLECHE:
            self._mode = "IDLE"
            p, y = aim_torso(self._attack_line, 1.0, my_fw, 0.28)
            return self._emit(_FW_IDLE, _ARM_EXTEND, self._attack_line, p, y)

        if my_fw == _ST_RECOVERING:
            self._mode = "IDLE"
            rec_line = oppose_line if opp_true_low else _LINE_QUARTE
            p, y = aim_torso(rec_line, my_arm, my_fw, 0.26)
            fw = _FW_RETREAT if (dist < 1.85 and not very_near_back_wall and can_retreat_clean) else _FW_IDLE
            return self._emit(fw, _ARM_EXTEND if dist < 2.55 else _ARM_NEUTRAL, rec_line, p, y)

        # ==================================================================
        # 2. CLOSE-QUARTERS / CORPS-A-CORPS MANAGEMENT (< 1.34 m)
        # ==================================================================
        if dist < 1.34:
            self._mode = "IDLE"
            fw = _FW_RETREAT if (not very_near_back_wall and can_retreat_clean) else _FW_IDLE
            arm = _ARM_RETRACT if (dist < 1.04 or corps_norm > 0.35) else _ARM_EXTEND
            p, y = aim_torso(oppose_line, my_arm, my_fw, 0.24)
            return self._emit(fw, arm, oppose_line, p, y)

        # ==================================================================
        # 3. 4-LINE OPPOSITION FORTRESS DEFENSE vs INCOMING LUNGE / FLECHE
        # ==================================================================
        opp_attacking = (
            opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE)
            or (closing_vel > 1.85 and opp_arm > 0.65 and dist < 2.38)
        )
        if opp_attacking and dist < 2.88:
            self._mode = "IDLE"
            # For retreating/stand-ground stop-hits against high-line lunges/flèches, Quarte (0)
            # has maximum straight-line axial reach (+5 cm over Sixte) and dead-center aim_torso!
            def_line = oppose_line if opp_true_low else _LINE_QUARTE
            if opp_fw == _ST_FLECHE:
                # Against a 4.6 m/s Flèche (hip_y=0.79, upright charging chest!), retreat cleanly
                # with a LEVEL Quarte stop-hit (p=-0.14, y=+0.04) so our tip hits >40ms ahead of lockout!
                fw = _FW_RETREAT if (not near_back_wall and dist < 2.65) else _FW_IDLE
                p, y = self._smooth_wrist(-0.14, 0.04, 0.30)
                return self._emit(fw, _ARM_EXTEND, _LINE_QUARTE, p, y)
            elif (can_retreat_clean and dist < 2.55) or (not near_back_wall and 2.15 <= dist <= 2.55):
                fw = _FW_RETREAT
            else:
                fw = _FW_IDLE
            p, y = aim_torso(def_line, 1.0, my_fw, 0.30)
            return self._emit(fw, _ARM_EXTEND, def_line, p, y)

        # ==================================================================
        # 4. PUNISH VULNERABLE OPPONENT (Recovering / LungeHold / Planting / Flick Windup)
        # ==================================================================
        # During ST_RECOVERING, opponent moves backward so an off-line punish lunge/flèche
        # bypasses their extended point cleanly! During ST_LUNGE_HOLD with arm>=0.75, snipe forearm.
        opp_point_blocking = (opp_arm >= 0.75) and (not opp_blade_deflected)
        if opp_fw == _ST_LUNGE_HOLD and opp_point_blocking and 1.92 <= dist <= 2.45:
            self._mode = "IDLE"
            snipe_l = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
            p, y = aim_arm(snipe_l, 0.30)
            return self._emit(_FW_IDLE, _ARM_EXTEND, snipe_l, p, y)

        opp_vulnerable = (
            opp_fw == _ST_RECOVERING
            or (opp_fw == _ST_LUNGE_HOLD and not opp_point_blocking)
            or (opp_fw == _ST_PLANTING and opp_arm < 0.48 and dist < 2.28)
            or (opp_cd > 0.10 and opp_arm < 0.62)
            or (opp_com > 0.66 and not opp_point_blocking)
            or (opp_tip_y > 0.28 and dist < 2.25)
        )
        if opp_vulnerable and my_cd <= 0.01 and my_com < 0.55 and 1.36 <= dist <= 2.65:
            self._mode = "IDLE"
            if opp_line == _LINE_QUARTE:
                atk_line = _LINE_OCTAVE if (opp_wall_pinned or (self._tick % 3 == 0)) else _LINE_SIXTE
            else:
                atk_line = _LINE_QUARTE
            self._attack_line = atk_line
            self._lunge_ticks = 0
            self._desired_lunge_ticks = 14 if dist > 2.04 else 9
            use_fleche = dist > 2.30 and opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING) and (opp_arm < 0.60 or opp_blade_deflected or ahead)
            fw = _FW_FLECHE if use_fleche else _FW_LUNGE
            p, y = aim_torso(atk_line, 1.0, _ST_LUNGE_DRIVE if fw == _FW_LUNGE else _ST_FLECHE, 0.30)
            return self._emit(fw, _ARM_EXTEND, atk_line, p, y)

        # ==================================================================
        # 5. ANVIL & HAMMER: 2-STAGE LINEAR-DRIVE BLADE-BEAT & CHECK!
        # ==================================================================
        if self._mode == "BEAT_SETUP":
            self._mode_timer += 1
            # Extend fully on the opposite side of opponent's blade before snapping across!
            p, y = aim_torso(self._beat_start_line, 1.0, my_fw, 0.26)
            if dist > 2.38 or dist < 1.80 or opp_arm < 0.45:
                self._mode = "IDLE"
                self._beat_cd = 10
            elif my_arm >= 0.80 and self._mode_timer >= 2:
                # ARM EXTENDED AT OVERLAP -> EXECUTE LINEAR HAMMER SNAP!
                self._mode = "BEAT_SWEEP"
                self._mode_timer = 0
                p, y = aim_torso(self._beat_end_line, 1.0, my_fw, 0.28)
                return self._emit(_FW_IDLE, _ARM_EXTEND, self._beat_end_line, p, y)
            elif self._mode_timer >= 5:
                self._mode = "IDLE"
                self._beat_cd = 12
            return self._emit(_FW_IDLE, _ARM_EXTEND, self._beat_start_line, p, y)

        if self._mode == "BEAT_SWEEP":
            self._mode_timer += 1
            # Linear arm-drive snap across opponent's foible (0 CoM penalty, up to 0.70m deflection!)
            p, y = aim_torso(self._beat_end_line, 1.0, my_fw, 0.28)
            if opp_blade_deflected and my_cd <= 0.01 and my_com < 0.54 and 1.48 <= dist <= 2.46:
                # CONFIRMED DEFLECTION -> EXPLODE INTO CLEAN SINGLE-LIGHT LUNGE!
                self._attack_line = self._beat_end_line
                self._mode = "IDLE"
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 14 if dist > 2.04 else 10
                self._beat_cd = 26
                use_fleche = (opp_wall_pinned and dist > 2.18) or (urgent and dist > 2.24)
                fw = _FW_FLECHE if use_fleche else _FW_LUNGE
                return self._emit(fw, _ARM_EXTEND, self._attack_line, p, y)
            if self._mode_timer >= 4 or dist > 2.46:
                # Beat missed or opponent retreated -> DO NOT SUICIDE LUNGE! Abort safely!
                self._mode = "IDLE"
                self._beat_cd = 20
            return self._emit(_FW_IDLE, _ARM_EXTEND, self._beat_end_line, p, y)

        if self._mode == "PRE_LUNGE":
            self._mode_timer += 1
            if opp_arm > 0.64 and not opp_blade_deflected and dist < 2.28:
                self._mode = "IDLE"
                p, y = aim_arm(oppose_line, 0.26)
                fw = _FW_RETREAT if can_retreat_clean else _FW_IDLE
                return self._emit(fw, _ARM_EXTEND, oppose_line, p, y)
            p, y = aim_torso(self._attack_line, 1.0, my_fw, 0.26)
            if (my_arm >= 0.78 or self._mode_timer >= 3) and my_cd <= 0.01 and my_com < 0.54 and dist <= 2.44:
                self._mode = "IDLE"
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 14 if dist > 2.02 else 10
                use_fleche = (opp_wall_pinned and dist > 2.18) or (dist > 2.26 and opp_arm < 0.50 and not protect_lead)
                fw = _FW_FLECHE if use_fleche else _FW_LUNGE
                return self._emit(fw, _ARM_EXTEND, self._attack_line, p, y)
            if self._mode_timer >= 5:
                self._mode = "IDLE"
            return self._emit(_FW_IDLE, _ARM_EXTEND, self._attack_line, p, y)

        # ==================================================================
        # 5B. ANTI-STALLER / NON-LUNGING SNIPER MODE (e.g. HeraBot: 0 lunges, Octave/Quarte staller)
        #     Approaches in Neutral Sixte (unsnipeable!), then fires full-depth Sixte Opposition Lunge!
        # ==================================================================
        is_zero_lunge_staller = (
            self._opp_total_lunges == 0
            and self._consec_doubles < 2
            and (
                opp_line in (_LINE_OCTAVE, _LINE_SEPTIME)
                or (self._active_ticks >= 95 and self._exchange_tick >= 65)
            )
        )
        if is_zero_lunge_staller:
            p, y = self._smooth_wrist(-0.11, -0.28, 0.24)
            if dist > 2.22:
                fw = _FW_ADVANCE if (can_advance_clean and ((self._exchange_tick + self._tempo_seed) % 10 < 6 or dist > 2.65)) else _FW_IDLE
                return self._emit(fw, _ARM_NEUTRAL, _LINE_SIXTE, p, y)
            if my_cd <= 0.01 and my_com < 0.54 and 1.75 <= dist <= 2.22:
                self._attack_line = _LINE_SIXTE
                self._mode = "SIXTE_OPP"
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 16
                return self._emit(_FW_LUNGE, _ARM_EXTEND, _LINE_SIXTE, -0.12, -0.28)
            fw = _FW_RETREAT if (can_retreat_clean and dist < 2.05) else _FW_IDLE
            return self._emit(fw, _ARM_NEUTRAL, _LINE_SIXTE, p, y)

        # ==================================================================
        # 6. EXTENDED OPPONENT (opp_arm > 0.48):
        #    - Confirmed Deflection -> Instant Punish
        #    - Overlap Range [1.92..2.34m] -> Anvil & Hammer Blade Beat (ALWAYS ready when cd==0!)
        #    - Snipe Window [2.04..2.42m] -> Reach-Parity Forearm Snipe
        # ==================================================================
        if opp_arm > 0.48:
            # 6.1 If opponent's extended blade is genuinely WIDE off-centerline, punish cleanly!
            if opp_blade_wide and my_cd <= 0.01 and my_com < 0.52 and 1.50 <= dist <= 2.30:
                self._attack_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 10
                p, y = aim_torso(self._attack_line, 1.0, _ST_LUNGE_DRIVE, 0.28)
                return self._emit(_FW_LUNGE, _ARM_EXTEND, self._attack_line, p, y)

            # 6.2 Anvil & Hammer Linear-Drive Blade Beat in true blade-overlap range [1.88..2.22m]!
            # Never stop to switch into BEAT_SETUP outside 2.22m against an already-extended sniper!
            if (
                1.88 <= dist <= 2.22
                and opp_arm > 0.56
                and self._beat_cd == 0
                and my_cd <= 0.01
                and my_com < 0.52
                and (opp_vx_toward < 0.65)
            ):
                if opp_blade_world_z < 0.08:
                    # Opponent blade is inside (Quarte) -> start Sixte, snap to Quarte!
                    self._beat_start_line = _LINE_SIXTE
                    self._beat_end_line = _LINE_QUARTE
                else:
                    # Opponent blade is outside (Sixte) -> start Quarte, snap to Sixte!
                    self._beat_start_line = _LINE_QUARTE
                    self._beat_end_line = _LINE_SIXTE
                if my_line == self._beat_start_line and my_arm >= 0.80:
                    self._mode = "BEAT_SWEEP"
                    self._mode_timer = 0
                    p, y = aim_torso(self._beat_end_line, 1.0, my_fw, 0.28)
                    return self._emit(_FW_IDLE, _ARM_EXTEND, self._beat_end_line, p, y)
                elif opp_arm < 0.78 or dist <= 2.12:
                    self._mode = "BEAT_SETUP"
                    self._mode_timer = 0
                    p, y = aim_torso(self._beat_start_line, 1.0, my_fw, 0.26)
                    return self._emit(_FW_IDLE, _ARM_EXTEND, self._beat_start_line, p, y)

            # 6.3 Reach-Parity Forearm Sniping & Zero-Plant Measure Control
            snipe_line = _LINE_QUARTE if opp_line != _LINE_SIXTE else _LINE_SIXTE
            if opp_tip_y > 0.24:
                p, y = aim_torso(snipe_line, max(my_arm, 0.90), my_fw, 0.24)
            else:
                p, y = aim_arm(snipe_line, 0.24)

            snipe_lo = 2.06 + (0.06 if protect_lead else (-0.06 if urgent else 0.0))
            snipe_hi = 2.40 + (0.04 if protect_lead else (-0.06 if urgent else 0.0))

            if dist > snipe_hi:
                fw = _FW_ADVANCE if (can_advance_clean and ((self._exchange_tick + self._tempo_seed) % 12 < 5 or dist > 2.82)) else _FW_IDLE
                arm = _ARM_EXTEND if dist < 2.84 else _ARM_NEUTRAL
                self._snipe_phase = 0
            elif dist < snipe_lo:
                fw = _FW_RETREAT if can_retreat_clean else _FW_IDLE
                arm = _ARM_EXTEND
                self._snipe_phase = 0
            elif opp_vx_toward > 0.35 and can_retreat_clean:
                fw = _FW_RETREAT
                arm = _ARM_EXTEND
            else:
                self._snipe_phase += 1
                if self._snipe_phase >= self._snipe_period:
                    self._snipe_phase = 0
                    self._snipe_period = 14 + int(self._next_u32() % 6)

                if self._snipe_phase < 4:
                    fw = _FW_ADVANCE if (dist > 2.20 and can_advance_clean) else _FW_IDLE
                    arm = _ARM_EXTEND
                elif self._snipe_phase < 10:
                    fw = _FW_IDLE
                    arm = _ARM_EXTEND
                else:
                    fw = _FW_RETREAT if (can_retreat_clean and dist < 2.34) else _FW_IDLE
                    arm = _ARM_EXTEND if opp_arm > 0.68 else _ARM_NEUTRAL

            return self._emit(fw, arm, snipe_line, p, y)

        # ==================================================================
        # 7. NEUTRAL / RETRACTED / RETREATING OPPONENT (opp_arm <= 0.48):
        #    Early-Brake Measure Control (2.62 m) + Piste-Edge Wall Pinning + 4-Line Offense!
        # ==================================================================
        t = self._exchange_tick + self._tempo_seed
        opp_retreating = opp_vx_toward < -0.28
        approach_line = _LINE_SIXTE if self._opp_quarte_ema > 0.55 else _LINE_QUARTE
        p, y = aim_torso(approach_line, my_arm, my_fw, 0.20)

        # EARLY-BRAKE DISCIPLINE:
        # Advance briskly while far (> 2.66 m), then BRAKE at [2.42..2.66 m] so _adv_mem clears
        # to 0 BEFORE entering opponent's lunge range (2.42 m)! That guarantees can_retreat_clean == True
        # against GammaBot's 2.42 m Sixte lunge and DeltaBot's counter-attacks!
        if dist > 2.68:
            fw = _FW_ADVANCE if (can_advance_clean and (t % 10 < 7 or dist > 3.10)) else _FW_IDLE
            return self._emit(fw, _ARM_NEUTRAL, approach_line, p, y)

        # Wall-Pinning March: herd retreating opponents to their rear wall (opp_x > 4.6)
        # using crisp 3-tick micro-steps separated by brake pauses so _adv_mem stays clear!
        if opp_retreating and not opp_wall_pinned:
            fw = _FW_ADVANCE if (can_advance_clean and dist > 2.05 and (t % 20 < 4)) else _FW_IDLE
            return self._emit(fw, _ARM_NEUTRAL, approach_line, p, y)

        if dist > 2.42:
            # Brake zone [2.42..2.68m]: let _adv_mem decay to 0, then probe with tiny 2-tick steps
            # ONLY if opponent is passive (not closing at us!)
            if self._adv_mem == 0 and opp_vx_toward < 0.15 and can_advance_clean and (t % 22 < 2):
                fw = _FW_ADVANCE
            else:
                fw = _FW_IDLE
            return self._emit(fw, _ARM_NEUTRAL, approach_line, p, y)

        if dist < 1.62 and can_retreat_clean:
            return self._emit(_FW_RETREAT, _ARM_EXTEND, oppose_line, p, y)

        # Critical distance [1.62..2.42m] vs Neutral opponent:
        # - Second-Intention Bait-Retreat: against patient Neutral-Arm opponents (e.g. Sixte
        #   counter-punchers like ApolloBot) at [2.14..2.42m] when can_retreat_clean == True,
        #   flash a brief ARM_EXTEND feint + immediate retreat to draw their lunge into our pull-short stop-hit!
        if (
            2.14 <= dist <= 2.42
            and can_retreat_clean
            and opp_vx_toward < 0.35
            and (t % 24 in (4, 5, 6, 7) or (self._consec_doubles >= 2 and t % 14 < 5))
        ):
            bait_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            p_b, y_b = aim_torso(bait_line, 1.0, my_fw, 0.26)
            fw_b = _FW_RETREAT if (t % 24 in (5, 6, 7) or self._consec_doubles >= 2) else _FW_IDLE
            return self._emit(fw_b, _ARM_EXTEND, bait_line, p_b, y_b)

        # - If opponent is actively closing into us with Neutral arm (marching!), hold ground
        #   and extend a crisp stop-hit wall!
        if opp_vx_toward > 0.35 and 1.75 <= dist <= 2.22:
            fw = _FW_RETREAT if (can_retreat_clean and dist < 2.05) else _FW_IDLE
            p_wall, y_wall = aim_torso(_LINE_QUARTE, 1.0, my_fw, 0.28)
            return self._emit(fw, _ARM_EXTEND, _LINE_QUARTE, p_wall, y_wall)

        # - If opponent is WALL-PINNED (opp_x > 4.6) or truly stationary inside 2.12m:
        #   launch Hand-Before-Foot 4-line attack!
        strike_max = 2.24 if opp_wall_pinned else 2.08
        if (
            dist <= strike_max
            and my_cd <= 0.01
            and my_com < 0.52
            and opp_vx_toward < 0.20
            and (opp_wall_pinned or urgent or (self._exchange_tick > 45 and t % 18 < 4))
        ):
            if opp_wall_pinned:
                atk_line = _LINE_OCTAVE if (t % 2 == 0) else _LINE_SIXTE
            elif opp_line == _LINE_QUARTE:
                atk_line = _LINE_SIXTE if (t % 3 != 0) else _LINE_OCTAVE
            else:
                atk_line = _LINE_QUARTE
            self._attack_line = atk_line
            self._mode = "PRE_LUNGE"
            self._mode_timer = 0
            p, y = aim_torso(atk_line, 1.0, my_fw, 0.26)
            return self._emit(_FW_IDLE, _ARM_EXTEND, atk_line, p, y)

        # Otherwise: patient zero-plant micro-probing into striking range (no 2.08..2.20m deadzone!)
        if dist > 2.04 and self._adv_mem == 0 and opp_vx_toward < 0.10 and can_advance_clean and (t % 20 < 3 or self._exchange_tick > 90):
            fw = _FW_ADVANCE
        elif dist < 1.94 and can_retreat_clean and (t % 16 < 3):
            fw = _FW_RETREAT
        else:
            fw = _FW_IDLE
        return self._emit(fw, _ARM_NEUTRAL, approach_line, p, y)
