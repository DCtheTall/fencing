"""IrisBot — Coach Iris's Pure-Heuristic Olympic Foil Bot (`foil_v1`, 10-segment v1.1 physics).

Synthesizes three FIE Foil tactical pillars for Phase 7.0.1 (`OBS_DIM = 51`):
1. Seed 1 (Prise-de-Fer & Bind-Control Opposition):
   - Exploits `obs[49..50]` (`my_bind_loss`, `opp_bind_loss`) and high balance (`parry_mult == 1.0`)
     to take/beat the opponent's blade with forte leverage, glide into torso on `opp_bind_loss`,
     and immediately disengage opposite when `my_bind_loss` rises.
   - Breaks passive parry walls via broken-tempo compound feint-disengages (`Q4 <-> S6`, `S7 -> Q4`)
     and close-range `ARM_RET` infighting (`< 1.32 m`).
2. Seed 2 (Out-of-Measure Point-in-Line & Distance-Pull 'Attack-No' Reprise):
   - Establishes `PointInLine` cleanly out-of-measure (`>= 2.80 m`, `0.150 s` hold), forcing
     marchers to beat the line (and deceiving beats with crisp disengages).
   - Pulls advancing attacks short at `2.22-2.60 m` (respecting `-5.45 m` rear OOB shield and
     16-tick zero-Planting reversal guard) until `obs[48] == 1.0` (`AttackNo`) or
     `LungeHold`/`Recovering`, then explodes into an immediate torso reprise.
3. Seed 3 (Low-to-High Circular Sweep Defense & Opposite-Line Riposte):
   - Uses right-handed shoulder-offset geometry (`Octave -> Sixte`, `Septime -> Quarte`) combined
     with closed-loop 3D `obs[36:39]` foible tracking to sweep linearly across centerline
     without spiking wrist angular velocity (`parry_mult == 1.0`), winning `ParryRiposte` against
     both lunges and Phase 7.0.1 walking marches, then firing an opposite-line torso riposte.

Pure Python heuristic ONLY (`math`, `numpy`, `bots.base`). 100% deterministic given `reset()`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade,obs,rules/foil}.rs
_MAX_WRIST = 0.85

# Action codes
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4
_FW_FLECHE = 5

_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

_L_Q4 = 0  # High inside  (y=+0.02, ego z=-0.045, low_bias=+0.04)
_L_S6 = 1  # High outside (y=+0.02, ego z=+0.265, low_bias=+0.04)
_L_S7 = 2  # Low inside   (y=-0.34, ego z=-0.055, low_bias=-0.14)
_L_O8 = 3  # Low outside  (y=-0.34, ego z=+0.285, low_bias=-0.14)

# Guard offsets in ego frame (sword_shoulder at z = +0.105 m)
_LINE_Y = (0.02, 0.02, -0.34, -0.34)
_LINE_Z = (-0.045, 0.265, -0.055, 0.285)
_LOW_BIAS = (0.04, 0.04, -0.14, -0.14)

# Observed FootworkState codes
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7

# RoW Reason codes (round(obs[48] * 5.0))
_R_NONE = 0
_R_PIL = 1
_R_ATTACK = 2
_R_BEAT = 3
_R_PARRY = 4
_R_ATTACK_NO = 5


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _est_hip_y(fw_code: int) -> float:
    if fw_code == _ST_LUNGE_DRIVE:
        return 0.58
    if fw_code == _ST_LUNGE_HOLD:
        return 0.48
    if fw_code == _ST_RECOVERING:
        return 0.68
    if fw_code == _ST_FLECHE:
        return 0.78
    return 0.84


def _aim_wrist(line: int, pitch_rad: float, yaw_rad: float) -> tuple[float, float]:
    p = _clamp((pitch_rad - _LOW_BIAS[line]) / _MAX_WRIST, -1.0, 1.0)
    y = _clamp(yaw_rad / _MAX_WRIST, -1.0, 1.0)
    return p, y


def _torso_aim(
    dist: float,
    my_fw: int,
    my_arm: float,
    opp_fw: int,
    line: int,
    target_offset: float = 0.23,
) -> tuple[float, float]:
    """Aim blade tip cleanly into opponent's valid torso lamé (avoiding mask/arm/leg)."""
    my_hip = _est_hip_y(my_fw)
    opp_hip = _est_hip_y(opp_fw)
    guard_y = my_hip + 0.50 + _LINE_Y[line]
    target_y = opp_hip + target_offset
    dx = max(0.32, dist - 0.56 * my_arm - 0.06)
    dy = target_y - guard_y
    dz = -_LINE_Z[line]
    pitch = _clamp(math.atan2(dy, dx), -0.42, 0.32)
    yaw = _clamp(math.atan2(dz, dx), -0.50, 0.50)
    return pitch, yaw


class IrisBot(BaseFencerBot):
    """Coach Iris's pure-heuristic FIE Foil fencer for `foil_v1` (Phase 7.0.1)."""

    name: str = "IrisBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "foil"
        self._reset_bout_state()

    def reset(self, side: int = 0, weapon: str = "foil") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._reset_bout_state()

    def _reset_bout_state(self) -> None:
        self._tick = 0
        self._ex_tick = 0
        self._ex_idx = 0
        self._prev_phase = 0
        self._prev_score_diff = 0.0

        # Zero-Planting reversal guard (> REVERSAL_MEMORY_SECS = 0.22 s = 13.2 ticks)
        self._last_step_dir = 0
        self._rev_cd = 0

        # Wrist slew-limiter (keeps root_omega below destabilization threshold -> parry_mult == 1.0)
        self._prev_cmd_p = 0.0
        self._prev_cmd_y = 0.0

        # Online opponent modeling across phrases
        self._opp_idle_ema = 0.35
        self._opp_neut_ema = 0.35
        self._opp_low_ema = 0.10
        self._off_target_streak = 0

        self._reset_exchange_state()

    def _reset_exchange_state(self) -> None:
        self._ex_tick = 0
        self._prev_row = 0.0
        self._reprise_timer = 0
        self._riposte_timer = 0
        self._sweep_tick = 0
        self._deceive_cd = 0
        self._feint_timer = 0
        self._beat_cd = 0
        self._was_parried_cd = 0
        self._parry_lock_ticks = 0
        self._parry_line = _L_Q4
        # Aperiodic 4-step pattern prevents locking into 2-halt loops
        pattern = (_L_S6, _L_Q4, _L_Q4, _L_S6)
        self._att_line = pattern[(self._ex_idx + self._off_target_streak) % 4]
        self._riposte_line = _L_Q4
        self._prev_cmd_p = 0.0
        self._prev_cmd_y = 0.0

    def _safe_fw(self, desired_fw: int, my_fw: int, my_x: float) -> int:
        """Guarantees 0 Planting ticks and 0 rear-boundary OOB losses."""
        # Hard rear-boundary shield (OOB at -7.0 m)
        if desired_fw == _FW_RET and my_x < -5.45:
            desired_fw = _FW_IDLE
        if my_x < -6.05 and desired_fw in (_FW_IDLE, _FW_RET):
            desired_fw = _FW_ADV

        # While actively stepping (StepReach=1 or StepClose=2), reversal_window hasn't started yet!
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if self._last_step_dir != 0:
                self._rev_cd = 16

        if desired_fw == _FW_ADV:
            if self._last_step_dir == -1 and (
                self._rev_cd > 0 or my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)
            ):
                return _FW_IDLE
            if my_fw in (_ST_EN_GARDE, _ST_STEP_REACH, _ST_STEP_CLOSE):
                self._last_step_dir = 1
                self._rev_cd = 16
        elif desired_fw == _FW_RET:
            if self._last_step_dir == 1 and (
                self._rev_cd > 0 or my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)
            ):
                return _FW_IDLE
            if my_fw in (_ST_EN_GARDE, _ST_STEP_REACH, _ST_STEP_CLOSE):
                self._last_step_dir = -1
                self._rev_cd = 16

        return desired_fw

    def _slew_cmd(
        self, line: int, pitch_rad: float, yaw_rad: float, max_step: float = 0.085
    ) -> tuple[float, float]:
        cp, cy = _aim_wrist(line, pitch_rad, yaw_rad)
        dp = _clamp(cp - self._prev_cmd_p, -max_step, max_step)
        dy = _clamp(cy - self._prev_cmd_y, -max_step, max_step)
        self._prev_cmd_p = _clamp(self._prev_cmd_p + dp, -1.0, 1.0)
        self._prev_cmd_y = _clamp(self._prev_cmd_y + dy, -1.0, 1.0)
        return self._prev_cmd_p, self._prev_cmd_y

    def _select_opp_blade_pt(self, obs: np.ndarray) -> np.ndarray:
        """Pick opp foible (3/4), falling back to mid (2/4) or forte (1/4) if behind guard."""
        for idx in (36, 33, 30):
            pt = obs[idx : idx + 3]
            if float(pt[0]) >= 0.14:
                return pt
        return obs[30:33]

    def _track_blade_rad(self, pt: np.ndarray, yaw_bias: float = 0.0) -> tuple[float, float]:
        dx = max(0.24, float(pt[0]))
        p_rad = _clamp(math.atan2(float(pt[1]), dx), -0.42, 0.32)
        y_rad = _clamp(math.atan2(float(pt[2]), dx) + yaw_bias, -0.48, 0.48)
        return p_rad, y_rad

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1
        if self._rev_cd > 0:
            self._rev_cd -= 1

        phase = int(round(float(obs[47]) * 4.0))
        score_diff = float(obs[46])
        if self._prev_phase in (2, 3) and phase == 0:
            if self._prev_phase == 2:
                if abs(score_diff - self._prev_score_diff) < 1e-4:
                    self._off_target_streak += 1
                else:
                    self._off_target_streak = 0
                self._ex_idx += 1
            self._last_step_dir = 0
            self._rev_cd = 0
            self._reset_exchange_state()
        else:
            self._ex_tick += 1

        self._prev_phase = phase
        self._prev_score_diff = score_diff

        if phase in (2, 3, 4):
            self._prev_row = 0.0
            return np.array([_FW_IDLE, _ARM_NEUT, _L_Q4, 0.0, 0.0], dtype=np.float32)

        dist = float(obs[0]) * 7.0
        cvel = float(obs[1]) * 5.0
        my_x = float(obs[2]) * 7.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        row = float(obs[43])
        reason = int(round(float(obs[48]) * 5.0))
        my_bl = float(obs[49])
        opp_bl = float(obs[50])

        opp_mid = obs[33:36]
        opp_foible = obs[36:39]
        opp_target_blade = self._select_opp_blade_pt(obs)

        # Online opponent tendency tracking during Fence phase
        if phase == 0:
            a = 0.025
            self._opp_idle_ema += a * ((1.0 if opp_fw == _ST_EN_GARDE else 0.0) - self._opp_idle_ema)
            self._opp_neut_ema += a * ((1.0 if opp_arm < 0.52 else 0.0) - self._opp_neut_ema)
            self._opp_low_ema += a * ((1.0 if opp_line in (_L_S7, _L_O8) else 0.0) - self._opp_low_ema)

        # Decrement exchange timers
        if self._reprise_timer > 0:
            self._reprise_timer -= 1
        if self._riposte_timer > 0:
            self._riposte_timer -= 1
        if self._deceive_cd > 0:
            self._deceive_cd -= 1
        if self._beat_cd > 0:
            self._beat_cd -= 1
        if self._was_parried_cd > 0:
            self._was_parried_cd -= 1
        if self._parry_lock_ticks > 0:
            self._parry_lock_ticks -= 1

        # Detect RoW flips
        if row > 0.5 and reason == _R_PARRY and self._prev_row <= 0.5:
            self._riposte_timer = 28
            self._riposte_line = _L_S6 if my_line in (_L_Q4, _L_S7) else _L_Q4
        if row < -0.5 and reason == _R_PARRY and self._prev_row >= -0.5:
            self._was_parried_cd = 24
            self._att_line = _L_S6 if self._att_line in (_L_Q4, _L_S7) else _L_Q4

        # Dynamic torso height offset (breaks white-light loops cleanly)
        torso_off = 0.22
        if self._off_target_streak >= 1:
            torso_off = (0.22, 0.17, 0.27, 0.19)[self._off_target_streak % 4]

        is_parry_wall = self._opp_idle_ema > 0.55 and self._opp_neut_ema > 0.55

        # Defaults
        fw = _FW_IDLE
        arm = _ARM_NEUT
        line = self._att_line
        p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
        slew = 0.085

        # =====================================================================
        # PRIORITY 1: Active Lunge / Hold / Recover completion
        # =====================================================================
        if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD):
            arm = _ARM_EXT
            # Never abort an active ParryRiposte lunge on residual bind_loss!
            parry_abort = self._was_parried_cd > 0 or (
                my_bl > 0.18 and not (row > 0.5 and reason == _R_PARRY)
            )
            if parry_abort:
                line = _L_S6 if my_line in (_L_Q4, _L_S7) else _L_Q4
                fw = _FW_REC
            elif my_fw == _ST_LUNGE_DRIVE and dist > 1.38:
                fw = _FW_LUNGE
            else:
                fw = _FW_REC
            p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
            slew = 0.12
        # =====================================================================
        # PRIORITY 2: Close-Quarters Infighting (< 1.32 m, ONLY when we have RoW & not vs PiL!)
        # =====================================================================
        elif dist < 1.32 and row >= 0.0 and reason != _R_PIL:
            arm = _ARM_RET
            line = _L_Q4 if (self._ex_tick % 10) < 5 else _L_S6
            p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, 0.21)
            fw = _FW_IDLE
            slew = 0.12
        # =====================================================================
        # PRIORITY 3: Bind-Loss Disengage / Opp-Bind-Loss Glide (Seed 1)
        # =====================================================================
        elif my_bl > 0.14 and dist < 2.35:
            self._att_line = _L_S6 if my_line in (_L_Q4, _L_S7) else _L_Q4
            line = self._att_line
            arm = _ARM_EXT if row > 0.5 else _ARM_NEUT
            fw = _FW_RET if dist < 2.00 else _FW_IDLE
            p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
            slew = 0.14
        elif opp_bl > 0.09 and row > 0.5 and dist < 2.35:
            arm = _ARM_EXT
            line = self._riposte_line if self._riposte_timer > 0 else self._att_line
            p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
            fw = _FW_LUNGE if (dist <= 2.12 and my_cd <= 0.0) else _FW_ADV
            slew = 0.13
        # =====================================================================
        # PRIORITY 4: Immediate Parry-Riposte & Attack-No Reprise (Seeds 2 & 3)
        # =====================================================================
        elif self._riposte_timer > 0 and row > 0.5:
            arm = _ARM_EXT
            line = self._riposte_line
            p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
            if dist <= 2.15 and my_cd <= 0.0 and opp_fw != _ST_LUNGE_DRIVE:
                fw = _FW_LUNGE
            elif opp_fw == _ST_LUNGE_DRIVE and dist < 1.85:
                # Hold ground briefly while opponent finishes crashing lunge, then hit torso
                fw = _FW_IDLE
            else:
                fw = _FW_ADV
            slew = 0.14
        elif (
            (reason == _R_ATTACK_NO or opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING))
            and dist <= 2.48
            and row >= -0.1
        ):
            self._reprise_timer = 26
            arm = _ARM_EXT
            line = self._att_line
            p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
            if dist <= 2.15 and my_cd <= 0.0:
                fw = _FW_LUNGE
            elif 2.15 < dist <= 2.42 and my_cd <= 0.0 and my_fw == _ST_EN_GARDE:
                fw = _FW_FLECHE
            else:
                fw = _FW_ADV
            slew = 0.14
        elif self._reprise_timer > 0 and row >= -0.1:
            arm = _ARM_EXT
            line = self._att_line
            p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
            fw = _FW_LUNGE if (dist <= 2.15 and my_cd <= 0.0) else _FW_ADV
            slew = 0.14
        # =====================================================================
        # PRIORITY 5: Holding Point-in-Line (Seed 2)
        # =====================================================================
        elif row > 0.5 and reason == _R_PIL:
            arm = _ARM_EXT
            # Deceive incoming beat attempts early before opponent reaches 2.15 m
            if dist < 2.48 and opp_arm > 0.65 and self._deceive_cd == 0:
                self._att_line = _L_Q4 if self._att_line == _L_S6 else _L_S6
                self._deceive_cd = 8
            line = self._att_line
            p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
            if dist < 1.92 and opp_fw not in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD):
                fw = _FW_LUNGE if my_cd <= 0.0 else _FW_IDLE
            elif dist < 2.28 and opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
                # Pull back smoothly to make advancing beat whiffs fall short
                fw = _FW_RET
            elif self._ex_tick > 35 and (abs(cvel) < 0.25 or opp_fw == _ST_EN_GARDE):
                # Break passive standoffs at ANY distance >= 1.92m by gliding forward (keeps PiL!)
                fw = _FW_ADV
                if dist < 2.40 and opp_arm >= 0.72:
                    opp_z = float(opp_target_blade[2])
                    line = _L_S6 if (self._ex_tick % 6) < 2 and opp_z < 0.0 else (_L_Q4 if opp_z < 0.0 else _L_S6)
                    p_rad, y_rad = self._track_blade_rad(opp_target_blade, yaw_bias=(0.14 if line == _L_Q4 else -0.14))
            else:
                fw = _FW_IDLE
            slew = 0.09
        # =====================================================================
        # PRIORITY 6: Out-of-Measure (>= 2.80 m) -> Establish Point-in-Line or Close
        # =====================================================================
        elif dist >= 2.80:
            if row < -0.5 and reason == _R_PIL:
                # Opponent holds PiL out-of-measure: advance into beat range
                arm = _ARM_NEUT if dist > 3.05 else _ARM_EXT
                line = _L_Q4 if float(opp_target_blade[2]) < 0.0 else _L_S6
                p_rad, y_rad = self._track_blade_rad(opp_target_blade)
                fw = _FW_ADV
                slew = 0.08
            else:
                # Establish clean out-of-measure PointInLine (0.150 s hold)!
                arm = _ARM_EXT
                line = self._att_line
                p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
                if dist > 3.25 or (self._ex_tick > 35 and abs(cvel) < 0.25):
                    fw = _FW_ADV
                else:
                    fw = _FW_IDLE
                slew = 0.06
        # =====================================================================
        # PRIORITY 7: Opponent Holds Point-in-Line (< 2.80 m) -> Active Sweeping BeatAttack
        # =====================================================================
        elif row < -0.5 and reason == _R_PIL:
            arm = _ARM_EXT
            target_pt = opp_target_blade
            opp_z = float(target_pt[2])
            beat_phase = self._ex_tick % 6
            if opp_z < 0.0:
                line = _L_S6 if beat_phase < 2 else _L_Q4
                yaw_bias = -0.18 if beat_phase < 2 else 0.18
            else:
                line = _L_Q4 if beat_phase < 2 else _L_S6
                yaw_bias = 0.18 if beat_phase < 2 else -0.18
            p_rad, y_rad = self._track_blade_rad(target_pt, yaw_bias=yaw_bias)
            fw = _FW_RET if (dist < 1.38 and my_x > -5.20) else _FW_ADV
            slew = 0.18
        # =====================================================================
        # PRIORITY 8: Opponent Has Attack / Beat / Riposte -> Pull Short OR Low-to-High Sweep
        # =====================================================================
        elif row < -0.5:
            # Pull distance cleanly at 2.25-2.62 m to force AttackNo if safe from rear OOB
            if dist > 2.25 and opp_fw != _ST_LUNGE_DRIVE and my_x > -5.15:
                fw = _FW_RET if dist < 2.55 else _FW_IDLE
                arm = _ARM_NEUT
                line = _L_Q4 if float(opp_target_blade[2]) < 0.02 else _L_S6
                p_rad, y_rad = self._track_blade_rad(opp_target_blade)
                slew = 0.08
            elif opp_fw == _ST_LUNGE_DRIVE and 1.92 < dist < 2.28 and my_x > -5.00:
                # Pull explosive lunge just short into AttackNo!
                fw = _FW_RET
                arm = _ARM_NEUT
                line = _L_S7 if float(opp_target_blade[1]) < -0.12 else (_L_Q4 if float(opp_target_blade[2]) < 0.02 else _L_S6)
                p_rad, y_rad = self._track_blade_rad(opp_target_blade)
                slew = 0.10
            elif dist < 1.55 and opp_arm < 0.45 and my_x > -5.30:
                # Opponent retracting for close infighting with RoW -> step back & close low-inside line!
                fw = _FW_RET
                arm = _ARM_NEUT
                line = _L_Q4 if float(opp_target_blade[1]) > -0.15 else _L_S7
                p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, 0.22)
                slew = 0.11
            else:
                # Inside <= 2.25 m: Hold ground (balance=1.0!) and run Low-to-High Circular Sweep!
                self._sweep_tick += 1
                fw = _FW_IDLE
                arm = _ARM_NEUT if dist > 1.72 else _ARM_EXT
                opp_z = float(opp_target_blade[2])
                opp_y = float(opp_target_blade[1])
                if opp_fw == _ST_LUNGE_DRIVE and (opp_y >= -0.08 and opp_line not in (_L_S7, _L_O8)):
                    # Direct high-line forte intercept against committed high lunge
                    self._parry_line = _L_Q4 if opp_z <= 0.06 else _L_S6
                    self._parry_lock_ticks = 2
                    yaw_sweep = 0.0
                elif (
                    opp_y < -0.12
                    or (opp_line in (_L_S7, _L_O8) and opp_y < -0.04)
                    or (opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and dist < 1.75)
                ) and self._parry_lock_ticks == 0:
                    # Low-to-High circular sweep only when opponent blade actually drops low
                    cycle = (self._sweep_tick // 3) % 3
                    if opp_z < 0.02:
                        seq = (_L_S7, _L_Q4, _L_S6)
                    else:
                        seq = (_L_O8, _L_S6, _L_Q4)
                    self._parry_line = seq[cycle]
                    self._parry_lock_ticks = 3
                    yaw_sweep = 0.0
                else:
                    # Stay high in primary guard (Q4 covers centerline & opp S6!) with compact yaw sweep
                    if self._parry_lock_ticks == 0:
                        self._parry_line = _L_Q4 if opp_z <= 0.08 else _L_S6
                        self._parry_lock_ticks = 2
                    yaw_sweep = 0.09 if (self._sweep_tick % 6) < 3 else -0.09
                line = self._parry_line
                p_rad, y_rad = self._track_blade_rad(opp_target_blade, yaw_bias=yaw_sweep)
                # Clamp parry pitch so we don't dip our tip below chest-height high attacks
                if line in (_L_Q4, _L_S6) and opp_y >= -0.08:
                    p_rad = max(p_rad, -0.26)
                slew = 0.13 if opp_fw == _ST_LUNGE_DRIVE else 0.11
        # =====================================================================
        # PRIORITY 9: Neutral or Our Attack / BeatAttack -> Prise-de-Fer & Compound Disengage
        # =====================================================================
        else:
            self._sweep_tick = 0
            # Anti-Parry-Wall Protocol (learned vs Altair): don't blindly lunge straight at 2.02 m!
            if is_parry_wall and dist <= 2.22 and row >= 0.0:
                arm = _ARM_EXT
                if opp_arm >= 0.45 and dist > 1.78:
                    # Prise-de-Fer / Beat on defender's guard to trigger bind_loss or BeatAttack!
                    opp_z = float(opp_foible[2])
                    line = _L_Q4 if opp_z < 0.0 else _L_S6
                    p_rad, y_rad = self._track_blade_rad(
                        opp_foible, yaw_bias=(0.10 if line == _L_Q4 else -0.10)
                    )
                    fw = _FW_ADV if dist > 1.74 else _FW_LUNGE
                else:
                    # Compound high-to-low-to-high feint-disengage finishing inside 1.82 m
                    step_phase = self._ex_tick % 14
                    if step_phase < 5:
                        line = _L_S7 if opp_line in (_L_Q4, _L_S6) else _L_Q4
                        fw = _FW_ADV
                    elif step_phase < 10:
                        line = _L_S6 if opp_line == _L_Q4 else _L_Q4
                        fw = _FW_ADV if dist > 1.80 else (_FW_LUNGE if my_cd <= 0.0 else _FW_ADV)
                    else:
                        line = _L_S6 if opp_line in (_L_Q4, _L_S7) else _L_Q4
                        fw = _FW_LUNGE if (dist <= 1.85 and my_cd <= 0.0) else _FW_ADV
                    p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
                slew = 0.10
            else:
                # Standard broken-tempo march / compound finish (never drops arm < 0.52)
                arm = _ARM_EXT
                if dist > 2.05:
                    # Broken-tempo footwork (7 ticks ADV, 2 ticks IDLE) while keeping arm extended
                    fw = _FW_ADV if (self._ex_tick % 9) < 7 else _FW_IDLE
                    # Engage opponent's blade if extended in front, else compound Q4 <-> S6
                    if opp_arm >= 0.65 and dist < 2.45:
                        line = _L_Q4 if float(opp_foible[2]) < 0.0 else _L_S6
                        p_rad, y_rad = self._track_blade_rad(
                            opp_foible, yaw_bias=(0.08 if line == _L_Q4 else -0.08)
                        )
                    else:
                        line = _L_Q4 if ((self._ex_tick // 12) % 2 == 0) else _L_S6
                        p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
                else:
                    # Finishing range (1.32 - 2.05 m): disengage away from opp parry line & lunge!
                    if opp_line in (_L_Q4, _L_S7):
                        line = _L_S6
                    else:
                        line = _L_Q4
                    p_rad, y_rad = _torso_aim(dist, my_fw, my_arm, opp_fw, line, torso_off)
                    if dist <= 1.94 and my_cd <= 0.0 and (opp_arm < 0.62 or dist <= 1.76):
                        fw = _FW_LUNGE
                    else:
                        fw = _FW_ADV
                slew = 0.10

        fw = self._safe_fw(fw, my_fw, my_x)
        cp, cy = self._slew_cmd(line, p_rad, y_rad, slew)
        self._prev_row = row
        return np.array([fw, arm, line, cp, cy], dtype=np.float32)
