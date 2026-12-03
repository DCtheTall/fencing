"""ZephBot — Coach Zeph's Pure-Heuristic FIE Sabre Bot (`sabre_v0`, Phase 7.1.2 10-segment Sabre).

Synthesizes three FIE Sabre tactical pillars engineered specifically for Phase 7.1.2 (`OBS_DIM = 51`):
1. Seed 1 (Wrist/Forearm Stop-Cut & Counter-Attack):
   - Exploits `170 ms` Sabre lockout and exposed above-waist forearm/wrist target (`TargetZone::Arm`)
     when an opponent opens their arm (`arm_ext < 0.45`) or lifts into overhead `Quinte`, snapping
     a linear wrist cut while pulling distance.
2. Seed 2 (Sideways Beat-Cut & `bind_loss` Exploitation):
   - Exploits Sabre's weaker sideways blade stiffness/damping (`yaw`) via crisp lateral beats onto
     `obs[33:39]` (`opp_mid`/`opp_foible`), breaking `PointInLine` and passive parry walls while
     spiking `obs[50]` (`opp_bind_loss`) before cutting open Cheek/Mask/Flank lines.
3. Seed 3 (High-Tempo Pull-Short, 5-Line `Quinte`/Finger-Guard Parry-Riposte & Reprise Lunge):
   - Enforces strict 0-tick `Planting` discipline (16-tick reversal guard), `-5.55 / -6.10 m` rear-OOB
     safety shield, and banned `Fleche` compliance.
   - Defends with upright `Quarte`/`Sixte` blade+knuckle-bow walls, `Quinte (4)` overhead head parries,
     and `2.15-2.68 m` distance-pulls into `AttackNo` (`obs[48] == 1.0`), converting `ParryRiposte`
     (`obs[48] == 0.8`, 120 ms S2000 anti-whip-over) with immediate opposite-line cut ripostes.

Pure Python heuristic ONLY (`math`, `numpy`, `bots.base`). 100% deterministic given `reset()`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade,obs,rules/sabre}.rs
_MAX_WRIST = 0.85

# Footwork commands (Fleche=5 is banned in Sabre and intentionally omitted)
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4

_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

# 5-line Sabre guards
_L_Q4 = 0  # High inside
_L_S6 = 1  # High outside (Tierce/Sixte)
_L_S7 = 2  # Low inside
_L_O8 = 3  # Low outside
_L_Q5 = 4  # Overhead horizontal head parry (Quinte)

# Shoulder-relative / ego guard offsets in Sabre (sword_shoulder at z = +0.105 m)
_LINE_Y = (0.02, 0.02, -0.34, -0.34, 0.36)
_LINE_Z = (-0.045, 0.265, -0.055, 0.285, 0.225)
_LINE_PITCH_BIAS = (0.04, 0.04, -0.14, -0.14, 0.08)

# Observed FootworkState codes
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6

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
    return 0.84


def _aim_wrist_extended(line: int, pitch_rad: float, yaw_rad: float) -> tuple[float, float]:
    """Convert desired blade angles (rad) to normalized wrist commands when extending/cutting."""
    if line == _L_Q5:
        return (
            _clamp((pitch_rad - 0.08) / _MAX_WRIST, -1.0, 1.0),
            _clamp((yaw_rad + 0.85) / _MAX_WRIST, -1.0, 1.0),
        )
    return (
        _clamp((pitch_rad - _LINE_PITCH_BIAS[line]) / _MAX_WRIST, -1.0, 1.0),
        _clamp(yaw_rad / _MAX_WRIST, -1.0, 1.0),
    )


def _aim_sabre_target(
    dist: float,
    my_fw: int,
    my_arm: float,
    opp_fw: int,
    line: int,
    target: str = "mask",
    opp_wrist_rel: tuple[float, float, float] | None = None,
) -> tuple[float, float]:
    """Compute target (pitch_rad, yaw_rad) strictly on valid above-waist Sabre targets."""
    my_hip = _est_hip_y(my_fw)
    opp_hip = _est_hip_y(opp_fw)
    guard_y = my_hip + 0.50 + _LINE_Y[line]

    if target == "wrist" and opp_wrist_rel is not None:
        wx, wy, wz = opp_wrist_rel
        dx = max(0.28, wx + 0.06)
        dy = wy + 0.01
        return _clamp(math.atan2(dy, dx), -0.25, 0.35), _clamp(math.atan2(wz, dx), -0.55, 0.55)

    dx = max(0.32, dist - 0.56 * my_arm - 0.06)
    if target == "mask":
        ty, tz = opp_hip + 0.64, 0.0
    elif target == "cheek_l":
        ty, tz = opp_hip + 0.62, -0.08
    elif target == "cheek_r":
        ty, tz = opp_hip + 0.62, 0.08
    elif target == "flank":
        ty, tz = opp_hip + 0.34, -0.14
    elif target == "chest_l":
        ty, tz = opp_hip + 0.36, -0.06
    else:
        ty, tz = opp_hip + 0.35, 0.02

    dy = ty - guard_y
    dz = tz - _LINE_Z[line]
    return _clamp(math.atan2(dy, dx), -0.26, 0.38), _clamp(math.atan2(dz, dx), -0.55, 0.55)


class ZephBot(BaseFencerBot):
    """Coach Zeph's pure-heuristic FIE Sabre fencer for `sabre_v0` (Phase 7.1.2)."""

    name: str = "ZephBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "sabre"
        self._reset_bout()

    def reset(self, side: int = 0, weapon: str = "sabre") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._reset_bout()

    def _reset_bout(self) -> None:
        self._tick = 0
        self._ex_idx = 0
        self._prev_phase = 0
        self._last_step_dir = 0
        self._rev_cd = 0
        self._prev_cmd_p = 0.0
        self._prev_cmd_y = 0.0
        self._opp_idle_ema = 0.35
        self._opp_neut_ema = 0.35
        self._opp_rush_ema = 0.30
        self._reset_phrase()

    def _reset_phrase(self) -> None:
        self._ex_tick = 0
        self._prev_row = 0.0
        self._prev_opp_foible = (0.5, 0.0, 0.0)
        self._riposte_timer = 0
        self._riposte_line = _L_S6
        self._was_parried_cd = 0
        self._locked_line = _L_S6 if (self._ex_idx % 2 == 0) else _L_Q4
        self._locked_tgt = "mask"
        self._lunge_init = False
        self._opp_stall_ticks = 0

    def _safe_fw(self, desired_fw: int, my_fw: int, my_x: float) -> int:
        """Enforce 0-Planting reversal cooldown and rear-OOB safety shield."""
        if desired_fw == _FW_RET and my_x < -5.55:
            desired_fw = _FW_IDLE
        if my_x < -6.10 and desired_fw in (_FW_IDLE, _FW_RET):
            desired_fw = _FW_ADV

        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if self._last_step_dir != 0:
                self._rev_cd = 16

        if desired_fw == _FW_ADV:
            if self._last_step_dir == -1 and (
                self._rev_cd > 0 or my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)
            ):
                return _FW_IDLE
            if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and self._last_step_dir == 0:
                return _FW_IDLE
            if my_fw in (_ST_EN_GARDE, _ST_STEP_REACH, _ST_STEP_CLOSE):
                self._last_step_dir = 1
                self._rev_cd = 16
        elif desired_fw == _FW_RET:
            if self._last_step_dir == 1 and (
                self._rev_cd > 0 or my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)
            ):
                return _FW_IDLE
            if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and self._last_step_dir == 0:
                return _FW_IDLE
            if my_fw in (_ST_EN_GARDE, _ST_STEP_REACH, _ST_STEP_CLOSE):
                self._last_step_dir = -1
                self._rev_cd = 16
        return desired_fw

    def _slew_wrist(self, p_cmd: float, y_cmd: float, max_step: float = 0.12) -> tuple[float, float]:
        dp = _clamp(p_cmd - self._prev_cmd_p, -max_step, max_step)
        dy = _clamp(y_cmd - self._prev_cmd_y, -max_step, max_step)
        self._prev_cmd_p = _clamp(self._prev_cmd_p + dp, -1.0, 1.0)
        self._prev_cmd_y = _clamp(self._prev_cmd_y + dy, -1.0, 1.0)
        return self._prev_cmd_p, self._prev_cmd_y

    def _open_line_cut(self, opp_line: int, alt: int) -> tuple[int, str]:
        """Select cutting line & target avoiding opponent's blade & finger guard."""
        if opp_line == _L_Q4:
            return (_L_S6, "flank") if (alt % 2 == 0) else (_L_Q4, "mask")
        if opp_line == _L_S6:
            return (_L_Q4, "mask") if (alt % 2 == 0) else (_L_S6, "cheek_r")
        if opp_line == _L_Q5:
            return (_L_S6, "flank") if (alt % 2 == 0) else (_L_Q4, "chest_l")
        if opp_line in (_L_S7, _L_O8):
            return (_L_S6, "cheek_r") if (alt % 2 == 0) else (_L_Q4, "mask")
        return _L_S6, "mask"

    def _parry_cmd(
        self,
        dist: float,
        my_line: int,
        opp_line: int,
        opp_arm: float,
        opp_foible: np.ndarray,
        opp_mid: np.ndarray,
        opp_tip: np.ndarray,
        opp_dy: float,
        allow_quinte: bool = True,
        allow_low_drop: bool = False,
    ) -> tuple[int, float, float]:
        """Select 5-line Sabre parry (forward-angled Q4/S6 tracking opp blade height, Q5 overhead only on close downward chops)."""
        pt = opp_foible if float(opp_foible[0]) >= 0.14 else opp_mid
        cz = float(pt[2]) + _LINE_Z[my_line]
        cy = float(pt[1]) + _LINE_Y[my_line]

        # Raise Quinte (5) ONLY inside 2.10 m on active downward head chop (MakoBot cuts S6 under idle Q5!)
        if allow_quinte and dist <= 2.10 and (
            (cy > 0.45 and opp_dy < -0.40) or (float(opp_tip[1]) + _LINE_Y[my_line] > 0.54 and opp_dy < -0.80)
        ):
            return _L_Q5, 0.05, _clamp(cz * 0.45, -0.15, 0.35)

        if opp_line in (_L_S7, _L_O8) and float(pt[1]) < -0.35 and my_line in (_L_Q4, _L_S6):
            if cz > 0.06:
                yaw = _clamp(math.atan2(cz - _LINE_Z[_L_O8], max(0.25, float(pt[0]))) / _MAX_WRIST, -0.50, 0.50)
                return _L_O8, -0.18, yaw
            yaw = _clamp(math.atan2(cz - _LINE_Z[_L_S7], max(0.25, float(pt[0]))) / _MAX_WRIST, -0.50, 0.50)
            return _L_S7, -0.18, yaw

        if cz <= 0.08:
            line = _L_Q4
            dz = cz - _LINE_Z[_L_Q4]
        else:
            line = _L_S6
            dz = cz - _LINE_Z[_L_S6]

        dx = max(0.26, float(pt[0]))
        y_rad = _clamp(math.atan2(dz, dx), -0.45, 0.45)
        if allow_low_drop:
            # Forward-angled Sabre parry (root_pitch ~ +0.05..+0.48 rad) blocking horizontal/diagonal cuts!
            p_rad = _clamp(math.atan2(float(pt[1]) + _LINE_Y[my_line] - _LINE_Y[line], dx), -0.35, 0.35)
            p_in = _clamp(-0.32 + p_rad * 0.25, -0.42, -0.24)
        else:
            p_in = -0.05
        return line, p_in, _clamp(y_rad / _MAX_WRIST, -1.0, 1.0)

    def _beat_cmd(self, my_line: int, target_pt: np.ndarray) -> tuple[int, float, float]:
        """Execute crisp sideways beat sweep across opponent's blade (exploiting weak Sabre yaw stiffness)."""
        cz = float(target_pt[2]) + _LINE_Z[my_line]
        line = _L_Q4 if cz <= 0.06 else _L_S6
        sweep = 0.32 if ((self._ex_tick // 4) % 2 == 0) else -0.32
        dx = max(0.28, float(target_pt[0]))
        yr = _clamp(math.atan2(cz - _LINE_Z[line], dx) + sweep, -0.58, 0.58)
        pr = _clamp(math.atan2(float(target_pt[1]) + _LINE_Y[my_line] - _LINE_Y[line], dx), -0.20, 0.25)
        p_cmd, y_cmd = _aim_wrist_extended(line, pr, yr)
        return line, p_cmd, y_cmd

    @staticmethod
    def _out(fw: int, arm: int, line: int, pitch: float, yaw: float) -> np.ndarray:
        return np.array([float(fw), float(arm), float(line), float(pitch), float(yaw)], dtype=np.float32)

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1
        if self._rev_cd > 0:
            self._rev_cd -= 1

        phase = int(round(float(obs[47]) * 4.0))
        if self._prev_phase in (2, 3) and phase == 0:
            if self._prev_phase == 2:
                self._ex_idx += 1
            self._last_step_dir = 0
            self._rev_cd = 0
            self._prev_cmd_p = 0.0
            self._prev_cmd_y = 0.0
            self._reset_phrase()
        else:
            self._ex_tick += 1
        self._prev_phase = phase

        if phase in (2, 3, 4):
            self._prev_row = 0.0
            return self._out(_FW_IDLE, _ARM_NEUT, _L_Q4, -0.05, 0.0)

        dist = float(obs[0]) * 7.0
        cvel = float(obs[1]) * 5.0
        my_x = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))
        opp_fwd_vx = cvel - my_vx

        opp_q1 = obs[30:33]
        opp_mid = obs[33:36]
        opp_foible = obs[36:39]
        opp_tip = obs[39:42]
        opp_wrist = (
            float(2.0 * opp_q1[0] - opp_mid[0]),
            float(2.0 * opp_q1[1] - opp_mid[1]),
            float(2.0 * opp_q1[2] - opp_mid[2]),
        )

        row = float(obs[43])
        reason = int(round(float(obs[48]) * 5.0))
        my_bl = float(obs[49])
        opp_bl = float(obs[50])

        opp_dy = (float(opp_foible[1]) - self._prev_opp_foible[1]) * 60.0
        self._prev_opp_foible = (float(opp_foible[0]), float(opp_foible[1]), float(opp_foible[2]))

        if phase == 0:
            a = 0.025
            self._opp_idle_ema += a * ((1.0 if opp_fw == _ST_EN_GARDE else 0.0) - self._opp_idle_ema)
            self._opp_neut_ema += a * ((1.0 if opp_arm < 0.54 else 0.0) - self._opp_neut_ema)
            self._opp_rush_ema += a * ((1.0 if (opp_fwd_vx > 0.55 and opp_arm > 0.48) else 0.0) - self._opp_rush_ema)
            if opp_arm < 0.58 and opp_fw == _ST_EN_GARDE and dist <= 2.45:
                self._opp_stall_ticks += 1
            else:
                self._opp_stall_ticks = 0

        if self._riposte_timer > 0:
            self._riposte_timer -= 1
        if self._was_parried_cd > 0:
            self._was_parried_cd -= 1

        if row > 0.5 and reason == _R_PARRY and self._prev_row <= 0.5:
            self._riposte_timer = 24
            self._riposte_line = _L_S6 if my_line in (_L_Q4, _L_S7, _L_Q5) else _L_Q4
            self._lunge_init = False
        if row < -0.5 and reason == _R_PARRY and self._prev_row >= -0.5:
            self._was_parried_cd = 20
        self._prev_row = row

        is_parry_wall = self._opp_idle_ema > 0.42 and self._opp_neut_ema > 0.42

        # PRIORITY 0: Immediate Sabre Parry protection during Recovering
        if my_fw == _ST_RECOVERING:
            self._lunge_init = False
            pline, p_in, y_in = self._parry_cmd(
                dist, my_line, opp_line, opp_arm, opp_foible, opp_mid, opp_tip, opp_dy,
                allow_quinte=True, allow_low_drop=True,
            )
            p_in, y_in = self._slew_wrist(p_in, y_in, 0.14)
            return self._out(_FW_IDLE, _ARM_NEUT, pline, p_in, y_in)

        # PRIORITY 1: Active Lunge / Hold completion (lock cut line for the entire lunge)
        if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD):
            if not self._lunge_init:
                if row > 0.5 and reason == _R_PARRY:
                    self._locked_line = self._riposte_line
                    self._locked_tgt = "cheek_r" if self._locked_line == _L_S6 else "mask"
                else:
                    self._locked_line, self._locked_tgt = self._open_line_cut(opp_line, self._ex_idx)
                self._lunge_init = True
            if self._was_parried_cd > 0 or (my_bl > 0.16 and not (row > 0.5 and reason == _R_PARRY)):
                line = _L_S6 if my_line in (_L_Q4, _L_S7) else _L_Q4
                pr, yr = _aim_sabre_target(dist, my_fw, my_arm, opp_fw, line, "mask")
                p_cmd, y_cmd = _aim_wrist_extended(line, pr, yr)
                return self._out(self._safe_fw(_FW_REC, my_fw, my_x), _ARM_EXT, line, p_cmd, y_cmd)
            pr, yr = _aim_sabre_target(
                dist, my_fw, my_arm, opp_fw, self._locked_line, self._locked_tgt, opp_wrist
            )
            p_cmd, y_cmd = _aim_wrist_extended(self._locked_line, pr, yr)
            fw = _FW_LUNGE if (my_fw == _ST_LUNGE_DRIVE and dist > 1.38) else _FW_REC
            return self._out(self._safe_fw(fw, my_fw, my_x), _ARM_EXT, self._locked_line, p_cmd, y_cmd)

        self._lunge_init = False

        # PRIORITY 2: Close-Quarters Infighting (< 1.32 m when RoW >= 0 and not vs PiL)
        if dist < 1.32 and row >= 0.0 and reason != _R_PIL:
            line = _L_Q4 if (self._ex_tick % 10 < 5) else _L_S6
            pr, yr = _aim_sabre_target(dist, my_fw, my_arm, opp_fw, line, "mask")
            p_cmd, y_cmd = _aim_wrist_extended(line, pr, yr)
            return self._out(self._safe_fw(_FW_RET, my_fw, my_x), _ARM_RET, line, p_cmd, y_cmd)

        # PRIORITY 3: Earned ParryRiposte / BeatAttack / AttackNo / opp_bind_loss > 0.08
        if (
            (row > 0.5 and reason in (_R_PARRY, _R_BEAT))
            or (row >= -0.1 and reason == _R_ATTACK_NO)
            or (opp_bl > 0.08 and row >= 0.0)
        ):
            if row > 0.5 and reason == _R_PARRY:
                line = self._riposte_line
                tgt = (
                    "flank"
                    if (line == _L_S6 and self._ex_idx % 2 == 1)
                    else ("cheek_r" if line == _L_S6 else "mask")
                )
                lunge_d = 2.40
            elif reason == _R_ATTACK_NO:
                line, tgt = self._open_line_cut(opp_line, self._ex_idx)
                lunge_d = 1.96 if opp_arm < 0.65 else 2.28
            else:
                line, tgt = self._open_line_cut(opp_line, self._ex_idx)
                lunge_d = 2.26 if opp_bl >= 0.08 else 1.96
            pr, yr = _aim_sabre_target(dist, my_fw, 1.0, opp_fw, line, tgt, opp_wrist)
            p_cmd, y_cmd = _aim_wrist_extended(line, pr, yr)
            fw = _FW_LUNGE if (1.35 <= dist <= lunge_d) else _FW_ADV
            return self._out(self._safe_fw(fw, my_fw, my_x), _ARM_EXT, line, p_cmd, y_cmd)

        # PRIORITY 4: Bind-loss disengage
        if my_bl > 0.14:
            line = _L_S6 if my_line in (_L_Q4, _L_S7) else _L_Q4
            pr, yr = _aim_sabre_target(dist, my_fw, 1.0, opp_fw, line, "mask")
            p_cmd, y_cmd = _aim_wrist_extended(line, pr, yr)
            return self._out(
                self._safe_fw(_FW_RET if dist < 1.85 else _FW_ADV, my_fw, my_x),
                _ARM_EXT, line, p_cmd, y_cmd,
            )

        # PRIORITY 5: Opponent holds RoW (< -0.5)
        if row < -0.5:
            if reason == _R_PIL:
                if dist > 2.72:
                    pline, p_in, y_in = self._parry_cmd(
                        dist, my_line, opp_line, opp_arm, opp_foible, opp_mid, opp_tip, opp_dy,
                        allow_quinte=False,
                    )
                    return self._out(self._safe_fw(_FW_ADV, my_fw, my_x), _ARM_NEUT, pline, p_in, y_in)
                pt = opp_foible if float(opp_foible[0]) >= 0.15 else opp_mid
                line, p_cmd, y_cmd = self._beat_cmd(my_line, pt)
                return self._out(self._safe_fw(_FW_ADV, my_fw, my_x), _ARM_EXT, line, p_cmd, y_cmd)

            # Seed 1: Wrist/Forearm Stop-Cut when attacker opens arm inside measure
            if opp_arm < 0.45 and 1.90 <= dist <= 2.35 and opp_fw != _ST_LUNGE_DRIVE:
                line = _L_S6 if opp_line in (_L_Q4, _L_S7, _L_Q5) else _L_Q4
                pr, yr = _aim_sabre_target(dist, my_fw, 1.0, opp_fw, line, "wrist", opp_wrist)
                p_cmd, y_cmd = _aim_wrist_extended(line, pr, yr)
                return self._out(
                    self._safe_fw(_FW_RET if dist < 2.15 else _FW_IDLE, my_fw, my_x),
                    _ARM_EXT, line, p_cmd, y_cmd,
                )

            # Seed 2: Beat-Attack counter vs extended continuous marchers (e.g. KoraBot)
            if (
                reason == _R_ATTACK
                and opp_arm >= 0.72
                and opp_fw != _ST_LUNGE_DRIVE
                and 2.00 <= dist <= 2.65
                and float(opp_foible[0]) >= 0.14
            ):
                line, p_cmd, y_cmd = self._beat_cmd(my_line, opp_foible)
                return self._out(self._safe_fw(_FW_ADV, my_fw, my_x), _ARM_EXT, line, p_cmd, y_cmd)

            # Seed 3: Pull-Short into AttackNo + 5-Line Sabre Parry Wall (never sit static at < 1.90 m vs marchers!)
            pline, p_in, y_in = self._parry_cmd(
                dist, my_line, opp_line, opp_arm, opp_foible, opp_mid, opp_tip, opp_dy,
                allow_quinte=True, allow_low_drop=True,
            )
            p_in, y_in = self._slew_wrist(p_in, y_in, 0.13)
            should_pull = (
                (opp_fw == _ST_LUNGE_DRIVE and 2.12 <= dist <= 2.68)
                or (opp_fwd_vx > 0.85 and 2.15 <= dist <= 2.68)
                or (opp_fw != _ST_LUNGE_DRIVE and opp_fwd_vx > 0.30 and dist < 1.90)
                or dist < 1.50
            )
            fw = _FW_RET if (should_pull and my_x > -5.50) else _FW_IDLE
            return self._out(self._safe_fw(fw, my_fw, my_x), _ARM_NEUT, pline, p_in, y_in)

        # PRIORITY 6: We hold Attack RoW (> 0.5)
        if row > 0.5:
            if opp_line == _L_Q5 and dist <= 2.35:
                pr, yr = _aim_sabre_target(dist, my_fw, 1.0, opp_fw, _L_S6, "flank", opp_wrist)
                p_cmd, y_cmd = _aim_wrist_extended(_L_S6, pr, yr)
                fw = _FW_LUNGE if dist <= 2.20 else _FW_ADV
                return self._out(self._safe_fw(fw, my_fw, my_x), _ARM_EXT, _L_S6, p_cmd, y_cmd)
            if opp_arm >= 0.68 and 1.96 <= dist <= 2.55 and opp_bl < 0.05 and float(opp_foible[0]) >= 0.14:
                line, p_cmd, y_cmd = self._beat_cmd(my_line, opp_foible)
                return self._out(self._safe_fw(_FW_ADV, my_fw, my_x), _ARM_EXT, line, p_cmd, y_cmd)
            line, tgt = self._open_line_cut(opp_line, self._ex_idx)
            pr, yr = _aim_sabre_target(dist, my_fw, 1.0, opp_fw, line, tgt, opp_wrist)
            p_cmd, y_cmd = _aim_wrist_extended(line, pr, yr)
            lunge_d = 1.92 if is_parry_wall else 2.24
            fw = _FW_LUNGE if dist <= lunge_d else _FW_ADV
            return self._out(self._safe_fw(fw, my_fw, my_x), _ARM_EXT, line, p_cmd, y_cmd)

        # PRIORITY 7: Neutral Box Opening & Patient Counter-Attack / Parry-Wall Bait
        if self._ex_tick < 6 and (self._opp_rush_ema > 0.22 or self._ex_idx % 3 != 2):
            pline, p_in, y_in = self._parry_cmd(
                dist, my_line, opp_line, opp_arm, opp_foible, opp_mid, opp_tip, opp_dy,
                allow_quinte=False, allow_low_drop=True,
            )
            p_in, y_in = self._slew_wrist(p_in, y_in, 0.12)
            return self._out(self._safe_fw(_FW_RET, my_fw, my_x), _ARM_NEUT, pline, p_in, y_in)

        # Immediate under-cut if opponent holds Quinte (5)
        if opp_line == _L_Q5 and dist <= 2.35:
            pr, yr = _aim_sabre_target(dist, my_fw, 1.0, opp_fw, _L_S6, "flank", opp_wrist)
            p_cmd, y_cmd = _aim_wrist_extended(_L_S6, pr, yr)
            fw = _FW_LUNGE if dist <= 2.20 else _FW_ADV
            return self._out(self._safe_fw(fw, my_fw, my_x), _ARM_EXT, _L_S6, p_cmd, y_cmd)

        # Beat extended blades (opp_arm >= 0.65) in 2.02-2.65 m
        if opp_arm >= 0.65 and 2.02 <= dist <= 2.65 and float(opp_foible[0]) >= 0.14:
            line, p_cmd, y_cmd = self._beat_cmd(my_line, opp_foible)
            return self._out(self._safe_fw(_FW_ADV, my_fw, my_x), _ARM_EXT, line, p_cmd, y_cmd)

        # Hold compact Sabre parry bait at 1.98-2.25 m instead of blindly lunging into ARM_NEUT parry walls!
        # Only break into a close (< 1.82 m) open-line cut if opponent stalls > 36 ticks without attacking.
        approach_floor = 1.92 if (is_parry_wall or opp_arm < 0.65) else 2.15
        if dist > approach_floor:
            pline, p_in, y_in = self._parry_cmd(
                dist, my_line, opp_line, opp_arm, opp_foible, opp_mid, opp_tip, opp_dy,
                allow_quinte=False, allow_low_drop=True,
            )
            p_in, y_in = self._slew_wrist(p_in, y_in, 0.12)
            return self._out(self._safe_fw(_FW_ADV, my_fw, my_x), _ARM_NEUT, pline, p_in, y_in)

        line, tgt = self._open_line_cut(opp_line, self._ex_idx)
        pr, yr = _aim_sabre_target(dist, my_fw, 1.0, opp_fw, line, tgt, opp_wrist)
        p_cmd, y_cmd = _aim_wrist_extended(line, pr, yr)
        return self._out(self._safe_fw(_FW_LUNGE, my_fw, my_x), _ARM_EXT, line, p_cmd, y_cmd)
