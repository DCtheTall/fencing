"""AxelBot — Coach Axel's Pure-Python Deterministic Heuristic Bot (`sabre_v1`, Phase 7.1.3).

Synthesizes three FIE Sabre tactical pillars engineered specifically for Phase 7.1.3
(`weapon="sabre"`, `blade_segments=10`, `OBS_DIM=51`, `max_wrist_pitch_up=1.45 rad`,
`max_wrist_pitch_down=1.05 rad`, `max_wrist_yaw=1.30 rad`, smooth `cut_drop` over
`[-0.75, 0.0]`, flatter `Quinte` `line_yaw_bias=-0.95 rad`, and light-graze cut fix):

1. High-Arc Overhead Head Chop & Compound Disengage Cuts:
   - Continuous multi-tick sweeping cuts (`v_normal >> 0.95 m/s`, `u >= 0.35`) with
     hip-drop lunge lift (`+0.10 rad`), close-range `ARM_RET` infighting (`dist < 1.28 m`),
     head-feint-to-flank disengages (`Quarte -> Sixte`), wide-yaw sideways-flex cheek whips
     (`k_yaw = 0.95x`), and immediate under-`Quinte` flank drives.
2. Smooth-Blend 5-Line `Quinte` / Knuckle-Bow Parry-Riposte Fortress:
   - Exact closed-form Phase 7.1.3 inverse `_sabre_pitch_cmd` & `_sabre_yaw_cmd`,
     physical-angle slewing across guard-line transitions (eliminating `Quinte <-> Quarte`
     `sabre_upright` spikes), point-up standing chest shield (`+0.10..+0.42 rad`) with
     inward-clamped 3D guard-offset blade interception, selective `Quinte (4)` overhead
     head parries (`yaw = -1.02 rad`), and instant S2000 ripostes (`obs[48] == 0.8`).
3. Sideways Beat-Attack, `PointInLine` Break & Pull-Short `AttackNo` Reprise:
   - Zero-`Planting` 16-tick reversal-guarded footwork + rear-OOB safety (`-5.55 / -6.15 m`),
     anti-simultaneous neutral draw-parry discipline, outer-measure beat sweeps on
     extended blades / `PointInLine`, closing-velocity-adaptive lunge gating, and
     immediate `LungeDrive` abort (`FW_REC`) if parried.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Phase 7.1.3 Sabre wrist ROM (crates/sim-core/src/blade.rs)
_MAX_PITCH_UP = 1.45
_MAX_PITCH_DOWN = 1.05
_MAX_YAW = 1.30

# Action commands (FootworkCmd::Fleche = 5 is banned in Sabre -> never emitted)
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4

_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

# Canonical Sabre guard lines (obs[8] = line / 3.0)
_L_Q4 = 0
_L_S6 = 1
_L_S7 = 2
_L_O8 = 3
_L_Q5 = 4

# Observed FootworkState codes
_ST_ENGARDE = 0
_ST_REACH = 1
_ST_CLOSE = 2
_ST_PLANT = 3
_ST_LUNGE = 4
_ST_LHOLD = 5
_ST_REC = 6

# RoW Reason codes (round(obs[48] * 5.0))
_R_NONE = 0
_R_PIL = 1
_R_ATK = 2
_R_BEAT = 3
_R_PARRY = 4
_R_ATKNO = 5

_GUARD_DY = (0.02, 0.02, -0.34, -0.34, 0.36)
_GUARD_DZ = (-0.045, 0.265, -0.055, 0.285, 0.225)
_BIAS_P = (0.04, 0.04, -0.14, -0.14, 0.08)
_BIAS_Y = (0.0, 0.0, 0.0, 0.0, -0.95)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _sabre_pitch_cmd(desired_rad: float, arm_ext: float, line: int) -> float:
    """Exact Phase 7.1.3 inverse of fencer.rs:1009-1058 smooth monotonic `cut_drop`."""
    if line in (_L_Q4, _L_S6):
        ext_factor = _clamp((0.82 - arm_ext) / 0.32, 0.0, 1.0)
        base_bias = 0.04 + 1.24 * ext_factor
        if desired_rad >= base_bias:
            return _clamp((desired_rad - base_bias) / _MAX_PITCH_UP, 0.0, 1.0)
        slope = _MAX_PITCH_DOWN + 1.24 * ext_factor / 0.75
        in_p = (desired_rad - base_bias) / slope
        if in_p >= -0.75:
            return _clamp(in_p, -0.75, 0.0)
        return _clamp((desired_rad - 0.04) / _MAX_PITCH_DOWN, -1.0, -0.75)

    diff = desired_rad - _BIAS_P[line]
    if diff >= 0.0:
        return _clamp(diff / _MAX_PITCH_UP, 0.0, 1.0)
    return _clamp(diff / _MAX_PITCH_DOWN, -1.0, 0.0)


def _sabre_yaw_cmd(desired_rad: float, line: int) -> float:
    """Exact Phase 7.1.3 inverse for lateral wrist yaw (1.30 rad ROM, Quinte -0.95 bias)."""
    return _clamp((desired_rad - _BIAS_Y[line]) / _MAX_YAW, -1.0, 1.0)


def _guard_world_offset(line: int, pitch: float, arm_ext: float) -> tuple[float, float]:
    dy = _GUARD_DY[line] if 0 <= line < 5 else 0.02
    dz = _GUARD_DZ[line] if 0 <= line < 5 else 0.265
    if line in (_L_Q4, _L_S6) and arm_ext < 0.82 and pitch > 0.0:
        ext_f = _clamp((0.82 - arm_ext) / 0.32, 0.0, 1.0)
        approx_su = ext_f * _clamp(pitch / 1.28, 0.0, 1.0)
        dy -= 0.18 * approx_su
    return dy, dz


class AxelBot(BaseFencerBot):
    """Coach Axel's Pure-Python Deterministic Heuristic FIE Sabre Bot (`sabre_v1`)."""

    name: str = "AxelBot"

    def __init__(self) -> None:
        self.reset(1, "sabre")

    def reset(self, side: int = 1, weapon: str = "sabre") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._rev_cool = 0
        self._last_dir = 0
        self._prev_fw = _ST_ENGARDE
        self._prev_phase = 0
        self._ex_ticks = 0
        self._ex_idx = 0
        self._lunge_ticks = 0
        self._lhold_ticks = 0
        self._riposte_ticks = 0
        self._beat_ticks = 0
        self._beat_cd = 0
        self._q5_hold = 0
        self._parry_line = _L_Q4
        self._parry_hold = 0
        self._cut_style = 0
        self._prev_tip_y = 0.0
        self._last_p_rad = 0.22
        self._last_y_rad = 0.0

        self._simul_halts = 0
        self._prev_scores_diff = 0.0
        self._prev_row = 0.0
        self._opp_rush_ema = 0.35
        self._opp_parry_ema = 0.35
        self._opp_quinte_ema = 0.20
        self._opp_parry_conceded = 0
        self._saw_rush = False
        self._saw_opp_parry = False
        self._saw_quinte = False
        self._opp_idle_ticks = 0
        self._plan = 0

    def _update_fw(self, fw: int) -> None:
        if self._prev_fw in (_ST_REACH, _ST_CLOSE) and fw == _ST_ENGARDE:
            self._rev_cool = 16
        elif self._rev_cool > 0:
            self._rev_cool -= 1
        self._prev_fw = fw

    def _safe_fw(self, desired_fw: int, fw: int, my_x: float, my_vx: float) -> int:
        if my_x < -5.85 and desired_fw == _FW_RET:
            desired_fw = _FW_IDLE
        if my_x < -6.15 and desired_fw in (_FW_IDLE, _FW_RET):
            desired_fw = _FW_ADV
        if desired_fw in (_FW_ADV, _FW_RET):
            d = 1 if desired_fw == _FW_ADV else -1
            if fw in (_ST_REACH, _ST_CLOSE):
                cur_d = 1 if my_vx > 0.05 else (-1 if my_vx < -0.05 else self._last_dir)
                if cur_d != 0 and d != cur_d:
                    return _FW_IDLE
                self._last_dir = cur_d if cur_d != 0 else d
            elif (
                fw == _ST_ENGARDE
                and self._rev_cool > 0
                and self._last_dir != 0
                and d != self._last_dir
            ):
                return _FW_IDLE
            else:
                self._last_dir = d
        return desired_fw

    def _slew_rad(self, p_rad: float, y_rad: float, rate: float = 0.14) -> tuple[float, float]:
        dp = _clamp(p_rad - self._last_p_rad, -rate, rate)
        dy = _clamp(y_rad - self._last_y_rad, -rate, rate)
        self._last_p_rad = _clamp(self._last_p_rad + dp, -_MAX_PITCH_DOWN, _MAX_PITCH_UP)
        self._last_y_rad = _clamp(self._last_y_rad + dy, -_MAX_YAW, _MAX_YAW)
        return self._last_p_rad, self._last_y_rad

    def _out_rad(
        self,
        fw: int,
        arm: int,
        line: int,
        p_rad: float,
        y_rad: float,
        arm_est: float,
        slew_rate: float | None = None,
    ) -> np.ndarray:
        if slew_rate is not None:
            p_rad, y_rad = self._slew_rad(p_rad, y_rad, slew_rate)
        else:
            self._last_p_rad = _clamp(p_rad, -_MAX_PITCH_DOWN, _MAX_PITCH_UP)
            self._last_y_rad = _clamp(y_rad, -_MAX_YAW, _MAX_YAW)
        p_cmd = _sabre_pitch_cmd(self._last_p_rad, arm_est, line)
        y_cmd = _sabre_yaw_cmd(self._last_y_rad, line)
        return np.array(
            [float(fw), float(arm), float(line), float(p_cmd), float(y_cmd)],
            dtype=np.float32,
        )

    def _on_exchange_end(self, score_diff: float) -> None:
        delta = score_diff - self._prev_scores_diff
        if abs(delta) < 1e-4:
            self._simul_halts += 1
        elif delta < 0.0:
            if self._saw_opp_parry:
                self._opp_parry_conceded += 1
        else:
            self._opp_parry_conceded = max(0, self._opp_parry_conceded - 1)
        self._prev_scores_diff = score_diff

        a = 0.35
        self._opp_rush_ema += a * ((1.0 if self._saw_rush else 0.0) - self._opp_rush_ema)
        self._opp_parry_ema += a * ((1.0 if self._saw_opp_parry else 0.0) - self._opp_parry_ema)
        self._opp_quinte_ema += a * ((1.0 if self._saw_quinte else 0.0) - self._opp_quinte_ema)

        self._saw_rush = False
        self._saw_opp_parry = False
        self._saw_quinte = False
        self._ex_idx += 1

        if self._simul_halts >= 1 or self._opp_rush_ema > 0.45:
            self._plan = (0, 2, 0, 1)[self._ex_idx % 4]
        elif self._opp_parry_ema > 0.45 or self._opp_parry_conceded >= 1:
            self._plan = (0, 2, 1, 3)[self._ex_idx % 4]
        else:
            self._plan = (0, 1, 2, 3)[self._ex_idx % 4]

    def _dynamic_cut_arc(
        self,
        dist: float,
        my_fw: int,
        opp_line: int,
        t: int,
        is_riposte: bool = False,
    ) -> tuple[int, int, float, float, float]:
        arm = _ARM_RET if dist < 1.28 else _ARM_EXT
        arm_val = 0.0 if arm == _ARM_RET else 1.0
        lunge_lift = 0.10 if my_fw in (_ST_LUNGE, _ST_LHOLD) else 0.0

        if is_riposte:
            prog = _clamp(t / 5.0, 0.0, 1.0)
            line = _L_S6 if (self._parry_line == _L_Q4 or opp_line == _L_Q4) else _L_Q4
            lunge_lift_rip = 0.08 if my_fw in (_ST_LUNGE, _ST_LHOLD) else 0.0
            if opp_line == _L_Q5:
                p_rad = 0.04 + lunge_lift_rip - 0.28 * prog
                y_rad = (-0.35 + 0.85 * prog) if line == _L_S6 else (0.35 - 0.85 * prog)
            else:
                p_rad = 0.16 + lunge_lift_rip - 0.42 * prog
                y_rad = (-0.28 + 0.68 * prog) if line == _L_Q4 else (0.28 - 0.68 * prog)
            return arm, line, p_rad, y_rad, arm_val

        style = self._cut_style % 4
        if opp_line == _L_Q5:
            style = 3
        elif opp_line in (_L_S7, _L_O8):
            style = 0
        elif self._opp_quinte_ema < 0.15 and opp_line == _L_Q4 and style == 3:
            style = 0

        if style == 0:
            prog = _clamp(max(0, t - 1) / 6.0, 0.0, 1.0)
            line = _L_S6 if opp_line == _L_Q4 else _L_Q4
            p_rad = (
                (0.92 + lunge_lift)
                if t <= 1
                else _clamp(0.75 + lunge_lift - 1.10 * prog, -0.32, 0.90)
            )
            y_rad = (-0.10 + 0.22 * prog) if line == _L_Q4 else (0.10 - 0.22 * prog)
            return arm, line, p_rad, y_rad, arm_val
        if style == 1:
            if t <= 2:
                return arm, _L_Q4, 0.68 + lunge_lift, -0.18, arm_val
            prog = _clamp((t - 2) / 5.0, 0.0, 1.0)
            p_rad = _clamp(0.24 + lunge_lift - 0.50 * prog, -0.32, 0.45)
            y_rad = 0.15 + 0.72 * prog
            return arm, _L_S6, p_rad, y_rad, arm_val
        if style == 2:
            prog = _clamp(t / 6.0, 0.0, 1.0)
            line = _L_Q4 if opp_line != _L_Q4 else _L_S6
            p_rad = _clamp(0.32 + lunge_lift - 0.48 * prog, -0.28, 0.48)
            y_rad = (-0.75 + 1.38 * prog) if line == _L_Q4 else (0.75 - 1.38 * prog)
            return arm, line, p_rad, y_rad, arm_val

        prog = _clamp(t / 5.0, 0.0, 1.0)
        line = _L_S6 if opp_line != _L_S6 else _L_Q4
        p_rad = _clamp(0.12 + lunge_lift - 0.30 * prog, -0.25, 0.28)
        y_rad = (-0.42 + 1.08 * prog) if line == _L_S6 else (0.42 - 1.08 * prog)
        return arm, line, p_rad, y_rad, arm_val

    def _parry_shield(
        self,
        dist: float,
        my_x: float,
        my_vx: float,
        my_fw: int,
        my_arm: float,
        opp_fw: int,
        row: float,
        n3_x: float,
        n3_y: float,
        n3_z: float,
        tip_y: float,
        tip_vy: float,
        allow_retreat: bool = True,
        opp_arm: float = 0.42,
    ) -> tuple[int, int, float, float, float | None]:
        in_rec = my_fw in (_ST_LUNGE, _ST_LHOLD, _ST_REC)
        high_threat = (
            not in_rec
            and dist < 2.26
            and (
                (tip_y > 0.24 and (tip_vy < -0.55 or opp_fw == _ST_LUNGE))
                or (n3_y > 0.26 and opp_fw == _ST_LUNGE)
            )
        )
        if high_threat:
            self._q5_hold = 3
        elif in_rec or (tip_y < 0.14 and n3_y < 0.14):
            self._q5_hold = 0
        elif self._q5_hold > 0:
            self._q5_hold -= 1

        fw = _FW_IDLE
        if allow_retreat and my_x > -5.55:
            if opp_fw == _ST_LUNGE and dist > 1.98:
                fw = _FW_RET
            elif row < -0.5 and opp_arm > 0.70 and dist < 2.28:
                fw = _FW_RET
        if dist > 2.65 and opp_fw != _ST_LUNGE:
            fw = _FW_ADV
        fw = self._safe_fw(fw, my_fw, my_x, my_vx)

        if self._q5_hold > 0 and row <= 0.0:
            self._parry_line = _L_Q5
            return fw, _L_Q5, 0.08, -1.02, None

        if self._parry_hold > 0:
            self._parry_hold -= 1
        else:
            self._parry_line = _L_Q4 if n3_z < 0.09 else _L_S6
            self._parry_hold = 3

        if n3_y < -0.02 or (opp_arm > 0.70 and n3_y < 0.03):
            p_des = _clamp(0.06 + 0.35 * n3_y, 0.01, 0.10)
        else:
            p_des = _clamp(0.14 + 0.45 * n3_y, 0.10, 0.40)
        dx = max(0.32, n3_x)
        dz = n3_z - _GUARD_DZ[self._parry_line]
        raw_y = math.atan2(dz, dx)
        micro = (
            (0.08 if (self._ex_ticks % 6 < 3) else -0.08)
            if (opp_arm > 0.70 and dist < 2.45)
            else 0.0
        )
        if self._parry_line == _L_Q4:
            y_des = _clamp(raw_y + micro, -0.10, 0.24)
        else:
            y_des = _clamp(raw_y + micro, -0.45, 0.05)

        slew = None if self._last_y_rad < -0.60 else 0.14
        return fw, self._parry_line, p_des, y_des, slew

    def act(self, obs: np.ndarray) -> np.ndarray:
        dist = float(obs[0]) * 7.0
        closing = float(obs[1]) * 5.0
        my_x = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        my_p = float(obs[14])
        row = float(obs[43])
        score_diff = float(obs[46]) * 15.0
        phase = int(round(float(obs[47]) * 4.0))
        rsn = int(round(float(obs[48]) * 5.0))
        opp_bl = float(obs[50])

        dy_off, dz_off = _guard_world_offset(my_line, my_p, my_arm)
        n3_x = float(obs[36])
        n3_y = float(obs[37]) + dy_off
        n3_z = float(obs[38]) + dz_off
        tip_y = float(obs[40]) + dy_off

        if phase != 0:
            if self._prev_phase == 0:
                self._on_exchange_end(score_diff)
            self._prev_phase = phase
            self._ex_ticks = 0
            self._lunge_ticks = 0
            self._lhold_ticks = 0
            self._riposte_ticks = 0
            self._beat_ticks = 0
            self._beat_cd = 0
            self._q5_hold = 0
            self._parry_hold = 0
            self._opp_idle_ticks = 0
            self._update_fw(my_fw)
            self._prev_tip_y = tip_y
            return self._out_rad(_FW_IDLE, _ARM_NEUT, _L_Q4, 0.22, 0.0, my_arm)

        self._prev_phase = 0
        self._ex_ticks += 1
        self._update_fw(my_fw)
        if self._beat_cd > 0:
            self._beat_cd -= 1
        tip_vy = (tip_y - self._prev_tip_y) * 60.0
        self._prev_tip_y = tip_y

        if self._ex_ticks <= 10 and (opp_fw in (_ST_REACH, _ST_LUNGE) or closing > 1.2):
            self._saw_rush = True
        if opp_line == _L_Q5:
            self._saw_quinte = True
        if row < -0.5 and rsn == _R_PARRY and self._prev_row >= 0.0:
            self._saw_opp_parry = True
        self._prev_row = row
        if opp_fw == _ST_ENGARDE and opp_arm < 0.65:
            self._opp_idle_ticks += 1
        else:
            self._opp_idle_ticks = 0

        # 1. Exit LungeHold swiftly
        if my_fw == _ST_LHOLD:
            self._lhold_ticks += 1
            if row < -0.2 or self._lhold_ticks >= 2:
                _, line, pr, yr, _ = self._parry_shield(
                    dist, my_x, my_vx, my_fw, my_arm, opp_fw, row,
                    n3_x, n3_y, n3_z, tip_y, tip_vy, allow_retreat=False,
                )
                return self._out_rad(_FW_REC, _ARM_NEUT, line, pr, yr, my_arm)
            arm, line, pr, yr, ae = self._dynamic_cut_arc(
                dist, my_fw, opp_line, self._lunge_ticks + self._lhold_ticks,
            )
            return self._out_rad(_FW_IDLE, arm, line, pr, yr, ae)
        self._lhold_ticks = 0

        # 2. Recovering: shield with ARM_NEUT
        if my_fw == _ST_REC:
            self._lunge_ticks = 0
            _, line, pr, yr, slew = self._parry_shield(
                dist, my_x, my_vx, my_fw, my_arm, opp_fw, row,
                n3_x, n3_y, n3_z, tip_y, tip_vy, allow_retreat=False,
            )
            return self._out_rad(_FW_IDLE, _ARM_NEUT, line, pr, yr, my_arm, slew_rate=slew)

        # 3. Active LungeDrive: abort immediately if parried
        if my_fw == _ST_LUNGE:
            self._lunge_ticks += 1
            if row < -0.5 and rsn == _R_PARRY:
                _, line, pr, yr, _ = self._parry_shield(
                    dist, my_x, my_vx, my_fw, my_arm, opp_fw, row,
                    n3_x, n3_y, n3_z, tip_y, tip_vy, allow_retreat=False,
                )
                return self._out_rad(_FW_REC, _ARM_NEUT, line, pr, yr, my_arm)
            is_rip = row > 0.5 and rsn == _R_PARRY
            arm, line, pr, yr, ae = self._dynamic_cut_arc(
                dist, my_fw, opp_line, self._lunge_ticks, is_riposte=is_rip,
            )
            return self._out_rad(_FW_LUNGE, arm, line, pr, yr, ae)
        self._lunge_ticks = 0

        # 4. S2000 ParryRiposte conversion
        if row > 0.5 and rsn == _R_PARRY:
            self._riposte_ticks += 1
            arm, line, pr, yr, ae = self._dynamic_cut_arc(
                dist, my_fw, opp_line, self._riposte_ticks, is_riposte=True,
            )
            fw = _FW_LUNGE if (dist > 1.48 and my_cd <= 0.0) else _FW_IDLE
            return self._out_rad(fw, arm, line, pr, yr, ae)
        self._riposte_ticks = 0

        # 5. BeatAttack / opp_bind_loss / AttackNo / opp recovering reprise
        reprise_ready = (
            (row > 0.5 and rsn == _R_BEAT)
            or opp_bl > 0.10
            or (rsn == _R_ATKNO and row >= -0.1)
            or (opp_fw in (_ST_LHOLD, _ST_REC) and row >= -0.1)
        )
        lunge_cap = 1.98 if closing < -0.35 else 2.24
        if reprise_ready and my_cd <= 0.0 and dist <= lunge_cap:
            self._cut_style = (self._ex_idx + self._opp_parry_conceded) % 4
            arm, line, pr, yr, ae = self._dynamic_cut_arc(dist, my_fw, opp_line, 1)
            return self._out_rad(_FW_LUNGE, arm, line, pr, yr, ae)

        # 6. Defense when losing RoW (unless opponent holding Point-in-Line)
        if row < -0.5 and rsn != _R_PIL:
            fw, line, pr, yr, slew = self._parry_shield(
                dist, my_x, my_vx, my_fw, my_arm, opp_fw, row,
                n3_x, n3_y, n3_z, tip_y, tip_vy, allow_retreat=True, opp_arm=opp_arm,
            )
            return self._out_rad(fw, _ARM_NEUT, line, pr, yr, my_arm, slew_rate=slew)

        # 7. Anti-simultaneous guard
        opp_threatening = opp_fw in (_ST_REACH, _ST_CLOSE, _ST_LUNGE) or opp_arm >= 0.72
        if abs(row) < 0.2 and opp_threatening and rsn != _R_PIL:
            fw, line, pr, yr, slew = self._parry_shield(
                dist, my_x, my_vx, my_fw, my_arm, opp_fw, row,
                n3_x, n3_y, n3_z, tip_y, tip_vy, allow_retreat=True, opp_arm=opp_arm,
            )
            return self._out_rad(fw, _ARM_NEUT, line, pr, yr, my_arm, slew_rate=slew)

        # 8. Break Point-in-Line or extended arm (never while retreating)
        retreating_now = my_fw in (_ST_REACH, _ST_CLOSE) and my_vx < -0.05
        if not retreating_now and (
            rsn == _R_PIL
            or (opp_arm > 0.65 and 2.00 <= dist <= 2.48 and self._beat_cd == 0 and row >= 0.0)
        ):
            self._beat_ticks += 1
            if self._beat_ticks <= 4:
                b_line = _L_Q4 if n3_z < 0.08 else _L_S6
                b_p = _clamp(n3_y, -0.45, 0.55)
                sweep = (-0.42, 0.42, -0.42, 0.42)[self._beat_ticks - 1]
                b_y = _clamp(n3_z - _GUARD_DZ[b_line] + sweep, -0.80, 0.80)
                fw = self._safe_fw(_FW_ADV if dist > 2.15 else _FW_IDLE, my_fw, my_x, my_vx)
                return self._out_rad(fw, _ARM_EXT, b_line, b_p, b_y, 1.0)
            self._beat_ticks = 0
            self._beat_cd = 12
        else:
            self._beat_ticks = 0

        # 9. Plan-driven box & tempo
        if self._plan == 0 and self._ex_ticks < 32:
            fw, line, pr, yr, slew = self._parry_shield(
                dist, my_x, my_vx, my_fw, my_arm, opp_fw, row,
                n3_x, n3_y, n3_z, tip_y, tip_vy, allow_retreat=True,
            )
            return self._out_rad(fw, _ARM_NEUT, line, pr, yr, my_arm, slew_rate=slew)

        if self._plan == 2 and dist >= 2.80 and self._ex_ticks <= 20:
            return self._out_rad(_FW_IDLE, _ARM_EXT, _L_S6, 0.02, -0.08, 1.0)

        wait_ticks = (0, 6, 4, 11)[self._ex_idx % 4]
        if self._ex_ticks <= wait_ticks:
            fw, line, pr, yr, slew = self._parry_shield(
                dist, my_x, my_vx, my_fw, my_arm, opp_fw, row,
                n3_x, n3_y, n3_z, tip_y, tip_vy, allow_retreat=False,
            )
            return self._out_rad(fw, _ARM_NEUT, line, pr, yr, my_arm, slew_rate=slew)

        # 10. Outer-measure beat against poised wall + adaptive lunge gate
        opp_is_wall = opp_fw == _ST_ENGARDE and opp_arm < 0.65 and self._opp_idle_ticks >= 4
        if opp_is_wall and 2.00 <= dist <= 2.38 and self._beat_cd == 0 and not retreating_now:
            self._beat_ticks += 1
            if self._beat_ticks <= 3:
                b_line = _L_Q4 if n3_z < 0.08 else _L_S6
                b_p = _clamp(n3_y + 0.02, -0.25, 0.50)
                b_y = _clamp(
                    n3_z - _GUARD_DZ[b_line] + (0.42 if self._beat_ticks % 2 == 1 else -0.42),
                    -0.78,
                    0.78,
                )
                fw = self._safe_fw(_FW_ADV, my_fw, my_x, my_vx)
                return self._out_rad(fw, _ARM_EXT, b_line, b_p, b_y, 1.0)
            self._beat_ticks = 0
            self._beat_cd = 9

        if closing < -0.35:
            lunge_dist = 1.94
        elif closing > 0.60:
            lunge_dist = 2.18
        else:
            lunge_dist = 2.08

        if dist <= lunge_dist and my_cd <= 0.0 and my_fw in (_ST_ENGARDE, _ST_REACH, _ST_CLOSE):
            if opp_is_wall or self._opp_parry_ema > 0.40:
                self._cut_style = 1 if (self._ex_idx % 2 == 0) else 2
            else:
                self._cut_style = (self._ex_idx + self._opp_parry_conceded) % 4
            arm, line, pr, yr, ae = self._dynamic_cut_arc(dist, my_fw, opp_line, 0)
            return self._out_rad(_FW_LUNGE, arm, line, pr, yr, ae)

        if dist <= 2.15 and (my_cd > 0.0 or self._beat_cd > 0):
            fw, line, pr, yr, slew = self._parry_shield(
                dist, my_x, my_vx, my_fw, my_arm, opp_fw, row,
                n3_x, n3_y, n3_z, tip_y, tip_vy, allow_retreat=True,
            )
            return self._out_rad(fw, _ARM_NEUT, line, pr, yr, my_arm, slew_rate=slew)

        # 11. Threatening march
        fw = self._safe_fw(_FW_ADV, my_fw, my_x, my_vx)
        march_line = _L_Q4 if (self._ex_idx % 2 == 0) else _L_S6
        if dist > 2.38:
            return self._out_rad(fw, _ARM_NEUT, march_line, 0.24, 0.0, my_arm, slew_rate=0.14)
        return self._out_rad(fw, _ARM_EXT, march_line, 0.26, 0.0, my_arm)
