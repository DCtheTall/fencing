"""DaraBot — Pure-Python Deterministic Heuristic Olympic Sabre Bot (`sabre_v1`, Phase 7.1.3).

Break 3 Pre-Semifinal Updates (15-Touch DE vs BrynBot):
- Multi-Angle 15T Cut Rotation (`_select_cut`): eliminates deterministic pattern repeats
  (`Ex#1==Ex#10` in R3) by rotating `S6` flank whip, `Q4` inside cheek cut, and
  selective Phase 7.1.3 diagonal mask-to-flank chop (`+0.58 -> -0.40 rad`) across
  `(ex_idx + consec_losses)` and `ParryRiposte` targets.
- Tuned Chest-Parry & Responsive `Quinte` (`_parry_select`): balances low chest floor
  at `-0.25 rad` (fixing `-0.34 rad` over-the-top leaks vs `CadeBot`/`AxelBot` while
  preserving low-flank steel vs `Seed2`), `3`-tick `parry_latch`, and responsive `Quinte`
  (`tip_y_chest > 0.29`, `tip_vy < -0.88` or lunge).
- Anti-`36%-RET` Closing-Adaptive Lunge & 5-Cadence Box (`4, 11, 2, 16, 7`): tightens
  lunge range to `1.94 m` when opponent retreats (`closing < -0.35`, targeting
  `BrynBot`'s `36.1% RET` pull-short trap) while keeping `0` Planting, `0` Fleche, `0` OOB.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4

_ARM_NEUT = 0
_ARM_EXT = 1

_L_Q4 = 0
_L_S6 = 1
_L_S7 = 2
_L_O8 = 3
_L_Q5 = 4

_ST_ENGARDE = 0
_ST_REACH = 1
_ST_CLOSE = 2
_ST_LUNGE = 4
_ST_LHOLD = 5
_ST_REC = 6

_GUARD_DY = (0.02, 0.02, -0.34, -0.34, 0.36)
_GUARD_DZ = (-0.045, 0.265, -0.055, 0.285, 0.245)

_MAX_PITCH_UP = 1.45
_MAX_PITCH_DOWN = 1.05
_MAX_YAW = 1.30
_Q5_YAW_BIAS = -0.95


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _pitch_cmd(desired_rad: float, line: int, arm_ext: float) -> float:
    """Exact Phase 7.1.3 inverse of `fencer.rs:1008-1059`."""
    if line in (_L_Q4, _L_S6):
        ext_factor = _clamp((0.82 - arm_ext) / 0.32, 0.0, 1.0)
        p0 = 0.04 + 1.24 * ext_factor
        p_m75 = -0.7475
        if desired_rad >= p0:
            return _clamp((desired_rad - p0) / _MAX_PITCH_UP, -1.0, 1.0)
        if desired_rad >= p_m75:
            slope = _MAX_PITCH_DOWN + (1.24 / 0.75) * ext_factor
            return _clamp((desired_rad - p0) / slope, -0.75, 0.0)
        return _clamp((desired_rad - 0.04) / _MAX_PITCH_DOWN, -1.0, -0.75)
    bias = 0.08 if line == _L_Q5 else -0.14
    diff = desired_rad - bias
    if diff >= 0.0:
        return _clamp(diff / _MAX_PITCH_UP, -1.0, 1.0)
    return _clamp(diff / _MAX_PITCH_DOWN, -1.0, 1.0)


def _yaw_cmd(desired_rad: float, line: int) -> float:
    """Exact Phase 7.1.3 inverse for desired wrist yaw (radians)."""
    bias = _Q5_YAW_BIAS if line == _L_Q5 else 0.0
    return _clamp((desired_rad - bias) / _MAX_YAW, -1.0, 1.0)


class DaraBot(BaseFencerBot):
    """Coach Dara's deterministic pure-Python FIE Sabre bot (`sabre_v1`)."""

    name: str = "DaraBot"

    def __init__(self) -> None:
        self.reset(1, "sabre")

    def reset(self, side: int = 1, weapon: str = "sabre") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._tick = 0
        self._prev_phase = 0
        self._prev_fw = _ST_ENGARDE
        self._rev_cool = 0
        self._last_dir = 0

        self._ex_idx = 0
        self._ex_ticks = 0
        self._ex_start_diff = 0.0
        self._consec_losses = 0

        self._opp_parry_conceded = 0
        self._opp_quinte_ema = 0.10
        self._saw_opp_quinte = False

        self._my_lunge_ticks = 0
        self._lhold_ticks = 0
        self._opp_lunge_ticks = 0
        self._opp_rec_ticks = 0
        self._prev_in_pitch = 0.0
        self._prev_opp_tip_y = 0.20
        self._prev_row = 0.0
        self._prev_rsn = 0
        self._quinte_latch = 0
        self._parry_latch = 0
        self._parry_line = _L_Q4
        self._atk_ticks = 0
        self._riposte_ticks = 0
        self._beat_ticks = 0
        self._second_int_ticks = 0
        self._last_atk_line = _L_Q4
        self._last_cmd = np.array([_FW_IDLE, _ARM_NEUT, _L_Q4, -0.35, 0.0], dtype=np.float32)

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

    def _emit(self, fw: int, arm: int, line: int, in_p: float, in_y: float) -> np.ndarray:
        in_p = _clamp(in_p, -1.0, 1.0)
        in_y = _clamp(in_y, -1.0, 1.0)
        self._prev_in_pitch = in_p
        cmd = np.array([float(fw), float(arm), float(line), in_p, in_y], dtype=np.float32)
        self._last_cmd = cmd
        return cmd

    def _parry_select(
        self,
        dist: float,
        fw: int,
        opp_fw: int,
        n3_x: float,
        n3_y_chest: float,
        n3_z_ego: float,
        tip_y_chest: float,
        tip_vy: float,
    ) -> tuple[int, float, float]:
        in_rec = fw in (_ST_LUNGE, _ST_LHOLD, _ST_REC)
        high_threat = (
            not in_rec
            and dist < 2.24
            and (
                (tip_y_chest > 0.29 and (tip_vy < -0.88 or opp_fw == _ST_LUNGE))
                or n3_y_chest > 0.31
            )
        )
        if high_threat:
            self._quinte_latch = 3
        elif (tip_y_chest < 0.14 and n3_y_chest < 0.14) or in_rec:
            self._quinte_latch = 0

        if self._quinte_latch > 0:
            self._quinte_latch -= 1
            return _L_Q5, _pitch_cmd(0.14, _L_Q5, 0.42), _yaw_cmd(-1.18, _L_Q5)

        if self._parry_latch > 0:
            self._parry_latch -= 1
            line = self._parry_line
        else:
            line = _L_S6 if n3_z_ego > 0.095 else _L_Q4
            self._parry_line = line
            self._parry_latch = 3

        dz = n3_z_ego - _GUARD_DZ[line]
        if n3_y_chest > 0.05:
            des_p = 0.05
        else:
            des_p = _clamp(math.atan2(n3_y_chest - 0.01, max(n3_x, 0.35)), -0.25, -0.04)
        des_y = math.atan2(dz, max(n3_x, 0.35))
        if line == _L_Q4:
            des_y = _clamp(des_y, -0.18, 0.32)
        else:
            des_y = _clamp(des_y, -0.45, 0.12)
        return line, _pitch_cmd(des_p, line, 0.42), _yaw_cmd(des_y, line)

    def _select_cut(
        self,
        opp_line: int,
        my_arm: float,
        t: int,
        variant: int,
        is_riposte: bool = False,
    ) -> tuple[int, float, float]:
        ph = t % 8
        prog = _clamp(ph / 6.0, 0.0, 1.0)

        if opp_line == _L_Q5:
            if variant % 2 == 0:
                line = _L_S6
                des_p = -0.10 - 0.30 * prog
                des_y = 0.25 - 0.95 * prog
            else:
                line = _L_Q4
                des_p = -0.06 - 0.28 * prog
                des_y = -0.22 + 0.60 * prog
        elif is_riposte:
            if opp_line in (_L_Q4, _L_S7):
                line = _L_S6
                des_p = (0.30 - 0.58 * prog) if (variant % 2 == 0) else (0.12 - 0.46 * prog)
                des_y = 0.35 - 1.05 * prog
            else:
                line = _L_Q4
                des_p = (0.38 - 0.68 * prog) if (variant % 2 == 0) else (0.18 - 0.50 * prog)
                des_y = -0.25 + 0.65 * prog
        else:
            sel = variant % 3
            if sel == 0:
                line = _L_S6
                des_p = 0.25 - 0.55 * prog
                des_y = 0.35 - 1.05 * prog
            elif sel == 1:
                line = _L_Q4
                des_p = 0.36 - 0.66 * prog
                des_y = -0.28 + 0.70 * prog
            else:
                if self._opp_quinte_ema < 0.25:
                    line = _L_S6
                    des_p = 0.58 - 0.96 * prog
                    des_y = 0.20 - 0.88 * prog
                else:
                    line = _L_S6
                    des_p = 0.20 - 0.52 * prog
                    des_y = 0.32 - 0.98 * prog

        self._last_atk_line = line
        return line, _pitch_cmd(des_p, line, my_arm), _yaw_cmd(des_y, line)

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1

        phase = int(round(float(obs[47]) * 4.0))
        fw = int(round(float(obs[5]) * 7.0))
        opp_fw = int(round(float(obs[10]) * 7.0))
        row = float(obs[43])
        rsn = int(round(float(obs[48]) * 5.0))
        sd = float(obs[46]) * 15.0

        if phase == 0 and self._prev_phase != 0:
            if self._prev_phase == 2:
                delta = sd - self._ex_start_diff
                self._opp_quinte_ema += 0.30 * ((1.0 if self._saw_opp_quinte else 0.0) - self._opp_quinte_ema)
                if delta < -0.5:
                    self._consec_losses += 1
                elif delta > 0.5:
                    self._consec_losses = 0
            self._ex_start_diff = sd
            self._ex_idx += 1
            self._ex_ticks = 0
            self._quinte_latch = 0
            self._parry_latch = 0
            self._atk_ticks = 0
            self._riposte_ticks = 0
            self._beat_ticks = 0
            self._second_int_ticks = 0
            self._saw_opp_quinte = False
        elif phase == 0:
            self._ex_ticks += 1

        if phase == 0 and row < -0.5 and rsn == 4 and not (self._prev_row < -0.5 and self._prev_rsn == 4):
            self._opp_parry_conceded += 1

        if self._prev_fw in (_ST_REACH, _ST_CLOSE) and fw == _ST_ENGARDE:
            self._rev_cool = 16
        elif fw == _ST_ENGARDE and self._rev_cool > 0:
            self._rev_cool -= 1
        elif fw in (_ST_REACH, _ST_CLOSE):
            self._rev_cool = 0

        self._my_lunge_ticks = (self._my_lunge_ticks + 1) if fw in (_ST_LUNGE, _ST_LHOLD) else 0
        self._lhold_ticks = (self._lhold_ticks + 1) if fw == _ST_LHOLD else 0
        self._opp_lunge_ticks = (self._opp_lunge_ticks + 1) if opp_fw in (_ST_LUNGE, _ST_LHOLD) else 0
        self._opp_rec_ticks = (self._opp_rec_ticks + 1) if opp_fw in (_ST_LHOLD, _ST_REC) else 0

        dist = float(obs[0]) * 7.0
        closing = float(obs[1]) * 5.0
        my_x = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))
        my_bl = float(obs[49])

        if opp_line == _L_Q5:
            self._saw_opp_quinte = True

        ext_f = _clamp((0.82 - my_arm) / 0.32, 0.0, 1.0)
        cut_d = _clamp((self._prev_in_pitch + 0.75) / 0.75, 0.0, 1.0) if my_line in (_L_Q4, _L_S6) else 0.0
        g_dy = (_GUARD_DY[my_line] if 0 <= my_line < 5 else 0.02) - 0.18 * (ext_f * cut_d)
        g_dz = _GUARD_DZ[my_line] if 0 <= my_line < 5 else 0.0

        n3_x, n3_y, n3_z = float(obs[36]), float(obs[37]), float(obs[38])
        tip_y = float(obs[40])
        n3_y_chest = n3_y + g_dy
        n3_z_ego = n3_z + g_dz
        tip_y_chest = tip_y + g_dy
        tip_vy = (tip_y_chest - self._prev_opp_tip_y) * 60.0
        self._prev_opp_tip_y = tip_y_chest

        self._prev_fw = fw
        self._prev_phase = phase
        self._prev_row = row
        self._prev_rsn = rsn

        variant = self._ex_idx + self._consec_losses * 2

        # Lockout (170 ms window)
        if phase == 1:
            if row > -0.2:
                self._atk_ticks += 1
                line, p, y = self._select_cut(opp_line, my_arm, self._atk_ticks, variant)
                return self._emit(_FW_LUNGE if fw == _ST_LUNGE else _FW_IDLE, _ARM_EXT, line, p, y)
            line, p, y = self._parry_select(dist, fw, opp_fw, n3_x, n3_y_chest, n3_z_ego, tip_y_chest, tip_vy)
            return self._emit(self._safe_fw(_FW_RET, fw, my_x, my_vx), _ARM_NEUT, line, p, y)

        if phase != 0:
            self._second_int_ticks = 0
            return self._emit(_FW_IDLE, _ARM_NEUT, _L_Q4, _pitch_cmd(0.18, _L_Q4, 0.42), 0.0)

        # 1. LungeHold exit -> recover into opposite-line parry shield
        if fw == _ST_LHOLD and ((row <= 0.1 and self._lhold_ticks >= 2) or self._lhold_ticks >= 7):
            self._atk_ticks = 0
            rec_line = _L_Q4 if self._last_atk_line == _L_S6 else _L_S6
            return self._emit(_FW_REC, _ARM_NEUT, rec_line, _pitch_cmd(-0.08, rec_line, my_arm), 0.0)

        # 2. ParryRiposte -> instant opposite-line S2000 riposte!
        if row > 0.5 and rsn == 4:
            self._riposte_ticks += 1
            line, p, y = self._select_cut(opp_line, my_arm, self._riposte_ticks + 1, variant, is_riposte=True)
            want_fw = _FW_LUNGE if dist > 1.42 else _FW_ADV
            return self._emit(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)
        self._riposte_ticks = 0

        # 3. Bind-loss escape
        if my_bl > 0.14 and row <= 0.0:
            esc = _L_S6 if my_line == _L_Q4 else _L_Q4
            return self._emit(
                self._safe_fw(_FW_RET, fw, my_x, my_vx),
                _ARM_NEUT,
                esc,
                _pitch_cmd(0.02, esc, my_arm),
                0.0,
            )

        # 4. Opponent PointInLine -> beat first then lunge
        if row < -0.5 and rsn == 1:
            if dist > 2.45:
                return self._emit(
                    self._safe_fw(_FW_ADV, fw, my_x, my_vx),
                    _ARM_NEUT,
                    _L_Q4,
                    _pitch_cmd(0.12, _L_Q4, my_arm),
                    0.0,
                )
            self._beat_ticks += 1
            line = _L_S6 if (self._beat_ticks % 8 < 4) else _L_Q4
            dz = n3_z_ego - _GUARD_DZ[line]
            des_y = math.atan2(dz, max(n3_x, 0.35)) + (0.48 if line == _L_S6 else -0.48)
            want_fw = _FW_ADV if dist > 1.85 else _FW_LUNGE
            return self._emit(
                self._safe_fw(want_fw, fw, my_x, my_vx),
                _ARM_EXT,
                line,
                _pitch_cmd(0.0, line, my_arm),
                _yaw_cmd(des_y, line),
            )

        # 5. AttackNo / Opponent Recovering -> Reprise!
        opp_vuln = (rsn == 5 and row >= -0.1) or (
            opp_fw in (_ST_LHOLD, _ST_REC) and self._opp_rec_ticks >= 3 and row >= -0.2
        )
        if opp_vuln and dist < 2.38:
            self._atk_ticks += 1
            line, p, y = self._select_cut(opp_line, my_arm, self._atk_ticks, variant)
            want_fw = _FW_LUNGE if (dist > 1.38 and row >= -0.1) else _FW_ADV
            return self._emit(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)

        # 6. Opponent holds Attack (row < -0.5) -> Finger-Guard Shield + Pull-Short
        if row < -0.5:
            self._atk_ticks = 0
            line, p, y = self._parry_select(dist, fw, opp_fw, n3_x, n3_y_chest, n3_z_ego, tip_y_chest, tip_vy)
            want_fw = _FW_RET if (dist > 1.98 and opp_fw == _ST_LUNGE) or dist < 1.30 else _FW_IDLE
            return self._emit(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_NEUT, line, p, y)

        # 7. Second-intention probe against parry walls
        if (
            self._opp_parry_conceded >= 1
            and 1.92 < dist < 2.26
            and self._second_int_ticks == 0
            and self._ex_ticks % 28 == 12
        ):
            self._second_int_ticks = 14
        if self._second_int_ticks > 0:
            self._second_int_ticks -= 1
            if self._second_int_ticks > 8:
                return self._emit(
                    self._safe_fw(_FW_ADV, fw, my_x, my_vx),
                    _ARM_EXT,
                    _L_Q4,
                    _pitch_cmd(0.18, _L_Q4, my_arm),
                    _yaw_cmd(0.10, _L_Q4),
                )
            line, p, y = self._parry_select(dist, fw, opp_fw, n3_x, n3_y_chest, n3_z_ego, tip_y_chest, tip_vy)
            return self._emit(
                self._safe_fw(_FW_RET if dist < 2.02 else _FW_IDLE, fw, my_x, my_vx),
                _ARM_NEUT,
                line,
                p,
                y,
            )

        # 8. 5-Cadence Shield-March Box Openings (breaks 15T pattern repetition)
        cadence = (self._ex_idx + self._consec_losses) % 5
        delay = (4, 11, 2, 16, 7)[cadence]
        if self._ex_ticks < delay and dist > 2.40:
            line, p, y = self._parry_select(dist, fw, opp_fw, n3_x, n3_y_chest, n3_z_ego, tip_y_chest, tip_vy)
            return self._emit(self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_NEUT, line, p, y)

        # 9. Active Lunge Continuation
        if fw == _ST_LUNGE:
            self._atk_ticks += 1
            line, p, y = self._select_cut(opp_line, my_arm, self._atk_ticks, variant)
            return self._emit(_FW_LUNGE, _ARM_EXT, line, p, y)

        # 10. Anti-Pull-Short Closing-Adaptive Lunge Gate
        lunge_dist = 1.94 if closing < -0.35 else (2.04 + _clamp(closing * 0.08, -0.10, 0.10))
        if (
            dist <= lunge_dist
            and fw not in (_ST_LUNGE, _ST_LHOLD, _ST_REC)
            and opp_fw != _ST_LUNGE
        ):
            self._atk_ticks += 1
            line, p, y = self._select_cut(opp_line, my_arm, self._atk_ticks, variant)
            return self._emit(self._safe_fw(_FW_LUNGE, fw, my_x, my_vx), _ARM_EXT, line, p, y)

        # 11. Hold active 3D Finger-Guard shield while closing into measure
        self._atk_ticks = 0
        line, p, y = self._parry_select(dist, fw, opp_fw, n3_x, n3_y_chest, n3_z_ego, tip_y_chest, tip_vy)
        if dist < 2.15 and opp_arm > 0.65:
            want_fw = _FW_IDLE if dist > 1.85 else _FW_RET
            return self._emit(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_NEUT, line, p, y)

        want_fw = _FW_ADV if dist > 2.02 else _FW_IDLE
        return self._emit(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_NEUT, line, p, y)
