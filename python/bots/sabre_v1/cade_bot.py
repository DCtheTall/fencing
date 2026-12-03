"""CadeBot — Coach Cade's Pure-Python Deterministic Heuristic Bot for `sabre_v1`.

Engineered for Phase 7.1.3 Tunable ROM FIE Sabre (`weapon="sabre"`, `blade_segments=10`,
`OBS_DIM = 51`, `max_wrist_pitch_up = 1.45 rad`, `max_wrist_pitch_down = 1.05 rad`,
`max_wrist_yaw = 1.30 rad`, `Quinte line_yaw_bias = -0.95 rad`, smooth `cut_drop` blend,
light-graze cut continuity, `170 ms` lockout, `60 ms` simultaneous window, `160 ms` hesitation).

Synthesizes three Pre-Season Sabre Tactical Seeds:
1. **TempoMarchCut:** Staggered 4m box initiative, closing-velocity-adaptive lunge gate,
   and Phase 7.1.3 wide-ROM continuous multi-tick overhead chops & lateral flank/cheek whips.
2. **ShieldRiposte:** Exact Phase 7.1.3 `ARM_NEUT` upright-blend pitch inverse, 5-line
   `Quarte`/`Sixte`/`Quinte`/`Octave`/`Septime` shield, reactive pull-short `AttackNo`,
   and instant yaw-centered S2000 ripostes.
3. **PilDerobeCompound:** Out-of-measure `PointInLine` + dérobement traps, outer-measure
   counter-beats vs extended marchers, close-range `ARM_RET` infighting cuts, and
   2-phase anti-parry-wall feint-disengage attacks.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Footwork commands (`Fleche = 5` is banned in FIE Sabre and never emitted)
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4

# Sword-arm commands
_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

# Canonical Sabre 5-line guard codes
_L_Q4 = 0
_L_S6 = 1
_L_S7 = 2
_L_O8 = 3
_L_Q5 = 4

# Observed FootworkState codes (obs[5] * 7.0)
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6

# Right-of-Way reason codes (obs[48] * 5.0)
_R_NONE = 0
_R_PIL = 1
_R_ATTACK = 2
_R_BEAT = 3
_R_PARRY = 4
_R_ATTACK_NO = 5

# Phase 7.1.3 Sabre geometry & wrist ROM constants
_GUARD_DY = (0.02, 0.02, -0.34, -0.34, 0.36)
_GUARD_DZ = (-0.045, 0.265, -0.055, 0.285, 0.245)
_MAX_PITCH_UP = 1.45
_MAX_PITCH_DOWN = 1.05
_MAX_YAW = 1.30


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _action_vec(fw: int, arm: int, line: int, pitch: float, yaw: float) -> np.ndarray:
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


def _phase713_neut_pitch(line: int, desired_pitch_rad: float) -> float:
    """Exact Phase 7.1.3 inverse mapping desired blade pitch (rad) in ARM_NEUT to wrist_pitch."""
    if line in (_L_Q4, _L_S6):
        # fencer.rs: sabre_upright = clamp((in_pitch + 0.75) / 0.75, 0, 1) when arm_ext <= 0.50
        # target_pitch = 1.28 + 2.703333 * in_pitch for in_pitch in [-0.75, 0.0]
        if desired_pitch_rad >= -0.7475:
            return _clamp((desired_pitch_rad - 1.28) / 2.703333, -0.75, 0.0)
        return _clamp((desired_pitch_rad - 0.04) / _MAX_PITCH_DOWN, -1.0, -0.75)
    bias = -0.14 if line in (_L_S7, _L_O8) else 0.08
    diff = desired_pitch_rad - bias
    return _clamp(diff / (_MAX_PITCH_UP if diff >= 0.0 else _MAX_PITCH_DOWN), -1.0, 1.0)


def _guard_dy_713(line: int, in_pitch: float, my_arm: float) -> float:
    """Ego vertical guard offset accounting for Phase 7.1.3 Sabre upright en-garde drop."""
    base = _GUARD_DY[line] if 0 <= line < 5 else 0.02
    if line in (_L_Q4, _L_S6):
        ext_f = _clamp((0.82 - my_arm) / 0.32, 0.0, 1.0)
        cut_drop = _clamp((in_pitch + 0.75) / 0.75, 0.0, 1.0)
        return base - 0.18 * ext_f * cut_drop
    return base


class CadeBot(BaseFencerBot):
    """Coach Cade's deterministic pure-Python heuristic bot for Phase 7.1.3 FIE Sabre."""

    name: str = "CadeBot"

    def __init__(self) -> None:
        self.reset(side=1, weapon="sabre")

    def reset(self, side: int = 1, weapon: str = "sabre") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._tick = 0
        self._ex_idx = 0
        self._ex_ticks = 0
        self._prev_phase = 0
        self._prev_fw = _ST_EN_GARDE
        self._last_dir = 0
        self._rev_cool = 0
        self._my_lunge_ticks = 0
        self._lhold_ticks = 0
        self._opp_lunge_ticks = 0
        self._opp_rec_ticks = 0
        self._prev_opp_tip_y = 0.0
        self._prev_diff = 0.0
        self._consec_losses = 0
        self._simul_halts = 0
        self._last_in_pitch = 0.0
        self._last_act = _action_vec(_FW_IDLE, _ARM_NEUT, _L_Q4, 0.0, 0.0)

        self._quinte_latch = 0
        self._parry_latch = 0
        self._parry_line = _L_Q4
        self._atk_ticks = 0
        self._riposte_ticks = 0
        self._beat_ticks = 0
        self._beat_cd = 0
        self._opp_parry_conceded = 0
        self._opp_idle_ticks = 0
        self._opp_high_cut_ema = 0.25
        self._prev_row = 0.0
        self._prev_rsn = 0

    def _safe_fw(self, desired_fw: int, fw: int, my_x: float, my_vx: float) -> int:
        """Enforces Zero-Planting reversal cooldown, rear OOB shield, and zero Fleche."""
        if my_x < -5.85 and desired_fw == _FW_RET:
            return _FW_IDLE
        if my_x < -6.15 and desired_fw in (_FW_IDLE, _FW_RET):
            return _FW_ADV

        if desired_fw in (_FW_ADV, _FW_RET):
            d = 1 if desired_fw == _FW_ADV else -1
            if fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
                cur_d = 1 if my_vx > 0.05 else (-1 if my_vx < -0.05 else self._last_dir)
                if cur_d != 0 and d != cur_d:
                    return _FW_IDLE
                self._last_dir = cur_d if cur_d != 0 else d
            elif (
                fw == _ST_EN_GARDE
                and self._rev_cool > 0
                and self._last_dir != 0
                and d != self._last_dir
            ):
                return _FW_IDLE
            else:
                self._last_dir = d
        return desired_fw

    def _emit(self, fw: int, arm: int, line: int, pitch: float, yaw: float) -> np.ndarray:
        self._last_in_pitch = _clamp(pitch, -1.0, 1.0)
        self._last_act = _action_vec(fw, arm, line, pitch, yaw)
        return self._last_act

    def _parry_select(
        self,
        dist: float,
        opp_fw: int,
        n3_x: float,
        n3_y_chest: float,
        n3_z_ego: float,
        tip_y_chest: float,
        tip_vy: float,
    ) -> tuple[int, float, float]:
        """Adaptive 5-line Sabre defense using exact Phase 7.1.3 ARM_NEUT inverse."""
        in_rec = self._prev_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD, _ST_RECOVERING)
        q5_thresh = 0.32 if self._opp_high_cut_ema >= 0.08 else 0.36
        high_threat = (
            not in_rec
            and dist < 2.20
            and (
                (tip_y_chest > q5_thresh and (tip_vy < -1.10 or opp_fw == _ST_LUNGE_DRIVE))
                or n3_y_chest > q5_thresh + 0.02
            )
        )
        if high_threat:
            self._quinte_latch = 2
        elif in_rec or (tip_y_chest < 0.22 and n3_y_chest < 0.22):
            self._quinte_latch = 0

        if self._quinte_latch > 0:
            self._quinte_latch -= 1
            return _L_Q5, 0.0, 0.10

        if n3_y_chest < -0.32 and tip_y_chest < -0.10 and opp_fw != _ST_LUNGE_DRIVE:
            line = _L_O8 if n3_z_ego > 0.08 else _L_S7
            dz = n3_z_ego - _GUARD_DZ[line]
            in_p = _phase713_neut_pitch(line, -0.30)
            in_y = _clamp(math.atan2(dz, max(n3_x, 0.35)) / _MAX_YAW, -0.25, 0.25)
            return line, in_p, in_y

        if self._parry_latch > 0:
            self._parry_latch -= 1
            line = self._parry_line
        else:
            line = _L_S6 if n3_z_ego > 0.09 else _L_Q4
            self._parry_line = line
            self._parry_latch = 2

        dz = n3_z_ego - _GUARD_DZ[line]
        desired_p = _clamp(
            math.atan2(n3_y_chest - _GUARD_DY[line], max(n3_x, 0.35)), -0.34, -0.04
        )
        in_p = _phase713_neut_pitch(line, desired_p)
        raw_y = math.atan2(dz, max(n3_x, 0.35)) / _MAX_YAW
        in_y = _clamp(raw_y, -0.36, 0.26) if line == _L_Q4 else _clamp(raw_y, -0.34, 0.12)
        return line, in_p, in_y

    def _wide_rom_cut(
        self,
        opp_line: int,
        n3_z_ego: float,
        t: int,
        variant: int,
        is_riposte: bool = False,
        is_wall: bool = False,
    ) -> tuple[int, float, float]:
        """Continuous multi-tick Phase 7.1.3 wide-ROM cutting sweeps & compound disengages."""
        my_drop = min(1.0, self._my_lunge_ticks / 12.0) * 0.16
        opp_drop = min(1.0, self._opp_lunge_ticks / 12.0) * 0.14
        p_comp = my_drop - opp_drop

        if opp_line == _L_Q5:
            cy = t % 8
            prog = _clamp(cy / 6.0, 0.0, 1.0)
            line = _L_S6 if variant % 2 == 0 else _L_Q4
            p = _clamp(-0.20 - 0.22 * prog + p_comp, -0.52, 0.15)
            y = (0.12 - 0.56 * prog) if line == _L_S6 else (-0.10 + 0.30 * prog)
            return line, p, y

        if is_wall and not is_riposte:
            cy = t % 12
            if cy < 3:
                feint_line = _L_S6 if opp_line == _L_Q4 else _L_Q4
                return (
                    feint_line,
                    _clamp(0.24 + p_comp, -0.10, 0.40),
                    (-0.20 if feint_line == _L_S6 else 0.08),
                )
            prog = _clamp((cy - 3) / 7.0, 0.0, 1.0)
            if opp_line in (_L_Q4, _L_S7) or n3_z_ego <= 0.09:
                return _L_S6, _clamp(0.26 - 0.68 * prog + p_comp, -0.52, 0.40), -0.06 - 0.42 * prog
            return _L_Q4, _clamp(0.26 - 0.64 * prog + p_comp, -0.50, 0.40), -0.14 + 0.36 * prog

        cy = t % 10
        prog = _clamp(cy / 6.0, 0.0, 1.0) if is_riposte else _clamp((cy - 2) / 6.0, 0.0, 1.0)
        style = (variant + (1 if is_riposte else 0)) % 4

        if style == 0:
            if not is_riposte and cy <= 2:
                return _L_S6, _clamp(0.46 + p_comp, -0.20, 0.54), -0.10
            p = _clamp((0.28 - 0.82 * prog) + p_comp, -0.56, 0.48)
            return _L_S6, p, -0.12 - 0.16 * prog

        if style == 1:
            if not is_riposte and cy <= 2:
                return _L_Q4, _clamp(0.18 + p_comp, -0.15, 0.35), 0.14
            p = _clamp((-0.08 - 0.28 * prog) + p_comp, -0.45, 0.20)
            return _L_S6, p, -0.06 - 0.44 * prog

        if style == 2:
            if not is_riposte and cy <= 2:
                return _L_S6, _clamp(0.22 + p_comp, -0.15, 0.38), -0.32
            p = _clamp((-0.06 - 0.26 * prog) + p_comp, -0.42, 0.20)
            return _L_Q4, p, -0.10 + 0.36 * prog

        if not is_riposte and cy <= 2:
            return _L_Q4, _clamp(0.42 + p_comp, -0.10, 0.52), -0.05
        p = _clamp((0.20 - 0.72 * prog) + p_comp, -0.52, 0.40)
        return _L_Q4, p, 0.04 + 0.16 * prog

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1
        phase = int(round(float(obs[47]) * 4.0))
        fw = int(round(float(obs[5]) * 7.0))
        opp_fw = int(round(float(obs[10]) * 7.0))
        row = float(obs[43])
        rsn = int(round(float(obs[48]) * 5.0))
        dist = float(obs[0]) * 7.0
        closing = float(obs[1]) * 5.0
        my_x = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))
        my_bl = float(obs[49])
        opp_bl = float(obs[50])

        if phase == 0 and self._prev_phase != 0:
            self._ex_idx += 1
            self._ex_ticks = 0
            self._last_dir = 0
            self._rev_cool = 0
            self._quinte_latch = 0
            self._parry_latch = 0
            self._atk_ticks = 0
            self._riposte_ticks = 0
            self._beat_ticks = 0
            self._beat_cd = 0
        elif phase == 0:
            self._ex_ticks += 1
            if self._beat_cd > 0:
                self._beat_cd -= 1

        diff = float(obs[46]) * 15.0
        if phase == 2 and self._prev_phase != 2:
            if diff < self._prev_diff - 0.5:
                self._consec_losses += 1
            elif diff > self._prev_diff + 0.5:
                self._consec_losses = 0
            else:
                self._simul_halts += 1
            self._prev_diff = diff

        if self._prev_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and fw == _ST_EN_GARDE:
            self._rev_cool = 16
        elif fw == _ST_EN_GARDE and self._rev_cool > 0:
            self._rev_cool -= 1
        elif fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            self._rev_cool = 0

        self._my_lunge_ticks = (self._my_lunge_ticks + 1) if fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD) else 0
        self._lhold_ticks = (self._lhold_ticks + 1) if fw == _ST_LUNGE_HOLD else 0
        self._opp_lunge_ticks = (self._opp_lunge_ticks + 1) if opp_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD) else 0
        self._opp_rec_ticks = (self._opp_rec_ticks + 1) if opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING) else 0

        n3_x, n3_z = float(obs[36]), float(obs[38])
        tip_y = float(obs[40])
        g_dy = _guard_dy_713(my_line, self._last_in_pitch, my_arm)
        g_dz = _GUARD_DZ[my_line] if 0 <= my_line < 5 else 0.0
        n3_y_chest = float(obs[37]) + g_dy
        n3_z_ego = n3_z + g_dz
        tip_y_chest = tip_y + g_dy
        tip_vy = (tip_y_chest - self._prev_opp_tip_y) * 60.0
        self._prev_opp_tip_y = tip_y_chest

        if phase == 0:
            high_now = 1.0 if tip_y_chest > 0.25 else 0.0
            self._opp_high_cut_ema = 0.99 * self._opp_high_cut_ema + 0.01 * high_now
            if row < -0.5 and rsn == _R_PARRY and not (self._prev_row < -0.5 and self._prev_rsn == _R_PARRY):
                self._opp_parry_conceded += 1

        if opp_fw == _ST_EN_GARDE and opp_arm < 0.55 and dist < 2.65:
            self._opp_idle_ticks += 1
        elif opp_fw == _ST_LUNGE_DRIVE or opp_arm > 0.70:
            self._opp_idle_ticks = max(0, self._opp_idle_ticks - 2)

        self._prev_fw = fw
        self._prev_phase = phase
        self._prev_row = row
        self._prev_rsn = rsn

        if phase == 1:
            if row > -0.2:
                self._atk_ticks += 1
                line, p, y = self._wide_rom_cut(opp_line, n3_z_ego, self._atk_ticks, self._ex_idx)
                return self._emit(_FW_LUNGE if fw == _ST_LUNGE_DRIVE else _FW_IDLE, _ARM_EXT, line, p, y)
            return self._last_act

        if phase != 0:
            return self._emit(_FW_IDLE, _ARM_NEUT, _L_Q4, 0.0, 0.0)

        variant = self._ex_idx + self._consec_losses * 2 + (1 if self._simul_halts >= 2 else 0)

        if fw == _ST_LUNGE_HOLD and ((row <= 0.1 and self._lhold_ticks >= 2) or self._lhold_ticks >= 7):
            self._atk_ticks = 0
            return self._emit(_FW_REC, _ARM_NEUT, _L_Q4, _phase713_neut_pitch(_L_Q4, -0.35), 0.0)

        # 1. ParryRiposte -> immediate S2000 riposte
        if row > 0.5 and rsn == _R_PARRY:
            self._riposte_ticks += 1
            line, p, y = self._wide_rom_cut(opp_line, n3_z_ego, self._riposte_ticks, variant, is_riposte=True)
            want_fw = _FW_LUNGE if dist > 1.36 else _FW_ADV
            return self._emit(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)
        self._riposte_ticks = 0

        # 2. Hold & Dérobe PointInLine
        if row > 0.5 and rsn == _R_PIL:
            if dist <= 2.08:
                self._atk_ticks += 1
                line, p, y = self._wide_rom_cut(opp_line, n3_z_ego, self._atk_ticks, variant, is_riposte=True)
                return self._emit(self._safe_fw(_FW_LUNGE, fw, my_x, my_vx), _ARM_EXT, line, p, y)
            p_der = -0.16 if n3_y_chest > 0.0 else 0.10
            y_der = -0.20 if n3_z_ego > 0.0 else 0.16
            want_fw = _FW_RET if (dist < 2.58 and closing > 0.6 and my_x > -4.5) else _FW_IDLE
            return self._emit(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, _L_Q4, p_der, y_der)

        # 3. Bind-loss escape
        if my_bl > 0.14 and row <= 0.0:
            esc = _L_S6 if my_line == _L_Q4 else _L_Q4
            return self._emit(self._safe_fw(_FW_RET, fw, my_x, my_vx), _ARM_NEUT, esc, _phase713_neut_pitch(esc, -0.35), 0.0)

        # 4. Beat opponent PointInLine
        if row < -0.5 and rsn == _R_PIL:
            if dist > 2.45:
                return self._emit(self._safe_fw(_FW_ADV, fw, my_x, my_vx), _ARM_NEUT, _L_Q4, _phase713_neut_pitch(_L_Q4, -0.30), 0.0)
            self._beat_ticks += 1
            line = _L_S6 if (self._beat_ticks % 10 < 5) else _L_Q4
            dz = n3_z_ego - _GUARD_DZ[line]
            y = _clamp(math.atan2(dz, max(n3_x, 0.35)) / _MAX_YAW + (0.30 if line == _L_S6 else -0.30), -0.60, 0.60)
            p = _clamp(math.atan2(float(obs[37]), max(n3_x, 0.35)) / _MAX_PITCH_DOWN, -0.40, 0.25)
            want_fw = _FW_ADV if dist > 1.88 else _FW_LUNGE
            return self._emit(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)

        # 5. AttackNo / opponent recovery -> Reprise
        opp_vuln = (rsn == _R_ATTACK_NO and row >= -0.1) or (
            opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING) and self._opp_rec_ticks >= 2 and row >= -0.2
        )
        if opp_vuln and dist < 2.48:
            self._atk_ticks += 1
            line, p, y = self._wide_rom_cut(opp_line, n3_z_ego, self._atk_ticks, variant, is_riposte=True)
            want_fw = _FW_LUNGE if (dist > 1.38 and row >= -0.1) else _FW_ADV
            return self._emit(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)

        # 6. Defend against opponent Attack / ParryRiposte
        if row < -0.5:
            self._atk_ticks = 0
            if (
                rsn != _R_PARRY
                and 2.04 < dist < 2.42
                and opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)
                and opp_arm > 0.72
                and self._beat_cd == 0
                and (variant % 2 == 0)
            ):
                self._beat_ticks += 1
                if self._beat_ticks <= 8:
                    line = _L_Q4 if n3_z_ego <= 0.09 else _L_S6
                    dz = n3_z_ego - _GUARD_DZ[line]
                    sw = 0.22 if (self._beat_ticks % 6 < 3) else -0.22
                    p = _clamp(math.atan2(n3_y_chest - _GUARD_DY[line], max(n3_x, 0.35)) / _MAX_PITCH_DOWN, -0.42, 0.28)
                    y = _clamp(math.atan2(dz, max(n3_x, 0.35)) / _MAX_YAW + sw, -0.55, 0.55)
                    return self._emit(self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_EXT, line, p, y)
                self._beat_ticks = 0
                self._beat_cd = 20

            p_line, p_p, p_y = self._parry_select(dist, opp_fw, n3_x, n3_y_chest, n3_z_ego, tip_y_chest, tip_vy)
            pull = (dist > 1.76 and my_x > -4.8) and (
                opp_fw == _ST_LUNGE_DRIVE or (dist > 1.96 and opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE))
            )
            return self._emit(self._safe_fw(_FW_RET if pull else _FW_IDLE, fw, my_x, my_vx), _ARM_NEUT, p_line, p_p, p_y)

        # 7. Infighting close cut
        if dist < 1.35:
            self._atk_ticks += 1
            line, p, y = self._wide_rom_cut(opp_line, n3_z_ego, self._atk_ticks, variant, is_riposte=True)
            return self._emit(self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_RET, line, p, y)

        # 8. Out-of-measure PointInLine trap
        is_wall = self._opp_parry_conceded >= 1 or (self._opp_idle_ticks >= 10 and opp_arm < 0.55)
        want_pil = (variant % 3 == 1) or (self._opp_parry_conceded >= 2 and variant % 2 == 0)
        if want_pil and dist >= 2.76 and row <= 0.05 and self._ex_ticks < 26:
            return self._emit(self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_EXT, _L_Q4, -0.04, 0.0)

        # 9. Neutral Box & Committed Compound / Wide-ROM Attack
        cadence = variant % 4
        if row == 0.0:
            if cadence == 2 and self._ex_ticks < 12 and dist > 2.20:
                p_line, p_p, p_y = self._parry_select(dist, opp_fw, n3_x, n3_y_chest, n3_z_ego, tip_y_chest, tip_vy)
                return self._emit(self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_NEUT, p_line, p_p, p_y)
            if cadence == 1 and self._ex_ticks < 6 and dist > 2.25:
                return self._emit(self._safe_fw(_FW_ADV, fw, my_x, my_vx), _ARM_NEUT, _L_Q4, _phase713_neut_pitch(_L_Q4, 0.20), 0.0)

        lunge_thresh = 2.04 + 0.12 * _clamp(closing, -0.6, 0.8)
        if dist > 2.22 and fw != _ST_LUNGE_DRIVE:
            line = _L_S6 if cadence == 3 else _L_Q4
            y = -0.14 if line == _L_S6 else 0.02
            return self._emit(self._safe_fw(_FW_ADV, fw, my_x, my_vx), _ARM_EXT, line, -0.12, y)

        self._atk_ticks += 1
        line, p, y = self._wide_rom_cut(opp_line, n3_z_ego, self._atk_ticks, variant, is_wall=is_wall)
        feint_hold = is_wall and (self._atk_ticks % 12 < 3) and dist > 1.85 and fw != _ST_LUNGE_DRIVE
        can_lunge = (not feint_hold) and (dist > 1.38) and (fw == _ST_LUNGE_DRIVE or dist <= lunge_thresh)
        return self._emit(self._safe_fw(_FW_LUNGE if can_lunge else _FW_ADV, fw, my_x, my_vx), _ARM_EXT, line, p, y)
