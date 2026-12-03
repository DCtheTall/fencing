"""BrynBot — Pure-Python Deterministic Heuristic Fencer for FIE Sabre (sabre_v1, Phase 7.1.3).

Synthesizes 3 Pre-Season Sabre Tactical Seeds:
1. Wide-Yaw Sideways-Flex Flank & Cheek Whip Specialist (Phase 7.1.3 +/-74 deg yaw ROM + k_yaw < k_pitch)
2. Active Distance-Pulling AttackNo & Counter-Time Wrist Stop-Cut Engine (Zero-Planting retreat traps)
3. Phase-Driven obs[48] Counter-Beat + High-to-Low 83 deg Overhead Cut Pressure
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Action commands
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4

_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

_L_Q4 = 0
_L_S6 = 1
_L_S7 = 2
_L_O8 = 3
_L_Q5 = 4

# Observation FootworkState codes (obs[5]*7, obs[10]*7)
_ST_ENGARDE = 0
_ST_REACH = 1
_ST_CLOSE = 2
_ST_PLANT = 3
_ST_LUNGE = 4
_ST_LHOLD = 5
_ST_REC = 6
_ST_FLECHE = 7

# Ego guard offsets from obs.rs
_GUARD_DY = (0.02, 0.02, -0.34, -0.34, 0.36)
_GUARD_DZ = (-0.045, 0.265, -0.055, 0.285, 0.245)

# Phase 7.1.3 Sabre ROM constants (blade.rs, fencer.rs)
_MAX_PITCH_UP = 1.45
_MAX_PITCH_DOWN = 1.05
_MAX_YAW = 1.30
_Q5_YAW_BIAS = -0.95


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _cmd(fw: int, arm: int, line: int, pitch: float, yaw: float) -> np.ndarray:
    return np.array(
        [float(fw), float(arm), float(line), _clamp(pitch, -1.0, 1.0), _clamp(yaw, -1.0, 1.0)],
        dtype=np.float32,
    )


def _inv_pitch_neut(desired_rad: float) -> float:
    """Exact Phase 7.1.3 inverse for ARM_NEUT in Quarte/Sixte (cut_drop over [-0.75, 0.0])."""
    if desired_rad >= -0.7475:
        return _clamp((desired_rad - 1.28) / 2.7033333, -0.75, 0.0)
    return _clamp((desired_rad - 0.04) / 1.05, -1.0, -0.75)


def _inv_pitch_ext(desired_rad: float, line: int) -> float:
    """Exact Phase 7.1.3 inverse for ARM_EXT (sabre_upright = 0)."""
    bias = 0.04 if line in (_L_Q4, _L_S6) else (0.08 if line == _L_Q5 else -0.14)
    delta = desired_rad - bias
    if delta >= 0.0:
        return _clamp(delta / _MAX_PITCH_UP, 0.0, 1.0)
    return _clamp(delta / _MAX_PITCH_DOWN, -1.0, 0.0)


def _inv_yaw(desired_rad: float, line: int) -> float:
    """Exact Phase 7.1.3 yaw inverse (accounts for Quinte -0.95 rad bias)."""
    bias = _Q5_YAW_BIAS if line == _L_Q5 else 0.0
    return _clamp((desired_rad - bias) / _MAX_YAW, -1.0, 1.0)


class BrynBot(BaseFencerBot):
    """Deterministic pure-Python heuristic fencer for Phase 7.1.3 FIE Sabre."""

    name: str = "BrynBot"

    def __init__(self) -> None:
        self.reset(1, "sabre")

    def reset(self, side: int = 1, weapon: str = "sabre") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._tick = 0
        self._rev_cool = 0
        self._last_dir = 0
        self._prev_fw = _ST_ENGARDE
        self._prev_phase = 0
        self._prev_diff = 0.0
        self._ex_ticks = 0
        self._ex_idx = 0
        self._consec_losses = 0
        self._my_lunge_ticks = 0
        self._lhold_ticks = 0
        self._opp_lunge_ticks = 0
        self._opp_rec_ticks = 0
        self._riposte_ticks = 0
        self._beat_ticks = 0
        self._beat_cooldown = 0
        self._atk_ticks = 0
        self._quinte_latch = 0
        self._parry_latch_line = _L_Q4
        self._parry_latch = 0
        self._opp_parry_conceded = 0
        self._opp_idle_ticks = 0
        self._opp_high_cut_seen = 0
        self._opp_q5_seen = 0
        self._simul_halts = 0
        self._prev_row = 0.0
        self._prev_rsn = 0
        self._prev_scores_diff = 0.0
        self._prev_opp_tip_y = 0.0
        self._last_cmd_pitch = _inv_pitch_neut(0.28)
        self._last_cmd = _cmd(_FW_IDLE, _ARM_NEUT, _L_Q4, self._last_cmd_pitch, 0.0)

    def _safe_fw(self, desired_fw: int, current_fw: int, my_x: float, my_vx: float) -> int:
        """Zero-Planting & Zero-OOB footwork safety filter (never emits Fleche)."""
        if desired_fw < 0 or desired_fw > 4:
            desired_fw = _FW_IDLE
        if my_x < -5.85 and desired_fw == _FW_RET:
            desired_fw = _FW_IDLE
        if my_x < -6.15 and desired_fw in (_FW_IDLE, _FW_RET):
            desired_fw = _FW_ADV

        if desired_fw in (_FW_ADV, _FW_RET):
            d = 1 if desired_fw == _FW_ADV else -1
            if current_fw in (_ST_REACH, _ST_CLOSE):
                cur_d = 1 if my_vx > 0.05 else (-1 if my_vx < -0.05 else self._last_dir)
                if cur_d != 0 and d != cur_d:
                    return _FW_IDLE
                self._last_dir = cur_d if cur_d != 0 else d
            elif (
                current_fw == _ST_ENGARDE
                and self._rev_cool > 0
                and self._last_dir != 0
                and d != self._last_dir
            ):
                return _FW_IDLE
            else:
                self._last_dir = d
        return desired_fw

    def _guard_dy(self, my_line: int, my_arm: float, my_pitch: float) -> float:
        base = _GUARD_DY[my_line] if 0 <= my_line < 5 else 0.02
        if my_line in (_L_Q4, _L_S6):
            ext_factor = _clamp((0.82 - my_arm) / 0.32, 0.0, 1.0)
            cut_drop = _clamp((self._last_cmd_pitch + 0.75) / 0.75, 0.0, 1.0)
            sabre_up = ext_factor * cut_drop
            if my_pitch > 0.50 and sabre_up < 0.2:
                sabre_up = _clamp((my_pitch - 0.04) / 1.24, 0.0, 1.0) * ext_factor
            return base - 0.18 * sabre_up
        return base

    def _parry_select(
        self,
        dist: float,
        n3_x: float,
        n3_y: float,
        n3_z_ego: float,
        tip_y_chest: float,
        n3_y_chest: float,
        tip_vy: float,
        opp_fw: int,
        opp_line: int,
    ) -> tuple[int, float, float]:
        in_rec = self._prev_fw in (_ST_LUNGE, _ST_LHOLD, _ST_REC)
        if self._ex_idx >= 2 and self._opp_high_cut_seen == 0:
            high_y, high_vy = 0.33, -1.20
        else:
            high_y, high_vy = 0.28, -0.95

        is_high_threat = (
            not in_rec
            and dist < 2.20
            and (
                (tip_y_chest > high_y and (tip_vy < high_vy or opp_fw == _ST_LUNGE))
                or n3_y_chest > (high_y + 0.02)
            )
        )
        if is_high_threat:
            self._quinte_latch = 3
        elif (tip_y_chest < 0.16 and n3_y_chest < 0.16) or in_rec:
            self._quinte_latch = 0

        if self._quinte_latch > 0:
            self._quinte_latch -= 1
            return _L_Q5, 0.0, -0.06

        if n3_y_chest < -0.36 and tip_y_chest < -0.22 and opp_fw != _ST_LUNGE:
            line = _L_O8 if n3_z_ego > 0.08 else _L_S7
            dz = n3_z_ego - _GUARD_DZ[line]
            desired_p = _clamp(math.atan2(n3_y, max(n3_x, 0.35)), -0.55, -0.10)
            p = _clamp((desired_p + 0.14) / _MAX_PITCH_DOWN, -0.55, 0.05)
            y = _clamp(math.atan2(dz, max(n3_x, 0.35)) / _MAX_YAW, -0.32, 0.32)
            return line, p, y

        want_s6 = n3_z_ego > 0.09 or (opp_line == _L_S6 and n3_z_ego > 0.02)
        want_line = _L_S6 if want_s6 else _L_Q4
        # Break parry_latch immediately if opponent switches guard line inside threat range
        if self._parry_latch > 0 and not (dist < 2.08 and opp_line in (_L_Q4, _L_S6) and opp_line != self._parry_latch_line):
            self._parry_latch -= 1
            line = self._parry_latch_line
        else:
            line = want_line
            self._parry_latch_line = line
            self._parry_latch = 2

        dz = n3_z_ego - _GUARD_DZ[line]
        if n3_y_chest > 0.14:
            desired_p = _clamp(n3_y_chest * 0.40, 0.06, 0.18)
        else:
            desired_p = _clamp(
                math.atan2(n3_y_chest - _GUARD_DY[line] + 0.02, max(n3_x, 0.35)), -0.18, 0.05
            )
        p = _inv_pitch_neut(desired_p)
        raw_y = math.atan2(dz, max(n3_x, 0.35)) / _MAX_YAW
        y = _clamp(raw_y, -0.18, 0.22) if line == _L_Q4 else _clamp(raw_y, -0.34, 0.14)
        return line, p, y

    def _dynamic_cut(
        self,
        opp_line: int,
        n3_z_ego: float,
        t: int,
        variant: int,
        is_riposte: bool = False,
        dist: float = 1.85,
    ) -> tuple[int, float, float]:
        """Multi-angle continuous cut generator exploiting Phase 7.1.3 pitch/yaw ROM."""
        my_drop = min(1.0, self._my_lunge_ticks / 12.0) * 0.23
        opp_drop = min(1.0, self._opp_lunge_ticks / 12.0) * 0.21
        p_comp = my_drop - opp_drop
        ph = t % 10
        prog = _clamp((ph - 1) / 6.0, 0.0, 1.0)

        if opp_line == _L_Q5:
            line = _L_S6 if (variant % 2 == 0) else _L_O8
            p = _inv_pitch_ext(-0.20 + p_comp, line)
            y = _inv_yaw(0.42 - 1.12 * prog, line)
            return line, p, y

        if opp_line in (_L_Q4, _L_S7) or n3_z_ego <= 0.09:
            # Against Q4 parry-walls, avoid inside Q4 whips (sel==3) and attack open S6 flank / overhead
            sel = (variant % 3) if self._opp_parry_conceded >= 1 else (variant % 4)
            if is_riposte and self._opp_q5_seen == 0 and dist < 1.92:
                # Close-range high-to-outside descending chop over horizontal Q4/S6 parries
                if ph == 0:
                    return _L_S6, _inv_pitch_ext(0.86 + p_comp, _L_S6), _inv_yaw(0.32, _L_S6)
                p = _inv_pitch_ext((0.68 - 0.96 * prog) + p_comp, _L_S6)
                y = _inv_yaw(0.34 - 0.78 * prog, _L_S6)
                return _L_S6, p, y
            if sel == 0 or (is_riposte and variant % 2 == 0):
                # Wide high-outside S6 flank whip (clears horizontal Q4 forte)
                if ph <= 1:
                    return _L_S6, _inv_pitch_ext(0.54 + p_comp, _L_S6), _inv_yaw(0.72, _L_S6)
                p = _inv_pitch_ext((0.28 - 0.54 * prog) + p_comp, _L_S6)
                y = _inv_yaw(0.64 - 1.18 * prog, _L_S6)
                return _L_S6, p, y
            if sel == 1:
                if ph <= 1:
                    return _L_Q4, _inv_pitch_ext(0.96 + p_comp, _L_Q4), _inv_yaw(-0.08, _L_Q4)
                p = _inv_pitch_ext((0.66 - 1.14 * prog) + p_comp, _L_S6)
                y = _inv_yaw(0.14 - 0.52 * prog, _L_S6)
                return _L_S6, p, y
            if sel == 2:
                # Crisp 1-tick Q4 feint -> fast high-outside S6 cut (never lingers in Q4)
                if ph == 0:
                    return _L_Q4, _inv_pitch_ext(0.52 + p_comp, _L_Q4), _inv_yaw(-0.18, _L_Q4)
                p = _inv_pitch_ext((0.36 - 0.68 * prog) + p_comp, _L_S6)
                y = _inv_yaw(0.42 - 1.05 * prog, _L_S6)
                return _L_S6, p, y
            if ph <= 1:
                return _L_Q4, _inv_pitch_ext(0.32 + p_comp, _L_Q4), _inv_yaw(-0.44, _L_Q4)
            p = _inv_pitch_ext((0.14 - 0.36 * prog) + p_comp, _L_Q4)
            y = _inv_yaw(-0.36 + 0.86 * prog, _L_Q4)
            return _L_Q4, p, y

        if variant % 2 == 0:
            if ph <= 1:
                return _L_S6, _inv_pitch_ext(0.24 + p_comp, _L_S6), _inv_yaw(-0.28, _L_S6)
            p = _inv_pitch_ext((0.12 - 0.38 * prog) + p_comp, _L_Q4)
            y = _inv_yaw(-0.14 + 0.56 * prog, _L_Q4)
            return _L_Q4, p, y
        if ph <= 1:
            return _L_Q4, _inv_pitch_ext(0.86 + p_comp, _L_Q4), _inv_yaw(0.05, _L_Q4)
        p = _inv_pitch_ext((0.52 - 1.02 * prog) + p_comp, _L_Q4)
        y = _inv_yaw(-0.20 + 0.42 * prog, _L_Q4)
        return _L_Q4, p, y

    def _lunge_limit(self, closing: float, is_parry_wall: bool) -> float:
        base = 2.04 if is_parry_wall else 2.10
        if closing < -0.25:
            return 1.94
        if closing >= 0.80:
            return 2.17
        return base

    def _finish(self, fw: int, arm: int, line: int, pitch: float, yaw: float) -> np.ndarray:
        self._last_cmd_pitch = _clamp(pitch, -1.0, 1.0)
        cmd = _cmd(fw, arm, line, pitch, yaw)
        self._last_cmd = cmd
        return cmd

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1
        phase = int(round(float(obs[47]) * 4.0))
        fw = int(round(float(obs[5]) * 7.0))
        opp_fw = int(round(float(obs[10]) * 7.0))
        row = float(obs[43])
        rsn = int(round(float(obs[48]) * 5.0))
        diff = float(obs[46]) * 15.0

        if phase == 0 and self._prev_phase != 0:
            self._ex_ticks = 0
            self._ex_idx += 1
            self._quinte_latch = 0
            self._parry_latch = 0
            self._atk_ticks = 0
            self._riposte_ticks = 0
            self._beat_ticks = 0
            self._beat_cooldown = 0
        elif phase == 0:
            self._ex_ticks += 1
            if self._beat_cooldown > 0:
                self._beat_cooldown -= 1

        if phase == 2 and self._prev_phase != 2:
            if abs(diff - self._prev_scores_diff) < 0.2:
                self._simul_halts += 1
            if diff < self._prev_diff - 0.5:
                self._consec_losses += 1
            elif diff > self._prev_diff + 0.5:
                self._consec_losses = 0
            self._prev_diff = diff
            self._prev_scores_diff = diff

        if (
            phase == 0
            and row < -0.5
            and rsn == 4
            and not (self._prev_row < -0.5 and self._prev_rsn == 4)
        ):
            self._opp_parry_conceded += 1

        if self._prev_fw in (_ST_REACH, _ST_CLOSE) and fw == _ST_ENGARDE:
            self._rev_cool = 14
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
        my_pitch = float(obs[14])
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))
        my_bl = float(obs[49])
        opp_bl = float(obs[50])

        if opp_fw in (_ST_ENGARDE, _ST_REACH, _ST_CLOSE) and opp_arm < 0.56 and dist < 2.55:
            self._opp_idle_ticks += 1
        elif opp_fw == _ST_LUNGE or opp_arm > 0.70:
            self._opp_idle_ticks = max(0, self._opp_idle_ticks - 2)

        n3_x = float(obs[36])
        n3_y = float(obs[37])
        n3_z = float(obs[38])
        tip_y = float(obs[40])
        guard_dy = self._guard_dy(my_line, my_arm, my_pitch)
        guard_dz = _GUARD_DZ[my_line] if 0 <= my_line < 5 else 0.0
        n3_z_ego = n3_z + guard_dz
        tip_y_chest = tip_y + guard_dy
        n3_y_chest = n3_y + guard_dy
        tip_vy = (tip_y_chest - self._prev_opp_tip_y) * 60.0
        self._prev_opp_tip_y = tip_y_chest

        if phase == 0 and opp_line == _L_Q5:
            self._opp_q5_seen += 1
        if phase == 0 and dist < 2.25 and tip_y_chest > 0.28 and tip_vy < -0.95:
            self._opp_high_cut_seen += 1

        self._prev_fw = fw
        self._prev_phase = phase
        self._prev_row = row
        self._prev_rsn = rsn

        if phase == 1:
            if row > -0.2:
                self._atk_ticks += 1
                line, p, y = self._dynamic_cut(opp_line, n3_z_ego, self._atk_ticks, self._ex_idx)
                return self._finish(_FW_LUNGE if fw == _ST_LUNGE else _FW_IDLE, _ARM_EXT, line, p, y)
            return self._last_cmd

        if phase != 0:
            return self._finish(_FW_IDLE, _ARM_NEUT, _L_Q4, _inv_pitch_neut(0.28), 0.0)

        variant = self._ex_idx + self._consec_losses * 2 + self._simul_halts

        # Priority 0: Exit LungeHold swiftly
        if fw == _ST_LHOLD and ((row <= 0.1 and self._lhold_ticks >= 2) or self._lhold_ticks >= 7):
            self._atk_ticks = 0
            return self._finish(_FW_REC, _ARM_NEUT, _L_Q4, _inv_pitch_neut(0.04), 0.0)

        # Priority 1: Infight close-quarters cut (dist < 1.32 m)
        if dist < 1.32 and row >= -0.1 and fw != _ST_REC:
            self._atk_ticks += 1
            line, p, y = self._dynamic_cut(opp_line, n3_z_ego, self._atk_ticks, variant)
            return self._finish(self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_RET, line, p, y)

        # Priority 2: ParryRiposte (rsn == 4, row > 0.5)
        if row > 0.5 and rsn == 4:
            self._riposte_ticks += 1
            line, p, y = self._dynamic_cut(
                opp_line, n3_z_ego, self._riposte_ticks + 1, variant, is_riposte=True, dist=dist
            )
            want_fw = _FW_LUNGE if (dist > 1.38 and fw != _ST_REC) else _FW_ADV
            return self._finish(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)
        self._riposte_ticks = 0

        # Priority 2b: Shielded Recovery
        if fw == _ST_REC and row <= 0.2:
            p_line, p_p, p_y = self._parry_select(
                dist, n3_x, n3_y, n3_z_ego, tip_y_chest, n3_y_chest, tip_vy, opp_fw, opp_line
            )
            return self._finish(_FW_REC, _ARM_NEUT, p_line, p_p, p_y)

        # Priority 3: Bind-loss escape
        if my_bl > 0.14 and row <= 0.0:
            esc = _L_S6 if my_line == _L_Q4 else _L_Q4
            return self._finish(self._safe_fw(_FW_RET, fw, my_x, my_vx), _ARM_NEUT, esc, _inv_pitch_neut(0.02), 0.0)

        # Priority 4: Opponent PointInLine -> beat & clear
        if row < -0.5 and rsn == 1:
            if dist > 2.46:
                return self._finish(self._safe_fw(_FW_ADV, fw, my_x, my_vx), _ARM_NEUT, _L_Q4, _inv_pitch_neut(0.28), 0.0)
            self._beat_ticks += 1
            line = _L_S6 if (self._beat_ticks % 8 < 4) else _L_Q4
            dz = n3_z_ego - _GUARD_DZ[line]
            y = _inv_yaw(math.atan2(dz, max(n3_x, 0.35)) + (0.44 if line == _L_S6 else -0.44), line)
            p = _inv_pitch_ext(math.atan2(n3_y, max(n3_x, 0.35)), line)
            want_fw = _FW_ADV if dist > 1.88 else _FW_LUNGE
            return self._finish(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)

        # Priority 5: AttackNo / Opp Recovering -> immediate reprise
        opp_vuln = (rsn == 5 and row >= -0.1) or (
            opp_fw in (_ST_LHOLD, _ST_REC) and self._opp_rec_ticks >= 2 and row >= -0.2
        )
        if opp_vuln and dist < 2.46:
            self._atk_ticks += 1
            line, p, y = self._dynamic_cut(opp_line, n3_z_ego, self._atk_ticks + 1, variant)
            want_fw = _FW_LUNGE if (dist > 1.38 and row >= -0.1) else _FW_ADV
            return self._finish(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)

        # Priority 6: Defense when losing RoW (row < -0.5)
        if row < -0.5:
            self._atk_ticks = 0
            if (
                2.06 < dist < 2.50
                and opp_fw in (_ST_REACH, _ST_CLOSE)
                and opp_arm > 0.70
                and self._beat_cooldown == 0
                and (variant % 2 == 0)
            ):
                self._beat_ticks += 1
                if self._beat_ticks <= 8:
                    line = _L_Q4 if n3_z_ego <= 0.09 else _L_S6
                    dz = n3_z_ego - _GUARD_DZ[line]
                    sw = 0.28 if (self._beat_ticks % 6 < 3) else -0.28
                    p = _inv_pitch_ext(math.atan2(n3_y_chest - _GUARD_DY[line], max(n3_x, 0.35)), line)
                    y = _inv_yaw(math.atan2(dz, max(n3_x, 0.35)) + sw, line)
                    return self._finish(self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_EXT, line, p, y)
                self._beat_ticks = 0
                self._beat_cooldown = 18

            p_line, p_p, p_y = self._parry_select(
                dist, n3_x, n3_y, n3_z_ego, tip_y_chest, n3_y_chest, tip_vy, opp_fw, opp_line
            )
            want_pull = my_x > -4.85 and (
                (rsn == 4 and dist > 1.98)
                or (opp_fw == _ST_LUNGE and dist > 2.04)
                or (opp_fw in (_ST_REACH, _ST_CLOSE) and dist > 1.88 and rsn != 4)
            )
            return self._finish(
                self._safe_fw(_FW_RET if want_pull else _FW_IDLE, fw, my_x, my_vx),
                _ARM_NEUT,
                p_line,
                p_p,
                p_y,
            )

        # Priority 7: Wrist Stop-Cut in Preparation
        if (
            row >= -0.1
            and 1.82 < dist < 2.34
            and opp_fw in (_ST_REACH, _ST_CLOSE)
            and (opp_arm < 0.56 or n3_y_chest > 0.26)
        ):
            self._atk_ticks += 1
            line, p, y = self._dynamic_cut(opp_line, n3_z_ego, self._atk_ticks + 2, variant)
            want_fw = _FW_LUNGE if dist <= 2.08 else _FW_ADV
            return self._finish(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)

        # Priority 8: Anti-Parry-Wall Beat-First Protocol
        is_parry_wall = self._opp_parry_conceded >= 1 or (
            self._opp_idle_ticks >= 8 and opp_arm < 0.56
        )
        if (
            is_parry_wall
            and 1.94 < dist < 2.46
            and rsn != 3
            and opp_bl < 0.08
            and fw != _ST_LUNGE
            and self._beat_cooldown == 0
        ):
            self._beat_ticks += 1
            if self._beat_ticks > 10:
                self._beat_ticks = 0
                self._beat_cooldown = 20
            else:
                line = _L_Q4 if n3_z_ego <= 0.09 else _L_S6
                dz = n3_z_ego - _GUARD_DZ[line]
                sw = 0.28 if (self._beat_ticks % 6 < 3) else -0.28
                p = _inv_pitch_ext(math.atan2(n3_y_chest - _GUARD_DY[line], max(n3_x, 0.35)), line)
                y = _inv_yaw(math.atan2(dz, max(n3_x, 0.35)) + sw, line)
                want_fw = _FW_ADV if dist > 2.00 else _FW_IDLE
                return self._finish(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)
        else:
            self._beat_ticks = 0

        lunge_lim = self._lunge_limit(closing, is_parry_wall)

        # Priority 9: Holding Attack / BeatAttack (row > 0.5)
        if row > 0.5:
            self._atk_ticks += 1
            if rsn == 3 or opp_bl > 0.08 or dist <= lunge_lim or fw == _ST_LUNGE:
                line, p, y = self._dynamic_cut(opp_line, n3_z_ego, self._atk_ticks, variant)
                can_lunge = (dist > 1.38) and (fw == _ST_LUNGE or dist <= lunge_lim)
                return self._finish(
                    self._safe_fw(_FW_LUNGE if can_lunge else _FW_ADV, fw, my_x, my_vx),
                    _ARM_EXT,
                    line,
                    p,
                    y,
                )
            return self._finish(
                self._safe_fw(_FW_ADV, fw, my_x, my_vx),
                _ARM_NEUT if dist > 2.42 else _ARM_EXT,
                _L_Q4,
                _inv_pitch_neut(0.28) if dist > 2.42 else _inv_pitch_ext(0.08, _L_Q4),
                0.0,
            )

        # Priority 10: Neutral 4m Box (row == 0): staggered anti-simul box cadences
        cadence = variant % 4
        if cadence == 2 and self._ex_ticks < 14 and dist > 2.20:
            p_line, p_p, p_y = self._parry_select(
                dist, n3_x, n3_y, n3_z_ego, tip_y_chest, n3_y_chest, tip_vy, opp_fw, opp_line
            )
            return self._finish(self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_NEUT, p_line, p_p, p_y)

        if cadence == 1 and self._ex_ticks < 7 and dist > 2.30:
            return self._finish(
                self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_NEUT, _L_S6, _inv_pitch_neut(0.26), 0.0
            )

        if cadence == 3 and self._ex_ticks < 16 and dist > 2.80:
            return self._finish(
                self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_EXT, _L_S6, _inv_pitch_ext(0.04, _L_S6), 0.0
            )

        ext_gate = (2.38, 2.32, 2.26, 2.40)[cadence]
        if dist > ext_gate:
            return self._finish(
                self._safe_fw(_FW_ADV, fw, my_x, my_vx), _ARM_NEUT, _L_Q4, _inv_pitch_neut(0.28), 0.0
            )

        if dist > 2.16:
            line = _L_S6 if (cadence == 3) else _L_Q4
            y = _inv_yaw(-0.18 if line == _L_S6 else 0.06, line)
            return self._finish(
                self._safe_fw(_FW_ADV, fw, my_x, my_vx), _ARM_EXT, line, _inv_pitch_ext(0.08, line), y
            )

        self._atk_ticks += 1
        line, p, y = self._dynamic_cut(opp_line, n3_z_ego, self._atk_ticks, variant)
        can_lunge = fw == _ST_LUNGE or dist <= lunge_lim
        return self._finish(
            self._safe_fw(_FW_LUNGE if can_lunge else _FW_ADV, fw, my_x, my_vx),
            _ARM_EXT,
            line,
            p,
            y,
        )
