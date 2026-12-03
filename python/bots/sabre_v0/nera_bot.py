"""NeraBot — Pure-Python Deterministic Heuristic Fencer for FIE Sabre (`sabre_v0`).

Break 1 Updates (after R1 vs RazeBot & scouting KoraBot):
- Chest-height adaptive parry pitch (`-0.415` for mid/high chest cuts `n3_y_chest > 0.05`,
  `-0.47..-0.52` for low chest/flank cuts, defensive `Octave`/`Septime` only when
  `n3_y_chest < -0.26` and `opp_fw != ST_LUNGE`, `Quinte` strictly inside `dist < 2.25 m`).
- Outer-measure counter-beat (`2.05..2.42 m`) against extended upright marchers (`KoraBot`).
- Zero-`Planting` `_safe_fw` direction-fallback fix when `|my_vx| <= 0.05` + `rev_cool = 16`.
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


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _cmd(fw: int, arm: int, line: int, pitch: float, yaw: float) -> dict[str, float | int]:
    return {
        "footwork": int(fw),
        "arm": int(arm),
        "line": int(line),
        "wrist_pitch": float(_clamp(pitch, -1.0, 1.0)),
        "wrist_yaw": float(_clamp(yaw, -1.0, 1.0)),
    }


class NeraBot(BaseFencerBot):
    """Deterministic pure-Python FIE Sabre coach bot."""

    name: str = "NeraBot"

    def __init__(self) -> None:
        self.reset(0, "sabre")

    def reset(self, side: int, weapon: str) -> None:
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
        self._prev_row = 0.0
        self._prev_rsn = 0
        self._opp_idle_ticks = 0
        self._prev_opp_tip_y = 0.0
        self._last_cmd = _cmd(_FW_IDLE, _ARM_NEUT, _L_Q4, 0.0, 0.0)

    def _safe_fw(self, desired_fw: int, current_fw: int, my_x: float, my_vx: float) -> int:
        if my_x < -5.85 and desired_fw == _FW_RET:
            return _FW_IDLE
        if my_x < -6.15 and desired_fw in (_FW_IDLE, _FW_RET):
            return _FW_ADV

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

    def _guard_dy(self, my_line: int, my_pitch: float, my_arm: float) -> float:
        base = _GUARD_DY[my_line] if 0 <= my_line < 5 else 0.02
        if my_line in (_L_Q4, _L_S6) and my_arm < 0.60 and my_pitch > 0.70:
            return base - 0.18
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
    ) -> tuple[int, float, float]:
        # 1. Quinte (4) only inside close threat (< 2.20m), never while Recovering
        in_rec = self._prev_fw in (_ST_LUNGE, _ST_LHOLD, _ST_REC)
        is_high_threat = (
            not in_rec
            and dist < 2.20
            and (
                (tip_y_chest > 0.29 and (tip_vy < -1.1 or opp_fw == _ST_LUNGE))
                or n3_y_chest > 0.29
            )
        )
        if is_high_threat:
            self._quinte_latch = 5
        elif (tip_y_chest < 0.16 and n3_y_chest < 0.16) or in_rec:
            self._quinte_latch = 0

        if self._quinte_latch > 0:
            self._quinte_latch -= 1
            return _L_Q5, 0.0, 0.0

        # 2. Low flank/belly defense (Octave/Septime) only on very low non-lunge attacks
        if n3_y_chest < -0.26 and opp_fw != _ST_LUNGE:
            line = _L_O8 if n3_z_ego > 0.08 else _L_S7
            dz = n3_z_ego - _GUARD_DZ[line]
            p = _clamp(n3_y * 0.75, -0.50, -0.15)
            y = _clamp(math.atan2(dz, max(n3_x, 0.35)) / 0.85, -0.32, 0.32)
            return line, p, y

        # 3. High-line Quarte / Sixte
        if self._parry_latch > 0:
            self._parry_latch -= 1
            line = self._parry_latch_line
        else:
            line = _L_S6 if n3_z_ego > 0.09 else _L_Q4
            self._parry_latch_line = line
            self._parry_latch = 4

        dz = n3_z_ego - _GUARD_DZ[line]
        if n3_y_chest > 0.05:
            p = -0.415
        else:
            p = _clamp(math.atan2(n3_y, max(n3_x, 0.35)) / 0.85, -0.52, -0.47)

        sweep = 0.0 if opp_fw == _ST_LUNGE else (0.07 if (self._tick % 8 < 4) else -0.07)
        raw_y = math.atan2(dz, max(n3_x, 0.35)) / 0.85 + sweep
        y = _clamp(raw_y, -0.15, 0.25) if line == _L_Q4 else _clamp(raw_y, -0.35, 0.15)
        return line, p, y

    def _whip_cut(
        self,
        opp_line: int,
        n3_z_ego: float,
        whip_t: int,
        variant: int,
        is_riposte: bool = False,
    ) -> tuple[int, float, float]:
        my_drop = min(1.0, self._my_lunge_ticks / 12.0) * 0.22
        opp_drop = min(1.0, self._opp_lunge_ticks / 12.0) * 0.20
        p_comp = my_drop - opp_drop
        phase_t = whip_t % 10
        sweep_prog = _clamp((phase_t - 2) / 6.0, 0.0, 1.0)

        if opp_line == _L_Q5:
            line = _L_S6 if (variant % 2 == 0) else _L_Q4
            p_base = _clamp(-0.27 + p_comp, -0.39, 0.08)
            y = (0.10 - 0.46 * sweep_prog) if line == _L_S6 else (-0.10 + 0.26 * sweep_prog)
            return line, p_base, y

        if opp_line in (_L_Q4, _L_S7) or n3_z_ego <= 0.09:
            sel = variant % 3
            if sel == 0 or (is_riposte and variant % 2 == 0):
                if phase_t <= 2:
                    return _L_Q4, _clamp(0.10 + p_comp, -0.15, 0.28), 0.06
                p = _clamp((-0.12 - 0.22 * sweep_prog) + p_comp, -0.39, 0.14)
                y = -0.18 - 0.18 * sweep_prog
                return _L_S6, p, y
            if sel == 1:
                p = _clamp((0.12 if phase_t <= 2 else (-0.10 - 0.25 * sweep_prog)) + p_comp, -0.41, 0.28)
                return _L_S6, p, -0.22 - 0.10 * sweep_prog
            p = _clamp((0.22 if phase_t <= 2 else (-0.06 - 0.24 * sweep_prog)) + p_comp, -0.37, 0.32)
            return _L_Q4, p, -0.04

        if phase_t <= 2:
            return _L_S6, _clamp(0.12 + p_comp, -0.15, 0.28), -0.22
        p = _clamp((-0.12 - 0.22 * sweep_prog) + p_comp, -0.39, 0.14)
        return _L_Q4, p, 0.02 + 0.12 * sweep_prog

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1
        phase = int(round(float(obs[47]) * 4.0))
        fw = int(round(float(obs[5]) * 7.0))
        opp_fw = int(round(float(obs[10]) * 7.0))
        row = float(obs[43])
        rsn = int(round(float(obs[48]) * 5.0))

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

        if (
            phase == 0
            and row < -0.5
            and rsn == 4
            and not (self._prev_row < -0.5 and self._prev_rsn == 4)
        ):
            self._opp_parry_conceded += 1

        diff = float(obs[46]) * 15.0
        if phase == 2 and self._prev_phase != 2:
            if diff < self._prev_diff - 0.5:
                self._consec_losses += 1
            elif diff > self._prev_diff + 0.5:
                self._consec_losses = 0
            self._prev_diff = diff

        if self._prev_fw in (_ST_REACH, _ST_CLOSE) and fw == _ST_ENGARDE:
            self._rev_cool = 16
        elif fw == _ST_ENGARDE and self._rev_cool > 0:
            self._rev_cool -= 1
        elif fw in (_ST_REACH, _ST_CLOSE):
            self._rev_cool = 0

        if fw in (_ST_LUNGE, _ST_LHOLD):
            self._my_lunge_ticks += 1
        else:
            self._my_lunge_ticks = 0
        self._lhold_ticks = (self._lhold_ticks + 1) if fw == _ST_LHOLD else 0

        if opp_fw in (_ST_LUNGE, _ST_LHOLD):
            self._opp_lunge_ticks += 1
        else:
            self._opp_lunge_ticks = 0
        self._opp_rec_ticks = (self._opp_rec_ticks + 1) if opp_fw in (_ST_LHOLD, _ST_REC) else 0

        dist = float(obs[0]) * 7.0
        my_x = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))
        my_pitch = float(obs[14])
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))
        my_bl = float(obs[49])
        opp_bl = float(obs[50])

        if opp_fw == _ST_ENGARDE and opp_arm < 0.55 and dist < 2.60:
            self._opp_idle_ticks += 1
        elif opp_fw == _ST_LUNGE or opp_arm > 0.70:
            self._opp_idle_ticks = max(0, self._opp_idle_ticks - 2)

        n3_x = float(obs[36])
        n3_y = float(obs[37])
        n3_z = float(obs[38])
        tip_y = float(obs[40])
        guard_dy = self._guard_dy(my_line, my_pitch, my_arm)
        guard_dz = _GUARD_DZ[my_line] if 0 <= my_line < 5 else 0.0
        n3_z_ego = n3_z + guard_dz
        tip_y_chest = tip_y + guard_dy
        n3_y_chest = n3_y + guard_dy
        tip_vy = (tip_y_chest - self._prev_opp_tip_y) * 60.0
        self._prev_opp_tip_y = tip_y_chest
        self._prev_fw = fw
        self._prev_phase = phase
        self._prev_row = row
        self._prev_rsn = rsn

        if phase == 1:
            if row > -0.2:
                self._atk_ticks += 1
                line, p, y = self._whip_cut(opp_line, n3_z_ego, self._atk_ticks, self._ex_idx)
                return _cmd(_FW_LUNGE if fw == _ST_LUNGE else _FW_IDLE, _ARM_EXT, line, p, y)
            return dict(self._last_cmd)

        if phase != 0:
            cmd = _cmd(_FW_IDLE, _ARM_NEUT, _L_Q4, 0.0, 0.0)
            self._last_cmd = cmd
            return cmd

        variant = self._ex_idx + self._consec_losses * 2

        if fw == _ST_LHOLD and ((row <= 0.1 and self._lhold_ticks >= 2) or self._lhold_ticks >= 8):
            self._atk_ticks = 0
            cmd = _cmd(_FW_REC, _ARM_NEUT, _L_Q4, -0.47, 0.0)
            self._last_cmd = cmd
            return cmd

        # 1. ParryRiposte
        if row > 0.5 and rsn == 4:
            self._riposte_ticks += 1
            line, p, y = self._whip_cut(
                opp_line, n3_z_ego, self._riposte_ticks + 2, variant, is_riposte=True
            )
            want_fw = _FW_LUNGE if dist > 1.38 else _FW_ADV
            cmd = _cmd(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)
            self._last_cmd = cmd
            return cmd
        self._riposte_ticks = 0

        # 2. Bind-loss escape
        if my_bl > 0.14 and row <= 0.0:
            esc = _L_S6 if my_line == _L_Q4 else _L_Q4
            cmd = _cmd(self._safe_fw(_FW_RET, fw, my_x, my_vx), _ARM_NEUT, esc, -0.47, 0.0)
            self._last_cmd = cmd
            return cmd

        # 3. Opponent PointInLine
        if row < -0.5 and rsn == 1:
            if dist > 2.45:
                cmd = _cmd(self._safe_fw(_FW_ADV, fw, my_x, my_vx), _ARM_NEUT, _L_Q4, -0.47, 0.0)
                self._last_cmd = cmd
                return cmd
            self._beat_ticks += 1
            line = _L_S6 if (self._beat_ticks % 10 < 5) else _L_Q4
            dz = n3_z_ego - _GUARD_DZ[line]
            yaw = _clamp(
                math.atan2(dz, max(n3_x, 0.35)) / 0.85 + (0.34 if line == _L_S6 else -0.34),
                -0.85,
                0.85,
            )
            p = _clamp(math.atan2(n3_y, max(n3_x, 0.35)) / 0.85, -0.42, 0.30)
            want_fw = _FW_ADV if dist > 1.85 else _FW_LUNGE
            cmd = _cmd(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, yaw)
            self._last_cmd = cmd
            return cmd

        # 4. AttackNo / Opponent Recovering -> Reprise!
        opp_vuln = (rsn == 5 and row >= -0.1) or (
            opp_fw in (_ST_LHOLD, _ST_REC) and self._opp_rec_ticks >= 3 and row >= -0.2
        )
        if opp_vuln and dist < 2.45:
            self._atk_ticks += 1
            line, p, y = self._whip_cut(opp_line, n3_z_ego, self._atk_ticks + 1, variant)
            want_fw = _FW_LUNGE if (dist > 1.38 and row >= -0.1) else _FW_ADV
            cmd = _cmd(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)
            self._last_cmd = cmd
            return cmd

        # 5. Opponent holds Attack/BeatAttack (row < -0.5)
        if row < -0.5:
            self._atk_ticks = 0
            # Counter-beat vs extended marchers (like KoraBot) in outer-mid measure
            if (
                2.05 < dist < 2.42
                and opp_fw in (_ST_REACH, _ST_CLOSE)
                and opp_arm > 0.72
                and self._beat_cooldown == 0
                and (variant % 2 == 0)
            ):
                self._beat_ticks += 1
                if self._beat_ticks <= 8:
                    line = _L_Q4 if n3_z_ego <= 0.09 else _L_S6
                    dz = n3_z_ego - _GUARD_DZ[line]
                    sweep_dir = 0.24 if (self._beat_ticks % 6 < 3) else -0.24
                    p = _clamp(
                        math.atan2(n3_y_chest - _GUARD_DY[line], max(n3_x, 0.35)) / 0.85,
                        -0.45,
                        0.35,
                    )
                    y = _clamp(math.atan2(dz, max(n3_x, 0.35)) / 0.85 + sweep_dir, -0.60, 0.60)
                    cmd = _cmd(self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_EXT, line, p, y)
                    self._last_cmd = cmd
                    return cmd
                self._beat_ticks = 0
                self._beat_cooldown = 20

            p_line, p_pitch, p_yaw = self._parry_select(
                dist, n3_x, n3_y, n3_z_ego, tip_y_chest, n3_y_chest, tip_vy, opp_fw
            )
            pull_short = dist > 1.82 and opp_fw != _ST_LUNGE and my_x > -4.8 and (variant % 2 == 1)
            want_fw = _FW_RET if pull_short else _FW_IDLE
            cmd = _cmd(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_NEUT, p_line, p_pitch, p_yaw)
            self._last_cmd = cmd
            return cmd

        # 6. Opportunistic Stop-Cut / Attack-in-Prep
        if (
            row >= -0.1
            and dist < 2.42
            and n3_y_chest > 0.25
            and opp_arm < 0.54
            and opp_fw in (_ST_REACH, _ST_CLOSE)
        ):
            self._atk_ticks += 1
            line, p, y = self._whip_cut(opp_line, n3_z_ego, self._atk_ticks + 2, variant)
            want_fw = _FW_LUNGE if dist < 2.18 else _FW_ADV
            cmd = _cmd(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)
            self._last_cmd = cmd
            return cmd

        # 7. Anti-Parry-Wall Beat-First Protocol
        is_parry_wall = self._opp_parry_conceded >= 1 or (
            self._opp_idle_ticks >= 12 and opp_arm < 0.55
        )
        if (
            is_parry_wall
            and 1.90 < dist < 2.46
            and rsn != 3
            and opp_bl < 0.08
            and fw != _ST_LUNGE
            and self._beat_cooldown == 0
        ):
            self._beat_ticks += 1
            if self._beat_ticks > 12:
                self._beat_ticks = 0
                self._beat_cooldown = 24
            else:
                line = _L_Q4 if n3_z_ego <= 0.09 else _L_S6
                dz = n3_z_ego - _GUARD_DZ[line]
                sweep_dir = 0.22 if (self._beat_ticks % 8 < 4) else -0.22
                p = _clamp(
                    math.atan2(n3_y_chest - _GUARD_DY[line], max(n3_x, 0.35)) / 0.85, -0.45, 0.20
                )
                y = _clamp(math.atan2(dz, max(n3_x, 0.35)) / 0.85 + sweep_dir, -0.65, 0.65)
                want_fw = _FW_ADV if dist > 1.95 else _FW_IDLE
                cmd = _cmd(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)
                self._last_cmd = cmd
                return cmd
        else:
            self._beat_ticks = 0

        # 8. Holding Attack/BeatAttack (row > 0.5)
        closing = float(obs[1]) * 5.0
        if row > 0.5:
            self._atk_ticks += 1
            if rsn == 3 or opp_bl > 0.08 or dist < 2.15 or fw == _ST_LUNGE:
                line, p, y = self._whip_cut(opp_line, n3_z_ego, self._atk_ticks, variant)
                can_lunge = (dist > 1.40) and (fw == _ST_LUNGE or dist <= 2.10 or (dist < 2.18 and closing >= 0.8))
                want_fw = _FW_LUNGE if can_lunge else _FW_ADV
                cmd = _cmd(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)
                self._last_cmd = cmd
                return cmd
            line = _L_Q4 if n3_z_ego <= 0.09 else _L_S6
            dz = n3_z_ego - _GUARD_DZ[line]
            y = _clamp(math.atan2(dz, max(n3_x, 0.35)) / 0.85, -0.25, 0.25)
            cmd = _cmd(self._safe_fw(_FW_ADV, fw, my_x, my_vx), _ARM_EXT, line, -0.20, y)
            self._last_cmd = cmd
            return cmd

        # 9. Neutral 4m Box (row == 0): 4-cadence Sabre box rotation
        cadence = variant % 4
        if cadence == 2 and self._ex_ticks < 14 and dist > 2.20:
            p_line, p_pitch, p_yaw = self._parry_select(
                dist, n3_x, n3_y, n3_z_ego, tip_y_chest, n3_y_chest, tip_vy, opp_fw
            )
            cmd = _cmd(self._safe_fw(_FW_IDLE, fw, my_x, my_vx), _ARM_NEUT, p_line, p_pitch, p_yaw)
            self._last_cmd = cmd
            return cmd

        if cadence == 1 and dist > 2.22 and not is_parry_wall:
            cmd = _cmd(self._safe_fw(_FW_ADV, fw, my_x, my_vx), _ARM_NEUT, _L_Q4, 0.0, 0.0)
            self._last_cmd = cmd
            return cmd

        if dist > 2.24:
            line = _L_S6 if (cadence == 3) else _L_Q4
            y = -0.18 if line == _L_S6 else 0.04
            cmd = _cmd(self._safe_fw(_FW_ADV, fw, my_x, my_vx), _ARM_EXT, line, -0.20, y)
            self._last_cmd = cmd
            return cmd

        self._atk_ticks += 1
        line, p, y = self._whip_cut(opp_line, n3_z_ego, self._atk_ticks, variant)
        want_fw = _FW_LUNGE if (dist <= 2.10 or (dist < 2.18 and closing >= 0.8)) else _FW_ADV
        cmd = _cmd(self._safe_fw(want_fw, fw, my_x, my_vx), _ARM_EXT, line, p, y)
        self._last_cmd = cmd
        return cmd
