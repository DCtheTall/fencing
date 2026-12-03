"""TaroBot — Coach Taro's Pure-Python Heuristic FIE Foil Bot (`foil_v1`, 10-segment v1 physics).

Synthesizes 3 Foil tactical seeds engineered for Phase 7.0.1 FIE Foil (`weapon="foil"`,
`blade_segments=10`, `OBS_DIM=51` with `obs[48]` RoW reason & `obs[49:51]` bind_loss):
  1. Explicit `obs[48]` Phase-Driven State Machine (`PointInLine`, `Attack`, `BeatAttack`,
     `ParryRiposte`, `AttackNo`) with `obs[49:51]` forte x balance bind-control reactions,
     anti-march active 3D forte sweeps, pull-short `AttackNo` reprises, and zero-Planting footwork.
  2. Close-Quarters Angulated Torso & Downward Flick (`< 1.80 m` Sixte-to-flank whip-over and
     `< 1.32 m` `ARM_RET` torso punches with corps-a-corps timer escape).
  3. False-Line Invitation Trap & Counter-Time (out-of-measure `>= 2.80 m` `PointInLine` setup
     with dérobement / forte counter-parry against opponent beat attempts).

Pure Python heuristic ONLY (`math`, `numpy`, `bots.base`). 100% deterministic given `reset()`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade,obs,rules/foil}.rs
_PISTE_HALF_LEN = 7.0
_MAX_WRIST = 0.85

# FootworkCmd
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4
_FW_FLECHE = 5

# ArmCmd
_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

# GuardLine
_L_Q4 = 0  # High inside  (y=+0.02, z_shoulder=-0.15 => z_ego=-0.045, low_bias=+0.04)
_L_S6 = 1  # High outside (y=+0.02, z_shoulder=+0.16 => z_ego=+0.265, low_bias=+0.04)
_L_S7 = 2  # Low inside   (y=-0.34, z_shoulder=-0.16 => z_ego=-0.055, low_bias=-0.14)
_L_O8 = 3  # Low outside  (y=-0.34, z_shoulder=+0.18 => z_ego=+0.285, low_bias=-0.14)

# Observed FootworkState
_ST_EG = 0
_ST_REACH = 1
_ST_CLOSE = 2
_ST_PLANT = 3
_ST_LUNGE = 4
_ST_HOLD = 5
_ST_REC = 6
_ST_FLECHE = 7

# RowReason codes (`round(obs[48] * 5.0)`)
_RSN_NONE = 0
_RSN_PIL = 1
_RSN_ATTACK = 2
_RSN_BEAT = 3
_RSN_PARRY = 4
_RSN_ATT_NO = 5

_LINE_Y = (0.02, 0.02, -0.34, -0.34)
_LINE_LAT = (-0.15, 0.16, -0.16, 0.18)
_LINE_P_BIAS = (0.04, 0.04, -0.14, -0.14)
_HIGH_OPPOSITE = (_L_S6, _L_Q4, _L_Q4, _L_S6)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class TaroBot(BaseFencerBot):
    """Coach Taro's deterministic Olympic Foil bot for `foil_v1`."""

    name: str = "TaroBot"

    def __init__(self) -> None:
        self.reset(0, "foil")

    def reset(self, side: int = 0, weapon: str = "foil") -> None:
        self.side: int = int(side)
        self.weapon: str = str(weapon)

        # Bout & phrase state
        self._tick: int = 0
        self._ex_tick: int = 0
        self._ex_idx: int = 0
        self._last_phase: int = 0
        self._prev_score_diff: float = 0.0
        self._consec_halts: int = 0

        # Track lunge elapsed ticks so hip height estimate matches real fencer.rs smoothstep
        self._lunge_ticks: int = 0
        self._opp_lunge_ticks: int = 0
        # Zero-Planting reversal memory (> REVERSAL_MEMORY_SECS = 0.22s = 13.2 ticks)
        self._step_dir: int = 0
        self._rev_cd: int = 0

        # Wrist smoothing
        self._prev_p: float = -0.15
        self._prev_y: float = 0.0

        # Phrase timers
        self._opp_rec_ticks: int = 0
        self._opp_pil_ticks: int = 0
        self._my_pil_ticks: int = 0
        self._lunge_hold_ticks: int = 0
        self._finish_line: int = _L_Q4
        self._parry_line: int = _L_Q4
        self._parry_latch: int = 0
        self._beat_timer: int = 0
        self._pil_beat_ticks: int = 0
        self._bait_timer: int = 0
        self._flick_timer: int = 0
        self._feint_timer: int = 0
        self._parried_in_ex: int = 0
        self._prev_row: float = 0.0
        self._prev_reason: int = 0

        # Online within-bout adaptation EMAs
        self._opp_idle_ema: float = 0.25
        self._opp_adv_ema: float = 0.30
        self._opp_ext_ema: float = 0.40
        self._opp_lunge_count: int = 0
        self._prev_opp_fw: int = 0
        self._opp_line_ema: list[float] = [0.25, 0.45, 0.15, 0.15]

    def _on_exchange(self) -> None:
        self._ex_tick = 0
        self._ex_idx += 1
        self._opp_rec_ticks = 0
        self._opp_pil_ticks = 0
        self._my_pil_ticks = 0
        self._lunge_hold_ticks = 0
        self._lunge_ticks = 0
        self._opp_lunge_ticks = 0
        self._parry_latch = 0
        self._beat_timer = 0
        self._pil_beat_ticks = 0
        self._bait_timer = 0
        self._flick_timer = 0
        self._feint_timer = 0
        self._parried_in_ex = 0
        self._prev_row = 0.0
        self._prev_reason = 0
        # Rotate preferred attack line cleanly every exchange (never add _ex_idx + _consec_halts)
        if self._consec_halts >= 2:
            self._finish_line = (_L_S6, _L_Q4, _L_S7)[self._consec_halts % 3]
        else:
            self._finish_line = _L_S6 if (self._ex_idx % 2 == 1) else _L_Q4

    def _safe_fw(self, fw: int, my_x: float, my_fw: int, my_cd: float, dist: float) -> int:
        # Rear piste boundary guard (-7.0 m OOB)
        if my_x < -6.15 and fw == _FW_RET:
            fw = _FW_ADV
        elif my_x < -5.75 and fw == _FW_RET:
            fw = _FW_IDLE

        # Zero-Planting reversal shield
        if fw in (_FW_ADV, _FW_RET):
            want_dir = 1 if fw == _FW_ADV else -1
            if my_fw in (_ST_REACH, _ST_CLOSE) and self._step_dir != 0 and want_dir != self._step_dir:
                fw = _FW_IDLE
            elif my_fw == _ST_EG and self._rev_cd > 0 and self._step_dir != 0 and want_dir != self._step_dir:
                fw = _FW_IDLE

        # Action cooldown guard for Lunge / Fleche
        if fw in (_FW_LUNGE, _FW_FLECHE) and my_cd > 0.005:
            fw = _FW_ADV if dist > 1.82 else _FW_IDLE
        return fw

    def _aim_torso(
        self,
        dist: float,
        my_fw: int,
        my_arm: float,
        line: int,
        opp_fw: int,
        opp_line: int,
        z_bias: float = 0.0,
        y_bias: float = 0.0,
    ) -> tuple[float, float]:
        """Exact 3D center-torso (lamé) aim accounting for right-handed shoulder offset."""
        if my_fw == _ST_LUNGE:
            # Smoothly interpolate hip drop across 0.28s LungeDrive (~17 ticks)
            t_l = min(1.0, self._lunge_ticks / 12.0)
            my_hip = 0.84 - 0.34 * t_l
        elif my_fw == _ST_HOLD:
            my_hip = 0.50
        elif my_fw == _ST_REC:
            my_hip = 0.72
        else:
            my_hip = 0.84
        if opp_fw == _ST_LUNGE:
            t_ol = min(1.0, self._opp_lunge_ticks / 12.0)
            opp_hip = 0.84 - 0.30 * t_ol
        elif opp_fw == _ST_HOLD:
            opp_hip = 0.54
        elif opp_fw == _ST_REC:
            opp_hip = 0.72
        else:
            opp_hip = 0.84

        my_wrist_x = 0.21 + 0.525 * my_arm + (0.12 if my_fw in (_ST_LUNGE, _ST_HOLD) else 0.0)
        my_wrist_y = my_hip + 0.49 + _LINE_Y[line]
        my_wrist_z = 0.02 if (my_arm < 0.22 and line in (_L_Q4, _L_S7)) else (0.105 + _LINE_LAT[line])

        opp_torso_x = dist - (0.14 if opp_fw in (_ST_LUNGE, _ST_HOLD) else 0.04)
        # Aim at mid-lower torso (opp_hip + 0.22): clears forearm (y~1.35) & mask (y>1.43), above leg!
        opp_torso_y = opp_hip + 0.22 + y_bias
        # Opp sword shoulder sits at z_ego = -0.105; aim slightly toward opp's non-sword flank (+0.02..+0.06)
        arm_avoid_z = 0.06 if line in (_L_S6, _L_O8) else 0.02
        opp_torso_z = arm_avoid_z + z_bias

        dx = max(0.24, opp_torso_x - my_wrist_x)
        dy = opp_torso_y - my_wrist_y
        dz = opp_torso_z - my_wrist_z

        want_p = _clamp(math.atan2(dy, dx), -0.52, 0.52)
        want_y = _clamp(math.atan2(dz, dx), -0.55, 0.55)
        cmd_p = _clamp((want_p - _LINE_P_BIAS[line]) / _MAX_WRIST, -1.0, 1.0)
        cmd_y = _clamp(want_y / _MAX_WRIST, -1.0, 1.0)
        return cmd_p, cmd_y

    def _opp_foible_torso(self, obs: np.ndarray, cur_line: int) -> tuple[float, float, float]:
        """Returns opp 3/4 (or 2/4 fallback only if deeply behind guard): (dx, y_rel_hip, z_rel_center)."""
        cur_y = 0.49 + _LINE_Y[cur_line]
        cur_z = 0.105 + _LINE_LAT[cur_line]
        n3_x = float(obs[36])
        n3_y = float(obs[37])
        n3_z = float(obs[38])
        if n3_x < -0.12:
            n3_x = float(obs[33])
            n3_y = float(obs[34])
            n3_z = float(obs[35])
        return n3_x, cur_y + n3_y, cur_z + n3_z

    def _aim_blade_3d(
        self,
        obs: np.ndarray,
        my_line: int,
        target_line: int,
        z_lead: float = 0.0,
        y_lead: float = 0.0,
        max_yaw: float = 0.46,
    ) -> tuple[float, float]:
        dx, opp_y, opp_z = self._opp_foible_torso(obs, my_line)
        rel_y = (opp_y + y_lead) - (0.49 + _LINE_Y[target_line])
        rel_z = (opp_z + z_lead) - (0.105 + _LINE_LAT[target_line])
        eff_dx = max(0.28, dx)
        want_p = _clamp(math.atan2(rel_y, eff_dx), -0.38, 0.22)
        want_y = _clamp(math.atan2(rel_z, eff_dx), -max_yaw, max_yaw)
        cmd_p = _clamp((want_p - _LINE_P_BIAS[target_line]) / _MAX_WRIST, -1.0, 1.0)
        cmd_y = _clamp(want_y / _MAX_WRIST, -1.0, 1.0)
        return cmd_p, cmd_y

    def _emit(
        self,
        fw: int,
        arm: int,
        line: int,
        cmd_p: float,
        cmd_y: float,
        my_x: float,
        my_fw: int,
        my_cd: float,
        dist: float,
        slew: float = 0.24,
    ) -> dict[str, float | int]:
        fw = self._safe_fw(fw, my_x, my_fw, my_cd, dist)
        dp = _clamp(cmd_p - self._prev_p, -slew, slew)
        dy = _clamp(cmd_y - self._prev_y, -slew, slew)
        p = _clamp(self._prev_p + dp, -1.0, 1.0)
        y = _clamp(self._prev_y + dy, -1.0, 1.0)
        self._prev_p = p
        self._prev_y = y
        return {
            "footwork": int(fw),
            "arm": int(arm),
            "line": int(line),
            "wrist_pitch": float(p),
            "wrist_yaw": float(y),
        }

    def _select_parry_line(self, opp_y: float, opp_z: float, opp_fw: int, opp_line: int) -> int:
        # Drop to low line ONLY if opponent blade is genuinely low during a committed lunge
        if opp_fw in (_ST_LUNGE, _ST_HOLD) and opp_y < 0.22 and opp_line in (_L_S7, _L_O8):
            return _L_S7 if opp_z < 0.08 else _L_O8
        return _L_Q4 if opp_z < 0.08 else _L_S6

    def _open_finish_line(self, opp_line: int, opp_z: float, dist: float = 2.0) -> int:
        """Pick an open torso line clearing opponent's extended arm; vary safely on halts."""
        if opp_line in (_L_Q4, _L_S7) or opp_z > -0.05:
            cand = _L_S6
        else:
            cand = _L_Q4
        # If we were parried in this exchange, switch to opposite high line
        if self._parried_in_ex % 2 == 1:
            cand = _HIGH_OPPOSITE[cand]
        # On repeated off-target halts at close/mid range, drop under guard to Septime/Octave rather than into opp's arm
        if self._consec_halts >= 2 and dist <= 1.85:
            return _L_S7 if opp_line in (_L_S6, _L_O8) else _L_O8
        return cand

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1
        phase = int(round(float(obs[47]) * 4.0))
        score_diff = float(obs[46])

        # Detect halt vs touch accurately across 0 -> 1 (Lockout) -> 2 (TouchScored/Halt) -> 0
        if phase in (2, 3) and self._last_phase not in (2, 3):
            if phase == 3 or abs(score_diff - self._prev_score_diff) < 1e-4:
                self._consec_halts += 1
            else:
                self._consec_halts = 0
            self._prev_score_diff = score_diff

        if phase != 0:
            self._step_dir = 0
            self._rev_cd = 0
            self._last_phase = phase
            return self._emit(_FW_IDLE, _ARM_NEUT, _L_Q4, -0.15, 0.0, 0.0, _ST_EG, 0.0, 4.0)

        if self._last_phase != 0:
            self._on_exchange()
        self._last_phase = phase
        self._ex_tick += 1

        # Unpack 51-dim ego observation
        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing = float(obs[1]) * 5.0
        my_x = float(obs[2]) * _PISTE_HALF_LEN
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        row = float(obs[43])
        cac = float(obs[44])
        reason = int(round(float(obs[48]) * 5.0))
        my_bl = float(obs[49])
        opp_bl = float(obs[50])

        # Update zero-Planting reversal memory
        if my_fw in (_ST_REACH, _ST_CLOSE):
            self._rev_cd = 16
            if abs(my_vx) > 0.05:
                self._step_dir = 1 if my_vx > 0 else -1
        elif my_fw == _ST_EG:
            if self._rev_cd > 0:
                self._rev_cd -= 1
            if self._rev_cd == 0:
                self._step_dir = 0
        else:
            self._rev_cd = 0
            self._step_dir = 0

        # Online opponent telemetry EMAs
        a = 0.04
        self._opp_idle_ema = (1.0 - a) * self._opp_idle_ema + a * (1.0 if opp_fw == _ST_EG else 0.0)
        self._opp_adv_ema = (1.0 - a) * self._opp_adv_ema + a * (1.0 if opp_fw in (_ST_REACH, _ST_CLOSE) else 0.0)
        self._opp_ext_ema = (1.0 - a) * self._opp_ext_ema + a * (1.0 if opp_arm >= 0.72 else 0.0)
        for i in range(4):
            self._opp_line_ema[i] = (1.0 - a) * self._opp_line_ema[i] + a * (1.0 if opp_line == i else 0.0)
        if opp_fw == _ST_LUNGE and self._prev_opp_fw != _ST_LUNGE:
            self._opp_lunge_count += 1
        self._prev_opp_fw = opp_fw

        if opp_fw in (_ST_HOLD, _ST_REC):
            self._opp_rec_ticks += 1
        else:
            self._opp_rec_ticks = 0

        if opp_arm >= 0.82 and opp_fw not in (_ST_LUNGE, _ST_FLECHE):
            self._opp_pil_ticks += 1
        else:
            self._opp_pil_ticks = 0

        if my_fw == _ST_HOLD:
            self._lunge_hold_ticks += 1
        else:
            self._lunge_hold_ticks = 0

        if my_fw == _ST_LUNGE:
            self._lunge_ticks += 1
        else:
            self._lunge_ticks = 0

        if opp_fw == _ST_LUNGE:
            self._opp_lunge_ticks += 1
        else:
            self._opp_lunge_ticks = 0

        # Detect if our attack was just parried
        if self._prev_row > 0.5 and row < -0.5 and reason == _RSN_PARRY:
            self._parried_in_ex += 1
        self._prev_row = row
        self._prev_reason = reason

        if reason == _RSN_PIL and row < -0.5:
            self._pil_beat_ticks += 1
        else:
            self._pil_beat_ticks = 0

        dx3, opp_y, opp_z = self._opp_foible_torso(obs, my_line)

        # ------------------------------------------------------------------
        # 1. Active Lunge / LungeHold / Recovering continuation
        # ------------------------------------------------------------------
        if my_fw == _ST_LUNGE:
            p, y = self._aim_torso(dist, my_fw, my_arm, self._finish_line, opp_fw, opp_line)
            return self._emit(_FW_LUNGE, _ARM_EXT, self._finish_line, p, y, my_x, my_fw, my_cd, dist, slew=0.35)

        if my_fw == _ST_HOLD:
            if row > 0.5 and dist < 1.80 and self._lunge_hold_ticks < 6:
                p, y = self._aim_torso(dist, my_fw, my_arm, self._finish_line, opp_fw, opp_line)
                return self._emit(_FW_ADV, _ARM_EXT, self._finish_line, p, y, my_x, my_fw, my_cd, dist, slew=0.35)
            p_line = self._select_parry_line(opp_y, opp_z, opp_fw, opp_line)
            p, y = self._aim_blade_3d(obs, my_line, p_line)
            return self._emit(_FW_REC, _ARM_NEUT, p_line, p, y, my_x, my_fw, my_cd, dist, slew=0.26)

        if my_fw == _ST_REC:
            p_line = self._select_parry_line(opp_y, opp_z, opp_fw, opp_line)
            p, y = self._aim_blade_3d(obs, my_line, p_line)
            return self._emit(_FW_IDLE, _ARM_NEUT, p_line, p, y, my_x, my_fw, my_cd, dist, slew=0.25)

        # ------------------------------------------------------------------
        # 2. Close-Quarters Infighting & Corps-a-Corps Safety (< 1.34 m)
        # ------------------------------------------------------------------
        if dist < 1.34:
            # Avoid corps-a-corps halt while keeping point on torso
            c_line = _L_S7 if opp_line in (_L_Q4, _L_S6) else _L_Q4
            arm = _ARM_RET if dist < 1.24 else _ARM_EXT
            fw = _FW_RET if cac > 0.35 else _FW_IDLE
            # Keep pitch flat/slightly up in Septime so it never hits leg
            p, y = self._aim_torso(dist, my_fw, my_arm, c_line, opp_fw, opp_line, y_bias=0.04)
            return self._emit(fw, arm, c_line, p, y, my_x, my_fw, my_cd, dist, slew=0.36)

        # ------------------------------------------------------------------
        # 3. Explicit obs[48] Right-of-Way State Machine
        # ------------------------------------------------------------------

        # A. ParryRiposte (reason == 4)
        if reason == _RSN_PARRY:
            if row > 0.5:
                # Riposte in clear high line (prefer Sixte vs opp Quarte/Septime to clear inside arm!)
                r_line = _L_S6 if opp_line in (_L_Q4, _L_S7) else _L_Q4
                if opp_fw == _ST_LUNGE and opp_line == r_line:
                    r_line = _HIGH_OPPOSITE[r_line]
                if self._consec_halts >= 1:
                    if self._consec_halts % 3 == 1:
                        r_line = _HIGH_OPPOSITE[r_line]
                    elif self._consec_halts % 3 == 2:
                        r_line = _L_S7 if opp_line in (_L_S6, _L_O8) else _L_O8
                self._finish_line = r_line
                y_b = 0.08 if r_line in (_L_S7, _L_O8) else (-0.03 if self._consec_halts >= 1 else 0.0)
                p, y = self._aim_torso(dist, my_fw, my_arm, r_line, opp_fw, opp_line, y_bias=y_b)
                if dist > 2.30:
                    fw = _FW_FLECHE if (my_cd <= 0.005 and opp_fw == _ST_REC) else _FW_ADV
                elif dist > 2.02 and opp_fw == _ST_EG and opp_arm >= 0.75:
                    # Don't fall short into an extended standing guard at 2.05-2.25m; close first
                    fw = _FW_ADV
                elif dist > 1.62:
                    if self._consec_halts >= 1 and (self._consec_halts % 2 == 1) and opp_fw == _ST_LUNGE and dist <= 1.85:
                        fw = _FW_ADV if dist > 1.72 else _FW_IDLE
                    else:
                        fw = _FW_LUNGE if my_cd <= 0.005 else _FW_ADV
                else:
                    fw = _FW_IDLE
                return self._emit(fw, _ARM_EXT, r_line, p, y, my_x, my_fw, my_cd, dist, slew=0.90)
            else:
                # Opponent holds ParryRiposte: escape bind_loss or counter-parry cleanly in 3D
                if my_bl > 0.14 and dist < 2.25:
                    esc_line = _HIGH_OPPOSITE[opp_line]
                    p, y = self._aim_blade_3d(obs, my_line, esc_line)
                    return self._emit(_FW_RET, _ARM_NEUT, esc_line, p, y, my_x, my_fw, my_cd, dist, slew=0.24)
                p_line = self._select_parry_line(opp_y, opp_z, opp_fw, opp_line)
                p, y = self._aim_blade_3d(obs, my_line, p_line)
                return self._emit(_FW_IDLE, _ARM_NEUT, p_line, p, y, my_x, my_fw, my_cd, dist, slew=0.24)

        # Universal Anti-Lunge / Anti-Fleche Defense when we don't hold RoW
        if row <= 0.25 and opp_fw in (_ST_LUNGE, _ST_FLECHE) and reason != _RSN_PIL:
            p_line = self._select_parry_line(opp_y, opp_z, opp_fw, opp_line)
            p, y = self._aim_blade_3d(obs, my_line, p_line)
            fw = _FW_RET if dist > 2.22 else _FW_IDLE
            return self._emit(fw, _ARM_NEUT, p_line, p, y, my_x, my_fw, my_cd, dist, slew=0.26)

        # B. AttackNo (reason == 5) or Opponent LungeHold/Recovering Reprise
        # CRITICAL (foil.rs): ATTACK_END_GRACE_SECS = 0.080s (5 ticks)! Never lunge while row < -0.25!
        if self._opp_rec_ticks >= 1 and row < 0.25:
            if row < -0.25:
                # Grace window still active: hold/parry for ticks 1-2, pre-extend arm ticks 3-5, never lunge yet
                if self._opp_rec_ticks >= 3:
                    f_line = self._open_finish_line(opp_line, opp_z, dist)
                    p, y = self._aim_torso(dist, my_fw, my_arm, f_line, opp_fw, opp_line)
                    return self._emit(_FW_IDLE, _ARM_EXT, f_line, p, y, my_x, my_fw, my_cd, dist, slew=0.35)
                p_line = self._select_parry_line(opp_y, opp_z, opp_fw, opp_line)
                p, y = self._aim_blade_3d(obs, my_line, p_line)
                return self._emit(_FW_IDLE, _ARM_NEUT, p_line, p, y, my_x, my_fw, my_cd, dist, slew=0.28)
            f_line = self._open_finish_line(opp_line, opp_z, dist)
            self._finish_line = f_line
            p, y = self._aim_torso(dist, my_fw, my_arm, f_line, opp_fw, opp_line)
            fw = _FW_LUNGE if (dist <= 2.12 and my_cd <= 0.005) else _FW_ADV
            return self._emit(fw, _ARM_EXT, f_line, p, y, my_x, my_fw, my_cd, dist, slew=0.45)
        if reason == _RSN_ATT_NO and row < 0.25 and not (opp_fw in (_ST_REACH, _ST_CLOSE) and opp_arm >= 0.55):
            f_line = self._open_finish_line(opp_line, opp_z, dist)
            self._finish_line = f_line
            p, y = self._aim_torso(dist, my_fw, my_arm, f_line, opp_fw, opp_line)
            fw = _FW_LUNGE if (dist <= 2.04 and my_cd <= 0.005) else _FW_ADV
            return self._emit(fw, _ARM_EXT, f_line, p, y, my_x, my_fw, my_cd, dist, slew=0.38)

        # C. PointInLine (reason == 1)
        if reason == _RSN_PIL:
            if row > 0.5:
                # We hold PointInLine! Check if opponent is trying to beat inside 2.45 m
                opp_beat_threat = (dx3 < 0.36 and abs(obs[38]) < 0.14 and dist < 2.45 and closing > 0.4)
                if opp_beat_threat:
                    self._bait_timer = 10
                if self._bait_timer > 0:
                    self._bait_timer -= 1
                    p_line = self._select_parry_line(opp_y, opp_z, opp_fw, opp_line)
                    p, y = self._aim_blade_3d(obs, my_line, p_line, z_lead=0.06)
                    return self._emit(_FW_IDLE, _ARM_NEUT, p_line, p, y, my_x, my_fw, my_cd, dist, slew=0.24)
                if dist <= 2.00 and my_cd <= 0.005:
                    self._finish_line = _L_Q4
                    p, y = self._aim_torso(dist, my_fw, my_arm, _L_Q4, opp_fw, opp_line)
                    return self._emit(_FW_LUNGE, _ARM_EXT, _L_Q4, p, y, my_x, my_fw, my_cd, dist, slew=0.28)
                p, y = self._aim_torso(dist, my_fw, my_arm, _L_Q4, opp_fw, opp_line)
                p = _clamp(p, -0.32, 0.32)
                y = _clamp(y, -0.32, 0.32)
                fw = _FW_RET if (dist < 2.10 and closing > 0.6) else _FW_IDLE
                return self._emit(fw, _ARM_EXT, _L_Q4, p, y, my_x, my_fw, my_cd, dist, slew=0.14)
            else:
                # Opponent holds PointInLine: match same lateral side and sweep smoothly through opp blade
                # Never walk inside 1.98m while opp still holds PiL!
                self._beat_timer = (self._beat_timer + 1) % 12
                b_line = _L_Q4 if opp_z < 0.08 else _L_S6
                if self._pil_beat_ticks > 24 and (self._pil_beat_ticks % 20) >= 12:
                    b_line = _HIGH_OPPOSITE[b_line]
                amp = 0.20 if self._pil_beat_ticks > 14 else 0.14
                # Smooth triangle sweep (-amp -> +amp -> -amp) so blade never teleports past thin PiL
                phase_t = self._beat_timer
                tri = (phase_t / 3.0 - 1.0) if phase_t < 6 else (1.0 - (phase_t - 6) / 3.0)
                z_sweep = amp * tri
                p, y = self._aim_blade_3d(obs, my_line, b_line, z_lead=z_sweep, max_yaw=0.72)
                adv_lim = 2.04 if self._pil_beat_ticks > 14 else 2.26
                if dist > adv_lim:
                    fw = _FW_ADV
                elif dist < 1.98:
                    fw = _FW_RET
                else:
                    fw = _FW_IDLE
                return self._emit(fw, _ARM_EXT, b_line, p, y, my_x, my_fw, my_cd, dist, slew=0.36)

        # D. BeatAttack (reason == 3)
        if reason == _RSN_BEAT:
            if row > 0.5:
                # We hold BeatAttack (immune to out-of-measure PiL!). Disengage & finish!
                f_line = self._open_finish_line(opp_line, opp_z, dist)
                self._finish_line = f_line
                y_b = 0.06 if (self._opp_idle_ema > 0.45 and opp_line == _L_Q4) else 0.0
                p, y = self._aim_torso(dist, my_fw, my_arm, f_line, opp_fw, opp_line, y_bias=y_b)
                if dist <= 2.04 and (opp_bl > 0.06 or dist <= 1.94) and my_cd <= 0.005:
                    return self._emit(_FW_LUNGE, _ARM_EXT, f_line, p, y, my_x, my_fw, my_cd, dist, slew=0.42)
                return self._emit(_FW_ADV, _ARM_EXT, f_line, p, y, my_x, my_fw, my_cd, dist, slew=0.30)
            else:
                # Opponent holds BeatAttack: pull short at 2.04..2.22m, stand firm with full balance <= 2.00m
                p_line = self._select_parry_line(opp_y, opp_z, opp_fw, opp_line)
                sweep = (0.025 if (self._ex_tick % 6) < 3 else -0.025) if dx3 > 0.25 else 0.0
                p, y = self._aim_blade_3d(obs, my_line, p_line, z_lead=sweep)
                pull_short = (
                    my_bl > 0.12
                    or dist < 1.56
                    or (opp_fw == _ST_LUNGE and dist > 2.16)
                    or (opp_fw in (_ST_REACH, _ST_CLOSE) and 2.04 <= dist <= 2.22)
                )
                fw = _FW_RET if pull_short else _FW_IDLE
                return self._emit(fw, _ARM_NEUT, p_line, p, y, my_x, my_fw, my_cd, dist, slew=0.28)

        # E. Attack (reason == 2)
        if reason == _RSN_ATTACK:
            if row > 0.5:
                # We hold Attack: use broken-tempo cadence + feint-disengage / angulated flick!
                # Never blindly walk in a single line into a Phase 7.0.1 active parry.
                f_line = self._open_finish_line(opp_line, opp_z, dist)
                if my_bl > 0.10:
                    # Being bound! Disengage to opposite line & brief flick/feint
                    f_line = _HIGH_OPPOSITE[my_line]
                self._finish_line = f_line

                # Close-quarters Angulated Torso Flick inside 1.66 m ONLY vs static parry shell
                if 1.38 <= dist <= 1.66 and opp_fw == _ST_EG and self._opp_idle_ema > 0.50 and opp_arm < 0.60:
                    self._flick_timer = (self._flick_timer + 1) % 6
                    if self._flick_timer < 1:
                        return self._emit(_FW_ADV, _ARM_EXT, _L_S6, 0.22, -0.22, my_x, my_fw, my_cd, dist, slew=0.38)
                    else:
                        return self._emit(_FW_ADV if dist > 1.48 else _FW_IDLE, _ARM_EXT, _L_S6, -0.44, -0.40, my_x, my_fw, my_cd, dist, slew=0.45)

                y_b = 0.06 if (self._opp_idle_ema > 0.45 and opp_line == _L_Q4) else 0.0
                p, y = self._aim_torso(dist, my_fw, my_arm, f_line, opp_fw, opp_line, y_bias=y_b)
                # Commit Lunge into open line; against stationary parry walls (opp_idle_ema > 0.45), close to <= 1.82m
                lunge_lim = 1.82 if (opp_fw == _ST_EG and self._opp_idle_ema > 0.45) else 1.94
                if dist <= lunge_lim and my_cd <= 0.005:
                    return self._emit(_FW_LUNGE, _ARM_EXT, f_line, p, y, my_x, my_fw, my_cd, dist, slew=0.38)

                # Broken-tempo march (micro-pause 4 ticks every 16 ticks, well < 13-tick hesitation limit)
                cyc = self._ex_tick % 16
                fw = _FW_ADV if (cyc < 12 or dist > 2.35) else _FW_IDLE
                return self._emit(fw, _ARM_EXT, f_line, p, y, my_x, my_fw, my_cd, dist, slew=0.26)
            else:
                # Opponent holds Attack:
                # 1) Pull short if opp lunges from far (> 2.20 m)
                if opp_fw == _ST_LUNGE and dist > 2.20:
                    p_line = self._select_parry_line(opp_y, opp_z, opp_fw, opp_line)
                    p, y = self._aim_blade_3d(obs, my_line, p_line)
                    return self._emit(_FW_RET, _ARM_NEUT, p_line, p, y, my_x, my_fw, my_cd, dist, slew=0.20)
                # 2) Active Phase 7.0.1 middle-on-middle forte sweep vs marchers & lungers!
                # Use 1-tick latch (break immediately on opp line change) so disengages don't slip past
                cand = self._select_parry_line(opp_y, opp_z, opp_fw, opp_line)
                if cand != self._parry_line:
                    if self._parry_latch > 0:
                        self._parry_latch -= 1
                    else:
                        self._parry_line = cand
                        self._parry_latch = 1
                sweep = (0.035 if (self._ex_tick % 6) < 3 else -0.035) if dx3 > 0.25 else 0.0
                p, y = self._aim_blade_3d(obs, my_line, self._parry_line, z_lead=sweep)
                fw = _FW_RET if dist < 1.62 else _FW_IDLE
                return self._emit(fw, _ARM_NEUT, self._parry_line, p, y, my_x, my_fw, my_cd, dist, slew=0.26)

        # ------------------------------------------------------------------
        # 4. Neutral State (reason == 0)
        # ------------------------------------------------------------------
        # False-Line Invitation Trap: hold >= 10 ticks out of measure (>= 2.82m) vs non-PiL campers
        if (self._ex_idx % 3 == 2) and self._opp_adv_ema < 0.55 and self._opp_ext_ema < 0.72 and dist >= 2.82 and self._ex_tick <= 14:
            p, y = self._aim_torso(dist, my_fw, my_arm, _L_Q4, opp_fw, opp_line)
            return self._emit(_FW_IDLE, _ARM_EXT, _L_Q4, _clamp(p, -0.3, 0.3), _clamp(y, -0.3, 0.3), my_x, my_fw, my_cd, dist, slew=0.14)

        # Rotate opening cadence on halts; faster probe vs high-ext PiL bots on fresh phrases
        if self._consec_halts >= 1:
            open_wait = (4, 8, 12)[self._consec_halts % 3]
        else:
            open_wait = 4 if self._opp_ext_ema > 0.65 else 6
        if self._ex_tick <= open_wait:
            p, y = self._aim_torso(dist, my_fw, my_arm, _L_Q4, opp_fw, opp_line)
            return self._emit(_FW_IDLE, _ARM_NEUT, _L_Q4, p, y, my_x, my_fw, my_cd, dist, slew=0.16)

        # Close out-of-measure gap cleanly with ARM_NEUT (don't give away easy out-of-measure PiL)
        if dist > 2.52:
            p, y = self._aim_torso(dist, my_fw, my_arm, _L_Q4, opp_fw, opp_line)
            return self._emit(_FW_ADV, _ARM_NEUT, _L_Q4, p, y, my_x, my_fw, my_cd, dist, slew=0.18)

        # Attack-in-Preparation if opponent arm is bent (< 0.48) inside 2.15 m
        if opp_arm < 0.48 and dist <= 2.15 and my_cd <= 0.005:
            f_line = self._open_finish_line(opp_line, opp_z, dist)
            self._finish_line = f_line
            p, y = self._aim_torso(dist, my_fw, my_arm, f_line, opp_fw, opp_line)
            return self._emit(_FW_LUNGE, _ARM_EXT, f_line, p, y, my_x, my_fw, my_cd, dist, slew=0.35)

        # Otherwise: 3D BeatAttack entry (bypasses 80 ms simultaneous window!)
        b_line = _L_Q4 if opp_z < 0.08 else _L_S6
        self._beat_timer = (self._beat_timer + 1) % 10
        z_sweep = -0.08 if self._beat_timer < 5 else 0.08
        p, y = self._aim_blade_3d(obs, my_line, b_line, z_lead=z_sweep)
        return self._emit(_FW_ADV, _ARM_EXT, b_line, p, y, my_x, my_fw, my_cd, dist, slew=0.28)
