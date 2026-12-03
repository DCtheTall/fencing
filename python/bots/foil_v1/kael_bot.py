"""KaelBot — Coach Kael's Pure-Heuristic Olympic Foil Bot (`foil_v1`, 10-segment v1 physics + FIE RoW).

Synthesized from 3 Pre-Season Foil Tactical Seeds (`weapon='foil', blade_segments=10`):
1. Seed 1 (Forte-on-Foible Beat-Attack Breaker & Out-of-Measure Point-in-Line):
   - Exploits `obs[48] == 0.2` (PointInLine) and `obs[50]` (opp_bind_loss) to execute
     3D-tracked forte-on-foible `BeatAttack`s against Point-in-Line holders and passive
     stalled guards, exploding into the open torso lamé line the instant `BeatAttack`
     or `opp_bind_loss > 0.15` triggers.
   - Establishes out-of-measure `PointInLine` (`>= 2.80 m`, `0.150 s`) tactically against
     aggressive marchers, forcing them to beat our blade.
2. Seed 2 (Second-Intention Parry-Counter-Riposte & Grace-Window Reprise):
   - Uses high-balance (`parry_mult == 1.0`) `ARM_NEUT` inward-clamped 3D forte parries
     with active centerline sweep pulses to earn `ParryRiposte` (`obs[48] == 0.8`)
     against both lunges and Phase 7.0.1 parryable walking marches.
   - Fires immediate opposite-line ripostes, counter-parries if our own attack is parried
     (`obs[49]` `my_bind_loss > 0.14` or `obs[48] == 0.8` flip), and launches `80 ms`
     grace-window reprises against falling-short lungers (`LungeHold`/`Recovering`).
3. Seed 3 (Broken-Time Tempo March & Compound Feint-Disengage):
   - Varies off-the-line rhythm to avoid `80 ms` simultaneous collisions, uses broken-time
     tempo breaks within the `220 ms` hesitation budget (`HESITATION_TIMEOUT_SECS`) to
     draw premature parries, disengages to open high/low torso lines, and applies
     anti-pull-short discipline against retreating defenders.

Pure Python heuristic ONLY (zero ML/RL/trained weights). 100% deterministic given `reset()`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants (crates/sim-core/src/{fencer,blade,obs,rules/foil}.rs)
_PISTE_HALF_LEN = 7.0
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

_L_Q4 = 0  # High inside  (y=+0.02, z=-0.15, low_bias=+0.04)
_L_S6 = 1  # High outside (y=+0.02, z=+0.16, low_bias=+0.04)
_L_S7 = 2  # Low inside   (y=-0.34, z=-0.16, low_bias=-0.14)
_L_O8 = 3  # Low outside  (y=-0.34, z=+0.18, low_bias=-0.14)

# Observed FootworkState codes
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7

# RowReason codes (obs[48] * 5.0)
_RR_NONE = 0
_RR_PIL = 1
_RR_ATK = 2
_RR_BEAT = 3
_RR_PARRY = 4
_RR_ATK_NO = 5

# (line_y, line_lat, low_line_pitch_bias)
_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),
    (0.02, 0.16, 0.04),
    (-0.34, -0.16, -0.14),
    (-0.34, 0.18, -0.14),
)

_OPP_LINE = (_L_S6, _L_Q4, _L_O8, _L_S7)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class KaelBot(BaseFencerBot):
    """Coach Kael's pure-heuristic FIE Foil fencer for foil_v1 (10-segment v1 physics)."""

    name: str = "KaelBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "foil"
        self.reset(0, "foil")

    def reset(self, side: int = 0, weapon: str = "foil") -> None:
        self._side = int(side)
        self._weapon = str(weapon)

        self._tick = 0
        self._ex_tick = 0
        self._ex_idx = 0
        self._last_phase = 0
        self._prev_score_diff = 0.0
        self._consec_halts = 0

        # Zero-Planting reversal memory (> REVERSAL_MEMORY_SECS = 0.22 s = 13.2 ticks)
        self._adv_mem = 0
        self._ret_mem = 0
        self._step_dir = 0

        # Balance-preserving wrist slew limiter (keeps parry_mult == 1.0)
        self._prev_pitch = 0.0
        self._prev_yaw = 0.0
        self._prev_my_line = _L_S6

        # RoW & tactical sub-timers
        self._prev_row = 0.0
        self._prev_reason = _RR_NONE
        self._prev_my_fw = _ST_EN_GARDE
        self._prev_opp_line = _L_S6
        self._prev_opp_fw = _ST_EN_GARDE
        self._lunge_hold_ticks = 0
        self._opp_rec_ticks = 0
        self._reprise_timer = 0
        self._riposte_timer = 0
        self._riposte_line = _L_S6
        self._parry_timer = 0
        self._parry_hold = 0
        self._parry_line = _L_Q4
        self._sweep_phase = 0
        self._beat_timer = 0
        self._beat_line = _L_Q4
        self._tempo_phase = 0
        self._missed_lunges = 0
        self._prep_lunge_cd = 0
        self._pil_hold_ticks = 0

        # Online within-bout opponent adaptation
        self._opp_rush_ema = 0.25
        self._opp_parry_ema = 0.20
        self._opp_passive_ema = 0.20

    def _on_exchange_reset(self) -> None:
        self._ex_tick = 0
        self._ex_idx += 1
        self._adv_mem = 0
        self._ret_mem = 0
        self._step_dir = 0
        self._lunge_hold_ticks = 0
        self._opp_rec_ticks = 0
        self._reprise_timer = 0
        self._riposte_timer = 0
        self._parry_timer = 0
        self._parry_hold = 0
        self._sweep_phase = 0
        self._beat_timer = 0
        self._tempo_phase = 0
        self._missed_lunges = 0
        self._prep_lunge_cd = 0
        self._pil_hold_ticks = 0
        self._prev_row = 0.0
        self._prev_reason = _RR_NONE
        self._prev_my_fw = _ST_EN_GARDE
        self._prev_opp_line = _L_S6
        self._prev_opp_fw = _ST_EN_GARDE

    def _safe_fw(
        self,
        desired_fw: int,
        my_fw: int,
        my_pos: float,
        my_vx: float,
        my_cd: float,
    ) -> int:
        """Guarantees 0 Planting (3) ticks and 0 rear-boundary OOB losses."""
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if self._step_dir > 0:
                self._adv_mem = 20
            elif self._step_dir < 0:
                self._ret_mem = 20
            elif my_vx > 0.02:
                self._step_dir = 1
                self._adv_mem = 20
            elif my_vx < -0.02:
                self._step_dir = -1
                self._ret_mem = 20
            else:
                self._adv_mem = max(self._adv_mem, 20)
                self._ret_mem = max(self._ret_mem, 20)
        elif my_fw == _ST_EN_GARDE:
            if my_vx > 0.12:
                self._step_dir = 1
                self._adv_mem = max(self._adv_mem, 18)
            elif my_vx < -0.12:
                self._step_dir = -1
                self._ret_mem = max(self._ret_mem, 18)

        fw = desired_fw
        if fw == _FW_RET and my_pos < -5.25:
            fw = _FW_IDLE
        if fw in (_FW_LUNGE, _FW_FLECHE) and my_cd > 0.015:
            fw = _FW_IDLE
        if fw == _FW_RET:
            if self._adv_mem > 0 or (
                my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and self._step_dir != -1
            ):
                fw = _FW_IDLE
        elif fw == _FW_ADV:
            if self._ret_mem > 0 or (
                my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and self._step_dir != 1
            ):
                fw = _FW_IDLE

        if fw == _FW_ADV:
            self._step_dir = 1
            self._adv_mem = 20
        elif fw == _FW_RET:
            self._step_dir = -1
            self._ret_mem = 20
        elif my_fw not in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if self._adv_mem > 0:
                self._adv_mem -= 1
            if self._ret_mem > 0:
                self._ret_mem -= 1
            if self._adv_mem == 0 and self._ret_mem == 0:
                self._step_dir = 0

        return fw

    def _smooth_wrist(self, cmd_p: float, cmd_y: float, max_step: float = 0.22) -> tuple[float, float]:
        dp = _clamp(cmd_p - self._prev_pitch, -max_step, max_step)
        dy = _clamp(cmd_y - self._prev_yaw, -max_step, max_step)
        p = _clamp(self._prev_pitch + dp, -0.60, 0.60)
        y = _clamp(self._prev_yaw + dy, -0.60, 0.60)
        self._prev_pitch = p
        self._prev_yaw = y
        return p, y

    def _aim_torso(
        self,
        dist: float,
        my_arm: float,
        line: int,
        my_fw: int,
        opp_fw: int,
        opp_n1_z_rel: float,
        y_bias: float = 0.0,
    ) -> tuple[float, float]:
        """Exact 3D center-torso lamé targeting avoiding off-target mask, arms, and legs."""
        ly, llat, low_bias = _LINE_OFFSETS[line]
        my_hip = (
            0.60 if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD)
            else 0.73 if my_fw == _ST_RECOVERING
            else 0.79 if my_fw == _ST_FLECHE
            else 0.84
        )
        opp_hip = (
            0.57 if opp_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD)
            else 0.72 if opp_fw == _ST_RECOVERING
            else 0.79 if opp_fw == _ST_FLECHE
            else 0.84
        )

        gx = 0.23 + 0.525 * my_arm
        gy = my_hip + 0.49 + ly
        gz = 0.105 + llat

        opp_forte_z = gz + opp_n1_z_rel
        tx = max(dist - gx, 0.22)
        # Upper-mid chest sweet spot: stays flat even when my_hip drops in LungeDrive
        if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD):
            ty = opp_hip + (0.20 if opp_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD) else 0.24) + y_bias
        else:
            ty = opp_hip + (0.27 if opp_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD) else 0.31) + y_bias
        tz = 0.04 if opp_forte_z < 0.0 else -0.04

        pitch = math.atan2(ty - gy, tx)
        yaw = math.atan2(tz - gz, tx)
        cmd_p = _clamp((pitch - low_bias) / _MAX_WRIST, -0.32, 0.28)
        cmd_y = _clamp(yaw / _MAX_WRIST, -0.58, 0.58)
        return cmd_p, cmd_y

    def _parry_3d(
        self,
        line: int,
        opp_fw: int,
        opp_n2_x: float,
        opp_n2_y: float,
        opp_n2_z: float,
        opp_n3_x: float,
        opp_n3_y: float,
        opp_n3_z: float,
        sweep_bias: float = 0.09,
        for_beat: bool = False,
    ) -> tuple[float, float]:
        """3D forte-on-foible parry: tracks opp_n3 (or opp_n2 when close) with centerline safety."""
        low_bias = _LINE_OFFSETS[line][2]
        # When opponent's foible (n3) has already passed our guard (n3_x < 0.20), track mid-blade (n2)!
        if opp_n3_x < 0.20 and opp_n2_x > opp_n3_x:
            bx, by_pt, bz_pt = opp_n2_x, opp_n2_y, opp_n2_z
        else:
            bx, by_pt, bz_pt = opp_n3_x, opp_n3_y, opp_n3_z

        tx = max(bx, 0.26)
        bp = math.atan2(by_pt, tx)
        by = math.atan2(bz_pt, tx)

        is_lunge = opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE)
        p_floor = -0.28 if is_lunge else -0.44
        cmd_p = _clamp((bp - low_bias) / _MAX_WRIST, p_floor, 0.18)
        if line in (_L_S7, _L_O8):
            cmd_p = _clamp(cmd_p, -0.30, 0.06)

        s_dir = sweep_bias if line in (_L_Q4, _L_S7) else -sweep_bias
        raw_y = (by + s_dir) / _MAX_WRIST
        if for_beat or not is_lunge:
            cmd_y = _clamp(raw_y, -0.42, 0.42)
        elif line in (_L_Q4, _L_S7):
            cmd_y = _clamp(raw_y, -0.24, 0.38)
        else:
            cmd_y = _clamp(raw_y, -0.38, 0.24)
        return cmd_p, cmd_y

    def _open_finish_line(
        self,
        opp_line: int,
        opp_n1_abs_z: float,
        dist: float,
    ) -> int:
        """Selects open torso finishing line, rotating on consecutive halts or missed lunges."""
        if opp_line in (_L_Q4, _L_S7):
            base = _L_S6 if opp_n1_abs_z > -0.05 else _L_Q4
        else:
            base = _L_Q4 if opp_n1_abs_z < 0.05 else _L_S6

        rot = (self._missed_lunges + self._consec_halts) % 3
        if rot == 1:
            return _OPP_LINE[base]
        if rot == 2 and self._opp_parry_ema > 0.35 and dist <= 1.98:
            return _L_O8 if base == _L_S6 else _L_S7
        return base

    def _pack(
        self, fw: int, arm: int, line: int, p: float, y: float
    ) -> dict[str, float | int]:
        self._prev_my_line = line
        return {
            "footwork": int(fw),
            "arm": int(arm),
            "line": int(line),
            "wrist_pitch": float(p),
            "wrist_yaw": float(y),
        }

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1
        phase = int(round(float(obs[47]) * 4.0))
        score_diff = float(obs[46]) * 15.0

        if phase == 0 and self._last_phase >= 2:
            if abs(score_diff - self._prev_score_diff) < 0.1:
                self._consec_halts += 1
            else:
                self._consec_halts = 0
            self._prev_score_diff = score_diff
            self._on_exchange_reset()
        self._last_phase = phase

        if phase >= 2:
            self._prev_row = float(obs[43])
            self._prev_reason = int(round(float(obs[48]) * 5.0))
            return self._pack(_FW_IDLE, _ARM_NEUT, _L_S6, 0.0, 0.0)

        self._ex_tick += 1

        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_v = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * _PISTE_HALF_LEN
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))
        opp_adv_v = closing_v - my_vx

        opp_n1_z = float(obs[32])
        opp_n2_x = float(obs[33])
        opp_n2_y = float(obs[34])
        opp_n2_z = float(obs[35])
        opp_n3_x = float(obs[36])
        opp_n3_y = float(obs[37])
        opp_n3_z = float(obs[38])
        opp_n4_y = float(obs[40])
        opp_n4_z = float(obs[41])

        row = float(obs[43])
        reason = int(round(float(obs[48]) * 5.0))
        my_bind_loss = float(obs[49])
        opp_bind_loss = float(obs[50])

        my_gz = 0.105 + _LINE_OFFSETS[my_line][1]
        opp_n1_abs_z = my_gz + opp_n1_z

        if self._prep_lunge_cd > 0:
            self._prep_lunge_cd -= 1

        # Online within-bout telemetry
        if self._ex_tick == 12:
            rushed = 1.0 if (opp_adv_v > 0.45 and opp_arm > 0.50) else 0.0
            self._opp_rush_ema = 0.72 * self._opp_rush_ema + 0.28 * rushed
            passive = 1.0 if (abs(opp_adv_v) < 0.20 and opp_fw == _ST_EN_GARDE) else 0.0
            self._opp_passive_ema = 0.72 * self._opp_passive_ema + 0.28 * passive

        if opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING) and dist <= 2.58:
            self._opp_rec_ticks += 1
        else:
            self._opp_rec_ticks = 0

        if my_fw == _ST_LUNGE_HOLD and self._prev_my_fw != _ST_LUNGE_HOLD:
            self._missed_lunges += 1

        # RoW transition detectors (ParryRiposte, Second-Intention Counter-Parry, BeatAttack)
        if row > 0.5 and reason == _RR_BEAT and self._prev_reason != _RR_BEAT:
            self._beat_line = my_line
        if row > 0.5 and self._prev_row <= 0.0:
            self._beat_timer = 0
            self._parry_timer = 0
            if reason == _RR_PARRY:
                self._riposte_timer = 24
                self._riposte_line = _L_S6 if self._parry_line in (_L_Q4, _L_S7) else _L_Q4
            else:
                self._riposte_timer = 0
        elif row < -0.5 and self._prev_row > 0.5 and dist < 2.35:
            self._riposte_timer = 0
            self._beat_timer = 0
            if reason == _RR_PARRY or my_bind_loss > 0.14:
                self._opp_parry_ema = min(1.0, self._opp_parry_ema * 0.70 + 0.30)
                self._parry_timer = 14
                self._parry_line = _L_S6 if self._prev_my_line in (_L_Q4, _L_S7) else _L_Q4
                self._parry_hold = 4

        can_explosive = my_fw in (_ST_EN_GARDE, _ST_STEP_REACH, _ST_STEP_CLOSE) and my_cd <= 0.015
        can_clean_lunge = my_fw == _ST_EN_GARDE and my_cd <= 0.015

        def _finish(fw_cmd: int, arm_cmd: int, line_cmd: int, p_cmd: float, y_cmd: float) -> dict[str, float | int]:
            self._prev_row = row
            self._prev_reason = reason
            self._prev_my_fw = my_fw
            self._prev_opp_line = opp_line
            self._prev_opp_fw = opp_fw
            return self._pack(fw_cmd, arm_cmd, line_cmd, p_cmd, y_cmd)

        # 0. CLEAN LUNGE RECOVERY (never linger in LungeHold past 2 ticks; ready to counter-parry!)
        if my_fw == _ST_LUNGE_HOLD:
            self._lunge_hold_ticks += 1
            if self._lunge_hold_ticks >= 2:
                if row < -0.5:
                    pline = _L_Q4 if opp_n3_z <= 0.12 else _L_S6
                    p, y = self._parry_3d(pline, opp_fw, opp_n2_x, opp_n2_y, opp_n2_z, opp_n3_x, opp_n3_y, opp_n3_z)
                    arm_cmd = _ARM_NEUT
                else:
                    pline = _L_Q4 if opp_n3_z < 0.06 else _L_S6
                    p, y = self._aim_torso(dist, my_arm, pline, my_fw, opp_fw, opp_n1_z)
                    arm_cmd = _ARM_EXT if row > 0.5 else _ARM_NEUT
                p, y = self._smooth_wrist(p, y, 0.22)
                fw = self._safe_fw(_FW_REC, my_fw, my_pos, my_vx, my_cd)
                return _finish(fw, arm_cmd, pline, p, y)
        else:
            self._lunge_hold_ticks = 0

        # 1. CLOSE-QUARTERS INFIGHTING (< 1.28 m -> ARM_RETRACT into torso lamé)
        if dist < 1.28:
            if row < -0.5 and opp_fw == _ST_FLECHE:
                pline = _L_Q4 if opp_n3_z <= 0.12 else _L_S6
                p, y = self._parry_3d(pline, opp_fw, opp_n2_x, opp_n2_y, opp_n2_z, opp_n3_x, opp_n3_y, opp_n3_z)
                p, y = self._smooth_wrist(p, y, 0.22)
                fw = self._safe_fw(_FW_IDLE, my_fw, my_pos, my_vx, my_cd)
                return _finish(fw, _ARM_NEUT, pline, p, y)
            line = _L_Q4 if opp_n4_z > 0.02 else _L_S6
            p, y = self._aim_torso(dist, my_arm, line, my_fw, opp_fw, opp_n1_z)
            p, y = self._smooth_wrist(p, y, 0.22)
            fw = self._safe_fw(_FW_IDLE, my_fw, my_pos, my_vx, my_cd)
            return _finish(fw, _ARM_RET, line, p, y)

        # 2. GRACE-WINDOW REPRISE ON ATTACK-NO (opp fell short in LungeHold / Recovering)
        if self._opp_rec_ticks >= 1:
            self._reprise_timer = 14
        if (
            self._reprise_timer > 0
            and (row >= -0.1 or (self._opp_rec_ticks >= 5 and dist >= 1.88))
        ):
            self._reprise_timer -= 1
            self._beat_timer = 0
            line = self._open_finish_line(opp_line, opp_n1_abs_z, dist)
            p, y = self._aim_torso(dist, my_arm, line, my_fw, opp_fw, opp_n1_z)
            p, y = self._smooth_wrist(p, y, 0.24)
            ready = (self._opp_rec_ticks >= 5 or row >= -0.1) and can_explosive
            if 1.66 <= dist <= 2.38 and ready:
                fw_want = _FW_LUNGE
            elif dist > 1.66:
                fw_want = _FW_ADV
            else:
                fw_want = _FW_IDLE
            fw = self._safe_fw(fw_want, my_fw, my_pos, my_vx, my_cd)
            return _finish(fw, _ARM_EXT, line, p, y)

        # 3. ACTIVE OFFENSE WHEN WE HOLD RIGHT-OF-WAY (row > 0.5)
        if row > 0.5:
            self._beat_timer = 0

            # 3a. Point-in-Line held cleanly (reason == 1): impale on entry, else transition to attack
            if reason == _RR_PIL:
                self._pil_hold_ticks += 1
                if dist <= 2.04 and can_explosive:
                    line = self._open_finish_line(opp_line, opp_n1_abs_z, dist)
                    p, y = self._aim_torso(dist, my_arm, line, my_fw, opp_fw, opp_n1_z)
                    p, y = self._smooth_wrist(p, y, 0.22)
                    fw = self._safe_fw(_FW_LUNGE, my_fw, my_pos, my_vx, my_cd)
                    return _finish(fw, _ARM_EXT, line, p, y)
                if self._pil_hold_ticks > 22 and dist > 2.04 and opp_adv_v < 0.30:
                    # Break passive PiL deadlock into an open-line lunge/attack instead of stalling
                    line = self._open_finish_line(opp_line, opp_n1_abs_z, dist)
                    p, y = self._aim_torso(dist, my_arm, line, my_fw, opp_fw, opp_n1_z)
                    p, y = self._smooth_wrist(p, y, 0.20)
                    fw_want = _FW_LUNGE if (dist <= 2.16 and can_clean_lunge) else _FW_ADV
                    fw = self._safe_fw(fw_want, my_fw, my_pos, my_vx, my_cd)
                    return _finish(fw, _ARM_EXT, line, p, y)
                line = _L_S6
                p, y = self._aim_torso(dist, my_arm, line, my_fw, opp_fw, opp_n1_z)
                p, y = self._smooth_wrist(p, y, 0.14)
                fw_want = _FW_RET if (dist < 2.28 and opp_adv_v > 0.45 and my_pos > -5.20) else _FW_IDLE
                fw = self._safe_fw(fw_want, my_fw, my_pos, my_vx, my_cd)
                return _finish(fw, _ARM_EXT, line, p, y)
            self._pil_hold_ticks = 0

            # 3b. Riposte or BeatAttack with opp_bind_loss > 0.15 -> immediate open torso finish!
            if self._riposte_timer > 0 or reason in (_RR_PARRY, _RR_BEAT) or opp_bind_loss > 0.15:
                if self._riposte_timer > 0:
                    self._riposte_timer -= 1
                    line = self._riposte_line
                elif reason == _RR_BEAT:
                    # Disengage cleanly to opposite high line after beating the blade (zero low-line mask/arm halts!)
                    line = _OPP_LINE[self._beat_line] if self._beat_line in (_L_Q4, _L_S6) else _L_Q4
                else:
                    line = self._open_finish_line(opp_line, opp_n1_abs_z, dist)
                p, y = self._aim_torso(dist, my_arm, line, my_fw, opp_fw, opp_n1_z)
                p, y = self._smooth_wrist(p, y, 0.24)
                lmax = 2.34 if (self._riposte_timer > 0 or opp_bind_loss > 0.12 or reason in (_RR_PARRY, _RR_BEAT)) else 2.24
                if 1.66 <= dist <= lmax and can_explosive:
                    fw_want = _FW_LUNGE
                elif dist > 1.66:
                    fw_want = _FW_ADV
                else:
                    fw_want = _FW_IDLE
                fw = self._safe_fw(fw_want, my_fw, my_pos, my_vx, my_cd)
                return _finish(fw, _ARM_EXT, line, p, y)

            # 3c. Broken-Time Tempo March + Feint-Disengage (tempo breaks OUTSIDE 2.44 m parry zone!)
            self._tempo_phase = (self._tempo_phase + 1) % 13
            in_outer_tempo = 2.44 <= dist <= 2.95
            pausing = in_outer_tempo and (self._tempo_phase in (6, 7, 8, 9))
            finish_line = self._open_finish_line(opp_line, opp_n1_abs_z, dist)

            if pausing:
                line = _OPP_LINE[finish_line] if finish_line in (_L_Q4, _L_S6) else _L_Q4
                fw_want = _FW_IDLE
            elif 2.14 <= dist <= 2.38 and (opp_arm >= 0.56 or (self._opp_passive_ema > 0.55 and self._opp_parry_ema > 0.25)) and self._tempo_phase in (2, 3):
                # Inside measure vs extended/parrying defender: crisp beat-sweep before committing!
                bline = _L_Q4 if opp_n3_z < 0.08 else _L_S6
                self._beat_line = bline
                p, y = self._parry_3d(bline, opp_fw, opp_n2_x, opp_n2_y, opp_n2_z, opp_n3_x, opp_n3_y, opp_n3_z, sweep_bias=0.10, for_beat=True)
                p, y = self._smooth_wrist(p, y, 0.24)
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos, my_vx, my_cd)
                return _finish(fw, _ARM_EXT, bline, p, y)
            else:
                line = finish_line
                if opp_adv_v < -0.45:
                    lmax = 1.90
                elif self._opp_parry_ema > 0.45:
                    lmax = 2.06
                else:
                    lmax = 2.20
                if 1.66 <= dist <= lmax and can_clean_lunge:
                    if (
                        my_fw == _ST_EN_GARDE
                        and self._missed_lunges >= 2
                        and opp_arm >= 0.70
                        and dist <= 2.10
                    ):
                        fw_want = _FW_FLECHE
                    else:
                        fw_want = _FW_LUNGE
                elif dist > 1.64:
                    fw_want = _FW_ADV
                else:
                    fw_want = _FW_IDLE

            p, y = self._aim_torso(dist, my_arm, line, my_fw, opp_fw, opp_n1_z)
            p, y = self._smooth_wrist(p, y, 0.24)
            fw = self._safe_fw(fw_want, my_fw, my_pos, my_vx, my_cd)
            return _finish(fw, _ARM_EXT, line, p, y)

        # 4. DEFENSE, BEAT-VS-PIL, COUNTER-PARRY & PULL-SHORT
        opp_stationary_threat = (
            row < -0.5
            and my_fw != _ST_RECOVERING
            and (
                reason == _RR_PIL
                or (opp_fw == _ST_EN_GARDE and abs(opp_adv_v) < 0.25 and opp_arm >= 0.55)
            )
        )
        if (opp_stationary_threat or self._beat_timer > 0) and my_fw != _ST_RECOVERING:
            # 4a. Active 3D forte-on-foible Beat-Attack vs PointInLine or passive stalled guard!
            if self._beat_timer <= 0:
                self._beat_timer = 6
                self._beat_line = _L_Q4 if opp_n3_z < 0.08 else _L_S6
            else:
                self._beat_timer -= 1
            p, y = self._parry_3d(
                self._beat_line,
                opp_fw,
                opp_n2_x,
                opp_n2_y,
                opp_n2_z,
                opp_n3_x,
                opp_n3_y,
                opp_n3_z,
                sweep_bias=0.10,
                for_beat=True,
            )
            p, y = self._smooth_wrist(p, y, 0.24)
            fw = self._safe_fw(_FW_ADV if dist > 1.78 else _FW_IDLE, my_fw, my_pos, my_vx, my_cd)
            return _finish(fw, _ARM_EXT, self._beat_line, p, y)
        if my_fw == _ST_RECOVERING:
            self._beat_timer = 0

        opp_committing = (
            opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE)
            or (row < -0.5 and (opp_arm >= 0.48 or opp_adv_v > 0.35))
        )
        if opp_committing or self._parry_timer > 0:
            # 4b. Out-of-measure Point-in-Line setup (>= 2.82 m) selectively vs aggressive rushers
            if (
                dist >= 2.82
                and self._parry_timer == 0
                and self._opp_rush_ema > 0.65
                and (self._ex_idx % 4 == 2)
                and opp_adv_v > 0.45
                and self._ex_tick <= 24
            ):
                p, y = self._aim_torso(dist, my_arm, _L_S6, my_fw, opp_fw, opp_n1_z)
                p, y = self._smooth_wrist(p, y, 0.14)
                fw = self._safe_fw(_FW_IDLE, my_fw, my_pos, my_vx, my_cd)
                return _finish(fw, _ARM_EXT, _L_S6, p, y)

            # 4c. Pull-Short zone vs explosive LungeDrive at >= 2.04 m
            if (
                self._parry_timer == 0
                and opp_fw == _ST_LUNGE_DRIVE
                and dist >= 2.04
                and my_pos > -5.15
                and self._adv_mem == 0
            ):
                pline = _L_Q4 if opp_n3_z <= 0.14 else _L_S6
                p, y = self._aim_torso(dist, my_arm, pline, my_fw, opp_fw, opp_n1_z)
                p, y = self._smooth_wrist(p, y, 0.20)
                fw = self._safe_fw(_FW_RET, my_fw, my_pos, my_vx, my_cd)
                return _finish(fw, _ARM_NEUT, pline, p, y)

            # 4d. High-balance 3D forte parry + active sweep vs walking marches!
            if self._parry_timer > 0:
                self._parry_timer -= 1
            ref_z = 0.55 * opp_n3_z + 0.45 * opp_n4_z
            hi_thresh = 0.22 if opp_fw == _ST_LUNGE_DRIVE else 0.16
            lo_thresh = -0.12 if opp_fw == _ST_LUNGE_DRIVE else -0.05
            crossed_wide = (
                (self._parry_line == _L_Q4 and ref_z > hi_thresh)
                or (self._parry_line == _L_S6 and ref_z < lo_thresh)
                or (opp_line != self._prev_opp_line)
                or (opp_fw == _ST_LUNGE_DRIVE and self._prev_opp_fw != _ST_LUNGE_DRIVE)
            )
            if self._parry_timer > 0 and not crossed_wide:
                pline = self._parry_line
            elif self._parry_hold > 0 and not crossed_wide:
                self._parry_hold -= 1
                pline = self._parry_line
            else:
                if (
                    opp_n3_y < -0.28
                    and opp_n4_y < -0.28
                    and opp_line in (_L_S7, _L_O8)
                ):
                    pline = _L_S7 if opp_n3_z < 0.12 else _L_O8
                else:
                    pline = _L_Q4 if ref_z <= 0.14 else _L_S6
                self._parry_hold = 4

            # Active centerline sweep pulse vs marching attackers to win Phase 7.0.1 ParryRiposte
            if self._parry_timer == 0 and dist <= 2.14 and opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE, _ST_EN_GARDE):
                self._sweep_phase = (self._sweep_phase + 1) % 8
                if self._sweep_phase >= 6:
                    pline = _L_S6 if pline == _L_Q4 else _L_Q4

            self._parry_line = pline
            p, y = self._parry_3d(
                pline, opp_fw, opp_n2_x, opp_n2_y, opp_n2_z, opp_n3_x, opp_n3_y, opp_n3_z, sweep_bias=0.08
            )
            p, y = self._smooth_wrist(p, y, 0.24)
            want_fw = (
                _FW_RET
                if ((opp_fw == _ST_FLECHE or dist < 1.80) and my_pos > -5.15 and self._adv_mem == 0)
                else _FW_IDLE
            )
            fw = self._safe_fw(want_fw, my_fw, my_pos, my_vx, my_cd)
            return _finish(fw, _ARM_NEUT, pline, p, y)

        # 5. NEUTRAL BEAT-ATTACK VS EXTENDED LINE IN MEASURE (avoid premature simultaneous arm-pokes!)
        if (
            abs(row) < 0.25
            and (opp_arm >= 0.72 or (self._ex_tick >= 20 and opp_arm >= 0.55 and dist <= 2.28))
            and 1.75 <= dist <= 2.40
            and my_fw != _ST_RECOVERING
        ):
            self._beat_timer = 5
            self._beat_line = _L_Q4 if opp_n3_z < 0.08 else _L_S6
            p, y = self._parry_3d(
                self._beat_line,
                opp_fw,
                opp_n2_x,
                opp_n2_y,
                opp_n2_z,
                opp_n3_x,
                opp_n3_y,
                opp_n3_z,
                sweep_bias=0.10,
                for_beat=True,
            )
            p, y = self._smooth_wrist(p, y, 0.24)
            fw = self._safe_fw(_FW_ADV if dist > 1.84 else _FW_IDLE, my_fw, my_pos, my_vx, my_cd)
            return _finish(fw, _ARM_EXT, self._beat_line, p, y)

        # 6. ATTACK-IN-PREPARATION (punish bent-arm advancing opponents)
        opp_in_prep = (
            (opp_arm < 0.48 and (opp_adv_v > 0.14 or opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)))
            or (row < -0.5 and opp_arm < 0.44)
        )
        if opp_in_prep and 1.70 <= dist <= 2.42 and self._prep_lunge_cd == 0:
            line = self._open_finish_line(opp_line, opp_n1_abs_z, dist)
            p, y = self._aim_torso(dist, my_arm, line, my_fw, opp_fw, opp_n1_z)
            p, y = self._smooth_wrist(p, y, 0.24)
            prep_max = 2.30 if opp_adv_v > 0.35 else 2.14
            if dist <= prep_max and can_clean_lunge:
                fw_want = _FW_LUNGE
                self._prep_lunge_cd = 10
            else:
                fw_want = _FW_ADV
            fw = self._safe_fw(fw_want, my_fw, my_pos, my_vx, my_cd)
            return _finish(fw, _ARM_EXT, line, p, y)

        # 7. NEUTRAL BROKEN-TEMPO MEASURE CONTROL (Anti-Mindless-Rush!)
        pref_line = _L_Q4 if (self._ex_idx % 2 == 0) else _L_S6
        p, y = self._aim_torso(dist, my_arm, pref_line, my_fw, opp_fw, opp_n1_z)
        p, y = self._smooth_wrist(p, y, 0.18)

        # Varied opening: PointInLine probe selectively vs non-passive rushers, else staggered start
        if (
            self._ex_idx % 4 == 2
            and self._opp_rush_ema > 0.60
            and self._opp_passive_ema < 0.30
            and dist >= 2.82
            and self._ex_tick <= 20
        ):
            fw = self._safe_fw(_FW_IDLE, my_fw, my_pos, my_vx, my_cd)
            return _finish(fw, _ARM_EXT, _L_S6, p, y)

        # Consecutive-halt symmetry breaker: break simultaneous neutral loops cleanly
        if self._consec_halts >= 1:
            if self._consec_halts % 2 == 1 and self._ex_tick <= 18:
                fw = self._safe_fw(_FW_IDLE, my_fw, my_pos, my_vx, my_cd)
                return _finish(fw, _ARM_NEUT, pref_line, p, y)
            if self._consec_halts % 2 == 0 and dist > 2.20:
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos, my_vx, my_cd)
                return _finish(fw, _ARM_EXT, pref_line, p, y)

        wait_ticks = 28 if self._opp_rush_ema > 0.55 else (8 if self._opp_passive_ema > 0.55 else (28 if (self._ex_idx % 2 == 0) else 14))
        if dist > 2.48 and not (dist < 2.95 and opp_adv_v > 0.85):
            fw = self._safe_fw(_FW_ADV, my_fw, my_pos, my_vx, my_cd)
            arm_cmd = _ARM_NEUT
        elif self._ex_tick >= wait_ticks or (score_diff < 0.0 and self._ex_tick >= 10):
            if dist <= 2.34 and opp_arm >= 0.58:
                self._beat_timer = 5
                self._beat_line = _L_Q4 if opp_n3_z < 0.08 else _L_S6
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos, my_vx, my_cd)
                arm_cmd = _ARM_EXT
            elif dist <= 2.18 and can_clean_lunge:
                fw = self._safe_fw(_FW_LUNGE, my_fw, my_pos, my_vx, my_cd)
                arm_cmd = _ARM_EXT
            else:
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos, my_vx, my_cd)
                arm_cmd = _ARM_EXT
        elif dist < 2.15 and my_pos > -5.15 and self._adv_mem == 0:
            fw = self._safe_fw(_FW_RET, my_fw, my_pos, my_vx, my_cd)
            arm_cmd = _ARM_NEUT
        else:
            fw = self._safe_fw(_FW_IDLE, my_fw, my_pos, my_vx, my_cd)
            arm_cmd = _ARM_NEUT

        return _finish(fw, arm_cmd, pref_line, p, y)
