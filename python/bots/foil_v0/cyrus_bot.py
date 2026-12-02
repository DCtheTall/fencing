"""CyrusBot — Pure-Python Heuristic Olympic Foil Fencer (`foil_v0`, `blade_segments=10`).

Synthesizes 3 classical FIE Foil tactical systems:
1. Broken-Tempo March & Compound Feint-Disengage (maintaining RowReason::Attack
   within < 0.22 s hesitation, dropping under extended high-line arms via Septime/Octave
   to score clean valid Torso lamé touches without off-target white lights).
2. Classical Forte-on-Foible Parry-Riposte & Counter-Riposte (closed-loop obs[36:39]
   foible interception with linear guard_line arm_drive maximizing forte x balance bind_loss,
   followed by exact-measure 4-zone direct torso riposte without over-lunging).
3. Second-Intention Point-in-Line & Forte Beat-Attack (establishing FIE t.84 Point-in-Line
   to force searches/derobements, and active forte Beat-Attacks to break opponent PIL or
   neutral/simultaneous locks).
"""
from __future__ import annotations

import math
import numpy as np
from bots.base import BaseFencerBot

# Footwork commands
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_RECOVER = 4
_FW_FLECHE = 5

# Arm commands
_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

# Guard lines (y_off, z_off in ego frame)
_Q4 = 0  # Quarte  (high inside:  y=+0.02, z=-0.15)
_S6 = 1  # Sixte   (high outside: y=+0.02, z=+0.16)
_S7 = 2  # Septime (low inside:   y=-0.34, z=-0.16)
_O8 = 3  # Octave  (low outside:  y=-0.34, z=+0.18)

_LINE_Z = (-0.15, 0.16, -0.16, 0.18)
_LINE_Y = (0.02, 0.02, -0.34, -0.34)

_REV_MEM = 16       # > 0.22 s REVERSAL_MEMORY_SECS -> guaranteed 0 Planting ticks
_OOB_NO_RET = -5.55
_OOB_FIGHT = -6.05
_WRIST_SCALE = 0.85


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class CyrusBot(BaseFencerBot):
    """Olympic Foil Coach Cyrus's deterministic heuristic bot for `foil_v0`."""

    name: str = "CyrusBot"

    def __init__(self) -> None:
        self.reset(0, "foil")

    def reset(self, side: int = 0, weapon: str = "foil") -> None:
        self._side = int(side)
        self._weapon = str(weapon)

        # Footwork zero-plant memory
        self._adv_mem = 0
        self._ret_mem = 0

        # Exchange & bout state
        self._prev_phase = 0
        self._ex_tick = 0
        self._exchange_idx = 0
        self._prev_row = 0.0
        self._neutral_ticks = 0
        self._row_held_ticks = 0

        # Tactical sub-states
        self._opening_mode = 0  # 0 = PIL, 1 = Broken-Tempo March, 2 = Patient Parry-Riposte
        self._pil_established = False
        self._riposte_timer = 0
        self._riposte_line = _Q4
        self._parry_line = _Q4
        self._parry_lock_t = 0
        self._counter_parry_t = 0

        # March & compound feint-disengage state
        self._feint_line = _Q4
        self._disengage_timer = 0
        self._disengage_line = _O8
        self._beat_timer = 0
        self._beat_line = _S6

        # Online opponent adaptation (deterministic EMAs across exchanges)
        self._opp_rush_score = 0.0
        self._opp_parry_score = 0.0
        self._opp_rushed_in_ex = False
        self._my_attack_parried_in_ex = False
        self._prev_opp_tip_z_ego = 0.0

    def _on_new_exchange(self, score_diff: float) -> None:
        if self._ex_tick > 8:
            self._opp_rush_score = 0.60 * self._opp_rush_score + 0.40 * (1.0 if self._opp_rushed_in_ex else 0.0)
            self._opp_parry_score = 0.60 * self._opp_parry_score + 0.40 * (1.0 if self._my_attack_parried_in_ex else 0.0)

        self._exchange_idx += 1
        self._ex_tick = 0
        self._adv_mem = 0
        self._ret_mem = 0
        self._prev_row = 0.0
        self._neutral_ticks = 0
        self._row_held_ticks = 0
        self._pil_established = False
        self._riposte_timer = 0
        self._parry_lock_t = 0
        self._counter_parry_t = 0
        self._disengage_timer = 0
        self._beat_timer = 0
        self._opp_rushed_in_ex = False
        self._my_attack_parried_in_ex = False

        # Adaptive opening selection (never blind tick-1 rush!)
        if self._opp_rush_score > 0.50:
            self._opening_mode = 2 if (self._exchange_idx % 4 != 0) else 0
        elif score_diff > 0.5:
            self._opening_mode = 0 if (self._exchange_idx % 2 == 0) else 2
        else:
            self._opening_mode = self._exchange_idx % 3

        self._feint_line = _Q4 if (self._exchange_idx % 2 == 0) else _S6
        self._parry_line = _Q4
        self._riposte_line = _Q4
        self._beat_line = _S6 if (self._exchange_idx % 2 == 0) else _Q4

    def _safe_fw(self, desired_fw: int, my_pos: float, my_fw: int, my_cd: float) -> int:
        """Enforces 0 Planting ticks and 0 rear-boundary OOB losses."""
        if my_fw in (4, 5):  # LungeDrive / LungeHold
            if desired_fw == _FW_RECOVER or my_fw == 5:
                return _FW_RECOVER
            return desired_fw if desired_fw == _FW_LUNGE else _FW_IDLE
        if my_fw in (6, 7):  # Recovering / Fleche
            return _FW_IDLE

        if my_pos < _OOB_FIGHT and desired_fw in (_FW_RET, _FW_IDLE):
            desired_fw = _FW_ADV
        elif my_pos < _OOB_NO_RET and desired_fw == _FW_RET:
            desired_fw = _FW_IDLE

        if desired_fw == _FW_ADV and self._ret_mem > 0:
            return _FW_IDLE
        if desired_fw == _FW_RET and self._adv_mem > 0:
            return _FW_IDLE

        if desired_fw in (_FW_LUNGE, _FW_FLECHE) and my_cd > 0.01:
            return _FW_IDLE

        if desired_fw == _FW_ADV:
            self._adv_mem = _REV_MEM
        elif desired_fw == _FW_RET:
            self._ret_mem = _REV_MEM
        return desired_fw

    @staticmethod
    def _strike_fw(dist: float) -> int:
        """Exact 4-zone Foil measure (prevents over-lunging past opponent's torso!):
        < 1.44 m: ARM_RETRACT infighting
        1.44..1.74 m: standing ARM_EXTEND direct thrust (NO lunge!)
        1.74..2.16 m: crisp LUNGE into torso!
        > 2.16 m: ADVANCE into strike measure.
        """
        if dist <= 1.74:
            return _FW_IDLE
        if dist <= 2.16:
            return _FW_LUNGE
        return _FW_ADV

    @staticmethod
    def _torso_aim(
        line: int,
        dist: float,
        my_fw: int,
        opp_fw: int,
        my_arm: float,
    ) -> tuple[float, float]:
        """Dead-center Torso (lamé) aim with strict downward high-line pitch (never lifting
        over the opponent's chest during LungeDrive/LungeHold!).
        """
        guard_fwd = 0.15 + 0.585 * my_arm
        dx = max(0.95, dist - guard_fwd - (0.08 if opp_fw in (4, 5) else 0.0))

        # During LungeDrive/LungeHold, hip drops to ~0.56 m (guard y ~1.02 m in high line);
        # aiming at standing torso (1.06 m) gives level/slightly-upward pitch (+0.04..+0.14)
        # so we hit Torso cleanly instead of Leg (p < -0.08) or Mask (p > +0.20)!
        my_hip = 0.56 if my_fw in (4, 5) else 0.84
        gy = my_hip + 0.44 + _LINE_Y[line]
        # Include +0.08 m sword_shoulder lateral offset so Sixte (S6) & Octave (O8) aim dead-center torso!
        gz = _LINE_Z[line] + 0.08

        # Opponent torso center: ~1.06 m en-garde, ~0.76 m in lunge
        opp_ty = 0.76 if opp_fw in (4, 5) else 1.06
        opp_tz = 0.0

        pitch_rad = math.atan2(opp_ty - gy, dx)
        yaw_rad = math.atan2(opp_tz - gz, dx)

        if line in (_Q4, _S6):
            p_norm = _clamp(pitch_rad / _WRIST_SCALE, -0.30, 0.12)
        else:
            p_norm = _clamp(pitch_rad / _WRIST_SCALE, -0.14, 0.16)
        y_norm = _clamp(yaw_rad / _WRIST_SCALE, -0.32, 0.26)
        return p_norm, y_norm

    @staticmethod
    def _blade_intercept_aim(
        opp_q3_x: float,
        opp_q3_y: float,
        opp_q3_z_rel: float,
        sweep_bias: float,
        high_line: bool = True,
    ) -> tuple[float, float]:
        """Closed-loop forte-on-foible interception through obs[36:39] with compact yaw bounds.
        In high-line parries (Q4/S6), clamp pitch floor to -0.22 so we never dip under flat lunges!
        """
        dx = max(0.32, opp_q3_x)
        pitch_rad = math.atan2(opp_q3_y, dx)
        yaw_rad = math.atan2(opp_q3_z_rel + sweep_bias, dx)
        p_lo = -0.22 if high_line else -0.34
        p_norm = _clamp(pitch_rad / _WRIST_SCALE, p_lo, 0.22)
        y_norm = _clamp(yaw_rad / _WRIST_SCALE, -0.34, 0.34)
        return p_norm, y_norm

    def act(self, obs: np.ndarray) -> np.ndarray:
        dist = float(obs[0]) * 7.0
        closing = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent blade points relative to my guard
        opp_q3_x = float(obs[36])
        opp_q3_y = float(obs[37])
        opp_q3_z_rel = float(obs[38])
        opp_tip_z_rel = float(obs[41])

        # Centerline ego frame for opponent blade (zero Q4<->S6 oscillation!)
        my_gz = _LINE_Z[my_line]
        opp_q3_z_ego = opp_q3_z_rel + my_gz
        opp_tip_z_ego = opp_tip_z_rel + my_gz

        row = float(obs[43])
        score_diff = float(obs[46]) * 15.0
        phase = int(round(float(obs[47]) * 4.0))

        # Non-live phases: reset cleanly & pre-align blade (zero 10-segment whip!)
        if phase != 0:
            if self._prev_phase == 0:
                self._on_new_exchange(score_diff)
            self._prev_phase = phase
            p, y = self._torso_aim(self._feint_line, dist, my_fw, opp_fw, my_arm)
            arm_init = _ARM_EXT if self._opening_mode in (0, 1) else _ARM_NEUT
            return np.array([_FW_IDLE, arm_init, self._feint_line, p, y], dtype=np.float32)

        self._prev_phase = 0
        self._ex_tick += 1
        if self._adv_mem > 0:
            self._adv_mem -= 1
        if self._ret_mem > 0:
            self._ret_mem -= 1
        if my_fw in (1, 2):
            if my_vx > 0.15:
                self._adv_mem = max(self._adv_mem, _REV_MEM)
            elif my_vx < -0.15:
                self._ret_mem = max(self._ret_mem, _REV_MEM)

        opp_vx_toward = closing - my_vx
        opp_tip_vz = (opp_tip_z_ego - self._prev_opp_tip_z_ego) * 60.0
        self._prev_opp_tip_z_ego = opp_tip_z_ego

        if self._ex_tick <= 18 and (opp_vx_toward > 0.65 or (row < -0.5 and dist < 3.4)):
            self._opp_rushed_in_ex = True

        # Detect Right-of-Way transitions!
        if self._prev_row < -0.5 and row > 0.5:
            # Clean Parry-Riposte or Beat-Attack takeover -> launch immediate direct high-line torso riposte!
            self._riposte_timer = 32
            # Riposte directly in our winning high-line (zero arm-swing delay, strict downward torso pitch!)
            self._riposte_line = my_line if my_line in (_Q4, _S6) else _Q4
            self._parry_lock_t = 0
            self._counter_parry_t = 0
        elif self._prev_row > 0.5 and row < -0.5:
            # Opponent parried us -> instant Counter-Parry!
            self._my_attack_parried_in_ex = True
            self._riposte_timer = 0
            self._disengage_timer = 0
            self._counter_parry_t = 12
            self._parry_line = _S6 if my_line in (_Q4, _S7) else _Q4
            self._parry_lock_t = 7
        self._prev_row = row

        if row == 0.0:
            self._neutral_ticks += 1
            self._row_held_ticks = 0
            self._pil_established = False
        elif row > 0.5:
            self._neutral_ticks = 0
            self._row_held_ticks += 1
            if self._opening_mode == 0 and self._ex_tick >= 16 and my_fw == 0 and self._riposte_timer == 0:
                self._pil_established = True
        else:
            self._neutral_ticks = 0
            self._row_held_ticks = 0
            self._pil_established = False

        # =====================================================================
        # PRIORITY 1: Close-Quarters Infighting (< 1.44 m) -> ARM_RETRACT Torso
        # =====================================================================
        if dist < 1.44:
            line = _S6 if opp_q3_z_ego < 0.0 else _Q4
            p, y = self._torso_aim(line, dist, my_fw, opp_fw, 0.20)
            fw = self._safe_fw(_FW_IDLE, my_pos, my_fw, my_cd)
            return np.array([fw, _ARM_RET, line, p, y], dtype=np.float32)

        # =====================================================================
        # PRIORITY 2: Immediate Direct Torso Riposte / Counter-Riposte
        # =====================================================================
        if self._riposte_timer > 0 and row > 0.5:
            self._riposte_timer -= 1
            rip_line = self._riposte_line
            p, y = self._torso_aim(rip_line, dist, my_fw, opp_fw, my_arm)
            want_fw = self._strike_fw(dist)
            fw = self._safe_fw(want_fw, my_pos, my_fw, my_cd)
            return np.array([fw, _ARM_EXT, rip_line, p, y], dtype=np.float32)

        # =====================================================================
        # PRIORITY 3: Opponent Owns RoW (-1.0) -> Forte Parry OR Anti-PIL Beat
        # =====================================================================
        if row < -0.5:
            # 3A. Detect static Point-in-Line held by opponent -> step into 2.20 m & forte Beat!
            opp_holding_pil = (opp_fw == 0 and opp_arm >= 0.80 and opp_vx_toward < 0.25)

            if self._parry_lock_t > 0:
                self._parry_lock_t -= 1
            elif dist > 2.48 and not opp_holding_pil:
                # Invitation posture outside parry range: hold OPPOSITE line so we SNAP across
                # opponent's blade with maximum linear arm_drive at <= 2.48 m!
                self._parry_line = _S6 if opp_q3_z_ego <= 0.02 else _Q4
            else:
                if opp_line in (_S7, _O8) or opp_q3_y < -0.18:
                    new_line = _S7 if opp_q3_z_ego <= 0.02 else _O8
                elif opp_q3_z_ego <= 0.02:
                    new_line = _Q4
                else:
                    new_line = _S6
                # If already stationary in target line inside parry measure without flipping RoW,
                # execute a crisp counter-line sweep to re-energize linear arm_drive!
                if new_line == my_line and dist < 2.38:
                    if my_line in (_S7, _O8):
                        new_line = _O8 if my_line == _S7 else _S7
                    else:
                        new_line = _S6 if my_line == _Q4 else _Q4
                self._parry_line = new_line
                self._parry_lock_t = 6

            sweep_bias = -0.10 if self._parry_line in (_Q4, _S7) else +0.10
            high_parry = self._parry_line in (_Q4, _S6)
            if dist < 2.85:
                p, y = self._blade_intercept_aim(
                    opp_q3_x, opp_q3_y, opp_q3_z_rel, sweep_bias, high_line=high_parry
                )
            else:
                p, y = self._torso_aim(self._parry_line, dist, my_fw, opp_fw, my_arm)

            if opp_holding_pil:
                # Close to forte beat distance (~2.15 m) so our forte beats their PIL foible!
                want_fw = _FW_ADV if dist > 2.18 else _FW_IDLE
            elif opp_fw == 4 and dist < 2.42 and my_pos > _OOB_NO_RET:
                want_fw = _FW_RET
            elif dist < 2.05 and opp_vx_toward > 0.35 and my_pos > _OOB_NO_RET:
                # Pull-short against relentless marchers to stretch their lunge & expose their foible!
                want_fw = _FW_RET
            elif dist < 1.82 and opp_vx_toward > 0.15 and my_pos > _OOB_NO_RET:
                want_fw = _FW_RET
            else:
                want_fw = _FW_IDLE

            # Keep parry forte extended early (< 3.15 m) so long lunges never catch arm=0.44!
            arm = _ARM_EXT if dist < 3.15 else _ARM_NEUT
            fw = self._safe_fw(want_fw, my_pos, my_fw, my_cd)
            return np.array([fw, arm, self._parry_line, p, y], dtype=np.float32)

        # =====================================================================
        # PRIORITY 4: We Own RoW (+1.0) -> PIL / Derobe OR Broken-Tempo March
        # =====================================================================
        if row > 0.5:
            # 4A. Active Compound Disengage / Derobement finish
            if self._disengage_timer > 0:
                self._disengage_timer -= 1
                line = self._disengage_line
                p, y = self._torso_aim(line, dist, my_fw, opp_fw, my_arm)
                want_fw = self._strike_fw(dist)
                fw = self._safe_fw(want_fw, my_pos, my_fw, my_cd)
                return np.array([fw, _ARM_EXT, line, p, y], dtype=np.float32)

            # 4B. Established Point-in-Line (FIE t.84) with Second-Intention Derobement
            if self._pil_established:
                if (
                    dist < 2.38
                    and opp_arm > 0.60
                    and abs(opp_q3_z_rel) < 0.14
                    and opp_q3_x < 0.85
                    and abs(opp_tip_vz) > 0.40
                ):
                    self._disengage_line = _O8 if opp_q3_z_ego <= 0.0 else _S7
                    self._disengage_timer = 16
                    self._pil_established = False
                    p, y = self._torso_aim(self._disengage_line, dist, my_fw, opp_fw, my_arm)
                    fw = self._safe_fw(self._strike_fw(dist), my_pos, my_fw, my_cd)
                    return np.array([fw, _ARM_EXT, self._disengage_line, p, y], dtype=np.float32)

                p, y = self._torso_aim(_Q4, dist, my_fw, opp_fw, my_arm)
                if dist <= 2.12:
                    self._pil_established = False
                    fw = self._safe_fw(self._strike_fw(dist), my_pos, my_fw, my_cd)
                    return np.array([fw, _ARM_EXT, _Q4, p, y], dtype=np.float32)
                if opp_vx_toward > 0.15 and self._row_held_ticks < 80:
                    p = _clamp(p, -0.32, 0.32)
                    y = _clamp(y, -0.22, 0.22)
                    return np.array([_FW_IDLE, _ARM_EXT, _Q4, p, y], dtype=np.float32)
                self._pil_established = False

            # 4C. Broken-Tempo March & Compound Feint-Disengage (Seed 1)
            # Against an extended high-line defender inside 2.48 m, drop cleanly into Septime/Octave
            # (34 cm BELOW their extended arm!) so we NEVER poke their arm for a white light,
            # then explode into a crisp torso lunge at <= 2.16 m!
            opp_high_ext = opp_line in (_Q4, _S6) and opp_arm > 0.52
            if dist < 2.48 and opp_high_ext:
                low_line = _O8 if opp_q3_z_ego <= 0.02 else _S7
                lunge_d = 2.20 if opp_vx_toward <= 0.10 else 2.16
                if dist <= lunge_d:
                    self._disengage_line = low_line
                    self._disengage_timer = 16
                p, y = self._torso_aim(low_line, dist, my_fw, opp_fw, my_arm)
                if dist > lunge_d:
                    # Keep point cleanly under opponent's extended arm while closing into lunge range
                    p = _clamp(p - 0.12, -0.32, 0.12)
                want_fw = self._strike_fw(dist) if dist <= lunge_d else (_FW_ADV if (self._ex_tick % 13) < 9 else _FW_IDLE)
                if dist <= lunge_d and dist > 1.74:
                    want_fw = _FW_LUNGE
                fw = self._safe_fw(want_fw, my_pos, my_fw, my_cd)
                return np.array([fw, _ARM_EXT, low_line, p, y], dtype=np.float32)

            # Direct ambush lunge vs passive ARM_NEUTRAL defenders (e.g., AltairBot) at clean torso lunge range!
            if opp_arm < 0.55 and dist <= 2.14:
                line = _S6 if opp_q3_z_ego < -0.02 else _Q4
                p, y = self._torso_aim(line, dist, my_fw, opp_fw, my_arm)
                want_fw = _FW_LUNGE if dist > 1.74 else _FW_IDLE
                fw = self._safe_fw(want_fw, my_pos, my_fw, my_cd)
                return np.array([fw, _ARM_EXT, line, p, y], dtype=np.float32)

            if dist <= 2.12:
                line = _S6 if opp_q3_z_ego < -0.02 else _Q4
                p, y = self._torso_aim(line, dist, my_fw, opp_fw, my_arm)
                fw = self._safe_fw(self._strike_fw(dist), my_pos, my_fw, my_cd)
                return np.array([fw, _ARM_EXT, line, p, y], dtype=np.float32)

            # Broken-tempo march cadence: 9 ticks ADV, 4 ticks micro-hesitation (< 0.22 s!);
            # if opponent is actively retreating (e.g. VegaBot), press continuously to close measure!
            cycle = self._ex_tick % 13
            want_fw = _FW_ADV if (cycle < 9 or opp_vx_toward < -0.25) else _FW_IDLE
            p, y = self._torso_aim(self._feint_line, dist, my_fw, opp_fw, my_arm)
            fw = self._safe_fw(want_fw, my_pos, my_fw, my_cd)
            return np.array([fw, _ARM_EXT, self._feint_line, p, y], dtype=np.float32)

        # =====================================================================
        # PRIORITY 5: Neutral / Simultaneous RoW (0.0)
        # =====================================================================
        # 5A. Simultaneous / Close-Range Neutral -> Closed-Loop Forte Beat-Attack!
        if dist < 2.55 and (closing > 0.7 or opp_arm > 0.55):
            if self._beat_timer <= 0:
                self._beat_line = _Q4 if opp_q3_z_ego <= 0.02 else _S6
                self._beat_timer = 7
            else:
                self._beat_timer -= 1
            sweep_bias = -0.10 if self._beat_line == _Q4 else +0.10
            p, y = self._blade_intercept_aim(opp_q3_x, opp_q3_y, opp_q3_z_rel, sweep_bias)
            want_fw = _FW_ADV if dist > 1.98 else _FW_IDLE
            fw = self._safe_fw(want_fw, my_pos, my_fw, my_cd)
            return np.array([fw, _ARM_EXT, self._beat_line, p, y], dtype=np.float32)

        # 5B. Opening Mode 0: Establish Point-in-Line (first 20 ticks)
        if self._opening_mode == 0 and self._ex_tick <= 20:
            p, y = self._torso_aim(_Q4, dist, my_fw, opp_fw, my_arm)
            p = _clamp(p, -0.32, 0.32)
            y = _clamp(y, -0.22, 0.22)
            return np.array([_FW_IDLE, _ARM_EXT, _Q4, p, y], dtype=np.float32)

        # 5C. Opening Mode 2: Patient Parry-Riposte Trap (invite early rusher, extend arm inside 2.55 m!)
        if self._opening_mode == 2 and self._neutral_ticks < 20 and opp_vx_toward > 0.10:
            want_fw = _FW_RET if (dist < 2.30 and my_pos > _OOB_NO_RET) else _FW_IDLE
            fw = self._safe_fw(want_fw, my_pos, my_fw, my_cd)
            p, y = self._torso_aim(_Q4, dist, my_fw, opp_fw, my_arm)
            arm_trap = _ARM_EXT if dist < 2.55 else _ARM_NEUT
            return np.array([fw, arm_trap, _Q4, p, y], dtype=np.float32)

        # 5D. Claim Attack cleanly via Broken-Tempo March (stagger 2 ticks off line)
        want_fw = _FW_ADV if (self._ex_tick > 2 and dist > 2.12) else (self._strike_fw(dist) if dist <= 2.12 else _FW_IDLE)
        p, y = self._torso_aim(self._feint_line, dist, my_fw, opp_fw, my_arm)
        fw = self._safe_fw(want_fw, my_pos, my_fw, my_cd)
        return np.array([fw, _ARM_EXT, self._feint_line, p, y], dtype=np.float32)
