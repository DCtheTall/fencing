"""AlphaBot — Coach Alpha's Olympic Épée Heuristic Bot (v7 — Championship Final Edition).

Philosophy:
  1. Zero-Plant Footwork Discipline: Tracks advance reversal window (`0.22s`) and refuses
     unnecessary immediate retreats inside `2.65m`, completely denying Planting-punisher lunges.
  2. Off-Line Sixte/Octave Disengage Attacks: Against Quarte-dominant fencers, launches crisp
     1-tick arm-first Sixte & Octave disengage lunges/flèches from `2.02–2.18m` before their
     counter-window triggers.
  3. Arm-Protection Discipline & Noise-Clamped Forearm Sniping: Keeps arm Neutral outside
     `2.18m` when opponent is Neutral, clamps reconstructed opponent guard coordinates against
     blade-clash bend noise, and punishes early extensions with retreating forearm snipes.
  4. Full 4-Line Stop-Hit Defense + FIE 15-Touch & Priority-Minute End-Game Management.

Pure Python heuristic (no ML/RL/trained weights). Deterministic given `reset(seed)`.
"""

from __future__ import annotations

import math
import numpy as np
from bots.base import BaseFencerBot

# Footwork action codes
FW_IDLE = 0
FW_ADVANCE = 1
FW_RETREAT = 2
FW_LUNGE = 3
FW_RECOVER = 4
FW_FLECHE = 5

# Arm action codes
ARM_NEUTRAL = 0
ARM_EXTEND = 1
ARM_RETRACT = 2

# Guard line codes
LINE_QUARTE = 0   # High inside (y=+0.02, z=-0.15, low_pitch=+0.04)
LINE_SIXTE = 1    # High outside (y=+0.02, z=+0.16, low_pitch=+0.04)
LINE_SEPTIME = 2  # Low inside (y=-0.34, z=-0.16, low_pitch=-0.14)
LINE_OCTAVE = 3   # Low outside (y=-0.34, z=+0.18, low_pitch=-0.14)

# Observed FootworkState codes (from fencer.rs)
STATE_EN_GARDE = 0
STATE_STEP_REACH = 1
STATE_STEP_CLOSE = 2
STATE_PLANTING = 3
STATE_LUNGE_DRIVE = 4
STATE_LUNGE_HOLD = 5
STATE_RECOVERING = 6
STATE_FLECHE = 7

# Exact line offsets from fencer.rs: (line_y, line_lat, low_line_pitch)
_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),   # Quarte
    (0.02, 0.16, 0.04),    # Sixte
    (-0.34, -0.16, -0.14), # Septime
    (-0.34, 0.18, -0.14),  # Octave
)
_MAX_WRIST_RAD = 0.85


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class AlphaBot(BaseFencerBot):
    """Coach Alpha's pure-heuristic Olympic Épée fencer."""

    name: str = "AlphaBot"

    def __init__(self) -> None:
        self._rng = np.random.default_rng(0)
        self._seed = 0
        self._tick = 0
        self._attack_timer = 0
        self._attack_line = LINE_SIXTE
        self._snipe_timer = 0
        self._snipe_cd = 0
        self._lunge_ticks = 0
        self._opp_lunge_ticks = 0
        self._in_fight_retract = 0
        self._last_phase = 0
        self._rhythm_period = 32
        self._rhythm_offset = 0
        self._preferred_line = LINE_SIXTE
        self._ticks_since_touch = 0
        # Zero-plant reversal memory tracker (matches fencer.rs REVERSAL_MEMORY_SECS=0.22s ~ 14 ticks)
        self._adv_mem = 0
        self._ret_mem = 0
        # In-bout adaptive opponent profiling
        self._opp_prev_fw = STATE_EN_GARDE
        self._opp_attack_count = 0
        self._opp_quarte_ticks = 0
        self._active_ticks = 0
        self._attack_seq = 0

    def reset(self, seed: int = 0, weapon: str = "epee") -> None:
        self._seed = int(seed)
        self._rng = np.random.default_rng(self._seed ^ 0xA1FA_2026)
        self._tick = 0
        self._attack_timer = 0
        self._attack_line = LINE_SIXTE
        self._snipe_timer = 0
        self._snipe_cd = 0
        self._lunge_ticks = 0
        self._opp_lunge_ticks = 0
        self._in_fight_retract = 0
        self._last_phase = 0
        self._ticks_since_touch = 0
        self._adv_mem = 0
        self._ret_mem = 0
        self._opp_prev_fw = STATE_EN_GARDE
        self._opp_attack_count = 0
        self._opp_quarte_ticks = 0
        self._active_ticks = 0
        self._attack_seq = 0
        self._next_rhythm()

    def _next_rhythm(self) -> None:
        """Deterministic tempo & guard variation after each touch/halt."""
        self._rhythm_period = int(self._rng.integers(24, 38))
        self._rhythm_offset = int(self._rng.integers(0, self._rhythm_period))
        self._preferred_line = LINE_SIXTE if int(self._rng.integers(0, 3)) < 2 else LINE_QUARTE
        self._attack_timer = 0
        self._snipe_timer = 0
        self._snipe_cd = 0
        self._lunge_ticks = 0
        self._opp_lunge_ticks = 0
        self._in_fight_retract = 0
        self._ticks_since_touch = 0
        self._adv_mem = 0
        self._ret_mem = 0

    def _estimate_my_guard(
        self, my_fw: int, my_arm: float, my_line: int, lunge_ticks: int
    ) -> tuple[float, float, float]:
        """Estimate (x_from_my_root, y, z) of our sword wrist/guard in ego frame."""
        if my_fw == STATE_LUNGE_DRIVE:
            p = _clamp(lunge_ticks / 16.8, 0.0, 1.0)
            depth = 1.0 - (1.0 - p) ** 3
            ds = _smoothstep(depth)
            hip_y = 0.84 + (0.46 - 0.84) * ds
            lean = 0.08 + (0.36 - 0.08) * ds
            lean_x = 0.50 * math.sin(lean)
        elif my_fw == STATE_LUNGE_HOLD:
            hip_y = 0.52
            lean_x = 0.17
        elif my_fw == STATE_FLECHE:
            hip_y = 0.78
            lean_x = 0.19
        else:
            hip_y = 0.84
            lean_x = 0.04
        chest_y = hip_y + 0.49
        ly, llat, _ = _LINE_OFFSETS[my_line]
        reach = 0.06 + (0.585 - 0.06) * my_arm
        gx = lean_x + 0.17 + reach
        gy = chest_y + ly
        gz = 0.104 + llat
        return gx, gy, gz

    def _aim_at_point(
        self,
        dx: float,
        dy: float,
        dz: float,
        line: int,
        my_pitch: float,
        my_yaw: float,
        max_step: float = 0.52,
    ) -> tuple[float, float]:
        """Compute exact normalized (wrist_pitch, wrist_yaw) in [-1, 1] with reach-preserving pitch clamp."""
        dx_safe = max(0.25, dx)
        horiz = math.hypot(dx_safe, dz)
        req_pitch = _clamp(math.atan2(dy, horiz), -0.30, 0.34)
        req_yaw = _clamp(math.atan2(dz, dx_safe), -0.45, 0.45)

        low_pitch = _LINE_OFFSETS[line][2]
        cmd_pitch = _clamp((req_pitch - low_pitch) / _MAX_WRIST_RAD, -0.78, 0.78)
        cmd_yaw = _clamp(req_yaw / _MAX_WRIST_RAD, -0.78, 0.78)

        cur_p_cmd = _clamp((my_pitch - low_pitch) / _MAX_WRIST_RAD, -1.0, 1.0)
        cur_y_cmd = _clamp(my_yaw / _MAX_WRIST_RAD, -1.0, 1.0)
        dp = _clamp(cmd_pitch - cur_p_cmd, -max_step, max_step)
        dy_c = _clamp(cmd_yaw - cur_y_cmd, -max_step, max_step)
        return _clamp(cur_p_cmd + dp, -0.78, 0.78), _clamp(cur_y_cmd + dy_c, -0.78, 0.78)

    def _choose_open_attack_line(self, opp_blade_z: float, opp_line: int) -> int:
        """Pick an off-line attack lane that bypasses opponent's guard cleanly."""
        self._attack_seq += 1
        if opp_line == LINE_QUARTE or opp_blade_z < 0.08:
            # Against Quarte-dominant opponents (e.g. GammaBot/DeltaBot), alternate Sixte (70%) and Octave (30%)!
            return LINE_OCTAVE if (self._attack_seq % 3 == 0) else LINE_SIXTE
        return LINE_QUARTE

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1

        dist = float(obs[0]) * 7.0
        closing_vel = float(obs[1]) * 5.0
        my_x = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        opp_vx_toward = closing_vel - my_vx

        my_com = float(obs[4])
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_com = float(obs[9])
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        my_pitch = float(obs[14])
        my_yaw = float(obs[15])

        # Opponent blade nodes relative to our current guard (ego frame)
        opp_n1_x, opp_n1_y, opp_n1_z = float(obs[30]), float(obs[31]), float(obs[32])
        opp_n2_x, opp_n2_y, opp_n2_z = float(obs[33]), float(obs[34]), float(obs[35])
        opp_tip_y, opp_tip_z = float(obs[40]), float(obs[41])

        opp_gx_rel = 2.0 * opp_n1_x - opp_n2_x
        opp_gy_rel = 2.0 * opp_n1_y - opp_n2_y
        opp_gz_rel = 2.0 * opp_n1_z - opp_n2_z

        corps_norm = float(obs[44])
        clock_norm = float(obs[45])
        score_diff = int(round(float(obs[46]) * 15.0))
        phase = int(round(float(obs[47]) * 4.0))

        if phase != self._last_phase:
            if phase in (2, 3):
                self._next_rhythm()
            self._last_phase = phase

        if phase >= 2:
            self._opp_prev_fw = opp_fw
            return np.array(
                [FW_IDLE, ARM_NEUTRAL, self._preferred_line, 0.0, -0.22 if self._preferred_line == LINE_SIXTE else 0.05],
                dtype=np.float32,
            )

        self._ticks_since_touch += 1
        self._active_ticks += 1
        if self._snipe_cd > 0:
            self._snipe_cd -= 1
        if opp_line == LINE_QUARTE:
            self._opp_quarte_ticks += 1
        if opp_fw in (STATE_LUNGE_DRIVE, STATE_FLECHE) and self._opp_prev_fw not in (STATE_LUNGE_DRIVE, STATE_FLECHE):
            self._opp_attack_count += 1
        self._opp_prev_fw = opp_fw

        # Track our own step reversal memory so we NEVER trigger STATE_PLANTING (fw=3) in lunge range!
        if my_vx > 0.25 or my_fw in (STATE_STEP_REACH, STATE_STEP_CLOSE) and my_vx >= 0.05:
            self._adv_mem = 15
        elif self._adv_mem > 0:
            self._adv_mem -= 1

        if my_vx < -0.25:
            self._ret_mem = 15
        elif self._ret_mem > 0:
            self._ret_mem -= 1

        if my_fw != STATE_LUNGE_DRIVE:
            self._lunge_ticks = 0

        if opp_fw == STATE_LUNGE_DRIVE:
            self._opp_lunge_ticks += 1
        elif opp_fw != STATE_LUNGE_HOLD:
            self._opp_lunge_ticks = 0

        gx, gy, gz = self._estimate_my_guard(my_fw, my_arm, my_line, self._lunge_ticks)

        opp_blade_z = gz + 0.5 * (opp_n2_z + opp_tip_z)
        opp_blade_y = gy + 0.5 * (opp_n2_y + opp_tip_y)
        opp_blade_low = (opp_blade_y < 1.08) or (opp_line in (LINE_SEPTIME, LINE_OCTAVE))

        if opp_blade_z < 0.08:
            oppose_line = LINE_SEPTIME if opp_blade_low else LINE_QUARTE
            open_line = LINE_SIXTE
        else:
            oppose_line = LINE_OCTAVE if opp_blade_low else LINE_SIXTE
            open_line = LINE_QUARTE

        # Score & clock end-game modulation (15-touch DE & Priority Minute aware)
        if score_diff >= 3:
            dist_bias = 0.09
            aggression = 0.85
        elif score_diff >= 1:
            dist_bias = 0.04
            aggression = 0.94
        elif score_diff <= -3:
            dist_bias = -0.09
            aggression = 1.30
        elif score_diff <= -1:
            dist_bias = -0.04
            aggression = 1.15
        else:
            dist_bias = 0.0
            aggression = 1.02

        if score_diff >= 1 and clock_norm < 0.20:
            dist_bias += 0.10
            aggression *= 0.72
        elif score_diff <= -1 and clock_norm < 0.35:
            dist_bias -= 0.10
            aggression = max(aggression, 1.35)

        # In-bout opponent adaptation
        opp_attack_rate = self._opp_attack_count / max(1.0, self._active_ticks / 180.0)
        if self._active_ticks > 120 and opp_attack_rate > 1.8:
            dist_bias += 0.03
        elif self._ticks_since_touch > 130 and abs(opp_vx_toward) < 0.25:
            dist_bias -= 0.14
            aggression = max(aggression, 1.35)

        near_rear_edge = my_x < -4.8
        very_near_rear = my_x < -5.8
        # Safe to retreat without triggering STATE_PLANTING?
        can_retreat_clean = (self._adv_mem == 0) and (not near_rear_edge)
        can_advance_clean = self._ret_mem == 0

        opp_lunging = opp_fw == STATE_LUNGE_DRIVE
        opp_lunge_hold = opp_fw == STATE_LUNGE_HOLD
        opp_fleching = opp_fw == STATE_FLECHE
        opp_recovering = opp_fw == STATE_RECOVERING
        opp_extended = opp_arm > 0.62
        opp_attacking = opp_lunging or opp_fleching or (opp_vx_toward > 1.30 and opp_arm > 0.50)

        fw = FW_IDLE
        arm = ARM_NEUTRAL
        line = self._preferred_line
        aim_target = "torso"

        # ------------------------------------------------------------------
        # 1. ACTIVE LUNGE / FLECHE / RECOVERY EXECUTION
        # ------------------------------------------------------------------
        if my_fw == STATE_LUNGE_DRIVE:
            self._lunge_ticks += 1
            fw = FW_LUNGE if (self._lunge_ticks < 16 and dist > 1.48) else FW_IDLE
            arm = ARM_EXTEND
            line = self._attack_line
            aim_target = "torso"

        elif my_fw == STATE_LUNGE_HOLD:
            self._lunge_ticks = 0
            fw = FW_RECOVER
            arm = ARM_EXTEND if (dist < 2.05) else ARM_NEUTRAL
            line = oppose_line
            aim_target = "torso"

        elif my_fw == STATE_FLECHE:
            fw = FW_IDLE
            arm = ARM_EXTEND
            line = self._attack_line
            aim_target = "torso"

        elif my_fw == STATE_RECOVERING:
            fw = FW_RETREAT if (dist < 1.85 and not very_near_rear) else FW_IDLE
            arm = ARM_EXTEND if (dist < 2.30) else ARM_NEUTRAL
            line = oppose_line
            aim_target = "torso"

        # ------------------------------------------------------------------
        # 2. CLOSE-QUARTERS / INFIGHTING (dist < 1.35m)
        # ------------------------------------------------------------------
        elif dist < 1.35:
            if corps_norm > 0.30 or dist < 0.92:
                fw = FW_RETREAT if not very_near_rear else FW_IDLE
                arm = ARM_RETRACT
                line = oppose_line
                self._in_fight_retract = 6
            elif self._in_fight_retract > 0:
                self._in_fight_retract -= 1
                fw = FW_RETREAT if not very_near_rear else FW_IDLE
                arm = ARM_RETRACT
                line = oppose_line
            elif my_arm < 0.48:
                fw = FW_RETREAT if (opp_attacking and not very_near_rear) else FW_IDLE
                arm = ARM_EXTEND
                line = oppose_line if opp_attacking else open_line
                aim_target = "torso"
            else:
                fw = FW_RETREAT if not very_near_rear else FW_IDLE
                arm = ARM_RETRACT
                line = oppose_line
                self._in_fight_retract = 5

        # ------------------------------------------------------------------
        # 3. POINT-IN-LINE STOP-HIT + RETREAT INTO OPPONENT'S LUNGE / FLECHE
        # ------------------------------------------------------------------
        elif (opp_attacking and dist < 2.75) or (opp_fleching and dist < 3.25):
            self._attack_timer = 0
            self._snipe_timer = 0
            arm = ARM_EXTEND
            line = oppose_line

            if not near_rear_edge and dist < 2.50:
                # ALWAYS retreat + horizontal stop-hit into opponent lunges/flèches (zero doubles!)
                fw = FW_RETREAT
                aim_target = "arm" if (dist > 1.94 and opp_extended and not opp_fleching) else "torso"
            elif near_rear_edge and my_cd <= 0.0 and dist < 2.15:
                fw = FW_LUNGE
                self._attack_line = line
                self._lunge_ticks = 0
                aim_target = "torso"
            else:
                fw = FW_IDLE
                aim_target = "torso"

        # ------------------------------------------------------------------
        # 4. INSTANT RIPOSTE / PUNISH (Only when opponent's point is NOT blocking us!)
        # ------------------------------------------------------------------
        elif (
            my_cd <= 0.0
            and my_com < 0.52
            and not opp_extended
            and (
                (opp_recovering and 1.35 < dist < 2.38)
                or (opp_com > 0.65 and 1.35 < dist < 2.25)
                or (opp_lunge_hold and 1.35 < dist < 2.25)
            )
        ):
            self._attack_line = self._choose_open_attack_line(opp_blade_z, opp_line)
            line = self._attack_line
            arm = ARM_EXTEND
            aim_target = "torso"
            if dist > 2.04 and opp_recovering:
                fw = FW_FLECHE
            else:
                fw = FW_LUNGE
                self._lunge_ticks = 0

        # ------------------------------------------------------------------
        # 5. OPPONENT IN LUNGE HOLD / RECOVERING WITH EXTENDED ARM -> SAFE SNIPE!
        # ------------------------------------------------------------------
        elif (opp_lunge_hold or opp_recovering) and opp_extended and dist < 2.30:
            arm = ARM_EXTEND
            line = oppose_line
            fw = FW_RETREAT if (dist < 2.00 and can_retreat_clean) else FW_IDLE
            aim_target = "arm" if dist > 1.88 else "torso"

        # ------------------------------------------------------------------
        # 6. ACTIVE RETREATING FOREARM SNIPE (Punishes premature arm extensions!)
        # ------------------------------------------------------------------
        elif self._snipe_timer > 0:
            self._snipe_timer -= 1
            arm = ARM_EXTEND
            line = oppose_line
            fw = FW_RETREAT if (can_retreat_clean and dist < 2.38) else FW_IDLE
            aim_target = "arm" if opp_extended else "torso"

        # ------------------------------------------------------------------
        # 7. CRISP 1-TICK OFF-LINE DISENGAGE ATTACK (Sixte / Octave Lunge or Fleche)
        # ------------------------------------------------------------------
        elif self._attack_timer > 0:
            if opp_attacking or (opp_extended and dist < 1.98):
                self._attack_timer = 0
                arm = ARM_EXTEND
                line = oppose_line
                fw = FW_RETREAT if can_retreat_clean else FW_IDLE
                aim_target = "arm" if opp_extended else "torso"
            else:
                self._attack_timer -= 1
                line = self._attack_line
                arm = ARM_EXTEND
                aim_target = "torso"
                if self._attack_timer == 0 and my_cd <= 0.0 and 1.35 < dist < 2.38:
                    if dist > 2.12:
                        fw = FW_FLECHE
                    else:
                        fw = FW_LUNGE
                        self._lunge_ticks = 0
                else:
                    fw = FW_IDLE

        # ------------------------------------------------------------------
        # 8. CRITICAL DISTANCE, ZERO-PLANT & ARM-PROTECTION CONTROL
        # ------------------------------------------------------------------
        else:
            cycle = (self._tick + self._rhythm_offset) % self._rhythm_period
            chasing_clock = score_diff < 0 and clock_norm < 0.35

            if opp_extended:
                # Punish early arm extensions at [2.04..2.48m] with a retreating forearm snipe!
                if (
                    2.04 < dist < 2.48
                    and my_arm < 0.65
                    and self._snipe_cd == 0
                    and my_com < 0.50
                ):
                    self._snipe_timer = 7
                    self._snipe_cd = 18
                    arm = ARM_EXTEND
                    line = oppose_line
                    fw = FW_RETREAT if can_retreat_clean else FW_IDLE
                    aim_target = "arm"
                else:
                    ideal_min = 2.04 + dist_bias
                    ideal_max = 2.34 + dist_bias
                    arm = ARM_EXTEND if dist < 2.36 else ARM_NEUTRAL
                    line = oppose_line
                    aim_target = "arm" if (1.88 < dist < 2.40) else "torso"

                    if dist > ideal_max + 0.25:
                        fw = FW_ADVANCE if (can_advance_clean and (chasing_clock or cycle < int(self._rhythm_period * 0.65))) else FW_IDLE
                    elif dist > ideal_max:
                        fw = FW_ADVANCE if (can_advance_clean and (chasing_clock or (cycle % 14 < 4 and opp_vx_toward < 0.4))) else FW_IDLE
                    elif dist < ideal_min and can_retreat_clean:
                        fw = FW_RETREAT
                    else:
                        if my_cd <= 0.0 and (self._ticks_since_touch > 145 or chasing_clock) and cycle < 5:
                            self._attack_timer = 1
                            self._attack_line = self._choose_open_attack_line(opp_blade_z, opp_line)
                            line = self._attack_line
                            arm = ARM_EXTEND
                            fw = FW_IDLE
                        elif cycle < 6 and dist < ideal_max - 0.06 and can_retreat_clean:
                            fw = FW_RETREAT
                        else:
                            fw = FW_IDLE
            else:
                # Opponent arm is NEUTRAL/RETRACTED!
                # Keep arm NEUTRAL outside 2.18m (unsnipeable!), zero-plant micro-steps,
                # and strike FIRST in Sixte/Octave from 2.02–2.18m!
                ideal_min = 1.88 + dist_bias
                ideal_max = 2.16 + dist_bias

                if dist > ideal_max + 0.44:
                    fw = FW_ADVANCE if (can_advance_clean and (chasing_clock or cycle < int(self._rhythm_period * 0.72))) else FW_IDLE
                    arm = ARM_NEUTRAL
                    line = self._preferred_line
                elif dist > 2.20:
                    # Crisp 4-tick micro-steps, arm NEUTRAL, NEVER reversing into Planting!
                    fw = FW_ADVANCE if (can_advance_clean and (chasing_clock or (cycle % 16 < 4 and opp_vx_toward < 0.35))) else FW_IDLE
                    arm = ARM_NEUTRAL
                    line = self._preferred_line
                elif dist > ideal_max:
                    # 2.16..2.20m: arm locks out as we enter lunge threat zone (still immune to >2.24m snipes!)
                    fw = FW_ADVANCE if (can_advance_clean and (chasing_clock or (cycle % 16 < 3 and opp_vx_toward < 0.25))) else FW_IDLE
                    arm = ARM_EXTEND
                    line = open_line
                elif dist < ideal_min - 0.08 and can_retreat_clean:
                    fw = FW_RETREAT
                    arm = ARM_EXTEND
                    line = oppose_line
                else:
                    # Inside [1.88 .. 2.16m]: launch crisp 2-tick arm-first Sixte/Octave Disengage Lunge!
                    attack_window = int(8 * aggression)
                    if my_cd <= 0.0 and my_com < 0.50 and cycle < attack_window:
                        self._attack_line = self._choose_open_attack_line(opp_blade_z, opp_line)
                        self._attack_timer = 2
                        arm = ARM_EXTEND
                        line = self._attack_line
                        fw = FW_IDLE
                        aim_target = "torso"
                    elif cycle < attack_window + 5 and dist > ideal_min + 0.08 and can_advance_clean and opp_vx_toward < 0.25:
                        fw = FW_ADVANCE
                        arm = ARM_EXTEND
                        line = open_line
                    else:
                        fw = FW_IDLE
                        arm = ARM_EXTEND
                        line = open_line

        # ------------------------------------------------------------------
        # 9. EXACT 3D GEOMETRIC AIMING (Noise-Clamped Forearm & Smooth Lunge)
        # ------------------------------------------------------------------
        pred_arm = max(my_arm, 0.90) if arm == ARM_EXTEND else my_arm
        gx_t, gy_t, gz_t = self._estimate_my_guard(my_fw, pred_arm, line, self._lunge_ticks)

        if aim_target == "arm" and opp_gx_rel > 0.22:
            # Clamp reconstructed opponent guard against blade-clash bend noise!
            opp_g_world_x = _clamp(gx + opp_gx_rel, gx_t + 0.25, dist - 0.15)
            opp_g_world_y = _clamp(gy + opp_gy_rel, 0.85, 1.42)
            opp_g_world_z = _clamp(gz + opp_gz_rel, -0.32, 0.32)
            dx = (opp_g_world_x + 0.14) - gx_t
            dy = (opp_g_world_y + 0.04) - gy_t
            dz = opp_g_world_z - gz_t
        else:
            if opp_lunging:
                op = _clamp(self._opp_lunge_ticks / 16.8, 0.0, 1.0)
                od = _smoothstep(1.0 - (1.0 - op) ** 3)
                opp_hip_y = 0.84 + (0.46 - 0.84) * od
                opp_lean_x = 0.04 + 0.13 * od
            elif opp_lunge_hold:
                opp_hip_y = 0.54
                opp_lean_x = 0.16
            elif opp_fleching:
                opp_hip_y = 0.78
                opp_lean_x = 0.18
            else:
                opp_hip_y = 0.84
                opp_lean_x = 0.04
            opp_torso_x = dist - opp_lean_x
            opp_torso_y = opp_hip_y + 0.42
            dx = opp_torso_x - gx_t
            dy = opp_torso_y - gy_t
            dz = 0.0 - gz_t

        wrist_pitch, wrist_yaw = self._aim_at_point(dx, dy, dz, line, my_pitch, my_yaw)

        return np.array([fw, arm, line, wrist_pitch, wrist_yaw], dtype=np.float32)
