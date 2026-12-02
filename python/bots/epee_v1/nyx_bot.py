"""NyxBot — Coach Nyx's Pure-Heuristic Olympic Épée Bot (`epee_v1`, 10-seg v1 physics).

Final Synthesis (3 Tactical Seeds -> v8):
1. Seed 1 ("Shadow Bind"): True world-frame closed-loop smooth-bind prise de fer
   (exploiting v1 exact-Jacobian arm_drive bracing & smooth steel gliding without bounce),
   strict steel-contact bend verification, and deep Sixte/Quarte opposition lunges.
2. Seed 2 ("Nightfall Counter-Time"): Second-intention pull-short forearm sniper with
   exact 3D low-rim bell-guard reconstruction, online per-action single-light gear rotation,
   strict zero-impale recovery punishing, and 0-Planting reversal memory.
3. Seed 3 ("10-Segment Whip & v1 Edge Mastery"): 10-segment high-to-low whip-snipe over
   static bell guards, low-line Septime thigh disengages vs Sixte-heavy defenders,
   close-quarters infighting retraction (<1.48 m), and v1 rear piste-boundary protection
   (-5.30 m retreat lock) + offensive edge-squeeze (+4.65 m).

Pure Python heuristic ONLY (zero ML/RL/trained weights). Deterministic given `reset()`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

_PISTE_HALF_LEN = 7.0
_MAX_WRIST = 0.85

# Footwork action codes
_FW_IDLE = 0
_FW_ADVANCE = 1
_FW_RETREAT = 2
_FW_LUNGE = 3
_FW_RECOVER = 4
_FW_FLECHE = 5

# Arm action codes
_ARM_NEUTRAL = 0
_ARM_EXTEND = 1
_ARM_RETRACT = 2

# Guard line codes
_LINE_QUARTE = 0   # High inside  (y=+0.02, z=-0.15, low_bias=+0.04)
_LINE_SIXTE = 1    # High outside (y=+0.02, z=+0.16, low_bias=+0.04)
_LINE_SEPTIME = 2  # Low inside   (y=-0.34, z=-0.16, low_bias=-0.14)
_LINE_OCTAVE = 3   # Low outside  (y=-0.34, z=+0.18, low_bias=-0.14)

# Observed FootworkState codes
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7

_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),
    (0.02, 0.16, 0.04),
    (-0.34, -0.16, -0.14),
    (-0.34, 0.18, -0.14),
)

# Tactical gears rotated by online single-light ledger
_GEAR_COUNTER = 0    # Forearm Sniper + Pull-Short Counter-Time + Opp Recovery Punish
_GEAR_BIND = 1       # Closed-Loop Smooth-Bind + Deep Opposition Lunge
_GEAR_WHIP = 2       # 10-Seg Whip-Snipe + Low-Line Septime Disengage


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class NyxBot(BaseFencerBot):
    """Coach Nyx's pure-heuristic Olympic Épée fencer (`epee_v1`)."""

    name: str = "NyxBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "epee"
        self._rng = 0x4E59_5820_2026_0005
        self._reset_bout_state()

    def _next_u32(self) -> int:
        x = self._rng
        x ^= (x >> 12) & 0xFFFF_FFFF_FFFF_FFFF
        x ^= (x << 25) & 0xFFFF_FFFF_FFFF_FFFF
        x ^= (x >> 27) & 0xFFFF_FFFF_FFFF_FFFF
        self._rng = x
        return ((x * 0x2545_F491_4F6C_DD1D) >> 32) & 0xFFFF_FFFF

    def _reset_bout_state(self) -> None:
        self._tick = 0
        self._exch_tick = 0
        self._last_phase = 0
        self._prev_score_diff = 0.0
        self._consec_doubles = 0
        self._consec_sl_losses = 0

        # Online single-light gear rotation
        self._gear = _GEAR_COUNTER
        self._gear_losses = 0
        self._atk_losses = 0
        self._recent_was_atk = False

        # Wrist slew state
        self._prev_pitch = 0.0
        self._prev_yaw = 0.0

        # Zero-planting reversal memory (15 ticks > 0.22 s)
        self._adv_mem = 0
        self._ret_mem = 0

        # Lunge / attack state
        self._my_lunge_ticks = 0
        self._target_lunge_ticks = 12
        self._attack_line = _LINE_SIXTE
        self._attack_thigh = False
        self._pre_lunge_ticks = 0
        self._pre_lunge_line = _LINE_SIXTE
        self._pre_lunge_thigh = False
        self._atk_cd = 0

        # True World-Frame Closed-Loop Smooth Bind
        self._bind_stage = 0
        self._bind_timer = 0
        self._bind_prep_line = _LINE_QUARTE
        self._bind_finish_line = _LINE_SIXTE
        self._bind_init_opp_z = 0.0
        self._bind_cd = 0

        # 10-Segment Whip-Snipe state machine
        self._whip_stage = 0
        self._whip_timer = 0
        self._whip_cd = 0

        # Phrase rhythm & opponent profiling
        self._phrase_idx = 0
        self._step_period = 22
        self._step_offset = 0
        self._opp_prev_fw = _ST_EN_GARDE
        self._opp_lunge_ema = 0.05
        self._opp_ext_ema = 0.35
        self._opp_ret_ema = 0.05
        self._opp_sixte_ema = 0.50
        self._opp_low_ema = 0.0

    def reset(self, side: int = 0, weapon: str = "epee") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._rng = (
            0x4E59_5820_2026_0005 ^ ((self._side + 1) * 0x9E37_79B9_7F4A_7C15)
        ) & 0xFFFF_FFFF_FFFF_FFFF
        self._reset_bout_state()
        self._next_phrase()

    def _next_phrase(self) -> None:
        self._phrase_idx += 1
        r = self._next_u32()
        self._step_period = 18 + (r % 11)
        self._step_offset = (r >> 8) % self._step_period

    def _aim_to_point(
        self,
        dx: float,
        dy: float,
        dz: float,
        cmd_line: int,
        pitch_lo: float = -0.18,
        pitch_hi: float = 0.14,
        yaw_lo: float = -0.52,
        yaw_hi: float = 0.52,
    ) -> tuple[float, float]:
        dx_s = max(0.25, dx)
        raw_pitch = math.atan2(dy, dx_s)
        raw_yaw = math.atan2(dz, dx_s)
        low_bias = _LINE_OFFSETS[cmd_line][2]
        p = _clamp(raw_pitch - low_bias, pitch_lo, pitch_hi)
        y = _clamp(raw_yaw, yaw_lo, yaw_hi)
        return p, y

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1

        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_vel = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * _PISTE_HALF_LEN
        my_vx = float(obs[3]) * 5.0
        opp_pos = my_pos + dist
        opp_vx = my_vx - closing_vel  # >0 moving away, <0 closing toward us

        my_com = float(obs[4])
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_com = float(obs[9])
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Own blade elastic bend (steel-on-steel contact indicator)
        my_n1_z = float(obs[20])
        my_n4_z = float(obs[29])
        my_bend_z = my_n4_z - 4.0 * my_n1_z

        # Opponent blade nodes relative to my guard
        n1_x, n1_y, n1_z = float(obs[30]), float(obs[31]), float(obs[32])
        n2_x, n2_y, n2_z = float(obs[33]), float(obs[34]), float(obs[35])
        n4_x, n4_y, n4_z = float(obs[39]), float(obs[40]), float(obs[41])

        clock_norm = float(obs[45])
        score_diff = float(obs[46]) * 15.0
        phase = int(round(float(obs[47]) * 4.0))

        # Phase transition & Online Single-Light Gear Rotation
        if phase != self._last_phase:
            if phase == 2:  # TouchScored
                delta = score_diff - self._prev_score_diff
                if abs(delta) < 0.25:
                    self._consec_doubles += 1
                    if self._consec_doubles >= 2 and score_diff <= 0.5:
                        self._gear = (self._gear + 1) % 3
                elif delta < -0.25:
                    self._consec_doubles = 0
                    self._consec_sl_losses += 1
                    self._gear_losses += 1
                    if self._recent_was_atk:
                        self._atk_losses += 1
                    if self._gear_losses >= 2:
                        self._gear = (self._gear + 1) % 3
                        self._gear_losses = 0
                else:
                    self._consec_doubles = 0
                    self._consec_sl_losses = 0
                    self._gear_losses = max(0, self._gear_losses - 1)
                    if self._atk_losses > 0:
                        self._atk_losses -= 1
                self._prev_score_diff = score_diff
            if phase in (2, 3):
                self._exch_tick = 0
                self._bind_stage = 0
                self._bind_timer = 0
                self._whip_stage = 0
                self._whip_timer = 0
                self._pre_lunge_ticks = 0
                self._my_lunge_ticks = 0
                self._adv_mem = 0
                self._ret_mem = 0
                self._next_phrase()
            self._last_phase = phase

        if phase not in (0, 1):
            self._prev_pitch = 0.0
            self._prev_yaw = 0.0
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_NEUTRAL,
                "line": _LINE_QUARTE,
                "wrist_pitch": 0.0,
                "wrist_yaw": 0.0,
            }

        self._exch_tick += 1
        if self._bind_cd > 0:
            self._bind_cd -= 1
        if self._whip_cd > 0:
            self._whip_cd -= 1
        if self._atk_cd > 0:
            self._atk_cd -= 1

        # Zero-planting reversal memory
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if my_vx > 0.12:
                self._adv_mem = 15
                self._ret_mem = 0
            elif my_vx < -0.12:
                self._ret_mem = 15
                self._adv_mem = 0
        else:
            if self._adv_mem > 0:
                self._adv_mem -= 1
            if self._ret_mem > 0:
                self._ret_mem -= 1

        if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD):
            self._my_lunge_ticks += 1
        else:
            self._my_lunge_ticks = 0

        # Online opponent profiling
        self._opp_ext_ema = 0.985 * self._opp_ext_ema + 0.015 * (1.0 if opp_arm > 0.50 else 0.0)
        self._opp_ret_ema = 0.985 * self._opp_ret_ema + 0.015 * (1.0 if opp_vx > 0.22 else 0.0)
        self._opp_sixte_ema = 0.985 * self._opp_sixte_ema + 0.015 * (1.0 if opp_line == _LINE_SIXTE else 0.0)
        self._opp_low_ema = 0.985 * self._opp_low_ema + 0.015 * (1.0 if opp_line in (_LINE_SEPTIME, _LINE_OCTAVE) else 0.0)
        if opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE) and self._opp_prev_fw not in (_ST_LUNGE_DRIVE, _ST_FLECHE):
            self._opp_lunge_ema = min(1.0, self._opp_lunge_ema + 0.15)
        else:
            self._opp_lunge_ema *= 0.996
        self._opp_prev_fw = opp_fw

        # Calibrated 3D geometry (exact match to fencer.rs)
        opp_g_x = _clamp(2.0 * n1_x - n2_x, max(0.18, dist - 1.20), max(0.35, dist - 0.12))
        opp_g_y = _clamp(2.0 * n1_y - n2_y, -0.48, 0.40)
        opp_g_z = _clamp(2.0 * n1_z - n2_z, -0.50, 0.50)

        if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD):
            lunge_frac = _smoothstep(self._my_lunge_ticks / 16.5)
            my_hip_y = 0.84 - 0.38 * lunge_frac
        else:
            my_hip_y = 0.84
        my_sh_y = my_hip_y + 0.44
        my_ly, my_lz, _ = _LINE_OFFSETS[my_line]
        my_guard_y = my_sh_y + my_ly
        my_guard_z = my_lz
        my_guard_x = 0.26 + 0.35 * my_arm

        # True world-frame opponent tip lateral position (independent of our guard line!)
        opp_tip_world_z = n4_z + my_guard_z

        if opp_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD, _ST_RECOVERING):
            opp_chest_y = 1.02
            opp_torso_x = max(0.35, dist - 0.12)
        elif opp_fw == _ST_FLECHE:
            opp_chest_y = 1.09
            opp_torso_x = max(0.35, dist - 0.20)
        else:
            opp_chest_y = 1.08
            opp_torso_x = max(0.35, dist - 0.08)

        torso_dx = max(0.30, opp_torso_x - my_guard_x)
        torso_dy = opp_chest_y - my_guard_y
        torso_dz = -my_guard_z

        # Surgical forearm target just outside opponent's bell guard rim along forearm->shoulder axis
        fa_dx = opp_g_x + 0.14
        fa_dy = _clamp(opp_g_y - 0.026, -0.20, 0.16)
        shoulder_z_bias = 0.085 if opp_line in (_LINE_QUARTE, _LINE_SEPTIME) else -0.085
        fa_dz = opp_g_z + shoulder_z_bias

        can_retreat = (self._adv_mem == 0) and (my_pos > -5.30)
        can_advance = (self._ret_mem == 0) and (my_pos < 6.40)
        near_my_edge = my_pos < -5.15
        opp_near_edge = opp_pos > 4.90

        opp_attacking = opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE)
        opp_vulnerable = opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING, _ST_PLANTING) or (abs(opp_com) > 0.68)
        opp_extended = opp_arm > 0.46

        # =====================================================================
        # PRIORITY 0: INFIGHTING RETRACTION (< 1.48 m)
        # =====================================================================
        if dist < 1.48:
            self._recent_was_atk = False
            cmd_arm = _ARM_RETRACT
            cmd_line = opp_line if opp_line in (_LINE_QUARTE, _LINE_SIXTE) else _LINE_QUARTE
            cmd_fw = _FW_RETREAT if (can_retreat and not near_my_edge and dist < 1.18) else _FW_IDLE
            p, y = self._aim_to_point(max(0.35, torso_dx), _clamp(torso_dy, -0.18, 0.14), torso_dz, cmd_line)
            return self._finalize(cmd_fw, cmd_arm, cmd_line, p, y, my_com)

        # =====================================================================
        # PRIORITY 1: ACTIVE LUNGE / FLECHE / RECOVERING (with early pull-short abort!)
        # =====================================================================
        if my_fw == _ST_FLECHE:
            self._recent_was_atk = True
            p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz, self._attack_line)
            return self._finalize(_FW_FLECHE, _ARM_EXTEND, self._attack_line, p, y, my_com)

        if my_fw == _ST_LUNGE_DRIVE:
            self._recent_was_atk = True
            cmd_line = self._attack_line
            pull_short_abort = (self._my_lunge_ticks >= 4 and opp_vx > 0.28 and dist > 2.22)
            if pull_short_abort or self._my_lunge_ticks >= self._target_lunge_ticks or dist <= 1.54:
                cmd_fw = _FW_RECOVER
            else:
                cmd_fw = _FW_LUNGE
            if self._attack_thigh:
                thigh_dx = max(0.30, dist - 0.26 - my_guard_x)
                thigh_dy = 0.62 - my_guard_y
                p, y = self._aim_to_point(thigh_dx, thigh_dy, torso_dz, cmd_line, pitch_lo=-0.42, pitch_hi=0.10)
            else:
                # Deep opposition yaw into centerline during Sixte/Quarte lunges (flat/low pitch <= +0.02!)
                yaw_opp = -0.18 if cmd_line == _LINE_SIXTE else (0.16 if cmd_line == _LINE_QUARTE else 0.0)
                p, y = self._aim_to_point(
                    torso_dx, _clamp(torso_dy, -0.16, 0.06), torso_dz + yaw_opp, cmd_line, pitch_lo=-0.16, pitch_hi=0.02
                )
            return self._finalize(cmd_fw, _ARM_EXTEND, cmd_line, p, y, my_com)

        if my_fw == _ST_LUNGE_HOLD:
            self._recent_was_atk = True
            cmd_line = opp_line if opp_line in (_LINE_QUARTE, _LINE_SIXTE) else _LINE_QUARTE
            p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz, cmd_line)
            return self._finalize(_FW_RECOVER, _ARM_EXTEND, cmd_line, p, y, my_com)

        if my_fw == _ST_RECOVERING:
            self._recent_was_atk = True
            cmd_arm = _ARM_EXTEND if dist < 2.75 else _ARM_NEUTRAL
            cmd_line = opp_line if opp_line in (_LINE_QUARTE, _LINE_SIXTE) else _LINE_QUARTE
            p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz, cmd_line)
            return self._finalize(_FW_RECOVER, cmd_arm, cmd_line, p, y, my_com)

        self._recent_was_atk = False

        # =====================================================================
        # PRIORITY 2: PULL-SHORT COUNTER-TIME & STRONG SIXTE COUNTER-OPPOSITION
        # =====================================================================
        if opp_attacking and dist < 2.90:
            self._bind_stage = 0
            self._whip_stage = 0
            self._pre_lunge_ticks = 0
            cmd_arm = _ARM_EXTEND

            if opp_line == _LINE_SIXTE:
                cmd_line = _LINE_SIXTE
            elif opp_line == _LINE_QUARTE:
                cmd_line = _LINE_QUARTE
            elif opp_line == _LINE_OCTAVE:
                cmd_line = _LINE_OCTAVE if dist < 2.05 else _LINE_SIXTE
            else:
                cmd_line = _LINE_SEPTIME if dist < 2.05 else _LINE_QUARTE

            if opp_fw == _ST_FLECHE:
                # Stand firm with razor-flat horizontal reach so Flècher impales onto our point!
                cmd_fw = _FW_IDLE
                p, y = self._aim_to_point(
                    torso_dx, _clamp(torso_dy, -0.10, 0.08), torso_dz, cmd_line, pitch_lo=-0.12, pitch_hi=0.04
                )
                return self._finalize(cmd_fw, cmd_arm, cmd_line, p, y, my_com)
            else:
                # Pull short cleanly above 1.92 m vs Sixte lunges, 1.72 m vs Quarte lunges!
                ret_min = 1.92 if opp_line == _LINE_SIXTE else 1.72
                cmd_fw = _FW_RETREAT if (can_retreat and not near_my_edge and dist > ret_min) else _FW_IDLE

            if dist > 2.10 and opp_arm > 0.65 and opp_line != _LINE_SIXTE:
                p, y = self._aim_to_point(fa_dx, _clamp(fa_dy, -0.18, 0.14), fa_dz, cmd_line, pitch_lo=-0.18, pitch_hi=0.14)
            else:
                # Flat chest-centerline counter-opposition (p >= -0.13)
                extra_dz = -0.05 if cmd_line == _LINE_SIXTE else 0.0
                p, y = self._aim_to_point(
                    torso_dx, _clamp(torso_dy, -0.13, 0.14), torso_dz + extra_dz, cmd_line, pitch_lo=-0.13, pitch_hi=0.14
                )
            return self._finalize(cmd_fw, cmd_arm, cmd_line, p, y, my_com)

        # =====================================================================
        # PRIORITY 3: STRICT ZERO-IMPALE RECOVERY PUNISHER (ONLY opp_arm <= 0.66!)
        # =====================================================================
        if opp_vulnerable and my_cd <= 0.01 and dist < 2.85:
            self._bind_stage = 0
            self._whip_stage = 0
            # NEVER lunge into an arm=0.95..1.00 recovering wall!
            safe_to_punish = (opp_arm <= 0.66) or (abs(opp_com) > 0.72)
            if safe_to_punish:
                punish_line = _LINE_SIXTE if opp_line in (_LINE_QUARTE, _LINE_SEPTIME) else _LINE_QUARTE
                if 1.65 <= dist <= 2.40:
                    self._attack_line = punish_line
                    self._attack_thigh = False
                    self._target_lunge_ticks = 11 if dist < 2.05 else 15
                    p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz, punish_line)
                    return self._finalize(_FW_LUNGE, _ARM_EXTEND, punish_line, p, y, my_com)
                elif 2.40 < dist <= 2.70 and opp_arm < 0.48 and opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING) and opp_vx >= -0.15:
                    self._attack_line = punish_line
                    self._attack_thigh = False
                    p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz, punish_line)
                    return self._finalize(_FW_FLECHE, _ARM_EXTEND, punish_line, p, y, my_com)

        # =====================================================================
        # PRIORITY 4: ACTIVE PRE-LUNGE (FULL-EXT GATE!) / SMOOTH BIND / WHIP
        # =====================================================================
        if self._pre_lunge_ticks > 0:
            self._pre_lunge_ticks -= 1
            cmd_line = self._pre_lunge_line
            # Abort if opponent retreated out of range or stepped inside
            if dist > 2.42 or dist < 1.62:
                self._pre_lunge_ticks = 0
            elif self._pre_lunge_ticks == 0 and my_arm >= 0.86 and my_cd <= 0.01:
                self._attack_line = cmd_line
                self._attack_thigh = self._pre_lunge_thigh
                self._target_lunge_ticks = 8 if (dist < 2.05 and not self._attack_thigh) else 14
                self._atk_cd = 24
                if self._pre_lunge_thigh:
                    thigh_dx = max(0.30, dist - 0.26 - my_guard_x)
                    thigh_dy = 0.62 - my_guard_y
                    p, y = self._aim_to_point(thigh_dx, thigh_dy, torso_dz, cmd_line, pitch_lo=-0.42, pitch_hi=0.10)
                else:
                    yaw_opp = -0.18 if cmd_line == _LINE_SIXTE else (0.16 if cmd_line == _LINE_QUARTE else 0.0)
                    p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz + yaw_opp, cmd_line)
                return self._finalize(_FW_LUNGE, _ARM_EXTEND, cmd_line, p, y, my_com)
            else:
                # Hold hand extended 1 more tick until my_arm >= 0.86!
                if self._pre_lunge_ticks == 0 and my_arm < 0.86:
                    self._pre_lunge_ticks = 1
                p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz, cmd_line)
                return self._finalize(_FW_IDLE, _ARM_EXTEND, cmd_line, p, y, my_com)

        # 4b. True World-Frame Closed-Loop Smooth Bind
        if self._bind_stage > 0:
            self._bind_timer += 1
            if dist > 2.46 or dist < 1.60 or self._bind_timer > 7:
                self._bind_stage = 0
                self._bind_cd = 22
            elif self._bind_stage == 1:
                cmd_line = self._bind_prep_line
                self._bind_init_opp_z = opp_tip_world_z
                if self._bind_timer >= 2:
                    self._bind_stage = 2
                    self._bind_timer = 0
                p, y = self._aim_to_point(fa_dx, fa_dy, fa_dz, cmd_line)
                return self._finalize(_FW_IDLE, _ARM_EXTEND, cmd_line, p, y, my_com)
            elif self._bind_stage == 2:
                cmd_line = self._bind_finish_line
                dz_pushed = opp_tip_world_z - self._bind_init_opp_z
                steel_contact = abs(my_bend_z) > 0.032
                displaced = (
                    (cmd_line == _LINE_SIXTE and dz_pushed > 0.11)
                    or (cmd_line == _LINE_QUARTE and dz_pushed < -0.11)
                    or opp_arm < 0.50
                )
                if displaced and (steel_contact or opp_arm < 0.50) and my_arm >= 0.86 and my_cd <= 0.01:
                    self._bind_stage = 0
                    self._bind_cd = 26
                    self._attack_line = cmd_line
                    self._attack_thigh = False
                    self._target_lunge_ticks = 14
                    yaw_opp = -0.18 if cmd_line == _LINE_SIXTE else 0.16
                    p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz + yaw_opp, cmd_line)
                    return self._finalize(_FW_LUNGE, _ARM_EXTEND, cmd_line, p, y, my_com)
                elif self._bind_timer >= 4:
                    self._bind_stage = 0
                    self._bind_cd = 22
                else:
                    p, y = self._aim_to_point(fa_dx, fa_dy, fa_dz, cmd_line)
                    return self._finalize(_FW_IDLE, _ARM_EXTEND, cmd_line, p, y, my_com)

        # 4c. 10-Segment Whip-Snipe (high-to-low wrist snap over bell guard!)
        if self._whip_stage > 0:
            self._whip_timer += 1
            cmd_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            if dist > 2.38 or dist < 1.62 or abs(my_com) > 0.48:
                self._whip_stage = 0
                self._whip_cd = 22
            elif self._whip_stage == 1:
                if self._whip_timer >= 2:
                    self._whip_stage = 2
                    self._whip_timer = 0
                return self._finalize(_FW_IDLE, _ARM_EXTEND, cmd_line, 0.22, _clamp(math.atan2(fa_dz, max(0.3, fa_dx)), -0.45, 0.45), my_com, max_step_override=0.25)
            elif self._whip_stage == 2:
                cmd_fw = _FW_ADVANCE if (self._whip_timer == 1 and can_advance and dist > 1.98) else _FW_IDLE
                if self._whip_timer >= 3:
                    self._whip_stage = 0
                    self._whip_cd = 28
                return self._finalize(cmd_fw, _ARM_EXTEND, cmd_line, -0.20, _clamp(math.atan2(fa_dz, max(0.3, fa_dx)), -0.45, 0.45), my_com, max_step_override=0.28)

        # =====================================================================
        # PRIORITY 5: PISTE-EDGE SQUEEZE (Push retreating opponent off +7.0 m!)
        # =====================================================================
        if opp_near_edge:
            cmd_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            cmd_arm = _ARM_EXTEND if dist < 2.65 else _ARM_NEUTRAL
            if opp_pos > 5.80 and dist < 2.55 and my_cd <= 0.01 and my_arm >= 0.84 and (opp_vx > 0.18 or opp_arm < 0.55):
                self._attack_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
                self._attack_thigh = False
                self._target_lunge_ticks = 14
                p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz, self._attack_line)
                return self._finalize(_FW_LUNGE, _ARM_EXTEND, self._attack_line, p, y, my_com)
            cmd_fw = _FW_ADVANCE if (dist > 1.96 and can_advance) else _FW_IDLE
            p, y = self._aim_to_point(
                fa_dx if opp_extended else torso_dx,
                fa_dy if opp_extended else _clamp(torso_dy, -0.16, 0.14),
                fa_dz if opp_extended else torso_dz,
                cmd_line,
            )
            return self._finalize(cmd_fw, cmd_arm, cmd_line, p, y, my_com)

        # =====================================================================
        # PRIORITY 6: SURGICAL FOREARM SNIPING, DEEP OPPOSITION & GEAR ROTATION
        # =====================================================================
        cmd_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
        # Proactive pre-extension inside 2.44 m (and tick-1 reach parity inside 3.05 m)
        cmd_arm = _ARM_EXTEND if ((opp_extended and dist < 3.05) or dist < 2.44) else _ARM_NEUTRAL

        if (
            not opp_vulnerable
            and my_cd <= 0.01
            and 1.82 <= dist <= 2.36
            and opp_vx >= -0.25
            and self._atk_losses < 2
            and score_diff < 3.5
        ):
            # Proactive Deep Sixte Opposition Lunge vs Quarte-heavy opponent (beats Quarte snipers!)
            if (
                self._atk_cd == 0
                and self._opp_sixte_ema < 0.45
                and opp_line == _LINE_QUARTE
                and 1.84 <= dist <= 2.32
                and opp_vx >= -0.15
                and (self._consec_doubles >= 1 or score_diff <= 1.5)
            ):
                self._pre_lunge_ticks = 2
                self._pre_lunge_line = _LINE_SIXTE
                self._pre_lunge_thigh = False
                p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz - 0.18, _LINE_SIXTE)
                return self._finalize(_FW_IDLE, _ARM_EXTEND, _LINE_SIXTE, p, y, my_com)

            # Anti-Sixte Low-Line Septime Thigh Disengage when opponent camps Sixte with 0% low defense
            if (
                self._atk_cd == 0
                and self._opp_sixte_ema >= 0.45
                and self._opp_low_ema < 0.05
                and opp_line == _LINE_SIXTE
                and 1.86 <= dist <= 2.26
                and opp_vx >= -0.15
                and (self._consec_doubles >= 1 or (score_diff <= 0.0 and self._exch_tick > 65))
            ):
                self._pre_lunge_ticks = 2
                self._pre_lunge_line = _LINE_SEPTIME
                self._pre_lunge_thigh = True
                p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz, _LINE_QUARTE)
                return self._finalize(_FW_IDLE, _ARM_EXTEND, _LINE_QUARTE, p, y, my_com)

            # Gear 1 (Bind): Strict Closed-Loop Smooth Bind
            if self._gear == _GEAR_BIND and opp_extended and self._bind_cd == 0 and opp_line in (_LINE_QUARTE, _LINE_SIXTE):
                self._bind_stage = 1
                self._bind_timer = 0
                self._bind_prep_line = opp_line
                self._bind_finish_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
                p, y = self._aim_to_point(fa_dx, fa_dy, fa_dz, self._bind_prep_line)
                return self._finalize(_FW_IDLE, _ARM_EXTEND, self._bind_prep_line, p, y, my_com)

            # Gear 2 (Whip): 10-Seg Whip-Snipe or Low-Line Septime Thigh Lunge
            if self._gear == _GEAR_WHIP:
                if self._opp_sixte_ema > 0.55 and self._opp_low_ema < 0.05 and self._atk_cd == 0 and dist <= 2.22:
                    self._pre_lunge_ticks = 2
                    self._pre_lunge_line = _LINE_SEPTIME
                    self._pre_lunge_thigh = True
                    p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz, _LINE_QUARTE)
                    return self._finalize(_FW_IDLE, _ARM_EXTEND, _LINE_QUARTE, p, y, my_com)
                elif opp_extended and self._whip_cd == 0 and dist <= 2.20 and abs(my_com) < 0.35:
                    self._whip_stage = 1
                    self._whip_timer = 0
                    return self._finalize(_FW_IDLE, _ARM_EXTEND, cmd_line, 0.22, _clamp(math.atan2(fa_dz, max(0.3, fa_dx)), -0.45, 0.45), my_com)

            # Full-extension ambush against dropped/neutral arm (opp_arm <= 0.44)
            if opp_arm <= 0.44 and self._atk_cd == 0 and dist <= 2.28:
                self._pre_lunge_ticks = 3
                self._pre_lunge_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
                self._pre_lunge_thigh = False
                p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz, self._pre_lunge_line)
                return self._finalize(_FW_IDLE, _ARM_EXTEND, self._pre_lunge_line, p, y, my_com)

        # Score- & clock-adaptive spacing: lock down >=2 leads, never stall tied/trailing!
        if (score_diff <= 0.0 and self._exch_tick > 70) or (abs(score_diff) < 0.5 and clock_norm < 0.18):
            brake_dist = 2.16
        elif score_diff >= 2.0 or (self._gear == _GEAR_COUNTER and score_diff >= 1.0):
            brake_dist = 2.40
        else:
            brake_dist = 2.28

        phase_in_step = (self._exch_tick + self._step_offset) % self._step_period
        if opp_arm > 0.72 and 2.36 <= dist <= 2.62 and opp_vx < -0.05:
            # Hold stationary arm=1.00 forearm-snipe trap as extended marcher steps into 2.42..2.52 m!
            cmd_fw = _FW_IDLE
        elif dist > 2.90 and can_advance:
            cmd_fw = _FW_ADVANCE
        elif dist > brake_dist and can_advance and phase_in_step < 6 and opp_vx >= -0.20:
            cmd_fw = _FW_ADVANCE
        elif dist < 2.22 and opp_vx < -0.24 and can_retreat and not near_my_edge:
            cmd_fw = _FW_RETREAT
        elif dist < 1.88 and can_retreat and not near_my_edge:
            cmd_fw = _FW_RETREAT
        else:
            cmd_fw = _FW_IDLE

        if opp_extended and dist < 2.68:
            p, y = self._aim_to_point(fa_dx, fa_dy, fa_dz, cmd_line)
        else:
            p, y = self._aim_to_point(torso_dx, _clamp(torso_dy, -0.16, 0.14), torso_dz, cmd_line)
        return self._finalize(cmd_fw, cmd_arm, cmd_line, p, y, my_com)

    def _finalize(
        self,
        fw: int,
        arm: int,
        line: int,
        target_pitch: float,
        target_yaw: float,
        my_com: float,
        max_step_override: float | None = None,
    ) -> dict[str, float | int]:
        max_step = max_step_override if max_step_override is not None else (0.18 if abs(my_com) > 0.42 else 0.24)
        p = _clamp(target_pitch, self._prev_pitch - max_step, self._prev_pitch + max_step)
        y = _clamp(target_yaw, self._prev_yaw - max_step, self._prev_yaw + max_step)
        p = _clamp(p, -_MAX_WRIST, _MAX_WRIST)
        y = _clamp(y, -_MAX_WRIST, _MAX_WRIST)
        self._prev_pitch = p
        self._prev_yaw = y
        return {
            "footwork": int(fw),
            "arm": int(arm),
            "line": int(line),
            "wrist_pitch": float(p),
            "wrist_yaw": float(y),
        }
