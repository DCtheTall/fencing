"""RazeBot — Coach Raze's Pure-Heuristic FIE Sabre Bot (`sabre_v0`, Phase 7.1.2).

Synthesizes three FIE Sabre tactical pillars engineered for `weapon="sabre"`,
`blade_segments=10`, `OBS_DIM=51`, `170 ms` lockout, `60 ms` simultaneous window,
`160 ms` hesitation timeout, `120 ms` S2000 anti-whip-over, and above-waist cut+thrust:

1. **Box Tempo & Beat-Attack / Feint-Disengage Cuts:**
   - Varies 4-meter box cadence (immediate committed Attack-in-Prep, false-step
     pull-short, and measured approach) to break `60 ms` simultaneous halts.
   - Executes forte `BeatAttack` sweeps against early-extended blades and
     2-phase Feint-Disengage cuts (`Quarte <-> Sixte/Octave`) around static parry walls,
     holding `FW_LUNGE` continuously for full `0.78 m` Sabre lunge reach while snapping
     downward/lateral edge cuts (`v_normal >> 0.95 m/s`) onto Mask, Arm, or Flank.

2. **Quinte (5) Overhead Head-Parry + Tierce/Quarte & Instant Riposte Cut:**
   - Maintains compact `ARM_NEUT` diagonal guard (`+0.32 rad` via `-0.30` pitch cmd)
     for `parry_mult == 1.0` balance and 2-tick (`33 ms`) riposte snap speed.
   - Reads guard-compensated 3D opponent blade coordinates (`obs[36:42]`) to snap
     `Quinte (4)` (`obs[8] = 4/3`) against high/overhead head cuts, `Quarte (0)` /
     `Sixte (1)` against inside/outside attacks, and `Octave (3)` / `Septime (2)`
     against low flank cuts, then fires an instant opposite-line riposte cut on
     `obs[48] == 0.8` (`ParryRiposte`) exploiting the `120 ms` S2000 anti-whip-over window.

3. **Pull-Short `Attack-No` & Wrist Stop-Cut Counter:**
   - Uses a 17-tick zero-Planting reversal guard and `-5.80 / -6.20 m` rear OOB shield
     to pull opponent attacks short at `2.15–2.58 m`, triggering the `160 ms` Sabre
     `AttackNo` (`obs[48] == 1.0`) for immediate reprise lunge-cuts, and snipes exposed
     extended forearms/wrists (`Arm`) during opponent preparations.

Pure Python deterministic heuristic ONLY (`math`, `numpy`, `bots.base`).
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade,obs,rules/foil,rules/sabre}.rs
_MAX_WRIST = 0.85

# Footwork commands (`FootworkCmd::Fleche = 5` is banned in Sabre -> Idle)
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4

# Arm commands
_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

# Canonical Sabre guard lines (obs[8] = line / 3.0)
_L_Q4 = 0  # High inside  (y=+0.02, z=-0.045)
_L_S6 = 1  # High outside / Tierce (y=+0.02, z=+0.265)
_L_S7 = 2  # Low inside   (y=-0.34, z=-0.055)
_L_O8 = 3  # Low outside / Seconde (y=-0.34, z=+0.285)
_L_Q5 = 4  # High overhead head parry / Quinte (y=+0.36, z=+0.225, yaw_bias=-0.85)

_LINE_Y = (0.02, 0.02, -0.34, -0.34, 0.36)
_LINE_Z = (-0.045, 0.265, -0.055, 0.285, 0.225)
_BIAS_P = (0.04, 0.04, -0.14, -0.14, 0.08)
_BIAS_Y = (0.0, 0.0, 0.0, 0.0, -0.85)

# Observed FootworkState codes
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6

# RoW Reason codes (round(obs[48] * 5.0))
_R_NONE = 0
_R_PIL = 1
_R_ATTACK = 2
_R_BEAT = 3
_R_PARRY = 4
_R_ATTACK_NO = 5


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _est_hip_y(fw: int) -> float:
    if fw == _ST_LUNGE_DRIVE:
        return 0.58
    if fw == _ST_LUNGE_HOLD:
        return 0.48
    if fw == _ST_RECOVERING:
        return 0.68
    return 0.84


def _aim_wrist_cmd(line: int, pitch_rad: float, yaw_rad: float) -> tuple[float, float]:
    p = _clamp((pitch_rad - _BIAS_P[line]) / _MAX_WRIST, -1.0, 1.0)
    y = _clamp((yaw_rad - _BIAS_Y[line]) / _MAX_WRIST, -1.0, 1.0)
    return p, y


def _sabre_target_aim(
    dist: float,
    my_fw: int,
    my_arm: float,
    opp_fw: int,
    line: int,
    target_zone: str,
) -> tuple[float, float]:
    """Compute world pitch/yaw to slice/hit Mask, Flank, Chest, or Wrist/Arm."""
    my_hip = _est_hip_y(my_fw)
    opp_hip = _est_hip_y(opp_fw)
    guard_y = my_hip + 0.50 + _LINE_Y[line]
    dx = max(0.28, dist - 0.56 * my_arm - 0.05)

    if target_zone == "head":
        target_y = opp_hip + 0.66
        target_z = 0.00
    elif target_zone == "flank":
        target_y = opp_hip + 0.23
        target_z = 0.14
    elif target_zone == "chest":
        target_y = opp_hip + 0.30
        target_z = -0.05
    elif target_zone == "wrist":
        dx = max(0.24, dx - 0.40)
        target_y = opp_hip + 0.42
        target_z = 0.14
    else:
        target_y = opp_hip + 0.34
        target_z = 0.02

    dy = target_y - guard_y
    dz = target_z - _LINE_Z[line]
    pitch = _clamp(math.atan2(dy, dx), -0.40, 0.50)
    yaw = _clamp(math.atan2(dz, dx), -0.68, 0.68)
    return pitch, yaw


class RazeBot(BaseFencerBot):
    """Coach Raze's Pure-Heuristic FIE Sabre Bot (`sabre_v0`, Phase 7.1.2)."""

    name: str = "RazeBot"

    def __init__(self) -> None:
        self._side: int = 0
        self._weapon: str = "sabre"
        self._reset_bout_state()

    def reset(self, side: int = 0, weapon: str = "sabre") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._reset_bout_state()

    def _reset_bout_state(self) -> None:
        self._tick = 0
        self._ex_idx = 0
        self._prev_phase = 0

        # Zero-Planting 17-tick reversal guard
        self._last_step_dir = 0
        self._rev_cd = 0

        # Slew limiter for compact high-balance parrying
        self._prev_cmd_p = 0.0
        self._prev_cmd_y = 0.0

        # Online opponent modeling EMAs
        self._opp_parry_ema = 0.30
        self._opp_ext_ema = 0.35
        self._opp_rush_ema = 0.30
        self._parried_streak = 0
        self._was_parried_this_ex = False

        self._reset_exchange_state()

    def _reset_exchange_state(self) -> None:
        if getattr(self, "_was_parried_this_ex", False):
            self._parried_streak = min(self._parried_streak + 1, 4)
        else:
            self._parried_streak = max(self._parried_streak - 1, 0)
        self._was_parried_this_ex = False
        self._ex_tick = 0
        self._last_step_dir = 0
        self._rev_cd = 0
        self._riposte_ticks = 0
        self._reprise_ticks = 0
        self._beat_ticks = 0
        self._feint_ticks = 0
        self._parry_ticks = 0
        self._q5_hold_ticks = 0
        self._disengage_cd = 0
        self._prev_cmd_p = 0.0
        self._prev_cmd_y = 0.0
        self._att_line, self._att_zone = self._select_base_attack(self._ex_idx)

    def _select_base_attack(self, idx: int) -> tuple[int, str]:
        pattern = (
            (_L_S6, "flank"),
            (_L_Q4, "head"),
            (_L_S6, "head"),
            (_L_Q4, "chest"),
        )
        return pattern[idx % 4]

    def _safe_fw(self, desired_fw: int, my_fw: int, my_x: float, my_vx: float) -> int:
        # Rear-boundary OOB shield (-7.0 m piste edge)
        if my_x < -6.20 and desired_fw == _FW_RET:
            desired_fw = _FW_IDLE
        elif my_x < -5.80 and desired_fw == _FW_RET and my_fw == _ST_EN_GARDE:
            desired_fw = _FW_IDLE

        # Never trigger Planting (3): track active StepReach/StepClose direction
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if my_vx > 0.12:
                self._last_step_dir = 1
            elif my_vx < -0.12:
                self._last_step_dir = -1
            self._rev_cd = 18
            if desired_fw == _FW_ADV and self._last_step_dir == -1:
                return _FW_IDLE
            if desired_fw == _FW_RET and self._last_step_dir == 1:
                return _FW_IDLE

        if self._rev_cd > 0:
            if desired_fw == _FW_ADV and self._last_step_dir == -1:
                desired_fw = _FW_IDLE
            elif desired_fw == _FW_RET and self._last_step_dir == 1:
                desired_fw = _FW_IDLE

        if my_fw == _ST_EN_GARDE:
            if desired_fw == _FW_ADV:
                self._last_step_dir = 1
                self._rev_cd = 18
            elif desired_fw == _FW_RET:
                self._last_step_dir = -1
                self._rev_cd = 18

        return desired_fw

    def _slew_cmd(self, cmd_p: float, cmd_y: float, max_step: float) -> tuple[float, float]:
        dp = _clamp(cmd_p - self._prev_cmd_p, -max_step, max_step)
        dy = _clamp(cmd_y - self._prev_cmd_y, -max_step, max_step)
        self._prev_cmd_p = _clamp(self._prev_cmd_p + dp, -1.0, 1.0)
        self._prev_cmd_y = _clamp(self._prev_cmd_y + dy, -1.0, 1.0)
        return self._prev_cmd_p, self._prev_cmd_y

    def _choose_open_line(self, opp_line: int, seed_num: int) -> tuple[int, str]:
        if opp_line == _L_Q5:
            return (_L_O8, "flank") if (seed_num % 2 == 0) else (_L_Q4, "chest")
        if opp_line == _L_Q4:
            return (_L_S6, "flank") if (seed_num % 3 != 0) else (_L_S6, "head")
        if opp_line == _L_S6:
            return (_L_Q4, "chest") if (seed_num % 2 == 0) else (_L_Q4, "head")
        return (_L_S6, "head")

    def _cut_wrist_cmd(
        self,
        line: int,
        target_p: float,
        target_y: float,
        my_pitch: float,
        my_arm: float,
        zone: str,
        cyc: int,
    ) -> tuple[float, float]:
        """Whip out of upright Sabre guard immediately and slice cleanly across target."""
        if my_pitch > 0.24 or my_arm < 0.80:
            _, cy = _aim_wrist_cmd(line, target_p, target_y)
            return (-0.78 if my_pitch > 0.24 else -0.52), cy
        phase_cyc = cyc % 6
        if zone == "flank":
            yaw_sweep = -0.28 if phase_cyc < 3 else 0.22
            return _aim_wrist_cmd(line, _clamp(target_p - 0.08, -0.34, 0.16), target_y + yaw_sweep)
        pitch_sweep = -0.34 if phase_cyc < 3 else 0.16
        return _aim_wrist_cmd(line, _clamp(target_p + pitch_sweep, -0.34, 0.36), target_y)

    def _pack(self, fw: int, arm: int, line: int, cp: float, cy: float) -> dict[str, float | int]:
        cp = _clamp(float(cp), -1.0, 1.0)
        cy = _clamp(float(cy), -1.0, 1.0)
        self._prev_cmd_p = cp
        self._prev_cmd_y = cy
        return {
            "footwork": int(fw),
            "arm": int(arm),
            "line": int(line),
            "wrist_pitch": cp,
            "wrist_yaw": cy,
        }

    def _parry_action(
        self,
        dist: float,
        my_fw: int,
        my_x: float,
        my_vx: float,
        opp_fw: int,
        opp_arm: float,
        opp_tip_y: float,
        opp_foib_y: float,
        opp_foib_z: float,
        row: float,
    ) -> dict[str, float | int]:
        """3D Sabre parry selection: Quinte (5) overhead with 6-tick hysteresis, Quarte (4), Sixte (6), Octave (8)."""
        raw_high = (opp_tip_y > 0.22 or opp_foib_y > 0.17) and (
            opp_arm >= 0.62 or opp_fw == _ST_LUNGE_DRIVE
        )
        if raw_high and self._q5_hold_ticks == 0:
            self._q5_hold_ticks = 2
        if self._q5_hold_ticks > 0:
            self._q5_hold_ticks -= 1
            p_line = _L_Q5
            cp, cy = self._slew_cmd(0.05, 0.08, 0.32)
        elif opp_foib_y < -0.48 and opp_tip_y < -0.22:
            p_line = _L_O8 if opp_foib_z > 0.08 else _L_S7
            raw_p, raw_y = _aim_wrist_cmd(
                p_line, -0.04, _clamp(opp_foib_z - _LINE_Z[p_line], -0.35, 0.35)
            )
            cp, cy = self._slew_cmd(raw_p, raw_y, 0.22)
        else:
            # Primary high parry anchor: Quarte covers centerline/inside; Sixte covers outside
            p_line = _L_S6 if opp_foib_z > 0.12 else _L_Q4
            raw_p, raw_y = _aim_wrist_cmd(
                p_line, -0.06, _clamp((opp_foib_z - _LINE_Z[p_line]) * 1.1, -0.36, 0.36)
            )
            # Keep -0.30 pitch cmd in ARM_NEUT (~+0.32 rad diagonal Sabre guard for fast 2-tick snap)
            cp, cy = self._slew_cmd(_clamp(raw_p, -0.44, -0.22), _clamp(raw_y, -0.36, 0.36), 0.20)

        ret_thresh = 2.48 if (row < -0.5 and dist > 2.02) else 1.62
        want_fw = _FW_RET if (dist < ret_thresh and row < -0.5) else _FW_IDLE
        fw = self._safe_fw(want_fw, my_fw, my_x, my_vx)
        return self._pack(fw, _ARM_NEUT, p_line, cp, cy)

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1
        phase = int(round(float(obs[47]) * 4.0))
        if phase == 0 and self._prev_phase >= 2:
            self._ex_idx += 1
            self._reset_exchange_state()
        self._prev_phase = phase

        if self._rev_cd > 0:
            self._rev_cd -= 1
        if self._disengage_cd > 0:
            self._disengage_cd -= 1

        if phase >= 2:
            return self._pack(_FW_IDLE, _ARM_NEUT, _L_Q4, -0.28, 0.0)

        self._ex_tick += 1

        dist = float(obs[0]) * 7.0
        closing = float(obs[1]) * 5.0
        my_x = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = _clamp(int(round(float(obs[8]) * 3.0)), 0, 4)

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = _clamp(int(round(float(obs[13]) * 3.0)), 0, 4)

        my_pitch = float(obs[14])
        opp_f_g = obs[36:39]
        opp_t_g = obs[39:42]
        opp_foib_x = float(opp_f_g[0])
        opp_foib_y = float(opp_f_g[1]) + _LINE_Y[my_line]
        opp_foib_z = float(opp_f_g[2]) + _LINE_Z[my_line]
        opp_tip_y = float(opp_t_g[1]) + _LINE_Y[my_line]

        row = float(obs[43])
        reason = int(round(float(obs[48]) * 5.0))
        my_bl = float(obs[49])
        opp_bl = float(obs[50])

        # Online opponent behavior EMA updates & parried tracking
        if phase == 0 and self._ex_tick > 4:
            is_parry_wall = 1.0 if (opp_fw == _ST_EN_GARDE and opp_arm < 0.55 and dist < 2.85) else 0.0
            is_ext = 1.0 if (opp_arm >= 0.72 and dist > 2.35) else 0.0
            is_rush = 1.0 if (self._ex_tick <= 18 and row < -0.5) else 0.0
            self._opp_parry_ema += 0.05 * (is_parry_wall - self._opp_parry_ema)
            self._opp_ext_ema += 0.04 * (is_ext - self._opp_ext_ema)
            self._opp_rush_ema += 0.04 * (is_rush - self._opp_rush_ema)
        if row < -0.5 and reason == _R_PARRY:
            self._was_parried_this_ex = True

        # Effective lunge trigger distance: tighter if opponent retreats/recovers so we don't fall short!
        opp_retreating = closing - my_vx < -0.15 or opp_fw == _ST_RECOVERING or (
            opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and closing - my_vx < 0.10
        )
        lunge_dist = 2.04 if opp_retreating else 2.26

        # 0. Recovery from LungeHold: finish downward cut if blade is still high & we hold RoW, else recover safely in parry guard
        if my_fw == _ST_LUNGE_HOLD:
            if my_pitch > 0.12 and dist < 2.05 and row >= -0.2:
                r_line, zone = self._choose_open_line(opp_line, self._ex_idx)
                p, y = _sabre_target_aim(dist, my_fw, my_arm, opp_fw, r_line, zone)
                cp, cy = self._cut_wrist_cmd(r_line, p, y, my_pitch, my_arm, zone, self._ex_tick)
                return self._pack(_FW_IDLE, _ARM_EXT, r_line, cp, cy)
            def_l = _L_Q5 if (opp_tip_y > 0.18 and opp_arm >= 0.62) else (_L_S6 if opp_foib_z > 0.12 else _L_Q4)
            return self._pack(_FW_REC, _ARM_NEUT, def_l, 0.05 if def_l == _L_Q5 else -0.30, 0.0)

        # If actively Recovering off a missed/parried lunge while opponent holds RoW, defend with ARM_NEUT!
        if my_fw == _ST_RECOVERING and row < -0.2:
            return self._parry_action(
                dist, my_fw, my_x, my_vx, opp_fw, opp_arm, opp_tip_y, opp_foib_y, opp_foib_z, row
            )

        # 1. Active ParryRiposte (0.8), BeatAttack (0.6), or AttackNo (1.0) / opp spent lunge -> EXPLODE!
        opp_spent = (reason == _R_ATTACK_NO) or (opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING))
        if (row > 0.5 and reason in (_R_PARRY, _R_BEAT)) or opp_spent:
            self._riposte_ticks = 16

        if (self._riposte_ticks > 0 or my_fw == _ST_LUNGE_DRIVE) and row >= -0.2:
            if self._riposte_ticks > 0:
                self._riposte_ticks -= 1
            if my_bl > 0.14 and self._disengage_cd == 0 and reason != _R_PARRY:
                self._att_line, self._att_zone = self._choose_open_line(my_line, self._ex_idx + 1)
                self._disengage_cd = 6
            elif opp_retreating:
                # Against retreating/recovering target, cut straight into head/chest without wide sideways sweep
                self._att_line = _L_Q4 if opp_line == _L_S6 else _L_S6
                self._att_zone = "head" if opp_line != _L_Q5 else "chest"
            else:
                self._att_line, self._att_zone = self._choose_open_line(opp_line, self._ex_idx)
            p, y = _sabre_target_aim(dist, my_fw, my_arm, opp_fw, self._att_line, self._att_zone)
            if opp_retreating and my_arm >= 0.80 and my_pitch <= 0.24:
                cp, cy = _aim_wrist_cmd(self._att_line, _clamp(p - 0.06, -0.16, 0.14), y)
            else:
                cp, cy = self._cut_wrist_cmd(self._att_line, p, y, my_pitch, my_arm, self._att_zone, self._ex_tick)
            if my_fw == _ST_LUNGE_DRIVE:
                fw = _FW_LUNGE if dist > 1.38 else _FW_IDLE
            elif dist <= lunge_dist and my_cd <= 0.02:
                fw = _FW_LUNGE
            else:
                fw = self._safe_fw(_FW_ADV if dist > 1.48 else _FW_IDLE, my_fw, my_x, my_vx)
            return self._pack(fw, _ARM_EXT, self._att_line, cp, cy)

        # 2. Close-range infighting (< 1.25 m) when not parried
        if dist < 1.25 and row >= -0.2:
            att_line, zone = self._choose_open_line(opp_line, self._ex_idx)
            p, y = _sabre_target_aim(dist, my_fw, my_arm, opp_fw, att_line, zone)
            cp, cy = self._cut_wrist_cmd(att_line, p, y, my_pitch, my_arm, zone, self._ex_tick)
            return self._pack(_FW_IDLE, _ARM_RET, att_line, cp, cy)

        # 3. Opponent holds RoW (Attack / BeatAttack / ParryRiposte):
        #    Pull short at 2.02-2.58m or anchor high-balance 3D parry (Quinte/Quarte/Sixte/Octave)
        if row < -0.5 and reason != _R_PIL:
            if my_bl > 0.15:
                opp_side = _L_S6 if my_line == _L_Q4 else _L_Q4
                fw = self._safe_fw(_FW_RET if dist < 2.20 else _FW_IDLE, my_fw, my_x, my_vx)
                return self._pack(fw, _ARM_NEUT, opp_side, -0.30, 0.0)
            return self._parry_action(
                dist, my_fw, my_x, my_vx, opp_fw, opp_arm, opp_tip_y, opp_foib_y, opp_foib_z, row
            )

        # 4. Break opponent Point-in-Line (reason == 1 and row < 0) with strong forte Beat-Attack
        if row < -0.5 and reason == _R_PIL:
            fw = self._safe_fw(_FW_ADV, my_fw, my_x, my_vx)
            if dist < 2.85:
                b_line = _L_Q4 if opp_foib_z > 0.05 else _L_S6
                cp, cy = _aim_wrist_cmd(
                    b_line, -0.10, _clamp((opp_foib_z - _LINE_Z[b_line]) * 1.8, -0.55, 0.55)
                )
                return self._pack(fw, _ARM_EXT, b_line, min(cp, -0.46) if my_arm < 0.80 else cp, cy)
            return self._pack(fw, _ARM_NEUT, _L_Q4, -0.30, 0.0)

        # 5. Wrist Stop-Cut Counter (neutral RoW, opponent preparing with exposed forearm at 1.85-2.42 m)
        if row >= 0.0 and 1.85 <= dist <= 2.38 and opp_arm >= 0.56 and opp_fw != _ST_LUNGE_DRIVE and opp_bl < 0.05:
            if opp_line != _L_S6:
                p, y = _sabre_target_aim(dist, my_fw, my_arm, opp_fw, _L_S6, "wrist")
                cp, cy = self._cut_wrist_cmd(_L_S6, p, y, my_pitch, my_arm, "wrist", self._ex_tick)
                fw = self._safe_fw(_FW_IDLE, my_fw, my_x, my_vx)
                return self._pack(fw, _ARM_EXT, _L_S6, cp, cy)

        # 6. Tactical Mode Selection off the line / mid-piste (aperiodic 5-phrase box cadence):
        box_mode = self._ex_idx % 5
        if box_mode in (2, 4) and self._ex_tick <= 4 and dist > 3.25:
            fw = self._safe_fw(_FW_IDLE if self._ex_tick <= 2 else _FW_ADV, my_fw, my_x, my_vx)
            return self._pack(fw, _ARM_NEUT, _L_Q4, -0.30, 0.0)

        # If opponent parried us on consecutive phrases, hold measured parry-trap inside 2.48 m to vary tempo
        if self._parried_streak >= 2 and dist <= 2.48 and self._ex_tick < 34:
            return self._parry_action(
                dist, my_fw, my_x, my_vx, opp_fw, opp_arm, opp_tip_y, opp_foib_y, opp_foib_z, row
            )

        # Outside 2.60 m: advance with compact diagonal guard (+0.32 rad), beating extended blades < 2.85m
        if dist > 2.60:
            fw = self._safe_fw(_FW_ADV, my_fw, my_x, my_vx)
            if opp_arm >= 0.68 and dist < 2.85 and opp_foib_x < 0.85:
                b_line = _L_Q4 if opp_foib_z > 0.05 else _L_S6
                cp, cy = _aim_wrist_cmd(
                    b_line, -0.08, _clamp((opp_foib_z - _LINE_Z[b_line]) * 1.4, -0.45, 0.45)
                )
                return self._pack(fw, _ARM_EXT, b_line, min(cp, -0.46) if my_arm < 0.80 else cp, cy)
            return self._pack(fw, _ARM_NEUT, _L_Q4, -0.30, 0.0)

        # Mid-measure (lunge_dist .. 2.60 m):
        # a) Beat extended blade if opp_arm >= 0.62 and not yet beating (avoid walking Q4 into Q4!)
        if opp_arm >= 0.62 and opp_bl < 0.08 and self._beat_ticks < 4 and dist > 2.15:
            self._beat_ticks += 1
            b_line = _L_S6 if opp_line == _L_Q4 else (_L_Q4 if opp_foib_z > 0.08 else _L_S6)
            cp, cy = _aim_wrist_cmd(
                b_line, -0.08, _clamp((opp_foib_z - _LINE_Z[b_line]) * 1.5, -0.45, 0.45)
            )
            fw = self._safe_fw(_FW_ADV, my_fw, my_x, my_vx)
            return self._pack(fw, _ARM_EXT, b_line, min(cp, -0.46) if my_arm < 0.80 else cp, cy)

        # b) Opponent bind lost -> instant straight lunge cut into open line!
        #    Never lunge straight onto an unbeaten extended blade (opp_arm >= 0.65 & opp_bl < 0.06);
        #    if they are marching/pressing with extended arm, parry & riposte instead!
        opp_closing = closing - my_vx
        if opp_arm >= 0.65 and opp_bl < 0.06 and row <= 0.0:
            if opp_closing > 0.25 and dist < 2.45:
                return self._parry_action(
                    dist, my_fw, my_x, my_vx, opp_fw, opp_arm, opp_tip_y, opp_foib_y, opp_foib_z, row
                )
            if self._beat_ticks < 4 and dist > 2.18:
                self._beat_ticks += 1
                b_line = _L_S6 if opp_line == _L_Q4 else (_L_Q4 if opp_foib_z > 0.08 else _L_S6)
                cp, cy = _aim_wrist_cmd(
                    b_line, -0.08, _clamp((opp_foib_z - _LINE_Z[b_line]) * 1.5, -0.45, 0.45)
                )
                fw = self._safe_fw(_FW_ADV, my_fw, my_x, my_vx)
                return self._pack(fw, _ARM_EXT, b_line, min(cp, -0.46) if my_arm < 0.80 else cp, cy)

        live_wall = (opp_fw == _ST_EN_GARDE and opp_arm < 0.58 and dist < 2.55)
        if opp_bl >= 0.08 or (self._opp_parry_ema < 0.36 and not live_wall):
            att_line, zone = self._choose_open_line(opp_line, self._ex_idx)
            p, y = _sabre_target_aim(dist, my_fw, my_arm, opp_fw, att_line, zone)
            cp, cy = self._cut_wrist_cmd(att_line, p, y, my_pitch, my_arm, zone, self._ex_tick)
            fw = _FW_LUNGE if (dist <= lunge_dist and my_cd <= 0.02) else self._safe_fw(_FW_ADV, my_fw, my_x, my_vx)
            return self._pack(fw, _ARM_EXT, att_line, cp, cy)

        # c) Vs Parry Walls: Feint outside blade-contact reach (> 2.38 m), then cut straight into open line!
        att_line, zone = self._choose_open_line(opp_line, self._ex_idx + 1)
        if self._feint_ticks < 3 and dist > 2.38:
            self._feint_ticks += 1
            feint_line = _L_Q4 if att_line != _L_Q4 else _L_S6
            p, y = _sabre_target_aim(dist, my_fw, my_arm, opp_fw, feint_line, "head")
            cp, cy = _aim_wrist_cmd(feint_line, p + 0.12, y)
            fw = self._safe_fw(_FW_ADV, my_fw, my_x, my_vx)
            return self._pack(fw, _ARM_NEUT, feint_line, -0.30, 0.0)

        p, y = _sabre_target_aim(dist, my_fw, my_arm, opp_fw, att_line, zone)
        cp, cy = self._cut_wrist_cmd(att_line, p, y, my_pitch, my_arm, zone, self._ex_tick)
        fw = _FW_LUNGE if (dist <= lunge_dist and my_cd <= 0.02) else self._safe_fw(_FW_ADV, my_fw, my_x, my_vx)
        return self._pack(fw, _ARM_EXT, att_line, cp, cy)
