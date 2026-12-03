"""KoraBot — Coach Kora's Pure-Python Heuristic Olympic Sabre Bot (`sabre_v0`, blade_segments=10).

Designed specifically for Phase 7.1.2 FIE Sabre (`OBS_DIM = 51`, `weapon="sabre"`):
1. Hybrid Point-Thrust & Edge-Cut Offense:
   - Exact closed-form inverse of Sabre's upright-to-horizontal wrist pitch curve (`fencer.rs`).
   - Targets Mask/Torso/Arm via both fast straight thrusts (punishing Quinte overhead guards)
     and accelerating downward/flank edge cuts (punishing Quarte/Sixte/low guards) + stop-cuts
     to advancing preps with exposed forearms.
2. 5-Line Parry-Riposte & Second-Intention Counter-Riposte:
   - High-balance (`parry_mult == 1.0`, `ARM_NEUT`) 3D blade-tracked `Quinte (4)` overhead head
     parries and `Quarte (0)` / `Sixte (1)` directional knuckle-bow parries (`GuardBlock`),
     with instant `<160 ms` opposite-line ripostes and lunge-abort counter-parries.
3. Broken-Rhythm Box-to-Long-Attack & Online Within-Bout Adaptation:
   - Zero-Planting footwork (`0` Planting ticks), rear-OOB safety shield, zero illegal Flèche,
     and adaptive box tempos (Beat-Cut, Parry-Counter Wall, Pull-Short `AttackNo` reprise,
     High-Blade Feint-Cut, and Out-of-Measure `PointInLine` counter).
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Footwork commands (Fleche=5 is banned in Sabre and never emitted)
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4

# Arm commands
_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

# 5-line Sabre guard lines
_Q4 = 0  # Quarte  (high inside,  y=+0.02, ego z=-0.045)
_S6 = 1  # Sixte   (high outside, y=+0.02, ego z=+0.265)
_S7 = 2  # Septime (low inside,   y=-0.34, ego z=-0.055)
_O8 = 3  # Octave  (low outside,  y=-0.34, ego z=+0.285)
_K5 = 4  # Quinte  (overhead,     y=+0.36, ego z=+0.225, yaw_bias=-0.85)

_LINE_Y = (0.02, 0.02, -0.34, -0.34, 0.36)
_LINE_Z = (-0.045, 0.265, -0.055, 0.285, 0.225)
_MAX_WRIST = 0.85

# Observed FootworkState codes
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6

# RoW reason codes (round(obs[48] * 5.0))
_R_NONE = 0
_R_PIL = 1
_R_ATTACK = 2
_R_BEAT = 3
_R_PARRY = 4
_R_ATTACK_NO = 5


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _est_hip_y(fw_code: int) -> float:
    if fw_code == _ST_LUNGE_DRIVE:
        return 0.58
    if fw_code == _ST_LUNGE_HOLD:
        return 0.48
    if fw_code == _ST_RECOVERING:
        return 0.68
    if fw_code in (_ST_STEP_REACH, _ST_STEP_CLOSE):
        return 0.81
    return 0.84


def _sabre_wrist_cmd(
    line: int, arm_ext: float, pitch_rad: float, yaw_rad: float
) -> tuple[float, float]:
    """Closed-form inverse of `fencer.rs` Sabre wrist bias & upright-en-garde transition."""
    if line in (_S7, _O8):
        cp = (pitch_rad + 0.14) / _MAX_WRIST
        cy = yaw_rad / _MAX_WRIST
        return _clamp(cp, -1.0, 1.0), _clamp(cy, -1.0, 1.0)
    if line == _K5:
        cp = (pitch_rad - 0.08) / _MAX_WRIST
        cy = (yaw_rad + 0.85) / _MAX_WRIST
        return _clamp(cp, -1.0, 1.0), _clamp(cy, -1.0, 1.0)

    ext_factor = _clamp((0.82 - arm_ext) / 0.32, 0.0, 1.0)
    p_lo = -0.45 * _MAX_WRIST + 0.04
    p_hi = -0.10 * _MAX_WRIST + 0.04 + 1.24 * ext_factor
    if pitch_rad <= p_lo:
        cp = (pitch_rad - 0.04) / _MAX_WRIST
    elif pitch_rad >= p_hi:
        cp = (pitch_rad - 0.04 - 1.24 * ext_factor) / _MAX_WRIST
    else:
        slope = _MAX_WRIST + (1.24 / 0.35) * ext_factor
        cp = -0.45 + (pitch_rad - p_lo) / slope
    cy = yaw_rad / _MAX_WRIST
    return _clamp(cp, -1.0, 1.0), _clamp(cy, -1.0, 1.0)


class KoraBot(BaseFencerBot):
    """Coach Kora's deterministic pure-Python FIE Sabre bot (`sabre_v0`)."""

    name: str = "KoraBot"

    def __init__(self) -> None:
        self.reset(0, "sabre")

    def reset(self, side: int = 0, weapon: str = "sabre") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._tick = 0
        self._ex_idx = 0
        self._ex_tick = 0
        self._prev_phase = 0
        self._prev_score_diff = 0.0

        # Zero-Planting footwork reversal guard (> 0.22 s = 13.2 ticks)
        self._last_step_dir = 0
        self._rev_cd = 0

        # Online within-bout opponent modeling (EMAs & outcome tracking)
        self._exchange_start_sd = 0.0
        self._opp_rush_ema = 0.25
        self._opp_parry_ema = 0.25
        self._opp_pil_ema = 0.10
        self._opp_beat_ema = 0.15
        self._opp_quinte_ema = 0.10
        self._conceded_parry_streak = 0
        self._conceded_beat_streak = 0
        self._conceded_arm_streak = 0
        self._plan_scores: dict[str, float] = {
            "BEAT_CUT": 0.2,
            "PARRY_WALL": 0.2,
            "PULL_REPRISE": 0.1,
            "FEINT_CUT": 0.1,
        }

        self._reset_exchange_state()

    def _reset_exchange_state(self) -> None:
        self._ex_tick = 0
        self._prev_row = 0.0
        self._prev_rr = 0
        self._prev_opp_tip_y = 0.84
        self._opp_rec_ticks = 0
        self._sweep_tick = 0
        self._beat_cd = 0
        self._riposte_ticks = 0
        self._cut_ticks = 0
        self._was_parried_cd = 0
        self._saw_opp_pil = False
        self._saw_opp_parry = False
        self._saw_opp_beat = False
        self._saw_opp_rush = False
        self._saw_opp_quinte = False
        self._lunge_lock_line: int | None = None
        self._plan = self._choose_plan()

    def _choose_plan(self) -> str:
        # Opening varied rotation across Sabre pillars, then follow live within-bout plan scores!
        base = ("BEAT_CUT", "PARRY_WALL", "FEINT_CUT", "PULL_REPRISE")
        if self._ex_idx < 4:
            if self._opp_pil_ema > 0.40:
                return "BEAT_CUT"
            return base[self._ex_idx]

        # Filter out plans that are clearly losing (lost 2+ exchanges; clamp keeps 15T recovery possible)
        viable = [p for p in base if self._plan_scores.get(p, 0.0) >= -1.25]
        if not viable:
            viable = list(base)

        if self._opp_pil_ema > 0.35 and "PARRY_WALL" in viable and len(viable) > 1:
            viable = [p for p in viable if p != "PARRY_WALL"]

        # Pick best viable plan, with periodic 1-in-4 mixup among viable plans to prevent 3-for-1 loops
        best = max(viable, key=lambda p: (self._plan_scores.get(p, 0.0), -base.index(p)))
        if self._ex_idx % 4 == 3 and len(viable) > 1:
            return viable[self._ex_idx % len(viable)]
        return best

    def _on_exchange_end(self, score_delta: float, end_sep: float, end_row: float) -> None:
        a = 0.35
        self._opp_pil_ema += a * ((1.0 if self._saw_opp_pil else 0.0) - self._opp_pil_ema)
        self._opp_parry_ema += a * ((1.0 if self._saw_opp_parry else 0.0) - self._opp_parry_ema)
        self._opp_beat_ema += a * ((1.0 if self._saw_opp_beat else 0.0) - self._opp_beat_ema)
        self._opp_rush_ema += a * ((1.0 if self._saw_opp_rush else 0.0) - self._opp_rush_ema)
        self._opp_quinte_ema += a * ((1.0 if self._saw_opp_quinte else 0.0) - self._opp_quinte_ema)

        if self._plan in self._plan_scores:
            if score_delta > 1e-4:
                self._plan_scores[self._plan] = _clamp(self._plan_scores[self._plan] * 0.75 + 1.0, -2.0, 2.5)
            elif score_delta < -1e-4:
                self._plan_scores[self._plan] = _clamp(self._plan_scores[self._plan] * 0.75 - 1.0, -2.0, 2.5)

        if score_delta < -1e-4:
            if self._saw_opp_parry:
                self._conceded_parry_streak += 1
            if self._saw_opp_beat:
                self._conceded_beat_streak += 1
            if end_sep > 2.20 and end_row >= 0.0:
                self._conceded_arm_streak += 1
        elif score_delta > 1e-4:
            self._conceded_parry_streak = 0
            self._conceded_beat_streak = 0
            self._conceded_arm_streak = max(0, self._conceded_arm_streak - 1)

    def _safe_fw(self, fw: int, my_fw: int, my_x: float, my_cd: float) -> int:
        if fw == _FW_RET and my_x < -5.55:
            fw = _FW_IDLE
        if my_x < -6.05 and fw in (_FW_IDLE, _FW_RET):
            fw = _FW_ADV
        if fw == _FW_LUNGE and (my_cd > 0.01 or my_fw in (4, 5, 6, 7)):
            fw = _FW_IDLE

        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and self._last_step_dir != 0:
            self._rev_cd = 16

        if fw == _FW_ADV:
            if self._last_step_dir == -1 and (self._rev_cd > 0 or my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)):
                return _FW_IDLE
            if my_fw in (_ST_EN_GARDE, _ST_STEP_REACH, _ST_STEP_CLOSE):
                self._last_step_dir = 1
                self._rev_cd = 16
        elif fw == _FW_RET:
            if self._last_step_dir == 1 and (self._rev_cd > 0 or my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)):
                return _FW_IDLE
            if my_fw in (_ST_EN_GARDE, _ST_STEP_REACH, _ST_STEP_CLOSE):
                self._last_step_dir = -1
                self._rev_cd = 16
        return fw

    def _aim_attack(
        self,
        sep: float,
        my_fw: int,
        my_arm: float,
        opp_fw: int,
        line: int,
        zone: str,
        cut_phase: float = -1.0,
    ) -> tuple[float, float]:
        my_hip = _est_hip_y(my_fw)
        opp_hip = _est_hip_y(opp_fw)
        guard_y = my_hip + 0.50 + _LINE_Y[line]
        guard_z = _LINE_Z[line]
        dx = max(0.30, sep - 0.56 * my_arm - 0.06)

        if zone == "head":
            target_y = opp_hip + 0.66 + 0.36 * cut_phase
            target_z = 0.02 if line == _S6 else -0.02
        elif zone == "flank":
            target_y = opp_hip + 0.28
            target_z = 0.16 if line == _S6 else -0.14
        elif zone == "arm":
            dx = max(0.25, sep - 0.62 - 0.56 * my_arm)
            target_y = opp_hip + 0.44 + 0.22 * cut_phase
            target_z = -0.16
        else:  # torso thrust
            target_y = opp_hip + 0.26
            target_z = 0.0

        p_rad = _clamp(math.atan2(target_y - guard_y, dx), -0.75, 0.78)
        y_rad = _clamp(math.atan2(target_z - guard_z, dx), -0.75, 0.75)
        return _sabre_wrist_cmd(line, my_arm, p_rad, y_rad)

    def _choose_finish_line_zone(
        self, opp_line: int, opp_tip_y: float, alt: int
    ) -> tuple[int, str]:
        if opp_line == _K5 or self._opp_quinte_ema > 0.50:
            # Flat maximum-reach thrust/cut under Quinte overhead bar (stay in high lines for full reach!)
            return (_S6 if alt % 2 == 0 else _Q4), "torso"
        if opp_line == _Q4:
            return _S6, ("head" if opp_tip_y < 0.48 or alt % 2 == 0 else "flank")
        if opp_line == _S6:
            return _Q4, ("head" if opp_tip_y < 0.38 else "torso")
        return _S6, "head"

    def _parry_3d(
        self,
        obs: np.ndarray,
        my_fw: int,
        my_arm: float,
        my_line: int,
        opp_fw: int,
        opp_line: int,
        sep: float,
    ) -> tuple[int, float, float]:
        opp_mid = obs[33:36]
        opp_foible = obs[36:39]
        opp_tip_y = float(obs[40])
        pt = opp_foible if float(opp_foible[0]) > 0.14 else opp_mid
        cur_y = _LINE_Y[my_line] + float(pt[1])
        cur_z = _LINE_Z[my_line] + float(pt[2])
        d_tip_y = opp_tip_y - self._prev_opp_tip_y

        # Quinte overhead head parry ONLY against genuine high/descending head cuts
        if sep < 2.22 and ((cur_y > 0.30 and opp_tip_y > 0.24) or d_tip_y < -0.09 or (opp_fw == _ST_LUNGE_DRIVE and opp_tip_y > 0.28)):
            return _K5, 0.0, 0.0

        # Primary high-line Quarte / Sixte anchor
        if opp_line in (_S7, _O8) and cur_y < -0.22:
            line = _S7 if cur_z <= 0.04 else _O8
        else:
            line = _Q4 if cur_z <= 0.08 else _S6

        dx = max(0.24, float(pt[0]))
        dy = float(pt[1]) + (_LINE_Y[my_line] - _LINE_Y[line])
        dz = float(pt[2]) + (_LINE_Z[my_line] - _LINE_Z[line])
        if opp_fw != _ST_LUNGE_DRIVE:
            self._sweep_tick += 1
            sw = 0.085 if (self._sweep_tick % 6) < 3 else -0.04
            dz += sw if cur_z <= 0.0 else -sw
        # Adaptive high-line floor: keep Sabre parries point-up (+0.16 vs high/level lunging Sabre
        # threats, +0.08 vs level marches; allow -0.18 only vs genuinely low cuts/thrusts).
        if opp_fw == _ST_LUNGE_DRIVE and opp_tip_y >= 0.05:
            p_floor = 0.16
        elif float(pt[1]) < -0.14 and opp_tip_y < 0.05:
            p_floor = -0.18
        elif float(pt[1]) < -0.10:
            p_floor = -0.08
        else:
            p_floor = 0.08
        p_rad = _clamp(math.atan2(dy, dx), p_floor, 0.62)
        y_rad = _clamp(math.atan2(dz, dx), -0.46, 0.46)
        cp, cy = _sabre_wrist_cmd(line, my_arm, p_rad, y_rad)
        return line, cp, cy

    def _beat_blade(self, obs: np.ndarray, my_arm: float, my_line: int) -> tuple[int, float, float]:
        opp_foible = obs[36:39]
        opp_mid = obs[33:36]
        # Prefer foible (3/4) when outside guard; in upright Sabre en-garde, mid/foible sits higher (+y)
        pt = opp_foible if float(opp_foible[0]) > 0.14 else opp_mid
        cur_z = _LINE_Z[my_line] + float(pt[2])
        line = _Q4 if cur_z <= 0.06 else _S6
        dx = max(0.26, float(pt[0]))
        dy = float(pt[1]) + (_LINE_Y[my_line] - _LINE_Y[line])
        dz = float(pt[2]) + (_LINE_Z[my_line] - _LINE_Z[line])
        dz += 0.12 if cur_z <= 0.06 else -0.12
        # Sabre blades can be upright (dy up to +0.80 rad); allow full upward pitch tracking!
        p_rad = _clamp(math.atan2(dy, dx), -0.30, 0.78)
        y_rad = _clamp(math.atan2(dz, dx), -0.52, 0.52)
        cp, cy = _sabre_wrist_cmd(line, my_arm, p_rad, y_rad)
        return line, cp, cy

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1
        if self._rev_cd > 0:
            self._rev_cd -= 1
        if self._beat_cd > 0:
            self._beat_cd -= 1
        if self._was_parried_cd > 0:
            self._was_parried_cd -= 1

        phase = int(round(float(obs[47]) * 4.0))
        sd = float(obs[46])
        sep = float(obs[0]) * 7.0
        row = float(obs[43])

        if self._prev_phase in (2, 3) and phase == 0:
            if self._prev_phase == 2:
                self._on_exchange_end(sd - self._exchange_start_sd, sep, self._prev_row)
                self._ex_idx += 1
            self._exchange_start_sd = sd
            self._last_step_dir = 0
            self._rev_cd = 0
            self._reset_exchange_state()
        else:
            self._ex_tick += 1

        self._prev_phase = phase
        self._prev_score_diff = sd

        if phase in (2, 3, 4):
            self._prev_row = 0.0
            return np.array([_FW_IDLE, _ARM_NEUT, _Q4, 0.0, 0.0], dtype=np.float32)

        closing = float(obs[1]) * 5.0
        my_x = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))
        opp_vx = my_vx - closing

        reason = int(round(float(obs[48]) * 5.0))
        my_bl = float(obs[49])
        opp_bl = float(obs[50])
        opp_tip_y = float(obs[40])
        opp_foible_x = float(obs[36])
        clock_norm = float(obs[45])

        if opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING):
            self._opp_rec_ticks += 1
        else:
            self._opp_rec_ticks = 0

        if reason == _R_PIL and row < -0.5:
            self._saw_opp_pil = True
        if reason == _R_PARRY and row < -0.5:
            self._saw_opp_parry = True
            if self._prev_row >= -0.5:
                self._was_parried_cd = 16
        elif row > 0.5:
            self._was_parried_cd = 0
        if reason == _R_BEAT and row < -0.5:
            self._saw_opp_beat = True
        if self._ex_tick <= 18 and (
            opp_fw == _ST_LUNGE_DRIVE
            or opp_vx < -0.75
            or (opp_vx < -0.45 and opp_arm > 0.70)
        ):
            self._saw_opp_rush = True
        if opp_line == _K5:
            self._saw_opp_quinte = True

        fw = _FW_IDLE
        arm = _ARM_NEUT
        line = _Q4
        cp, cy = 0.0, 0.0

        # 1. Active Lunge / Hold completion (with second-intention counter-parry abort!)
        if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD):
            if row < -0.5 and (reason == _R_PARRY or my_bl > 0.16):
                fw = _FW_REC
                arm = _ARM_NEUT
                line, cp, cy = self._parry_3d(obs, my_fw, my_arm, my_line, opp_fw, opp_line, sep)
            else:
                arm = _ARM_EXT
                self._cut_ticks += 1
                if self._lunge_lock_line is not None and self._cut_ticks > 2:
                    line = self._lunge_lock_line
                    zone = "torso" if opp_line == _K5 else ("flank" if opp_line == _Q4 else "head")
                else:
                    line, zone = self._choose_finish_line_zone(opp_line, opp_tip_y, self._ex_idx)
                    self._lunge_lock_line = line
                cp, cy = self._aim_attack(sep, my_fw, my_arm, opp_fw, line, zone, -1.0)
                fw = _FW_LUNGE if (my_fw == _ST_LUNGE_DRIVE and sep > 1.38) else _FW_REC

        # 2. Earned ParryRiposte -> immediate crisp riposte (<160 ms timeout!)
        elif row > 0.5 and reason == _R_PARRY:
            self._riposte_ticks += 1
            arm = _ARM_EXT
            line = _S6 if my_line in (_Q4, _K5, _S7) else _Q4
            if opp_line == _K5:
                zone = "torso"
            elif line == _S6 and opp_line == _Q4:
                zone = "flank" if self._ex_idx % 2 == 1 else "head"
            else:
                zone = "head"
            fw = _FW_LUNGE if sep <= 2.30 else _FW_ADV
            cp, cy = self._aim_attack(sep, my_fw, my_arm, opp_fw, line, zone, -1.0)
            self._cut_ticks = 0
            self._lunge_lock_line = line

        # 3. Defensive 5-line Parry Wall (NEVER drop an earned row > 0.25 attack on opp counter-lunge!)
        elif (
            (
                row < -0.5
                and reason != _R_PIL
                and sep < 2.38
                and (
                    self._ex_tick <= 42
                    or reason == _R_PARRY
                    or opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE, _ST_LUNGE_DRIVE)
                    or opp_arm >= 0.58
                )
            )
            or (opp_fw == _ST_LUNGE_DRIVE and sep < 2.30 and row < 0.25)
        ):
            arm = _ARM_NEUT
            line, cp, cy = self._parry_3d(obs, my_fw, my_arm, my_line, opp_fw, opp_line, sep)
            fw = _FW_RET if (sep < 1.92 and opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE, _ST_LUNGE_DRIVE)) else _FW_IDLE

        # 4. Reprise on AttackNo / Opp Recovery / Opp Bind Loss / BeatAttack
        elif (
            reason == _R_ATTACK_NO
            or self._opp_rec_ticks >= 5
            or (opp_bl > 0.13 and sep < 2.48)
            or (row > 0.5 and reason == _R_BEAT)
        ):
            arm = _ARM_EXT
            line, zone = self._choose_finish_line_zone(opp_line, opp_tip_y, self._ex_idx + 1)
            fw = _FW_LUNGE if sep <= 2.28 else _FW_ADV
            cp, cy = self._aim_attack(sep, my_fw, my_arm, opp_fw, line, zone, -1.0)
            self._cut_ticks = 0
            self._lunge_lock_line = None

        # 5. Stop-Cut in Preparation ONLY vs actively advancing opp with exposed arm (NOT vs PiL!)
        elif (
            opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)
            and opp_vx < -0.25
            and 0.60 <= opp_arm <= 0.88
            and row >= 0.0
            and 1.95 <= sep <= 2.45
            and self._conceded_arm_streak == 0
        ):
            arm = _ARM_EXT
            line = _Q4 if opp_line == _S6 else _S6
            fw = _FW_LUNGE if sep <= 2.35 else _FW_ADV
            cp, cy = self._aim_attack(sep, my_fw, my_arm, opp_fw, line, "arm", -1.0)
            self._cut_ticks = 0
            self._lunge_lock_line = None

        # 6. Offensive / Box Plan Execution
        else:
            self._lunge_lock_line = None
            plan = self._plan
            if sd < -1e-4 and clock_norm < 0.25 and plan in ("PARRY_WALL", "PULL_REPRISE", "PIL_TRAP"):
                plan = "BEAT_CUT"

            if plan == "PARRY_WALL":
                # Invite opponent into 2.45 m with balanced ARM_NEUT wall -> ParryRiposte!
                # Break any passive standoff (> 42 ticks at any distance) via Beat-Attack!
                if self._ex_tick > 42:
                    arm = _ARM_EXT
                    if 2.18 < sep < 2.75 and opp_foible_x > 0.14:
                        fw = _FW_ADV
                        line, cp, cy = self._beat_blade(obs, my_arm, my_line)
                    elif sep <= 2.18:
                        fw = _FW_LUNGE
                        line, zone = self._choose_finish_line_zone(opp_line, opp_tip_y, self._ex_idx)
                        cp, cy = self._aim_attack(sep, my_fw, my_arm, opp_fw, line, zone, -1.0)
                    else:
                        fw = _FW_ADV
                        line = _S6
                        cp, cy = _sabre_wrist_cmd(line, my_arm, 0.72, 0.0)
                elif sep < 2.45:
                    arm = _ARM_NEUT
                    line, cp, cy = self._parry_3d(obs, my_fw, my_arm, my_line, opp_fw, opp_line, sep)
                    fw = _FW_RET if (sep < 1.95 and opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE, _ST_LUNGE_DRIVE)) else _FW_IDLE
                else:
                    arm = _ARM_NEUT
                    line = _Q4
                    cp, cy = _sabre_wrist_cmd(line, my_arm, 0.25, 0.0)
                    fw = _FW_ADV if sep > 2.68 else (_FW_RET if sep < 2.35 else _FW_IDLE)

            elif plan == "PIL_TRAP":
                arm = _ARM_EXT
                line = _Q4
                if self._ex_tick > 40 and sep >= 2.20:
                    fw = _FW_ADV
                    line, cp, cy = self._beat_blade(obs, my_arm, my_line)
                else:
                    fw = _FW_RET if (sep < 2.95 and opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)) else _FW_IDLE
                    cp, cy = self._aim_attack(sep, my_fw, my_arm, opp_fw, line, "torso", 0.0)

            elif plan == "PULL_REPRISE":
                if self._ex_tick > 36:
                    arm = _ARM_EXT
                    line, zone = self._choose_finish_line_zone(opp_line, opp_tip_y, self._ex_idx)
                    fw = _FW_LUNGE if sep <= 2.28 else _FW_ADV
                    cp, cy = self._aim_attack(sep, my_fw, my_arm, opp_fw, line, zone, -1.0)
                else:
                    fw = _FW_RET if sep < 2.45 else _FW_IDLE
                    arm = _ARM_NEUT
                    line, cp, cy = self._parry_3d(obs, my_fw, my_arm, my_line, opp_fw, opp_line, sep)

            elif plan == "FEINT_CUT":
                # Broken-rhythm stealth advance -> micro-hesitation (<160ms!) -> beat or head cut!
                if self._ex_tick < 4:
                    arm = _ARM_NEUT
                    fw = _FW_ADV
                    line = _Q4
                elif 10 <= self._ex_tick <= 13 and sep > 2.25:
                    arm = _ARM_EXT
                    fw = _FW_IDLE
                    line = _Q4
                    cp, cy = _sabre_wrist_cmd(line, my_arm, 0.68, 0.0)
                elif 2.18 < sep < 2.68 and opp_foible_x > 0.14 and self._beat_cd == 0 and (reason == _R_PIL or opp_arm > 0.52 or opp_fw == _ST_EN_GARDE):
                    arm = _ARM_EXT
                    fw = _FW_ADV
                    line, cp, cy = self._beat_blade(obs, my_arm, my_line)
                    if opp_bl > 0.12 or reason == _R_BEAT:
                        self._beat_cd = 10
                elif sep <= 2.18:
                    arm = _ARM_EXT
                    line, zone = self._choose_finish_line_zone(opp_line, opp_tip_y, self._ex_idx)
                    fw = _FW_LUNGE
                    cp, cy = self._aim_attack(sep, my_fw, my_arm, opp_fw, line, zone, -1.0)
                    self._cut_ticks = 0
                else:
                    arm = _ARM_EXT
                    line = _S6
                    fw = _FW_ADV
                    cp, cy = _sabre_wrist_cmd(line, my_arm, 0.72, 0.0)

            else:  # BEAT_CUT
                # Keep forearm protected until < 2.55 m if opponent has been arm-sniping us
                if sep > 2.55 and self._conceded_arm_streak >= 1:
                    arm = _ARM_NEUT
                    line = _S6
                    fw = _FW_ADV
                    cp, cy = 0.0, 0.0
                elif 2.18 < sep < 2.68 and opp_foible_x > 0.14 and self._beat_cd == 0 and (reason == _R_PIL or opp_arm > 0.55 or opp_fw == _ST_EN_GARDE):
                    arm = _ARM_EXT
                    fw = _FW_ADV
                    line, cp, cy = self._beat_blade(obs, my_arm, my_line)
                    if opp_bl > 0.12 or reason == _R_BEAT:
                        self._beat_cd = 10
                elif sep <= 2.18:
                    arm = _ARM_EXT
                    line, zone = self._choose_finish_line_zone(opp_line, opp_tip_y, self._ex_idx)
                    fw = _FW_LUNGE
                    cp, cy = self._aim_attack(sep, my_fw, my_arm, opp_fw, line, zone, -1.0)
                    self._cut_ticks = 0
                else:
                    arm = _ARM_EXT
                    line = _S6
                    fw = _FW_ADV
                    cp, cy = _sabre_wrist_cmd(line, my_arm, 0.72, 0.0)

        self._prev_opp_tip_y = opp_tip_y
        self._prev_row = row
        self._prev_rr = reason
        if fw == _FW_ADV and sep <= 1.85:
            fw = _FW_IDLE
        fw = self._safe_fw(fw, my_fw, my_x, my_cd)
        if not (math.isfinite(cp) and math.isfinite(cy)):
            cp, cy = 0.0, 0.0
        return np.array([float(fw), float(arm), float(line), float(cp), float(cy)], dtype=np.float32)
