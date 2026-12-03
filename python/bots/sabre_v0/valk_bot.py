"""ValkBot — Coach Valk's Pure-Heuristic Olympic FIE Sabre Bot (`sabre_v0`, 10-segment v1 physics).

Synthesizes three FIE Sabre tactical pillars for Phase 7.1.2 (`OBS_DIM = 51`, `170 ms` lockout,
above-waist cut+thrust target, upright en-garde, sideways flex, `Quinte` overhead parry,
blade-locked directional finger guard, `120 ms` S2000 anti-whip-over, and banned `Fleche`):

1. 3-Line Sabre Parry Fortress (`Quarte 4` / `Sixte 6` / `Quinte 5`) + Finger Guard + S2000 Riposte:
   - Uses chest-plane `in_pitch` (`[-0.45, -0.29]`) in `Quarte`/`Sixte` so the forte sits in the
     active horizontal/chest parry plane rather than pointing upright or downward, while snapping
     `Quinte (4)` overhead against descending head cuts (with anti-feint distance gating so early
     head feints do not pull the guard prematurely off the flank).
   - Converts `ParryRiposte` (`obs[48] == 0.8`) immediately inside the `120 ms` S2000 anti-whip-over
     window and exploits `AttackNo` (`obs[48] == 1.0`) / `LungeHold` / `Recovering` reprises.

2. Sabre Box Tempo & Long-March Compound Feint (`Head -> Flank/Arm/Mask` + `BeatAttack`):
   - Staggers off-the-line cadence (`0/3/6` ticks) to avoid `60 ms` simultaneous collisions, holds
     broken-tempo forward threat inside the `160 ms` hesitation budget, beats passive/extended
     blades via 3D `obs[36:39]` sweeps (`obs[50]` `opp_bind_loss`), and executes compound head
     feints to draw `Quinte (4)` before cutting down into open flank/arm/chest targets.

3. Out-of-Measure Sabre `PointInLine` (`>= 2.80 m`, `0.150 s`) & Dérobement:
   - Selectively establishes `PointInLine` (`obs[48] == 0.2`) off the line when viable against
     rushers, deceives beat attempts with `Quarte <-> Sixte` dérobements inside `±0.36 rad`, and
     permanently demotes `PiL` if `opp_beat_pil_ema` rises.

Pure Python deterministic heuristic ONLY (`math`, `numpy`, `bots.base`). Zero ML/RL, zero NaNs.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade,obs,rules/{foil,sabre}}.rs
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4

_ARM_NEUT = 0
_ARM_EXT = 1

_L_Q4 = 0  # High inside   (y=+0.02, z=-0.045)
_L_S6 = 1  # High outside  (y=+0.02, z=+0.265)
_L_S7 = 2  # Low inside    (y=-0.34, z=-0.055)
_L_O8 = 3  # Low outside   (y=-0.34, z=+0.285)
_L_Q5 = 4  # Overhead bar  (y=+0.36, z=+0.245, yaw_bias=-0.85, shields top)

_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6

_R_NONE = 0
_R_PIL = 1
_R_ATTACK = 2
_R_BEAT = 3
_R_PARRY = 4
_R_ATTACK_NO = 5

_MAX_PITCH = 0.85
_MAX_YAW = 0.85
_LINE_Y = (0.02, 0.02, -0.34, -0.34, 0.36)
_LINE_Z = (-0.045, 0.265, -0.055, 0.285, 0.245)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _est_hip_y(fw: int) -> float:
    if fw == _ST_LUNGE_DRIVE:
        return 0.58
    if fw == _ST_LUNGE_HOLD:
        return 0.48
    if fw == _ST_RECOVERING:
        return 0.68
    if fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
        return 0.81
    return 0.84


def _aim_wrist(line: int, pitch_rad: float, yaw_rad: float) -> tuple[float, float]:
    """Maps desired world-ego blade orientation (rad) into normalized [-1, 1] wrist command."""
    if line == _L_Q5:
        p = _clamp((pitch_rad - 0.08) / _MAX_PITCH, -1.0, 1.0)
        y = _clamp((yaw_rad + 0.85) / _MAX_YAW, -1.0, 1.0)
        return p, y
    bias = -0.14 if line in (_L_S7, _L_O8) else 0.04
    p = _clamp((pitch_rad - bias) / _MAX_PITCH, -1.0, 1.0)
    y = _clamp(yaw_rad / _MAX_YAW, -1.0, 1.0)
    return p, y


def _target_aim(
    dist: float,
    my_fw: int,
    my_arm: float,
    opp_fw: int,
    line: int,
    target_zone: str = "chest",
) -> tuple[float, float]:
    """Computes blade angles (rad) to strike above-waist Sabre targets (mask/chest/flank/arm)."""
    my_hip = _est_hip_y(my_fw)
    opp_hip = _est_hip_y(opp_fw)
    guard_y = my_hip + 0.50 + _LINE_Y[line]

    if target_zone == "mask":
        target_y = opp_hip + 0.70
        target_z = 0.00
        dx = max(0.30, dist - 0.56 * my_arm - 0.04)
    elif target_zone == "arm":
        target_y = opp_hip + 0.40
        target_z = 0.14
        dx = max(0.25, dist - 0.56 * my_arm - 0.48)
    elif target_zone == "flank":
        target_y = opp_hip + 0.24
        target_z = 0.12
        dx = max(0.30, dist - 0.56 * my_arm - 0.06)
    else:
        target_y = opp_hip + 0.30
        target_z = -0.02
        dx = max(0.30, dist - 0.56 * my_arm - 0.06)

    dy = target_y - guard_y
    dz = target_z - _LINE_Z[line]
    pitch = _clamp(math.atan2(dy, dx), -0.65, 0.55)
    yaw = _clamp(math.atan2(dz, dx), -0.65, 0.65)
    return pitch, yaw


class ValkBot(BaseFencerBot):
    """Coach Valk's deterministic pure-heuristic Olympic FIE Sabre Bot (`sabre_v0`)."""

    name: str = "ValkBot"

    def __init__(self) -> None:
        self.reset(0, "sabre")

    def reset(self, side: int = 0, weapon: str = "sabre") -> None:
        self.side = int(side)
        self.weapon = str(weapon)
        self.tick = 0
        self.ex_idx = 0
        self.ex_tick = 0
        self.prev_phase = 0
        self.prev_row = 0.0
        self.prev_rr = 0
        self.prev_score_diff = 0.0

        # Zero-Planting reversal tracking
        self._rev_dir = 0
        self._rev_mem = 0

        # Per-phrase telemetry
        self._prev_opp_tip: np.ndarray | None = None
        self._opp_rec_ticks = 0
        self._lunge_ticks = 0
        self._lunge_lock: tuple[int, str] | None = None

        # Online opponent adaptation EMAs
        self.opp_pil_ema = 0.0
        self.opp_beat_pil_ema = 0.0
        self.opp_parry_ema = 0.0
        self.opp_rush_ema = 0.30
        self.opp_q5_ema = 0.0
        self.opp_retreat_ema = 0.0

        self._saw_opp_pil = False
        self._saw_opp_parry = False
        self._saw_opp_rush = False
        self._saw_opp_q5 = False
        self._saw_opp_retreat = False
        self._pil_beaten = False
        self._pil_beat_losses = 0
        self._pil_lost_phrase = False
        self._derobe_ticks = 0
        self._derobe_line = _L_S6

        self._consec_losses = 0
        self._parry_loss_count = 0
        self._phrase_last_neg_reason = _R_NONE
        self._phrase_start_score_diff = 0.0
        self._plan = "PARRY_WALL"
        self._finish_pref = 0

    def _select_plan(self, score_diff: float, clock_norm: float) -> str:
        if score_diff < -0.5 and clock_norm < 0.30:
            return "BOX_MARCH"

        pil_viable = (
            self._pil_beat_losses == 0
            and self.opp_beat_pil_ema < 0.22
            and self._parry_loss_count < 2
        )

        if self.opp_pil_ema > 0.35:
            return "BOX_MARCH"

        # Passive / retreat Quinte-Quarte wall (e.g., ZephBot) -> pressure with BOX_MARCH
        if self.opp_rush_ema < 0.18 and self.opp_q5_ema > 0.25 and self._parry_loss_count < 2:
            return "BOX_MARCH" if (self.ex_idx % 4 != 3) else "PARRY_WALL"

        if self.opp_parry_ema > 0.32 or self._parry_loss_count >= 2:
            if pil_viable and (self.ex_idx % 4 == 2):
                return "PIL_TRAP"
            return "PARRY_WALL" if (self.ex_idx % 4 != 3) else "BOX_MARCH"

        if self.opp_rush_ema > 0.40:
            r = self.ex_idx % 5
            if r in (0, 2, 4):
                return "PARRY_WALL"
            if r == 1 and pil_viable:
                return "PIL_TRAP"
            return "BOX_MARCH"

        r = self.ex_idx % 4
        if r in (0, 2):
            return "PARRY_WALL"
        if r == 1:
            return "BOX_MARCH"
        return "PIL_TRAP" if pil_viable else "PARRY_WALL"

    def _select_parry(self, st: dict) -> tuple[int, float, float]:
        tip_y = st["opp_tip_ego_y"]
        fy = st["opp_f_ego_y"]
        vy = float(st["opp_tip_vel"][1])
        vz = float(st["opp_tip_vel"][2])
        dist = st["dist"]
        my_line = st["my_line"]

        ref = st["opp_foible"] if float(st["opp_foible"][0]) > 0.14 else st["opp_mid"]
        ref_x = max(0.32, float(ref[0]))
        ref_y_ego = float(ref[1]) + _LINE_Y[my_line]
        ref_z_ego = float(ref[2]) + _LINE_Z[my_line]

        # Quinte (4) overhead parry with anti-feint range/velocity gating
        in_cut_range = dist <= 2.24 or st["opp_fw"] == _ST_LUNGE_DRIVE or vy < -0.65
        if in_cut_range and (tip_y > 0.24 or fy > 0.20 or (vy < -0.90 and tip_y > 0.06)):
            return _L_Q5, 0.12, -0.05

        proj_z = ref_z_ego + 0.03 * vz
        p_line = _L_Q4 if proj_z < 0.08 else _L_S6

        # Chest-plane horizontal-able parry in Quarte/Sixte ARM_NEUT
        desired_pitch = _clamp(math.atan2(ref_y_ego - _LINE_Y[p_line], ref_x), -0.25, 0.30)
        p_cmd = _clamp(-0.37 + desired_pitch * 0.26, -0.45, -0.29)

        desired_yaw = _clamp(math.atan2(ref_z_ego - _LINE_Z[p_line], ref_x), -0.45, 0.45)
        sweep = 0.11 if ((self.ex_tick // 4) % 2 == 0) else -0.11
        if st["opp_fw"] == _ST_LUNGE_DRIVE:
            sweep = 0.0
        y_cmd = _clamp(desired_yaw / _MAX_YAW + sweep, -0.55, 0.55)
        return p_line, p_cmd, y_cmd

    def _riposte_target(self, st: dict) -> tuple[int, str]:
        opp_line = st["opp_line"]
        if opp_line == _L_Q5 or self.opp_q5_ema > 0.35:
            return _L_S6, ("flank" if st["dist"] <= 2.08 else "arm")
        if opp_line in (_L_Q4, _L_S7):
            return _L_S6, ("arm" if st["dist"] > 2.02 else "flank")
        return _L_Q4, ("mask" if (self._finish_pref % 2 == 0) else "chest")

    def _finish_cut_cmd(self, st: dict, r_line: int, tgt: str, is_riposte: bool = False) -> tuple[float, float]:
        p_rad, y_rad = _target_aim(st["dist"], st["my_fw"], st["my_arm"], st["opp_fw"], r_line, tgt)
        if tgt in ("flank", "arm", "mask"):
            if not is_riposte and self._lunge_ticks <= 2:
                p_rad = _clamp(p_rad + 0.06, -0.45, 0.40)
            else:
                p_rad = _clamp(p_rad - 0.15, -0.58, 0.30)
        p_cmd, y_cmd = _aim_wrist(r_line, p_rad, y_rad)
        if is_riposte:
            y_cmd = _clamp(y_cmd, -0.36, 0.36)
        return p_cmd, y_cmd

    def _safe_fw(self, fw: int, my_x: float) -> int:
        if fw == _FW_RET and my_x <= -5.85:
            fw = _FW_IDLE
        if fw == _FW_ADV and self._rev_dir == -1 and self._rev_mem > 0:
            fw = _FW_IDLE
        elif fw == _FW_RET and self._rev_dir == 1 and self._rev_mem > 0:
            fw = _FW_IDLE
        if fw == _FW_ADV:
            self._rev_dir = 1
            self._rev_mem = 16
        elif fw == _FW_RET:
            self._rev_dir = -1
            self._rev_mem = 16
        return fw

    def _pack(self, st: dict, fw: int, arm: int, line: int, pitch_cmd: float, yaw_cmd: float) -> dict[str, float | int]:
        fw = self._safe_fw(fw, st["my_x"])
        self.prev_phase = st["phase"]
        self.prev_row = st["row"]
        self.prev_rr = st["rr"]
        self.prev_score_diff = st["score_diff"]
        p_out = _clamp(pitch_cmd, -1.0, 1.0)
        y_out = _clamp(yaw_cmd, -1.0, 1.0)
        if not math.isfinite(p_out):
            p_out = 0.0
        if not math.isfinite(y_out):
            y_out = 0.0
        return {
            "footwork": int(fw),
            "arm": int(arm),
            "line": int(line),
            "wrist_pitch": float(p_out),
            "wrist_yaw": float(y_out),
        }

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self.tick += 1
        dist = float(obs[0]) * 7.0
        rel_vel = float(obs[1]) * 5.0
        my_x = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = _clamp(int(round(float(obs[8]) * 3.0)), 0, 4)
        my_line = int(my_line)
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(_clamp(int(round(float(obs[13]) * 3.0)), 0, 4))
        my_pitch = float(obs[14])
        my_yaw = float(obs[15])
        row = float(obs[43])
        clock_norm = float(obs[45])
        score_diff = float(obs[46]) * 15.0
        phase = int(round(float(obs[47]) * 4.0))
        rr = int(round(float(obs[48]) * 5.0))
        my_bl = float(obs[49])
        opp_bl = float(obs[50])

        if phase == 0 and self.prev_phase != 0:
            self.ex_idx += 1
            self.ex_tick = 0
            self._rev_dir = 0
            self._rev_mem = 0
            self._prev_opp_tip = None
            self._opp_rec_ticks = 0
            self._lunge_ticks = 0
            self._lunge_lock = None

        if phase == 0:
            self.ex_tick += 1

        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if my_vx > 0.15:
                self._rev_dir = 1
                self._rev_mem = 16
            elif my_vx < -0.15:
                self._rev_dir = -1
                self._rev_mem = 16
        elif self._rev_mem > 0:
            self._rev_mem -= 1

        self._opp_rec_ticks = self._opp_rec_ticks + 1 if opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING) else 0
        self._lunge_ticks = self._lunge_ticks + 1 if my_fw == _ST_LUNGE_DRIVE else 0

        opp_mid = np.array(obs[33:36], dtype=np.float64)
        opp_foible = np.array(obs[36:39], dtype=np.float64)
        opp_tip = np.array(obs[39:42], dtype=np.float64)
        if self._prev_opp_tip is None:
            opp_tip_vel = np.zeros(3, dtype=np.float64)
        else:
            opp_tip_vel = (opp_tip - self._prev_opp_tip) * 60.0
        self._prev_opp_tip = opp_tip.copy()

        st = {
            "dist": dist,
            "rel_vel": rel_vel,
            "my_x": my_x,
            "my_fw": my_fw,
            "my_cd": my_cd,
            "my_arm": my_arm,
            "my_line": my_line,
            "opp_fw": opp_fw,
            "opp_arm": opp_arm,
            "opp_line": opp_line,
            "my_pitch": my_pitch,
            "my_yaw": my_yaw,
            "row": row,
            "rr": rr,
            "my_bl": my_bl,
            "opp_bl": opp_bl,
            "phase": phase,
            "score_diff": score_diff,
            "opp_mid": opp_mid,
            "opp_foible": opp_foible,
            "opp_tip": opp_tip,
            "opp_tip_vel": opp_tip_vel,
            "opp_tip_ego_y": float(opp_tip[1]) + _LINE_Y[my_line],
            "opp_tip_ego_z": float(opp_tip[2]) + _LINE_Z[my_line],
            "opp_f_ego_y": float(opp_foible[1]) + _LINE_Y[my_line],
            "opp_f_ego_z": float(opp_foible[2]) + _LINE_Z[my_line],
        }

        if phase == 0 and self.ex_tick == 1:
            if self.ex_idx > 0:
                if score_diff < self._phrase_start_score_diff - 0.5:
                    self._consec_losses += 1
                    if self._phrase_last_neg_reason == _R_PARRY:
                        self._parry_loss_count += 1
                    if self._pil_beaten:
                        self._pil_beat_losses += 1
                    self._finish_pref = (self._finish_pref + 1) % 4
                elif score_diff > self._phrase_start_score_diff + 0.5:
                    self._consec_losses = 0

                self.opp_pil_ema = 0.70 * self.opp_pil_ema + 0.30 * (1.0 if self._saw_opp_pil else 0.0)
                self.opp_parry_ema = 0.70 * self.opp_parry_ema + 0.30 * (1.0 if self._saw_opp_parry else 0.0)
                self.opp_rush_ema = 0.70 * self.opp_rush_ema + 0.30 * (1.0 if self._saw_opp_rush else 0.0)
                self.opp_q5_ema = 0.70 * self.opp_q5_ema + 0.30 * (1.0 if self._saw_opp_q5 else 0.0)
                self.opp_retreat_ema = 0.70 * self.opp_retreat_ema + 0.30 * (1.0 if self._saw_opp_retreat else 0.0)
                if self._plan == "PIL_TRAP":
                    self.opp_beat_pil_ema = 0.65 * self.opp_beat_pil_ema + 0.35 * (1.0 if self._pil_beaten else 0.0)

            self._phrase_start_score_diff = score_diff
            self._saw_opp_pil = False
            self._saw_opp_parry = False
            self._saw_opp_rush = False
            self._saw_opp_q5 = False
            self._saw_opp_retreat = False
            self._pil_beaten = False
            self._pil_lost_phrase = False
            self._derobe_ticks = 0
            self._lunge_lock = None
            self._phrase_last_neg_reason = _R_NONE
            self._plan = self._select_plan(score_diff, clock_norm)

        if phase == 0:
            if row < -0.5:
                self._phrase_last_neg_reason = rr
                if rr == _R_PIL:
                    self._saw_opp_pil = True
                if rr == _R_PARRY:
                    self._saw_opp_parry = True
            if self.ex_tick <= 18 and rel_vel > 1.2:
                self._saw_opp_rush = True
            if opp_fw == _ST_EN_GARDE and opp_arm < 0.52 and dist < 2.55:
                self._saw_opp_parry = True
            if opp_line == _L_Q5 and opp_arm < 0.55:
                self._saw_opp_q5 = True
            if opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and rel_vel < -0.35 and dist < 3.10:
                self._saw_opp_retreat = True
            if self.prev_rr == _R_PIL and rr in (_R_BEAT, _R_PARRY) and row < -0.5:
                self._pil_beaten = True
                self._pil_lost_phrase = True

        if my_fw != _ST_LUNGE_DRIVE:
            self._lunge_lock = None

        # 0. Immediate LungeHold recovery
        if my_fw == _ST_LUNGE_HOLD:
            return self._pack(st, _FW_REC, _ARM_NEUT, _L_Q4, -0.36, 0.0)

        # 0b. Hold active LungeDrive to full depth with locked line (unless parried)
        if my_fw == _ST_LUNGE_DRIVE and not (row < -0.5 and rr == _R_PARRY) and my_bl < 0.14:
            if self._lunge_lock is None:
                self._lunge_lock = self._riposte_target(st)
            l_line, l_tgt = self._lunge_lock
            p_cmd, y_cmd = self._finish_cut_cmd(st, l_line, l_tgt, is_riposte=(rr == _R_PARRY))
            return self._pack(st, _FW_LUNGE, _ARM_EXT, l_line, p_cmd, y_cmd)

        # 1. Earned ParryRiposte -> S2000 anti-whip-over riposte (center Quinte yaw before lunging!)
        if row > 0.5 and rr == _R_PARRY:
            r_line, tgt = self._riposte_target(st)
            p_cmd, y_cmd = self._finish_cut_cmd(st, r_line, tgt, is_riposte=True)
            if my_pitch > 0.55 or abs(my_yaw) > 0.42:
                return self._pack(st, _FW_ADV, _ARM_EXT, r_line, -0.50 if my_pitch > 0.55 else p_cmd, y_cmd)
            if dist <= 2.15 and my_cd <= 0.0:
                self._lunge_lock = (r_line, tgt)
                return self._pack(st, _FW_LUNGE, _ARM_EXT, r_line, p_cmd, y_cmd)
            return self._pack(st, _FW_ADV, _ARM_EXT, r_line, p_cmd, y_cmd)

        # 2. AttackNo / Opponent missed LungeHold / Recovering -> Reprise
        if (rr == _R_ATTACK_NO or (opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING) and self._opp_rec_ticks >= 4)) and row >= -0.1:
            r_line, tgt = self._riposte_target(st)
            if opp_fw == _ST_LUNGE_HOLD:
                tgt = "mask"
            p_cmd, y_cmd = self._finish_cut_cmd(st, r_line, tgt, is_riposte=True)
            if abs(my_yaw) > 0.42:
                return self._pack(st, _FW_ADV, _ARM_EXT, r_line, p_cmd, y_cmd)
            if dist <= 2.15 and my_cd <= 0.0:
                self._lunge_lock = (r_line, tgt)
                return self._pack(st, _FW_LUNGE, _ARM_EXT, r_line, p_cmd, y_cmd)
            return self._pack(st, _FW_ADV, _ARM_EXT, r_line, p_cmd, y_cmd)

        # 3. Exploit BeatAttack or opp_bind_loss immediately -> opposite-line lunge cut
        if opp_bl > 0.08 or (row > 0.5 and rr == _R_BEAT):
            r_line, tgt = self._riposte_target(st)
            p_cmd, y_cmd = self._finish_cut_cmd(st, r_line, tgt, is_riposte=True)
            if dist <= 2.15 and my_cd <= 0.0:
                self._lunge_lock = (r_line, tgt)
                return self._pack(st, _FW_LUNGE, _ARM_EXT, r_line, p_cmd, y_cmd)
            return self._pack(st, _FW_ADV, _ARM_EXT, r_line, p_cmd, y_cmd)

        # 4. Defend ONLY if we do not hold RoW (never retreat off an earned ParryRiposte!)
        if (row <= 0.5 and my_bl > 0.13) or (row < -0.5 and rr == _R_PARRY):
            line, p_cmd, y_cmd = self._select_parry(st)
            fw = _FW_RET if (dist > 1.82 and my_x > -5.50) else _FW_IDLE
            return self._pack(st, fw, _ARM_NEUT, line, p_cmd, y_cmd)

        # 5. MODE: PIL_TRAP (Out-of-measure PointInLine >= 2.80 m, 0.150 s + Dérobement)
        if self._plan == "PIL_TRAP" and not self._pil_lost_phrase:
            if self.ex_tick > 42 and dist > 2.15:
                self._plan = "BOX_MARCH"
            else:
                foible_x = float(opp_foible[0])
                fz = st["opp_f_ego_z"]
                fy = st["opp_f_ego_y"]
                beat_threat = (
                    dist < 2.75
                    and foible_x < 0.78
                    and abs(fy) < 0.34
                    and abs(fz - _LINE_Z[my_line]) < 0.28
                )
                if beat_threat and self._derobe_ticks == 0:
                    self._derobe_ticks = 9
                    self._derobe_line = _L_S6 if my_line == _L_Q4 else _L_Q4

                if self._derobe_ticks > 0:
                    self._derobe_ticks -= 1
                    pil_line = self._derobe_line
                else:
                    pil_line = _L_Q4 if ((self.ex_idx + self._finish_pref) % 2 == 0) else _L_S6

                p_rad, y_rad = _target_aim(dist, my_fw, my_arm, opp_fw, pil_line, "chest")
                p_rad = _clamp(p_rad, -0.34, 0.34)
                y_rad = _clamp(y_rad, -0.36, 0.36)
                p_cmd, y_cmd = _aim_wrist(pil_line, p_rad, y_rad)
                if self.ex_tick <= 4:
                    p_cmd = _clamp(p_cmd - 0.35, -0.85, 0.20)

                if row > 0.5 and rr == _R_PIL:
                    if dist <= 1.94 and my_cd <= 0.0:
                        self._lunge_lock = (pil_line, "chest")
                        return self._pack(st, _FW_LUNGE, _ARM_EXT, pil_line, p_cmd, y_cmd)
                    if 2.20 <= dist <= 2.95 and rel_vel > 0.2:
                        return self._pack(st, _FW_RET if dist < 2.55 else _FW_IDLE, _ARM_EXT, pil_line, p_cmd, y_cmd)
                    return self._pack(st, _FW_IDLE, _ARM_EXT, pil_line, p_cmd, y_cmd)

                fw = _FW_RET if (dist < 3.05 and rel_vel > 0.5) else _FW_IDLE
                return self._pack(st, fw, _ARM_EXT, pil_line, p_cmd, y_cmd)

        # 6. MODE: PARRY_WALL (3-Line Sabre Parry Fortress; stand firm <= 2.90m so ParryRiposte -> ADV/LUNGE is unblocked)
        if self._plan == "PARRY_WALL":
            passive_timeout = 24 if (self.opp_rush_ema < 0.22 and self._parry_loss_count < 2) else 75
            if (row < -0.5 and rr == _R_PIL) or (self.ex_tick > passive_timeout and dist > 2.35 and abs(rel_vel) < 0.25):
                self._plan = "BOX_MARCH"
            else:
                if dist > 2.90:
                    return self._pack(st, _FW_ADV if dist > 3.15 else _FW_IDLE, _ARM_NEUT, _L_Q4, 0.0, 0.0)

                line, p_cmd, y_cmd = self._select_parry(st)
                if dist < 1.38 and opp_arm < 0.45 and row >= 0.0:
                    p_cmd, y_cmd = self._finish_cut_cmd(st, _L_S6, "arm", is_riposte=True)
                    return self._pack(st, _FW_IDLE, _ARM_EXT, _L_S6, p_cmd, y_cmd)
                return self._pack(st, _FW_IDLE, _ARM_NEUT, line, p_cmd, y_cmd)

        # 7. MODE: BOX_MARCH (Staggered Box Tempo + Beat-First + Compound Head-Feint -> Flank/Arm Cut)
        wait_ticks = 0 if (self.opp_rush_ema < 0.18) else (self.ex_idx % 3) * 3
        if self.ex_tick <= wait_ticks:
            return self._pack(st, _FW_IDLE, _ARM_NEUT, _L_S6, 0.0, 0.0)

        beat_window = 2.08 <= dist <= 2.75 and float(opp_foible[0]) < 0.72 and (row <= 0.0 or self.opp_parry_ema > 0.30) and opp_line != _L_Q5
        if (row < -0.5 and rr == _R_PIL) or beat_window:
            fz = st["opp_f_ego_z"]
            fy = st["opp_f_ego_y"]
            b_line = _L_Q4 if fz < 0.08 else _L_S6
            sweep_dir = 0.22 if ((self.ex_tick // 4) % 2 == 0) else -0.22
            dx = max(0.35, float(opp_foible[0]))
            p_rad = _clamp(math.atan2(fy - _LINE_Y[b_line], dx), -0.45, 0.35)
            y_rad = _clamp(math.atan2(fz - _LINE_Z[b_line], dx) + sweep_dir, -0.55, 0.55)
            p_cmd, y_cmd = _aim_wrist(b_line, p_rad, y_rad)
            return self._pack(st, _FW_ADV, _ARM_EXT, b_line, p_cmd, y_cmd)

        march_fw = _FW_ADV if (self.ex_tick % 8) != 7 else _FW_IDLE
        if dist > 2.34:
            feint_line = _L_S6 if opp_line == _L_Q4 else _L_Q4
            p_rad, y_rad = _target_aim(dist, my_fw, my_arm, opp_fw, feint_line, "mask")
            p_cmd, y_cmd = _aim_wrist(feint_line, _clamp(p_rad + 0.08, -0.35, 0.45), _clamp(y_rad, -0.45, 0.45))
            return self._pack(st, march_fw, _ARM_EXT, feint_line, p_cmd, y_cmd)

        if dist > 2.06 and opp_line != _L_Q5:
            feint_line = _L_S6 if opp_line == _L_Q4 else _L_Q4
            p_rad, y_rad = _target_aim(dist, my_fw, my_arm, opp_fw, feint_line, "mask")
            p_cmd, y_cmd = _aim_wrist(feint_line, _clamp(p_rad + 0.16, -0.20, 0.52), y_rad)
            return self._pack(st, _FW_ADV, _ARM_EXT, feint_line, p_cmd, y_cmd)

        if opp_line == _L_Q5 or self.opp_q5_ema > 0.35:
            fin_line, tgt = _L_S6, ("flank" if dist <= 2.02 else "arm")
        elif opp_line in (_L_Q4, _L_S7) or st["opp_f_ego_z"] < 0.06:
            fin_line, tgt = _L_S6, ("arm" if dist > 1.98 else "flank")
        else:
            fin_line, tgt = _L_Q4, ("mask" if (self._finish_pref % 2 == 0) else "chest")

        opp_retreating = (opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and rel_vel < -0.35) or self.opp_retreat_ema > 0.35
        lunge_dist_std = 1.92 if opp_retreating else 2.04
        p_cmd, y_cmd = self._finish_cut_cmd(st, fin_line, tgt, is_riposte=False)
        if dist <= lunge_dist_std and my_cd <= 0.0:
            self._lunge_lock = (fin_line, tgt)
            return self._pack(st, _FW_LUNGE, _ARM_EXT, fin_line, p_cmd, y_cmd)
        return self._pack(st, _FW_ADV, _ARM_EXT, fin_line, p_cmd, y_cmd)
