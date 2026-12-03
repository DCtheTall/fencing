"""MakoBot — Coach Mako's Pure-Heuristic Olympic FIE Sabre Bot (`sabre_v0`, 10-segment Sabre physics).

Synthesized from 3 Pre-Season FIE Sabre Tactical Seeds (`weapon="sabre"`, `blade_segments=10`):
1. Seed 1 (Flank, Cheek & Head Dynamic Cut Specialist):
   - Exploits Sabre's sideways flex (`k_yaw < k_pitch`) and above-waist valid target
     (`Mask`, `Torso`, `Arm`; `Leg` ignored) via pre-cocked high/wide cutting arcs that
     slice at high normal velocity (`v_normal >> 0.95 m/s`) across `y = 1.02..1.58 m`
     without dipping below the waist onto ignored legs.
   - Includes `ARM_RET` close-quarters infighting cuts (`dist < 1.32 m`) and stop-cuts
     into opponent arm/preparation.
2. Seed 2 (Finger-Guard-First Shielding Defense & S2000 Parry-Riposte):
   - Actively rotates `GuardLine` (`Quinte` overhead bar, `Sixte` outside knuckle-bow,
     `Quarte` inside knuckle-bow) using 3D torso-compensated blade tracking to catch
     incoming cuts on the directional finger guard (`GuardBlock`) or forte (`ParryRiposte`),
     preserving `parry_mult == 1.0` via slew-limited wrist commands.
   - Exploits the `120 ms` S2000 anti-whip-over immunity window with immediate opposite-line
     cutting ripostes, plus distance-pull `AttackNo` (`obs[48] == 1.0`) reprises.
3. Seed 3 (Anti-Simul 4m Box Tempo & Forte Beat-Attack):
   - Varies 4-meter box rhythm (staggered upright `ARM_NEUT` march vs. immediate crisp
     attack vs. out-of-measure `PointInLine` trap) to break `60 ms` simultaneous deadlocks.
   - Tracks `obs[48]` (`row_reason`) and `obs[49..50]` (`bind_loss`) for 3D `BeatAttack`
     breaks, zero `Planting` footwork reversals, and rear-boundary OOB protection.

Pure Python heuristic ONLY (`math`, `numpy`, `bots.base`). 100% deterministic given `reset()`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade,obs,rules/sabre}.rs
_PISTE_HALF_LEN = 7.0
_MAX_WRIST = 0.85

# Footwork commands (FootworkCmd::Fleche = 5 is BANNED in FIE Sabre)
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4

# Arm commands
_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

# Canonical Sabre 5 guard lines
_L_Q4 = 0   # High inside
_L_S6 = 1   # High outside
_L_S7 = 2   # Low inside
_L_O8 = 3   # Low outside
_L_Q5 = 4   # High overhead horizontal head parry (Quinte / 5)

# Observed FootworkState codes
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6

# RowReason codes (round(obs[48] * 5.0))
_RR_NONE = 0
_RR_PIL = 1
_RR_ATK = 2
_RR_BEAT = 3
_RR_PARRY = 4
_RR_ATK_NO = 5

# Shoulder-relative guard offsets in ego frame (obs.rs)
_LINE_Y = (0.02, 0.02, -0.34, -0.34, 0.36)
_LINE_Z = (-0.045, 0.265, -0.055, 0.285, 0.245)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class MakoBot(BaseFencerBot):
    """Coach Mako's pure-heuristic FIE Sabre fencer for `sabre_v0` (10-segment Sabre)."""

    name: str = "MakoBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "sabre"
        self.reset(0, "sabre")

    def reset(self, side: int = 0, weapon: str = "sabre") -> None:
        self._side = int(side)
        self._weapon = str(weapon)

        self._tick = 0
        self._ex_tick = 0
        self._ex_idx = 0
        self._prev_phase = 0
        self._prev_score_diff = 0.0

        # Zero-Planting reversal memory (> REVERSAL_MEMORY_SECS = 0.22 s = 13.2 ticks)
        self._last_step_dir = 0
        self._rev_cd = 0

        # Slew-limited wrist state (preserves parry_mult == 1.0 during defense)
        self._prev_cmd_p = 0.0
        self._prev_cmd_y = 0.0

        # Online within-bout opponent modeling
        self._opp_rush_ema = 0.40
        self._opp_passive_ema = 0.30
        self._opp_parry_conceded = 0
        self._simul_halts = 0

        self._on_exchange_reset()

    def _on_exchange_reset(self) -> None:
        self._ex_tick = 0
        self._prev_row = 0.0
        self._prev_reason = _RR_NONE
        self._prev_opp_tip_y = 0.25
        self._prev_opp_tip_z = 0.0
        self._riposte_timer = 0
        self._riposte_line = _L_S6
        self._reprise_timer = 0
        self._beat_timer = 0
        self._quinte_hold = 0
        self._swing_t = 0
        self._sweep_t = 0
        self._prev_cmd_p = 0.0
        self._prev_cmd_y = 0.0

        # Aperiodic 4-meter box plan:
        # 0 = 7-tick Staggered March-Cut (> 60ms simul window)
        # 1 = Immediate Tick-0 Crisp Cut
        # 2 = Out-of-Measure PiL / Bait
        # 3 = 8-tick Defensive Draw & Parry-Riposte (ONLY vs rushers / simul loops)
        # Aperiodic 4-meter box plan:
        # Start cleanly with Plan 1 (immediate tick-0 threat) on Exchange 0 so non-rushers
        # cannot steal Attack via early blade drop; rotate stagger/draw only when needed.
        if self._simul_halts >= 2:
            self._box_plan = (3, 0, 3, 1)[self._ex_idx % 4]
        elif self._simul_halts == 1 or self._opp_rush_ema > 0.42:
            self._box_plan = (0, 3, 1, 0)[self._ex_idx % 4]
        elif self._opp_passive_ema > 0.55 and self._opp_rush_ema < 0.35:
            # Against patient ARM_NEUT walls (e.g., RazeBot/ZephBot), attack off tick 0 or PiL
            self._box_plan = (1, 1, 2, 1)[self._ex_idx % 4]
        else:
            self._box_plan = (1, 0, 2, 1)[self._ex_idx % 4]

        # Rotate primary cut target (0=Flank sideways-whip, 1=Head/Mask vertical, 2=Inside Cheek)
        self._cut_style = (self._ex_idx + self._opp_parry_conceded) % 3

    def _safe_fw(self, desired_fw: int, my_fw: int, my_x: float) -> int:
        """Guarantees 0 Planting ticks and 0 rear-boundary OOB losses."""
        if desired_fw == _FW_RET and my_x < -5.45:
            desired_fw = _FW_IDLE
        if my_x < -6.05 and desired_fw in (_FW_IDLE, _FW_RET):
            desired_fw = _FW_ADV

        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if self._last_step_dir != 0:
                self._rev_cd = 16

        if desired_fw == _FW_ADV:
            if self._last_step_dir == -1 and (
                self._rev_cd > 0 or my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)
            ):
                return _FW_IDLE
            if my_fw in (_ST_EN_GARDE, _ST_STEP_REACH, _ST_STEP_CLOSE):
                self._last_step_dir = 1
                self._rev_cd = 16
        elif desired_fw == _FW_RET:
            if self._last_step_dir == 1 and (
                self._rev_cd > 0 or my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)
            ):
                return _FW_IDLE
            if my_fw in (_ST_EN_GARDE, _ST_STEP_REACH, _ST_STEP_CLOSE):
                self._last_step_dir = -1
                self._rev_cd = 16

        return desired_fw

    def _slew_cmd(self, p: float, y: float, max_step: float = 0.095) -> tuple[float, float]:
        dp = _clamp(p - self._prev_cmd_p, -max_step, max_step)
        dy = _clamp(y - self._prev_cmd_y, -max_step, max_step)
        self._prev_cmd_p = _clamp(self._prev_cmd_p + dp, -1.0, 1.0)
        self._prev_cmd_y = _clamp(self._prev_cmd_y + dy, -1.0, 1.0)
        return self._prev_cmd_p, self._prev_cmd_y

    def _opp_world_blade(self, obs: np.ndarray, my_line: int) -> tuple[float, float, float, float, float, float]:
        """Return opp foible (x,y,z) and tip (x,y,z) compensated for my_line guard offset."""
        ly = _LINE_Y[my_line] if 0 <= my_line <= 4 else 0.02
        lz = _LINE_Z[my_line] if 0 <= my_line <= 4 else 0.265
        fx = float(obs[36])
        fy = float(obs[37]) + ly
        fz = float(obs[38]) + lz
        tx = float(obs[39])
        ty = float(obs[40]) + ly
        tz = float(obs[41]) + lz
        return fx, fy, fz, tx, ty, tz

    def _cut_arc(self, style: int, t: int, opp_line: int, my_fw: int) -> tuple[int, float, float]:
        """Dynamic Sabre edge-cut arc keeping blade above waist (y >= 1.02 m -> Mask/Arm/Torso).

        Note: In Sabre `ARM_EXT` (`sabre_upright = 0`), `target_pitch = in_pitch * 0.85 + 0.04`,
        so `in_pitch = -0.05..+0.20` sweeps cleanly across Torso/Arm/Cheek without dropping into legs.
        """
        # Adjust style dynamically against opponent's active guard line
        eff_style = style
        if opp_line in (_L_S7, _L_O8):
            eff_style = 1  # High Mask -> Chest cut right over low Septime/Octave!
        elif opp_line == _L_Q5:
            eff_style = 0  # Flank under overhead Quinte!
        elif opp_line == _L_S6 and style == 0:
            eff_style = 2  # Cut inside cheek/chest against outside Sixte guard

        # Compensate slightly upward when lunging (hip drops 0.84 -> 0.58 m)
        lunge_lift = 0.14 if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD) else 0.0

        # Continuous 6-tick cutting stroke (never stalls static at end of swing!)
        phase = t % 6
        if eff_style == 0:
            # Sideways-flex Flank & Arm whip (Sixte -> across chest -> re-cock)
            if phase < 2:
                return _L_S6, _clamp(0.24 + lunge_lift, -0.25, 0.7), 0.58
            yaw_sweep = (0.15, -0.28, -0.62, -0.45)[phase - 2]
            pitch_sweep = (0.08, -0.02, -0.08, 0.04)[phase - 2]
            return _L_S6, _clamp(pitch_sweep + lunge_lift, -0.22, 0.35), yaw_sweep
        if eff_style == 1:
            # Vertical Mask -> Upper Chest slice (Sixte), finishing with diagonal cross-cut
            if phase < 2:
                return _L_S6, _clamp(0.64 + lunge_lift, -0.2, 0.85), -0.14
            pitch_sweep = (0.30, 0.02, -0.10, 0.15)[phase - 2]
            yaw_sweep = (-0.18, -0.26, -0.34, -0.10)[phase - 2]
            return _L_S6, _clamp(pitch_sweep + lunge_lift, -0.20, 0.45), yaw_sweep
        # Inside Cheek / Chest whip (Quarte)
        if phase < 2:
            return _L_Q4, _clamp(0.28 + lunge_lift, -0.2, 0.7), -0.46
        yaw_sweep = (-0.10, 0.25, 0.48, 0.20)[phase - 2]
        pitch_sweep = (0.12, 0.02, -0.04, 0.10)[phase - 2]
        return _L_Q4, _clamp(pitch_sweep + lunge_lift, -0.20, 0.35), yaw_sweep

    def _choose_shield_guard(
        self,
        fx: float,
        fy: float,
        fz: float,
        tx: float,
        ty: float,
        tz: float,
        tip_vy: float,
        opp_line: int,
        opp_fw: int,
        dist: float,
    ) -> tuple[int, float, float]:
        """Finger-guard-first shielding defense: orient knuckle-bow toward incoming threat.

        Uses exact Sabre `ARM_NEUT` pitch inverse (`in_p = -0.45 + (desired_p + 0.342) / 4.39`)
        and target-line-relative `(fy - LINE_Y[line], fz - LINE_Z[line])` 3D blade tracking!
        """
        # 1. Overhead Quinte (5) against active descending head cuts or high close lunges
        high_lunge = ty > 0.26 and dist < 2.22 and opp_fw == _ST_LUNGE_DRIVE
        if (
            opp_line == _L_Q5
            or (ty > 0.24 and tip_vy < -0.30)
            or high_lunge
            or (self._quinte_hold > 0 and ty > 0.22 and tip_vy < -0.10 and dist < 2.22)
        ):
            self._quinte_hold = 4
            return _L_Q5, 0.0, 0.06
        self._quinte_hold = 0

        # 2. Choose high outside Sixte (6) vs high inside Quarte (4)
        self._sweep_t = (self._sweep_t + 1) % 10
        sweep = 0.14 if self._sweep_t < 5 else -0.14
        dx = max(0.25, fx)

        if fz > 0.12 or (opp_line == _L_S6 and fz > 0.04):
            line = _L_S6
            bias_y = -0.10
        else:
            line = _L_Q4
            bias_y = 0.10

        dy = fy - _LINE_Y[line]
        dz = fz - _LINE_Z[line]
        desired_p = _clamp(math.atan2(dy, dx), -0.22, 0.14)
        p_cmd = _clamp(-0.45 + (desired_p + 0.342) / 4.39, -0.425, -0.32)
        track_y = _clamp(math.atan2(dz, dx), -0.48, 0.48)
        if line == _L_S6:
            # Sixte sits far outside (+0.265 m); never drift positive outside body into empty air!
            y_cmd = _clamp(track_y * 0.78 + bias_y + sweep * 0.45, -0.52, 0.05)
        else:
            y_cmd = _clamp(track_y * 0.78 + bias_y + sweep * 0.45, -0.36, 0.52)
        return line, p_cmd, y_cmd

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1
        if self._rev_cd > 0:
            self._rev_cd -= 1

        phase = int(round(float(obs[47]) * 4.0))
        score_diff = float(obs[46])

        if self._prev_phase in (2, 3) and phase == 0:
            if self._prev_phase == 2:
                if abs(score_diff - self._prev_score_diff) < 1e-4:
                    self._simul_halts += 1
                elif score_diff < self._prev_score_diff - 1e-4 and self._prev_reason == _RR_PARRY and self._prev_row < -0.5:
                    self._opp_parry_conceded += 1
                self._ex_idx += 1
            self._last_step_dir = 0
            self._rev_cd = 0
            self._on_exchange_reset()
        else:
            self._ex_tick += 1

        self._prev_phase = phase
        self._prev_score_diff = score_diff

        if phase in (2, 3, 4):
            self._prev_row = 0.0
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_NEUT,
                "line": _L_Q4,
                "wrist_pitch": 0.0,
                "wrist_yaw": 0.0,
            }

        dist = float(obs[0]) * _PISTE_HALF_LEN
        cvel = float(obs[1]) * 5.0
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
        reason = int(round(float(obs[48]) * 5.0))
        my_bl = float(obs[49])
        opp_bl = float(obs[50])

        # Online opponent tendencies
        if phase == 0:
            a = 0.03
            is_rush = 1.0 if (opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE, _ST_LUNGE_DRIVE) and opp_arm > 0.60) else 0.0
            is_pass = 1.0 if (opp_fw == _ST_EN_GARDE and opp_arm < 0.55) else 0.0
            self._opp_rush_ema += a * (is_rush - self._opp_rush_ema)
            self._opp_passive_ema += a * (is_pass - self._opp_passive_ema)

        # World-compensated opponent blade tracking
        fx, fy, fz, tx, ty, tz = self._opp_world_blade(obs, my_line)
        tip_vy = (ty - self._prev_opp_tip_y) * 60.0 if self._ex_tick > 1 else 0.0
        self._prev_opp_tip_y = ty
        self._prev_opp_tip_z = tz

        # Detect RoW events & update timers
        if self._quinte_hold > 0:
            self._quinte_hold -= 1
        if self._riposte_timer > 0:
            self._riposte_timer -= 1
        if self._reprise_timer > 0:
            self._reprise_timer -= 1
        if self._beat_timer > 0:
            self._beat_timer -= 1

        if row < -0.5:
            self._beat_timer = 0
            self._riposte_timer = 0
            self._reprise_timer = 0
        if row > 0.5 and reason == _RR_PARRY and self._prev_row <= 0.5:
            self._riposte_timer = 24
            self._swing_t = 0
            self._riposte_line = _L_S6 if my_line in (_L_Q4, _L_Q5, _L_S7) else _L_Q4
        if (reason == _RR_ATK_NO and self._prev_reason != _RR_ATK_NO) or opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING):
            if row >= -0.1:
                self._reprise_timer = 18
        if row > 0.5 and reason == _RR_BEAT and self._prev_reason != _RR_BEAT:
            self._beat_timer = 18

        self._prev_row = row
        self._prev_reason = reason

        # Clean lunge recovery & defensive shield while recovering out of RoW
        if my_fw == _ST_LUNGE_HOLD:
            self._prev_cmd_p, self._prev_cmd_y = 0.0, 0.0
            return {
                "footwork": _FW_REC,
                "arm": _ARM_EXT,
                "line": _L_S6,
                "wrist_pitch": 0.05,
                "wrist_yaw": -0.15,
            }
        if my_fw == _ST_RECOVERING and row <= 0.0:
            line, sp, sy = self._choose_shield_guard(fx, fy, fz, tx, ty, tz, tip_vy, opp_line, opp_fw, dist)
            p, y = self._slew_cmd(sp, sy, 0.10)
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_NEUT,
                "line": line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # Anti-pull-short lunge distance threshold
        opp_retreating = (cvel - my_vx) > 0.35 or (opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and cvel < -0.35)
        lunge_dist = 1.88 if opp_retreating else 2.04

        # ------------------------------------------------------------------
        # Priority 1: Infighting close-quarters wrist cuts (dist < 1.32 m)
        # ------------------------------------------------------------------
        if dist < 1.32:
            if row < -0.5 and reason == _RR_PARRY:
                # We were just parried at close range -> shield in Quinte/Quarte briefly
                line, sp, sy = self._choose_shield_guard(fx, fy, fz, tx, ty, tz, tip_vy, opp_line, opp_fw, dist)
                p, y = self._slew_cmd(sp, sy, 0.12)
                return {
                    "footwork": self._safe_fw(_FW_RET, my_fw, my_x),
                    "arm": _ARM_NEUT,
                    "line": line,
                    "wrist_pitch": p,
                    "wrist_yaw": y,
                }
            self._swing_t = (self._swing_t + 1) % 8
            if self._swing_t < 4:
                line, p, y = _L_S6, 0.05, -0.62
            else:
                line, p, y = _L_Q4, 0.12, 0.58
            fw = _FW_RET if dist < 0.92 else _FW_IDLE
            return {
                "footwork": self._safe_fw(fw, my_fw, my_x),
                "arm": _ARM_RET,
                "line": line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # Priority 2: Earned ParryRiposte -> instant S2000 opposite-line cut!
        # ------------------------------------------------------------------
        if (row > 0.5 and reason == _RR_PARRY) or (self._riposte_timer > 0 and row > 0.5):
            self._swing_t += 1
            style = 0 if self._riposte_line == _L_S6 else 2
            line, p, y = self._cut_arc(style, self._swing_t, opp_line, my_fw)
            fw = _FW_LUNGE if (dist <= lunge_dist + 0.08 and my_cd <= 0.01) else _FW_ADV
            self._prev_cmd_p, self._prev_cmd_y = p, y
            return {
                "footwork": self._safe_fw(fw, my_fw, my_x),
                "arm": _ARM_EXT,
                "line": line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # Priority 3: BeatAttack / opp_bind_loss / AttackNo Reprise -> Drive cut!
        # Strictly gated on row >= -0.1 so a defender's ParryRiposte immediately triggers defense!
        # ------------------------------------------------------------------
        if row >= -0.1 and (
            opp_bl > 0.10
            or self._beat_timer > 0
            or (row > 0.5 and reason == _RR_BEAT)
            or self._reprise_timer > 0
        ):
            self._swing_t += 1
            style = 0 if opp_line in (_L_Q4, _L_Q5) else 2
            line, p, y = self._cut_arc(style, self._swing_t, opp_line, my_fw)
            fw = _FW_LUNGE if (dist <= lunge_dist + 0.06 and my_cd <= 0.01) else _FW_ADV
            self._prev_cmd_p, self._prev_cmd_y = p, y
            return {
                "footwork": self._safe_fw(fw, my_fw, my_x),
                "arm": _ARM_EXT,
                "line": line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # Priority 4: Beat opponent's Point-in-Line (row < -0.5, reason == PIL)
        # NEVER lunge into an unbroken PointInLine — sweep across fz until BeatAttack!
        # ------------------------------------------------------------------
        if row < -0.5 and reason == _RR_PIL:
            if dist > 2.68:
                return {
                    "footwork": self._safe_fw(_FW_ADV, my_fw, my_x),
                    "arm": _ARM_NEUT,
                    "line": _L_S6,
                    "wrist_pitch": -0.38,
                    "wrist_yaw": 0.25,
                }
            # Active 6-tick forte sweep across opp_foible to guarantee BladeBeat
            dx = max(0.25, fx)
            base_yaw = math.atan2(fz, dx)
            sweep_off = 0.35 if (self._ex_tick % 6) < 3 else -0.38
            beat_yaw = _clamp(base_yaw + sweep_off, -0.75, 0.75)
            beat_pitch = _clamp(math.atan2(fy, dx) - 0.05, -0.35, 0.35)
            beat_line = _L_S6 if fz >= 0.0 else _L_Q4
            return {
                "footwork": self._safe_fw(_FW_ADV, my_fw, my_x),
                "arm": _ARM_EXT,
                "line": beat_line,
                "wrist_pitch": beat_pitch,
                "wrist_yaw": beat_yaw,
            }

        # ------------------------------------------------------------------
        # Priority 5: We hold Point-in-Line -> advance smoothly if stalled, cut on entry!
        # ------------------------------------------------------------------
        if row > 0.5 and reason == _RR_PIL:
            if dist <= lunge_dist + 0.05 and my_cd <= 0.01:
                return {
                    "footwork": _FW_LUNGE,
                    "arm": _ARM_EXT,
                    "line": _L_S6,
                    "wrist_pitch": 0.05,
                    "wrist_yaw": -0.28,
                }
            # Never deadlock out of measure: march smoothly while holding PointInLine!
            pil_fw = _FW_ADV if (self._ex_tick >= 12 or cvel <= 0.15) else _FW_IDLE
            return {
                "footwork": self._safe_fw(pil_fw, my_fw, my_x),
                "arm": _ARM_EXT,
                "line": _L_Q4,
                "wrist_pitch": -0.04,
                "wrist_yaw": 0.0,
            }

        # ------------------------------------------------------------------
        # Priority 6: My bind_loss > 0.14 -> immediate disengage to opposite line!
        # ------------------------------------------------------------------
        if my_bl > 0.14 and row >= -0.1:
            opp_g = _L_S6 if my_line in (_L_Q4, _L_S7) else _L_Q4
            y = -0.35 if opp_g == _L_S6 else 0.35
            return {
                "footwork": self._safe_fw(_FW_ADV if dist > 2.0 else _FW_IDLE, my_fw, my_x),
                "arm": _ARM_EXT,
                "line": opp_g,
                "wrist_pitch": 0.15,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # Priority 7: Defense when opponent holds Attack / ParryRiposte inside 2.50 m
        # ------------------------------------------------------------------
        if row < -0.5 and dist < 2.50:
            line, sp, sy = self._choose_shield_guard(
                fx, fy, fz, tx, ty, tz, tip_vy, opp_line, opp_fw, dist
            )
            p, y = self._slew_cmd(sp, sy, 0.095)
            if dist > 2.05 and opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE, _ST_LUNGE_DRIVE):
                fw = _FW_RET
            elif dist > 2.45:
                fw = _FW_ADV
            else:
                fw = _FW_IDLE
            return {
                "footwork": self._safe_fw(fw, my_fw, my_x),
                "arm": _ARM_NEUT,
                "line": line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # Priority 8: 4-Meter Box Opening & Offensive Dynamic Cut Execution
        # ------------------------------------------------------------------
        # Plan 0: Staggered 7-tick upright march (clearly > 60ms simul window)
        if self._box_plan == 0 and self._ex_tick < 7:
            return {
                "footwork": self._safe_fw(_FW_ADV, my_fw, my_x),
                "arm": _ARM_NEUT,
                "line": _L_Q4,
                "wrist_pitch": 0.0,
                "wrist_yaw": 0.0,
            }

        # Plan 3: 8-tick Defensive Draw & Shield (forces opp to commit into our parry)
        if self._box_plan == 3 and self._ex_tick < 10 and dist > 2.15:
            line, sp, sy = self._choose_shield_guard(fx, fy, fz, tx, ty, tz, tip_vy, opp_line, opp_fw, dist)
            p, y = self._slew_cmd(sp, sy, 0.11)
            fw = _FW_RET if (dist < 2.55 and opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)) else (
                _FW_ADV if self._ex_tick < 3 else _FW_IDLE
            )
            return {
                "footwork": self._safe_fw(fw, my_fw, my_x),
                "arm": _ARM_NEUT,
                "line": line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # Plan 2: Out-of-measure PointInLine / AttackNo trap (only when safe distance >= 2.85 m)
        if self._box_plan == 2 and dist >= 2.85 and self._ex_tick < 14 and row >= -0.1:
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_EXT,
                "line": _L_Q4,
                "wrist_pitch": -0.04,
                "wrist_yaw": 0.0,
            }

        # Anti-parry-wall clearance: against stationary parry walls, keep blade WIDE & HIGH
        # clear of opponent's centerline guard until <= 2.04 m, then rotate 3 finishes on LungeDrive!
        is_wall = self._opp_parry_conceded >= 1 or (self._opp_passive_ema > 0.52 and opp_fw == _ST_EN_GARDE and opp_arm < 0.52)
        wall_mode = (self._ex_idx + self._opp_parry_conceded) % 3
        if is_wall and dist > 2.04:
            if wall_mode == 2:
                return {
                    "footwork": self._safe_fw(_FW_ADV, my_fw, my_x),
                    "arm": _ARM_EXT,
                    "line": _L_Q4,
                    "wrist_pitch": 0.34,
                    "wrist_yaw": -0.52,
                }
            p_clr = 0.55 if wall_mode == 0 else 0.35
            y_clr = 0.72 if wall_mode == 0 else 0.65
            return {
                "footwork": self._safe_fw(_FW_ADV, my_fw, my_x),
                "arm": _ARM_EXT,
                "line": _L_S6,
                "wrist_pitch": p_clr,
                "wrist_yaw": y_clr,
            }
        if is_wall and dist <= 2.04:
            self._swing_t += 1
            ph = self._swing_t % 6
            if (opp_line in (_L_S7, _L_O8) or wall_mode == 1) and opp_line != _L_Q5:
                # Continuous overhead Mask -> Chest slice (punishes low Septime/Octave & Q4 walls)
                line_w = _L_S6
                p = (0.65, 0.65, 0.28, 0.02, -0.06, 0.22)[ph]
                y = (-0.15, -0.15, -0.22, -0.28, -0.18, -0.08)[ph]
            elif wall_mode == 2 and opp_line != _L_Q4:
                # Inside Quarte cheek/chest whip
                line_w = _L_Q4
                p = (0.30, 0.30, 0.12, 0.02, -0.04, 0.14)[ph]
                y = (-0.46, -0.46, -0.10, 0.28, 0.48, 0.18)[ph]
            else:
                # Continuous sideways-flex whip across flank & sword arm
                line_w = _L_S6
                p = (0.45, 0.45, 0.16, 0.04, -0.04, 0.12)[ph]
                y = (0.58, 0.58, -0.15, -0.68, -0.52, 0.10)[ph]
            fw = _FW_LUNGE if my_cd <= 0.01 else _FW_ADV
            return {
                "footwork": self._safe_fw(fw, my_fw, my_x),
                "arm": _ARM_EXT,
                "line": line_w,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # Approach phase (dist > lunge_dist + 0.18): advance while pre-cocking cutting blade
        if dist > lunge_dist + 0.18:
            # Keep arm extending to hold RoW Attack, pre-cocked high/wide for the finish
            if self._cut_style == 0:
                line, p, y = _L_S6, 0.25, 0.50
            elif self._cut_style == 1:
                line, p, y = _L_S6, 0.62, -0.15
            else:
                line, p, y = _L_Q4, 0.28, -0.42
            return {
                "footwork": self._safe_fw(_FW_ADV, my_fw, my_x),
                "arm": _ARM_EXT,
                "line": line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # Finish zone (dist <= lunge_dist + 0.18): whip cut through valid target height!
        self._swing_t += 1
        line, p, y = self._cut_arc(self._cut_style, self._swing_t, opp_line, my_fw)
        fw = _FW_LUNGE if (dist <= lunge_dist and my_cd <= 0.01) else _FW_ADV
        self._prev_cmd_p, self._prev_cmd_y = p, y
        return {
            "footwork": self._safe_fw(fw, my_fw, my_x),
            "arm": _ARM_EXT,
            "line": line,
            "wrist_pitch": p,
            "wrist_yaw": y,
        }
