"""AltairBot — Pure-Python Heuristic Olympic Foil Coach Bot (`foil_v0`).

Synthesizes 3 Foil tactical seeds for v1 physics (`weapon="foil"`, `blade_segments=10`,
FIE Right-of-Way `obs[43]`, torso-only valid target, forte x balance `bind_loss`):
  1. Beat-Attack & Absence-of-Blade Rhythm Breaker (simultaneous avoidance & 2-stage PiL beat)
  2. Tactical Sweeping Forte Parry-Riposte with Online Line Adaptation (Quarte/Sixte/Septime/Octave)
  3. Close-Quarters Infighting (`< 1.50 m` ARM_RETRACT) & Remise/Reprise Control
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# FootworkCmd codes
_FW_IDLE = 0
_FW_ADVANCE = 1
_FW_RETREAT = 2
_FW_LUNGE = 3
_FW_RECOVER = 4
_FW_FLECHE = 5

# ArmCmd codes
_ARM_NEUTRAL = 0
_ARM_EXTEND = 1
_ARM_RETRACT = 2

# GuardLine codes
_LINE_QUARTE = 0   # High inside (4)
_LINE_SIXTE = 1    # High outside (6)
_LINE_SEPTIME = 2  # Low inside (7)
_LINE_OCTAVE = 3   # Low outside (8)

# Exact guard line offsets from crates/sim-core/src/fencer.rs
_LINE_Y = (0.02, 0.02, -0.34, -0.34)
_LINE_LAT = (-0.15, 0.16, -0.16, 0.18)
_LINE_P_BIAS = (0.04, 0.04, -0.14, -0.14)
_MIRROR_LINE = (_LINE_SIXTE, _LINE_QUARTE, _LINE_OCTAVE, _LINE_SEPTIME)
_OPP_SIDE_LINE = (_LINE_SIXTE, _LINE_QUARTE, _LINE_OCTAVE, _LINE_SEPTIME)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class AltairBot(BaseFencerBot):
    """Deterministic Olympic Foil heuristic bot."""

    name: str = "AltairBot"

    def __init__(self) -> None:
        self.reset(0, "foil")

    def reset(self, side: int = 0, weapon: str = "foil") -> None:
        self.side: int = int(side)
        self.weapon: str = str(weapon)

        # Bout & exchange counters
        self._tick: int = 0
        self._exch_tick: int = 0
        self._exch_idx: int = 0
        self._prev_phase: int = 0
        self._prev_score_diff: float = 0.0
        self._consec_halts: int = 0

        # Zero-planting reversal memory (16 ticks > 0.22 s REVERSAL_MEMORY_SECS)
        self._adv_mem: int = 0
        self._ret_mem: int = 0

        # Right-of-Way & tactical phase memory
        self._prev_row: float = 0.0
        self._riposte_timer: int = 0
        self._parry_line: int = _LINE_SIXTE
        self._parry_latch: int = 0
        self._beat_stage: int = 0
        self._beat_timer: int = 0
        self._beat_side: int = _LINE_SIXTE
        self._deadlock_ticks: int = 0
        self._break_retreat: int = 0
        self._missed_lunges: int = 0
        self._prev_my_fw: int = 0

        # Online opponent adaptation
        self._opp_pil_ticks: int = 0
        self._opp_line_ema: list[float] = [0.25, 0.50, 0.12, 0.13]
        self._opp_parry_ema: float = 0.20
        self._opp_rush_ema: float = 0.25

    def _torso_aim(
        self,
        dist: float,
        my_fw: int,
        my_arm: float,
        my_line: int,
        opp_fw: int,
        opp_line: int,
        z_bias: float = 0.0,
        y_bias: float = 0.0,
        max_ang: float = 0.50,
    ) -> tuple[float, float]:
        """Closed-loop torso lamé aim avoiding off-target mask (>1.42m) and extended arm."""
        my_hip_y = 0.56 if my_fw in (4, 5) else (0.72 if my_fw in (6, 7) else 0.84)
        opp_hip_y = 0.56 if opp_fw in (4, 5) else (0.70 if opp_fw in (6, 7) else 0.84)

        my_wrist_x = 0.22 + 0.525 * my_arm
        my_wrist_y = my_hip_y + 0.49 + _LINE_Y[my_line]
        my_wrist_z = _LINE_LAT[my_line]

        # Low-center torso target (pelvis..chest capsule center, below mask and high arm)
        opp_torso_y = opp_hip_y + 0.21 + y_bias
        # Slight lateral offset away from opponent's sword arm (-_LINE_LAT[opp_line] in ego frame)
        arm_avoid_z = 0.025 if _LINE_LAT[opp_line] > 0.0 else -0.025
        opp_torso_z = arm_avoid_z + z_bias

        dx = max(0.28, dist - my_wrist_x)
        dy = opp_torso_y - my_wrist_y
        dz = opp_torso_z - my_wrist_z

        want_p = _clamp(math.atan2(dy, dx), -max_ang, max_ang)
        want_y = _clamp(math.atan2(dz, dx), -max_ang, max_ang)

        cmd_p = _clamp((want_p - _LINE_P_BIAS[my_line]) / 0.85, -1.0, 1.0)
        cmd_y = _clamp(want_y / 0.85, -1.0, 1.0)
        return cmd_p, cmd_y

    def _safe_fw(self, fw: int, my_pos: float, my_fw: int) -> int:
        """Enforces 0 self-OOB losses and 0 Planting (3) ticks."""
        if my_pos < -6.10 and fw == _FW_RETREAT:
            fw = _FW_ADVANCE
        elif my_pos < -5.65 and fw == _FW_RETREAT:
            fw = _FW_IDLE

        if fw == _FW_ADVANCE and self._ret_mem > 0 and my_fw in (0, 1, 2):
            fw = _FW_IDLE
        elif fw == _FW_RETREAT and self._adv_mem > 0 and my_fw in (0, 1, 2):
            fw = _FW_IDLE
        return fw

    def _adapt_parry_line(self) -> int:
        fav = 0
        best = self._opp_line_ema[0]
        for i in range(1, 4):
            if self._opp_line_ema[i] > best:
                best = self._opp_line_ema[i]
                fav = i
        return _MIRROR_LINE[fav]

    def _sweep_parry_line(self, opp_line: int, opp_mid_z_rel: float) -> int:
        """Closed-loop sweeping forte parry: only drops to Septime/Octave when opponent is
        actually in a low guard line; otherwise sweeps high Quarte <-> Sixte across z=0
        to generate high arm_drive bracing, ParryRiposte, and bind_loss."""
        if opp_line in (_LINE_SEPTIME, _LINE_OCTAVE):
            return _LINE_SEPTIME if opp_mid_z_rel < 0.0 else _LINE_OCTAVE
        return _LINE_QUARTE if opp_mid_z_rel < 0.0 else _LINE_SIXTE

    def _open_finish_line(self, opp_line: int, opp_arm: float, opp_mid_z_rel: float, dist: float) -> int:
        """Selects an open torso finishing line preserving flat high-line reach, rotating
        lines if a prior lunge was deflected/missed in the current exchange."""
        opp_ego_line = _MIRROR_LINE[opp_line]
        base = _OPP_SIDE_LINE[opp_ego_line] if opp_ego_line in (_LINE_QUARTE, _LINE_SIXTE) else (
            _LINE_SIXTE if opp_mid_z_rel < 0.0 else _LINE_QUARTE
        )
        # Rotate finishing line after any missed/deflected lunge in this exchange
        if self._missed_lunges > 0:
            rot = self._missed_lunges % 3
            if rot == 1:
                return _OPP_SIDE_LINE[base]
            if rot == 2:
                return _LINE_OCTAVE if base == _LINE_SIXTE else _LINE_SEPTIME
        # Against extended high-line guards or medium/long measure, preserve flat high-line reach!
        if opp_arm >= 0.65 or dist > 1.96:
            return base
        # Against bent-arm / ready parriers inside 1.96 m, mix opposite high and low disengages
        variant = (self._exch_idx + self._consec_halts) % 3
        if opp_ego_line in (_LINE_QUARTE, _LINE_SIXTE):
            if variant == 2 and self._opp_parry_ema > 0.25:
                return _LINE_OCTAVE if opp_ego_line == _LINE_QUARTE else _LINE_SEPTIME
            return base
        return base

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1

        dist = float(obs[0]) * 7.0
        closing_v = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # obs[30..42] are relative to OUR guard
        opp_mid_y_rel = float(obs[34])
        opp_mid_z_rel = float(obs[35])
        opp_tip_y_rel = float(obs[40])
        opp_tip_z_rel = float(obs[41])

        row = float(obs[43])
        score_diff = float(obs[46]) * 15.0
        phase = int(round(float(obs[47]) * 4.0))

        opp_vx = my_vx - closing_v  # positive = opp moving toward us

        # Detect new exchange after TouchScored / HaltCorpsACorps
        if phase == 0 and self._prev_phase >= 2:
            if abs(score_diff - self._prev_score_diff) < 0.1:
                self._consec_halts += 1
            else:
                self._consec_halts = 0
            self._exch_tick = 0
            self._exch_idx += 1
            self._adv_mem = 0
            self._ret_mem = 0
            self._opp_pil_ticks = 0
            self._riposte_timer = 0
            self._parry_latch = 0
            self._beat_stage = 0
            self._beat_timer = 0
            self._deadlock_ticks = 0
            self._break_retreat = 0
            self._missed_lunges = 0
            self._prev_my_fw = 0
            self._prev_score_diff = score_diff

        if phase in (0, 1):
            self._exch_tick += 1
        else:
            self._prev_phase = phase
            self._prev_row = row
            return np.array([_FW_IDLE, _ARM_NEUTRAL, _LINE_SIXTE, 0.0, 0.0], dtype=np.float32)

        # Update 16-tick reversal memory (exact zero-Planting invariant)
        if my_fw in (1, 2):
            if my_vx > 0.05:
                self._adv_mem = 16
            elif my_vx < -0.05:
                self._ret_mem = 16
        else:
            if self._adv_mem > 0:
                self._adv_mem -= 1
            if self._ret_mem > 0:
                self._ret_mem -= 1

        # Online opponent telemetry
        if opp_arm >= 0.80 and abs(opp_vx) < 0.35 and opp_fw == 0:
            self._opp_pil_ticks += 1
        else:
            self._opp_pil_ticks = max(0, self._opp_pil_ticks - 2)

        if self._exch_tick == 12:
            rushed = 1.0 if (opp_vx > 0.45 and opp_arm > 0.50) else 0.0
            self._opp_rush_ema = 0.75 * self._opp_rush_ema + 0.25 * rushed

        if dist < 2.55 and (opp_fw in (4, 5, 7) or (row < -0.5 and opp_arm > 0.55)):
            a = 0.08
            for i in range(4):
                self._opp_line_ema[i] = (1.0 - a) * self._opp_line_ema[i] + (a if i == opp_line else 0.0)

        # Track resting-bind / passive deadlock
        if dist < 2.45 and abs(closing_v) < 0.22 and my_fw == 0 and opp_fw == 0:
            self._deadlock_ticks += 1
        else:
            self._deadlock_ticks = max(0, self._deadlock_ticks - 3)

        # Track missed/deflected lunges in current exchange
        if my_fw == 5 and self._prev_my_fw != 5:
            self._missed_lunges += 1

        # Detect fresh RoW transitions
        if row > 0.5 and self._prev_row <= 0.5:
            self._riposte_timer = 26
            self._beat_stage = 0
            self._beat_timer = 0
            self._deadlock_ticks = 0
        elif row < -0.5 and self._prev_row > 0.5 and dist < 2.40:
            self._opp_parry_ema = min(1.0, self._opp_parry_ema * 0.70 + 0.30)
            self._riposte_timer = 0

        adapt_parry = self._adapt_parry_line()
        # Never let a low-line latch trap us in Septime/Octave when opponent raises to high line Q4/S6!
        if self._parry_latch > 0 and self._parry_line in (_LINE_SEPTIME, _LINE_OCTAVE) and opp_line in (_LINE_QUARTE, _LINE_SIXTE):
            self._parry_latch = 0
        if self._parry_latch > 0:
            self._parry_latch -= 1
            sweep_parry = self._parry_line
        else:
            sweep_parry = self._sweep_parry_line(opp_line, opp_mid_z_rel)

        fw = _FW_IDLE
        arm = _ARM_NEUTRAL
        line = adapt_parry
        cmd_p = 0.0
        cmd_y = 0.0

        # =============================================================
        # LAYER 0: DEADLOCK / RESTING-BIND BREAKER
        # =============================================================
        if self._break_retreat > 0:
            self._break_retreat -= 1
            fw = _FW_RETREAT if my_pos > -5.2 else _FW_IDLE
            arm = _ARM_NEUTRAL
            line = _OPP_SIDE_LINE[my_line]
            cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line)
        elif self._deadlock_ticks >= 22 and row <= 0.5:
            self._deadlock_ticks = 0
            if dist < 1.95 and my_pos > -5.0:
                self._break_retreat = 7
                fw = _FW_RETREAT
                arm = _ARM_NEUTRAL
                line = _OPP_SIDE_LINE[my_line]
            else:
                self._beat_stage = 1
                self._beat_timer = 5
                self._beat_side = _LINE_QUARTE if opp_mid_z_rel < 0.0 else _LINE_SIXTE
                fw = _FW_ADVANCE
                arm = _ARM_EXTEND
                line = self._beat_side
            cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line)

        # =============================================================
        # LAYER 1: CLOSE-QUARTERS INFIGHTING (< 1.50 m, Seed 3)
        # =============================================================
        elif dist < 1.50:
            if my_fw == 5:
                fw = _FW_RECOVER
                arm = _ARM_RETRACT
                line = sweep_parry if row < -0.5 else (_LINE_SEPTIME if opp_mid_z_rel >= 0.0 else _LINE_OCTAVE)
                cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line, y_bias=-0.02)
            elif row < -0.5:
                # Close-quarters counter-punch vs Fleche / infighting (flat ARM_RETRACT into torso!)
                fw = _FW_IDLE
                arm = _ARM_RETRACT
                line = _LINE_QUARTE if opp_line == _LINE_SIXTE else _LINE_SIXTE
                if opp_fw == 7:
                    # Against CassioBot-style Fleche inside 1.50 m: flat retracted torso counter-punch!
                    line = _LINE_QUARTE if (self._tick // 3) % 2 == 0 else _LINE_SIXTE
                    cmd_p = -0.18
                    cmd_y = 0.14 if line == _LINE_QUARTE else -0.14
                else:
                    self._parry_line = line
                    cmd_p = -0.20
                    cmd_y = 0.12 if line == _LINE_QUARTE else -0.12
            else:
                fw = _FW_IDLE if dist < 1.24 else _FW_ADVANCE
                arm = _ARM_RETRACT if dist < 1.38 else (_ARM_NEUTRAL if (self._tick % 5) < 2 else _ARM_EXTEND)
                # Keep high-line guard protection vs high-line opponents during infighting; low-line vs low-line
                if opp_line in (_LINE_QUARTE, _LINE_SIXTE):
                    line = _LINE_QUARTE if opp_mid_z_rel < 0.0 else _LINE_SIXTE
                else:
                    line = _LINE_SEPTIME if opp_mid_z_rel >= 0.0 else _LINE_OCTAVE
                cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line, y_bias=-0.02)

        # Layer 2: Post-lunge recovery & counter-parry (LungeHold == 5)
        elif my_fw == 5:
            fw = _FW_RECOVER
            if row < -0.5:
                arm = _ARM_NEUTRAL
                line = sweep_parry
                self._parry_line = line
                cmd_p = _clamp(opp_mid_y_rel * 1.12 - 0.11, -0.25, 0.12)
                cmd_y = _clamp(opp_mid_z_rel * 1.9, -0.40, 0.40)
            else:
                arm = _ARM_NEUTRAL
                line = _OPP_SIDE_LINE[my_line]
                cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line)

        # =============================================================
        # LAYER 3: ACTIVE OFFENSE WITH RIGHT-OF-WAY (obs[43] > 0.5)
        # =============================================================
        elif row > 0.5:
            if self._riposte_timer > 0:
                self._riposte_timer -= 1
                # Immediate post-parry / post-beat flat torso riposte while opp has bind_loss!
                line = self._open_finish_line(opp_line, opp_arm, opp_mid_z_rel, dist)
                fw = _FW_LUNGE if dist < 2.34 else _FW_ADVANCE
                arm = _ARM_EXTEND
                cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line, y_bias=-0.01)
                if line in (_LINE_QUARTE, _LINE_SIXTE):
                    cmd_p = max(cmd_p, -0.24)
            elif dist > 2.28:
                # Safe-distance approach OUTSIDE opponent's forte parry zone!
                fw = _FW_ADVANCE
                arm = _ARM_EXTEND
                line = _LINE_SIXTE if opp_mid_z_rel < 0.0 else _LINE_QUARTE
                cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line, y_bias=-0.01)
                cmd_p = max(cmd_p, -0.24)
            else:
                # Inside 2.28 m with RoW: explosive disengage lunge (Fleche only from clean EnGarde vs extended opp)
                fw = _FW_FLECHE if (
                    my_fw == 0 and self._missed_lunges >= 2 and dist < 2.15 and (opp_arm >= 0.72 or opp_fw in (4, 5))
                ) else _FW_LUNGE
                arm = _ARM_EXTEND
                line = self._open_finish_line(opp_line, opp_arm, opp_mid_z_rel, dist)
                cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line, y_bias=-0.01)
                if line in (_LINE_QUARTE, _LINE_SIXTE):
                    cmd_p = max(cmd_p, -0.24)

        # =============================================================
        # LAYER 4: DEFENSE & PRIORITY THEFT (obs[43] < -0.5)
        # =============================================================
        elif row < -0.5:
            if self._opp_pil_ticks >= 9 or (opp_fw == 0 and abs(opp_vx) < 0.25 and opp_arm >= 0.78):
                # Opponent holding Point-in-Line or static extended line -> Continuous Forte Beat-Sweep!
                beat_l = _LINE_QUARTE if opp_mid_z_rel < 0.0 else _LINE_SIXTE
                fw = _FW_ADVANCE
                arm = _ARM_EXTEND if dist < 2.35 else _ARM_NEUTRAL
                line = beat_l
                cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line)
                if dist < 2.35:
                    cmd_p = _clamp(opp_mid_y_rel * 1.12 - 0.11, -0.25, 0.12)
                    cmd_y = _clamp(opp_mid_z_rel * 2.2, -0.45, 0.45)
            elif opp_fw in (5, 6) and dist > 1.72:
                # Opponent's lunge fell short / recovering -> NEVER walk into an extended recovering tip (opp_arm >= 0.72)!
                fw = _FW_ADVANCE if (dist > 2.10 and opp_arm < 0.72) else _FW_IDLE
                arm = _ARM_NEUTRAL
                line = sweep_parry
                cmd_p = _clamp(opp_mid_y_rel * 1.12 - 0.11, -0.25, 0.12)
                cmd_y = _clamp(opp_mid_z_rel * 1.8, -0.38, 0.38)
            else:
                # Active opponent attack / march -> Blade-Height Sweeping High-Balance Forte Parry!
                if dist < 2.34:
                    # Inside 1.85 m vs a marching extended opponent who hasn't been parried yet:
                    # stand FIRM (FW_IDLE -> 1.0 balance parry_mult, zero _ret_mem riposte lockout!)
                    # and actively sweep Q4 <-> S6 across z=0 to catch LyraBot before 1.44 m!
                    if dist < 1.85 and opp_arm >= 0.72 and opp_fw in (1, 2, 4):
                        if self._parry_latch <= 0:
                            self._parry_line = _LINE_SIXTE if self._parry_line == _LINE_QUARTE else _LINE_QUARTE
                            self._parry_latch = 3
                        line = self._parry_line
                        fw = _FW_IDLE
                    else:
                        if sweep_parry != self._parry_line:
                            self._parry_latch = 4
                        line = sweep_parry
                        self._parry_line = line
                        # Stand firm inside 2.16 m for 1.0 balance parry_mult (maximizes bind_loss!)
                        fw = _FW_RETREAT if (dist > 2.16 and opp_vx > 0.65) else _FW_IDLE
                    arm = _ARM_NEUTRAL
                    # Match true incoming blade height & angle forte strictly INWARD across z=0
                    cmd_p = _clamp(opp_mid_y_rel * 1.12 - 0.11, -0.25, 0.12)
                    if line in (_LINE_QUARTE, _LINE_SEPTIME):
                        cmd_y = _clamp(opp_mid_z_rel * 1.6, 0.08, 0.34)
                    else:
                        cmd_y = _clamp(opp_mid_z_rel * 1.6, -0.34, -0.08)
                else:
                    line = adapt_parry
                    self._parry_line = line
                    fw = _FW_RETREAT if (dist < 2.55 and opp_vx > 0.75) else _FW_IDLE
                    arm = _ARM_NEUTRAL
                    cmd_p = -0.18
                    cmd_y = 0.08 if line == _LINE_QUARTE else -0.08

        # =============================================================
        # LAYER 5: NEUTRAL / SIMULTANEOUS RHYTHM BREAKER (obs[43] == 0.0)
        # =============================================================
        else:
            if self._opp_rush_ema > 0.55 and self._exch_tick < 16:
                mode = 1
            else:
                mode = (self._exch_idx + self._consec_halts) % 3

            if mode == 1 and self._exch_tick < 10 and dist > 2.25 and (opp_vx > 0.20 or self._exch_tick < 6):
                # Absence-of-blade micro-yield off the line -> avoids simultaneous collisions vs rushers!
                fw = _FW_IDLE
                arm = _ARM_NEUTRAL
                line = adapt_parry
                cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line)
            elif dist > 2.34:
                # If opponent is stationary/passive after 7 ticks, seize undisputed Attack RoW BEFORE they can set PiL!
                opp_passive = (self._exch_tick >= 8 and opp_vx < 0.20)
                if opp_passive or self._exch_tick > 26 or score_diff < 0.0:
                    fw = _FW_ADVANCE
                    arm = _ARM_EXTEND if (opp_arm < 0.72 or dist > 2.60) else _ARM_NEUTRAL
                    line = _LINE_SIXTE if (self._exch_idx % 2 == 0) else _LINE_QUARTE
                else:
                    fw = _FW_ADVANCE if (mode != 2 or (self._exch_tick % 14) < 10) else _FW_IDLE
                    arm = _ARM_NEUTRAL
                    line = _LINE_SIXTE if opp_mid_z_rel < 0.0 else _LINE_QUARTE
                cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line, y_bias=-0.01)
                cmd_p = max(cmd_p, -0.26)
            else:
                # Inside 2.34 m in Neutral: crisp Beat-Attack if blade present, else open lunge!
                if opp_arm > 0.55 and dist > 2.08:
                    line = _LINE_QUARTE if opp_mid_z_rel < 0.0 else _LINE_SIXTE
                    fw = _FW_ADVANCE
                    arm = _ARM_EXTEND
                    cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line)
                    cmd_y = _clamp(opp_mid_z_rel * 1.9, -0.45, 0.45)
                else:
                    line = self._open_finish_line(opp_line, opp_arm, opp_mid_z_rel, dist)
                    fw = _FW_LUNGE if dist < 2.26 else _FW_ADVANCE
                    arm = _ARM_EXTEND
                    cmd_p, cmd_y = self._torso_aim(dist, my_fw, my_arm, line, opp_fw, opp_line, y_bias=-0.02)

        fw = self._safe_fw(fw, my_pos, my_fw)
        self._prev_phase = phase
        self._prev_row = row
        self._prev_my_fw = my_fw
        return np.array([fw, arm, line, cmd_p, cmd_y], dtype=np.float32)
