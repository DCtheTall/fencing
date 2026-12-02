"""Coach Vega — Olympic FIE Foil Bot (`VegaBot`) for `foil_v0` (`blade_segments=10`).

Pure-Python, zero-ML, 100% deterministic heuristic Foil coach synthesizing:
  1. Point-in-Line Maestro (FIE t.84 priority, beat-deception, torso stop-hits)
  2. Forte x Balance Bind (`bind_loss`) & Parry-Riposte / Beat-Attack Enforcer
  3. 10-Segment High-to-Low Torso Flick & Broken-Tempo Compound March
  4. Zero-Planting (15-tick reversal memory) + Zero-OOB Rear-Boundary Shield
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
_FW_RECOV = 4
_FW_FLECHE = 5

# Arm commands
_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

# Guard lines (fencer.rs: Quarte=-0.15z, Sixte=+0.16z, Septime=-0.16z low, Octave=+0.18z low)
_L_Q4 = 0
_L_S6 = 1
_L_S7 = 2
_L_O8 = 3


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class VegaBot(BaseFencerBot):
    """Olympic FIE Foil heuristic bot (`weapon="foil"`, `blade_segments=10`)."""

    name: str = "VegaBot"

    def __init__(self) -> None:
        self.reset(0, "foil")

    def reset(self, side: int = 0, weapon: str = "foil") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._tick = 0
        self._phrase_tick = 0

        # Zero-Planting reversal memory (REVERSAL_MEMORY_SECS = 0.22s -> 16-tick conservative guard)
        self._adv_mem = 0
        self._ret_mem = 0
        self._last_step_dir = 0

        # Phrase / RoW / opponent telemetry
        self._prev_phase = 0
        self._prev_row = 0.0
        self._prev_score_diff = 0.0
        self._consec_halts = 0
        self._prev_opp_n4_z = 0.0
        self._prev_opp_n1_z = 0.0
        self._prev_dist = 4.0
        self._standoff_ticks = 0
        self._pil_mode_ticks = 0
        self._pil_cooldown = 0
        self._opp_aggro_ema = 0.0
        self._opp_idle_high_ema = 0.0
        self._opp_pil_ticks = 0

        # Tactical state timers
        self._riposte_timer = 0
        self._riposte_line = _L_Q4
        self._parry_hold_ticks = 0
        self._bind_stage = 0       # 0=none, 1=gather, 2=sweep-bind
        self._bind_timer = 0
        self._bind_target_line = _L_Q4
        self._flick_stage = 0      # 0=none, 1=cock-high, 2=whip-snap-drive
        self._flick_timer = 0
        self._flick_cooldown = 0
        self._flick_line = _L_Q4
        self._feint_timer = 0
        self._feint_line = _L_S6
        self._lunge_lock_line = -1
        self._lunge_hold_ticks = 0

    def _safe_footwork(self, desired_fw: int, my_fw: int, my_vx: float, my_pos: float) -> int:
        # Update 16-tick directional reversal memory (strictly exceeds 0.22s = 13.2 ticks -> 0 Planting)
        if my_fw in (1, 2):  # StepReach / StepClose
            if my_vx > 0.01:
                self._last_step_dir = 1
                self._adv_mem = 16
            elif my_vx < -0.01:
                self._last_step_dir = -1
                self._ret_mem = 16
            elif self._last_step_dir > 0:
                self._adv_mem = 16
            elif self._last_step_dir < 0:
                self._ret_mem = 16
        else:
            if self._adv_mem > 0:
                self._adv_mem -= 1
            if self._ret_mem > 0:
                self._ret_mem -= 1

        # Hard rear-boundary OOB shield (-7.0 m is rear OOB touch penalty)
        if my_pos < -6.05 and desired_fw == _FW_RET:
            desired_fw = _FW_ADV if self._ret_mem == 0 else _FW_IDLE
        elif my_pos < -5.45 and desired_fw == _FW_RET:
            desired_fw = _FW_IDLE

        # Zero-Planting guard: never reverse direction while opposite memory is active
        if desired_fw == _FW_RET and self._adv_mem > 0:
            desired_fw = _FW_IDLE
        elif desired_fw == _FW_ADV and self._ret_mem > 0:
            desired_fw = _FW_IDLE

        # Pre-arm memory when initiating a fresh step from EnGarde
        if desired_fw == _FW_ADV and my_fw == 0:
            self._last_step_dir = 1
            self._adv_mem = 16
        elif desired_fw == _FW_RET and my_fw == 0:
            self._last_step_dir = -1
            self._ret_mem = 16

        return desired_fw

    def _torso_pitch(self, opp_fw: int, line: int, opp_arm: float = 0.5) -> float:
        """Normalized wrist_pitch targeting valid Torso (pelvis..chest), avoiding Mask, Arm & Legs."""
        if line in (_L_S7, _L_O8):
            # Low guard sits ~0.34m lower + has -0.14 rad internal offset -> +0.40 aims cleanly up into valid Torso!
            return 0.24 if opp_fw in (4, 5) else 0.40
        # High guard (Quarte/Sixte) has +0.04 rad internal offset.
        if opp_fw in (4, 5):  # Opponent lunging / lunge hold (pelvis drops 0.84 -> 0.46 m)
            base_p = -0.35
        elif opp_fw == 7:     # Opponent fleche
            base_p = -0.25
        elif opp_arm < 0.45:
            # Opponent's neutral/retracted arm sits across upper chest (y~1.18m) -> aim lower torso (y~0.98m) underneath it!
            base_p = -0.31
        else:
            base_p = -0.20
        # If consecutive halts occurred with no score change (off-target white light!), shift lower to clear arm
        if self._consec_halts > 0:
            base_p = _clamp(base_p - 0.05 * min(self._consec_halts, 2), -0.38, -0.16)
        return base_p

    def _my_guard_z(self, line: int) -> float:
        """Approximate ego-frame lateral z of our sword wrist (shoulder +0.105 + line_lat)."""
        if line == _L_Q4:
            return -0.045
        if line == _L_S6:
            return 0.265
        if line == _L_S7:
            return -0.055
        return 0.285  # _L_O8

    def _torso_aim(self, opp_n1_z: float, my_line: int, prefer_line: int | None = None) -> tuple[int, float]:
        """Choose guard line and exact wrist_yaw to strike valid Torso (z=0, r=0.145m) cleanly."""
        # Convert opponent's guard z (relative to our current guard) into ego world z
        opp_g_world_z = self._my_guard_z(my_line) + opp_n1_z

        if prefer_line is not None:
            line = prefer_line
        else:
            # Prefer Quarte (-0.045z, shortest straight line to z=0 torso!) unless opp guard blocks inside
            line = _L_S6 if opp_g_world_z < -0.03 else _L_Q4

        # Offset target slightly away from opponent's guard while staying strictly inside Torso ([-0.08, +0.08])
        target_z = -0.05 if opp_g_world_z > 0.02 else (0.05 if opp_g_world_z < -0.02 else 0.0)
        my_g_z = self._my_guard_z(line)
        dz = target_z - my_g_z
        # blade_len = 0.88 m, MAX_WRIST_YAW = 0.85 rad -> yaw_norm ≈ atan2(dz, 0.86) / 0.85
        yaw = _clamp(math.atan2(dz, 0.86) / 0.85, -0.52, 0.45)
        return line, yaw

    def _parry_command(
        self, opp_n2_y: float, opp_n2_z: float, opp_n4_y: float, opp_n4_z: float, my_line: int, opp_fw: int, opp_line: int = 0
    ) -> tuple[int, float, float]:
        """Exact 3D Forte Parry: tracks incoming blade's (y, z) and covers low lines (Septime/Octave) too."""
        my_g_z = self._my_guard_z(my_line)
        opp_mid_world_z = my_g_z + 0.55 * opp_n4_z + 0.45 * opp_n2_z

        # If opponent attacks in a low line (Septime=2 or Octave=3), drop to low-line forte parry!
        if opp_line in (_L_S7, _L_O8):
            if opp_mid_world_z >= 0.04:
                return _L_O8, 0.22, -0.34
            return _L_S7, 0.22, 0.16

        if opp_mid_world_z >= 0.04:
            # Threat is on our +z (outside / Sixte) side -> close Sixte with strong forte angle!
            p_line = _L_S6
            p_yaw = -0.36
        else:
            # Threat is on our inside/centerline -> close Quarte with strong forte angle!
            p_line = _L_Q4
            p_yaw = 0.20

        # Track actual 3D vertical height of opponent's incoming blade relative to our guard
        opp_mid_y = 0.55 * opp_n4_y + 0.45 * opp_n2_y
        raw_p = math.atan2(opp_mid_y, 0.58) / 0.85 - 0.04
        lo_p = -0.22 if opp_mid_y > -0.18 else -0.28
        p_pitch = _clamp(raw_p, lo_p, 0.10)
        return p_line, p_pitch, p_yaw

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1

        dist = float(obs[0]) * 7.0
        closing_v = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))
        opp_n1_z = float(obs[32])
        opp_n2_y = float(obs[34])
        opp_n2_z = float(obs[35])
        opp_n4_y = float(obs[40])
        opp_n4_z = float(obs[41])

        row = float(obs[43])
        clock_norm = float(obs[45])
        score_diff = float(obs[46]) * 15.0
        phase = int(round(float(obs[47]) * 4.0))

        opp_tip_vz = (opp_n4_z - self._prev_opp_n4_z) * 60.0
        self._prev_opp_n4_z = opp_n4_z
        self._prev_opp_n1_z = opp_n1_z

        # Reset phrase-local state on halts / touch resets (BoutPhase: 0=Fence, 1=Lockout)
        if phase not in (0, 1):
            if self._prev_phase in (0, 1) and phase == 2:
                # Track whether halt was an off-target/simultaneous no-score vs a scored touch
                if abs(score_diff - self._prev_score_diff) < 0.1:
                    self._consec_halts = min(self._consec_halts + 1, 4)
                else:
                    self._consec_halts = 0
                self._prev_score_diff = score_diff
            self._phrase_tick = 0
            self._adv_mem = 0
            self._ret_mem = 0
            self._last_step_dir = 0
            self._standoff_ticks = 0
            self._pil_mode_ticks = 0
            self._pil_cooldown = 0
            self._riposte_timer = 0
            self._parry_hold_ticks = 0
            self._bind_stage = 0
            self._bind_timer = 0
            self._flick_stage = 0
            self._flick_timer = 0
            self._feint_timer = 0
            self._lunge_lock_line = -1
            self._lunge_hold_ticks = 0
            self._prev_row = row
            self._prev_phase = phase
            return {"footwork": _FW_IDLE, "arm": _ARM_NEUT, "line": _L_S6, "wrist_pitch": -0.18, "wrist_yaw": -0.12}

        self._phrase_tick += 1
        if self._flick_cooldown > 0:
            self._flick_cooldown -= 1
        if self._pil_cooldown > 0:
            self._pil_cooldown -= 1

        # Track opponent aggression & TRUE stationary Point-in-Line (NEVER trigger on marching attackers!)
        opp_is_lunging = opp_fw in (4, 5, 7)
        opp_fwd_v = closing_v - my_vx
        opp_advancing = opp_fwd_v > 0.35 or opp_is_lunging
        self._opp_aggro_ema = 0.96 * self._opp_aggro_ema + 0.04 * (1.0 if opp_advancing else 0.0)
        is_idle_high = 1.0 if (opp_fw == 0 and opp_line in (_L_Q4, _L_S6)) else 0.0
        self._opp_idle_high_ema = 0.96 * self._opp_idle_high_ema + 0.04 * is_idle_high
        if opp_arm >= 0.82 and opp_fw == 0 and opp_fwd_v < 0.20 and row < -0.5:
            self._opp_pil_ticks += 1
        else:
            self._opp_pil_ticks = max(0, self._opp_pil_ticks - 3)

        if dist > 2.20 and abs(closing_v) < 0.30:
            self._standoff_ticks += 1
        else:
            self._standoff_ticks = 0

        # Detect Attack-No / opponent lunge recovery when RoW just flipped to neutral or ours -> immediate punish!
        if self._prev_row < -0.5 and row >= 0.0 and opp_fw in (5, 6) and 1.55 < dist < 2.45:
            self._riposte_timer = 18
            self._riposte_line = _L_Q4 if (self._my_guard_z(my_line) + opp_n1_z) >= -0.02 else _L_S6
        if self._prev_row < -0.5 and row > 0.5:
            self._riposte_timer = 22
            # Riposte away from where opponent's guard currently sits
            self._riposte_line = _L_Q4 if (self._my_guard_z(my_line) + opp_n1_z) >= -0.02 else _L_S6
            self._bind_stage = 0
            self._flick_stage = 0
        elif self._riposte_timer > 0:
            self._riposte_timer -= 1

        # Track lunge hold duration so we recover cleanly instead of getting stuck
        if my_fw == 5:  # LungeHold
            self._lunge_hold_ticks += 1
        else:
            self._lunge_hold_ticks = 0

        # ---------------------------------------------------------------------
        # PRIORITY 0: Crisp LungeHold recovery if we missed (never linger in LungeHold!)
        # ---------------------------------------------------------------------
        if my_fw == 5 and self._lunge_hold_ticks >= 3 and dist > 1.65:
            line, yaw = self._torso_aim(opp_n1_z, my_line)
            pitch = self._torso_pitch(opp_fw, line, opp_arm)
            self._prev_row = row
            self._prev_phase = phase
            return {"footwork": _FW_RECOV, "arm": _ARM_EXT, "line": line, "wrist_pitch": pitch, "wrist_yaw": yaw}

        # ---------------------------------------------------------------------
        # PRIORITY 1: Close-quarters infighting (< 1.38 m) -> ARM_RETRACT into Torso
        # ---------------------------------------------------------------------
        if dist < 1.38:
            if row < -0.5:
                p_line, p_pitch, p_yaw = self._parry_command(
                    opp_n2_y, opp_n2_z, opp_n4_y, opp_n4_z, my_line, opp_fw, opp_line
                )
                fw = self._safe_footwork(_FW_RET, my_fw, my_vx, my_pos)
                self._prev_row = row
                self._prev_phase = phase
                return {"footwork": fw, "arm": _ARM_RET, "line": p_line, "wrist_pitch": p_pitch, "wrist_yaw": p_yaw}
            line, yaw = self._torso_aim(opp_n1_z, my_line)
            pitch = self._torso_pitch(opp_fw, line, opp_arm)
            fw = self._safe_footwork(_FW_RET if dist < 1.15 else _FW_IDLE, my_fw, my_vx, my_pos)
            self._prev_row = row
            self._prev_phase = phase
            return {"footwork": fw, "arm": _ARM_RET, "line": line, "wrist_pitch": pitch, "wrist_yaw": yaw}

        # ---------------------------------------------------------------------
        # PRIORITY 2: Immediate Riposte after Parry or Beat (row > 0.5)
        # ---------------------------------------------------------------------
        if self._riposte_timer > 0 and row >= 0.0:
            line, yaw = self._torso_aim(opp_n1_z, my_line, prefer_line=self._riposte_line)
            pitch = self._torso_pitch(opp_fw, line)
            if 1.58 < dist < 2.45 and my_cd <= 0.01:
                fw = _FW_LUNGE
            elif dist >= 2.45:
                fw = _FW_ADV
            else:
                fw = _FW_IDLE
            fw = self._safe_footwork(fw, my_fw, my_vx, my_pos)
            self._prev_row = row
            self._prev_phase = phase
            return {"footwork": fw, "arm": _ARM_EXT, "line": line, "wrist_pitch": pitch, "wrist_yaw": yaw}

        # ---------------------------------------------------------------------
        # PRIORITY 3: Opponent holds RoW (row < -0.5) -> Forte Parry-Riposte OR Break PiL!
        # ---------------------------------------------------------------------
        if row < -0.5:
            self._flick_stage = 0
            # Subcase 3A: Opponent is holding a stationary Point-in-Line -> Beat-Attack to break it!
            if self._opp_pil_ticks >= 10 and not opp_is_lunging and dist > 1.78:
                # Actively sweep forte cross-line (Sixte <-> Quarte) while advancing to guarantee a clean BladeBeat!
                sweep_q4 = (self._tick // 7) % 2 == 0
                p_line = _L_Q4 if sweep_q4 else _L_S6
                p_yaw = 0.16 if p_line == _L_Q4 else -0.36
                p_pitch = -0.16
                if dist > 2.22:
                    fw = _FW_ADV
                    arm = _ARM_NEUT
                else:
                    fw = _FW_ADV if dist > 1.82 else _FW_IDLE
                    arm = _ARM_EXT
                fw = self._safe_footwork(fw, my_fw, my_vx, my_pos)
                self._prev_row = row
                self._prev_phase = phase
                return {"footwork": fw, "arm": arm, "line": p_line, "wrist_pitch": p_pitch, "wrist_yaw": p_yaw}

            # Subcase 3B: Opponent is attacking / marching / lunging -> Forte×Balance Parry-Riposte!
            if dist < 2.48:
                self._parry_hold_ticks += 1
                p_line, p_pitch, p_yaw = self._parry_command(
                    opp_n2_y, opp_n2_z, opp_n4_y, opp_n4_z, my_line, opp_fw, opp_line
                )

                # Brief 2-tick windup ONLY outside immediate strike range (> 2.16 m) so we NEVER
                # open our chest inside lunge/walk-in distance, while still injecting high lateral arm_drive!
                if 2.16 < dist < 2.42 and not opp_is_lunging and (self._parry_hold_ticks % 9) in (6, 7):
                    p_line = _L_S6 if p_line == _L_Q4 else _L_Q4
                    p_yaw = -0.36 if p_line == _L_S6 else 0.18

                # Anchor firmly (FW_IDLE, parry_mult=1.0!) in the prime forte-on-foible parry zone (1.74..2.20 m)
                if opp_is_lunging and dist > 2.04 and my_pos > -5.3:
                    fw = _FW_RET
                elif not opp_is_lunging and dist > 2.20 and my_pos > -5.3:
                    fw = _FW_RET
                elif dist < 1.74 and my_pos > -5.3:
                    fw = _FW_RET
                else:
                    fw = _FW_IDLE

                # Keep forte forward in engagement zone (< 2.38 m) so we intercept lunges with zero arm lag
                arm = _ARM_EXT if dist < 2.38 else _ARM_NEUT
                fw = self._safe_footwork(fw, my_fw, my_vx, my_pos)
                self._prev_row = row
                self._prev_phase = phase
                return {"footwork": fw, "arm": arm, "line": p_line, "wrist_pitch": p_pitch, "wrist_yaw": p_yaw}
            else:
                self._parry_hold_ticks = 0
                fw = _FW_RET if (opp_advancing and my_pos > -4.8) else _FW_IDLE
                fw = self._safe_footwork(fw, my_fw, my_vx, my_pos)
                line, yaw = self._torso_aim(opp_n1_z, my_line)
                self._prev_row = row
                self._prev_phase = phase
                return {"footwork": fw, "arm": _ARM_NEUT, "line": line, "wrist_pitch": self._torso_pitch(opp_fw, line), "wrist_yaw": yaw}

        self._parry_hold_ticks = 0

        # ---------------------------------------------------------------------
        # PRIORITY 4: Active 10-Segment High-to-Low Torso Flick (Seed 3)
        # ---------------------------------------------------------------------
        if self._flick_stage > 0:
            self._flick_timer -= 1
            if self._flick_stage == 1:
                pitch = 0.50
                line, yaw = self._torso_aim(opp_n1_z, my_line, prefer_line=self._flick_line)
                fw = _FW_ADV if dist > 1.85 else _FW_IDLE
                if self._flick_timer <= 0:
                    self._flick_stage = 2
                    self._flick_timer = 10
            else:
                pitch = -0.56 if self._flick_timer >= 7 else (-0.32 if opp_fw in (4, 5) else -0.22)
                line, yaw = self._torso_aim(opp_n1_z, my_line, prefer_line=self._flick_line)
                fw = _FW_LUNGE if (self._flick_timer >= 5 and dist > 1.58 and my_cd <= 0.01) else (
                    _FW_ADV if dist > 1.75 else _FW_IDLE
                )
                if self._flick_timer <= 0:
                    self._flick_stage = 0
                    self._flick_cooldown = 36

            fw = self._safe_footwork(fw, my_fw, my_vx, my_pos)
            self._prev_row = row
            self._prev_phase = phase
            return {"footwork": fw, "arm": _ARM_EXT, "line": line, "wrist_pitch": pitch, "wrist_yaw": yaw}

        # ---------------------------------------------------------------------
        # PRIORITY 5: Active 2-Stage Forte Bind / Prise de Fer (Seed 2)
        # ---------------------------------------------------------------------
        if self._bind_stage > 0:
            self._bind_timer -= 1
            if self._bind_stage == 1:
                if self._bind_timer > 6:
                    cur_line = _L_S6 if self._bind_target_line == _L_Q4 else _L_Q4
                    yaw = -0.34 if cur_line == _L_S6 else 0.10
                else:
                    cur_line = self._bind_target_line
                    yaw = 0.16 if cur_line == _L_Q4 else -0.38

                displaced = abs(opp_n4_z) > 0.13 or abs(opp_tip_vz) > 1.05
                if (row > 0.5 and displaced and self._bind_timer <= 6) or self._bind_timer <= 0:
                    self._bind_stage = 0
                    self._riposte_timer = 16
                    self._riposte_line = cur_line

                fw = _FW_ADV if dist > 1.80 else _FW_IDLE
                fw = self._safe_footwork(fw, my_fw, my_vx, my_pos)
                self._prev_row = row
                self._prev_phase = phase
                return {
                    "footwork": fw,
                    "arm": _ARM_EXT,
                    "line": cur_line,
                    "wrist_pitch": self._torso_pitch(opp_fw, cur_line),
                    "wrist_yaw": yaw,
                }

        # ---------------------------------------------------------------------
        # PRIORITY 6: Opening / Anti-Rusher Point-in-Line Maestro (Seed 1)
        # ---------------------------------------------------------------------
        # Against confirmed marchers (aggro_ema > 0.20), contest the middle from tick 1 with
        # Beat-Attack / Broken-Tempo March instead of surrendering 95% free Attack RoW!
        heavy_marcher_contest = (
            self._opp_aggro_ema > 0.20
            and row <= 0.0
        )
        passive_neutral_opp = opp_arm < 0.40 and self._phrase_tick > 18 and dist > 1.85
        need_offense = (
            self._pil_cooldown > 0
            or heavy_marcher_contest
            or passive_neutral_opp
            or self._standoff_ticks > 32
            or (self._phrase_tick > 28 and row <= 0.0 and self._opp_aggro_ema < 0.25)
            or (score_diff < 0.0 and self._phrase_tick > 30)
            or (clock_norm < 0.25 and score_diff <= 0.0)
        )
        if need_offense and self._pil_mode_ticks > 0:
            self._pil_cooldown = 85

        want_pil = (
            not need_offense
            and dist > 1.82
            and (
                (self._phrase_tick <= 26 and dist > 2.20)
                or (row > 0.5 and self._pil_mode_ticks > 0 and dist < 2.65 and self._standoff_ticks <= 28)
                or (self._opp_aggro_ema > 0.22 and self._opp_aggro_ema <= 0.30 and 1.90 < dist < 2.85 and row >= 0.0)
            )
        )

        if want_pil:
            self._pil_mode_ticks += 1
            if abs(opp_tip_vz) > 0.90 and dist < 2.60:
                d_line = _L_S6 if opp_n4_z < 0.0 else _L_Q4
                line, yaw = self._torso_aim(opp_n1_z, my_line, prefer_line=d_line)
                pitch = _clamp(self._torso_pitch(opp_fw, line) - 0.08, -0.38, -0.10)
            else:
                line, yaw = self._torso_aim(opp_n1_z, my_line)
                pitch = self._torso_pitch(opp_fw, line)

            if opp_is_lunging and row > 0.5:
                fw = _FW_IDLE
            elif dist > 2.60:
                fw = _FW_ADV if (self._tick % 20 < 8) else _FW_IDLE
            elif dist < 1.98 and row > 0.5 and my_cd <= 0.01:
                fw = _FW_LUNGE
            else:
                fw = _FW_IDLE

            fw = self._safe_footwork(fw, my_fw, my_vx, my_pos)
            self._prev_row = row
            self._prev_phase = phase
            return {"footwork": fw, "arm": _ARM_EXT, "line": line, "wrist_pitch": pitch, "wrist_yaw": yaw}

        self._pil_mode_ticks = 0

        # ---------------------------------------------------------------------
        # PRIORITY 7: Offensive Broken-Tempo March, Forte Bind, & Flick / Lunge Finish
        # ---------------------------------------------------------------------
        # 7A: If RoW is Neutral (0.0) and opponent's blade is in bind range -> 2-Stage Forte Bind!
        if abs(row) < 0.5 and 1.85 < dist < 2.42 and opp_arm > 0.40:
            self._bind_stage = 1
            self._bind_timer = 11
            my_g_z = self._my_guard_z(my_line)
            opp_mid_z = my_g_z + 0.5 * (opp_n2_z + opp_n4_z)
            self._bind_target_line = _L_Q4 if opp_mid_z >= 0.0 else _L_S6
            cur_line = _L_S6 if self._bind_target_line == _L_Q4 else _L_Q4
            yaw = -0.34 if cur_line == _L_S6 else 0.10
            fw = self._safe_footwork(_FW_ADV if dist > 2.00 else _FW_IDLE, my_fw, my_vx, my_pos)
            self._prev_row = row
            self._prev_phase = phase
            return {
                "footwork": fw,
                "arm": _ARM_EXT,
                "line": cur_line,
                "wrist_pitch": self._torso_pitch(opp_fw, cur_line),
                "wrist_yaw": yaw,
            }

        # 7B: Striking range (1.58 .. 2.34 m; tighten to 2.08 m vs retreating/neutral defenders so lunge hits Torso, not Arm!)
        opp_retreating = (my_vx - closing_v) < -0.30
        strike_max = 2.08 if (opp_arm < 0.45 or opp_retreating) else 2.34
        if 1.58 < dist < strike_max:
            opp_g_world_z = self._my_guard_z(my_line) + opp_n1_z
            if (
                row > 0.5
                and opp_arm > 0.62
                and abs(opp_g_world_z) < 0.14
                and dist < 2.15
                and self._flick_cooldown == 0
                and my_fw == 0
                and my_cd <= 0.01
            ):
                self._flick_stage = 1
                self._flick_timer = 2
                self._flick_line = _L_Q4 if opp_g_world_z >= 0.0 else _L_S6
                line, yaw = self._torso_aim(opp_n1_z, my_line, prefer_line=self._flick_line)
                fw = self._safe_footwork(_FW_ADV, my_fw, my_vx, my_pos)
                self._prev_row = row
                self._prev_phase = phase
                return {"footwork": fw, "arm": _ARM_EXT, "line": line, "wrist_pitch": 0.50, "wrist_yaw": yaw}

            # Compound Low-Line Disengage (Septime/Octave) underneath stationary high-line parry turtles!
            if (
                row > 0.5
                and opp_fw == 0
                and opp_line in (_L_Q4, _L_S6)
                and (self._opp_idle_high_ema > 0.42 or self._consec_halts > 0)
                and dist < 2.02
            ):
                # Lock low_line during LungeDrive so blade never whips sideways mid-thrust!
                if my_fw == 4 and self._lunge_lock_line in (_L_S7, _L_O8):
                    low_line = self._lunge_lock_line
                else:
                    low_line = _L_O8 if opp_line == _L_S6 else _L_S7
                    self._lunge_lock_line = low_line
                line, yaw = self._torso_aim(opp_n1_z, my_line, prefer_line=low_line)
                pitch = self._torso_pitch(opp_fw, line, opp_arm)
            else:
                if my_fw != 4:
                    self._lunge_lock_line = -1
                line, yaw = self._torso_aim(opp_n1_z, my_line, prefer_line=_L_Q4 if opp_arm < 0.45 else None)
                pitch = self._torso_pitch(opp_fw, line, opp_arm)
            if my_cd <= 0.01:
                if row > 0.5 and opp_retreating and dist > 1.85 and my_pos > -4.5:
                    fw = _FW_FLECHE
                else:
                    fw = _FW_LUNGE
            else:
                fw = _FW_ADV
            fw = self._safe_footwork(fw, my_fw, my_vx, my_pos)
            self._prev_row = row
            self._prev_phase = phase
            return {"footwork": fw, "arm": _ARM_EXT, "line": line, "wrist_pitch": pitch, "wrist_yaw": yaw}

        # 7C: Broken-Tempo March outside striking range (dist >= 2.36 m)
        march_cycle = self._tick % 20
        fw = _FW_ADV if march_cycle < 14 else _FW_IDLE
        arm = _ARM_EXT if (row > 0.5 or dist < 2.95) else _ARM_NEUT
        feint_pref = _L_Q4 if (self._tick % 32 < 16) else _L_S6
        line, yaw = self._torso_aim(opp_n1_z, my_line, prefer_line=feint_pref)
        pitch = self._torso_pitch(opp_fw, line)
        fw = self._safe_footwork(fw, my_fw, my_vx, my_pos)
        self._prev_row = row
        self._prev_phase = phase
        return {"footwork": fw, "arm": arm, "line": line, "wrist_pitch": pitch, "wrist_yaw": yaw}
