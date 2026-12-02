"""HeliosBot — Coach Helios's Pure-Heuristic Olympic Épée Bot (`epee_v1`).

Engineered specifically for `sim-core` v1 breaking physics (`blade_segments=10`,
exact-Jacobian smooth blade-on-blade binds, FIE rear piste-boundary touch
penalties at ±7.0 m, and exact FIE double-touch non-increment):

1. Zero-Planting Micro-Measure & Rear-Boundary Mastery:
   - Tracks `REVERSAL_MEMORY_SECS` (0.22 s -> 15 ticks) for zero `Planting (3)` freezes.
   - Hard rear-boundary safety invariant (`my_pos > -5.95 m`) + rear-anchor counter-time.
   - Active rear-line herding (`opp_pos >= 4.40 m`) to walk retreating fencers toward
     the +7.0 m boundary or pin them without pull-short escape room.
2. Exact-Jacobian Smooth Prise de Fer & Closed-Loop Bind Verification:
   - Exploits `collision.rs` linear `arm_drive` bracing and zero-restitution sliding
     binds (`Quarte <-> Sixte`) with closed-loop `obs[30..42]` tip-displacement checks
     before launching Bind-Flèches or Opposition Lunges.
3. Flat Horizontal Reach, Matched-Line Opposition Defense & Infighting Retraction:
   - Keeps stop-hit / recovery pitch flat (`cos(pitch) >= 0.98`) for maximum reach.
   - Matches `Sixte (1)` opposition against incoming `Sixte (1)` lunges, uses straight
     `Quarte (0)` against Flèches, never straight-lunges into extended `Recovering`,
     and retracts (`ARM_RETRACT`) inside `1.48 m` for clean infighting touches.
4. Online Outcome-Driven Adaptation & 10-Segment Multi-Line Threats:
   - Tracks opponent retreat/lunge/extension/Sixte EMAs AND a per-touch single-light
     loss + double-touch streak ledger to switch seamlessly between Herding Bind-Press,
     Counter-Time Forearm Sniping, 10-seg Wrist Flicks, and Low-Line Disengages.

Pure Python heuristic ONLY (zero ML/RL/trained weights). Deterministic given `reset()`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade,obs,sim}.rs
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
_LINE_QUARTE = 0   # High inside  (y=+0.02, z=-0.15)
_LINE_SIXTE = 1    # High outside (y=+0.02, z=+0.16)
_LINE_SEPTIME = 2  # Low inside   (y=-0.34, z=-0.16)
_LINE_OCTAVE = 3   # Low outside  (y=-0.34, z=+0.18)

# Observed FootworkState codes (fencer.rs)
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7

# (line_y, line_lat, pitch_bias)
_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),
    (0.02, 0.16, 0.04),
    (-0.34, -0.16, -0.14),
    (-0.34, 0.18, -0.14),
)


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


class HeliosBot(BaseFencerBot):
    """Coach Helios's pure-heuristic Olympic Épée fencer (`epee_v1`)."""

    name: str = "HeliosBot"

    def __init__(self, mode: str = "seed3_synthesis") -> None:
        self._mode = mode
        self._side = 0
        self._weapon = "epee"
        self._rng = 0x501A_4150_2026_0001
        self._reset_bout_state()

    def _next_u32(self) -> int:
        # Deterministic xorshift64*
        x = self._rng
        x ^= (x >> 12) & 0xFFFF_FFFF_FFFF_FFFF
        x ^= (x << 25) & 0xFFFF_FFFF_FFFF_FFFF
        x ^= (x >> 27) & 0xFFFF_FFFF_FFFF_FFFF
        self._rng = x
        return ((x * 0x2545_F491_4F6C_DD1D) >> 32) & 0xFFFF_FFFF

    def _rand_float(self) -> float:
        return self._next_u32() / 4294967296.0

    def reset(self, side: int = 0, weapon: str = "epee") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        # Deterministic per-side seed
        self._rng = (0x501A_4150_2026_0001 ^ ((self._side + 1) * 0x9E37_79B9_7F4A_7C15)) & 0xFFFF_FFFF_FFFF_FFFF
        if self._rng == 0:
            self._rng = 0x501A_4150_2026_0001
        self._reset_bout_state()

    def _reset_bout_state(self) -> None:
        self._tick = 0
        self._exchange_tick = 0
        self._last_phase = 0
        self._prev_score_diff = 0
        self._consec_doubles = 0
        self._consec_losses = 0

        # Online per-touch outcome ledger
        self._last_my_action_tag = "neutral"  # "lunge", "fleche", "bind", "defense", "neutral"
        self._lunge_losses = 0
        self._lunge_wins = 0
        self._defense_losses = 0
        self._sixte_def_losses = 0
        self._bind_wins = 0
        self._bind_losses = 0
        self._touch_count = 0

        # Wrist smoothing (keeps CoM swing_instability == 0)
        self._prev_pitch = 0.0
        self._prev_yaw = 0.0

        # Zero-planting reversal memory (REVERSAL_MEMORY_SECS = 0.22 s -> 15 ticks)
        self._adv_mem = 0
        self._ret_mem = 0

        # Lunge / attack state machines
        self._my_lunge_ticks = 0
        self._target_lunge_ticks = 14
        self._attack_line = _LINE_SIXTE
        self._attack_target = "chest"  # "chest", "forearm", "thigh"
        self._opp_lunge_ticks = 0

        # Smooth Prise de Fer Bind state machine
        self._bind_stage = 0  # 0=idle, 1=engage_prep, 2=sweep_across, 3=verify_and_launch
        self._bind_timer = 0
        self._bind_prep_line = _LINE_QUARTE
        self._bind_finish_line = _LINE_SIXTE
        self._bind_cd = 0
        self._bind_prev_opp_tip_z = 0.0

        # Hand-first pre-lunge / pre-fleche trigger
        self._pre_attack_ticks = 0
        self._pre_attack_line = _LINE_SIXTE
        self._pre_attack_is_fleche = False
        self._pre_attack_depth = 14
        self._pre_attack_target = "chest"

        # 10-segment wrist flick mini-state
        self._flick_stage = 0  # 0=off, 1=windup, 2=snap
        self._flick_timer = 0
        self._flick_cd = 0

        # Broken-tempo footwork cadence
        self._cadence_period = 22
        self._cadence_offset = 0
        self._cadence_hold = 6

        # Opponent profiling (sliding-window EMAs)
        self._opp_prev_fw = _ST_EN_GARDE
        self._opp_lunge_ema = 0.0
        self._opp_ret_ema = 0.0
        self._opp_ext_ema = 0.35
        self._opp_sixte_ema = 0.50
        self._opp_adv_ema = 0.0
        self._opp_low_ema = 0.0
        self._opp_fleche_count = 0

    def _on_touch_transition(self, new_score_diff: int) -> None:
        delta = new_score_diff - self._prev_score_diff
        self._touch_count += 1
        if delta == 0:
            self._consec_doubles += 1
        elif delta > 0:
            self._consec_doubles = 0
            self._consec_losses = 0
            if self._last_my_action_tag == "lunge":
                self._lunge_wins += 1
            elif self._last_my_action_tag == "bind":
                self._bind_wins += 1
        else:
            self._consec_doubles = 0
            self._consec_losses += 1
            if self._last_my_action_tag in ("lunge", "fleche"):
                self._lunge_losses += 1
            elif self._last_my_action_tag == "bind":
                self._bind_losses += 1
            elif self._last_my_action_tag == "defense":
                self._defense_losses += 1
        self._prev_score_diff = new_score_diff

    def _reset_exchange_state(self) -> None:
        self._exchange_tick = 0
        self._adv_mem = 0
        self._ret_mem = 0
        self._my_lunge_ticks = 0
        self._opp_lunge_ticks = 0
        self._bind_stage = 0
        self._bind_timer = 0
        self._bind_cd = 0
        self._pre_attack_ticks = 0
        self._flick_stage = 0
        self._flick_timer = 0
        self._flick_cd = 0
        self._last_my_action_tag = "neutral"
        # Randomize broken-tempo cadence deterministically each phrase
        self._cadence_period = 18 + (self._next_u32() % 13)  # 18..30 ticks
        self._cadence_offset = self._next_u32() % self._cadence_period
        self._cadence_hold = 4 + (self._next_u32() % 5)  # 4..8 ticks

    def _estimate_my_guard(
        self, my_fw: int, my_arm: float, my_line: int
    ) -> tuple[float, float, float]:
        """Estimate own guard (x, y, z) relative to own root_x in ego frame."""
        # Hip height & torso lean during lunge
        if my_fw == _ST_LUNGE_DRIVE:
            t = _clamp(self._my_lunge_ticks / 16.0, 0.0, 1.0)
            s = t * t * (3.0 - 2.0 * t)
            hip_y = 0.84 - 0.36 * s
            lean = 0.08 + 0.28 * s
        elif my_fw == _ST_LUNGE_HOLD:
            hip_y = 0.48
            lean = 0.36
        elif my_fw == _ST_RECOVERING:
            hip_y = 0.68
            lean = 0.20
        else:
            hip_y = 0.84
            lean = 0.08

        chest_y = hip_y + 0.50 * math.cos(lean)
        line_y, line_lat, _ = _LINE_OFFSETS[my_line]
        arm_reach = 0.06 + 0.585 * my_arm
        gx = 0.18 + 0.50 * math.sin(lean) + arm_reach
        gy = chest_y + line_y
        gz = 0.10 + line_lat
        return gx, gy, gz

    def _aim_at_rel(
        self,
        dx: float,
        dy: float,
        dz: float,
        line: int,
        pitch_lo: float = -0.22,
        pitch_hi: float = 0.28,
        yaw_lim: float = 0.58,
    ) -> tuple[float, float]:
        """Convert guard-relative (dx, dy, dz) into normalized wrist_pitch, wrist_yaw."""
        horiz = max(0.28, dx)
        raw_p = math.atan2(dy, horiz)
        raw_y = math.atan2(dz, horiz)
        # Account for guard-line pitch bias
        _, _, p_bias = _LINE_OFFSETS[line]
        cmd_p = _clamp((raw_p - p_bias) / _MAX_WRIST, pitch_lo, pitch_hi)
        cmd_y = _clamp(raw_y / _MAX_WRIST, -yaw_lim, yaw_lim)
        return cmd_p, cmd_y

    def _smooth_wrist(
        self, target_p: float, target_y: float, max_step: float = 0.22
    ) -> tuple[float, float]:
        dp = _clamp(target_p - self._prev_pitch, -max_step, max_step)
        dy = _clamp(target_y - self._prev_yaw, -max_step, max_step)
        p = _clamp(self._prev_pitch + dp, -1.0, 1.0)
        y = _clamp(self._prev_yaw + dy, -1.0, 1.0)
        self._prev_pitch = p
        self._prev_yaw = y
        return p, y

    def _safe_advance(self, my_pos: float) -> int:
        if self._ret_mem > 0:
            return _FW_IDLE
        return _FW_ADVANCE

    def _safe_retreat(self, my_pos: float, my_vx: float) -> int:
        # HARD REAR-BOUNDARY INVARIANT: never step off -7.0 m!
        if my_pos <= -5.95 or (my_pos <= -5.65 and my_vx < -0.4):
            return _FW_IDLE
        if self._adv_mem > 0:
            return _FW_IDLE
        return _FW_RETREAT

    def _pack(
        self, fw: int, arm: int, line: int, pitch: float, yaw: float, max_step: float = 0.22
    ) -> dict[str, float | int]:
        # Final boundary safety guard on FW_RETREAT handled by caller; smooth wrist here
        p, y = self._smooth_wrist(pitch, yaw, max_step=max_step)
        # Update reversal memory based on commanded footwork (16 ticks > 0.22 s -> 0 Planting ticks)
        if fw == _FW_ADVANCE:
            self._adv_mem = 16
        elif fw == _FW_RETREAT:
            self._ret_mem = 16
        return {
            "footwork": int(fw),
            "arm": int(arm),
            "line": int(line),
            "wrist_pitch": float(p),
            "wrist_yaw": float(y),
        }

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1

        # Unpack core observation values
        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_vel = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * _PISTE_HALF_LEN
        my_vx = float(obs[3]) * 5.0
        opp_pos = my_pos + dist
        opp_vx_toward = closing_vel - my_vx  # >0 moving toward me, <0 retreating

        my_com = float(obs[4])
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_com = float(obs[9])
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_cd = float(obs[11])
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent blade points in ego frame relative to self guard
        opp_n1_x, opp_n1_y, opp_n1_z = float(obs[30]), float(obs[31]), float(obs[32])
        opp_n2_x, opp_n2_y, opp_n2_z = float(obs[33]), float(obs[34]), float(obs[35])
        opp_tip_x, opp_tip_y, opp_tip_z = float(obs[39]), float(obs[40]), float(obs[41])

        # Own blade tip relative to self guard (for bend/contact checks)
        my_tip_x, my_tip_y, my_tip_z = float(obs[27]), float(obs[28]), float(obs[29])

        clock_norm = float(obs[45])
        score_diff = int(round(float(obs[46]) * 15.0))
        phase = int(round(float(obs[47]) * 4.0))

        # Phase transition handling
        if phase != self._last_phase:
            if phase == 2:  # TouchScored
                self._on_touch_transition(score_diff)
                self._reset_exchange_state()
            elif phase == 3:  # HaltCorpsACorps
                self._reset_exchange_state()
            self._last_phase = phase

        # Non-active phases (TouchScored, Halt, MatchOver)
        if phase >= 2:
            self._prev_pitch *= 0.8
            self._prev_yaw *= 0.8
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_NEUTRAL,
                "line": _LINE_QUARTE,
                "wrist_pitch": 0.0,
                "wrist_yaw": 0.0,
            }

        self._exchange_tick += 1

        # Decay reversal memory and cooldowns
        if self._adv_mem > 0:
            self._adv_mem -= 1
        if self._ret_mem > 0:
            self._ret_mem -= 1
        if self._bind_cd > 0:
            self._bind_cd -= 1
        if self._flick_cd > 0:
            self._flick_cd -= 1

        # Also refresh reversal memory from actual observed step states
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if my_vx > 0.12:
                self._adv_mem = max(self._adv_mem, 16)
            elif my_vx < -0.12:
                self._ret_mem = max(self._ret_mem, 16)

        # Track lunge durations
        if my_fw == _ST_LUNGE_DRIVE:
            self._my_lunge_ticks += 1
        else:
            self._my_lunge_ticks = 0

        if opp_fw == _ST_LUNGE_DRIVE:
            self._opp_lunge_ticks += 1
        else:
            self._opp_lunge_ticks = 0

        if opp_fw == _ST_FLECHE and self._opp_prev_fw != _ST_FLECHE:
            self._opp_fleche_count += 1
        self._opp_prev_fw = opp_fw

        # Update sliding-window opponent EMAs (alpha = 0.015 -> ~66 tick window)
        a = 0.015
        self._opp_lunge_ema += a * ((1.0 if opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE) else 0.0) - self._opp_lunge_ema)
        self._opp_ret_ema += a * ((1.0 if (opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and opp_vx_toward < -0.25) else 0.0) - self._opp_ret_ema)
        self._opp_adv_ema += a * ((1.0 if (opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and opp_vx_toward > 0.25) else 0.0) - self._opp_adv_ema)
        self._opp_ext_ema += a * ((1.0 if opp_arm > 0.52 else 0.0) - self._opp_ext_ema)
        self._opp_sixte_ema += a * ((1.0 if opp_line == _LINE_SIXTE else 0.0) - self._opp_sixte_ema)
        self._opp_low_ema += a * ((1.0 if opp_line in (_LINE_SEPTIME, _LINE_OCTAVE) else 0.0) - self._opp_low_ema)

        # Reconstruct opponent guard & body targets in our guard-relative frame
        my_gx, my_gy, my_gz = self._estimate_my_guard(my_fw, my_arm, my_line)

        # Opponent torso height estimate (accounting for lunge hip-drop)
        if opp_fw == _ST_LUNGE_DRIVE:
            ot = _clamp(self._opp_lunge_ticks / 15.0, 0.0, 1.0)
            opp_chest_y = 1.28 - 0.34 * ot
        elif opp_fw == _ST_LUNGE_HOLD:
            opp_chest_y = 0.94
        elif opp_fw == _ST_RECOVERING:
            opp_chest_y = 1.12
        else:
            opp_chest_y = 1.26

        # Reconstructed opponent bell guard relative to our guard
        opp_gx_raw = 2.0 * opp_n1_x - opp_n2_x
        opp_gy_raw = 2.0 * opp_n1_y - opp_n2_y
        opp_gz_raw = 2.0 * opp_n1_z - opp_n2_z
        # Clamp against blade-bend noise
        opp_gx = _clamp(opp_gx_raw, max(0.25, dist - my_gx - 0.85), dist - my_gx + 0.10)
        opp_gy = _clamp(opp_gy_raw, -0.35, 0.30)
        opp_gz = _clamp(opp_gz_raw, -0.55, 0.55)

        # Target coordinates relative to our guard:
        # 1. Forearm (0.14 m behind opponent bell guard; slight +0.035 m lateral clearance in Quarte-vs-Quarte
        #    so our tip clears the 0.068 m bell guard cleanly onto the exposed forearm capsule!)
        fa_dx = max(0.35, opp_gx + 0.14)
        fa_dy = _clamp(opp_gy, -0.16, 0.18)  # Flat-clamped so we never surrender horizontal reach!
        fa_z_clear = 0.035 if opp_line == _LINE_QUARTE else (-0.030 if opp_line == _LINE_SIXTE else 0.0)
        fa_dz = _clamp(opp_gz + fa_z_clear, -0.34, 0.34)

        # 2. Chest centerline
        ch_dx = max(0.35, dist - my_gx)
        ch_dy = _clamp(opp_chest_y - my_gy, -0.18, 0.22)
        ch_dz = _clamp(-my_gz, -0.35, 0.35)

        # 3. Front thigh/knee (for low-line disengages)
        th_dx = max(0.35, dist - 0.26 - my_gx)
        th_dy = _clamp(0.64 - my_gy, -0.45, 0.05)
        th_dz = _clamp(-my_gz, -0.30, 0.30)

        # Derived tactical flags
        opp_extended = opp_arm > 0.46
        opp_attacking = opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE)
        opp_vulnerable = opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING, _ST_PLANTING) or opp_com > 0.72
        near_my_back = my_pos <= -5.45
        crit_my_back = my_pos <= -5.95
        opp_near_back = opp_pos >= 4.45
        opp_pinned_back = opp_pos >= 5.65

        # Closed-loop blade displacement verification (opponent tip pushed off our torso axis)
        opp_tip_displaced = (abs(opp_tip_z) > 0.22) or (abs(opp_tip_y) > 0.24)
        # Detect if opponent blade is near our blade (within bind engagement range)
        blade_in_reach = dist <= 2.55 and opp_arm > 0.44

        # Select active tactical profile based on mode
        lunge_suppressed = (
            (self._lunge_losses >= 2 and self._lunge_losses > self._lunge_wins)
            or (self._lunge_losses >= 1 and self._opp_ret_ema > 0.03)
        )
        bind_suppressed = (self._bind_losses >= 2 and self._bind_losses > self._bind_wins)
        if self._mode == "seed1_bind_herd":
            use_herding = True
            use_bind_press = True
            use_counter_sniper = False
            use_flick_low = False
        elif self._mode == "seed2_counter_sniper":
            use_herding = False
            use_bind_press = False
            use_counter_sniper = True
            use_flick_low = False
        else:
            # Seed 3: Adaptive Helios Synthesis (v3)
            opp_is_retreater = (self._opp_ret_ema > 0.030) or opp_near_back
            opp_is_aggressor = (self._opp_lunge_ema > 0.025) or (self._opp_fleche_count >= 1)
            use_herding = opp_is_retreater or (not opp_is_aggressor and score_diff <= 1)
            use_bind_press = (not bind_suppressed)
            use_counter_sniper = opp_is_aggressor or lunge_suppressed or (score_diff >= 3)
            use_flick_low = (self._consec_doubles >= 2) or (self._opp_sixte_ema > 0.56 and self._opp_low_ema < 0.06)

        # =====================================================================
        # PRIORITY 0: CLOSE-QUARTERS INFIGHTING RETRACTION (< 1.48 m)
        # =====================================================================
        if dist < 1.48:
            # Retract arm so our 0.88 m blade pulls back onto opponent's chest instead of overshooting
            inf_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            inf_fw = _FW_IDLE
            if my_fw == _ST_LUNGE_HOLD:
                inf_fw = _FW_RECOVER
            p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, inf_line, pitch_lo=-0.16, pitch_hi=0.22)
            return self._pack(inf_fw, _ARM_RETRACT, inf_line, p, y, max_step=0.28)

        # =====================================================================
        # PRIORITY 1: CONTINUE ACTIVE LUNGE / RECOVER / FLECHE
        # =====================================================================
        if my_fw == _ST_LUNGE_DRIVE:
            if self._my_lunge_ticks >= self._target_lunge_ticks or dist < 1.52:
                # Release into hold/recover cleanly
                p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, self._attack_line, pitch_lo=-0.18, pitch_hi=0.16)
                return self._pack(_FW_RECOVER, _ARM_EXTEND, self._attack_line, p, y, max_step=0.24)
            # Drive straight flat into target!
            if self._attack_target == "thigh":
                p, y = self._aim_at_rel(th_dx, th_dy, th_dz, self._attack_line, pitch_lo=-0.45, pitch_hi=0.05)
            elif self._attack_target == "forearm" and opp_arm > 0.50:
                p, y = self._aim_at_rel(fa_dx, fa_dy, fa_dz, self._attack_line, pitch_lo=-0.16, pitch_hi=0.16)
            else:
                # Opposition chest aim: deeper lateral opposition during bind-lunges to sweep opponent blade offline,
                # tighter yaw during direct lunges to maximize horizontal reach
                if self._last_my_action_tag == "bind":
                    opp_yaw_bias = -0.20 if self._attack_line == _LINE_SIXTE else (0.18 if self._attack_line == _LINE_QUARTE else 0.0)
                else:
                    opp_yaw_bias = -0.08 if self._attack_line == _LINE_SIXTE else (0.07 if self._attack_line == _LINE_QUARTE else 0.0)
                p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, self._attack_line, pitch_lo=-0.14, pitch_hi=0.14)
                y = _clamp(y + opp_yaw_bias, -0.58, 0.58)
            return self._pack(_FW_LUNGE, _ARM_EXTEND, self._attack_line, p, y, max_step=0.26)

        if my_fw == _ST_LUNGE_HOLD:
            # Recover immediately with FLAT extended point (never drop pitch!)
            rec_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else self._attack_line
            p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, rec_line, pitch_lo=-0.16, pitch_hi=0.16)
            return self._pack(_FW_RECOVER, _ARM_EXTEND, rec_line, p, y, max_step=0.24)

        if my_fw == _ST_RECOVERING:
            # Keep point LIVE and FLAT while recovering so opponent cannot straight-lunge into us!
            rec_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, rec_line, pitch_lo=-0.16, pitch_hi=0.16)
            return self._pack(_FW_IDLE, _ARM_EXTEND, rec_line, p, y, max_step=0.24)

        if my_fw == _ST_FLECHE:
            # Hold strong opposition through the flèche
            opp_yaw_bias = -0.16 if self._attack_line == _LINE_SIXTE else 0.14
            p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, self._attack_line, pitch_lo=-0.16, pitch_hi=0.14)
            y = _clamp(y + opp_yaw_bias, -0.58, 0.58)
            return self._pack(_FW_FLECHE, _ARM_EXTEND, self._attack_line, p, y, max_step=0.26)

        # =====================================================================
        # PRIORITY 2: EMERGENCY DEFENSE AGAINST INCOMING LUNGE / FLECHE
        # =====================================================================
        if opp_attacking and dist < 3.15:
            self._bind_stage = 0
            self._pre_attack_ticks = 0
            self._flick_stage = 0
            self._last_my_action_tag = "defense"

            if opp_fw == _ST_FLECHE:
                # Against Flèche: straight Quarte maximum-reach stop-hit, pull short if space allows
                def_line = _LINE_QUARTE
                def_fw = self._safe_retreat(my_pos, my_vx) if (dist < 2.65 and not near_my_back) else _FW_IDLE
                p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, def_line, pitch_lo=-0.16, pitch_hi=0.16)
                return self._pack(def_fw, _ARM_EXTEND, def_line, p, y, max_step=0.30)

            # Incoming Lunge!
            # CRITICAL LESSON FROM ARES/ARTEMIS: Match Sixte (1) against Sixte (1) lunges!
            if opp_line == _LINE_SIXTE:
                def_line = _LINE_SIXTE
                # Aim at exposed dropping chest centerline (NOT their Sixte bell guard!)
                p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, def_line, pitch_lo=-0.18, pitch_hi=0.16)
                # Pull short if we have room and aren't trapped near back line; else stand firm with Sixte opposition!
                if dist > 2.05 and not near_my_back and (use_counter_sniper or dist < 2.60):
                    def_fw = self._safe_retreat(my_pos, my_vx)
                else:
                    def_fw = _FW_IDLE
                return self._pack(def_fw, _ARM_EXTEND, def_line, p, y, max_step=0.30)

            # Incoming Quarte / low-line lunge:
            def_line = _LINE_QUARTE
            # Razor-flat horizontal aim at forearm (down to 2.02 m) or chest centerline (cos(pitch) >= 0.98!)
            if dist > 2.02 and opp_arm > 0.55:
                p, y = self._aim_at_rel(fa_dx, fa_dy, fa_dz, def_line, pitch_lo=-0.16, pitch_hi=0.14)
            else:
                p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, def_line, pitch_lo=-0.16, pitch_hi=0.14)
            if dist < 2.75 and not near_my_back:
                def_fw = self._safe_retreat(my_pos, my_vx)
            else:
                def_fw = _FW_IDLE
            return self._pack(def_fw, _ARM_EXTEND, def_line, p, y, max_step=0.30)

        # =====================================================================
        # PRIORITY 3: HAND-FIRST PRE-ATTACK EXECUTION (1-2 ticks arm before foot)
        # =====================================================================
        if self._pre_attack_ticks > 0:
            self._pre_attack_ticks -= 1
            if self._pre_attack_ticks == 0 and my_cd <= 0.0 and dist < 3.10:
                self._attack_line = self._pre_attack_line
                self._target_lunge_ticks = self._pre_attack_depth
                self._attack_target = self._pre_attack_target
                if self._pre_attack_is_fleche:
                    self._last_my_action_tag = "fleche"
                    p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, self._attack_line, pitch_lo=-0.16, pitch_hi=0.14)
                    return self._pack(_FW_FLECHE, _ARM_EXTEND, self._attack_line, p, y, max_step=0.26)
                else:
                    self._last_my_action_tag = "lunge"
                    if self._attack_target == "thigh":
                        p, y = self._aim_at_rel(th_dx, th_dy, th_dz, self._attack_line, pitch_lo=-0.45, pitch_hi=0.05)
                    else:
                        p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, self._attack_line, pitch_lo=-0.16, pitch_hi=0.14)
                    return self._pack(_FW_LUNGE, _ARM_EXTEND, self._attack_line, p, y, max_step=0.26)
            else:
                # Arm-first extension tick
                p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, self._pre_attack_line, pitch_lo=-0.16, pitch_hi=0.16)
                return self._pack(_FW_IDLE, _ARM_EXTEND, self._pre_attack_line, p, y, max_step=0.26)

        # =====================================================================
        # PRIORITY 4: ACTIVE SMOOTH PRISE DE FER BIND SEQUENCE (v1 Physics!)
        # =====================================================================
        if self._bind_stage > 0:
            self._bind_timer += 1
            # Abort bind immediately if distance opened, took too long, OR opponent charges straight in!
            if dist > 2.65 or self._bind_timer > 10 or opp_vx_toward > 0.75:
                self._bind_stage = 0
                self._bind_cd = 16
            elif self._bind_stage == 1:
                # Stage 1 (2 ticks): Engage forte-on-foible in prep line while keeping point flat on forearm!
                p, y = self._aim_at_rel(fa_dx, fa_dy, fa_dz, self._bind_prep_line, pitch_lo=-0.10, pitch_hi=0.14)
                if self._bind_timer >= 2:
                    self._bind_stage = 2
                    self._bind_timer = 0
                    self._bind_prev_opp_tip_z = opp_tip_z
                return self._pack(_FW_IDLE, _ARM_EXTEND, self._bind_prep_line, p, y, max_step=0.24)
            elif self._bind_stage == 2:
                # Stage 2 (2-4 ticks): Smooth cross-line arm_drive sweep (Quarte <-> Sixte)
                # Exploits v1 exact-Jacobian smooth bind + linear arm_push!
                sweep_yaw = -0.22 if self._bind_finish_line == _LINE_SIXTE else 0.20
                p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, self._bind_finish_line, pitch_lo=-0.14, pitch_hi=0.14)
                y = _clamp(y + sweep_yaw, -0.58, 0.58)
                tip_moved = abs(opp_tip_z - self._bind_prev_opp_tip_z) > 0.08
                verified = opp_tip_displaced or tip_moved or (opp_arm < 0.55) or opp_pinned_back
                if self._bind_timer >= 2 and verified and my_cd <= 0.0:
                    self._bind_stage = 0
                    self._bind_cd = 26
                    self._attack_line = self._bind_finish_line
                    self._attack_target = "chest"
                    self._last_my_action_tag = "bind"
                    # Launch Bind-Flèche if opponent is not advancing into us and distance is right, else Bind-Lunge!
                    if 1.90 <= dist <= 2.48 and opp_vx_toward <= 0.25 and (opp_tip_displaced or opp_pinned_back):
                        return self._pack(_FW_FLECHE, _ARM_EXTEND, self._bind_finish_line, p, y, max_step=0.26)
                    else:
                        self._target_lunge_ticks = 14
                        return self._pack(_FW_LUNGE, _ARM_EXTEND, self._bind_finish_line, p, y, max_step=0.26)
                elif self._bind_timer >= 4:
                    # Opponent's point wasn't displaced — abort safely instead of impaling!
                    self._bind_stage = 0
                    self._bind_cd = 20
                return self._pack(_FW_IDLE, _ARM_EXTEND, self._bind_finish_line, p, y, max_step=0.24)

        # =====================================================================
        # PRIORITY 5: 10-SEGMENT WRIST FLICK EXECUTION (when active)
        # =====================================================================
        if self._flick_stage > 0:
            self._flick_timer += 1
            if dist > 2.40 or self._flick_timer > 7:
                self._flick_stage = 0
                self._flick_cd = 30
            elif self._flick_stage == 1:
                # 2-tick upward cock to load 10-segment elastic whip
                if self._flick_timer >= 2:
                    self._flick_stage = 2
                    self._flick_timer = 0
                return self._pack(_FW_IDLE, _ARM_EXTEND, _LINE_SIXTE, 0.52, -0.10, max_step=0.35)
            elif self._flick_stage == 2:
                # Snap downward over bell guard onto forearm/shoulder!
                if self._flick_timer >= 3:
                    self._flick_stage = 0
                    self._flick_cd = 36
                return self._pack(_FW_IDLE, _ARM_EXTEND, _LINE_SIXTE, -0.42, -0.14, max_step=0.45)

        # =====================================================================
        # PRIORITY 6: INSTANT RECOVERY / PLANTING / OFF-BALANCE PUNISHER
        # =====================================================================
        if opp_vulnerable and my_cd <= 0.0 and 1.55 <= dist <= 2.85:
            # STRICT ANTI-IMPALE RULE: Never direct-lunge into an extended Recovering/LungeHold wall (opp_arm >= 0.68)
            # unless their tip is physically displaced off-axis!
            if opp_fw in (_ST_RECOVERING, _ST_LUNGE_HOLD) and opp_arm >= 0.68:
                if 1.75 <= dist <= 2.40 and opp_tip_displaced:
                    pun_line = _LINE_SIXTE if opp_line != _LINE_SIXTE else _LINE_QUARTE
                    self._attack_line = pun_line
                    self._attack_target = "chest"
                    self._target_lunge_ticks = 12
                    self._last_my_action_tag = "lunge"
                    p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, pun_line, pitch_lo=-0.14, pitch_hi=0.14)
                    return self._pack(_FW_LUNGE, _ARM_EXTEND, pun_line, p, y, max_step=0.26)
                # Otherwise hold flat extended stop-hit / pull short cleanly (never impale!)
                hold_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
                p, y = self._aim_at_rel(fa_dx if dist > 2.04 else ch_dx, fa_dy if dist > 2.04 else ch_dy, fa_dz if dist > 2.04 else ch_dz, hold_line, pitch_lo=-0.14, pitch_hi=0.16)
                fw = self._safe_retreat(my_pos, my_vx) if (dist < 2.02 and not near_my_back) else _FW_IDLE
                return self._pack(fw, _ARM_EXTEND, hold_line, p, y, max_step=0.26)
            else:
                # Unprotected LungeHold / Planting / retracted Recovering -> instant punish!
                pun_line = _LINE_QUARTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
                self._attack_line = pun_line
                self._attack_target = "chest"
                self._last_my_action_tag = "lunge"
                p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, pun_line, pitch_lo=-0.14, pitch_hi=0.14)
                if 2.38 < dist <= 2.85 and opp_arm < 0.56:
                    self._last_my_action_tag = "fleche"
                    return self._pack(_FW_FLECHE, _ARM_EXTEND, pun_line, p, y, max_step=0.26)
                elif dist <= 2.45:
                    self._target_lunge_ticks = 13 if dist > 2.05 else 9
                    return self._pack(_FW_LUNGE, _ARM_EXTEND, pun_line, p, y, max_step=0.26)

        # =====================================================================
        # PRIORITY 7: INITIATE SMOOTH PRISE DE FER BIND / FLICK / LOW-LINE
        # =====================================================================
        # 7A. 0-Tick Opposition / Flat-Flèche Double-Touch Breaker (when arm ALREADY extended >= 0.78!)
        if (
            self._consec_doubles >= 2
            and my_cd <= 0.0
            and my_arm >= 0.78
            and opp_extended
            and 1.95 <= dist <= 2.42
            and not bind_suppressed
            and opp_line in (_LINE_QUARTE, _LINE_SIXTE)
        ):
            if opp_vx_toward > 0.30 and not near_my_back:
                # Opponent walking in during a double-touch streak -> pull-short flat forearm snipe!
                snipe_l = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
                p, y = self._aim_at_rel(fa_dx, fa_dy, fa_dz, snipe_l, pitch_lo=-0.12, pitch_hi=0.14)
                return self._pack(self._safe_retreat(my_pos, my_vx), _ARM_EXTEND, snipe_l, p, y, max_step=0.28)
            if opp_vx_toward <= 0.15 and 1.95 <= dist <= 2.40:
                # Alternate flat Quarte Flèche (maximum reach vs p=-0.26 retreating defenders) & opposite-line Opposition Flèche!
                use_straight_q = (self._touch_count % 2 == 0) and (opp_line == _LINE_QUARTE)
                fl_line = _LINE_QUARTE if use_straight_q else (_LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE)
                self._attack_line = fl_line
                self._attack_target = "chest"
                self._last_my_action_tag = "bind"
                self._bind_cd = 28
                if use_straight_q:
                    p, y = self._aim_at_rel(fa_dx, fa_dy, fa_dz, fl_line, pitch_lo=-0.12, pitch_hi=0.12)
                else:
                    yaw_b = -0.22 if fl_line == _LINE_SIXTE else 0.20
                    p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, fl_line, pitch_lo=-0.12, pitch_hi=0.14)
                    y = _clamp(y + yaw_b, -0.58, 0.58)
                return self._pack(_FW_FLECHE, _ARM_EXTEND, fl_line, p, y, max_step=0.28)
            opp_fin = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
            self._attack_line = opp_fin
            self._attack_target = "chest"
            self._last_my_action_tag = "bind"
            self._bind_cd = 26
            yaw_b = -0.22 if opp_fin == _LINE_SIXTE else 0.20
            p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, opp_fin, pitch_lo=-0.12, pitch_hi=0.14)
            y = _clamp(y + yaw_b, -0.58, 0.58)
            self._target_lunge_ticks = 13
            return self._pack(_FW_LUNGE, _ARM_EXTEND, opp_fin, p, y, max_step=0.28)

        # 7B. Standard 2-Stage Smooth Prise de Fer Bind vs stationary/retreating extended guards
        # Tightened to <= 2.26 m so we never drop our point off forearm-snipe range (2.30..2.42 m)!
        if my_cd <= 0.0 and self._bind_cd == 0 and blade_in_reach:
            if use_bind_press and 1.90 <= dist <= 2.26 and opp_vx_toward <= 0.25:
                if opp_line == _LINE_QUARTE:
                    self._bind_prep_line = _LINE_QUARTE
                    self._bind_finish_line = _LINE_SIXTE
                elif opp_line == _LINE_SIXTE:
                    self._bind_prep_line = _LINE_SIXTE
                    self._bind_finish_line = _LINE_QUARTE
                else:
                    # Opponent in low guard (Octave/Septime) -> straight high-line attack!
                    self._pre_attack_ticks = 2
                    self._pre_attack_line = _LINE_QUARTE
                    self._pre_attack_is_fleche = (dist >= 2.05 and opp_vx_toward <= 0.15)
                    self._pre_attack_depth = 13
                    self._pre_attack_target = "chest"
                    p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, _LINE_QUARTE, pitch_lo=-0.16, pitch_hi=0.14)
                    return self._pack(_FW_IDLE, _ARM_EXTEND, _LINE_QUARTE, p, y, max_step=0.24)
                self._bind_stage = 1
                self._bind_timer = 1
                p, y = self._aim_at_rel(fa_dx, fa_dy, fa_dz, self._bind_prep_line, pitch_lo=-0.10, pitch_hi=0.14)
                return self._pack(_FW_IDLE, _ARM_EXTEND, self._bind_prep_line, p, y, max_step=0.24)

        # 7C. 10-Segment Wrist Flick / Low-Line Septime Disengage against high-Sixte or double-touch walls
        if use_flick_low and my_cd <= 0.0 and 1.92 <= dist <= 2.28 and opp_extended and opp_vx_toward <= 0.20:
            if opp_line == _LINE_SIXTE and self._opp_low_ema < 0.08:
                self._pre_attack_ticks = 2
                self._pre_attack_line = _LINE_SEPTIME
                self._pre_attack_is_fleche = False
                self._pre_attack_depth = 14
                self._pre_attack_target = "thigh"
                p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, _LINE_QUARTE, pitch_lo=-0.12, pitch_hi=0.14)
                return self._pack(_FW_IDLE, _ARM_EXTEND, _LINE_QUARTE, p, y, max_step=0.24)
            elif self._flick_cd == 0 and 1.95 <= dist <= 2.20:
                self._flick_stage = 1
                self._flick_timer = 1
                return self._pack(_FW_IDLE, _ARM_EXTEND, _LINE_SIXTE, 0.50, -0.08, max_step=0.32)

        # =====================================================================
        # PRIORITY 8: STRIKE / PROBE MEASURE (1.48 m .. 2.55 m)
        # =====================================================================
        if dist <= 2.55:
            # A. Opponent has extended arm prematurely -> Forearm Sniping & Pull-Short vs Walk-Ins!
            if opp_extended:
                snipe_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
                # Flat forearm aim if dist > 2.02, else chest centerline
                if dist > 2.02:
                    p, y = self._aim_at_rel(fa_dx, fa_dy, fa_dz, snipe_line, pitch_lo=-0.14, pitch_hi=0.15)
                else:
                    p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, snipe_line, pitch_lo=-0.14, pitch_hi=0.15)

                # Footwork in extended standoff:
                if opp_pinned_back and my_cd <= 0.0 and dist <= 2.38:
                    if not (opp_arm > 0.82 and opp_vx_toward <= 0.15):
                        self._pre_attack_ticks = 1
                        self._pre_attack_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
                        self._pre_attack_is_fleche = False
                        self._pre_attack_depth = 13
                        self._pre_attack_target = "chest"
                    fw = self._safe_advance(my_pos) if dist > 2.18 else _FW_IDLE
                elif dist < 1.98 and not near_my_back:
                    fw = self._safe_retreat(my_pos, my_vx)
                elif opp_vx_toward > 0.75 and dist < 2.26 and not near_my_back:
                    # Pull short smoothly while holding flat forearm snipe against close extended walk-ins!
                    fw = self._safe_retreat(my_pos, my_vx)
                elif use_herding and dist > 2.34 and opp_vx_toward < -0.15:
                    fw = self._safe_advance(my_pos)
                elif use_counter_sniper and dist < 2.28 and opp_vx_toward > 0.15 and not near_my_back:
                    fw = self._safe_retreat(my_pos, my_vx)
                else:
                    fw = _FW_IDLE
                return self._pack(fw, _ARM_EXTEND, snipe_line, p, y, max_step=0.24)

            # B. Opponent arm is NEUTRAL / RETRACTED (`opp_arm <= 0.46`) inside 2.30 m!
            # Only ambush when NOT lunge_suppressed and opponent is NOT retreating away!
            if (
                my_cd <= 0.0
                and not lunge_suppressed
                and 1.80 <= dist <= 2.30
                and opp_arm <= 0.45
                and (opp_vx_toward >= -0.05 or opp_pinned_back)
            ):
                lunge_ok = (not use_counter_sniper) or (dist <= 2.20) or opp_pinned_back
                if lunge_ok:
                    # Pure straight flat Quarte (0) has 100% horizontal reach against neutral guards!
                    amb_line = _LINE_QUARTE
                    self._pre_attack_ticks = 2
                    self._pre_attack_line = amb_line
                    self._pre_attack_is_fleche = False
                    self._pre_attack_depth = 8 if dist < 2.12 else 13
                    self._pre_attack_target = "chest"
                    p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, amb_line, pitch_lo=-0.12, pitch_hi=0.14)
                    return self._pack(_FW_IDLE, _ARM_EXTEND, amb_line, p, y, max_step=0.24)

            # C. Close neutral standoff (< 2.24 m) — keep point LIVE to prevent getting ambushed!
            if dist <= 2.24:
                live_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
                p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, live_line, pitch_lo=-0.15, pitch_hi=0.16)
                if dist < 1.96 and not near_my_back:
                    fw = self._safe_retreat(my_pos, my_vx)
                elif use_herding and dist > 2.12 and opp_vx_toward <= 0.05:
                    fw = self._safe_advance(my_pos)
                else:
                    fw = _FW_IDLE
                return self._pack(fw, _ARM_EXTEND, live_line, p, y, max_step=0.22)

            # D. Outer probe zone (2.24 m .. 2.55 m) vs neutral opponent
            # If opponent is marching fast into strike range (opp_vx_toward > 0.50), extend point
            # pre-emptively (reach parity!) and brake advances so _adv_mem stays 0 for pull-short!
            guard_line = _LINE_SIXTE if (self._mode == "seed1_bind_herd" or opp_line == _LINE_SIXTE) else _LINE_QUARTE
            p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, guard_line, pitch_lo=-0.12, pitch_hi=0.16)
            arm_d = _ARM_EXTEND if (opp_vx_toward > 0.50 and dist <= 2.48) else _ARM_NEUTRAL
            if use_herding and (opp_vx_toward <= 0.15 or opp_near_back):
                phase_in = (self._exchange_tick + self._cadence_offset) % self._cadence_period
                fw = self._safe_advance(my_pos) if phase_in < (self._cadence_hold + 4) else _FW_IDLE
            elif use_counter_sniper and opp_vx_toward > 0.25 and not near_my_back:
                fw = self._safe_retreat(my_pos, my_vx)
            elif opp_vx_toward <= 0.15 and dist > 2.26:
                phase_in = (self._exchange_tick + self._cadence_offset) % self._cadence_period
                fw = self._safe_advance(my_pos) if phase_in < self._cadence_hold else _FW_IDLE
            else:
                fw = _FW_IDLE
            return self._pack(fw, arm_d, guard_line, p, y, max_step=0.20)

        # =====================================================================
        # PRIORITY 9: LONG-RANGE APPROACH & REAR-BOUNDARY MANAGEMENT (> 2.55 m)
        # =====================================================================
        # Reach-parity extension if opponent extends inside 2.82 m
        if opp_extended and dist <= 2.82:
            arm_cmd = _ARM_EXTEND
            g_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            p, y = self._aim_at_rel(fa_dx, fa_dy, fa_dz, g_line, pitch_lo=-0.14, pitch_hi=0.16)
        else:
            arm_cmd = _ARM_NEUTRAL
            g_line = _LINE_QUARTE
            p, y = self._aim_at_rel(ch_dx, ch_dy, ch_dz, g_line, pitch_lo=-0.10, pitch_hi=0.14)

        # Reclaim ground if we are near our own back line, or herd if opponent is retreating!
        if (near_my_back or opp_near_back or (use_herding and opp_vx_toward <= 0.15)) and not (opp_vx_toward > 0.35 and dist < 2.78):
            if dist > 2.72:
                fw = self._safe_advance(my_pos)
            else:
                phase_in = (self._exchange_tick + self._cadence_offset) % self._cadence_period
                fw = self._safe_advance(my_pos) if phase_in < (self._cadence_hold + 2) else _FW_IDLE
        else:
            # Early advance-braking: approach cleanly to ~2.72 m, then let advancing opponent come to us!
            if dist > 2.92:
                fw = self._safe_advance(my_pos)
            elif opp_vx_toward > 0.25:
                fw = _FW_IDLE
            else:
                phase_in = (self._exchange_tick + self._cadence_offset) % self._cadence_period
                fw = self._safe_advance(my_pos) if phase_in < self._cadence_hold else _FW_IDLE

        # Final hard safety check against stepping off rear boundary
        if fw == _FW_RETREAT and crit_my_back:
            fw = _FW_IDLE

        return self._pack(fw, arm_cmd, g_line, p, y, max_step=0.20)
