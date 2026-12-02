"""HeraBot — Coach Hera's Olympic Épée Heuristic Bot for the 8-Fencer FIE Épée Grand Prix (`epee_v1`).

Design Philosophy ("The Phantom Serpent" — Absence-of-Blade, Whip-Coupled Flicks & Vertical-Angle Deception):
1. Absence-of-Blade Neutral Stance (Octave / Sixte Detached Guard):
   - Holds `ARM_NEUTRAL` in `Octave (3)` (`y=-0.34, z=+0.285`) or `Sixte (1)` (`y=+0.02, z=+0.265`)
     outside striking distance. Completely outside high-Quarte forearm-sniping corridors, denying
     blade-feel, luring neutral-arm advances, and baiting low-line guard drops.
2. Full-Reach Whip-Coupled Over-Guard Forearm Sniping (`Octave -> Quarte/Sixte`):
   - Exploits `sim-core`'s anisotropic V-channel blade cross-section (`k_down = 0.78*k`,
     `zeta_down = 0.72*zeta`) and vertical linear-acceleration whip coupling (`wrist_acc.y -> -whip_p`).
   - When an opponent extends in measure (`1.96–2.44m`), snaps UP from `Octave (3)` Absence-of-Blade
     to full-reach high line (`Quarte`/`Sixte`, `0.876m` horizontal reach) while cleanly retreating —
     upward `wrist_acc.y` arcs the foible downward over their `0.068m` bell guard onto their forearm
     while their tip falls short of our retreating torso!
3. Hand-Before-Foot Whip-Coupled `Octave -> Sixte` Lunges & Vertical-Angle Deception:
   - Against neutral/unextended opponents or low-line mirrorers, pre-extends LOW in `Octave (3)`
     (`my_arm >= 0.76`) then snaps UP to `Sixte (1)` simultaneously with `FW_LUNGE` (`wrist_axial >= 0.45`),
     combining anisotropic downward whip, outside opposition, and `-38 cm` torso duck!
4. Early-Brake Zero-Plant Footwork & Pull-Short Counter-Time:
   - Tracks `StepReach`/`StepClose` reversal memory accurately (excluding lunges) and brakes
     advances early (`>= 2.50m`) so `_adv_mem == 0` entering lunge range — guaranteeing clean
     zero-plant retreating stop-hits against incoming lunges/flèches, followed by instant
     `Recovering` punishes.

Pure heuristic Python bot (no RL/ML). Deterministic given `reset(...)`, <0.05 ms/tick, zero NaNs.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade}.rs
_PISTE_HALF_LEN = 7.0
_MAX_WRIST_RAD = 0.85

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

# Observed FootworkState codes (obs[5]*7, obs[10]*7)
_ST_ENGARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7

# Guard line shoulder-relative offsets: (line_y, line_lat, low_line_pitch_bias)
_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),    # Quarte
    (0.02, 0.16, 0.04),     # Sixte
    (-0.34, -0.16, -0.14),  # Septime
    (-0.34, 0.18, -0.14),   # Octave
)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class HeraBot(BaseFencerBot):
    """Coach Hera's Olympic Épée heuristic bot: Absence-of-Blade, Whip-Flicks & Vertical Deception."""

    name: str = "HeraBot"

    def __init__(self) -> None:
        self._side: int = 0
        self._weapon: str = "epee"
        self._seed: int = 0
        self._rng: int = 0x9E3779B97F4A7C15
        self._init_bout_state()

    def _init_bout_state(self) -> None:
        self._tick: int = 0
        self._exchange_tick: int = 0
        self._prev_phase: int = 0
        self._prev_score_diff: int = 0
        self._consec_doubles: int = 0

        # Zero-plant reversal memory (REVERSAL_MEMORY_SECS = 0.22s -> ~14 ticks at 60 Hz)
        self._adv_mem: int = 0
        self._ret_mem: int = 0

        # Lunge & attack state machine
        self._mode: str = "ABSENCE"  # ABSENCE, PRE_LAUNCH, SNIPE
        self._mode_ticks: int = 0
        self._lunge_ticks: int = 0
        self._desired_lunge_ticks: int = 15
        self._attack_line: int = _LINE_SIXTE
        self._prep_line: int = _LINE_OCTAVE
        self._attack_style: int = 0  # 0=whip_oct_to_sixte, 1=under_guard_oct, 2=sixte_opp, 3=quarte_direct
        self._attack_seq: int = 0
        self._attack_cd: int = 0
        self._snipe_cd: int = 0
        self._passive_ticks: int = 0
        self._absence_line: int = _LINE_OCTAVE
        self._tempo_offset: int = 0
        self._tempo_period: int = 26

        # Smooth wrist command state (strictly rate-limited -> zero CoM instability!)
        self._cmd_pitch: float = 0.0
        self._cmd_yaw: float = 0.0

        # Sliding-window opponent profiling (pure heuristic, adapts mid-bout!)
        self._active_ticks: int = 0
        self._opp_prev_fw: int = _ST_ENGARDE
        self._opp_lunge_ticks: int = 0
        self._opp_rec_ticks: int = 0
        self._opp_lunge_ema: float = 0.0
        self._opp_ext_ema: float = 0.0
        self._opp_quarte_ema: float = 0.5
        self._opp_low_mirror_ema: float = 0.0
        self._opp_lunge_count: int = 0

    def reset(self, side: int = 0, weapon: str = "epee", *, seed: int | None = None) -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._seed = int(seed) if seed is not None else int(side)
        s = ((self._seed ^ 0x4845_5241_2026) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        self._rng = s if s != 0 else 0x9E3779B97F4A7C15
        self._init_bout_state()
        self._reset_exchange()

    def _next_u32(self) -> int:
        x = (self._rng + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        self._rng = x
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFF

    def _reset_exchange(self) -> None:
        self._exchange_tick = 0
        self._adv_mem = 0
        self._ret_mem = 0
        self._mode = "ABSENCE"
        self._mode_ticks = 0
        self._lunge_ticks = 0
        self._desired_lunge_ticks = 15
        self._attack_cd = 0
        self._snipe_cd = 0
        self._passive_ticks = 0
        self._opp_lunge_ticks = 0
        self._opp_rec_ticks = 0
        self._cmd_pitch = 0.0
        self._cmd_yaw = 0.0
        r = self._next_u32()
        self._tempo_period = 20 + (r % 14)
        self._tempo_offset = (r >> 8) % self._tempo_period
        self._absence_line = _LINE_OCTAVE if ((r >> 16) % 3 != 0) else _LINE_SIXTE

    def _estimate_my_guard(
        self, my_fw: int, my_arm: float, line: int, lunge_ticks: int
    ) -> tuple[float, float, float]:
        """Exact ego-frame estimate of our sword wrist/guard (x from my_root, y, z)."""
        if my_fw == _ST_LUNGE_DRIVE:
            p = _clamp(lunge_ticks / 16.8, 0.0, 1.0)
            ds = _smoothstep(1.0 - (1.0 - p) ** 3)
            hip_y = 0.84 + (0.46 - 0.84) * ds
            lean = 0.08 + (0.36 - 0.08) * ds
            lean_x = 0.50 * math.sin(lean)
        elif my_fw == _ST_LUNGE_HOLD:
            hip_y = 0.50
            lean_x = 0.17
        elif my_fw == _ST_FLECHE:
            hip_y = 0.78
            lean_x = 0.19
        else:
            hip_y = 0.84
            lean_x = 0.04
        chest_y = hip_y + 0.49
        ly, llat, _ = _LINE_OFFSETS[line]
        reach = 0.06 + 0.525 * _clamp(my_arm, 0.0, 1.0)
        return (lean_x + 0.17 + reach, chest_y + ly, 0.104 + llat)

    def _aim_rel(
        self,
        dx: float,
        dy: float,
        dz: float,
        line: int,
        max_step: float = 0.22,
        pitch_bias: float = 0.0,
        yaw_bias: float = 0.0,
        pitch_min: float = -0.32,
        pitch_max: float = 0.38,
    ) -> tuple[float, float]:
        """Compute smooth, CoM-safe normalized (wrist_pitch, wrist_yaw) from vector relative to MY guard."""
        dx_s = max(0.24, dx)
        horiz = math.hypot(dx_s, dz)
        req_pitch = _clamp(math.atan2(dy, max(horiz, 0.20)) + pitch_bias, pitch_min, pitch_max)
        req_yaw = _clamp(math.atan2(dz, dx_s) + yaw_bias, -0.48, 0.48)

        low_bias = _LINE_OFFSETS[line][2]
        raw_p = _clamp((req_pitch - low_bias) / _MAX_WRIST_RAD, -0.86, 0.86)
        raw_y = _clamp(req_yaw / _MAX_WRIST_RAD, -0.86, 0.86)

        dp = _clamp(raw_p - self._cmd_pitch, -max_step, max_step)
        dy_c = _clamp(raw_y - self._cmd_yaw, -max_step, max_step)
        self._cmd_pitch = _clamp(self._cmd_pitch + dp, -0.86, 0.86)
        self._cmd_yaw = _clamp(self._cmd_yaw + dy_c, -0.86, 0.86)
        return self._cmd_pitch, self._cmd_yaw

    def _smooth_direct(self, target_p: float, target_y: float, max_step: float = 0.22) -> tuple[float, float]:
        tp = _clamp(target_p, -0.86, 0.86)
        ty = _clamp(target_y, -0.86, 0.86)
        self._cmd_pitch = _clamp(self._cmd_pitch + _clamp(tp - self._cmd_pitch, -max_step, max_step), -0.86, 0.86)
        self._cmd_yaw = _clamp(self._cmd_yaw + _clamp(ty - self._cmd_yaw, -max_step, max_step), -0.86, 0.86)
        return self._cmd_pitch, self._cmd_yaw

    def _pack(self, fw: int, arm: int, line: int, pitch: float, yaw: float) -> np.ndarray:
        return np.array([float(fw), float(arm), float(line), float(pitch), float(yaw)], dtype=np.float32)

    def _choose_attack_style(self, opp_line: int, opp_arm: float, opp_low_mirror: bool) -> tuple[int, int, int]:
        """Select (style, prep_line, attack_line) for Hand-Before-Foot Vertical/Whip attack.

        Styles:
          0 = WHIP_OCT_TO_SIXTE: Pre-extend LOW in Octave, then snap UP to Sixte + Lunge!
          1 = UNDER_GUARD_OCTAVE: Pre-extend & lunge in Octave, angling UPWARD beneath high blade!
          2 = SIXTE_OPPOSITION: Deep Sixte opposition lunge sweeping Quarte offline!
          3 = QUARTE_DIRECT: Pre-extend & lunge in Quarte (or Septime->Quarte whip) vs outside guards!
        """
        self._attack_seq += 1
        seq = (self._attack_seq + self._consec_doubles) % 4

        if opp_line in (_LINE_SIXTE, _LINE_OCTAVE):
            if seq == 0:
                return 0, _LINE_SEPTIME, _LINE_QUARTE
            return 3, _LINE_QUARTE, _LINE_QUARTE

        if opp_low_mirror:
            return 0, _LINE_OCTAVE, _LINE_SIXTE

        if seq in (0, 2):
            return 0, _LINE_OCTAVE, _LINE_SIXTE
        if seq == 1:
            return 2, _LINE_SIXTE, _LINE_SIXTE
        return 1, _LINE_OCTAVE, _LINE_OCTAVE

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1

        # Unpack 48-float ego observation
        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_vel = float(obs[1]) * 5.0
        my_x = float(obs[2]) * _PISTE_HALF_LEN
        my_vx = float(obs[3]) * 5.0
        opp_vx_toward = closing_vel - my_vx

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

        # Opponent 3D blade nodes relative to MY guard
        n1x, n1y, n1z = float(obs[30]), float(obs[31]), float(obs[32])
        n2x, n2y, n2z = float(obs[33]), float(obs[34]), float(obs[35])
        opp_tip_y = float(obs[40])

        corps_norm = float(obs[44])
        clock_norm = float(obs[45])
        score_diff = int(round(float(obs[46]) * 15.0))
        phase = int(round(float(obs[47]) * 4.0))

        # Non-active phases (TouchScored=2, Halt=3, MatchOver=4)
        if phase >= 2:
            if self._prev_phase < 2:
                if phase == 2:
                    if score_diff == self._prev_score_diff:
                        self._consec_doubles += 1
                    else:
                        self._consec_doubles = 0
                    self._prev_score_diff = score_diff
                self._reset_exchange()
            self._prev_phase = phase
            self._opp_prev_fw = opp_fw
            return self._pack(
                _FW_IDLE,
                _ARM_NEUTRAL,
                self._absence_line,
                0.0,
                -0.22 if self._absence_line in (_LINE_SIXTE, _LINE_OCTAVE) else 0.05,
            )

        self._prev_phase = phase
        self._exchange_tick += 1
        self._active_ticks += 1
        self._mode_ticks += 1
        if self._attack_cd > 0:
            self._attack_cd -= 1
        if self._snipe_cd > 0:
            self._snipe_cd -= 1

        # Exact zero-plant reversal memory tracker: ONLY StepReach / StepClose set reversal_window!
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and my_vx > 0.12:
            self._adv_mem = 15
        elif self._adv_mem > 0:
            self._adv_mem -= 1

        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and my_vx < -0.12:
            self._ret_mem = 15
        elif self._ret_mem > 0:
            self._ret_mem -= 1

        # Sliding-window opponent profiling
        if opp_fw == _ST_LUNGE_DRIVE:
            self._opp_lunge_ticks += 1
            if self._opp_prev_fw != _ST_LUNGE_DRIVE:
                self._opp_lunge_count += 1
        elif opp_fw != _ST_LUNGE_HOLD:
            self._opp_lunge_ticks = 0
        if opp_fw == _ST_RECOVERING:
            self._opp_rec_ticks += 1
        else:
            self._opp_rec_ticks = 0
        self._opp_prev_fw = opp_fw

        a = 0.018
        self._opp_lunge_ema = (1.0 - a) * self._opp_lunge_ema + a * (1.0 if opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE) else 0.0)
        self._opp_ext_ema = (1.0 - a) * self._opp_ext_ema + a * (1.0 if opp_arm > 0.58 else 0.0)
        self._opp_quarte_ema = (1.0 - a) * self._opp_quarte_ema + a * (1.0 if opp_line == _LINE_QUARTE else 0.0)
        if my_line in (_LINE_SEPTIME, _LINE_OCTAVE):
            self._opp_low_mirror_ema = (1.0 - 0.04) * self._opp_low_mirror_ema + 0.04 * (1.0 if opp_line in (_LINE_SEPTIME, _LINE_OCTAVE) else 0.0)

        opp_low_mirror = self._opp_low_mirror_ema > 0.35
        opp_is_lunger = self._opp_lunge_ema > 0.035 or self._opp_lunge_count >= 2
        opp_is_sniper = self._opp_ext_ema > 0.28 and not opp_is_lunger

        # Score & clock awareness
        ahead = score_diff >= 1
        big_lead = score_diff >= 2
        behind = score_diff <= -1
        urgent = (behind and clock_norm < 0.35) or score_diff <= -3
        near_back_wall = my_x < -5.2
        very_near_wall = my_x < -5.9
        opp_x = my_x + dist
        opp_pinned = opp_x > 5.0

        can_retreat_clean = (self._adv_mem == 0) and (not near_back_wall)
        can_advance_clean = (self._ret_mem == 0)

        # Guard & target geometry
        gx, gy, gz = self._estimate_my_guard(my_fw, my_arm, my_line, self._lunge_ticks)
        ogx_rel = 2.0 * n1x - n2x
        ogy_rel = 2.0 * n1y - n2y
        ogz_rel = 2.0 * n1z - n2z

        if opp_fw == _ST_LUNGE_DRIVE:
            op = _clamp(self._opp_lunge_ticks / 16.8, 0.0, 1.0)
            od = _smoothstep(1.0 - (1.0 - op) ** 3)
            opp_hip_y = 0.84 + (0.46 - 0.84) * od
            opp_torso_x = dist - (0.04 + 0.14 * od)
            # Aim at upper chest / shoulder / mask (hip + 0.54) so blade stays horizontal
            # with full 0.88m reach & maximum axial_dot instead of diving to p=-0.36!
            opp_chest_y = opp_hip_y + 0.54
        elif opp_fw == _ST_LUNGE_HOLD:
            opp_hip_y = 0.50
            opp_torso_x = dist - 0.18
            opp_chest_y = opp_hip_y + 0.52
        elif opp_fw == _ST_RECOVERING:
            opp_hip_y = 0.72
            opp_torso_x = dist - 0.12
            opp_chest_y = opp_hip_y + 0.44
        elif opp_fw == _ST_FLECHE:
            opp_hip_y = 0.78
            opp_torso_x = dist - 0.19
            opp_chest_y = opp_hip_y + 0.46
        else:
            opp_hip_y = 0.84
            opp_torso_x = dist - 0.08
            opp_chest_y = opp_hip_y + 0.40

        # True low-line check: ONLY trust opp_line (never confuse lunge hip-drop with Septime!)
        opp_true_low = opp_line in (_LINE_SEPTIME, _LINE_OCTAVE)
        oppose_line = opp_line

        def aim_torso(
            line: int,
            arm_pred: float,
            fw_state: int,
            max_step: float = 0.22,
            pitch_bias: float = 0.0,
            yaw_bias: float = 0.0,
        ) -> tuple[float, float]:
            tx_g, ty_g, tz_g = self._estimate_my_guard(fw_state, arm_pred, line, self._lunge_ticks)
            return self._aim_rel(
                opp_torso_x - tx_g,
                opp_chest_y - ty_g,
                0.0 - tz_g,
                line,
                max_step=max_step,
                pitch_bias=pitch_bias,
                yaw_bias=yaw_bias,
            )

        def aim_forearm(
            line: int,
            arm_pred: float,
            fw_state: int,
            over_guard: bool = False,
            max_step: float = 0.22,
        ) -> tuple[float, float]:
            tx_g, ty_g, tz_g = self._estimate_my_guard(fw_state, arm_pred, line, self._lunge_ticks)
            if ogx_rel > 0.22:
                og_wx = _clamp(gx + ogx_rel, tx_g + 0.26, dist - 0.14)
                og_wy = _clamp(gy + ogy_rel, 0.84, 1.44)
                og_wz = _clamp(gz + ogz_rel, -0.32, 0.32)
                # Behind 0.068m bell guard onto the center/underside of the forearm capsule
                y_off = -0.03 if over_guard else -0.04
                z_off = -0.04 if og_wz > -0.06 else 0.04
                return self._aim_rel(
                    (og_wx + 0.16) - tx_g,
                    (og_wy + y_off) - ty_g,
                    (og_wz + z_off) - tz_g,
                    line,
                    max_step=max_step,
                )
            return aim_torso(line, arm_pred, fw_state, max_step=max_step)

        # ------------------------------------------------------------------
        # 1. OWN ACTIVE LUNGE / FLÈCHE / RECOVERY MANAGEMENT
        # ------------------------------------------------------------------
        if my_fw == _ST_LUNGE_HOLD:
            self._lunge_ticks = 0
            self._mode = "ABSENCE"
            self._mode_ticks = 0
            rec_line = oppose_line if opp_true_low else _LINE_QUARTE
            p, y = aim_torso(rec_line, my_arm, my_fw, max_step=0.20)
            return self._pack(_FW_RECOVER, _ARM_EXTEND if dist < 2.25 else _ARM_NEUTRAL, rec_line, p, y)

        if my_fw == _ST_LUNGE_DRIVE:
            self._lunge_ticks += 1
            style = self._attack_style
            line = self._attack_line

            if style == 0:
                yaw_b = -0.07 if line == _LINE_SIXTE else 0.04
                pitch_b = -0.07 if self._lunge_ticks >= 2 else 0.02
                p, y = aim_torso(line, 1.0, my_fw, max_step=0.24, pitch_bias=pitch_b, yaw_bias=yaw_b)
            elif style == 1:
                if opp_arm > 0.56 and dist > 1.78:
                    p, y = aim_forearm(line, 1.0, my_fw, over_guard=False, max_step=0.24)
                else:
                    p, y = aim_torso(line, 1.0, my_fw, max_step=0.24, pitch_bias=0.04)
            elif style == 2:
                p, y = self._smooth_direct(-0.11, -0.29, max_step=0.24)
            else:
                p, y = aim_torso(line, 1.0, my_fw, max_step=0.24)

            pulled_short = self._lunge_ticks >= 7 and dist > 2.06 and closing_vel < -0.15
            keep = (self._lunge_ticks < self._desired_lunge_ticks) and (dist > 1.38) and (not pulled_short)
            fw = _FW_LUNGE if keep else _FW_IDLE
            return self._pack(fw, _ARM_EXTEND, line, p, y)

        if my_fw == _ST_FLECHE:
            line = self._attack_line
            p, y = aim_torso(line, 1.0, my_fw, max_step=0.24)
            return self._pack(_FW_IDLE, _ARM_EXTEND, line, p, y)

        if my_fw == _ST_RECOVERING:
            self._lunge_ticks = 0
            rec_line = oppose_line if opp_true_low else _LINE_QUARTE
            p, y = aim_torso(rec_line, my_arm, my_fw, max_step=0.22)
            fw = _FW_RETREAT if (dist < 1.85 and not very_near_wall and self._adv_mem == 0) else _FW_IDLE
            return self._pack(fw, _ARM_EXTEND if dist < 2.50 else _ARM_NEUTRAL, rec_line, p, y)

        self._lunge_ticks = 0

        # ------------------------------------------------------------------
        # 2. CLOSE-QUARTERS / CORPS-A-CORPS MANAGEMENT
        # ------------------------------------------------------------------
        if dist < 1.34:
            self._mode = "ABSENCE"
            line = oppose_line if opp_true_low else _LINE_QUARTE
            arm = _ARM_RETRACT if (dist < 1.04 or corps_norm > 0.35) else _ARM_EXTEND
            fw = _FW_RETREAT if (not very_near_wall and self._adv_mem == 0) else _FW_IDLE
            p, y = aim_torso(line, my_arm, my_fw, max_step=0.22)
            return self._pack(fw, arm, line, p, y)

        # ------------------------------------------------------------------
        # 3. INCOMING LUNGE / FLÈCHE: PULL-SHORT EXACT-OPPOSITION STOP-HIT!
        # ------------------------------------------------------------------
        opp_attacking = (
            opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE)
            or (closing_vel > 1.75 and opp_arm > 0.65 and dist < 2.40)
        )
        if opp_attacking and dist < 2.85:
            self._mode = "ABSENCE"
            self._mode_ticks = 0
            # Use Quarte (straightest axial reach, never swings yaw to -0.56!) against high attacks;
            # match low only if opponent is genuinely in Septime/Octave.
            def_line = oppose_line if opp_true_low else _LINE_QUARTE
            if opp_fw == _ST_FLECHE:
                # Hold ground inside 2.15m so our axial tip velocity stays firm against a 4.6 m/s Flèche!
                fw = _FW_RETREAT if (can_retreat_clean and 2.15 <= dist < 2.65) else _FW_IDLE
                p, y = aim_torso(def_line, 1.0, my_fw, max_step=0.24)
                p = _clamp(p, -0.18, 0.14)
                y = _clamp(y, -0.24, 0.16)
                self._cmd_pitch, self._cmd_yaw = p, y
                return self._pack(fw, _ARM_EXTEND, def_line, p, y)
            elif self._adv_mem > 0:
                # Caught mid-step: NEVER freeze in Planting! Hold ground with straight Quarte stop-hit!
                fw = _FW_IDLE
                if dist > 1.98 and opp_arm > 0.60 and def_line == _LINE_QUARTE:
                    p, y = aim_forearm(def_line, 1.0, my_fw, over_guard=True, max_step=0.24)
                else:
                    p, y = aim_torso(def_line, 1.0, my_fw, max_step=0.24)
            else:
                # Clean zero-plant retreat + forearm/chest stop-hit -> pulls attack short OR scores >40ms early!
                fw = _FW_RETREAT if (not near_back_wall and dist < 2.65) else _FW_IDLE
                if dist > 1.98 and opp_arm > 0.58 and def_line == _LINE_QUARTE:
                    p, y = aim_forearm(def_line, 1.0, my_fw, over_guard=True, max_step=0.24)
                else:
                    p, y = aim_torso(def_line, 1.0, my_fw, max_step=0.24)
            # Clamp defensive aim so blade stays near-horizontal (full 0.88m reach & max axial_dot!)
            p = _clamp(p, -0.25, 0.20)
            y = _clamp(y, -0.34, 0.18)
            self._cmd_pitch, self._cmd_yaw = p, y
            return self._pack(fw, _ARM_EXTEND, def_line, p, y)

        # ------------------------------------------------------------------
        # 4. INSTANT VULNERABILITY PUNISH (Recovering, Safe LungeHold, Planting, High Flick Windup)
        # ------------------------------------------------------------------
        opp_high_windup = opp_tip_y > 0.25 and dist < 2.25
        opp_lunge_hold_safe = opp_fw == _ST_LUNGE_HOLD and opp_arm < 0.72
        # On deep lunges, tick 1-2 of Recovering has near-zero backward velocity (heavy_push_s);
        # wait until tick 3 if opponent's arm is fully extended, and never chase an extended
        # recovery from > 2.18m with a Flèche (they finish recovering into a double!).
        opp_rec_safe = (
            opp_fw == _ST_RECOVERING
            and (opp_arm < 0.76 or (self._opp_rec_ticks >= 5 and dist <= 1.98))
        )
        opp_vulnerable = (
            opp_rec_safe
            or opp_lunge_hold_safe
            or (opp_fw == _ST_PLANTING and opp_arm < 0.68 and dist < 2.35)
            or (opp_cd > 0.10 and opp_arm < 0.62 and dist < 2.40)
            or (opp_com > 0.64 and opp_arm < 0.70)
            or opp_high_windup
        )
        if opp_vulnerable and my_cd <= 0.01 and my_com < 0.54 and 1.34 <= dist <= 2.70:
            punish_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
            if my_arm < 0.74 and opp_fw != _ST_RECOVERING:
                self._mode = "PRE_LAUNCH"
                self._mode_ticks = 0
                self._attack_style = 2 if punish_line == _LINE_SIXTE else 3
                self._prep_line = punish_line
                self._attack_line = punish_line
                p, y = aim_torso(punish_line, 1.0, my_fw, max_step=0.24)
                return self._pack(_FW_IDLE, _ARM_EXTEND, punish_line, p, y)
            self._mode = "ABSENCE"
            self._attack_line = punish_line
            self._attack_style = 2 if punish_line == _LINE_SIXTE else 3
            self._desired_lunge_ticks = 14 if dist > 2.02 else 9
            use_fleche = (opp_fw == _ST_RECOVERING and opp_arm < 0.65 and dist > 2.26 and not big_lead)
            fw = _FW_FLECHE if use_fleche else _FW_LUNGE
            p, y = aim_torso(punish_line, 1.0, _ST_LUNGE_DRIVE, max_step=0.24)
            return self._pack(fw, _ARM_EXTEND, punish_line, p, y)

        # ------------------------------------------------------------------
        # 5. ACTIVE COMMITTED MODES: PRE_LAUNCH (Hand-Before-Foot) & FULL-REACH WHIP SNIPE
        # ------------------------------------------------------------------
        if self._mode == "PRE_LAUNCH":
            # If opponent reacts by extending into us during prep -> ABORT lunge into Retreating
            # Whip Forearm Snipe! Turns reactive counter-extenders (Artemis/Apollo) into single lights!
            if opp_arm > 0.56 and 1.96 <= dist <= 2.44:
                self._mode = "SNIPE"
                self._mode_ticks = 0
                snipe_line = _LINE_QUARTE if opp_line in (_LINE_QUARTE, _LINE_SEPTIME) else _LINE_SIXTE
                fw = _FW_RETREAT if (can_retreat_clean and dist < 2.38) else _FW_IDLE
                p, y = aim_forearm(snipe_line, 1.0, my_fw, over_guard=True, max_step=0.24)
                return self._pack(fw, _ARM_EXTEND, snipe_line, p, y)
            if dist > 2.38:
                self._mode = "ABSENCE"
                self._mode_ticks = 0
            elif my_arm >= 0.78 or self._mode_ticks >= 5:
                self._mode = "ABSENCE"
                self._mode_ticks = 0
                if my_cd <= 0.01 and my_com < 0.54 and 1.42 <= dist <= 2.34:
                    style = self._attack_style
                    line = self._attack_line
                    self._lunge_ticks = 0
                    self._desired_lunge_ticks = 16 if (style in (0, 2) or dist > 2.05) else 11
                    self._attack_cd = 12
                    if style == 2:
                        p, y = self._smooth_direct(-0.11, -0.29, max_step=0.24)
                    elif style == 1 and opp_arm > 0.56:
                        p, y = aim_forearm(line, 1.0, _ST_LUNGE_DRIVE, over_guard=False, max_step=0.24)
                    else:
                        p, y = aim_torso(line, 1.0, _ST_LUNGE_DRIVE, max_step=0.24)
                    return self._pack(_FW_LUNGE, _ARM_EXTEND, line, p, y)
            else:
                p, y = aim_torso(self._prep_line, 1.0, my_fw, max_step=0.22)
                return self._pack(_FW_IDLE, _ARM_EXTEND, self._prep_line, p, y)

        if self._mode == "SNIPE":
            # Full-Reach Whip-Coupled Retreating Forearm Snipe!
            # Snapping UP from Octave -> Quarte gives upward wrist_acc.y (downward foible whip
            # over opponent's bell guard!) WITH full 0.876m horizontal reach while cleanly retreating!
            if self._mode_ticks <= 9 and 1.94 <= dist <= 2.48 and (opp_arm > 0.50 or opp_vx_toward > 0.25):
                snipe_line = _LINE_QUARTE
                fw = _FW_RETREAT if (can_retreat_clean and dist < 2.42) else _FW_IDLE
                if opp_arm > 0.52 and opp_line in (_LINE_QUARTE, _LINE_SEPTIME):
                    p, y = aim_forearm(snipe_line, 1.0, my_fw, over_guard=True, max_step=0.24)
                else:
                    p, y = aim_torso(snipe_line, 1.0, my_fw, max_step=0.24)
                p = _clamp(p, -0.28, 0.20)
                y = _clamp(y, -0.34, 0.18)
                self._cmd_pitch, self._cmd_yaw = p, y
                return self._pack(fw, _ARM_EXTEND, snipe_line, p, y)
            else:
                self._mode = "ABSENCE"
                self._mode_ticks = 0
                self._snipe_cd = 7

        # ------------------------------------------------------------------
        # 6. ABSENCE-OF-BLADE: WHIP-COUPLED FOREARM SNIPE, ANTI-MARCH TRAP & WHIP LAUNCH
        # ------------------------------------------------------------------
        opp_extended = opp_arm > 0.54
        cycle = (self._exchange_tick + self._tempo_offset) % self._tempo_period

        if dist > 2.16 and opp_vx_toward < 0.15 and not opp_attacking:
            self._passive_ticks += 1
        elif dist <= 2.12 or opp_vx_toward > 0.35:
            self._passive_ticks = 0
        opp_is_passive = self._passive_ticks >= 28 and not opp_is_lunger

        if self._exchange_tick % 34 == 0:
            self._absence_line = _LINE_SIXTE if self._absence_line == _LINE_OCTAVE else _LINE_OCTAVE

        # 6A. ANTI-MARCHING RETREATING STOP-HIT TRAP (Crushes advancing Neutral-arm bots like Artemis/Apollo!):
        # Opponent marches forward with Neutral arm into [1.65..2.22m] -> snap UP from Octave to Quarte
        # while cleanly retreating! They walk straight onto our extended point while falling short!
        if (
            opp_arm < 0.52
            and (closing_vel > 0.25 or opp_vx_toward > 0.25 or opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE))
            and 1.65 <= dist <= 2.22
        ):
            trap_line = _LINE_QUARTE if opp_line != _LINE_SIXTE else _LINE_SIXTE
            fw = _FW_RETREAT if (dist < 2.16 and can_retreat_clean) else _FW_IDLE
            p, y = aim_torso(trap_line, 1.0, my_fw, max_step=0.24)
            return self._pack(fw, _ARM_EXTEND, trap_line, p, y)

        # 6B. FULL-REACH WHIP-COUPLED RETREATING FOREARM SNIPE (vs Extended Opponents at 1.96..2.48m):
        # Snap UP from Octave Absence -> Quarte/Sixte while cleanly retreating!
        break_double_loop = self._consec_doubles >= 2 and not ahead
        if (
            opp_extended
            and 1.96 <= dist <= 2.48
            and self._snipe_cd == 0
            and my_com < 0.52
            and (not break_double_loop or opp_is_lunger or opp_vx_toward > 0.20)
        ):
            self._mode = "SNIPE"
            self._mode_ticks = 0
            snipe_line = _LINE_QUARTE if opp_line in (_LINE_QUARTE, _LINE_SEPTIME) else _LINE_SIXTE
            fw = _FW_RETREAT if (can_retreat_clean and dist < 2.42) else _FW_IDLE
            p, y = aim_forearm(snipe_line, 1.0, my_fw, over_guard=True, max_step=0.24)
            return self._pack(fw, _ARM_EXTEND, snipe_line, p, y)

        # 6C. DEEP SIXTE/WHIP OPPOSITION LUNGE vs NON-LUNGING EXTENDED SNIPER (from 2.26..2.46m!):
        if (
            opp_extended
            and not opp_is_lunger
            and my_cd <= 0.01
            and self._attack_cd == 0
            and my_com < 0.52
            and 2.26 <= dist <= 2.46
            and closing_vel > -0.20
            and (cycle < 8 or break_double_loop or urgent or opp_is_passive)
        ):
            self._attack_style = 0 if (self._attack_seq % 2 == 0) else 2
            self._attack_seq += 1
            self._attack_line = _LINE_SIXTE if opp_line in (_LINE_QUARTE, _LINE_SEPTIME) else _LINE_QUARTE
            self._lunge_ticks = 0
            self._desired_lunge_ticks = 17
            self._attack_cd = 14
            if self._attack_line == _LINE_SIXTE:
                p, y = self._smooth_direct(-0.11, -0.29, max_step=0.24)
            else:
                p, y = aim_torso(self._attack_line, 1.0, _ST_LUNGE_DRIVE, max_step=0.24)
            return self._pack(_FW_LUNGE, _ARM_EXTEND, self._attack_line, p, y)

        # 6D. HAND-BEFORE-FOOT WHIP-COUPLED / VERTICAL-DECEPTION LAUNCH (vs Neutral/Unextended Opponents!):
        # Strictly pre-extend arm to >= 0.78 BEFORE lunging (never lunge with arm=0.42!)
        launch_hi = 2.24 if (urgent or opp_pinned or opp_is_passive) else (2.12 if big_lead else 2.20)
        ready_to_strike = (
            not opp_extended
            and not (opp_is_lunger and not opp_pinned and not urgent and not opp_is_passive and dist > 1.96)
            and my_cd <= 0.01
            and self._attack_cd == 0
            and my_com < 0.52
            and 1.62 <= dist <= launch_hi
            and self._exchange_tick >= 10
            and closing_vel > -0.30
        )
        trigger_window = 12 if (urgent or opp_pinned or opp_is_passive or break_double_loop) else (5 if big_lead else 7)
        if ready_to_strike and (cycle < trigger_window or opp_pinned or opp_is_passive):
            style, prep_line, atk_line = self._choose_attack_style(opp_line, opp_arm, opp_low_mirror)
            self._attack_style = style
            self._prep_line = prep_line
            self._attack_line = atk_line

            if my_arm < 0.78:
                self._mode = "PRE_LAUNCH"
                self._mode_ticks = 0
                p, y = aim_torso(prep_line, 1.0, my_fw, max_step=0.22)
                return self._pack(_FW_IDLE, _ARM_EXTEND, prep_line, p, y)

            self._lunge_ticks = 0
            self._desired_lunge_ticks = 15 if (style in (0, 2) or dist > 2.04) else 11
            self._attack_cd = 12
            if style == 2:
                p, y = self._smooth_direct(-0.11, -0.29, max_step=0.24)
            elif style == 1:
                p, y = aim_torso(atk_line, 1.0, _ST_LUNGE_DRIVE, max_step=0.24, pitch_bias=0.04)
            else:
                p, y = aim_torso(atk_line, 1.0, _ST_LUNGE_DRIVE, max_step=0.24)
            return self._pack(_FW_LUNGE, _ARM_EXTEND, atk_line, p, y)

        # ------------------------------------------------------------------
        # 7. EARLY-BRAKE ZERO-PLANT FOOTWORK IN ABSENCE OF BLADE
        # ------------------------------------------------------------------
        # Brake advances EARLY (>= 2.50m) against active opponents so _adv_mem expires to 0
        # BEFORE entering lunge range; close cleanly on passive/stationary opponents!
        protect_clock = big_lead and (clock_norm < 0.35 or not opp_is_passive)
        if opp_is_passive and not protect_clock:
            ideal_min, ideal_max = 1.92, 2.12
        elif urgent:
            ideal_min, ideal_max = 1.98, 2.28
        elif opp_is_lunger:
            ideal_min, ideal_max = 2.26, 2.52
        elif protect_clock:
            ideal_min, ideal_max = 2.24, 2.54
        elif opp_extended:
            ideal_min, ideal_max = 2.18, 2.46
        else:
            ideal_min, ideal_max = 2.04, 2.34

        # Hold Absence-of-Blade in Octave (unsnipeable, whip-loaded!) vs Quarte opponents
        if opp_line == _LINE_QUARTE:
            hold_line = _LINE_OCTAVE if (self._absence_line == _LINE_OCTAVE or opp_extended) else _LINE_SIXTE
        else:
            hold_line = _LINE_SIXTE if opp_line == _LINE_SEPTIME else _LINE_OCTAVE

        if opp_is_passive and not protect_clock:
            brake_dist = ideal_max + 0.04
        else:
            brake_dist = max(ideal_max + 0.16, 2.50 if (opp_vx_toward > 0.15 or opp_is_lunger or self._exchange_tick < 35) else ideal_max + 0.10)

        # Preserve > 1.5m of emergency retreat space behind us (never back into rear wall passively!)
        can_passive_retreat = can_retreat_clean and my_x > -4.2
        if dist > ideal_max + 0.42:
            fw = _FW_ADVANCE if (can_advance_clean and (cycle < int(self._tempo_period * 0.72) or dist > 2.95)) else _FW_IDLE
        elif dist > brake_dist:
            fw = _FW_ADVANCE if (can_advance_clean and (opp_is_passive or cycle % 14 < 4 or opp_vx_toward < -0.25)) else _FW_IDLE
        elif dist < ideal_min:
            fw = _FW_RETREAT if can_passive_retreat else _FW_IDLE
        else:
            if 10 <= cycle < 14 and can_passive_retreat and not opp_is_passive and dist < ideal_max - 0.04:
                fw = _FW_RETREAT
            elif cycle < 3 and can_advance_clean and not opp_is_lunger and opp_vx_toward < 0.10 and dist > ideal_max:
                fw = _FW_ADVANCE
            else:
                fw = _FW_IDLE

        arm = _ARM_EXTEND if (dist < 1.86 and opp_arm > 0.55) else _ARM_NEUTRAL
        p, y = aim_torso(hold_line, my_arm, my_fw, max_step=0.18)
        return self._pack(fw, arm, hold_line, p, y)
