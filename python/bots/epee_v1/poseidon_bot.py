"""PoseidonBot — Coach Poseidon's Olympic Épée Heuristic Bot (v6).

Design Philosophy ("The Trident"):
1. Adaptive In-Bout Opponent Profiling (Sliding-Window Telemetry):
   - Continuously profiles opponent lunging/flèche frequency, arm-extension ratio,
     guard-line preference, retreat tendency, and flick windups using exponentially
     decayed windows for both 5-touch pools and 15-touch DE bouts.
2. Exact Touch-Outcome Tracking & Consecutive-Double-Touch Breaker:
   - Detects clean single wins (+1), clean single losses (-1), and double touches (0)
     from score-differential transitions on `phase == TouchScored`.
   - When tied or trailing (`score_diff <= 0`), consecutive double touches
     (`>= 2` when tied, `>= 1` when trailing) immediately trigger a 2-exchange
     `TRIDENT_SIXTE` symmetry breaker (protected Neutral-Sixte approach into a
     tight-measure `2.24–2.28 m` Deep Sixte-Opposition Lunge), shattering
     symmetric Quarte forearm-sniping loops!
   - Consecutive single losses (`>= 2`) rotate dynamically to the best-performing
     alternative archetype.
3. Three Dynamic Olympic Archetypes:
   - `COUNTER_SNIPER` (Default / Anti-Lunger / Anti-Flicker):
     Early Anti-Marching Stop-Hits (`1.95–2.48 m` vs advancing neutral-arm
     opponents), reach-parity 3D forearm sniping (`+0.16 m` behind opponent's
     reconstructed bell guard), zero-planting pull-short defense, and instant
     recovery punishes.
   - `TRIDENT_SIXTE` (Anti-Sniper & Primary Double-Touch Breaker):
     Protected Neutral-Sixte approach (`z = +0.265`, immune to Quarte snipes)
     into a tight-measure (`2.24–2.28 m`) Deep Sixte-Opposition Lunge
     (`line=1, yaw=-0.28, pitch=-0.11`, 17-tick full hip-drop ducking under
     flat en-garde blades before retreating snipers can pull short).
   - `BROKEN_TEMPO` (Secondary Loss-Pivot & Anti-Turtle):
     Pull-short counter-time measure shifts and crisp off-line Sixte bursts.
4. Physics-Exact Universal Invariants:
   - Exact Zero-Planting reversal memory (`_adv_mem`, `_ret_mem` set ONLY during
     `StepReach`/`StepClose`, matching `fencer.rs`'s `0.22 s` reversal window).
   - Guard-line height separated from lunge hip-drop (no false `Septime` drops).
   - Slew-rate-limited 3D geometric aiming (`com_offset_ratio < 0.55`, zero jitter).
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator physical constants (matching crates/sim-core/src/{fencer,blade}.rs)
_PISTE_HALF_LEN = 7.0
_MAX_WRIST = 0.85

# Guard line shoulder-relative offsets: (line_y, line_lat, low_line_pitch_bias)
_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),    # 0: Quarte  (high inside)
    (0.02, 0.16, 0.04),     # 1: Sixte   (high outside)
    (-0.34, -0.16, -0.14),  # 2: Septime (low inside)
    (-0.34, 0.18, -0.14),   # 3: Octave  (low outside)
)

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

# Observed FootworkState codes
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7

# Dynamic Olympic Archetypes
_ARCH_COUNTER_SNIPER = 0
_ARCH_TRIDENT_SIXTE = 1
_ARCH_BROKEN_TEMPO = 2


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class PoseidonBot(BaseFencerBot):
    """Coach Poseidon's pure-heuristic adaptive Olympic Épée fencer."""

    name: str = "PoseidonBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "epee"
        self._rng = 0x504F534549444F4E
        self._reset_state()

    def _reset_state(self) -> None:
        self._tick = 0
        self._active_ticks = 0
        self._exchange_tick = 0
        self._last_phase = 0
        self._prev_score_diff = 0

        # Touch outcome tracking (exact via score_diff deltas)
        self._consec_doubles = 0
        self._consec_losses = 0
        self._total_touches = 0
        self._breaker_exchanges = 0
        self._arch_wins = [0, 0, 0]
        self._arch_losses = [0, 0, 0]
        self._arch_doubles = [0, 0, 0]

        # Active archetype & exchange plan
        self._arch = _ARCH_COUNTER_SNIPER
        self._tempo_seed = 0
        self._attack_line = 0
        self._deep_opp_lunge = False
        self._lunge_ticks = 0
        self._desired_lunge_ticks = 12
        self._opp_lunge_ticks = 0
        self._prep_timer = 0
        self._snipe_phase = 0
        self._snipe_period = 15
        self._attack_seq = 0

        # Wrist smoothing state (keeps com_offset_ratio < 0.55)
        self._prev_pitch = 0.0
        self._prev_yaw = 0.0

        # Exact zero-planting reversal memory (set ONLY by StepReach/StepClose)
        self._adv_mem = 0
        self._ret_mem = 0

        # Sliding-window opponent profiler
        self._prev_opp_fw = _ST_EN_GARDE
        self._opp_lunge_ema = 0.0
        self._opp_fleche_ema = 0.0
        self._opp_ext_ticks = 0.0
        self._opp_close_ticks = 0.0
        self._opp_quarte_ticks = 0.0
        self._opp_sixte_ticks = 0.0
        self._opp_retreat_ticks = 0.0
        self._opp_flick_ema = 0.0
        self._opp_total_lunges = 0

    def reset(self, side: int = 0, weapon: str = "epee") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._rng = (
            0x504F534549444F4E ^ ((self._side + 1) * 0x9E3779B97F4A7C15)
        ) & 0xFFFFFFFFFFFFFFFF
        self._reset_state()
        self._tempo_seed = int(self._next_rand() * 1000)

    def _next_rand(self) -> float:
        x = (self._rng + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        self._rng = x
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return (z >> 11) * (1.0 / (1 << 53))

    def _estimate_my_guard(
        self, my_fw: int, my_arm: float, line: int, lunge_ticks: int
    ) -> tuple[float, float, float]:
        """Exact ego-frame 3D guard/wrist estimate matching fencer.rs."""
        if my_fw == _ST_LUNGE_DRIVE:
            p = _clamp(lunge_ticks / 16.8, 0.0, 1.0)
            depth = 1.0 - (1.0 - p) ** 3
            ds = _smoothstep(depth)
            hip_y = 0.84 + (0.46 - 0.84) * ds
            lean = 0.08 + (0.36 - 0.08) * ds
            shoulder_x = 0.50 * math.sin(lean) + 0.17
        elif my_fw == _ST_LUNGE_HOLD:
            hip_y = 0.52
            shoulder_x = 0.34
        elif my_fw == _ST_FLECHE:
            hip_y = 0.78
            shoulder_x = 0.36
        else:
            hip_y = 0.84
            shoulder_x = 0.21

        ly, llat, _ = _LINE_OFFSETS[line]
        reach = 0.06 + 0.525 * my_arm
        gx = shoulder_x + reach
        gy = hip_y + 0.49 + ly
        gz = 0.105 + llat
        return gx, gy, gz

    def _aim_rel(self, line: int, rx: float, ry: float, rz: float) -> tuple[float, float]:
        """Normalized (wrist_pitch, wrist_yaw) from a 3D vector relative to MY guard."""
        _, _, low_bias = _LINE_OFFSETS[line]
        dx = max(rx, 0.26)
        horiz = math.hypot(dx, rz)
        req_pitch = _clamp(math.atan2(ry, max(horiz, 0.22)), -0.34, 0.36)
        req_yaw = _clamp(math.atan2(rz, dx), -0.48, 0.48)
        cmd_p = (req_pitch - low_bias) / _MAX_WRIST
        cmd_y = req_yaw / _MAX_WRIST
        return _clamp(cmd_p, -0.92, 0.92), _clamp(cmd_y, -0.92, 0.92)

    def _aim_torso(
        self,
        line: int,
        my_fw: int,
        my_arm: float,
        dist: float,
        opp_fw: int,
        z_offset: float = 0.0,
    ) -> tuple[float, float]:
        """Compute point-on (pitch, yaw) aimed at opponent's current anatomical torso."""
        if opp_fw == _ST_LUNGE_DRIVE:
            op = _clamp(self._opp_lunge_ticks / 16.8, 0.0, 1.0)
            od = _smoothstep(1.0 - (1.0 - op) ** 3)
            opp_hip_y = 0.84 + (0.46 - 0.84) * od
            opp_torso_x = dist - (0.12 + 0.16 * od)
            opp_target_y = opp_hip_y + 0.38
        elif opp_fw == _ST_LUNGE_HOLD:
            opp_torso_x = dist - 0.27
            opp_target_y = 0.88
        elif opp_fw == _ST_RECOVERING:
            opp_torso_x = dist - 0.18
            opp_target_y = 1.06
        elif opp_fw == _ST_FLECHE:
            opp_torso_x = dist - 0.24
            opp_target_y = 1.12
        else:
            opp_torso_x = dist - 0.12
            opp_target_y = 1.18

        gx, gy, gz = self._estimate_my_guard(my_fw, my_arm, line, self._lunge_ticks)
        return self._aim_rel(line, opp_torso_x - gx, opp_target_y - gy, z_offset - gz)

    def _smooth_wrist(self, pitch: float, yaw: float, max_step: float) -> tuple[float, float]:
        """Rate-limit wrist deltas so CoM swing_instability stays at 0.0."""
        dp = _clamp(pitch - self._prev_pitch, -max_step, max_step)
        dy = _clamp(yaw - self._prev_yaw, -max_step, max_step)
        p = _clamp(self._prev_pitch + dp, -0.92, 0.92)
        y = _clamp(self._prev_yaw + dy, -0.92, 0.92)
        self._prev_pitch = p
        self._prev_yaw = y
        return p, y

    def _select_archetype(self, score_diff: int) -> None:
        """Dynamic Olympic archetype selection with double-touch breaker & loss pivot."""
        close_t = max(self._opp_close_ticks, 1.0)
        opp_ext_ratio = self._opp_ext_ticks / close_t

        # 1. Consecutive-Double-Touch Breaker (when tied or trailing!)
        need_break = (self._consec_doubles >= 2 and score_diff <= 0) or (
            self._consec_doubles >= 1 and score_diff <= -1
        )
        if need_break:
            self._breaker_exchanges = 2
            if self._opp_total_lunges == 0 and self._arch != _ARCH_TRIDENT_SIXTE and self._opp_flick_ema < 0.8:
                # Non-lunging sniper -> Deep Sixte-Opposition Lunge breaks Quarte loops!
                self._arch = _ARCH_TRIDENT_SIXTE
            elif self._arch == _ARCH_COUNTER_SNIPER:
                # Against lungers (e.g. HermesBot/AthenaBot), NEVER march in with arm=0.42!
                # Use BROKEN_TEMPO pull-short counter-time & live arm=1.00 forearm sniping!
                self._arch = _ARCH_BROKEN_TEMPO
            else:
                self._arch = _ARCH_COUNTER_SNIPER
            return

        # 2. Consecutive-Loss Pivot: rotate away from a failing archetype
        if self._consec_losses >= 2:
            self._breaker_exchanges = 2
            if self._opp_total_lunges == 0:
                self._arch = _ARCH_TRIDENT_SIXTE if self._arch != _ARCH_TRIDENT_SIXTE else _ARCH_COUNTER_SNIPER
            else:
                self._arch = _ARCH_BROKEN_TEMPO if self._arch == _ARCH_COUNTER_SNIPER else _ARCH_COUNTER_SNIPER
            self._consec_losses = 0
            return

        if self._breaker_exchanges > 0:
            self._breaker_exchanges -= 1
            return

        # 3. Profile-driven Olympic archetype selection
        if self._opp_total_lunges == 0 and (opp_ext_ratio > 0.32 or self._opp_ext_ticks >= 12.0):
            self._arch = _ARCH_TRIDENT_SIXTE
            return

        self._arch = _ARCH_COUNTER_SNIPER

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1

        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_vel = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * _PISTE_HALF_LEN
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

        # Opponent blade nodes relative to MY guard (ego frame)
        n1x, n1y, n1z = float(obs[30]), float(obs[31]), float(obs[32])
        n2x, n2y, n2z = float(obs[33]), float(obs[34]), float(obs[35])
        opp_tip_y, opp_tip_z = float(obs[40]), float(obs[41])

        corps_norm = float(obs[44])
        clock_norm = float(obs[45])
        score_diff = int(round(float(obs[46]) * 15.0))
        phase = int(round(float(obs[47]) * 4.0))

        # ------------------------------------------------------------------
        # 0. PHASE TRANSITIONS & EXACT TOUCH-OUTCOME ACCOUNTING
        # ------------------------------------------------------------------
        if phase != self._last_phase:
            if phase == 2:  # TouchScored!
                delta = score_diff - self._prev_score_diff
                self._total_touches += 1
                if delta > 0:
                    self._arch_wins[self._arch] += 1
                    self._consec_doubles = 0
                    self._consec_losses = 0
                elif delta < 0:
                    self._arch_losses[self._arch] += 1
                    self._consec_doubles = 0
                    self._consec_losses += 1
                else:
                    self._arch_doubles[self._arch] += 1
                    self._consec_doubles += 1
                self._prev_score_diff = score_diff
                self._select_archetype(score_diff)
            self._last_phase = phase

        if phase >= 2:
            self._exchange_tick = 0
            self._lunge_ticks = 0
            self._opp_lunge_ticks = 0
            self._prep_timer = 0
            self._snipe_phase = 0
            self._adv_mem = 0
            self._ret_mem = 0
            self._prev_opp_fw = _ST_EN_GARDE
            self._tempo_seed = int(self._next_rand() * 1000)
            self._snipe_period = 14 + int(self._next_rand() * 6)
            rest_line = 1 if self._arch == _ARCH_TRIDENT_SIXTE else 0
            rest_yaw = -0.26 if rest_line == 1 else 0.04
            self._prev_pitch = 0.0
            self._prev_yaw = rest_yaw
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_NEUTRAL,
                "line": rest_line,
                "wrist_pitch": 0.0,
                "wrist_yaw": rest_yaw,
            }

        # Active Fence / Lockout tick
        self._active_ticks += 1
        self._exchange_tick += 1

        # Sliding-window exponential decay every 120 active ticks (~2 sec)
        if self._active_ticks % 120 == 0:
            self._opp_lunge_ema *= 0.80
            self._opp_fleche_ema *= 0.80
            self._opp_flick_ema *= 0.75
            self._opp_ext_ticks *= 0.82
            self._opp_close_ticks *= 0.82
            self._opp_quarte_ticks *= 0.82
            self._opp_sixte_ticks *= 0.82
            self._opp_retreat_ticks *= 0.82

        # Update opponent behavioral telemetry
        if opp_fw == _ST_LUNGE_DRIVE and self._prev_opp_fw != _ST_LUNGE_DRIVE:
            self._opp_lunge_ema += 1.0
            self._opp_total_lunges += 1
            if self._arch == _ARCH_TRIDENT_SIXTE and self._breaker_exchanges == 0:
                self._arch = _ARCH_COUNTER_SNIPER
        if opp_fw == _ST_FLECHE and self._prev_opp_fw != _ST_FLECHE:
            self._opp_fleche_ema += 1.0
            self._opp_lunge_ema += 0.6
        if opp_tip_y > 0.30 and dist < 2.60:
            self._opp_flick_ema += 0.08
        if dist < 2.75:
            self._opp_close_ticks += 1.0
            if opp_arm > 0.52:
                self._opp_ext_ticks += 1.0
            if opp_line == 0:
                self._opp_quarte_ticks += 1.0
            elif opp_line == 1:
                self._opp_sixte_ticks += 1.0
            if opp_vx_toward < -0.25:
                self._opp_retreat_ticks += 1.0
        self._prev_opp_fw = opp_fw

        # Track own & opponent lunge progression
        if my_fw != _ST_LUNGE_DRIVE:
            self._lunge_ticks = 0
        if opp_fw == _ST_LUNGE_DRIVE:
            self._opp_lunge_ticks += 1
        elif opp_fw != _ST_LUNGE_HOLD:
            self._opp_lunge_ticks = 0

        # Exact zero-planting reversal memory: ONLY StepReach/StepClose set reversal_window in fencer.rs!
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if my_vx > 0.10:
                self._adv_mem = 15
            elif my_vx < -0.10:
                self._ret_mem = 15
        else:
            if self._adv_mem > 0:
                self._adv_mem -= 1
            if self._ret_mem > 0:
                self._ret_mem -= 1

        near_back_wall = my_pos < -5.2
        very_near_wall = my_pos < -5.9
        can_retreat = (self._adv_mem == 0) and (not near_back_wall)
        can_advance = self._ret_mem == 0
        moving_forward = my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and my_vx > 0.20

        ahead = score_diff >= 1
        behind = score_diff <= -1
        urgent = behind and clock_norm < 0.35

        # Reconstruct opponent bell guard & exposed forearm (noise-clamped)
        gx_rel = 2.0 * n1x - n2x
        gy_rel = 2.0 * n1y - n2y
        gz_rel = 2.0 * n1z - n2z
        forearm_x = _clamp(gx_rel + 0.16, 0.35, max(dist - 0.15, 0.40))
        forearm_y = _clamp(gy_rel - 0.03, -0.09, 0.04)
        forearm_z = _clamp(gz_rel + (-0.05 if gz_rel > -0.08 else 0.05), -0.22, 0.16)

        opp_blade_offline = opp_tip_y > 0.22 or opp_tip_y < -0.44 or abs(opp_tip_z) > 0.28

        # Straight Quarte (0) stop-hit has the shortest, fastest axial path against all lunges/fleches
        # (including surprise low-line Septime/Octave lunges like ArtemisBot's!).
        defend_line = 0

        # ------------------------------------------------------------------
        # 1. OWN ACTIVE LUNGE / FLECHE / RECOVERY EXECUTION
        # ------------------------------------------------------------------
        if my_fw == _ST_LUNGE_HOLD:
            if self._deep_opp_lunge:
                p, y = self._smooth_wrist(-0.10, -0.28, 0.26)
            else:
                p, y = self._aim_torso(self._attack_line, my_fw, my_arm, dist, opp_fw)
                p, y = self._smooth_wrist(p, y, 0.24)
            return {
                "footwork": _FW_RECOVER,
                "arm": _ARM_EXTEND,
                "line": self._attack_line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        if my_fw == _ST_LUNGE_DRIVE:
            self._lunge_ticks += 1
            if self._deep_opp_lunge:
                fw = _FW_LUNGE if self._lunge_ticks < self._desired_lunge_ticks else _FW_RECOVER
                p, y = self._smooth_wrist(-0.12, -0.28, 0.28)
            else:
                pulled_short = self._lunge_ticks >= 7 and dist > 2.08 and closing_vel < 0.25
                fw = _FW_RECOVER if (pulled_short or self._lunge_ticks >= self._desired_lunge_ticks) else _FW_LUNGE
                p, y = self._aim_torso(self._attack_line, my_fw, my_arm, dist, opp_fw)
                p, y = self._smooth_wrist(p, y, 0.26)
            return {
                "footwork": fw,
                "arm": _ARM_EXTEND,
                "line": self._attack_line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        if my_fw == _ST_FLECHE:
            p, y = self._aim_torso(self._attack_line, my_fw, my_arm, dist, opp_fw)
            p, y = self._smooth_wrist(p, y, 0.26)
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_EXTEND,
                "line": self._attack_line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # 2. CLOSE-RANGE / CORPS-A-CORPS MANAGEMENT
        # ------------------------------------------------------------------
        if dist < 1.32:
            fw = _FW_RETREAT if (can_retreat and not very_near_wall) else _FW_IDLE
            arm = _ARM_RETRACT if (dist < 1.04 or corps_norm > 0.30) else _ARM_EXTEND
            p, y = self._aim_torso(0, my_fw, my_arm, max(dist, 0.65), opp_fw)
            p, y = self._smooth_wrist(p, y, 0.24)
            return {
                "footwork": fw,
                "arm": arm,
                "line": 0,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # 3. INCOMING LUNGE / FLECHE: STRICT ZERO-PLANTING STOP-HIT!
        # ------------------------------------------------------------------
        opp_attacking = (
            opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE)
            or (closing_vel > 1.85 and opp_arm > 0.65 and dist < 2.35)
        )
        if opp_attacking and dist < 2.88:
            self._prep_timer = 0
            line = defend_line

            if opp_fw == _ST_FLECHE:
                # Against a Flèche (e.g. HeraBot/AresBot Sixte Flèche), stand firm (FW_IDLE)
                # with arm=1.00 Quarte stop-hit outside 2.10 m so our tip depresses >40 ms ahead!
                fw = _FW_RETREAT if (can_retreat and dist < 2.10) else _FW_IDLE
            elif moving_forward or self._adv_mem > 0:
                if my_cd <= 0.01 and dist < 2.24 and opp_fw == _ST_LUNGE_DRIVE and my_com < 0.54:
                    self._attack_line = line
                    self._deep_opp_lunge = False
                    self._lunge_ticks = 0
                    self._desired_lunge_ticks = 9
                    fw = _FW_LUNGE
                else:
                    fw = _FW_IDLE
            else:
                fw = _FW_RETREAT if (can_retreat and dist < 2.58) else _FW_IDLE

            p, y = self._aim_torso(line, my_fw, my_arm, dist, opp_fw)
            p, y = self._smooth_wrist(p, y, 0.30)
            return {
                "footwork": fw,
                "arm": _ARM_EXTEND,
                "line": line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # 4. INSTANT PUNISH ON VULNERABLE OPPONENT (LungeHold/Recovering/Planting/Off-Balance)
        # ------------------------------------------------------------------
        opp_vulnerable = (
            opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING)
            or (opp_fw == _ST_PLANTING and dist < 2.52)
            or opp_cd > 0.08
            or opp_com > 0.68
        )
        if opp_vulnerable and my_cd <= 0.01 and my_com < 0.55 and 1.38 <= dist <= 2.58:
            self._prep_timer = 0
            # CRITICAL: If opponent holds an extended Quarte blade during LungeHold/Recovering
            # (e.g. HermesBot!), NEVER lunge straight down Quarte into their arm=1.00 point!
            # Sweep them offline with a Deep Sixte-Opposition Lunge instead!
            opp_guarding_recovery = (
                opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING)
                and opp_arm > 0.88
                and opp_line == 0
                and my_arm < 0.70
            )
            if opp_guarding_recovery:
                self._attack_line = 1
                self._deep_opp_lunge = True
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 15 if dist > 2.00 else 11
                p, y = self._smooth_wrist(-0.11, -0.28, 0.28)
                return {
                    "footwork": _FW_LUNGE,
                    "arm": _ARM_EXTEND,
                    "line": 1,
                    "wrist_pitch": p,
                    "wrist_yaw": y,
                }

            self._attack_line = 0
            self._deep_opp_lunge = False
            self._lunge_ticks = 0
            self._desired_lunge_ticks = 14 if dist > 2.05 else 9
            safe_fleche = (
                dist > 2.30
                and opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING)
                and (opp_arm < 0.62 or opp_blade_offline or ahead)
            )
            fw = _FW_FLECHE if safe_fleche else _FW_LUNGE
            p, y = self._aim_torso(0, my_fw, my_arm, dist, opp_fw)
            p, y = self._smooth_wrist(p, y, 0.28)
            return {
                "footwork": fw,
                "arm": _ARM_EXTEND,
                "line": 0,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # 5. ACTIVE ARM-FIRST LUNGE PREPARATION
        # ------------------------------------------------------------------
        if self._prep_timer > 0:
            self._prep_timer -= 1
            p, y = self._aim_torso(self._attack_line, my_fw, my_arm, dist, opp_fw)
            p, y = self._smooth_wrist(p, y, 0.24)
            if self._prep_timer == 0 and my_cd <= 0.01 and my_com < 0.54 and dist <= 2.42:
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 13 if dist > 2.02 else 9
                use_fleche = (
                    (urgent and dist > 2.12 and opp_arm < 0.60)
                    or (dist > 2.28 and opp_arm < 0.48 and not ahead)
                )
                fw = _FW_FLECHE if use_fleche else _FW_LUNGE
                return {
                    "footwork": fw,
                    "arm": _ARM_EXTEND,
                    "line": self._attack_line,
                    "wrist_pitch": p,
                    "wrist_yaw": y,
                }
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_EXTEND,
                "line": self._attack_line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # 6A. ARCHETYPE 1: TRIDENT_SIXTE (Tight-Measure Deep Sixte-Opposition Lunge!)
        # ------------------------------------------------------------------
        is_non_lunging_sniper = (
            self._opp_total_lunges == 0
            and (opp_arm > 0.48 or self._opp_ext_ticks >= 12.0)
            and not (opp_arm <= 0.46 and closing_vel < -0.30)
        )
        if self._arch == _ARCH_TRIDENT_SIXTE or is_non_lunging_sniper:
            p, y = self._smooth_wrist(-0.11, -0.28, 0.26)
            launch_dist = 2.32 if self._opp_total_lunges > 0 else 2.28

            if dist > launch_dist:
                step_on = ((self._exchange_tick + self._tempo_seed) % 10 < 6) or dist > 2.65 or urgent
                fw = _FW_ADVANCE if (can_advance and step_on) else _FW_IDLE
                return {
                    "footwork": fw,
                    "arm": _ARM_NEUTRAL,
                    "line": 1,
                    "wrist_pitch": p,
                    "wrist_yaw": y,
                }

            if my_cd <= 0.01 and my_com < 0.54 and 1.80 <= dist <= launch_dist:
                # Ensure guard is already in Sixte (1) before launching Deep Sixte-Opposition Lunge!
                if my_line != 1:
                    return {
                        "footwork": _FW_IDLE,
                        "arm": _ARM_NEUTRAL,
                        "line": 1,
                        "wrist_pitch": p,
                        "wrist_yaw": y,
                    }
                self._attack_seq += 1
                self._attack_line = 1
                self._deep_opp_lunge = True
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 17
                return {
                    "footwork": _FW_LUNGE,
                    "arm": _ARM_EXTEND,
                    "line": 1,
                    "wrist_pitch": p,
                    "wrist_yaw": y,
                }

            fw = _FW_RETREAT if (can_retreat and dist < 2.18) else _FW_IDLE
            return {
                "footwork": fw,
                "arm": _ARM_NEUTRAL,
                "line": 1,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # 6B. ARCHETYPE 2: BROKEN_TEMPO (Pull-Short Counter-Time & Anti-Stall Breaker)
        # ------------------------------------------------------------------
        if self._arch == _ARCH_BROKEN_TEMPO:
            t = self._exchange_tick + self._tempo_seed
            stalled = self._exchange_tick > 110 or urgent
            if opp_vx_toward > 0.28 and opp_arm <= 0.48 and 1.95 <= dist <= 2.48:
                p, y = self._aim_torso(0, my_fw, my_arm, dist, opp_fw)
                p, y = self._smooth_wrist(p, y, 0.26)
                fw = _FW_RETREAT if (can_retreat and dist < 2.16) else _FW_IDLE
                return {
                    "footwork": fw,
                    "arm": _ARM_EXTEND,
                    "line": 0,
                    "wrist_pitch": p,
                    "wrist_yaw": y,
                }

            # Anti-stall / urgent clock-chase: NEVER deadlock at 2.22..2.46 m!
            if stalled and my_cd <= 0.01 and my_com < 0.54 and 1.80 <= dist <= 2.36:
                use_sixte = opp_line == 0 and opp_arm > 0.60
                self._attack_line = 1 if use_sixte else 0
                self._deep_opp_lunge = use_sixte
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 16 if use_sixte else 12
                if use_sixte:
                    p, y = self._smooth_wrist(-0.11, -0.28, 0.26)
                else:
                    p, y = self._aim_torso(0, my_fw, my_arm, dist, opp_fw)
                    p, y = self._smooth_wrist(p, y, 0.26)
                return {
                    "footwork": _FW_LUNGE,
                    "arm": _ARM_EXTEND,
                    "line": self._attack_line,
                    "wrist_pitch": p,
                    "wrist_yaw": y,
                }

            p, y = (
                self._aim_rel(0, forearm_x, forearm_y, forearm_z)
                if opp_arm > 0.46
                else self._aim_torso(0, my_fw, my_arm, dist, opp_fw)
            )
            p, y = self._smooth_wrist(p, y, 0.22)
            opp_closing_in = opp_vx_toward > 0.25 and 2.12 < dist < 2.95 and not stalled
            if dist > (2.28 if stalled else 2.46):
                fw = _FW_ADVANCE if (can_advance and (t % 12 < 6 or dist > 2.75 or stalled) and not opp_closing_in) else _FW_IDLE
                arm = _ARM_EXTEND if (opp_arm > 0.50 and dist < 2.65) else _ARM_NEUTRAL
            elif dist < 2.18:
                fw = _FW_RETREAT if (can_retreat and not stalled) else _FW_IDLE
                arm = _ARM_EXTEND
            else:
                fw = _FW_ADVANCE if (can_advance and stalled) else (_FW_RETREAT if (can_retreat and opp_vx_toward > 0.25 and dist < 2.38) else _FW_IDLE)
                arm = _ARM_EXTEND if opp_arm > 0.46 else _ARM_NEUTRAL
            return {
                "footwork": fw,
                "arm": arm,
                "line": 0,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # 6C. ARCHETYPE 0: COUNTER_SNIPER (Early Anti-March Stop-Hit + Reach-Parity Forearm Sniper)
        # ------------------------------------------------------------------
        snipe_lo = 2.08 + (0.06 if ahead else (-0.06 if urgent else 0.0))
        snipe_hi = 2.44 + (0.04 if ahead else (-0.06 if urgent else 0.0))

        # Early Anti-Marching Stop-Hit (vs advancing bent-arm opponents)
        if opp_vx_toward > 0.28 and opp_arm <= 0.48 and 1.95 <= dist <= 2.48:
            p, y = self._aim_torso(0, my_fw, my_arm, dist, opp_fw)
            p, y = self._smooth_wrist(p, y, 0.26)
            fw = _FW_RETREAT if (can_retreat and dist < 2.16) else _FW_IDLE
            return {
                "footwork": fw,
                "arm": _ARM_EXTEND,
                "line": 0,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        if opp_arm > 0.46:
            p, y = self._aim_rel(0, forearm_x, forearm_y, forearm_z)
            if opp_tip_y > 0.25:
                p, y = self._aim_torso(0, my_fw, my_arm, dist, opp_fw)
            p, y = self._smooth_wrist(p, y, 0.24)

            if dist > snipe_hi:
                # Early-brake when opponent is already marching toward us inside 2.95 m
                # so _adv_mem clears to 0 before they reach lunge range!
                opp_closing_in = opp_vx_toward > 0.25 and dist < 2.95 and not urgent
                step_on = ((self._exchange_tick + self._tempo_seed) % 12 < 5) or dist > 2.85 or urgent
                fw = _FW_ADVANCE if (can_advance and step_on and not opp_closing_in) else _FW_IDLE
                arm = _ARM_EXTEND if dist < 2.85 else _ARM_NEUTRAL
                self._snipe_phase = 0
            elif dist < snipe_lo:
                if moving_forward and my_cd <= 0.01 and my_com < 0.52:
                    self._attack_line = 0
                    self._deep_opp_lunge = False
                    self._lunge_ticks = 0
                    self._desired_lunge_ticks = 10
                    p, y = self._aim_torso(0, my_fw, my_arm, dist, opp_fw)
                    p, y = self._smooth_wrist(p, y, 0.26)
                    return {
                        "footwork": _FW_LUNGE,
                        "arm": _ARM_EXTEND,
                        "line": 0,
                        "wrist_pitch": p,
                        "wrist_yaw": y,
                    }
                fw = _FW_RETREAT if can_retreat else _FW_IDLE
                arm = _ARM_EXTEND
                self._snipe_phase = 0
            else:
                self._snipe_phase += 1
                if self._snipe_phase >= self._snipe_period:
                    self._snipe_phase = 0
                    self._snipe_period = 14 + int(self._next_rand() * 6)

                if self._snipe_phase < 5:
                    fw = _FW_ADVANCE if (can_advance and dist > 2.20 and opp_vx_toward < 0.15) else _FW_IDLE
                    arm = _ARM_EXTEND
                elif self._snipe_phase < 10:
                    fw = _FW_RETREAT if (can_retreat and opp_vx_toward > 0.22 and dist < 2.26) else _FW_IDLE
                    arm = _ARM_EXTEND
                    if (
                        self._snipe_phase == 7
                        and dist < (2.36 if (self._exchange_tick > 160 or urgent) else 2.24)
                        and (opp_arm < 0.78 or self._exchange_tick > 160 or urgent)
                        and closing_vel > -0.15
                        and my_cd <= 0.01
                        and my_com < 0.48
                        and ((self._exchange_tick + self._tempo_seed) % 3 == 0 or urgent or self._exchange_tick > 160)
                    ):
                        self._attack_line = 1
                        self._deep_opp_lunge = True
                        self._lunge_ticks = 0
                        self._desired_lunge_ticks = 15
                        p, y = self._smooth_wrist(-0.11, -0.28, 0.26)
                        return {
                            "footwork": _FW_LUNGE,
                            "arm": _ARM_EXTEND,
                            "line": 1,
                            "wrist_pitch": p,
                            "wrist_yaw": y,
                        }
                else:
                    fw = _FW_RETREAT if (can_retreat and dist < 2.34) else _FW_IDLE
                    arm = _ARM_EXTEND

            return {
                "footwork": fw,
                "arm": arm,
                "line": 0,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # Absence-of-blade / Neutral-arm opponent (e.g. HeraBot in Octave/Sixte Neutral!)
        t = self._exchange_tick + self._tempo_seed
        opp_pos = my_pos + dist
        opp_pinned = opp_pos >= 4.7
        opp_retreating = closing_vel < -0.30
        p, y = self._aim_torso(0, my_fw, my_arm, dist, opp_fw)
        p, y = self._smooth_wrist(p, y, 0.18)

        # Exposed high-line punish: opponent camping in low-line (Septime/Octave) with bent arm!
        opp_low_open = opp_line in (2, 3) and opp_arm < 0.55 and 1.75 <= dist <= 2.18
        if opp_low_open and my_cd <= 0.01 and my_com < 0.50 and (t % 10 < 4 or opp_pinned):
            self._attack_line = 0
            self._deep_opp_lunge = False
            self._prep_timer = 2
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_EXTEND,
                "line": 0,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        if opp_retreating and not opp_pinned:
            fw = _FW_ADVANCE if (can_advance and dist > 1.85) else _FW_IDLE
            arm = _ARM_NEUTRAL
        elif dist > (2.22 if opp_pinned else 2.20):
            opp_closing_in = opp_vx_toward > 0.25 and 2.12 < dist < 2.95 and not urgent
            fw = _FW_ADVANCE if (can_advance and (t % 12 < 7 or dist > 2.60) and not opp_closing_in) else _FW_IDLE
            arm = _ARM_NEUTRAL
        elif dist < 1.55 and can_retreat:
            fw = _FW_RETREAT
            arm = _ARM_EXTEND
        else:
            if my_cd <= 0.01 and my_com < 0.50 and (t % 15 < 4 or opp_pinned or urgent):
                self._attack_line = 0
                self._deep_opp_lunge = False
                self._prep_timer = 2 if opp_pinned else 3
                return {
                    "footwork": _FW_IDLE,
                    "arm": _ARM_EXTEND,
                    "line": 0,
                    "wrist_pitch": p,
                    "wrist_yaw": y,
                }
            fw = _FW_ADVANCE if (can_advance and t % 18 < 4 and dist > 1.85) else _FW_IDLE
            arm = _ARM_NEUTRAL

        return {
            "footwork": fw,
            "arm": arm,
            "line": 0,
            "wrist_pitch": p,
            "wrist_yaw": y,
        }
