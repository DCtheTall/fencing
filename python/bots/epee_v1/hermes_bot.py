"""HermesBot — Coach Hermes's Olympic Épée Heuristic Bot for the 8-Fencer FIE Épée Grand Prix (epee_v1).

Design Philosophy ("Broken-Tempo Footwork, Variable-Depth Half-Lunges & Instant Recovery-Window Punishing"):
1. Zero-Planting Broken-Tempo Footwork Engine:
   - Tracks exact reversal memory (`0.22 s` / 14 ticks) so we NEVER accidentally
     trigger the 65 ms `Planting (3)` freeze on `Advance -> Retreat`.
   - Uses deterministic irregular step lengths & micro-pauses (broken tempo /
     *temps perdu*) to disrupt opponent timing and prevent rhythm-locked stop-hits.
2. Variable-Depth Half-Lunges & Early-Extension Ambush:
   - Breaks the `2.05 m` Quarte-on-Quarte walk-in double-touch trap by extending
     early (`2.22-2.46 m`) against neutral marchers and firing crisp 5-6 tick
     Arm-First Half-Lunges (`depth ≈ 0.65`, fast 0.55x-scaled recovery) that
     score before an unextended opponent can ramp their arm (`~100 ms > 40 ms` lockout).
   - Deploys full-depth (17-tick) `Sixte (1)` Opposition Lunges strictly against
     non-lunging point-in-line snipers to duck under flat blades and sweep Quarte offline.
3. Instant Recovery-Window Punisher:
   - Exploits the biomechanics of `LungeHold (5)` (zero velocity, low hip) and
     `Recovering (6)` (negative `root_vx` makes axial tip-switch depression nearly
     impossible) by cancelling retreats/steps with zero delay into a Pursuit Lunge
     or Pursuit Flèche aimed at the opponent's rising chest.
4. Exact 3D Ego-Frame Aiming & CoM Balance Preservation:
   - Computes exact dynamic hip-drop during lunges (`depth = 1 - (1 - p)^3`),
     reconstructs opponent bell guard & exposed forearm from `obs[30..36]`, and
     rate-limits wrist deltas to keep `com_offset_ratio < 0.50` (zero tip jitter,
     100% lunge reach and parry torque).
5. Sliding-Window Archetype Adaptation:
   - Continuously classifies opponent lunge rate, extension rate, and dominant
     guard line over a sliding window to switch seamlessly between Anti-Sniper
     Deep Sixte Opposition, Pull-Short Counter-Time (vs Lungers/Flickers), and
     Early-Extension Half-Lunge Ambush (vs Neutral Marchers).
"""

from __future__ import annotations

import math
from collections import deque
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants mirrored from crates/sim-core/src/{fencer,blade}.rs
_PISTE_HALF_LEN = 7.0
_MAX_WRIST = 0.85
_LUNGE_MAX_TICKS = 17.0  # 0.28s at 60 Hz

# Guard line shoulder-relative offsets: (line_y, line_lat, low_line_pitch_bias)
_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),    # 0: Quarte (high inside)
    (0.02, 0.16, 0.04),     # 1: Sixte (high outside — strong outside opposition)
    (-0.34, -0.16, -0.14),  # 2: Septime (low inside)
    (-0.34, 0.18, -0.14),   # 3: Octave (low outside)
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

# Guard line codes
_LINE_QUARTE = 0
_LINE_SIXTE = 1
_LINE_SEPTIME = 2
_LINE_OCTAVE = 3

# Observed footwork state codes
_ST_ENGARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class HermesBot(BaseFencerBot):
    """Coach Hermes's Olympic Épée heuristic bot (v3)."""

    name = "HermesBot"

    def __init__(self) -> None:
        self._side: int = 0
        self._weapon: str = "epee"
        self._rng: int = 0x9E3779B97F4A7C15
        self._tick: int = 0
        self._reset_bout_state()

    def _reset_bout_state(self) -> None:
        self._last_phase: int = 0
        self._exchange_tick: int = 0
        self._prev_score_diff: int = 0
        self._consec_doubles: int = 0

        # Own footwork & reversal-memory tracking (Zero-Planting Engine)
        self._prev_my_fw: int = _ST_ENGARDE
        self._last_step_dir: int = 0   # +1 advance, -1 retreat
        self._rev_mem_ticks: int = 0   # 14 ticks = ~0.233 s (> 0.22 s sim window)

        # Broken-tempo footwork rhythm state
        self._tempo_phase: int = 0
        self._tempo_step_len: int = 5
        self._tempo_pause_len: int = 4

        # Active lunge / prep state
        self._attack_line: int = _LINE_QUARTE
        self._attack_style: int = 0    # 0=normal/punish, 1=shallow_half, 2=deep_sixte_opp
        self._lunge_ticks: int = 0
        self._desired_lunge_ticks: int = 10
        self._prep_timer: int = 0
        self._prep_style: int = 0
        self._snipe_phase: int = 0
        self._snipe_period: int = 15

        # Smoothed wrist command (keeps omega below 4.5 rad/s stability deadzone)
        self._prev_pitch: float = 0.0
        self._prev_yaw: float = 0.0

        # Sliding-window opponent telemetry
        self._prev_opp_fw: int = _ST_ENGARDE
        self._opp_total_lunges: int = 0
        self._opp_lunge_hist: deque[int] = deque(maxlen=240)
        self._opp_ext_hist: deque[int] = deque(maxlen=180)
        self._opp_lunge_sum: int = 0
        self._opp_ext_sum: int = 0

    def reset(self, side: int = 0, weapon: str = "epee") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._tick = 0
        s = (0x9E3779B97F4A7C15 ^ (self._side * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
        self._rng = s if s != 0 else 0x9E3779B97F4A7C15
        self._reset_bout_state()

    def _next_rand(self) -> float:
        x = (self._rng + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        self._rng = x
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return (z >> 11) * (1.0 / (1 << 53))

    def _roll_broken_tempo(self) -> None:
        """Sample an irregular step/pause cadence (broken tempo / temps perdu)."""
        r1 = self._next_rand()
        r2 = self._next_rand()
        if r1 < 0.45:
            self._tempo_step_len = 4
        elif r1 < 0.82:
            self._tempo_step_len = 6 + int(r1 * 4.0) % 3
        else:
            self._tempo_step_len = 10
        self._tempo_pause_len = 3 + int(r2 * 7.0)
        self._tempo_phase = 0

    def _aim_rel(self, line: int, rx: float, ry: float, rz: float) -> tuple[float, float]:
        """Compute normalized (wrist_pitch, wrist_yaw) from a 3D vector relative to MY guard."""
        _, _, low_bias = _LINE_OFFSETS[line]
        dx = max(rx, 0.28)
        horiz = math.hypot(dx, rz)
        desired_pitch = math.atan2(ry, max(horiz, 0.22))
        desired_yaw = math.atan2(rz, dx)
        cmd_pitch = (desired_pitch - low_bias) / _MAX_WRIST
        cmd_yaw = desired_yaw / _MAX_WRIST
        return _clamp(cmd_pitch, -0.95, 0.95), _clamp(cmd_yaw, -0.95, 0.95)

    def _aim_wrist_at(
        self,
        line: int,
        my_arm_ext: float,
        my_fw: int,
        target_dx: float,
        target_y: float,
        target_z: float,
    ) -> tuple[float, float]:
        """Exact ego-frame 3D aiming with cubic lunge hip-drop interpolation."""
        line_y, line_lat, _ = _LINE_OFFSETS[line]
        if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD):
            p = _clamp(self._lunge_ticks / _LUNGE_MAX_TICKS, 0.0, 1.0)
            depth = 1.0 - (1.0 - p) ** 3
            ds = _smoothstep(depth)
            my_hip_y = 0.84 + (0.46 - 0.84) * ds
            my_shoulder_x = 0.21 + 0.12 * ds
        elif my_fw == _ST_FLECHE:
            my_hip_y = 0.79
            my_shoulder_x = 0.34
        else:
            my_hip_y = 0.84
            my_shoulder_x = 0.21

        my_wrist_y = my_hip_y + 0.49 + line_y
        my_wrist_z = 0.105 + line_lat
        my_wrist_x = my_shoulder_x + 0.06 + 0.525 * my_arm_ext
        return self._aim_rel(line, target_dx - my_wrist_x, target_y - my_wrist_y, target_z - my_wrist_z)

    def _smooth_wrist(self, pitch: float, yaw: float, max_step: float) -> tuple[float, float]:
        """Rate-limit wrist deltas so CoM swing_instability remains zero."""
        dp = _clamp(pitch - self._prev_pitch, -max_step, max_step)
        dy = _clamp(yaw - self._prev_yaw, -max_step, max_step)
        p = _clamp(self._prev_pitch + dp, -0.95, 0.95)
        y = _clamp(self._prev_yaw + dy, -0.95, 0.95)
        self._prev_pitch = p
        self._prev_yaw = y
        return p, y

    def _update_opp_telemetry(self, opp_fw: int, opp_arm: float, dist: float) -> None:
        is_new_lunge = 1 if (
            opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE)
            and self._prev_opp_fw not in (_ST_LUNGE_DRIVE, _ST_FLECHE)
        ) else 0
        if is_new_lunge:
            self._opp_total_lunges += 1
        if len(self._opp_lunge_hist) == self._opp_lunge_hist.maxlen:
            self._opp_lunge_sum -= self._opp_lunge_hist[0]
        self._opp_lunge_hist.append(is_new_lunge)
        self._opp_lunge_sum += is_new_lunge

        is_ext = 1 if (opp_fw in (_ST_ENGARDE, _ST_STEP_REACH, _ST_STEP_CLOSE) and opp_arm > 0.52 and dist < 2.68) else 0
        if len(self._opp_ext_hist) == self._opp_ext_hist.maxlen:
            self._opp_ext_sum -= self._opp_ext_hist[0]
        self._opp_ext_hist.append(is_ext)
        self._opp_ext_sum += is_ext

        self._prev_opp_fw = opp_fw

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1

        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_vel = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * _PISTE_HALF_LEN
        my_vx = float(obs[3]) * 5.0
        my_com = float(obs[4])
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])

        opp_com = float(obs[9])
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_cd = float(obs[11])
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent 3D blade nodes relative to MY guard (ego frame)
        n1x, n1y, n1z = float(obs[30]), float(obs[31]), float(obs[32])
        n2x, n2y, n2z = float(obs[33]), float(obs[34]), float(obs[35])
        opp_tip_y, opp_tip_z = float(obs[40]), float(obs[41])

        clock_norm = float(obs[45])
        score_diff = int(round(float(obs[46]) * 15.0))
        phase = int(round(float(obs[47]) * 4.0))

        # Track non-Fence phases (TouchScored, Corps-a-Corps, Lockout, MatchOver)
        if phase != 0:
            if phase == 2 and self._last_phase != 2:
                if score_diff == self._prev_score_diff:
                    self._consec_doubles += 1
                else:
                    self._consec_doubles = 0
                self._prev_score_diff = score_diff
            self._last_phase = phase
            self._lunge_ticks = 0
            self._exchange_tick = 0
            self._prep_timer = 0
            self._snipe_phase = 0
            self._last_step_dir = 0
            self._rev_mem_ticks = 0
            self._prev_my_fw = _ST_ENGARDE
            self._prev_opp_fw = _ST_ENGARDE
            start_line = _LINE_SIXTE if (self._opp_lunge_sum == 0 and self._opp_ext_sum >= 12) else _LINE_QUARTE
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_NEUTRAL,
                "line": start_line,
                "wrist_pitch": 0.0,
                "wrist_yaw": 0.0,
            }

        if self._last_phase != 0:
            self._last_phase = 0
            self._exchange_tick = 0
            self._roll_broken_tempo()
            self._snipe_period = 13 + int(self._next_rand() * 7.0)

        self._exchange_tick += 1

        # Update own reversal-memory tracker (Zero-Planting Engine)
        if self._rev_mem_ticks > 0:
            self._rev_mem_ticks -= 1
            if self._rev_mem_ticks == 0:
                self._last_step_dir = 0
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if my_vx > 0.12:
                self._last_step_dir = 1
                self._rev_mem_ticks = 14
            elif my_vx < -0.12:
                self._last_step_dir = -1
                self._rev_mem_ticks = 14
        elif self._prev_my_fw == _ST_STEP_CLOSE and my_fw == _ST_ENGARDE:
            self._rev_mem_ticks = 14
        elif my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD, _ST_RECOVERING, _ST_FLECHE):
            self._last_step_dir = 0
            self._rev_mem_ticks = 0
        self._prev_my_fw = my_fw

        moving_forward = my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and my_vx > 0.15
        can_retreat_clean = not moving_forward and not (self._last_step_dir > 0 and self._rev_mem_ticks > 0)
        can_advance_clean = not (my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and my_vx < -0.15) and not (
            self._last_step_dir < 0 and self._rev_mem_ticks > 0
        )

        # Update sliding-window opponent telemetry
        self._update_opp_telemetry(opp_fw, opp_arm, dist)

        # Reconstruct opponent bell guard & exposed forearm relative to MY guard
        gx = 2.0 * n1x - n2x
        gy = 2.0 * n1y - n2y
        gz = 2.0 * n1z - n2z
        forearm_x = max(gx + 0.16, 0.35)
        forearm_y = _clamp(gy - 0.03, -0.09, 0.04)
        forearm_z = _clamp(gz + (-0.05 if gz > -0.08 else 0.05), -0.22, 0.16)

        # Opponent torso target height & depth
        if opp_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD):
            opp_target_y = 0.88
            opp_torso_x = dist - 0.27
        elif opp_fw == _ST_RECOVERING:
            opp_target_y = 1.07
            opp_torso_x = dist - 0.17
        elif opp_fw == _ST_FLECHE:
            opp_target_y = 1.12
            opp_torso_x = dist - 0.24
        else:
            opp_target_y = 1.18
            opp_torso_x = dist - 0.12

        near_back_wall = my_pos < -5.3
        ahead = score_diff >= 1
        behind = score_diff <= -1
        urgent = behind and clock_norm < 0.35
        opp_blade_offline = opp_tip_y > 0.22 or opp_tip_y < -0.46 or abs(opp_tip_z) > 0.28

        # ------------------------------------------------------------------
        # 1. OWN ACTIVE LUNGE / FLECHE / RECOVERY MANAGEMENT (Variable-Depth)
        # ------------------------------------------------------------------
        if my_fw == _ST_LUNGE_HOLD:
            if self._attack_style == 2:
                p, y = self._smooth_wrist(-0.10, -0.28, 0.26)
            else:
                p, y = self._aim_wrist_at(self._attack_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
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
            if self._attack_style == 2:
                fw = _FW_LUNGE if self._lunge_ticks < self._desired_lunge_ticks else _FW_RECOVER
                p, y = self._smooth_wrist(-0.12, -0.28, 0.28)
            elif self._attack_style == 1:
                # Variable-Depth Shallow Half-Lunge (5-6 ticks): crisp snipe/ambush, fast recovery!
                fw = _FW_LUNGE if self._lunge_ticks < self._desired_lunge_ticks else _FW_RECOVER
                if opp_arm > 0.50 and dist > 1.85 and opp_line not in (_LINE_SEPTIME, _LINE_OCTAVE):
                    p, y = self._aim_rel(self._attack_line, forearm_x, forearm_y, forearm_z)
                else:
                    p, y = self._aim_wrist_at(self._attack_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
                p, y = self._smooth_wrist(p, y, 0.26)
            else:
                pulled_short = self._lunge_ticks >= 6 and dist > 2.12 and closing_vel < 0.20
                fw = _FW_RECOVER if (pulled_short or self._lunge_ticks >= self._desired_lunge_ticks) else _FW_LUNGE
                p, y = self._aim_wrist_at(self._attack_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
                p, y = self._smooth_wrist(p, y, 0.26)
            return {
                "footwork": fw,
                "arm": _ARM_EXTEND,
                "line": self._attack_line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        if my_fw == _ST_FLECHE:
            p, y = self._aim_wrist_at(self._attack_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.26)
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_EXTEND,
                "line": self._attack_line,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        if my_fw == _ST_RECOVERING:
            if opp_fw == _ST_LUNGE_DRIVE and opp_line == _LINE_SIXTE and dist < 2.45:
                p, y = self._smooth_wrist(-0.11, -0.26, 0.28)
                return {
                    "footwork": _FW_IDLE,
                    "arm": _ARM_EXTEND,
                    "line": _LINE_SIXTE,
                    "wrist_pitch": p,
                    "wrist_yaw": y,
                }
            p, y = self._aim_wrist_at(_LINE_QUARTE, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.24)
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_EXTEND if dist < 2.55 else _ARM_NEUTRAL,
                "line": _LINE_QUARTE,
                "wrist_pitch": p,
                "wrist_yaw": y,
            }

        # ------------------------------------------------------------------
        # 2. CLOSE-RANGE / CORPS-A-CORPS MANAGEMENT
        # ------------------------------------------------------------------
        if dist < 1.32:
            fw = _FW_RETREAT if (not near_back_wall and can_retreat_clean) else _FW_IDLE
            arm = _ARM_RETRACT if dist < 1.06 else _ARM_EXTEND
            p, y = self._aim_wrist_at(_LINE_QUARTE, my_arm, my_fw, max(dist - 0.10, 0.55), opp_target_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.24)
            return {"footwork": fw, "arm": arm, "line": _LINE_QUARTE, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 3. INCOMING ATTACK DEFENSE (ZERO-PLANTING PULL-SHORT & STOP-HIT)
        # ------------------------------------------------------------------
        opp_attacking = opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE) or (
            closing_vel > 1.85 and opp_arm > 0.65 and dist < 2.38
        )
        if opp_attacking and dist < 2.88:
            def_line = _LINE_QUARTE
            if opp_fw == _ST_FLECHE:
                fw = _FW_RETREAT if (not near_back_wall and can_retreat_clean and 1.85 < dist < 2.50) else _FW_IDLE
                p, y = self._aim_wrist_at(def_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
            elif not can_retreat_clean:
                # Caught mid-advance or in reversal memory: NEVER trigger Planting!
                # Match Sixte opposition if opponent lunges in Sixte (so they can't sweep our Quarte offline!).
                if my_cd <= 0.01 and my_com < 0.52 and dist < 2.15 and opp_fw == _ST_LUNGE_DRIVE:
                    if opp_line == _LINE_SIXTE:
                        self._attack_line = _LINE_SIXTE
                        self._attack_style = 2
                        self._lunge_ticks = 0
                        self._desired_lunge_ticks = 10
                        p, y = self._smooth_wrist(-0.11, -0.28, 0.28)
                        return {"footwork": _FW_LUNGE, "arm": _ARM_EXTEND, "line": _LINE_SIXTE, "wrist_pitch": p, "wrist_yaw": y}
                    self._attack_line = _LINE_QUARTE
                    self._attack_style = 0
                    self._lunge_ticks = 0
                    self._desired_lunge_ticks = 8
                    fw = _FW_LUNGE
                else:
                    fw = _FW_IDLE
                    if opp_fw == _ST_LUNGE_DRIVE and opp_line == _LINE_SIXTE:
                        p, y = self._smooth_wrist(-0.11, -0.26, 0.28)
                        self._prep_timer = 0
                        return {"footwork": _FW_IDLE, "arm": _ARM_EXTEND, "line": _LINE_SIXTE, "wrist_pitch": p, "wrist_yaw": y}
                p, y = self._aim_wrist_at(def_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
            else:
                fw = _FW_RETREAT if (not near_back_wall and dist < 2.62) else _FW_IDLE
                if dist > 1.92 and opp_arm > 0.60 and opp_tip_y < 0.25:
                    p, y = self._aim_rel(def_line, forearm_x, forearm_y, forearm_z)
                else:
                    p, y = self._aim_wrist_at(def_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)

            p, y = self._smooth_wrist(p, y, 0.28)
            self._prep_timer = 0
            return {"footwork": fw, "arm": _ARM_EXTEND, "line": def_line, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 4. INSTANT RECOVERY-WINDOW PUNISHER (Signature Hermes Mechanic)
        # ------------------------------------------------------------------
        opp_in_recovery = opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING)
        opp_vulnerable = (
            opp_in_recovery
            or (opp_fw == _ST_PLANTING and dist < 2.40)
            or opp_cd > 0.07
            or opp_com > 0.66
        )
        if opp_vulnerable and my_cd <= 0.01 and my_com < 0.55 and 1.38 <= dist <= 2.70:
            # When punishing a recovering opponent who keeps an extended Quarte point out,
            # use Sixte opposition to sweep their recovering blade offline & bypass their guard!
            use_sixte_punish = (
                opp_in_recovery
                and opp_arm > 0.65
                and opp_line == _LINE_QUARTE
                and 2.00 <= dist <= 2.46
            )
            self._attack_line = _LINE_SIXTE if use_sixte_punish else _LINE_QUARTE
            self._attack_style = 2 if use_sixte_punish else 0
            self._lunge_ticks = 0
            self._desired_lunge_ticks = 15 if (use_sixte_punish or dist > 2.08) else 9

            # NEVER Flèche into an extended point (opp_arm >= 0.58) even during Recovering:
            # charging at +4.6 m/s gives the recovering tip >3 m/s axial velocity!
            safe_fleche = (
                opp_in_recovery
                and dist > 2.34
                and (opp_arm < 0.58 or opp_blade_offline)
            )
            if safe_fleche:
                self._attack_line = _LINE_QUARTE
                self._attack_style = 0
                fw = _FW_FLECHE
            elif dist <= 2.52:
                fw = _FW_LUNGE
            else:
                fw = _FW_ADVANCE if can_advance_clean else _FW_IDLE

            if self._attack_style == 2:
                p, y = self._smooth_wrist(-0.11, -0.28, 0.28)
            else:
                p, y = self._aim_wrist_at(self._attack_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
                p, y = self._smooth_wrist(p, y, 0.28)
            self._prep_timer = 0
            return {"footwork": fw, "arm": _ARM_EXTEND, "line": self._attack_line, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 5. ACTIVE ARM-FIRST LUNGE PREPARATION
        # ------------------------------------------------------------------
        if self._prep_timer > 0:
            self._prep_timer -= 1
            p, y = self._aim_wrist_at(self._attack_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.25)
            if self._prep_timer == 0 and my_cd <= 0.01 and my_com < 0.54 and dist <= 2.50:
                self._attack_style = self._prep_style
                self._lunge_ticks = 0
                if self._prep_style == 1:
                    self._desired_lunge_ticks = 6
                else:
                    self._desired_lunge_ticks = 14 if dist > 2.02 else 9
                use_fleche = (
                    self._prep_style == 0
                    and ((urgent and dist > 2.10) or (dist > 2.30 and opp_arm < 0.48 and not ahead))
                )
                fw = _FW_FLECHE if use_fleche else _FW_LUNGE
                return {"footwork": fw, "arm": _ARM_EXTEND, "line": self._attack_line, "wrist_pitch": p, "wrist_yaw": y}
            return {"footwork": _FW_IDLE, "arm": _ARM_EXTEND, "line": self._attack_line, "wrist_pitch": p, "wrist_yaw": y}

        # Advance broken-tempo phase
        self._tempo_phase += 1
        if self._tempo_phase >= self._tempo_step_len + self._tempo_pause_len:
            self._roll_broken_tempo()
        tempo_step_active = self._tempo_phase < self._tempo_step_len
        is_heavy_lunger = self._opp_lunge_sum >= 2 or (self._opp_total_lunges >= 3 and self._opp_lunge_sum >= 1)

        # ------------------------------------------------------------------
        # 6A. MODE A: DEEP SIXTE-OPPOSITION vs NON-LUNGING SNIPERS
        # ------------------------------------------------------------------
        low_lunge_sniper = (
            self._opp_lunge_sum == 0
            and (opp_arm > 0.48 or self._opp_ext_sum >= 12)
            and not (opp_arm <= 0.46 and closing_vel < -0.30)
        )
        if low_lunge_sniper:
            p, y = self._smooth_wrist(-0.11, -0.28, 0.26)
            if dist > 2.42:
                fw = _FW_ADVANCE if (can_advance_clean and (tempo_step_active or dist > 2.78)) else _FW_IDLE
                return {"footwork": fw, "arm": _ARM_NEUTRAL, "line": _LINE_SIXTE, "wrist_pitch": p, "wrist_yaw": y}
            if my_cd <= 0.01 and my_com < 0.54 and 1.86 <= dist <= 2.42:
                self._attack_line = _LINE_SIXTE
                self._attack_style = 2
                self._lunge_ticks = 0
                self._desired_lunge_ticks = 17
                return {"footwork": _FW_LUNGE, "arm": _ARM_EXTEND, "line": _LINE_SIXTE, "wrist_pitch": p, "wrist_yaw": y}
            fw = _FW_RETREAT if (not near_back_wall and can_retreat_clean and dist < 2.25) else _FW_IDLE
            return {"footwork": fw, "arm": _ARM_NEUTRAL, "line": _LINE_SIXTE, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 6B. MODE B: BROKEN-TEMPO HALF-LUNGE & FOREARM-SNIPE COUNTER-TIME
        # ------------------------------------------------------------------
        snipe_lo = (2.18 if is_heavy_lunger else 2.08) + (0.06 if ahead else (-0.06 if urgent else 0.0))
        snipe_hi = (2.48 if is_heavy_lunger else 2.42) + (0.04 if ahead else (-0.06 if urgent else 0.0))
        opp_arm_exposed = opp_arm > 0.46

        if opp_arm_exposed:
            if opp_tip_y > 0.25 or opp_line in (_LINE_SEPTIME, _LINE_OCTAVE):
                # Opponent blade is high off-line OR dropped into low line (Septime/Octave):
                # high chest is wide open — aim straight at torso instead of low forearm!
                p, y = self._aim_wrist_at(_LINE_QUARTE, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
            else:
                p, y = self._aim_rel(_LINE_QUARTE, forearm_x, forearm_y, forearm_z)
            p, y = self._smooth_wrist(p, y, 0.24)

            if dist > snipe_hi:
                fw = _FW_ADVANCE if (can_advance_clean and (tempo_step_active or dist > 2.85)) else _FW_IDLE
                arm = _ARM_EXTEND if dist < 2.86 else _ARM_NEUTRAL
                self._snipe_phase = 0
            elif dist < snipe_lo:
                fw = _FW_RETREAT if (not near_back_wall and can_retreat_clean) else _FW_IDLE
                arm = _ARM_EXTEND
                self._snipe_phase = 0
            else:
                self._snipe_phase += 1
                if self._snipe_phase >= self._snipe_period:
                    self._snipe_phase = 0
                    self._snipe_period = 13 + int(self._next_rand() * 7.0)

                if self._snipe_phase < 4:
                    fw = _FW_ADVANCE if (can_advance_clean and dist > (2.30 if is_heavy_lunger else 2.20)) else _FW_IDLE
                    arm = _ARM_EXTEND
                elif self._snipe_phase < 10:
                    fw = _FW_IDLE
                    arm = _ARM_EXTEND
                    # Variable-depth 5-tick Half-Lunge snipe/bait (never deep-lunge into extended lunger!)
                    if (
                        self._snipe_phase == 6
                        and 2.15 <= dist <= 2.38
                        and closing_vel > -0.25
                        and (not is_heavy_lunger or closing_vel < 0.35)
                        and my_cd <= 0.01
                        and my_com < 0.48
                        and (self._next_rand() < (0.28 if is_heavy_lunger else 0.42) or urgent)
                    ):
                        self._attack_line = _LINE_QUARTE
                        self._attack_style = 1
                        self._lunge_ticks = 0
                        self._desired_lunge_ticks = 5
                        return {"footwork": _FW_LUNGE, "arm": _ARM_EXTEND, "line": _LINE_QUARTE, "wrist_pitch": p, "wrist_yaw": y}
                else:
                    fw = _FW_RETREAT if (not near_back_wall and can_retreat_clean and dist < 2.36) else _FW_IDLE
                    arm = _ARM_EXTEND if opp_arm > 0.68 else _ARM_NEUTRAL

            return {"footwork": fw, "arm": arm, "line": _LINE_QUARTE, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 7. ABSENCE-OF-BLADE / NEUTRAL MARCHER AMBUSH (opp_arm <= 0.46)
        # ------------------------------------------------------------------
        # KEY BREAKTHROUGH: Never walk passively with ARM_NEUTRAL into 2.05 m
        # Quarte-on-Quarte doubles! Extend early at 2.24-2.48 m to stop-hit
        # incoming neutral marchers OR fire a crisp 2-tick Arm-First Half-Lunge!
        opp_pos = my_pos + dist
        opp_pinned = opp_pos >= 4.7
        opp_retreating = closing_vel < -0.30
        p, y = self._aim_wrist_at(_LINE_QUARTE, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
        p, y = self._smooth_wrist(p, y, 0.20)

        if opp_retreating and not opp_pinned:
            fw = _FW_ADVANCE if (can_advance_clean and dist > 1.92) else _FW_IDLE
            arm = _ARM_NEUTRAL
        elif dist > (2.48 if not opp_pinned else 2.28):
            fw = _FW_ADVANCE if (can_advance_clean and (tempo_step_active or dist > 2.75)) else _FW_IDLE
            arm = _ARM_NEUTRAL
        elif dist < 1.56 and not near_back_wall and can_retreat_clean:
            fw = _FW_RETREAT
            arm = _ARM_EXTEND
        else:
            # Opponent is neutral inside 2.48 m!
            # Against a Neutral-Arm March-and-Lunger, threaten with an extended point
            # and pull short cleanly instead of lunging head-on into a mutual lunge double!
            if self._opp_lunge_sum >= 1 and self._opp_ext_sum < 8 and closing_vel > 0.35 and 2.18 <= dist <= 2.48:
                fw = _FW_RETREAT if (not near_back_wall and can_retreat_clean and dist < 2.36) else _FW_IDLE
                return {"footwork": fw, "arm": _ARM_EXTEND, "line": _LINE_QUARTE, "wrist_pitch": p, "wrist_yaw": y}
            # Otherwise, fire a crisp Arm-First Variable-Depth Half-Lunge Ambush (5-6 ticks)
            # so our tip strikes while their arm is still ramping from 0.42!
            if my_cd <= 0.01 and my_com < 0.50 and (dist <= 2.42 or opp_pinned or urgent):
                self._attack_line = _LINE_QUARTE
                self._prep_style = 0 if (opp_pinned or dist < 2.02) else 1
                self._prep_timer = 1 if (closing_vel > 0.30 and dist <= 2.38) else 2
                return {"footwork": _FW_IDLE, "arm": _ARM_EXTEND, "line": _LINE_QUARTE, "wrist_pitch": p, "wrist_yaw": y}
            fw = _FW_ADVANCE if (can_advance_clean and tempo_step_active and dist > 2.24) else _FW_IDLE
            arm = _ARM_EXTEND if dist < 2.44 else _ARM_NEUTRAL

        return {"footwork": fw, "arm": arm, "line": _LINE_QUARTE, "wrist_pitch": p, "wrist_yaw": y}
