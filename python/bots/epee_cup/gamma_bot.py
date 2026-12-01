"""GammaBot — Olympic Épée heuristic bot for the 4-Fencer FIE Épée Cup (Championship Final v10).

Design philosophy (Coach Gamma):
1. Adaptive Olympic Épée Archetype Recognition (Pure Heuristic):
   - Tracks opponent lunging frequency (`_opp_lunge_count`) and arm extension
     tendencies in real time to deploy the exact Olympic counter-strategy:
   - **Mode A — Deep Sixte-Opposition Lunge (vs Non-Lunging Snipers / Point-in-Line):**
     Approaches with arm protected (`Neutral`) in `Sixte (1)` (`z = +0.265`,
     outside opponent's Quarte sniping line so they cannot snipe our arm at
     `2.30 m`), then launches a deep `Sixte (1)` opposition lunge from `2.10–2.44 m`
     (`yaw ≈ -0.28`, sweeping opponent's Quarte blade offline while our lunging
     torso ducks underneath their flat en-garde tip).
   - **Mode B — Reach-Parity Forearm Sniper + Retreating Stop-Hit (vs Lungers / Flickers):**
     Extends early inside `2.88 m`, aims cleanly under opponent's bell guard into
     their forearm/elbow, avoids the 65 ms `Planting` freeze on `Advance -> Retreat`,
     and punishes `LungeHold (5)` / `Recovering (6)` / `Planting (3)` immediately.
2. Instant Flèche & Lunge Stop-Hits:
   - Against incoming Flèches (`opp_fw == 7`, including Sixte Flèches), fires a
     steady Quarte (`line = 0`) stop-hit straight into their charging chest.
   - Against incoming Lunges (`opp_fw == 4`), fires a retreating Quarte stop-hit
     (or zero-delay counter-lunge if caught mid-advance).
3. Instant Off-Line / Feint-Sweep Punish & Anti-Turtle Wall-Pinning:
   - Punishes high-pitch beats, flick windups, and wide sweeps immediately.
   - Marches retreating passive turtles to their rear wall before lunging.
4. Balance Preservation & 15-Touch FIE Priority Minute Discipline:
   - Smooths wrist deltas (`com_offset_ratio < 0.55`), respects rear piste edge
     (`my_pos < -5.3 m`), and adapts tempo/measure to score differential and clock.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants (matching crates/sim-core/src/{fencer,blade}.rs)
_PISTE_HALF_LEN = 7.0
_MAX_WRIST = 0.85

# Guard line shoulder-relative offsets: (line_y, line_lat, low_line_pitch_bias)
_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),    # 0: Quarte (high inside — straightest axial shot)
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


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


class GammaBot(BaseFencerBot):
    """Olympic Épée heuristic bot — Championship Final v10."""

    name = "GammaBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "epee"
        self._tick = 0
        self._rng = 0x9E3779B97F4A7C15
        self._reset_bout_state()

    def _reset_bout_state(self) -> None:
        self._exchange_tick = 0
        self._attack_line = 0
        self._lunge_hold_ticks = 0
        self._desired_lunge_ticks = 14
        self._prev_pitch = 0.0
        self._prev_yaw = 0.0
        self._last_phase = 0
        self._tempo_seed = 0
        self._snipe_phase = 0
        self._snipe_period = 15
        self._prep_timer = 0
        self._opp_lunge_count = 0
        self._prev_opp_fw = 0
        self._opp_sniper_ticks = 0

    def reset(self, side: int = 0, weapon: str = "epee") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._tick = 0
        self._rng = (0x9E3779B97F4A7C15 ^ (self._side * 0xBF58476D1CE4E5B9)) & 0xFFFFFFFFFFFFFFFF
        self._reset_bout_state()

    def _next_rand(self) -> float:
        x = (self._rng + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        self._rng = x
        z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return (z >> 11) * (1.0 / (1 << 53))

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
        """Compute normalized (wrist_pitch, wrist_yaw) to aim point-on at an ego-frame target."""
        line_y, line_lat, _ = _LINE_OFFSETS[line]
        if my_fw in (4, 5):  # LungeDrive / LungeHold
            my_hip_y = 0.56
            my_shoulder_x = 0.30
        elif my_fw == 7:  # Fleche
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
        """Rate-limit wrist deltas so CoM swing_instability stays at zero."""
        dp = _clamp(pitch - self._prev_pitch, -max_step, max_step)
        dy = _clamp(yaw - self._prev_yaw, -max_step, max_step)
        p = _clamp(self._prev_pitch + dp, -0.95, 0.95)
        y = _clamp(self._prev_yaw + dy, -0.95, 0.95)
        self._prev_pitch = p
        self._prev_yaw = y
        return p, y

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

        # Reset exchange state during non-Fence phases
        if phase != 0:
            self._last_phase = phase
            self._lunge_hold_ticks = 0
            self._exchange_tick = 0
            self._prep_timer = 0
            self._snipe_phase = 0
            self._prev_opp_fw = 0
            return {"footwork": _FW_IDLE, "arm": _ARM_NEUTRAL, "line": 1 if self._opp_lunge_count == 0 else 0, "wrist_pitch": 0.0, "wrist_yaw": 0.0}

        if self._last_phase != 0:
            self._last_phase = 0
            self._exchange_tick = 0
            self._tempo_seed = int(self._next_rand() * 1000)
            self._snipe_period = 14 + int(self._next_rand() * 6)

        self._exchange_tick += 1
        if opp_fw == 4 and self._prev_opp_fw != 4:
            self._opp_lunge_count += 1
        if opp_fw in (0, 1, 2) and opp_arm > 0.55 and dist < 2.65:
            self._opp_sniper_ticks += 1
        self._prev_opp_fw = opp_fw

        # Reconstruct opponent's bell guard & exposed forearm relative to MY guard
        gx = 2.0 * n1x - n2x
        gy = 2.0 * n1y - n2y
        gz = 2.0 * n1z - n2z
        forearm_x = max(gx + 0.16, 0.35)
        forearm_y = _clamp(gy - 0.03, -0.09, 0.04)
        forearm_z = _clamp(gz + (-0.05 if gz > -0.08 else 0.05), -0.22, 0.16)

        # Opponent torso target height & depth
        if opp_fw in (4, 5):  # LungeDrive / LungeHold
            opp_target_y = 0.88
            opp_torso_x = dist - 0.27
        elif opp_fw == 6:  # Recovering
            opp_target_y = 1.06
            opp_torso_x = dist - 0.18
        elif opp_fw == 7:  # Fleche
            opp_target_y = 1.12
            opp_torso_x = dist - 0.24
        else:
            opp_target_y = 1.18
            opp_torso_x = dist - 0.12

        near_back_wall = my_pos < -5.3
        ahead = score_diff >= 1
        behind = score_diff <= -1
        urgent = behind and clock_norm < 0.35
        opp_blade_offline = opp_tip_y > 0.20 or opp_tip_y < -0.46 or abs(opp_tip_z) > 0.28
        moving_forward = (my_fw in (1, 2) and my_vx > 0.25)

        # ------------------------------------------------------------------
        # 1. OWN ACTIVE LUNGE / FLECHE / RECOVERY MANAGEMENT
        # ------------------------------------------------------------------
        if my_fw == 5:  # LungeHold -> recover immediately!
            if self._attack_line == 1:
                p, y = self._smooth_wrist(-0.10, -0.28, 0.26)
            else:
                p, y = self._aim_wrist_at(self._attack_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
                p, y = self._smooth_wrist(p, y, 0.24)
            return {"footwork": _FW_RECOVER, "arm": _ARM_EXTEND, "line": self._attack_line, "wrist_pitch": p, "wrist_yaw": y}

        if my_fw == 4:  # LungeDrive -> drive point straight into target
            self._lunge_hold_ticks += 1
            if self._attack_line == 1:
                # Deep Sixte-Opposition Lunge: drive full depth so torso ducks under flat blades!
                fw = _FW_LUNGE if self._lunge_hold_ticks < self._desired_lunge_ticks else _FW_RECOVER
                p, y = self._smooth_wrist(-0.12, -0.28, 0.28)
            else:
                pulled_short = self._lunge_hold_ticks >= 7 and dist > 2.08 and closing_vel < 0.25
                fw = _FW_RECOVER if (pulled_short or self._lunge_hold_ticks >= self._desired_lunge_ticks) else _FW_LUNGE
                p, y = self._aim_wrist_at(self._attack_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
                p, y = self._smooth_wrist(p, y, 0.26)
            return {"footwork": fw, "arm": _ARM_EXTEND, "line": self._attack_line, "wrist_pitch": p, "wrist_yaw": y}

        if my_fw == 7:  # Fleche -> drive point straight into torso
            p, y = self._aim_wrist_at(self._attack_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.26)
            return {"footwork": _FW_IDLE, "arm": _ARM_EXTEND, "line": self._attack_line, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 2. CLOSE-RANGE / CORPS-A-CORPS MANAGEMENT
        # ------------------------------------------------------------------
        if dist < 1.32:
            fw = _FW_RETREAT if (not near_back_wall and not moving_forward) else _FW_IDLE
            arm = _ARM_RETRACT if dist < 1.06 else _ARM_EXTEND
            p, y = self._aim_wrist_at(0, my_arm, my_fw, max(dist - 0.10, 0.55), opp_target_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.24)
            return {"footwork": fw, "arm": arm, "line": 0, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 3. INCOMING LUNGE / FLECHE: ZERO-PLANTING STOP-HIT!
        # ------------------------------------------------------------------
        opp_attacking = opp_fw in (4, 7) or (closing_vel > 1.85 and opp_arm > 0.65 and dist < 2.35)
        if opp_attacking and dist < 2.85:
            line = 0
            if opp_fw == 7:
                # Against a Flèche (e.g. Sixte Flèche), steady Quarte stop-hit straight into chest!
                fw = _FW_RETREAT if (not near_back_wall and not moving_forward and dist < 2.45) else _FW_IDLE
            elif moving_forward:
                fw = _FW_LUNGE if (my_cd <= 0.01 and dist < 2.25 and opp_fw == 4) else _FW_IDLE
                if fw == _FW_LUNGE:
                    self._attack_line = 0
                    self._lunge_hold_ticks = 0
                    self._desired_lunge_ticks = 9
            else:
                fw = _FW_RETREAT if (not near_back_wall and dist < 2.50) else _FW_IDLE
            p, y = self._aim_wrist_at(line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.30)
            self._prep_timer = 0
            return {"footwork": fw, "arm": _ARM_EXTEND, "line": line, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 4. PUNISH VULNERABLE OPPONENT (LungeHold, Recovering, Planting, Off-Balance)
        # ------------------------------------------------------------------
        opp_vulnerable = (
            opp_fw in (5, 6)
            or (opp_fw == 3 and dist < 2.38)
            or opp_cd > 0.08
            or opp_com > 0.68
        )
        if opp_vulnerable and my_cd <= 0.01 and my_com < 0.55 and 1.38 <= dist <= 2.58:
            self._attack_line = 0
            self._lunge_hold_ticks = 0
            self._desired_lunge_ticks = 14 if dist > 2.05 else 9
            safe_fleche = dist > 2.32 and opp_fw in (5, 6) and (opp_arm < 0.60 or opp_blade_offline or ahead)
            fw = _FW_FLECHE if safe_fleche else _FW_LUNGE
            p, y = self._aim_wrist_at(0, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.28)
            self._prep_timer = 0
            return {"footwork": fw, "arm": _ARM_EXTEND, "line": 0, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 5. ACTIVE ARM-FIRST LUNGE PREPARATION
        # ------------------------------------------------------------------
        if self._prep_timer > 0:
            self._prep_timer -= 1
            p, y = self._aim_wrist_at(self._attack_line, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.24)
            if self._prep_timer == 0 and my_cd <= 0.01 and my_com < 0.54 and dist <= 2.45:
                self._lunge_hold_ticks = 0
                self._desired_lunge_ticks = 14 if dist > 2.00 else 9
                use_fleche = (urgent and dist > 2.10) or (dist > 2.28 and opp_arm < 0.50 and not ahead)
                fw = _FW_FLECHE if use_fleche else _FW_LUNGE
                return {"footwork": fw, "arm": _ARM_EXTEND, "line": self._attack_line, "wrist_pitch": p, "wrist_yaw": y}
            return {"footwork": _FW_IDLE, "arm": _ARM_EXTEND, "line": self._attack_line, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 6A. MODE A: DEEP SIXTE-OPPOSITION LUNGE vs NON-LUNGING SNIPER (AlphaBot!)
        # ------------------------------------------------------------------
        # If opponent has NOT lunged (`_opp_lunge_count == 0`) and plays a point-in-line
        # / snap-sniper game (`opp_arm > 0.48` or `_opp_sniper_ticks >= 12`), protect our
        # arm in Neutral Sixte (1) while closing to 2.42 m, then launch a deep Sixte (1)
        # opposition lunge that ducks under their flat blade and sweeps their Quarte offline!
        is_non_lunging_sniper = (
            self._opp_lunge_count == 0
            and (opp_arm > 0.48 or self._opp_sniper_ticks >= 12)
            and not (opp_arm <= 0.46 and closing_vel < -0.30)
        )
        if is_non_lunging_sniper:
            p, y = self._smooth_wrist(-0.11, -0.28, 0.26)
            if dist > 2.42:
                # Close with arm protected in Neutral Sixte (denying their 2.30 m forearm snipe!)
                fw = _FW_ADVANCE if ((self._exchange_tick + self._tempo_seed) % 10 < 6 or dist > 2.75) else _FW_IDLE
                return {"footwork": fw, "arm": _ARM_NEUTRAL, "line": 1, "wrist_pitch": p, "wrist_yaw": y}
            if my_cd <= 0.01 and my_com < 0.54 and 1.85 <= dist <= 2.42:
                # Deep Sixte-Opposition Lunge! Sweeps across Quarte + ducks under flat blade!
                self._attack_line = 1
                self._lunge_hold_ticks = 0
                self._desired_lunge_ticks = 17
                return {"footwork": _FW_LUNGE, "arm": _ARM_EXTEND, "line": 1, "wrist_pitch": p, "wrist_yaw": y}
            # Cooldown / reset spacing cleanly without exposing forearm
            fw = _FW_RETREAT if (not near_back_wall and not moving_forward and dist < 2.25) else _FW_IDLE
            return {"footwork": fw, "arm": _ARM_NEUTRAL, "line": 1, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 6B. MODE B: REACH-PARITY FOREARM SNIPER vs LUNGERS / FLICKERS
        # ------------------------------------------------------------------
        snipe_lo = 2.06 + (0.06 if ahead else (-0.06 if urgent else 0.0))
        snipe_hi = 2.42 + (0.04 if ahead else (-0.06 if urgent else 0.0))
        opp_arm_exposed = opp_arm > 0.46

        if opp_arm_exposed:
            p, y = self._aim_rel(0, forearm_x, forearm_y, forearm_z)
            if opp_tip_y > 0.25:
                p, y = self._aim_wrist_at(0, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
            p, y = self._smooth_wrist(p, y, 0.24)

            if dist > snipe_hi:
                fw = _FW_ADVANCE if ((self._exchange_tick + self._tempo_seed) % 12 < 5 or dist > 2.85) else _FW_IDLE
                arm = _ARM_EXTEND if dist < 2.88 else _ARM_NEUTRAL
                self._snipe_phase = 0
            elif dist < snipe_lo:
                if moving_forward and my_cd <= 0.01 and my_com < 0.52:
                    self._attack_line = 0
                    self._lunge_hold_ticks = 0
                    self._desired_lunge_ticks = 10
                    p, y = self._aim_wrist_at(0, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
                    p, y = self._smooth_wrist(p, y, 0.26)
                    return {"footwork": _FW_LUNGE, "arm": _ARM_EXTEND, "line": 0, "wrist_pitch": p, "wrist_yaw": y}
                fw = _FW_RETREAT if (not near_back_wall and not moving_forward) else _FW_IDLE
                arm = _ARM_EXTEND
                self._snipe_phase = 0
            else:
                self._snipe_phase += 1
                if self._snipe_phase >= self._snipe_period:
                    self._snipe_phase = 0
                    self._snipe_period = 14 + int(self._next_rand() * 6)

                if self._snipe_phase < 5:
                    fw = _FW_ADVANCE if dist > 2.18 else _FW_IDLE
                    arm = _ARM_EXTEND
                elif self._snipe_phase < 10:
                    fw = _FW_IDLE
                    arm = _ARM_EXTEND
                    if (
                        self._snipe_phase == 7
                        and dist < 2.22
                        and closing_vel > -0.20
                        and my_cd <= 0.01
                        and my_com < 0.48
                        and ((self._exchange_tick + self._tempo_seed) % 3 == 0 or urgent)
                    ):
                        self._attack_line = 0
                        self._lunge_hold_ticks = 0
                        self._desired_lunge_ticks = 11
                        p, y = self._aim_wrist_at(0, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
                        p, y = self._smooth_wrist(p, y, 0.26)
                        return {"footwork": _FW_LUNGE, "arm": _ARM_EXTEND, "line": 0, "wrist_pitch": p, "wrist_yaw": y}
                else:
                    fw = _FW_RETREAT if (not near_back_wall and not moving_forward and dist < 2.34) else _FW_IDLE
                    arm = _ARM_EXTEND if opp_arm > 0.70 else _ARM_NEUTRAL

            return {"footwork": fw, "arm": arm, "line": 0, "wrist_pitch": p, "wrist_yaw": y}

        # ------------------------------------------------------------------
        # 7. ABSENCE-OF-BLADE / PASSIVE / TURTLE OPPONENT (opp_arm <= 0.46)
        # ------------------------------------------------------------------
        t = self._exchange_tick + self._tempo_seed
        opp_pos = my_pos + dist
        opp_pinned = opp_pos >= 4.7
        opp_retreating = closing_vel < -0.30
        p, y = self._aim_wrist_at(0, my_arm, my_fw, opp_torso_x, opp_target_y, 0.0)
        p, y = self._smooth_wrist(p, y, 0.18)

        if opp_retreating and not opp_pinned:
            fw = _FW_ADVANCE if dist > 1.85 else _FW_IDLE
            arm = _ARM_NEUTRAL
        elif dist > (2.15 if opp_pinned else 2.08):
            fw = _FW_ADVANCE if (t % 12 < 7 or dist > 2.60) else _FW_IDLE
            arm = _ARM_NEUTRAL
        elif dist < 1.55 and not near_back_wall and not moving_forward:
            fw = _FW_RETREAT
            arm = _ARM_EXTEND
        else:
            if my_cd <= 0.01 and my_com < 0.50 and (t % 15 < 4 or opp_pinned or urgent):
                self._attack_line = 0
                self._prep_timer = 2 if opp_pinned else 3
                return {"footwork": _FW_IDLE, "arm": _ARM_EXTEND, "line": 0, "wrist_pitch": p, "wrist_yaw": y}
            fw = _FW_ADVANCE if (t % 18 < 4 and dist > 1.85) else _FW_IDLE
            arm = _ARM_NEUTRAL

        return {"footwork": fw, "arm": arm, "line": 0, "wrist_pitch": p, "wrist_yaw": y}
