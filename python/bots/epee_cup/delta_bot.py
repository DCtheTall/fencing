"""DeltaBot — Olympic Épée Tactical Heuristic Bot by Coach Delta.

Design philosophy (Mid-Pool v7):
- Exact 3D skeleton & blade geometry aiming (line-compensated yaw & lunge-elevation pitch).
- Hand-Before-Foot Lunge protocol: pre-extends sword arm (arm >= 0.78) before driving
  the legs so our tip arrives at full reach ahead of any standing counter-point.
- 3D Wrist/Forearm Stop-Hit Sniping: uses obs[30..36] to locate an opponent's extended
  guard/forearm at 2.16-2.42m and snipes it with a crisp retreating extension.
- Anti-Flèche Stop-Hit: never retracts against a 4.6 m/s Flèche; plants an immediate
  on-target retreating stop-hit into the charging fencer.
- Reversal-window tracking (`_ticks_since_advance`) so we never retract our arm into a
  direction-change Planting freeze, plus Pull-and-Punish on `ST_RECOVERING` (zero
  double-touch risk), low-line Septime/Octave mixups under high guards, and CoM-safe
  wrist slew-rate limiting.
"""

from __future__ import annotations

import numpy as np

from bots.base import BaseFencerBot

# Footwork codes
FW_IDLE = 0
FW_ADVANCE = 1
FW_RETREAT = 2
FW_LUNGE = 3
FW_RECOVER = 4
FW_FLECHE = 5

# Arm codes
ARM_NEUTRAL = 0
ARM_EXTEND = 1
ARM_RETRACT = 2

# Guard lines
LINE_QUARTE = 0   # High inside  (y=+0.02, z=-0.045)
LINE_SIXTE = 1    # High outside (y=+0.02, z=+0.265)
LINE_SEPTIME = 2  # Low inside   (y=-0.34, z=-0.055)
LINE_OCTAVE = 3   # Low outside  (y=-0.34, z=+0.285)

# Physics footwork state codes (obs[5] * 7.0, obs[10] * 7.0)
ST_EN_GARDE = 0
ST_STEP_REACH = 1
ST_STEP_CLOSE = 2
ST_PLANTING = 3
ST_LUNGE_DRIVE = 4
ST_LUNGE_HOLD = 5
ST_RECOVERING = 6
ST_FLECHE = 7

# Exact line-compensated yaw to aim dead-center at opponent forearm/torso (z~0) over 0.88m blade
_LINE_TORSO_YAW = (0.04, -0.35, 0.06, -0.38)
# Calibrated pitch: -0.16 in high lines aims straight into opponent's unguarded forearm (y~1.24m)
# & upper chest (eliminates getting forearm-sniped while aiming too high!)
_LINE_TORSO_PITCH = (-0.16, -0.14, 0.16, 0.16)


class DeltaBot(BaseFencerBot):
    """Tactical counter-time, wrist-sniping & hand-before-foot Olympic Épée bot."""

    name: str = "DeltaBot"

    def __init__(self) -> None:
        self._seed: int = 0
        self._side: int = 0
        self._weapon: str = "epee"
        self._init_state()

    def _init_state(self) -> None:
        self._tick: int = 0
        self._phrase_tick: int = 0
        self._rng: int = (self._seed * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF

        # Tactical mode state machine
        self._mode: str = "NEUTRAL"
        self._mode_timer: int = 0
        self._mode_line: int = LINE_QUARTE
        self._attack_cooldown: int = 0
        self._step_dir: int = 0
        self._step_hold: int = 0
        self._idle_wait: int = 0
        self._ticks_since_advance: int = 100

        # Smooth wrist command memory (keeps CoM instability below 0.55 deadzone)
        self._cur_pitch: float = -0.04
        self._cur_yaw: float = 0.06
        self._cur_line: int = LINE_QUARTE

        # Previous observation tracking
        self._prev_opp_tip: tuple[float, float, float] | None = None
        self._prev_phase: int = 0

        # Lightweight online opponent profiling (pure heuristic counters)
        self._fence_ticks: int = 0
        self._opp_lunge_ticks: int = 0
        self._opp_high_blade_ticks: int = 0
        self._opp_mirror_ticks: int = 0
        self._opp_ext_ticks: int = 0
        self._attack_variant: int = 0

    def reset(self, side: int = 0, weapon: str = "epee", seed: int | None = None) -> None:
        """Reset bot state deterministically. Accepts (side, weapon) or (seed)."""
        self._side = int(side)
        self._weapon = str(weapon)
        self._seed = int(seed) if seed is not None else int(side)
        self._init_state()

    def _next_rand(self) -> float:
        """Deterministic SplitMix64 uniform [0, 1)."""
        self._rng = (self._rng + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self._rng
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        z = z ^ (z >> 31)
        return (z & 0xFFFFFF) / float(0x1000000)

    def _reset_phrase(self) -> None:
        self._phrase_tick = 0
        self._mode = "NEUTRAL"
        self._mode_timer = 0
        self._attack_cooldown = 0
        self._step_dir = 0
        self._step_hold = 0
        self._idle_wait = 0
        self._ticks_since_advance = 100
        self._prev_opp_tip = None
        self._cur_line = LINE_QUARTE
        self._attack_variant += 1

    def _slew_wrist(self, target_pitch: float, target_yaw: float, fast: bool = False) -> tuple[float, float]:
        """Clamp and slew-rate limit wrist commands to avoid CoM swing penalties."""
        tp = max(-1.0, min(1.0, target_pitch))
        ty = max(-1.0, min(1.0, target_yaw))
        max_step = 0.36 if fast else 0.16
        dp = tp - self._cur_pitch
        if dp > max_step:
            dp = max_step
        elif dp < -max_step:
            dp = -max_step
        dy = ty - self._cur_yaw
        if dy > max_step:
            dy = max_step
        elif dy < -max_step:
            dy = -max_step
        self._cur_pitch = max(-1.0, min(1.0, self._cur_pitch + dp))
        self._cur_yaw = max(-1.0, min(1.0, self._cur_yaw + dy))
        return self._cur_pitch, self._cur_yaw

    @staticmethod
    def _aim_for_line(
        line: int,
        my_lunging: bool,
        opp_lunging: bool,
        pitch_offset: float = 0.0,
        yaw_offset: float = 0.0,
    ) -> tuple[float, float]:
        """Compute exact torso-centered wrist (pitch, yaw) for the given line and posture."""
        pitch = _LINE_TORSO_PITCH[line] + pitch_offset
        yaw = _LINE_TORSO_YAW[line] + yaw_offset
        if my_lunging and not opp_lunging:
            pitch += 0.14
        elif opp_lunging and not my_lunging:
            pitch -= 0.20
        return pitch, yaw

    @staticmethod
    def _pack(fw: int, arm: int, line: int, pitch: float, yaw: float) -> np.ndarray:
        return np.array(
            [
                float(fw),
                float(arm),
                float(line),
                float(max(-1.0, min(1.0, pitch))),
                float(max(-1.0, min(1.0, yaw))),
            ],
            dtype=np.float32,
        )

    def _emit(self, fw: int, arm: int, line: int, pitch: float, yaw: float) -> np.ndarray:
        if fw == FW_ADVANCE:
            self._ticks_since_advance = 0
        else:
            self._ticks_since_advance = min(1000, self._ticks_since_advance + 1)
        return self._pack(fw, arm, line, pitch, yaw)

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1

        # Unpack observation
        dist = float(obs[0]) * 7.0
        closing_vel = float(obs[1]) * 5.0
        my_x = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0

        my_com = float(obs[4])
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_cd = float(obs[11])
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent blade nodes relative to our guard (ego frame: +x fwd, +y up, +z right)
        opp_n1 = (float(obs[30]), float(obs[31]), float(obs[32]))
        opp_n2 = (float(obs[33]), float(obs[34]), float(obs[35]))
        opp_tip = (float(obs[39]), float(obs[40]), float(obs[41]))

        # Extrapolate opponent guard/wrist position relative to our guard
        opp_guard_y = 2.0 * opp_n1[1] - opp_n2[1]
        opp_guard_z = 2.0 * opp_n1[2] - opp_n2[2]

        if self._prev_opp_tip is not None:
            tip_vy = (opp_tip[1] - self._prev_opp_tip[1]) * 60.0
        else:
            tip_vy = 0.0
        self._prev_opp_tip = opp_tip

        clock_norm = float(obs[45])
        score_diff = float(obs[46]) * 15.0
        phase = int(round(float(obs[47]) * 4.0))

        # Track actual forward motion for Planting awareness
        if my_vx > 0.35 and my_fw in (ST_STEP_REACH, ST_STEP_CLOSE):
            self._ticks_since_advance = 0

        # Reset phrase state on TouchScored (2), HaltCorpsACorps (3), or MatchOver (4)
        if phase >= 2:
            if self._prev_phase < 2:
                self._reset_phrase()
            self._prev_phase = phase
            p, y = self._slew_wrist(*self._aim_for_line(LINE_QUARTE, False, False))
            return self._pack(FW_IDLE, ARM_NEUTRAL, LINE_QUARTE, p, y)

        self._prev_phase = phase
        self._phrase_tick += 1
        if self._attack_cooldown > 0:
            self._attack_cooldown -= 1
        if self._idle_wait > 0:
            self._idle_wait -= 1

        # Online opponent profiling
        self._fence_ticks += 1
        if opp_fw in (ST_LUNGE_DRIVE, ST_FLECHE):
            self._opp_lunge_ticks += 1
        if opp_tip[1] > 0.25 or abs(tip_vy) > 4.5:
            self._opp_high_blade_ticks += 1
        if opp_line == my_line:
            self._opp_mirror_ticks += 1
        if opp_arm > 0.70:
            self._opp_ext_ticks += 1

        opp_is_aggressive = (
            self._fence_ticks > 25 and (self._opp_lunge_ticks / self._fence_ticks) > 0.07
        )
        opp_is_flicker = (
            self._fence_ticks > 30 and (self._opp_high_blade_ticks / self._fence_ticks) > 0.18
        )
        opp_is_mirror = (
            self._fence_ticks > 30 and (self._opp_mirror_ticks / self._fence_ticks) > 0.55
        )
        opp_is_extender = (
            self._fence_ticks > 30 and (self._opp_ext_ticks / self._fence_ticks) > 0.35
        )

        my_lunging = my_fw in (ST_LUNGE_DRIVE, ST_LUNGE_HOLD)
        opp_lunging = opp_fw in (ST_LUNGE_DRIVE, ST_LUNGE_HOLD)
        opp_fleching = opp_fw == ST_FLECHE
        opp_attacking = (
            opp_fw in (ST_LUNGE_DRIVE, ST_FLECHE)
            or (closing_vel > 2.4 and opp_arm > 0.68 and dist < 2.25)
        )
        opp_x = my_x + dist
        am_cornered = my_x < -5.3
        opp_cornered = opp_x > 5.3

        leading = score_diff > 0.5
        trailing = score_diff < -0.5 or (clock_norm < 0.22 and score_diff <= 0.5)

        # ------------------------------------------------------------------
        # PRIORITY 1: Instant Recovery from LungeHold
        # ------------------------------------------------------------------
        if my_fw == ST_LUNGE_HOLD:
            self._mode = "NEUTRAL"
            self._mode_timer = 0
            p, y = self._aim_for_line(self._cur_line, True, opp_lunging)
            p, y = self._slew_wrist(p, y)
            return self._emit(FW_RECOVER, ARM_EXTEND, self._cur_line, p, y)

        if my_fw == ST_RECOVERING:
            p, y = self._aim_for_line(LINE_QUARTE, False, opp_lunging)
            p, y = self._slew_wrist(p, y)
            return self._emit(FW_IDLE, ARM_EXTEND if dist < 2.20 else ARM_NEUTRAL, LINE_QUARTE, p, y)

        # ------------------------------------------------------------------
        # PRIORITY 2: Execute Committed Modes (Pre-Lunge / Lunge / Fleche / Snipe / Bait)
        # ------------------------------------------------------------------
        if self._mode == "PRE_LUNGE":
            # Hand-Before-Foot protocol: extend arm to >= 0.78 BEFORE driving legs!
            # Prevents impaling our chest onto a standing opponent's arm=0.42 tip!
            self._mode_timer += 1
            if opp_attacking and dist < 2.15:
                # Abort into defense if opponent attacked during our prep
                self._mode = "NEUTRAL"
                self._mode_timer = 0
            elif my_arm >= 0.76 or self._mode_timer >= 4:
                self._mode = "LUNGE"
                self._mode_timer = 0
                p, y = self._aim_for_line(self._mode_line, False, opp_lunging)
                p, y = self._slew_wrist(p, y, fast=True)
                return self._emit(FW_LUNGE, ARM_EXTEND, self._mode_line, p, y)
            else:
                p, y = self._aim_for_line(self._mode_line, False, opp_lunging)
                p, y = self._slew_wrist(p, y, fast=True)
                return self._emit(FW_IDLE, ARM_EXTEND, self._mode_line, p, y)

        elif self._mode == "LUNGE":
            self._mode_timer += 1
            if (my_fw == ST_LUNGE_DRIVE or self._mode_timer <= 3) and self._mode_timer <= 20 and dist > 0.95:
                p, y = self._aim_for_line(self._mode_line, my_lunging, opp_lunging)
                p, y = self._slew_wrist(p, y, fast=True)
                return self._emit(FW_LUNGE, ARM_EXTEND, self._mode_line, p, y)
            else:
                self._mode = "NEUTRAL"
                self._mode_timer = 0
                self._attack_cooldown = 10

        elif self._mode == "FLECHE":
            self._mode_timer += 1
            if (my_fw == ST_FLECHE or self._mode_timer <= 3) and dist > 0.85:
                p_off = 0.24 if self._mode_line in (LINE_SEPTIME, LINE_OCTAVE) else 0.04
                p, y = self._aim_for_line(self._mode_line, False, opp_lunging, pitch_offset=p_off)
                p, y = self._slew_wrist(p, y, fast=True)
                return self._emit(FW_FLECHE, ARM_EXTEND, self._mode_line, p, y)
            else:
                self._mode = "NEUTRAL"
                self._mode_timer = 0
                self._attack_cooldown = 16

        elif self._mode == "WRIST_SNIPE":
            # Crisp forearm snipe at opponent's extended arm!
            # Angle slightly left (-0.08) onto opponent's sword forearm while pulling distance!
            self._mode_timer += 1
            if self._mode_timer <= 7 and 2.02 <= dist <= 2.46 and opp_arm > 0.60:
                snipe_pitch = max(-0.22, min(-0.08, opp_guard_y * 0.40 - 0.14))
                snipe_yaw = max(-0.18, min(0.06, opp_guard_z * 0.35 - 0.08))
                p, y = self._slew_wrist(snipe_pitch, snipe_yaw, fast=True)
                can_ret = (not am_cornered) and dist < 2.34 and self._ticks_since_advance >= 15
                fw = FW_RETREAT if can_ret else FW_IDLE
                return self._emit(fw, ARM_EXTEND, LINE_QUARTE, p, y)
            else:
                self._mode = "NEUTRAL"
                self._mode_timer = 0
                self._attack_cooldown = 8

        elif self._mode == "BAIT_PULL":
            self._mode_timer += 1
            if opp_attacking:
                self._mode = "NEUTRAL"
                self._mode_timer = 0
            elif self._mode_timer <= 9:
                p, y = self._aim_for_line(LINE_QUARTE, False, opp_lunging)
                p, y = self._slew_wrist(p, y, fast=True)
                fw = FW_RETREAT if (self._mode_timer >= 3 and not am_cornered) else FW_IDLE
                return self._emit(fw, ARM_EXTEND, LINE_QUARTE, p, y)
            else:
                self._mode = "NEUTRAL"
                self._mode_timer = 0

        # ------------------------------------------------------------------
        # PRIORITY 3: Punish Opponent Flick Wind-up or Recovery/Vulnerability
        # ------------------------------------------------------------------
        if (
            opp_tip[1] > 0.26
            and 1.35 < dist < 2.12
            and my_cd <= 0.0
            and my_com < 0.65
            and self._attack_cooldown == 0
        ):
            self._mode = "PRE_LUNGE" if my_arm < 0.72 else "LUNGE"
            self._mode_timer = 0
            self._mode_line = LINE_QUARTE
            p, y = self._aim_for_line(LINE_QUARTE, False, opp_lunging)
            p, y = self._slew_wrist(p, y, fast=True)
            fw = FW_LUNGE if self._mode == "LUNGE" else FW_IDLE
            return self._emit(fw, ARM_EXTEND, LINE_QUARTE, p, y)

        # Recovery punish: opponent in Recovering (moving backward -> CANNOT score!) or cooldown
        opp_recovering = opp_fw == ST_RECOVERING or opp_cd > 0.14
        opp_lunge_hold_safe = opp_fw == ST_LUNGE_HOLD and dist < 2.08 and opp_arm < 0.85
        if (opp_recovering or opp_lunge_hold_safe) and my_cd <= 0.0 and self._attack_cooldown == 0:
            punish_line = LINE_SIXTE if opp_line == LINE_QUARTE else LINE_QUARTE
            if 1.15 < dist < 2.22:
                self._mode = "PRE_LUNGE" if my_arm < 0.70 else "LUNGE"
                self._mode_timer = 0
                self._mode_line = punish_line
                p, y = self._aim_for_line(punish_line, False, opp_lunging)
                p, y = self._slew_wrist(p, y, fast=True)
                fw = FW_LUNGE if self._mode == "LUNGE" else FW_IDLE
                return self._emit(fw, ARM_EXTEND, punish_line, p, y)
            elif 2.22 <= dist < 2.70:
                if dist >= 2.34:
                    self._mode = "FLECHE"
                    self._mode_timer = 0
                    self._mode_line = LINE_QUARTE
                    p, y = self._aim_for_line(LINE_QUARTE, False, opp_lunging)
                    p, y = self._slew_wrist(p, y, fast=True)
                    return self._emit(FW_FLECHE, ARM_EXTEND, LINE_QUARTE, p, y)
                else:
                    p, y = self._aim_for_line(punish_line, False, opp_lunging)
                    p, y = self._slew_wrist(p, y, fast=True)
                    return self._emit(FW_ADVANCE, ARM_EXTEND, punish_line, p, y)

        if opp_fw == ST_LUNGE_HOLD and dist < 2.25:
            fw = FW_RETREAT if (dist < 1.92 and not am_cornered) else FW_IDLE
            arm = ARM_EXTEND if dist < 1.85 else ARM_NEUTRAL
            p, y = self._aim_for_line(LINE_QUARTE, False, True)
            p, y = self._slew_wrist(p, y, fast=True)
            return self._emit(fw, arm, LINE_QUARTE, p, y)

        # ------------------------------------------------------------------
        # PRIORITY 4: Defense vs Opponent Flèche / Lunge / Rush
        # ------------------------------------------------------------------
        if opp_fleching and dist < 2.75:
            # NEVER retract against a 4.6 m/s Flèche! Plant an immediate retreating stop-hit
            # dead-center into their charging chest!
            self._step_hold = 0
            p, y = self._aim_for_line(LINE_QUARTE, False, False, pitch_offset=-0.04)
            p, y = self._slew_wrist(p, y, fast=True)
            fw = FW_RETREAT if not am_cornered else FW_IDLE
            return self._emit(fw, ARM_EXTEND, LINE_QUARTE, p, y)

        if opp_attacking and dist < 2.45:
            self._step_hold = 0
            # Only retract hand when we have ZERO Planting delay (`_ticks_since_advance >= 15`)
            # and are outside torso range (> 1.84m)
            can_evade = (
                my_fw in (ST_EN_GARDE, ST_STEP_REACH)
                and self._ticks_since_advance >= 15
                and dist > 1.84
                and not am_cornered
            )
            if can_evade:
                p, y = self._aim_for_line(LINE_QUARTE, False, True)
                p, y = self._slew_wrist(p, y, fast=True)
                return self._emit(FW_RETREAT, ARM_RETRACT, LINE_QUARTE, p, y)
            else:
                # Caught in Planting or close range: NEVER retract — fire on-target stop-hit!
                p, y = self._aim_for_line(LINE_QUARTE, False, True)
                p, y = self._slew_wrist(p, y, fast=True)
                fw = FW_RETREAT if not am_cornered else FW_IDLE
                return self._emit(fw, ARM_EXTEND, LINE_QUARTE, p, y)

        # ------------------------------------------------------------------
        # PRIORITY 5: Wrist-Snipe Counter & Proactive Hand-Before-Foot Attacks
        # ------------------------------------------------------------------
        can_attack = (
            my_cd <= 0.0
            and self._attack_cooldown == 0
            and my_com < 0.58
            and self._phrase_tick > 14
        )

        # 0. WRIST/FOREARM SNIPE (Anti-AlphaBot weapon!):
        # Match & counter-snipe the instant opponent extends at 2.12-2.46m (no 3-tick deficit!)
        if (
            can_attack
            and 2.12 <= dist <= 2.46
            and opp_arm > 0.52
            and closing_vel > 0.3
            and my_arm < 0.72
        ):
            self._mode = "WRIST_SNIPE"
            self._mode_timer = 0
            snipe_pitch = max(-0.22, min(-0.08, opp_guard_y * 0.40 - 0.14))
            snipe_yaw = max(-0.18, min(0.06, opp_guard_z * 0.35 - 0.08))
            p, y = self._slew_wrist(snipe_pitch, snipe_yaw, fast=True)
            can_ret = (not am_cornered) and dist < 2.34 and self._ticks_since_advance >= 15
            fw = FW_RETREAT if can_ret else FW_IDLE
            return self._emit(fw, ARM_EXTEND, LINE_QUARTE, p, y)

        lunge_min = 1.35
        lunge_max = 2.08 if trailing else (1.98 if leading else 2.04)

        if can_attack:
            # 1. Direct Hand-Before-Foot punish if opponent's arm is retracted/unprepared in lunge range
            # If opponent holds Quarte (0), attack from Sixte (1) / Octave (3) so our arm stays 30cm outside their tip!
            if lunge_min <= dist <= lunge_max and opp_arm < 0.55:
                atk_line = (
                    (LINE_SIXTE if self._attack_variant % 2 == 0 else LINE_OCTAVE)
                    if opp_line == LINE_QUARTE
                    else LINE_QUARTE
                )
                self._attack_variant += 1
                self._mode = "PRE_LUNGE" if my_arm < 0.76 else "LUNGE"
                self._mode_timer = 0
                self._mode_line = atk_line
                p, y = self._aim_for_line(atk_line, False, opp_lunging)
                p, y = self._slew_wrist(p, y, fast=True)
                fw = FW_LUNGE if self._mode == "LUNGE" else FW_IDLE
                return self._emit(fw, ARM_EXTEND, atk_line, p, y)

            # 2. Against extended-arm counter-attackers at 1.90-2.16m: use BAIT_PULL first!
            if (
                1.90 <= dist <= 2.16
                and opp_arm > 0.62
                and not am_cornered
                and not opp_is_aggressive
                and (self._phrase_tick % 32 == 0)
            ):
                self._mode = "BAIT_PULL"
                self._mode_timer = 0
                p, y = self._aim_for_line(LINE_QUARTE, False, opp_lunging)
                p, y = self._slew_wrist(p, y, fast=True)
                return self._emit(FW_IDLE, ARM_EXTEND, LINE_QUARTE, p, y)

            # 3. Broken-time Hand-Before-Foot attack in striking zone
            attack_period = 24 if trailing else (44 if leading else 30)
            if (
                lunge_min <= dist <= lunge_max
                and (not opp_is_aggressive or (trailing and self._phrase_tick > 65))
                and (self._phrase_tick % attack_period == 0)
            ):
                # Attack off opponent's guard line (Sixte/Octave vs Quarte; Quarte/Septime vs Sixte)
                if opp_line == LINE_QUARTE:
                    atk_line = LINE_OCTAVE if (self._attack_variant % 2 == 0) else LINE_SIXTE
                else:
                    atk_line = LINE_SEPTIME if (opp_is_mirror and self._attack_variant % 2 == 0) else LINE_QUARTE
                self._attack_variant += 1
                self._mode = "PRE_LUNGE" if my_arm < 0.76 else "LUNGE"
                self._mode_timer = 0
                self._mode_line = atk_line
                p, y = self._aim_for_line(atk_line, False, opp_lunging)
                p, y = self._slew_wrist(p, y, fast=True)
                fw = FW_LUNGE if self._mode == "LUNGE" else FW_IDLE
                return self._emit(fw, ARM_EXTEND, atk_line, p, y)

            # 4. Long-range Surprise Flèche ONLY from >= 2.34m (so initial blade whip settles!)
            # Uses low-line Octave under high Quarte guards!
            fleche_period = 44 if (trailing or opp_is_extender) else 76
            if (
                2.34 <= dist <= 2.75
                and closing_vel < 0.6
                and (opp_arm < 0.62 or opp_cornered or opp_is_extender)
                and (self._phrase_tick % fleche_period == 0)
            ):
                fl_line = LINE_OCTAVE if opp_line in (LINE_QUARTE, LINE_SIXTE) else LINE_QUARTE
                self._mode = "FLECHE"
                self._mode_timer = 0
                self._mode_line = fl_line
                p_off = 0.24 if fl_line == LINE_OCTAVE else 0.04
                p, y = self._aim_for_line(fl_line, False, opp_lunging, pitch_offset=p_off)
                p, y = self._slew_wrist(p, y, fast=True)
                return self._emit(FW_FLECHE, ARM_EXTEND, fl_line, p, y)

        # ------------------------------------------------------------------
        # PRIORITY 6: Early-Brake Accordion Distance Control
        # ------------------------------------------------------------------
        opp_passive_phrase = self._phrase_tick > 46 and not opp_is_aggressive
        if opp_is_aggressive:
            desired_dist = 2.24
        elif opp_is_extender and not trailing:
            # Stay right in the 2.26m wrist-sniping sweet spot vs AlphaBot-style extenders!
            desired_dist = 2.26
        elif trailing or opp_passive_phrase:
            desired_dist = 1.96
        elif leading:
            desired_dist = 2.22
        else:
            desired_dist = 2.20

        if opp_is_flicker:
            desired_dist = 1.98

        # Too close: escape cleanly
        if dist < 1.42:
            fw = FW_RETREAT if not am_cornered else FW_IDLE
            p, y = self._aim_for_line(LINE_QUARTE, False, opp_lunging)
            p, y = self._slew_wrist(p, y)
            return self._emit(fw, ARM_EXTEND, LINE_QUARTE, p, y)

        # Early-brake stepping: NEVER advance while dist < desired_dist + 0.26!
        if self._step_hold > 0:
            if self._step_dir == FW_ADVANCE and dist < desired_dist + 0.26:
                self._step_hold = 0
                self._idle_wait = 12
                fw = FW_IDLE
            else:
                self._step_hold -= 1
                fw = self._step_dir
        elif self._idle_wait > 0:
            fw = FW_IDLE
        else:
            if dist > desired_dist + 0.30:
                self._step_dir = FW_ADVANCE
                self._step_hold = 6 if dist > desired_dist + 0.75 else 3
                self._idle_wait = 10
                fw = FW_ADVANCE
            elif dist < desired_dist - 0.16 and not am_cornered:
                self._step_dir = FW_RETREAT
                self._step_hold = 5
                fw = FW_RETREAT
            else:
                cycle = self._phrase_tick % 48
                if cycle < 3 and dist > desired_dist + 0.04 and not opp_is_aggressive:
                    self._step_dir = FW_ADVANCE
                    self._step_hold = 2
                    self._idle_wait = 10
                    fw = FW_ADVANCE
                elif 22 <= cycle < 26 and not am_cornered and dist < desired_dist + 0.10:
                    self._step_dir = FW_RETREAT
                    self._step_hold = 3
                    fw = FW_RETREAT
                else:
                    fw = FW_IDLE

        # Arm management:
        # Match opponent extension inside 2.46m so extenders (AlphaBot) never get a free head start;
        # keep arm ready inside 2.02m to beat point-in-line traps!
        if dist < 2.02 or (dist < 2.46 and opp_arm > 0.55):
            arm = ARM_EXTEND
        else:
            arm = ARM_NEUTRAL

        guard_line = LINE_QUARTE
        self._cur_line = guard_line

        p, y = self._aim_for_line(guard_line, False, opp_lunging)
        p, y = self._slew_wrist(p, y)
        return self._emit(fw, arm, guard_line, p, y)
