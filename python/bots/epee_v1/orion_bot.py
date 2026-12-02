"""OrionBot — Coach Orion's Pure-Heuristic Olympic Épée Bot (`epee_v1`, 10-segment v1 physics).

Design Philosophy (Coach Orion — Synthesis of 3 Tactical Seeds):
1. French-Grip Counter-Time & Broken-Tempo Half-Lunge Ambush (Seed 2):
   - Absence-of-blade arm protection (`ARM_NEUTRAL` outside `2.16 m` vs neutral opponents)
     paired with exact `REVERSAL_MEMORY_SECS = 0.22 s` (`15`-tick) zero-planting footwork
     (`0` Planting freezes) and early-braked micro-advances (`can_ret` always ready).
   - Launches crisp 2-tick Hand-Before-Foot variable-depth Half-Lunges (`7` ticks, `0.55x`
     recovery) against neutral marchers (`opp_arm <= 0.46`, `-0.15 <= opp_vx <= 0.85`),
     while letting bull-rush chargers impale on retreating flat stop-hits.
   - Reconstructs opponent bell guard `(gx, gy, gz)` from `obs[30..36]` with blade-bend
     noise clamping to snipe the exposed forearm (`gx + 0.15 m`) with flat horizontal reach
     (`cos(pitch) >= 0.98`, `ry >= -0.18 m`).
2. v1 Exact-Jacobian Smooth-Bind Prise-de-Fer & Rear-Boundary Herding (Seed 1):
   - Exploits v1's smooth zero-bounce blade-on-blade contact (`brace = 1 / (1 + 2.5*arm_drive)`
     and linear `arm_push`) via 2-stage cross-line binds (`Sixte -> Quarte` & `Quarte -> Sixte`)
     with closed-loop tip-displacement verification (`|opp_n4_z| > 0.21` or `|opp_tip_vz| > 1.2`)
     before releasing opposition Lunges/Flèches.
   - Enforces a hard **Rear-Boundary Safety Shield** (`my_pos > -6.15 m` before any retreat so
     we never concede a `-7.0 m` boundary touch) and actively **Herds** opponents pinned near
     `opp_pos > 5.30–6.05 m` off their rear line or into panic lunges.
3. Multi-Line Counter-Opposition & Outcome-Driven Adaptation (Seed 3):
   - Matches `Sixte (1)` counter-opposition against incoming `Sixte (1)` lunges, uses lateral
     opposition down to `1.62 m` when punishing extended `Recovering` guards, retracts
     (`ARM_RETRACT`) inside `1.46 m` for infighting chest touches, and switches gears online
     against engagement-zone `Sixte`-dominant fencers, low-line turtles, `3+` double-touch
     deadlocks (`4-4`/`14-14`/Priority), or `>= 3` consecutive single-light losses.

Pure Python heuristic ONLY (zero ML/RL/trained weights). Bit-for-bit deterministic given `reset()`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade,obs}.rs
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
_LINE_QUARTE = 0   # High inside  (y=+0.02, z=-0.15, low_bias=+0.04)
_LINE_SIXTE = 1    # High outside (y=+0.02, z=+0.16, low_bias=+0.04)
_LINE_SEPTIME = 2  # Low inside   (y=-0.34, z=-0.16, low_bias=-0.14)
_LINE_OCTAVE = 3   # Low outside  (y=-0.34, z=+0.18, low_bias=-0.14)

# Observed FootworkState codes (fencer.rs)
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7

# (line_y, line_lat, low_line_pitch_bias)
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


def _smoothstep(t: float) -> float:
    t = _clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class OrionBot(BaseFencerBot):
    """Coach Orion's pure-heuristic Olympic Épée fencer for v1 physics."""

    name: str = "OrionBot"

    def __init__(self) -> None:
        self._side: int = 0
        self._weapon: str = "epee"
        self._rng: int = 0x0A10_2026_F1E1_0001
        self._init_state()

    def _init_state(self) -> None:
        self._tick: int = 0
        self._exchange_tick: int = 0
        self._last_phase: int = 0
        self._last_score_diff: int = 0
        self._consec_doubles: int = 0
        self._consec_single_losses: int = 0
        self._recovery_punished: int = 0
        self._lunge_punished: int = 0

        # Wrist smoothing (keeps CoM swing_instability == 0 on 10-segment blade)
        self._cmd_pitch: float = 0.0
        self._cmd_yaw: float = 0.0

        # Zero-planting reversal memory (REVERSAL_MEMORY_SECS = 0.22s -> 15 ticks)
        self._adv_mem: int = 0
        self._ret_mem: int = 0

        # Active attack / lunge state
        self._lunge_ticks: int = 0
        self._target_lunge_ticks: int = 15
        self._attack_line: int = _LINE_SIXTE
        self._attack_zone: str = "chest"
        self._was_recovering_ticks: int = 0
        self._was_lunging_ticks: int = 0

        # Smooth-Bind Prise de Fer state machine
        self._bind_stage: int = 0
        self._bind_timer: int = 0
        self._bind_prep_line: int = _LINE_QUARTE
        self._bind_finish_line: int = _LINE_SIXTE
        self._bind_use_fleche: bool = False
        self._bind_cd: int = 0

        # Hand-Before-Foot pre-lunge trigger
        self._pre_lunge_ticks: int = 0
        self._pre_lunge_line: int = _LINE_SIXTE
        self._pre_lunge_depth: int = 15
        self._pre_lunge_zone: str = "chest"
        self._pre_lunge_fleche: bool = False

        # Broken-tempo phrase rhythm
        self._phrase_idx: int = 0
        self._step_period: int = 24
        self._step_offset: int = 0

        # Opponent telemetry & online adaptation
        self._prev_opp_tip_z: float = 0.0
        self._opp_lunge_ema: float = 0.0
        self._opp_ext_ema: float = 0.3
        self._opp_ret_ema: float = 0.0
        self._opp_sixte_ema: float = 0.0
        self._opp_low_ema: float = 0.0
        self._opp_lunge_ticks: int = 0
        self._active_ticks: int = 0
        self._adapt_gear: int = 0

    def reset(
        self,
        side: int = 0,
        weapon: str = "epee",
        *,
        seed: int | None = None,
    ) -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        s = int(seed if seed is not None else side)
        h = (0x0A10_2026_F1E1_0001 ^ (s * 0x9E37_79B9_7F4A_7C15)) & 0xFFFF_FFFF_FFFF_FFFF
        self._rng = h if h != 0 else 0x0A10_2026_F1E1_0001
        self._init_state()
        self._next_phrase()

    def _next_rand(self) -> float:
        x = (self._rng + 0x9E37_79B9_7F4A_7C15) & 0xFFFF_FFFF_FFFF_FFFF
        self._rng = x
        z = ((x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF_FFFF
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & 0xFFFF_FFFF_FFFF_FFFF
        z = z ^ (z >> 31)
        return (z >> 11) * (1.0 / (1 << 53))

    def _next_phrase(self) -> None:
        self._phrase_idx += 1
        self._exchange_tick = 0
        self._adv_mem = 0
        self._ret_mem = 0
        self._lunge_ticks = 0
        self._bind_stage = 0
        self._bind_timer = 0
        self._bind_cd = 0
        self._pre_lunge_ticks = 0
        self._opp_lunge_ticks = 0
        r = self._next_rand()
        self._step_period = 19 + int(r * 11.0)
        self._step_offset = int(self._next_rand() * self._step_period)

    def _estimate_my_guard(
        self, my_fw: int, my_arm: float, line: int
    ) -> tuple[float, float, float]:
        if my_fw == _ST_LUNGE_DRIVE:
            p = _clamp(self._lunge_ticks / 16.8, 0.0, 1.0)
            depth = 1.0 - (1.0 - p) ** 3
            ds = _smoothstep(depth)
            hip_y = 0.84 - 0.38 * ds
            lean = 0.08 + 0.28 * ds
            shoulder_x = 0.50 * math.sin(lean) + 0.17
        elif my_fw == _ST_LUNGE_HOLD:
            hip_y = 0.50
            shoulder_x = 0.34
        elif my_fw == _ST_FLECHE:
            hip_y = 0.78
            shoulder_x = 0.35
        else:
            hip_y = 0.84
            shoulder_x = 0.21

        ly, llat, _ = _LINE_OFFSETS[line]
        wrist_x = shoulder_x + 0.06 + 0.525 * my_arm
        wrist_y = hip_y + 0.49 + ly
        wrist_z = 0.105 + llat
        return wrist_x, wrist_y, wrist_z

    def _aim_rel(
        self,
        line: int,
        rx: float,
        ry: float,
        rz: float,
        pitch_lo: float = -0.22,
        pitch_hi: float = 0.22,
        yaw_lim: float = 0.54,
    ) -> tuple[float, float]:
        _, _, low_bias = _LINE_OFFSETS[line]
        dx = max(rx, 0.28)
        horiz = math.hypot(dx, rz)
        desired_pitch = _clamp(math.atan2(ry, max(horiz, 0.22)), pitch_lo, pitch_hi)
        desired_yaw = _clamp(math.atan2(rz, dx), -yaw_lim, yaw_lim)
        cmd_p = (desired_pitch - low_bias) / _MAX_WRIST
        cmd_y = desired_yaw / _MAX_WRIST
        return _clamp(cmd_p, -0.95, 0.95), _clamp(cmd_y, -0.95, 0.95)

    def _aim_world(
        self,
        line: int,
        my_fw: int,
        my_arm: float,
        tx: float,
        ty: float,
        tz: float,
        pitch_lo: float = -0.22,
        pitch_hi: float = 0.22,
        yaw_lim: float = 0.54,
    ) -> tuple[float, float]:
        gx, gy, gz = self._estimate_my_guard(my_fw, my_arm, line)
        return self._aim_rel(line, tx - gx, ty - gy, tz - gz, pitch_lo, pitch_hi, yaw_lim)

    def _emit(
        self,
        fw: int,
        arm: int,
        line: int,
        pitch: float,
        yaw: float,
        max_step: float = 0.20,
    ) -> dict[str, float | int]:
        dp = _clamp(pitch - self._cmd_pitch, -max_step, max_step)
        dy = _clamp(yaw - self._cmd_yaw, -max_step, max_step)
        p = _clamp(self._cmd_pitch + dp, -0.95, 0.95)
        y = _clamp(self._cmd_yaw + dy, -0.95, 0.95)
        self._cmd_pitch = p
        self._cmd_yaw = y
        return {
            "footwork": int(fw),
            "arm": int(arm),
            "line": int(line),
            "wrist_pitch": float(p),
            "wrist_yaw": float(y),
        }

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1

        # Unpack 48-float ego observation
        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_vel = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * _PISTE_HALF_LEN
        my_vx = float(obs[3]) * 5.0
        opp_pos = my_pos + dist
        opp_vx_toward = closing_vel - my_vx

        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])

        opp_com = float(obs[9])
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent blade in ego frame relative to MY guard
        opp_n1_x, opp_n1_y, opp_n1_z = float(obs[30]), float(obs[31]), float(obs[32])
        opp_n2_x, opp_n2_y, opp_n2_z = float(obs[33]), float(obs[34]), float(obs[35])
        opp_n4_y, opp_n4_z = float(obs[40]), float(obs[41])

        # Reconstruct opponent bell guard relative to my guard (clamped for blade-bend noise)
        opp_g_x = _clamp(2.0 * opp_n1_x - opp_n2_x, 0.20, max(dist, 0.45))
        opp_g_y = _clamp(2.0 * opp_n1_y - opp_n2_y, -0.45, 0.35)
        opp_g_z = _clamp(2.0 * opp_n1_z - opp_n2_z, -0.45, 0.45)

        clock_norm = float(obs[45])
        score_diff = int(round(float(obs[46]) * 15.0))
        phase = int(round(float(obs[47]) * 4.0))

        # Phase transition & online outcome tracking
        if phase == 2 and self._last_phase in (0, 1):
            delta = score_diff - self._last_score_diff
            if delta == 0:
                self._consec_doubles += 1
                self._consec_single_losses = 0
            elif delta > 0:
                self._consec_doubles = 0
                self._consec_single_losses = 0
            else:
                self._consec_single_losses += 1
                self._consec_doubles = 0
                if self._was_recovering_ticks > 0:
                    self._recovery_punished += 1
                if self._was_lunging_ticks > 0:
                    self._lunge_punished += 1
            self._last_score_diff = score_diff
            if self._consec_single_losses >= 2 or self._consec_doubles >= 2:
                self._adapt_gear = (self._adapt_gear + 1) % 3
            self._next_phrase()
        elif phase == 3 and self._last_phase in (0, 1):
            self._next_phrase()
        self._last_phase = phase

        # Non-active phases: reset cleanly
        if phase >= 2:
            self._cmd_pitch = 0.0
            self._cmd_yaw = 0.0
            return {
                "footwork": _FW_IDLE,
                "arm": _ARM_NEUTRAL,
                "line": _LINE_QUARTE,
                "wrist_pitch": 0.0,
                "wrist_yaw": 0.0,
            }

        self._exchange_tick += 1
        self._active_ticks += 1
        if self._bind_cd > 0:
            self._bind_cd -= 1

        # Track recovery & lunge vulnerability windows for outcome attribution
        if my_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING):
            self._was_recovering_ticks = 12
        elif self._was_recovering_ticks > 0:
            self._was_recovering_ticks -= 1
        if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD, _ST_RECOVERING):
            self._was_lunging_ticks = 14
        elif self._was_lunging_ticks > 0:
            self._was_lunging_ticks -= 1

        # Exact zero-planting reversal memory tracking
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if my_vx > 0.08:
                self._adv_mem = 15
            elif my_vx < -0.08:
                self._ret_mem = 15
        else:
            if self._adv_mem > 0:
                self._adv_mem -= 1
            if self._ret_mem > 0:
                self._ret_mem -= 1

        # Track own & opponent lunge ticks
        self._lunge_ticks = self._lunge_ticks + 1 if my_fw == _ST_LUNGE_DRIVE else 0
        self._opp_lunge_ticks = self._opp_lunge_ticks + 1 if opp_fw == _ST_LUNGE_DRIVE else 0

        # Sliding-window opponent profiling
        a = 0.012
        self._opp_lunge_ema = (1.0 - a) * self._opp_lunge_ema + a * (
            1.0 if opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE) else 0.0
        )
        self._opp_ext_ema = (1.0 - a) * self._opp_ext_ema + a * (
            1.0 if opp_arm > 0.56 else 0.0
        )
        self._opp_ret_ema = (1.0 - a) * self._opp_ret_ema + a * (
            1.0 if opp_vx_toward < -0.35 else 0.0
        )
        if dist < 2.55 and opp_fw not in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD, _ST_FLECHE):
            a_line = 0.04
            self._opp_sixte_ema = (1.0 - a_line) * self._opp_sixte_ema + a_line * (
                1.0 if opp_line == _LINE_SIXTE else 0.0
            )
            self._opp_low_ema = (1.0 - a_line) * self._opp_low_ema + a_line * (
                1.0 if opp_line in (_LINE_SEPTIME, _LINE_OCTAVE) else 0.0
            )

        # Closed-loop blade displacement sensor
        opp_tip_vz = (opp_n4_z - self._prev_opp_tip_z) * 60.0
        self._prev_opp_tip_z = opp_n4_z
        tip_displaced = (
            abs(opp_n4_z) > 0.21
            or abs(opp_n4_y) > 0.24
            or opp_arm < 0.50
        )

        # Hard Rear-Boundary Safety Shield (v1: stepping past -7.0m immediately loses a touch!)
        hard_no_retreat = my_pos < -6.15
        opp_near_rear = opp_pos > 5.30
        opp_critical_rear = opp_pos > 6.05

        can_adv = self._ret_mem == 0
        can_ret = (self._adv_mem == 0) and (not hard_no_retreat)

        # Opponent torso height estimation
        if opp_fw == _ST_LUNGE_DRIVE:
            op = _clamp(self._opp_lunge_ticks / 16.8, 0.0, 1.0)
            od = 1.0 - (1.0 - op) ** 3
            opp_chest_y = 1.12 - 0.24 * _smoothstep(od)
        elif opp_fw == _ST_LUNGE_HOLD:
            opp_chest_y = 0.88
        elif opp_fw == _ST_RECOVERING:
            opp_chest_y = 1.02
        elif opp_fw == _ST_FLECHE:
            opp_chest_y = 1.06
        else:
            opp_chest_y = 1.12

        opp_chest_x = max(dist - 0.14, 0.35)
        opp_extended = opp_arm > 0.48
        opp_deep_ext = opp_arm > 0.72
        opp_flick_windup = (opp_n4_y - opp_g_y) > 0.30 and dist < 2.55

        # ------------------------------------------------------------------
        # PRIORITY 0: CLOSE-QUARTERS INFIGHTING RETRACTION (< 1.46 m)
        # ------------------------------------------------------------------
        if dist < 1.46 and my_fw not in (_ST_LUNGE_DRIVE, _ST_FLECHE):
            inf_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            p, y = self._aim_world(
                inf_line, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 0.96), 0.0,
                pitch_lo=-0.20, pitch_hi=0.22,
            )
            fw = _FW_RECOVER if my_fw == _ST_LUNGE_HOLD else _FW_IDLE
            return self._emit(fw, _ARM_RETRACT, inf_line, p, y, max_step=0.24)

        # ------------------------------------------------------------------
        # PRIORITY 1: ACTIVE OWN LUNGE / FLECHE / HOLD / RECOVERY
        # ------------------------------------------------------------------
        if my_fw == _ST_LUNGE_DRIVE:
            if self._lunge_ticks >= self._target_lunge_ticks:
                p, y = self._aim_world(
                    self._attack_line, my_fw, my_arm, opp_chest_x, opp_chest_y, 0.0,
                    pitch_lo=-0.16, pitch_hi=0.16,
                )
                return self._emit(_FW_RECOVER, _ARM_EXTEND, self._attack_line, p, y, max_step=0.18)

            if self._attack_zone == "thigh" and self._attack_line in (_LINE_SEPTIME, _LINE_OCTAVE):
                tx = max(dist - 0.28, 0.40)
                tz = -0.02 if self._attack_line == _LINE_SEPTIME else 0.02
                p, y = self._aim_world(
                    self._attack_line, my_fw, my_arm, tx, 0.64, tz,
                    pitch_lo=-0.38, pitch_hi=0.10,
                )
            elif self._attack_line == _LINE_SIXTE:
                # Keep initial lunge pitch razor-flat before hip drops
                ty_lng = max(opp_chest_y, 1.24) if self._lunge_ticks <= 6 else opp_chest_y
                p, y = self._aim_world(
                    _LINE_SIXTE, my_fw, my_arm, opp_chest_x, ty_lng, -0.03,
                    pitch_lo=-0.12, pitch_hi=0.14,
                )
                if opp_line == _LINE_QUARTE and opp_arm > 0.52:
                    y = _clamp(y - 0.14, -0.68, 0.45)
            else:
                ty_lng = max(opp_chest_y, 1.24) if self._lunge_ticks <= 6 else opp_chest_y
                p, y = self._aim_world(
                    self._attack_line, my_fw, my_arm, opp_chest_x, ty_lng, 0.0,
                    pitch_lo=-0.12, pitch_hi=0.14,
                )
            arm_cmd = _ARM_RETRACT if dist < 1.38 else _ARM_EXTEND
            return self._emit(_FW_LUNGE, arm_cmd, self._attack_line, p, y, max_step=0.18)

        if my_fw == _ST_LUNGE_HOLD:
            p, y = self._aim_world(
                self._attack_line, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 0.98), 0.0,
                pitch_lo=-0.18, pitch_hi=0.18,
            )
            arm_cmd = _ARM_RETRACT if dist < 1.42 else _ARM_EXTEND
            return self._emit(_FW_RECOVER, arm_cmd, self._attack_line, p, y, max_step=0.20)

        if my_fw == _ST_RECOVERING:
            rec_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            p, y = self._aim_world(
                rec_line, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 1.02), 0.0,
                pitch_lo=-0.18, pitch_hi=0.18,
            )
            arm_cmd = _ARM_RETRACT if dist < 1.44 else _ARM_EXTEND
            return self._emit(_FW_IDLE, arm_cmd, rec_line, p, y, max_step=0.20)

        if my_fw == _ST_FLECHE:
            arm_cmd = _ARM_RETRACT if dist < 1.40 else _ARM_EXTEND
            p, y = self._aim_world(
                self._attack_line, my_fw, my_arm, opp_chest_x, opp_chest_y, 0.0,
                pitch_lo=-0.16, pitch_hi=0.16,
            )
            return self._emit(_FW_FLECHE, arm_cmd, self._attack_line, p, y, max_step=0.18)

        # ------------------------------------------------------------------
        # PRIORITY 2: DEFEND INCOMING ATTACKS (LUNGE / FLECHE)
        # ------------------------------------------------------------------
        if opp_fw == _ST_FLECHE and dist < 3.20:
            def_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            z_off = -0.04 if def_line == _LINE_SIXTE else 0.04
            p, y = self._aim_world(
                def_line, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 1.24), z_off,
                pitch_lo=-0.08, pitch_hi=0.10,
            )
            fw = _FW_RETREAT if (can_ret and dist < 2.45) else _FW_IDLE
            return self._emit(fw, _ARM_EXTEND, def_line, p, y, max_step=0.24)

        if opp_fw == _ST_LUNGE_DRIVE and dist < 3.05:
            if opp_line == _LINE_SIXTE:
                def_line = _LINE_SIXTE
                p, y = self._aim_world(
                    _LINE_SIXTE, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 0.96), 0.0,
                    pitch_lo=-0.18, pitch_hi=0.18,
                )
            elif opp_line in (_LINE_SEPTIME, _LINE_OCTAVE):
                def_line = opp_line
                p, y = self._aim_world(
                    def_line, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 0.90), 0.0,
                    pitch_lo=-0.22, pitch_hi=0.20,
                )
            else:
                def_line = _LINE_QUARTE
                # Razor-flat bell-guard-clearing forearm stop-hit against incoming Quarte lunge
                ry = max(opp_g_y, -0.05)
                p, y = self._aim_rel(
                    _LINE_QUARTE, opp_g_x + 0.14, ry, _clamp(opp_g_z + 0.045, -0.24, 0.24),
                    pitch_lo=-0.10, pitch_hi=0.10,
                )
            fw = _FW_RETREAT if (can_ret and dist < 2.65) else _FW_IDLE
            return self._emit(fw, _ARM_EXTEND, def_line, p, y, max_step=0.30)

        # ------------------------------------------------------------------
        # PRIORITY 3: CONTINUING HAND-FIRST PRE-LUNGE OR SMOOTH-BIND
        # ------------------------------------------------------------------
        if self._pre_lunge_ticks > 0:
            self._pre_lunge_ticks -= 1
            if dist > 2.95 or opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE):
                self._pre_lunge_ticks = 0
            elif self._pre_lunge_ticks == 0 and my_cd <= 0.0:
                self._attack_line = self._pre_lunge_line
                self._target_lunge_ticks = self._pre_lunge_depth
                self._attack_zone = self._pre_lunge_zone
                fw_go = _FW_FLECHE if self._pre_lunge_fleche else _FW_LUNGE
                p, y = self._aim_world(
                    self._attack_line, my_fw, my_arm, opp_chest_x, opp_chest_y, 0.0,
                    pitch_lo=-0.20, pitch_hi=0.16,
                )
                return self._emit(fw_go, _ARM_EXTEND, self._attack_line, p, y, max_step=0.22)
            else:
                p, y = self._aim_world(
                    self._pre_lunge_line, my_fw, my_arm, opp_chest_x, opp_chest_y, 0.0,
                    pitch_lo=-0.20, pitch_hi=0.16,
                )
                return self._emit(_FW_IDLE, _ARM_EXTEND, self._pre_lunge_line, p, y, max_step=0.22)

        if self._bind_stage > 0:
            self._bind_timer += 1
            if dist > 2.85 or dist < 1.50 or opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE):
                self._bind_stage = 0
            elif self._bind_stage == 1:
                p, y = self._aim_rel(
                    self._bind_prep_line, opp_g_x + 0.10, max(opp_g_y, -0.16), opp_g_z,
                    pitch_lo=-0.18, pitch_hi=0.18,
                )
                if self._bind_timer >= 2:
                    self._bind_stage = 2
                    self._bind_timer = 0
                return self._emit(_FW_IDLE, _ARM_EXTEND, self._bind_prep_line, p, y, max_step=0.22)
            elif self._bind_stage == 2:
                p, y = self._aim_world(
                    self._bind_finish_line, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 1.24),
                    -0.03 if self._bind_finish_line == _LINE_SIXTE else 0.03,
                    pitch_lo=-0.10, pitch_hi=0.14,
                )
                if self._bind_timer >= 2 and (tip_displaced or abs(opp_tip_vz) > 1.2) and my_cd <= 0.0:
                    self._bind_stage = 0
                    self._bind_cd = 28
                    self._attack_line = self._bind_finish_line
                    self._attack_zone = "chest"
                    self._target_lunge_ticks = 15
                    use_fleche = (
                        self._bind_use_fleche
                        and 1.95 <= dist <= 2.65
                        and opp_vx_toward <= 0.25
                        and (tip_displaced or opp_arm < 0.52)
                    )
                    fw_go = _FW_FLECHE if use_fleche else _FW_LUNGE
                    return self._emit(fw_go, _ARM_EXTEND, self._bind_finish_line, p, y, max_step=0.22)
                if self._bind_timer >= 5:
                    self._bind_stage = 0
                    self._bind_cd = 18
                return self._emit(_FW_IDLE, _ARM_EXTEND, self._bind_finish_line, p, y, max_step=0.22)

        # ------------------------------------------------------------------
        # PRIORITY 4: PUNISH VULNERABLE WINDOWS (LUNGE_HOLD / RECOVERING / PLANTING / FLICK)
        # ------------------------------------------------------------------
        if opp_flick_windup and my_cd <= 0.0 and 1.60 <= dist <= 2.55:
            self._attack_line = _LINE_QUARTE
            self._attack_zone = "chest"
            self._target_lunge_ticks = 14
            p, y = self._aim_world(_LINE_QUARTE, my_fw, my_arm, opp_chest_x, opp_chest_y, 0.0)
            return self._emit(_FW_LUNGE, _ARM_EXTEND, _LINE_QUARTE, p, y, max_step=0.24)

        opp_vulnerable = (
            opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING, _ST_PLANTING)
            or opp_com > 0.65
        )
        if opp_vulnerable and my_cd <= 0.0 and 1.62 <= dist <= 2.85:
            if opp_arm > 0.68:
                pun_line = _LINE_QUARTE if opp_line == _LINE_SIXTE else _LINE_SIXTE
            else:
                pun_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE

            if 2.38 <= dist <= 2.85 and opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING) and opp_arm < 0.60:
                self._attack_line = pun_line
                self._attack_zone = "chest"
                p, y = self._aim_world(pun_line, my_fw, my_arm, opp_chest_x, opp_chest_y, 0.0)
                return self._emit(_FW_FLECHE, _ARM_EXTEND, pun_line, p, y, max_step=0.24)
            elif dist <= 2.42 and (opp_arm < 0.72 or opp_fw == _ST_LUNGE_HOLD):
                self._attack_line = pun_line
                self._attack_zone = "chest"
                self._target_lunge_ticks = 15 if dist > 2.00 else 10
                p, y = self._aim_world(
                    pun_line, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 1.24), 0.0,
                    pitch_lo=-0.10, pitch_hi=0.14,
                )
                return self._emit(_FW_LUNGE, _ARM_EXTEND, pun_line, p, y, max_step=0.24)

        # ------------------------------------------------------------------
        # PRIORITY 5: ADAPTIVE DUAL-GEAR SYNTHESIS
        # ------------------------------------------------------------------
        sixte_dominant = self._active_ticks > 25 and self._opp_sixte_ema > 0.50
        low_guard_opp = self._active_ticks > 25 and self._opp_low_ema > 0.30
        stalling_behind = (score_diff < 0 and (self._exchange_tick > 360 or clock_norm < 0.20)) or (
            score_diff == 0 and self._exchange_tick > 480
        )

        use_bind_gear = (
            sixte_dominant
            or low_guard_opp
            or opp_critical_rear
            or stalling_behind
            or (score_diff <= 0 and self._consec_doubles >= 4)
            or (self._consec_single_losses >= 3 and self._opp_sixte_ema > 0.32)
        )

        # Low-line Septime disengage mix-up when trailing vs 62%+ Sixte high-line defender
        if (
            self._adapt_gear == 1
            and score_diff < 0
            and self._opp_sixte_ema > 0.62
            and self._opp_low_ema < 0.08
            and my_cd <= 0.0
            and 1.90 <= dist <= 2.32
            and opp_line == _LINE_SIXTE
            and opp_vx_toward <= 0.20
            and self._recovery_punished < 2
        ):
            self._pre_lunge_ticks = 2
            self._pre_lunge_line = _LINE_SEPTIME
            self._pre_lunge_depth = 13
            self._pre_lunge_zone = "thigh"
            self._pre_lunge_fleche = False
            p, y = self._aim_world(
                _LINE_SEPTIME, my_fw, my_arm, max(dist - 0.28, 0.40), 0.64, -0.02,
                pitch_lo=-0.36, pitch_hi=0.10,
            )
            return self._emit(_FW_IDLE, _ARM_EXTEND, _LINE_SEPTIME, p, y)

        if use_bind_gear:
            return self._gear_smooth_bind_herder(
                dist, opp_vx_toward, my_fw, my_cd, my_arm,
                opp_arm, opp_line, opp_g_x, opp_g_y, opp_g_z,
                opp_chest_x, opp_chest_y, can_adv, can_ret,
                opp_near_rear, opp_critical_rear, opp_extended, opp_deep_ext,
            )

        return self._gear_tempo_sniper(
            dist, opp_vx_toward, my_fw, my_cd, my_arm,
            opp_arm, opp_line, opp_g_x, opp_g_y, opp_g_z,
            opp_chest_x, opp_chest_y, can_adv, can_ret,
            opp_critical_rear, opp_extended, score_diff,
        )

    def _gear_smooth_bind_herder(
        self,
        dist: float,
        opp_vx_toward: float,
        my_fw: int,
        my_cd: float,
        my_arm: float,
        opp_arm: float,
        opp_line: int,
        opp_g_x: float,
        opp_g_y: float,
        opp_g_z: float,
        opp_chest_x: float,
        opp_chest_y: float,
        can_adv: bool,
        can_ret: bool,
        opp_near_rear: bool,
        opp_critical_rear: bool,
        opp_extended: bool,
        opp_deep_ext: bool,
    ) -> dict[str, float | int]:
        # 1. Rear-Boundary Herding (v1: opp_pos > +7.0m awards FREE touch!)
        if opp_critical_rear and dist <= 2.65:
            herd_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
            p, y = self._aim_world(herd_line, my_fw, my_arm, opp_chest_x, opp_chest_y, 0.0)
            if dist > 2.08 and can_adv and opp_vx_toward <= 0.10:
                return self._emit(_FW_ADVANCE, _ARM_EXTEND, herd_line, p, y)
            return self._emit(_FW_IDLE, _ARM_EXTEND, herd_line, p, y)

        # 2. High-Line Smooth Bind initiation against extended opponent in Zone B (1.92..2.48m)
        if (
            self._bind_cd == 0
            and my_cd <= 0.0
            and 1.92 <= dist <= 2.48
            and opp_extended
            and not (opp_deep_ext and opp_vx_toward <= 0.15 and self._recovery_punished >= 2)
        ):
            if opp_line in (_LINE_QUARTE, _LINE_SEPTIME):
                self._bind_prep_line = _LINE_QUARTE
                self._bind_finish_line = _LINE_SIXTE
            else:
                self._bind_prep_line = _LINE_SIXTE
                self._bind_finish_line = _LINE_QUARTE
            self._bind_use_fleche = (opp_vx_toward <= 0.05) or opp_near_rear
            self._bind_stage = 1
            self._bind_timer = 0
            p, y = self._aim_rel(
                self._bind_prep_line, opp_g_x + 0.10, max(opp_g_y, -0.16), opp_g_z,
                pitch_lo=-0.18, pitch_hi=0.18,
            )
            return self._emit(_FW_IDLE, _ARM_EXTEND, self._bind_prep_line, p, y)

        # 3. Direct Opposition Lunge / Flèche against non-extended or low-guard opponents
        if my_cd <= 0.0 and 1.85 <= dist <= 2.42 and (not opp_extended or opp_line in (_LINE_SEPTIME, _LINE_OCTAVE)):
            atk_line = _LINE_QUARTE if opp_line in (_LINE_SEPTIME, _LINE_OCTAVE) else _LINE_SIXTE
            self._pre_lunge_ticks = 2
            self._pre_lunge_line = atk_line
            self._pre_lunge_depth = 15
            self._pre_lunge_zone = "chest"
            self._pre_lunge_fleche = (dist >= 2.22 and opp_vx_toward < -0.15)
            p, y = self._aim_world(atk_line, my_fw, my_arm, opp_chest_x, opp_chest_y, 0.0)
            return self._emit(_FW_IDLE, _ARM_EXTEND, atk_line, p, y)

        # 4. Close-mid neutral standoff (1.50..2.22m): ALWAYS keep live flat extended point
        if dist < 2.22:
            stand_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            if opp_extended:
                p, y = self._aim_rel(
                    stand_line, opp_g_x + 0.14, max(opp_g_y, -0.18), _clamp(opp_g_z, -0.22, 0.22),
                    pitch_lo=-0.18, pitch_hi=0.18,
                )
            else:
                p, y = self._aim_world(stand_line, my_fw, my_arm, opp_chest_x, opp_chest_y, 0.0)
            fw = _FW_RETREAT if (can_ret and dist < 1.88 and opp_vx_toward > 0.25) else _FW_IDLE
            return self._emit(fw, _ARM_EXTEND, stand_line, p, y)

        # 5. Approach & Herding footwork (dist >= 2.22m)
        #    NEVER walk straight in Quarte with downward pitch into an already-extended guard!
        guard_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
        if opp_extended and dist < 2.68:
            z_clear = -0.05 if guard_line == _LINE_SIXTE else 0.055
            p, y = self._aim_rel(
                guard_line, opp_g_x + 0.15, max(opp_g_y, -0.02), _clamp(opp_g_z + z_clear, -0.22, 0.24),
                pitch_lo=-0.08, pitch_hi=0.08,
            )
            return self._emit(_FW_IDLE, _ARM_EXTEND, guard_line, p, y)
        p, y = self._aim_world(
            guard_line, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 1.24), 0.0,
            pitch_lo=-0.10, pitch_hi=0.12,
        )
        arm_cmd = _ARM_EXTEND if (dist < 2.58 or opp_extended) else _ARM_NEUTRAL
        in_step = ((self._exchange_tick + self._step_offset) % self._step_period) < 7
        desired_dist = 2.15 if opp_near_rear else 2.28
        if dist > desired_dist and can_adv and (in_step or dist > 2.90 or opp_near_rear):
            return self._emit(_FW_ADVANCE, arm_cmd, guard_line, p, y)
        return self._emit(_FW_IDLE, arm_cmd, guard_line, p, y)

    def _gear_tempo_sniper(
        self,
        dist: float,
        opp_vx_toward: float,
        my_fw: int,
        my_cd: float,
        my_arm: float,
        opp_arm: float,
        opp_line: int,
        opp_g_x: float,
        opp_g_y: float,
        opp_g_z: float,
        opp_chest_x: float,
        opp_chest_y: float,
        can_adv: bool,
        can_ret: bool,
        opp_critical_rear: bool,
        opp_extended: bool,
        score_diff: int,
    ) -> dict[str, float | int]:
        # 1. Rear-boundary free-touch herding when opponent is on the warning line
        if opp_critical_rear and dist <= 2.55 and can_adv and opp_vx_toward <= 0.05:
            p, y = self._aim_world(_LINE_QUARTE, my_fw, my_arm, opp_chest_x, opp_chest_y, 0.0)
            return self._emit(_FW_ADVANCE if dist > 2.08 else _FW_IDLE, _ARM_EXTEND, _LINE_QUARTE, p, y)

        # 2. Broken-Tempo Variable-Depth Half-Lunge Ambush:
        #    ONLY against actively advancing neutral marchers (0.12 <= opp_vx <= 0.85, dist <= 2.28m)
        #    — NEVER suicide-lunge into stationary counter-time forearm snipers (NyxBot/HeliosBot)!
        #    Also handles truly passive Idle targets after exchange_tick > 140.
        ambush_marcher = (
            1.88 <= dist <= 2.28
            and 0.12 <= opp_vx_toward <= 0.85
            and self._lunge_punished < 1
        )
        ambush_idle = (
            1.88 <= dist <= 2.26
            and abs(opp_vx_toward) < 0.08
            and self._exchange_tick > 140
            and self._lunge_punished == 0
        )
        if my_cd <= 0.0 and opp_arm <= 0.46 and (ambush_marcher or ambush_idle) and self._recovery_punished < 2:
            self._pre_lunge_ticks = 2
            self._pre_lunge_line = _LINE_QUARTE
            self._pre_lunge_depth = 13 if ambush_idle else 7
            self._pre_lunge_zone = "chest"
            self._pre_lunge_fleche = False
            p, y = self._aim_world(
                _LINE_QUARTE, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 1.24), 0.0,
                pitch_lo=-0.10, pitch_hi=0.12,
            )
            return self._emit(_FW_IDLE, _ARM_EXTEND, _LINE_QUARTE, p, y)

        # 3. Razor-Flat Surgical Forearm Sniping against opponent extension OR advancing into 2.58m
        #    Aim 0.15m behind opponent's 0.068m bell guard AND offset +0.055m (Quarte) / -0.055m (Sixte)
        #    laterally onto the exposed forearm capsule so our tip clears their bell guard!
        if (opp_extended or (opp_vx_toward > 0.08 and dist <= 2.58)) and 1.96 <= dist <= 2.64:
            snipe_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            z_clear = -0.05 if snipe_line == _LINE_SIXTE else 0.055
            z_lo, z_hi = (-0.20, 0.20) if snipe_line == _LINE_SIXTE else (-0.24, 0.26)
            p, y = self._aim_rel(
                snipe_line,
                opp_g_x + 0.15,
                max(opp_g_y, -0.02),
                _clamp(opp_g_z + z_clear, z_lo, z_hi),
                pitch_lo=-0.08,
                pitch_hi=0.08,
            )
            # Pull-short retreat if opponent is advancing into our forearm snipe
            if can_ret and opp_vx_toward > 0.16 and dist < 2.38:
                return self._emit(_FW_RETREAT, _ARM_EXTEND, snipe_line, p, y)
            # Break stagnant extended wall via v1 Smooth-Bind (Quarte->Sixte or Sixte->Quarte)
            if (
                self._bind_cd == 0
                and my_cd <= 0.0
                and 2.04 <= dist <= 2.46
                and opp_arm > 0.80
                and abs(opp_vx_toward) < 0.15
                and (score_diff < 0 or self._exchange_tick > 95)
                and self._lunge_punished < 1
            ):
                if opp_line in (_LINE_QUARTE, _LINE_SEPTIME):
                    self._bind_prep_line = _LINE_QUARTE
                    self._bind_finish_line = _LINE_SIXTE
                else:
                    self._bind_prep_line = _LINE_SIXTE
                    self._bind_finish_line = _LINE_QUARTE
                self._bind_use_fleche = False
                self._bind_stage = 1
                self._bind_timer = 0
                return self._emit(_FW_IDLE, _ARM_EXTEND, self._bind_prep_line, p, y)
            return self._emit(_FW_IDLE, _ARM_EXTEND, snipe_line, p, y)

        # 4. Symmetry-breaker Sixte opposition lunge on double/stall vs static Quarte sniper
        if (
            my_cd <= 0.0
            and 1.92 <= dist <= 2.36
            and (self._consec_doubles >= 1 or (score_diff < 0 and self._exchange_tick > 110))
            and self._opp_ret_ema < 0.04
            and self._opp_sixte_ema < 0.45
            and self._recovery_punished < 1
            and self._lunge_punished < 1
        ):
            self._pre_lunge_ticks = 2
            self._pre_lunge_line = _LINE_SIXTE
            self._pre_lunge_depth = 15
            self._pre_lunge_zone = "chest"
            self._pre_lunge_fleche = False
            p, y = self._aim_world(
                _LINE_SIXTE, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 1.24), -0.02,
                pitch_lo=-0.10, pitch_hi=0.12,
            )
            return self._emit(_FW_IDLE, _ARM_EXTEND, _LINE_SIXTE, p, y)

        # 5. Anti-marching stop-hit wall inside 2.16m (razor-flat forearm/upper-chest height)
        if dist < 2.16:
            wall_line = _LINE_SIXTE if opp_line == _LINE_SIXTE else _LINE_QUARTE
            p, y = self._aim_world(
                wall_line, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 1.22), 0.0,
                pitch_lo=-0.12, pitch_hi=0.12,
            )
            fw = _FW_RETREAT if (can_ret and dist < 1.96 and opp_vx_toward > 0.15) else _FW_IDLE
            return self._emit(fw, _ARM_EXTEND, wall_line, p, y)

        # 6. French-grip absence-of-blade micro-measure with ZERO-WHIP forearm pre-alignment!
        #    Pre-aligning wrist to (-0.05, +0.13) inside 3.10m eliminates 10-segment elastic
        #    whip lag on the tick we snap ARM_EXTEND.
        if dist < 3.10:
            p, y = -0.05, 0.13
        else:
            p, y = self._aim_world(
                _LINE_QUARTE, my_fw, my_arm, opp_chest_x, max(opp_chest_y, 1.26), 0.0,
                pitch_lo=-0.10, pitch_hi=0.10,
            )
        arm_cmd = _ARM_EXTEND if (opp_extended and dist < 2.75) else _ARM_NEUTRAL
        if opp_arm <= 0.46 and abs(opp_vx_toward) < 0.10 and self._exchange_tick > 120:
            brake_dist = 2.14
        elif opp_vx_toward > 0.18:
            brake_dist = 2.52
        else:
            brake_dist = 2.38
        in_step = ((self._exchange_tick + self._step_offset) % self._step_period) < 5
        if dist > brake_dist and can_adv and (in_step or dist > 2.95):
            return self._emit(_FW_ADVANCE, arm_cmd, _LINE_QUARTE, p, y)
        return self._emit(_FW_IDLE, arm_cmd, _LINE_QUARTE, p, y)
