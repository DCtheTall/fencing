"""DracoBot — Coach Draco's Pure-Heuristic Olympic Foil Bot (`foil_v0`, 10-segment v1 physics).

Design Philosophy ("Draconic Right-of-Way Mastery: Adaptive Gear-Shifting, Compound Feint-Disengage
& Forte Counter-Parry"):
Synthesized from 3 pre-season Foil tactical seeds engineered specifically for FIE Foil rules
(`weapon="foil"`, `blade_segments=10`, FIE Right-of-Way `obs[43]`, torso-only lamé target,
`300 ms` lockout, forte × balance `bind_loss` control, and `±7.0 m` rear OOB touch penalty):

1. Online Gear-Shifting Foil Tactician (Seed 1 Macro Brain):
   - Profiles opponent cadence online (`rush`, `point_in_line`, `parry`, `lunge`) and dynamically
     rotates across three distinct Foil gears:
     (a) Patient Forte Parry-Riposte vs. aggressive rushers,
     (b) Beat-Attack + Compound Feint-Disengage March vs. passive defenders / Point-in-Line holders,
     (c) Pull-Short Attack-No Reprise vs. deep lungers.
   - Anti-Simultaneous opening cadence avoids mindless tick-0 rush collisions, while an explicit
     stagnation / trailing-clock breaker prevents passivity stalls.
2. Compound Feint-Disengage & Anti-Parry Finisher (Seed 2 Offensive Engine):
   - Maintains `RowReason::Attack` continuously during broken-tempo marches (`arm >= 0.55`,
     `|pitch|, |yaw| <= 0.55`, hesitations strictly `< 11` ticks < `HESITATION_TIMEOUT_SECS`).
   - Presents high-line feints (`Quarte`/`Sixte`), detects defender parry sweeps (`opp_line`,
     `opp_tip_vz`), and executes tight 1-tick disengages (`Quarte <-> Sixte` or low-flank
     `Septime`/`Octave`) into clean center-lamé torso finishes (`y = opp_hip_y + 0.28`, `z = -0.02`)
     with dynamic lunge hip-drop tracking to avoid off-target mask/arm white lights.
   - Sharp Forte Beat-Attacks break Point-in-Line and seize `BeatAttack` RoW (zero simultaneous window).
3. Forte Counter-Parry & Bind-Breaker (Seed 3 Defensive & Close-Exchange Engine):
   - True cross-line forte-on-foible parries (`Sixte -> Quarte` / `Quarte -> Sixte` sweeping
     directly across `opp_n2_y` with compact `parry_mult ≈ 1.0` balance and `ARM_NEUTRAL`/`RETRACT`)
     win both `ParryRiposte` RoW and `bind_loss` control suppression.
   - Instant Counter-Parry -> Counter-Riposte upon losing RoW (`+1 -> -1`) inside `2.40 m`,
     plus `< 1.48 m` `ARM_RETRACT` infighting.
   - Hard invariants: `0` `Planting (3)` ticks (exact reversal memory + velocity gate), `0` self-OOB
     losses (`-5.50 m` retreat shield / `-6.05 m` fight-back), `0` NaNs, bit-exact determinism.

Pure Python heuristic ONLY (zero ML/RL/trained weights). Deterministic given `reset()`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade,obs,rules/foil}.rs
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

# Observed FootworkState codes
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


class DracoBot(BaseFencerBot):
    """Coach Draco's pure-heuristic Olympic Foil fencer for v1 10-segment FIE Foil physics."""

    name: str = "DracoBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "foil"
        self._rng = 0xD8AC_0F01_2026_0001
        self._reset_bout_state()

    def _reset_bout_state(self) -> None:
        self._tick = 0
        self._exchange_tick = 0
        self._phrase_idx = 0
        self._last_phase = 0
        self._prev_score_diff = 0.0

        # Right-of-Way & phrase tracking
        self._prev_row = 0.0
        self._row_age = 0
        self._consec_halted = 0
        self._consec_losses = 0

        # Wrist smoothing (keeps CoM swing_instability == 0 & 10-segment whip controlled)
        self._prev_pitch = -0.05
        self._prev_yaw = 0.0

        # Exact zero-planting reversal memory (REVERSAL_MEMORY_SECS = 0.22s ~ 14 ticks)
        self._adv_mem = 0
        self._ret_mem = 0

        # Kinematics & blade tracking
        self._my_lunge_ticks = 0
        self._opp_lunge_ticks = 0
        self._opp_prev_fw = _ST_EN_GARDE
        self._opp_tip_prev_z = 0.0
        self._opp_tip_prev_y = 0.0

        # Tactical state machines
        self._parry_stage = 0       # 0 = idle, 1 = waiting in prep line, 2 = sweeping across
        self._parry_prep_line = _LINE_SIXTE
        self._parry_target_line = _LINE_QUARTE
        self._parry_timer = 0

        self._riposte_timer = 0
        self._riposte_line = _LINE_QUARTE
        self._counter_parry_timer = 0

        self._beat_stage = 0        # 0 = idle, 1 = prep, 2 = beat sweep, 3 = beat finish
        self._beat_timer = 0
        self._beat_line = _LINE_QUARTE

        self._feint_line = _LINE_QUARTE
        self._feint_timer = 0
        self._attack_line = _LINE_SIXTE
        self._pull_short_timer = 0
        self._march_pause_ticks = 0

        # Online opponent profile EMAs
        self._opp_rush_ema = 0.25
        self._opp_pil_ema = 0.12
        self._opp_parry_ema = 0.20
        self._opp_lunge_ema = 0.15
        self._opp_quarte_ema = 0.50
        self._opp_passive_ema = 0.20

        # Per-phrase opening gear & timing variation
        self._open_gear = 0         # 0 = MARCH_FEINT, 1 = PARRY_RIPOSTE, 2 = BEAT_MARCH, 3 = PULL_SHORT
        self._open_delay = 0
        self._march_period = 13

    def reset(self, side: int = 0, weapon: str = "foil") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._rng = (
            0xD8AC_0F01_2026_0001 ^ (self._side * 0x9E37_79B9_7F4A_7C15)
        ) & 0xFFFF_FFFF_FFFF_FFFF
        self._reset_bout_state()
        self._plan_phrase()

    def _next_rand(self) -> float:
        x = (self._rng + 0x9E37_79B9_7F4A_7C15) & 0xFFFF_FFFF_FFFF_FFFF
        self._rng = x
        z = ((x ^ (x >> 30)) * 0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF_FFFF
        z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & 0xFFFF_FFFF_FFFF_FFFF
        z = z ^ (z >> 31)
        return (z >> 11) * (1.0 / (1 << 53))

    def _plan_phrase(self) -> None:
        self._phrase_idx += 1
        self._exchange_tick = 0
        self._adv_mem = 0
        self._ret_mem = 0
        self._my_lunge_ticks = 0
        self._opp_lunge_ticks = 0
        self._parry_stage = 0
        self._parry_timer = 0
        self._riposte_timer = 0
        self._counter_parry_timer = 0
        self._beat_stage = 0
        self._beat_timer = 0
        self._feint_timer = 0
        self._pull_short_timer = 0
        self._march_pause_ticks = 0

        r = self._next_rand()
        # Adaptive gear selection biased by online opponent scouting, with controlled variety
        if self._opp_pil_ema > 0.34:
            self._open_gear = 2  # BEAT_MARCH vs Point-in-Line holders
            self._open_delay = 0 if r < 0.7 else 4
        elif self._opp_rush_ema > 0.35 or self._consec_halted >= 1:
            # Against heavy rushers (or after any simultaneous/off-target halt), invite into clean Forte Parry-Riposte!
            if self._consec_halted >= 1 or r < 0.65:
                self._open_gear = 1  # PARRY_RIPOSTE
                self._open_delay = 8
            elif r < 0.85:
                self._open_gear = 3  # PULL_SHORT
                self._open_delay = 8
            else:
                self._open_gear = 0  # MARCH_FEINT
                self._open_delay = 0
        elif self._opp_parry_ema > 0.30 or self._opp_passive_ema > 0.38:
            # Against strong parriers or passive/stationary defenders, press immediate Compound Feint-Disengage!
            self._open_gear = 0 if r < 0.72 else 2
            self._open_delay = 0 if r < 0.80 else 4
        else:
            # Balanced Foil repertoire rotation
            cycle = (0, 2, 1, 0, 3, 2)
            self._open_gear = cycle[self._phrase_idx % len(cycle)]
            self._open_delay = 0 if self._open_gear in (0, 2) else (4 + int(r * 6.0))

        self._feint_line = _LINE_QUARTE if (self._phrase_idx % 2 == 0) else _LINE_SIXTE
        self._attack_line = _LINE_SIXTE if self._feint_line == _LINE_QUARTE else _LINE_QUARTE
        self._march_period = 12 + int(self._next_rand() * 4.0)

    def _estimate_my_guard(self, my_fw: int, my_arm: float, line: int) -> tuple[float, float, float]:
        # Track lunge durations for dynamic torso hip-drop tracking
        if my_fw == _ST_LUNGE_DRIVE:
            p = _clamp(self._my_lunge_ticks / 16.8, 0.0, 1.0)
            ds = _smoothstep(1.0 - (1.0 - p) ** 3)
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
        return shoulder_x + 0.06 + 0.525 * my_arm, hip_y + 0.49 + ly, 0.105 + llat

    def _aim_torso(
        self,
        line: int,
        my_fw: int,
        my_arm: float,
        dist: float,
        opp_fw: int,
        z_offset: float = -0.02,
        y_bias: float = 0.0,
        keep_cone: bool = True,
    ) -> tuple[float, float]:
        """Aim cleanly at opponent's Torso lamé capsule (pelvis->chest, avoiding Mask/Arm/Leg)."""
        gx, gy, gz = self._estimate_my_guard(my_fw, my_arm, line)
        if opp_fw == _ST_LUNGE_DRIVE:
            p = _clamp(self._opp_lunge_ticks / 16.8, 0.0, 1.0)
            ds = _smoothstep(1.0 - (1.0 - p) ** 3)
            opp_hip_y = 0.84 - 0.38 * ds
            opp_tx = dist - 0.18 * ds
        elif opp_fw == _ST_LUNGE_HOLD:
            opp_hip_y = 0.50
            opp_tx = dist - 0.18
        elif opp_fw == _ST_FLECHE:
            opp_hip_y = 0.78
            opp_tx = dist - 0.14
        else:
            opp_hip_y = 0.84
            opp_tx = dist

        # Mid-upper sternum: strictly inside Torso capsule (hip_y .. hip_y + 0.49), safe from Mask & Leg
        ty = opp_hip_y + 0.27 + y_bias
        tz = z_offset
        rx = max(opp_tx - gx, 0.26)
        ry = ty - gy
        rz = tz - gz

        _, _, low_bias = _LINE_OFFSETS[line]
        horiz = math.hypot(rx, rz)
        # Keep strictly inside foil.rs's 0.60 rad threat cone when owning/claiming RoW
        cone = 0.54 if keep_cone else 0.72
        desired_pitch = _clamp(math.atan2(ry, max(horiz, 0.22)), -cone, cone)
        desired_yaw = _clamp(math.atan2(rz, rx), -cone, cone)
        cmd_p = _clamp((desired_pitch - low_bias) / _MAX_WRIST, -0.92, 0.92)
        cmd_y = _clamp(desired_yaw / _MAX_WRIST, -0.92, 0.92)
        return cmd_p, cmd_y

    def _emit(
        self,
        fw: int,
        arm: int,
        line: int,
        pitch: float,
        yaw: float,
        my_pos: float,
        my_vx: float,
        max_step: float = 0.26,
    ) -> np.ndarray:
        # 1. Hard Zero-Planting invariant (memory + live velocity gate for ALL forward/backward reversals!)
        if fw == _FW_RETREAT and (self._adv_mem > 0 or my_vx > 0.05):
            fw = _FW_IDLE
        elif fw in (_FW_ADVANCE, _FW_LUNGE, _FW_FLECHE) and (self._ret_mem > 0 or my_vx < -0.05):
            fw = _FW_IDLE

        # 2. Hard Rear-Boundary OOB invariant (±7.0 m)
        if fw == _FW_RETREAT and my_pos < -5.50:
            fw = _FW_IDLE
        if my_pos < -6.05 and fw == _FW_IDLE and self._ret_mem == 0 and my_vx >= -0.05:
            fw = _FW_ADVANCE

        if fw in (_FW_ADVANCE, _FW_LUNGE, _FW_FLECHE):
            self._adv_mem = max(self._adv_mem, 18)
        elif fw == _FW_RETREAT:
            self._ret_mem = max(self._ret_mem, 18)

        dp = _clamp(pitch - self._prev_pitch, -max_step, max_step)
        dy = _clamp(yaw - self._prev_yaw, -max_step, max_step)
        p = _clamp(self._prev_pitch + dp, -0.92, 0.92)
        y = _clamp(self._prev_yaw + dy, -0.92, 0.92)
        self._prev_pitch = p
        self._prev_yaw = y
        return np.array([float(fw), float(arm), float(line), float(p), float(y)], dtype=np.float32)

    def _choose_open_finish_line(self, opp_line: int, opp_tip_z: float, opp_tip_vz: float) -> tuple[int, float, float]:
        """Select the cleanest high-line unguarded torso finish (breaks off-target white-light loops)."""
        sweeping_quarte = (opp_line == _LINE_QUARTE) or (opp_tip_vz < -0.85) or (opp_tip_z < -0.14)
        sweeping_sixte = (opp_line == _LINE_SIXTE) or (opp_tip_vz > 0.85) or (opp_tip_z > 0.14)
        if sweeping_quarte and not sweeping_sixte:
            line, z_off = _LINE_SIXTE, 0.00
        elif sweeping_sixte and not sweeping_quarte:
            line, z_off = _LINE_QUARTE, -0.03
        elif self._feint_line == _LINE_QUARTE:
            line, z_off = _LINE_SIXTE, 0.00
        else:
            line, z_off = _LINE_QUARTE, -0.03
        # If previous phrase halted off-target/simultaneous, switch lines & aim lower-inside chest!
        if self._consec_halted % 2 == 1:
            line = _LINE_QUARTE if line == _LINE_SIXTE else _LINE_SIXTE
            z_off = -0.04 if line == _LINE_QUARTE else -0.02
            return line, z_off, -0.05
        return line, z_off, 0.0

    def _parry_command(
        self,
        dist: float,
        my_pos: float,
        my_vx: float,
        my_line: int,
        opp_fw: int,
        opp_line: int,
        opp_n2_x: float,
        opp_n2_y: float,
        opp_n2_z: float,
        opp_tip_x: float,
        is_counter_parry: bool = False,
    ) -> np.ndarray:
        """True cross-line forte-on-foible parry sweep (high Q4/S6 AND low Sep7/Oct8!)."""
        # Low-line attack detection: ONLY drop to low-line forte when opponent is ACTUALLY in Septime/Octave!
        low_threat = (opp_line in (_LINE_SEPTIME, _LINE_OCTAVE))

        # Pitch onto opponent's mid-blade elevation, clamped RAZOR-FLAT at chest height [-0.22, +0.15]
        # using denominator >= 0.55 so close opp_n2_x NEVER plunges our parry blade into the floor (-0.45)!
        p_blade = _clamp(math.atan2(opp_n2_y, max(opp_n2_x, 0.55)) / _MAX_WRIST, -0.22, 0.15)

        if low_threat:
            low_line = _LINE_OCTAVE if (opp_line == _LINE_OCTAVE or opp_n2_z >= 0.0) else _LINE_SEPTIME
            yaw_low = 0.08 if low_line == _LINE_OCTAVE else -0.08
            arm_low = _ARM_RETRACT if dist < 1.68 else _ARM_NEUTRAL
            # Compensate for low_bias = -0.14 on Septime/Octave
            p_low = _clamp((math.atan2(opp_n2_y, max(opp_n2_x, 0.24)) + 0.14) / _MAX_WRIST, -0.35, 0.45)
            return self._emit(_FW_IDLE, arm_low, low_line, p_low, yaw_low, my_pos, my_vx, 0.44)

        # If opponent blade is in strike zone (or counter-parrying), SNAP guard across centerline!
        in_sweep_zone = is_counter_parry or (dist < 2.28) or (opp_tip_x < 0.44)
        if not in_sweep_zone:
            # Stage 1: Set up on the OPPOSITE side of opponent's blade to maximize sweep arm_drive!
            prep_line = _LINE_SIXTE if opp_n2_z <= 0.02 else _LINE_QUARTE
            self._parry_prep_line = prep_line
            self._parry_target_line = _LINE_QUARTE if prep_line == _LINE_SIXTE else _LINE_SIXTE
            self._parry_stage = 1
            yaw_prep = -0.06 if prep_line == _LINE_SIXTE else 0.06
            fw = _FW_RETREAT if (dist < 2.48 and my_pos > -5.20 and self._adv_mem == 0 and my_vx <= 0.05) else _FW_IDLE
            return self._emit(fw, _ARM_NEUTRAL, prep_line, p_blade, yaw_prep, my_pos, my_vx, 0.26)

        # Stage 2: Execute crisp forte-on-foible sweep across opponent's blade!
        # Reactive re-targeting: if opponent disengages to the opposite side, immediately counter-sweep!
        opp_disengaged_right = (self._parry_target_line == _LINE_QUARTE and opp_n2_z > 0.08)
        opp_disengaged_left = (self._parry_target_line == _LINE_SIXTE and opp_n2_z < -0.08)
        sweep_period = 3 if dist < 2.05 else 5
        if self._parry_stage != 2 or opp_disengaged_right or opp_disengaged_left:
            if opp_n2_z < -0.02:
                self._parry_target_line = _LINE_QUARTE
            elif opp_n2_z > 0.04:
                self._parry_target_line = _LINE_SIXTE
            else:
                self._parry_target_line = _LINE_QUARTE if my_line != _LINE_QUARTE else _LINE_SIXTE
            self._parry_stage = 2
            self._parry_timer = sweep_period

        # If we stayed on one side without flipping RoW, counter-sweep the opposite line (beats walking disengagers!)
        if self._parry_timer == 0:
            self._parry_target_line = _LINE_SIXTE if self._parry_target_line == _LINE_QUARTE else _LINE_QUARTE
            self._parry_timer = sweep_period

        # Keep yaw tight toward centerline/blade so forte sweeps THROUGH their foible (never opening center!)
        # In Quarte (z=-0.15), slight +yaw (+0.06) crosses centerline; in Sixte (z=+0.16), slight -yaw (-0.06) crosses centerline!
        yaw_sweep = 0.06 if self._parry_target_line == _LINE_QUARTE else -0.06
        # Pull arm to RETRACT if very close so our forte (u < 0.40) beats their foible
        arm_parry = _ARM_RETRACT if dist < 1.72 else _ARM_NEUTRAL
        # Stay compact & balanced (FW_IDLE, parry_mult ~ 1.0, _ret_mem == 0) so our riposte fires on tick 0!
        return self._emit(_FW_IDLE, arm_parry, self._parry_target_line, p_blade, yaw_sweep, my_pos, my_vx, 0.44)

    def act(self, obs: np.ndarray) -> np.ndarray:
        self._tick += 1
        if self._adv_mem > 0:
            self._adv_mem -= 1
        if self._ret_mem > 0:
            self._ret_mem -= 1
        if self._parry_timer > 0:
            self._parry_timer -= 1
        if self._riposte_timer > 0:
            self._riposte_timer -= 1
        if self._counter_parry_timer > 0:
            self._counter_parry_timer -= 1
        if self._beat_timer > 0:
            self._beat_timer -= 1
        if self._feint_timer > 0:
            self._feint_timer -= 1
        if self._pull_short_timer > 0:
            self._pull_short_timer -= 1

        # Unpack 48-float ego-centric observation
        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_vel = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * _PISTE_HALF_LEN
        my_vx = float(obs[3]) * 5.0
        opp_vx = my_vx - closing_vel  # < 0 = opponent advancing toward us

        my_fw = int(round(float(obs[5]) * 7.0))
        my_arm = float(obs[7])
        my_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent blade relative to my guard (1/4, 2/4, 3/4, tip)
        opp_n2_x = float(obs[33])
        opp_n2_y = float(obs[34])
        opp_n2_z = float(obs[35])
        opp_tip_x = float(obs[39])
        opp_tip_y = float(obs[40])
        opp_tip_z = float(obs[41])

        opp_tip_vz = (opp_tip_z - self._opp_tip_prev_z) * 60.0
        self._opp_tip_prev_z = opp_tip_z
        self._opp_tip_prev_y = opp_tip_y

        row = float(obs[43])
        clock_norm = float(obs[45])
        score_diff = float(obs[46]) * 15.0
        phase = int(round(float(obs[47]) * 4.0))

        # Detect phrase reset (EnGarde / Active transition after TouchScored or Halt)
        if phase != self._last_phase:
            if phase in (0, 1):
                if abs(score_diff - self._prev_score_diff) < 1e-4:
                    self._consec_halted += 1
                else:
                    if score_diff < self._prev_score_diff - 0.5:
                        self._consec_losses += 1
                    else:
                        self._consec_losses = 0
                    self._consec_halted = 0
                self._prev_score_diff = score_diff
                self._plan_phrase()
            self._last_phase = phase
        self._exchange_tick += 1

        # Exact zero-planting reversal tracker: mirror fencer.rs REVERSAL_MEMORY_SECS on active steps/lunges/recoveries!
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if my_vx > 0.005:
                self._adv_mem = max(self._adv_mem, 18)
            elif my_vx < -0.005:
                self._ret_mem = max(self._ret_mem, 18)
        elif my_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE):
            self._adv_mem = max(self._adv_mem, 18)
        elif my_fw == _ST_RECOVERING:
            self._ret_mem = max(self._ret_mem, 18)

        # Dynamic peak-velocity lunge measure: NEVER lunge early into LungeHold at 1.96 m!
        # In Simultaneous (row == 0), keep marching with 1-tick reactive disengage down to 1.92 m!
        if abs(row) < 0.25:
            lunge_measure = 1.92
        elif opp_vx > 0.20:
            lunge_measure = 1.94  # Tighter against active retreaters so we NEVER fall short!
        elif opp_vx >= -0.25:
            lunge_measure = 2.02
        else:
            lunge_measure = 2.08
        if opp_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD):
            lunge_measure = max(lunge_measure, 2.12)
        # Track lunge durations for dynamic torso hip-drop tracking
        if my_fw == _ST_LUNGE_DRIVE:
            self._my_lunge_ticks += 1
        else:
            self._my_lunge_ticks = 0
        if opp_fw == _ST_LUNGE_DRIVE:
            self._opp_lunge_ticks += 1
        else:
            self._opp_lunge_ticks = 0

        # Track Right-of-Way transitions
        gained_row = (self._prev_row <= -0.5 and row >= 0.5)
        lost_row = (self._prev_row >= 0.5 and row <= -0.5)
        if abs(row - self._prev_row) > 0.25:
            self._row_age = 0
        else:
            self._row_age += 1

        # Online opponent profiling
        if self._exchange_tick <= 32:
            rushing = 1.0 if (opp_vx < -0.55 and opp_arm > 0.42) else 0.0
            self._opp_rush_ema = 0.96 * self._opp_rush_ema + 0.04 * rushing
        pil_like = 1.0 if (opp_arm >= 0.80 and abs(opp_vx) < 0.45 and opp_fw != _ST_LUNGE_DRIVE) else 0.0
        self._opp_pil_ema = 0.98 * self._opp_pil_ema + 0.02 * pil_like
        if opp_fw == _ST_LUNGE_DRIVE and self._opp_prev_fw != _ST_LUNGE_DRIVE:
            self._opp_lunge_ema = 0.85 * self._opp_lunge_ema + 0.15
        else:
            self._opp_lunge_ema *= 0.997
        if lost_row and dist < 2.38:
            self._opp_parry_ema = 0.80 * self._opp_parry_ema + 0.20
        else:
            self._opp_parry_ema *= 0.998
        self._opp_quarte_ema = 0.98 * self._opp_quarte_ema + 0.02 * (1.0 if opp_line == _LINE_QUARTE else 0.0)
        passive_now = 1.0 if ((abs(opp_vx) < 0.25 and opp_arm < 0.55 and opp_fw == _ST_EN_GARDE) or opp_vx > 0.15) else 0.0
        self._opp_passive_ema = 0.96 * self._opp_passive_ema + 0.04 * passive_now

        self._opp_prev_fw = opp_fw
        self._prev_row = row

        # =====================================================================
        # PRIORITY 1: LungeHold Recovery & Close-Quarters Infighting (< 1.48 m)
        # =====================================================================
        if my_fw == _ST_LUNGE_HOLD:
            # Recover immediately; if opponent parried us (row <= -0.5), pull arm to neutral to counter-parry!
            if row <= -0.5:
                pl = _LINE_QUARTE if opp_n2_z < 0.02 else _LINE_SIXTE
                p_b = _clamp(math.atan2(opp_n2_y, max(opp_n2_x, 0.24)) / _MAX_WRIST, -0.40, 0.30)
                return self._emit(_FW_RECOVER, _ARM_NEUTRAL, pl, p_b, 0.0, my_pos, my_vx, 0.34)
            p, y = self._aim_torso(self._attack_line, my_fw, my_arm, dist, opp_fw)
            return self._emit(_FW_RECOVER, _ARM_EXTEND, self._attack_line, p, y, my_pos, my_vx, 0.28)

        # PRIORITY 1B: Active LungeDrive / Flèche Torso-Lock!
        # Never let a beat/feint branch pull our wrist off-target mid-lunge!
        if my_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE) and row >= -0.25:
            p, y = self._aim_torso(self._attack_line, my_fw, my_arm, dist, opp_fw, z_offset=-0.01, keep_cone=True)
            return self._emit(_FW_ADVANCE, _ARM_EXTEND, self._attack_line, p, y, my_pos, my_vx, 0.34)

        if dist < 1.48:
            # Cramped infighting: retract arm to pull tip back onto torso lamé (avoiding off-target arm/mask!)
            if row <= -0.5:
                return self._parry_command(dist, my_pos, my_vx, my_line, opp_fw, opp_line, opp_n2_x, opp_n2_y, opp_n2_z, opp_tip_x, True)
            inf_line = _LINE_QUARTE if opp_tip_z > 0.0 else _LINE_SIXTE
            p, y = self._aim_torso(inf_line, my_fw, my_arm, dist, opp_fw, z_offset=-0.01)
            return self._emit(_FW_IDLE, _ARM_RETRACT, inf_line, p, y, my_pos, my_vx, 0.34)

        # =====================================================================
        # PRIORITY 2: RoW Flip Triggers (Riposte / Counter-Parry)
        # =====================================================================
        if gained_row:
            self._riposte_timer = 34
            self._parry_stage = 0
            self._counter_parry_timer = 0
            self._beat_stage = 0
            # Direct Riposte: stay in the SAME high line that won the parry (keeps opposition & avoids crossing back into opp's forte!)
            self._riposte_line = my_line if my_line in (_LINE_QUARTE, _LINE_SIXTE) else _LINE_QUARTE

        if lost_row and dist < 2.40:
            self._counter_parry_timer = 18
            self._parry_stage = 0
            self._riposte_timer = 0

        # Active Counter-Parry when our attack/riposte just got parried!
        if self._counter_parry_timer > 0 and row <= -0.5:
            return self._parry_command(dist, my_pos, my_vx, my_line, opp_fw, opp_line, opp_n2_x, opp_n2_y, opp_n2_z, opp_tip_x, True)

        # Active Direct Riposte / Counter-Riposte (we just won RoW via Parry or Attack-No!)
        if row >= 0.5 and self._riposte_timer > 0:
            rip_line = self._riposte_line
            self._attack_line = rip_line
            z_off = -0.02 if rip_line == _LINE_QUARTE else 0.01
            p, y = self._aim_torso(rip_line, my_fw, my_arm, dist, opp_fw, z_offset=z_off)
            if dist < lunge_measure and my_fw not in (_ST_LUNGE_DRIVE, _ST_RECOVERING):
                return self._emit(_FW_LUNGE, _ARM_EXTEND, rip_line, p, y, my_pos, my_vx, 0.36)
            return self._emit(_FW_ADVANCE, _ARM_EXTEND, rip_line, p, y, my_pos, my_vx, 0.32)

        # =====================================================================
        # PRIORITY 3: Opponent Holds Right-of-Way (row <= -0.5)
        # =====================================================================
        if row <= -0.5:
            # 3A. Opponent holds Point-in-Line (extended & stationary EnGarde outside 2.05 m) -> FORTE BEAT-ATTACK!
            opp_is_pil = (opp_arm >= 0.78) and (opp_vx >= -0.45) and (opp_fw == _ST_EN_GARDE) and (dist > 2.05)
            if opp_is_pil:
                self._parry_stage = 0
                p_b = _clamp(math.atan2(opp_n2_y, max(opp_n2_x, 0.25)) / _MAX_WRIST, -0.40, 0.35)
                if dist > 2.48:
                    # Approach with ARM_NEUTRAL (protecting our blade) set on opposite side of PiL
                    prep = _LINE_SIXTE if opp_n2_z <= 0.0 else _LINE_QUARTE
                    self._beat_line = _LINE_QUARTE if prep == _LINE_SIXTE else _LINE_SIXTE
                    return self._emit(_FW_ADVANCE, _ARM_NEUTRAL, prep, p_b, 0.0, my_pos, my_vx, 0.24)
                # Inside 2.48 m: sharp forte beat across opponent's PiL foible!
                beat_line = _LINE_QUARTE if opp_n2_z < 0.02 else _LINE_SIXTE
                yaw_b = -0.14 if beat_line == _LINE_QUARTE else 0.14
                return self._emit(_FW_ADVANCE, _ARM_NEUTRAL, beat_line, p_b, yaw_b, my_pos, my_vx, 0.40)

            # 3B. Pull-Short Attack-No Reprise vs deep lunger (when in Pull-Short gear & safe to retreat)
            can_pull = (
                (self._open_gear == 3 or (self._opp_lunge_ema > 0.16 and self._phrase_idx % 2 == 1))
                and opp_fw == _ST_LUNGE_DRIVE
                and dist > 1.88
                and my_pos > -5.20
                and self._adv_mem == 0
                and my_vx <= 0.05
            )
            if can_pull:
                self._pull_short_timer = 10
                p, y = self._aim_torso(_LINE_SIXTE, my_fw, my_arm, dist, opp_fw)
                return self._emit(_FW_RETREAT, _ARM_NEUTRAL, _LINE_SIXTE, p, y, my_pos, my_vx, 0.24)

            # 3C. True Cross-Line Forte Parry-Riposte against opponent's attack!
            return self._parry_command(dist, my_pos, my_vx, my_line, opp_fw, opp_line, opp_n2_x, opp_n2_y, opp_n2_z, opp_tip_x, False)

        # =====================================================================
        # PRIORITY 4: We Hold Right-of-Way (row >= 0.5) -> Compound Feint-Disengage March!
        # =====================================================================
        if row >= 0.5:
            self._parry_stage = 0

            # Stage 1: Controlled broken-tempo reactive-disengage march outside peak lunge measure
            if dist > lunge_measure:
                # 1-Tick Reactive Disengage: if defender moves into our line inside 2.85 m, IMMEDIATELY evade!
                if dist < 2.85 and self._feint_line == opp_line:
                    self._feint_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
                    self._feint_timer = 10
                elif self._feint_timer == 0:
                    # Present feint in the line opponent is NOT currently guarding to force a parry sweep
                    self._feint_line = _LINE_QUARTE if opp_line != _LINE_QUARTE else _LINE_SIXTE
                    self._feint_timer = 12
                p, y = self._aim_torso(self._feint_line, my_fw, my_arm, dist, opp_fw, z_offset=-0.01, keep_cone=True)
                # Never pause inside 2.65 m or against an actively retreating opponent (deny d=2.34 m parry timing!)
                phase_mod = self._exchange_tick % self._march_period
                fw = _FW_ADVANCE if (dist < 2.65 or opp_vx > 0.15 or phase_mod < (self._march_period - 2)) else _FW_IDLE
                return self._emit(fw, _ARM_EXTEND, self._feint_line, p, y, my_pos, my_vx, 0.30)

            # Stage 2: Anti-Parry Disengage Finish onto clean Torso Lamé!
            finish_line, z_off, y_bias = self._choose_open_finish_line(opp_line, opp_tip_z, opp_tip_vz)
            self._attack_line = finish_line
            p, y = self._aim_torso(finish_line, my_fw, my_arm, dist, opp_fw, z_offset=z_off, y_bias=y_bias, keep_cone=True)
            if my_fw not in (_ST_LUNGE_DRIVE, _ST_RECOVERING):
                # Mix occasional explosive Flèche inside 1.94 m against parriers
                use_fleche = (dist < 1.94) and (self._phrase_idx % 4 == 3)
                fw = _FW_FLECHE if use_fleche else _FW_LUNGE
                return self._emit(fw, _ARM_EXTEND, finish_line, p, y, my_pos, my_vx, 0.36)
            return self._emit(_FW_ADVANCE, _ARM_EXTEND, finish_line, p, y, my_pos, my_vx, 0.30)

        # =====================================================================
        # PRIORITY 5: Neutral / Simultaneous RoW (row == 0.0)
        # =====================================================================
        # 5A. Immediate Attack-No Reprise if opponent just finished a lunge short!
        if opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING) and dist < 2.55:
            rep_line, z_off, y_bias = self._choose_open_finish_line(opp_line, opp_tip_z, opp_tip_vz)
            self._attack_line = rep_line
            p, y = self._aim_torso(rep_line, my_fw, my_arm, dist, opp_fw, z_offset=z_off, y_bias=y_bias)
            fw = _FW_LUNGE if (dist < lunge_measure and my_fw not in (_ST_LUNGE_DRIVE, _ST_RECOVERING)) else _FW_ADVANCE
            return self._emit(fw, _ARM_EXTEND, rep_line, p, y, my_pos, my_vx, 0.34)

        # 5B. Stagnation / Trailing-Clock Breaker (never freeze in a passive standoff!)
        stagnant = (self._exchange_tick > 120) or (score_diff < 0.0 and clock_norm < 0.30)

        # 5C. Opening patience when in PARRY_RIPOSTE or PULL_SHORT gear (avoids tick-0 Simultaneous!)
        if not stagnant and self._open_gear in (1, 3) and self._exchange_tick < self._open_delay + 12:
            if dist < 2.35 and opp_arm > 0.50:
                return self._parry_command(dist, my_pos, my_vx, my_line, opp_fw, opp_line, opp_n2_x, opp_n2_y, opp_n2_z, opp_tip_x, False)
            prep_line = _LINE_SIXTE if opp_n2_z <= 0.02 else _LINE_QUARTE
            p, y = self._aim_torso(prep_line, my_fw, my_arm, dist, opp_fw)
            return self._emit(_FW_IDLE, _ARM_NEUTRAL, prep_line, p, y, my_pos, my_vx, 0.22)

        # 5D. Simultaneous / Extended Guard Breaker -> 1-Tick Reactive Disengage March!
        # NEVER lunge early or drop arm to ARM_NEUTRAL during Simultaneous march!
        if opp_arm >= 0.65 and dist < 2.65:
            if dist < lunge_measure and my_arm >= 0.55 and my_fw not in (_ST_LUNGE_DRIVE, _ST_RECOVERING):
                finish_line, z_off, y_bias = self._choose_open_finish_line(opp_line, opp_tip_z, opp_tip_vz)
                self._attack_line = finish_line
                p, y = self._aim_torso(finish_line, my_fw, my_arm, dist, opp_fw, z_offset=z_off, y_bias=y_bias)
                return self._emit(_FW_LUNGE, _ARM_EXTEND, finish_line, p, y, my_pos, my_vx, 0.36)
            # Evade opp_line in 1 tick while keeping ARM_EXTEND aimed dead-center torso!
            evade_line = _LINE_SIXTE if opp_line == _LINE_QUARTE else _LINE_QUARTE
            self._attack_line = evade_line
            p, y = self._aim_torso(evade_line, my_fw, my_arm, dist, opp_fw, z_offset=-0.01, keep_cone=True)
            return self._emit(_FW_ADVANCE, _ARM_EXTEND, evade_line, p, y, my_pos, my_vx, 0.34)

        # 5E. Clean Initiative Claim (Compound Feint-Disengage March)
        if self._exchange_tick < self._open_delay and not stagnant:
            p, y = self._aim_torso(self._feint_line, my_fw, my_arm, dist, opp_fw)
            return self._emit(_FW_IDLE, _ARM_NEUTRAL, self._feint_line, p, y, my_pos, my_vx, 0.22)

        line = self._feint_line
        p, y = self._aim_torso(line, my_fw, my_arm, dist, opp_fw, z_offset=-0.01, keep_cone=True)
        if dist < lunge_measure and my_fw not in (_ST_LUNGE_DRIVE, _ST_RECOVERING):
            finish_line, z_off, y_bias = self._choose_open_finish_line(opp_line, opp_tip_z, opp_tip_vz)
            self._attack_line = finish_line
            p, y = self._aim_torso(finish_line, my_fw, my_arm, dist, opp_fw, z_offset=z_off, y_bias=y_bias)
            return self._emit(_FW_LUNGE, _ARM_EXTEND, finish_line, p, y, my_pos, my_vx, 0.34)
        return self._emit(_FW_ADVANCE, _ARM_EXTEND, line, p, y, my_pos, my_vx, 0.28)
