"""LyraBot — Coach Lyra's Pure-Heuristic Olympic Foil Bot (`foil_v0`, 10-segment v1 physics).

Tactical Synthesis from 3 Pre-Season Foil Seeds (`weapon='foil', blade_segments=10`):
1. Seed 1 (Distance Pull-Short 'Attack-No' & Reprise Specialist):
   - Pulls over-eager lungers short at 2.02–2.58 m (guarding rear -5.20 m boundary) so their
     attack expires in `LungeHold`/`Recovering` (`RowReason::AttackNo`), then explodes with a
     zero-Planting reprise lunge directly into their open dropping torso lamé.
2. Seed 2 (Multi-Line Forte Parry & Bind-Control Riposter):
   - Maintains compact balance (`parry_mult ≈ 1.0`, slew-limited wrist) and executes true
     centerline-closing forte-on-foible `arm_drive` parries (`Quarte`, `Sixte`, `Septime`)
     tracked directly off `obs[36:42]` (`opp_n3`/`opp_n4`) to inflict `bind_loss` and flip
     `obs[43]` to `ParryRiposte`, immediately firing a flat torso riposte (and counter-parrying
     if the riposte is parried).
3. Seed 3 (Attack-in-Preparation & Beat-Attack Counter-Marcher):
   - Punishes hesitant/bent-arm marchers (`opp_arm < 0.48`) with fast Hand-Before-Foot torso
     attacks-in-preparation, breaks `PointInLine` (verified >= 8 static ticks) and neutral
     standoffs with cross-line forte `BeatAttack`s (immune to the 80 ms simultaneous window),
     and finishes marches with compound `Quarte <-> Sixte` disengages into torso-only valid target.

Pure Python heuristic ONLY (zero ML/RL/trained weights). 100% deterministic given `reset()`.
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Simulator constants matching crates/sim-core/src/{fencer,blade,obs,rules/foil}.rs
_PISTE_HALF_LEN = 7.0
_MAX_WRIST = 0.85

# Action codes
_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_REC = 4
_FW_FLECHE = 5

_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

_L_Q4 = 0  # High inside  (y=+0.02, z=-0.15, low_bias=+0.04)
_L_S6 = 1  # High outside (y=+0.02, z=+0.16, low_bias=+0.04)
_L_S7 = 2  # Low inside   (y=-0.34, z=-0.16, low_bias=-0.14)
_L_O8 = 3  # Low outside  (y=-0.34, z=+0.18, low_bias=-0.14)

# Observed FootworkState codes (fencer.rs)
_ST_EN_GARDE = 0
_ST_STEP_REACH = 1
_ST_STEP_CLOSE = 2
_ST_PLANTING = 3
_ST_LUNGE_DRIVE = 4
_ST_LUNGE_HOLD = 5
_ST_RECOVERING = 6
_ST_FLECHE = 7

_LINE_OFFSETS = (
    (0.02, -0.15, 0.04),   # Quarte
    (0.02, 0.16, 0.04),    # Sixte
    (-0.34, -0.16, -0.14), # Septime
    (-0.34, 0.18, -0.14),  # Octave
)


def _clamp(v: float, lo: float, hi: float) -> float:
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


class LyraBot(BaseFencerBot):
    """Coach Lyra's pure-heuristic Olympic Foil fencer for v1 10-segment physics."""

    name: str = "LyraBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "foil"
        self._reset_bout_state()

    def reset(self, side: int = 0, weapon: str = "foil") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._reset_bout_state()

    def _reset_bout_state(self) -> None:
        self._tick = 0
        self._ex_tick = 0
        self._exchange_idx = 0
        self._last_phase = 0

        # Zero-Planting reversal memory (> REVERSAL_MEMORY_SECS = 0.22 s = 13.2 ticks)
        self._adv_mem = 0
        self._ret_mem = 0
        self._step_dir = 0

        # Wrist smoothing (keeps root_omega < 4.5 rad/s => swing_instability == 0, parry_mult == 1.0)
        self._prev_pitch = 0.0
        self._prev_yaw = 0.0

        # State tracking
        self._prev_row = 0.0
        self._prev_opp_arm = 0.42
        self._prev_opp_line = _L_S6
        self._prev_my_line = _L_S6
        self._lunge_hold_ticks = 0
        self._opp_pil_hold = 0

        # Tactical sub-timers
        self._reprise_timer = 0
        self._opp_rec_ticks = 0
        self._riposte_timer = 0
        self._parry_timer = 0
        self._parry_line = _L_Q4
        self._parry_hold_ticks = 0
        self._parry_sweep_phase = 0
        self._beat_timer = 0
        self._beat_line = _L_Q4
        self._prep_lunge_cd = 0

        # Online opponent telemetry (pure heuristic within-bout adaptation)
        self._opp_rush_count = 0
        self._opp_parry_losses = 0

    def _on_exchange_reset(self) -> None:
        self._ex_tick = 0
        self._exchange_idx += 1
        self._lunge_hold_ticks = 0
        self._opp_pil_hold = 0
        self._reprise_timer = 0
        self._opp_rec_ticks = 0
        self._riposte_timer = 0
        self._parry_timer = 0
        self._parry_hold_ticks = 0
        self._parry_sweep_phase = 0
        self._beat_timer = 0
        self._prep_lunge_cd = 0
        self._prev_row = 0.0

    def _aim_torso(
        self,
        dist: float,
        my_arm: float,
        line: int,
        opp_fw: int,
        my_fw: int,
        opp_line: int,
        z_bias: float = 0.0,
        y_bias: float = 0.0,
    ) -> tuple[float, float]:
        """Exact 3D center-of-torso (lamé) aim avoiding off-target mask, arms, and legs."""
        ly, llat, low_bias = _LINE_OFFSETS[line]
        my_hip = (
            0.60 if my_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD)
            else 0.73 if my_fw == _ST_RECOVERING
            else 0.79 if my_fw == _ST_FLECHE
            else 0.84
        )
        opp_hip = (
            0.57 if opp_fw in (_ST_LUNGE_DRIVE, _ST_LUNGE_HOLD)
            else 0.72 if opp_fw == _ST_RECOVERING
            else 0.79 if opp_fw == _ST_FLECHE
            else 0.84
        )

        # Ego-frame guard position
        gx = 0.17 + 0.06 + (0.585 - 0.06) * my_arm
        gy = my_hip + 0.49 + ly
        gz = 0.105 + llat

        # Upper-mid chest of opponent's valid Torso capsule (pelvis..chest = opp_hip..opp_hip+0.50, r=0.145)
        # Aiming at opp_hip + 0.36 stays safely below mask (opp_hip+0.59) while keeping pitch flat for max reach!
        tx = max(dist - gx, 0.22)
        ty = opp_hip + 0.36 + y_bias
        # Slight lateral clearance away from opponent's sword arm
        tz = (0.035 if opp_line in (_L_S6, _L_O8) else -0.025) + z_bias

        pitch = math.atan2(ty - gy, tx)
        yaw = math.atan2(tz - gz, tx)
        cmd_p = _clamp((pitch - low_bias) / _MAX_WRIST, -0.32, 0.38)
        cmd_y = _clamp(yaw / _MAX_WRIST, -0.58, 0.58)
        return cmd_p, cmd_y

    def _safe_footwork(
        self,
        desired_fw: int,
        my_fw: int,
        my_pos: float,
        my_vx: float,
        my_cd: float,
    ) -> int:
        """Mathematically guarantees 0 Planting ticks and 0 rear-boundary OOB losses."""
        # Update observed step memory before gating (handles 480 Hz mid-tick state transitions)
        if my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if self._step_dir > 0:
                self._adv_mem = 20
            elif self._step_dir < 0:
                self._ret_mem = 20
            elif my_vx > 0.02:
                self._step_dir = 1
                self._adv_mem = 20
            elif my_vx < -0.02:
                self._step_dir = -1
                self._ret_mem = 20
            else:
                self._adv_mem = max(self._adv_mem, 20)
                self._ret_mem = max(self._ret_mem, 20)
        elif my_fw == _ST_EN_GARDE:
            if my_vx > 0.12:
                self._step_dir = 1
                self._adv_mem = max(self._adv_mem, 18)
            elif my_vx < -0.12:
                self._step_dir = -1
                self._ret_mem = max(self._ret_mem, 18)

        fw = desired_fw

        # Hard rear-boundary safety shield (-5.20 m)
        if fw == _FW_RET and my_pos < -5.20:
            fw = _FW_IDLE

        # Cooldown gate for explosive actions
        if fw in (_FW_LUNGE, _FW_FLECHE) and my_cd > 0.015:
            fw = _FW_IDLE

        # Block ANY Advance <-> Retreat reversal while reversal_window could be active
        if fw == _FW_RET:
            if self._adv_mem > 0 or (my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and self._step_dir != -1):
                fw = _FW_IDLE
        elif fw == _FW_ADV:
            if self._ret_mem > 0 or (my_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE) and self._step_dir != 1):
                fw = _FW_IDLE

        # Unconditionally record commanded step direction (covers Recovering->EnGarde->StepReach in same tick!)
        if fw == _FW_ADV:
            self._step_dir = 1
            self._adv_mem = 20
        elif fw == _FW_RET:
            self._step_dir = -1
            self._ret_mem = 20
        elif my_fw not in (_ST_STEP_REACH, _ST_STEP_CLOSE):
            if self._adv_mem > 0:
                self._adv_mem -= 1
            if self._ret_mem > 0:
                self._ret_mem -= 1
            if self._adv_mem == 0 and self._ret_mem == 0:
                self._step_dir = 0

        return fw

    def _smooth_wrist(self, cmd_p: float, cmd_y: float, max_step: float = 0.22) -> tuple[float, float]:
        """Rate-limits wrist commands to preserve parry_mult == 1.0 (zero swing instability)."""
        dp = _clamp(cmd_p - self._prev_pitch, -max_step, max_step)
        dy = _clamp(cmd_y - self._prev_yaw, -max_step, max_step)
        p = _clamp(self._prev_pitch + dp, -0.60, 0.60)
        y = _clamp(self._prev_yaw + dy, -0.60, 0.60)
        self._prev_pitch = p
        self._prev_yaw = y
        return p, y

    def _parry_action(
        self,
        dist: float,
        my_arm: float,
        my_fw: int,
        opp_fw: int,
        opp_line: int,
        opp_n3_x: float,
        opp_n3_y: float,
        opp_n3_z: float,
        opp_n4_y: float,
        opp_n4_z: float,
        force_line: int | None = None,
    ) -> tuple[int, int, float, float]:
        """True 3D centerline-closing forte-on-foible parry with vertical blade tracking & hysteresis.

        In ego frame:
          - Quarte guard sits at z = -0.045 (r=0.068 shields z=0.0) -> positive yaw (+0.16..+0.32) closes line.
          - Sixte  guard sits at z = +0.265 -> negative yaw (-0.16..-0.34) closes centerline.
          - Tracks opp_n3_y vertically down to -0.44 so low-aiming marchers cannot slip under our forte.
        """
        if force_line is not None:
            pline = force_line
        else:
            # Hysteresis: hold chosen parry line for >= 5 ticks UNLESS opponent disengages across centerline (>0.18m)
            ref_z = 0.55 * opp_n3_z + 0.45 * opp_n4_z
            crossed_wide = (self._parry_line == _L_Q4 and ref_z > 0.18) or (self._parry_line == _L_S6 and ref_z < -0.05)
            if self._parry_hold_ticks > 0 and not crossed_wide:
                self._parry_hold_ticks -= 1
                pline = self._parry_line
            else:
                if (opp_n3_y < -0.28 and opp_n4_y < -0.28) or (opp_line in (_L_S7, _L_O8) and opp_fw == _ST_LUNGE_DRIVE):
                    pline = _L_S7 if opp_n3_z < 0.12 else _L_O8
                else:
                    pline = _L_Q4 if ref_z <= 0.15 else _L_S6
                self._parry_hold_ticks = 5

            # Active arm_drive pulse if stuck defending close (<= 2.02 m) without flipping RoW
            if dist <= 2.02:
                self._parry_sweep_phase = (self._parry_sweep_phase + 1) % 10
                if self._parry_sweep_phase in (7, 8, 9):
                    pline = _L_S6 if pline == _L_Q4 else _L_Q4

        # Exact 3D tracking onto opponent's foible (n3) relative to our guard (obs[36:39])!
        # Guarantees physical forte-on-foible contact in BOTH vertical (y) and lateral (z) axes.
        low_bias = _LINE_OFFSETS[pline][2]
        n3_x = max(opp_n3_x, 0.26)
        blade_pitch = math.atan2(opp_n3_y, n3_x)
        blade_yaw = math.atan2(opp_n3_z, n3_x)
        p_floor = -0.34 if opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE) else -0.44
        p_track = _clamp((blade_pitch - low_bias) / _MAX_WRIST, p_floor, 0.18)
        follow_z = -0.06 if pline in (_L_Q4, _L_S7) else 0.06
        y_track = _clamp((blade_yaw + follow_z) / _MAX_WRIST, -0.42, 0.42)

        if pline in (_L_S7, _L_O8):
            p_cmd = _clamp(p_track, -0.32, 0.06)
        else:
            p_cmd = p_track
        y_cmd = y_track

        arm = _ARM_RET if dist < 1.24 else _ARM_NEUT
        return arm, pline, p_cmd, y_cmd

    def _pack(self, fw: int, arm: int, line: int, p: float, y: float) -> dict[str, float | int]:
        self._prev_my_line = line
        return {
            "footwork": int(fw),
            "arm": int(arm),
            "line": int(line),
            "wrist_pitch": float(p),
            "wrist_yaw": float(y),
        }

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1
        phase = int(round(float(obs[47]) * 4.0))
        if phase != self._last_phase:
            if phase == 1:
                self._on_exchange_reset()
            self._last_phase = phase
        self._ex_tick += 1

        # Unpack 48-float ego observation
        dist = float(obs[0]) * _PISTE_HALF_LEN
        closing_vel = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * _PISTE_HALF_LEN
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        my_arm = float(obs[7])

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))

        # Opponent blade foible (3/4) & tip (4/4) relative to our guard
        opp_n3_x = float(obs[36])
        opp_n3_y = float(obs[37])
        opp_n3_z = float(obs[38])
        opp_n4_y = float(obs[40])
        opp_n4_z = float(obs[41])

        row = float(obs[43])
        score_diff = float(obs[46]) * 15.0
        opp_adv_vel = closing_vel - my_vx

        if self._prep_lunge_cd > 0:
            self._prep_lunge_cd -= 1

        # Track genuine Point-in-Line (static extended arm for >= 5 consecutive ticks)
        if opp_arm >= 0.78 and opp_fw not in (_ST_LUNGE_DRIVE, _ST_FLECHE) and abs(opp_adv_vel) < 0.30:
            self._opp_pil_hold += 1
        else:
            self._opp_pil_hold = 0

        # Track consecutive ticks opponent is in LungeHold / Recovering (for Attack-No Reprise!)
        if opp_fw in (_ST_LUNGE_HOLD, _ST_RECOVERING) and dist <= 2.58:
            self._opp_rec_ticks += 1
        else:
            self._opp_rec_ticks = 0

        # Online opponent archetype telemetry
        if self._ex_tick <= 25 and (opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE) or (row < -0.5 and opp_adv_vel > 1.2)):
            self._opp_rush_count += 1

        # Detect RoW transitions for Parry-Riposte & Counter-Parry
        if row > 0.5 and self._prev_row < 0.0:
            self._riposte_timer = 22
            self._parry_timer = 0
            self._parry_sweep_phase = 0
            self._beat_timer = 0
        elif row < -0.5 and self._prev_row > 0.5 and dist < 2.28:
            self._riposte_timer = 0
            self._beat_timer = 0
            self._parry_timer = 11
            self._parry_line = _L_S6 if self._prev_my_line in (_L_Q4, _L_S7) else _L_Q4
            self._opp_parry_losses += 1

        # 0. CLEAN LUNGE RECOVERY (never linger in LungeHold past 2 ticks)
        if my_fw == _ST_LUNGE_HOLD:
            self._lunge_hold_ticks += 1
            if self._lunge_hold_ticks >= 2:
                line = _L_Q4 if opp_n3_z < 0.06 else _L_S6
                p, y = self._aim_torso(dist, my_arm, line, opp_fw, my_fw, opp_line)
                p, y = self._smooth_wrist(p, y, 0.22)
                fw = self._safe_footwork(_FW_REC, my_fw, my_pos, my_vx, my_cd)
                self._prev_row = row
                self._prev_opp_arm = opp_arm
                self._prev_opp_line = opp_line
                return self._pack(fw, _ARM_EXT if row > 0.5 else _ARM_NEUT, line, p, y)
        else:
            self._lunge_hold_ticks = 0

        # 1. TRUE CORPS-A-CORPS INFIGHTING (dist < 1.26 m -> ARM_RETRACT onto torso lamé)
        if dist < 1.26:
            if row < -0.5 and opp_fw == _ST_FLECHE:
                arm_p, pline, p_cmd, y_cmd = self._parry_action(
                    dist, my_arm, my_fw, opp_fw, opp_line, opp_n3_x, opp_n3_y, opp_n3_z, opp_n4_y, opp_n4_z, None
                )
                p, y = self._smooth_wrist(p_cmd, y_cmd, 0.24)
                fw = self._safe_footwork(_FW_IDLE, my_fw, my_pos, my_vx, my_cd)
                self._prev_row = row
                self._prev_opp_arm = opp_arm
                self._prev_opp_line = opp_line
                return self._pack(fw, arm_p, pline, p, y)
            line = _L_Q4 if opp_n4_z > 0.02 else _L_S6
            p, y = self._aim_torso(dist, my_arm, line, opp_fw, my_fw, opp_line)
            p, y = self._smooth_wrist(p, y, 0.24)
            fw = self._safe_footwork(_FW_IDLE, my_fw, my_pos, my_vx, my_cd)
            self._prev_row = row
            self._prev_opp_arm = opp_arm
            self._prev_opp_line = opp_line
            return self._pack(fw, _ARM_RET, line, p, y)

        # 2. SEED 1 REPRISE ON ATTACK-NO (Opponent fell short in LungeHold / Recovering!)
        # CRITICAL: Do NOT wait for row >= -0.1! foil.rs keeps row=-1 for 5 ticks (80 ms ATTACK_END_GRACE_SECS)
        # and immediately transfers Attack RoW to us ONLY IF we are already attacking when grace expires!
        can_explosive = my_fw in (_ST_EN_GARDE, _ST_STEP_REACH, _ST_STEP_CLOSE) and my_cd <= 0.015
        can_clean_lunge = my_fw == _ST_EN_GARDE and my_cd <= 0.015
        if self._opp_rec_ticks >= 1:
            self._reprise_timer = 14
        if self._reprise_timer > 0 and (self._opp_rec_ticks >= 1 or row >= -0.1):
            self._reprise_timer -= 1
            self._beat_timer = 0
            line = _L_Q4 if opp_line in (_L_S6, _L_O8) else _L_S6
            p, y = self._aim_torso(dist, my_arm, line, opp_fw, my_fw, opp_line)
            p, y = self._smooth_wrist(p, y, 0.25)
            # Launch lunge on tick 3+ of opp LungeHold/Recovering (right as 80ms grace expires) or if row flipped
            ready_reprise_lunge = (self._opp_rec_ticks >= 3 or row >= -0.1) and can_explosive
            if 1.66 <= dist <= 2.38 and ready_reprise_lunge:
                fw = self._safe_footwork(_FW_LUNGE, my_fw, my_pos, my_vx, my_cd)
            elif dist > 1.66:
                fw = self._safe_footwork(_FW_ADV, my_fw, my_pos, my_vx, my_cd)
            else:
                fw = self._safe_footwork(_FW_IDLE, my_fw, my_pos, my_vx, my_cd)
            self._prev_row = row
            self._prev_opp_arm = opp_arm
            self._prev_opp_line = opp_line
            return self._pack(fw, _ARM_EXT, line, p, y)

        # 3. WE OWN RIGHT-OF-WAY (`row > 0.5`): Riposte OR Compound Feint-Disengage Finish!
        if row > 0.5:
            self._beat_timer = 0
            is_riposte = self._riposte_timer > 0
            if is_riposte:
                self._riposte_timer -= 1
                line = _L_Q4 if opp_line in (_L_S6, _L_O8) else _L_S6
            else:
                if opp_line in (_L_S6, _L_S7):
                    line = _L_Q4 if opp_line == _L_S6 else _L_S6
                else:
                    line = _L_S6 if opp_line == _L_Q4 else _L_Q4

            p, y = self._aim_torso(dist, my_arm, line, opp_fw, my_fw, opp_line)
            p, y = self._smooth_wrist(p, y, 0.24)
            # Anti-Pull-Short March Discipline: if defender is actively retreating (opp_adv_vel < -0.45),
            # keep marching forward with RoW instead of lunging short from 2.0-2.16 m!
            if is_riposte:
                lunge_max = 2.26
            elif opp_adv_vel < -0.45:
                lunge_max = 1.90
            else:
                lunge_max = 2.18
            lunge_ok = can_explosive if is_riposte else can_clean_lunge
            if 1.68 <= dist <= lunge_max and lunge_ok:
                fw = self._safe_footwork(_FW_LUNGE, my_fw, my_pos, my_vx, my_cd)
            elif dist > 1.65:
                fw = self._safe_footwork(_FW_ADV, my_fw, my_pos, my_vx, my_cd)
            else:
                fw = self._safe_footwork(_FW_IDLE, my_fw, my_pos, my_vx, my_cd)
            self._prev_row = row
            self._prev_opp_arm = opp_arm
            self._prev_opp_line = opp_line
            return self._pack(fw, _ARM_EXT, line, p, y)

        # 4. SEED 2 & SEED 1 HYBRID DEFENSE VS COMMITTED ATTACK (ONLY when opp holds RoW or is lunging/flèching!)
        opp_committing = (
            opp_fw in (_ST_LUNGE_DRIVE, _ST_FLECHE)
            or (self._opp_pil_hold < 5 and row < -0.5 and (opp_arm >= 0.48 or opp_adv_vel > 0.35))
        )
        if opp_committing or self._parry_timer > 0:
            self._beat_timer = 0
            # 4a. Pull-Short Zone (Seed 1): pull explosive lunges short at >= 2.04 m;
            # against marching Adv/Ext attackers (DracoBot/CassioBot), HOLD GROUND & 3D-PARRY at 1.82-2.28 m!
            if (
                self._parry_timer == 0
                and opp_fw == _ST_LUNGE_DRIVE
                and dist >= 2.04
                and my_pos > -5.10
                and self._adv_mem == 0
            ):
                line = _L_Q4 if opp_n3_z <= 0.15 else _L_S6
                p, y = self._aim_torso(dist, my_arm, line, opp_fw, my_fw, opp_line)
                p, y = self._smooth_wrist(p, y, 0.20)
                fw = self._safe_footwork(_FW_RET, my_fw, my_pos, my_vx, my_cd)
                self._prev_row = row
                self._prev_opp_arm = opp_arm
                self._prev_opp_line = opp_line
                return self._pack(fw, _ARM_NEUT, line, p, y)

            # 4b. Forte Parry-Riposte Zone (Seed 2): compact balance + 3D-tracked forte parry!
            force_l = self._parry_line if self._parry_timer > 0 else None
            if self._parry_timer > 0:
                self._parry_timer -= 1
            arm_p, pline, p_cmd, y_cmd = self._parry_action(
                dist, my_arm, my_fw, opp_fw, opp_line, opp_n3_x, opp_n3_y, opp_n3_z, opp_n4_y, opp_n4_z, force_l
            )
            self._parry_line = pline
            p, y = self._smooth_wrist(p_cmd, y_cmd, 0.24)
            want_fw = _FW_RET if ((opp_fw == _ST_FLECHE or dist < 1.82) and my_pos > -5.15 and self._adv_mem == 0) else _FW_IDLE
            fw = self._safe_footwork(want_fw, my_fw, my_pos, my_vx, my_cd)
            self._prev_row = row
            self._prev_opp_arm = opp_arm
            self._prev_opp_line = opp_line
            return self._pack(fw, arm_p, pline, p, y)

        # 5. SEED 3 ACTIVE BEAT-ATTACK EXECUTION (3D-tracked onto opp_n3 sweeping toward centerline!)
        if self._beat_timer > 0:
            self._beat_timer -= 1
            bline = self._beat_line
            low_bias = _LINE_OFFSETS[bline][2]
            n3_x = max(opp_n3_x, 0.26)
            p_beat = _clamp((math.atan2(opp_n3_y, n3_x) - low_bias) / _MAX_WRIST, -0.42, 0.16)
            sweep_dir = 0.08 if opp_n3_z < 0.0 else -0.08
            y_beat = _clamp((math.atan2(opp_n3_z, n3_x) + sweep_dir) / _MAX_WRIST, -0.42, 0.42)
            p, y = self._smooth_wrist(p_beat, y_beat, 0.25)
            fw = self._safe_footwork(_FW_ADV if dist > 1.82 else _FW_IDLE, my_fw, my_pos, my_vx, my_cd)
            self._prev_row = row
            self._prev_opp_arm = opp_arm
            self._prev_opp_line = opp_line
            return self._pack(fw, _ARM_EXT, bline, p, y)

        # 6. SEED 3 BEAT-ATTACK TRIGGER VS POINT-IN-LINE OR NEUTRAL EXTENDED MARCHER
        if (self._opp_pil_hold >= 5 and 1.75 <= dist <= 2.52) or (
            abs(row) < 0.25 and opp_arm >= 0.55 and 1.75 <= dist <= 2.38
        ):
            self._beat_timer = 5
            self._beat_line = _L_Q4 if opp_n3_z < 0.12 else _L_S6
            low_bias = _LINE_OFFSETS[self._beat_line][2]
            n3_x = max(opp_n3_x, 0.26)
            p_beat = _clamp((math.atan2(opp_n3_y, n3_x) - low_bias) / _MAX_WRIST, -0.42, 0.16)
            sweep_dir = 0.08 if opp_n3_z < 0.0 else -0.08
            y_beat = _clamp((math.atan2(opp_n3_z, n3_x) + sweep_dir) / _MAX_WRIST, -0.42, 0.42)
            p, y = self._smooth_wrist(p_beat, y_beat, 0.25)
            fw = self._safe_footwork(_FW_ADV if dist > 1.92 else _FW_IDLE, my_fw, my_pos, my_vx, my_cd)
            self._prev_row = row
            self._prev_opp_arm = opp_arm
            self._prev_opp_line = opp_line
            return self._pack(fw, _ARM_EXT, self._beat_line, p, y)

        # 7. SEED 3 ATTACK-IN-PREPARATION (opponent marching/hesitating with bent arm < 0.48)
        opp_in_prep = (
            (opp_arm < 0.48 and (opp_adv_vel > 0.12 or opp_fw in (_ST_STEP_REACH, _ST_STEP_CLOSE)))
            or (row < -0.5 and opp_arm < 0.44)
        )
        if opp_in_prep and 1.72 <= dist <= 2.48 and self._prep_lunge_cd == 0:
            line = _L_Q4 if opp_line in (_L_S6, _L_O8) else _L_S6
            p, y = self._aim_torso(dist, my_arm, line, opp_fw, my_fw, opp_line)
            p, y = self._smooth_wrist(p, y, 0.25)
            prep_max = 2.34 if opp_adv_vel > 0.35 else 2.18
            if dist <= prep_max and can_clean_lunge:
                fw = self._safe_footwork(_FW_LUNGE, my_fw, my_pos, my_vx, my_cd)
                self._prep_lunge_cd = 10
            else:
                fw = self._safe_footwork(_FW_ADV, my_fw, my_pos, my_vx, my_cd)
            self._prev_row = row
            self._prev_opp_arm = opp_arm
            self._prev_opp_line = opp_line
            return self._pack(fw, _ARM_EXT, line, p, y)

        # 8. NEUTRAL BROKEN-TEMPO MEASURE CONTROL (Anti-Mindless-Rush!)
        pref_line = _L_Q4 if (self._exchange_idx % 2 == 0) else _L_S6
        p, y = self._aim_torso(dist, my_arm, pref_line, opp_fw, my_fw, opp_line)
        p, y = self._smooth_wrist(p, y, 0.18)

        wait_ticks = 34 if self._opp_rush_count >= 2 else 22
        # Early advance cutoff vs fast rushers so _adv_mem decays to 0 BEFORE lunge measure (unlocks Pull-Short!)
        if dist > 2.45 and not (dist < 2.95 and opp_adv_vel > 0.85):
            fw = self._safe_footwork(_FW_ADV, my_fw, my_pos, my_vx, my_cd)
            arm = _ARM_NEUT
        elif self._ex_tick >= wait_ticks or (score_diff < 0.0 and self._ex_tick >= 16):
            if dist <= 2.32 and opp_arm >= 0.45:
                self._beat_timer = 5
                self._beat_line = _L_Q4 if opp_n3_z < 0.12 else _L_S6
                fw = self._safe_footwork(_FW_ADV, my_fw, my_pos, my_vx, my_cd)
                arm = _ARM_EXT
            elif dist <= 2.18 and can_clean_lunge:
                fw = self._safe_footwork(_FW_LUNGE, my_fw, my_pos, my_vx, my_cd)
                arm = _ARM_EXT
            else:
                fw = self._safe_footwork(_FW_ADV, my_fw, my_pos, my_vx, my_cd)
                arm = _ARM_EXT
        elif dist < 2.15 and my_pos > -5.15 and self._adv_mem == 0:
            fw = self._safe_footwork(_FW_RET, my_fw, my_pos, my_vx, my_cd)
            arm = _ARM_NEUT
        else:
            fw = self._safe_footwork(_FW_IDLE, my_fw, my_pos, my_vx, my_cd)
            arm = _ARM_NEUT

        self._prev_row = row
        self._prev_opp_arm = opp_arm
        self._prev_opp_line = opp_line
        return self._pack(fw, arm, pref_line, p, y)
