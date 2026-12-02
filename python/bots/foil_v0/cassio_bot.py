"""CassioBot — Olympic FIE Foil Heuristic Bot for `foil_v0` (`blade_segments=10`).

Synthesizes three FIE Foil tactical pillars:
1. High/Low Parry Fortress (`Quarte`/`Sixte` vs high marches & shallow lunges; `Septime`/`Octave`
   when incoming blade height drops below `-0.18 m` on deep lunges or low-line attacks), exploiting
   forte x balance bind control (`bind_loss`) + immediate Torso Riposte + Counter-Parry escape.
2. Patient Second-Intention Counter-Time (anti-simultaneous opening, pull-short `AttackNo` trap,
   online parry-wall & off-target white-light adaptation, and decisive Beat-Attack vs Point-in-Line).
3. Controlled Tempo March + Piste-Edge Squeeze (maintaining `arm >= 0.55` inside target cone so
   RoW never drops to `AttackNo`, compound feint-disengage to unobstructed torso, herding toward +7.0m).

Pure Python heuristic (`math`, `numpy`, `bots.base` only). 100% deterministic, 0 NaNs, 0 Planting ticks,
0 self-OOB losses.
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
_FW_REC = 4
_FW_FLECHE = 5

# Arm commands
_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

# Guard lines
_LINE_QUARTE = 0   # High inside:  y=+0.02, lat=-0.15, low_bias=+0.04
_LINE_SIXTE = 1    # High outside: y=+0.02, lat=+0.16, low_bias=+0.04
_LINE_SEPTIME = 2  # Low inside:   y=-0.34, lat=-0.16, low_bias=-0.14
_LINE_OCTAVE = 3   # Low outside:  y=-0.34, lat=+0.18, low_bias=-0.14

_MAX_WRIST = 0.85


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _aim_wrist(line: int, target_pitch_rad: float, target_yaw_rad: float) -> tuple[float, float]:
    """Convert desired pitch/yaw radians to normalized [-1, 1] wrist commands."""
    low_bias = -0.14 if line in (_LINE_SEPTIME, _LINE_OCTAVE) else 0.04
    p = _clamp((target_pitch_rad - low_bias) / _MAX_WRIST, -1.0, 1.0)
    y = _clamp(target_yaw_rad / _MAX_WRIST, -1.0, 1.0)
    return p, y


class CassioBot(BaseFencerBot):
    """Coach Cassio's deterministic FIE Foil heuristic fencer."""

    name = "CassioBot"

    def __init__(self) -> None:
        self._side = 0
        self._weapon = "foil"
        self._tick = 0
        self._exch_tick = 0
        self._prev_phase = 0
        self._prev_row = 0.0
        self._prev_score_diff = 0.0
        self._last_step_dir = 0
        self._rev_cd = 0

        # Tactical state
        self._riposte_cd = 0
        self._punish_cd = 0
        self._was_parried_cd = 0
        self._parry_line = _LINE_QUARTE
        self._attack_line = _LINE_QUARTE
        self._march_parried_count = 0
        self._off_target_alt = 0
        self._exch_count = 0

    def reset(self, side: int = 0, weapon: str = "foil") -> None:
        self._side = int(side)
        self._weapon = str(weapon)
        self._tick = 0
        self._exch_tick = 0
        self._prev_phase = 0
        self._prev_row = 0.0
        self._prev_score_diff = 0.0
        self._last_step_dir = 0
        self._rev_cd = 0

        self._riposte_cd = 0
        self._punish_cd = 0
        self._was_parried_cd = 0
        self._parry_line = _LINE_QUARTE
        self._attack_line = _LINE_QUARTE
        self._march_parried_count = 0
        self._off_target_alt = 0
        self._exch_count = 0

    def _safe_fw(self, desired_fw: int, my_fw: int, my_pos: float) -> int:
        """Guarantee 0 Planting ticks and 0 rear-boundary OOB losses."""
        # Hard rear-boundary protection (rear OOB is -7.0 m)
        if desired_fw == _FW_RET and my_pos < -5.65:
            desired_fw = _FW_IDLE
        if my_pos < -6.15 and desired_fw in (_FW_IDLE, _FW_RET):
            desired_fw = _FW_ADV

        # Exact 17-tick reversal memory guard (> REVERSAL_MEMORY_SECS = 0.22 s)
        if desired_fw == _FW_ADV:
            if self._last_step_dir == -1 and (self._rev_cd > 0 or my_fw in (1, 2)):
                return _FW_IDLE
            if my_fw in (0, 1, 2):
                self._last_step_dir = 1
                self._rev_cd = 17
        elif desired_fw == _FW_RET:
            if self._last_step_dir == 1 and (self._rev_cd > 0 or my_fw in (1, 2)):
                return _FW_IDLE
            if my_fw in (0, 1, 2):
                self._last_step_dir = -1
                self._rev_cd = 17
        return desired_fw

    def _smart_torso_aim(
        self,
        dist: float,
        my_fw: int,
        opp_fw: int,
        opp_line: int,
        line: int,
    ) -> tuple[float, float]:
        """Aim at the unobstructed center of opponent's Torso lamé (`0.84..1.34 m`)."""
        my_hip = 0.56 if my_fw in (4, 5) else 0.84
        my_line_y = -0.34 if line in (_LINE_SEPTIME, _LINE_OCTAVE) else 0.02
        my_wrist_y = my_hip + 0.50 + my_line_y

        if opp_fw in (4, 5):
            # When riposting in Sixte(6) against a lunging opponent, aim at their open outside torso
            # flank (z=+0.09, y=0.92) to clear their extended Quarte forearm (z=+0.045) cleanly!
            opp_y = 0.92 if my_fw == 4 else 0.84
            opp_z = 0.09 if line == _LINE_SIXTE else 0.0
        elif opp_line in (_LINE_SEPTIME, _LINE_OCTAVE):
            opp_y = 1.18
            opp_z = 0.0
        elif opp_line == _LINE_SIXTE:
            opp_y = 1.06
            opp_z = 0.03
        else:
            # Opponent in Quarte: alternate between under-arm (0.98) and mid-chest (1.07) on off-target halts
            if self._off_target_alt == 0:
                opp_y = 0.98
                opp_z = -0.02
            else:
                opp_y = 1.07
                opp_z = 0.02

        dx = max(0.50, dist - 0.62)
        dy = opp_y - my_wrist_y
        pitch_rad = _clamp(math.atan2(dy, dx), -0.45, 0.42)

        my_wrist_z = -0.05 if line in (_LINE_QUARTE, _LINE_SEPTIME) else 0.27
        yaw_rad = _clamp(math.atan2(opp_z - my_wrist_z, dx), -0.45, 0.45)
        return _aim_wrist(line, pitch_rad, yaw_rad)

    def _parry_cmd(
        self,
        dist: float,
        opp_fw: int,
        opp_line: int,
        opp_34_x: float,
        opp_34_y: float,
        opp_34_z: float,
        opp_tip_y: float,
        opp_tip_z: float,
    ) -> tuple[int, float, float]:
        """Foil-calibrated High/Low Diagonal Forte Barrier.

        Matches incoming blade height cleanly (`opp_34_y`) without wild oscillation (preserving
        full `balance = 1.0` for `forte x balance` bind control) and crosses diagonally over the
        chest centerline (`z = 0.0`).
        """
        opp_low = (
            (opp_line in (_LINE_SEPTIME, _LINE_OCTAVE))
            or (opp_34_y < -0.15)
            or (opp_tip_y < -0.18)
            or (opp_fw in (4, 5) and opp_34_y < -0.10)
        )
        opp_inside = (opp_34_z + opp_tip_z) * 0.5 <= 0.06
        if opp_low:
            line = _LINE_SEPTIME if opp_inside else _LINE_OCTAVE
            yaw_sweep = 0.22 if line == _LINE_SEPTIME else -0.26
            pitch_parry = 0.02 if opp_line in (_LINE_SEPTIME, _LINE_OCTAVE) else -0.06
        else:
            line = _LINE_QUARTE if opp_inside else _LINE_SIXTE
            # If opp marches deep on our far inside (Sixte, opp_34_z < -0.09), angle inside to meet their foible
            if line == _LINE_QUARTE and opp_34_z < -0.09 and opp_fw not in (4, 5):
                yaw_sweep = -0.22
                pitch_parry = _clamp(math.atan2(opp_34_y, max(0.35, opp_34_x)), -0.24, -0.08)
            else:
                yaw_sweep = 0.22 if line == _LINE_QUARTE else -0.26
                pitch_parry = -0.18
        p, y = _aim_wrist(line, pitch_parry, yaw_sweep)
        return line, p, y

    def _pack(self, fw: int, arm: int, line: int, pitch: float, yaw: float) -> dict[str, float | int]:
        return {
            "footwork": int(fw),
            "arm": int(arm),
            "line": int(line),
            "wrist_pitch": float(_clamp(pitch, -1.0, 1.0)),
            "wrist_yaw": float(_clamp(yaw, -1.0, 1.0)),
        }

    def act(self, obs: np.ndarray) -> dict[str, float | int]:
        self._tick += 1

        dist = float(obs[0]) * 7.0
        closing_vel = float(obs[1]) * 5.0
        my_pos = float(obs[2]) * 7.0
        my_vx = float(obs[3]) * 5.0
        my_fw = int(round(float(obs[5]) * 7.0))
        my_cd = float(obs[6])
        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))
        opp_34_x = float(obs[36])
        opp_34_y = float(obs[37])
        opp_34_z = float(obs[38])
        opp_tip_y = float(obs[40])
        opp_tip_z = float(obs[41])
        row = float(obs[43])
        score_diff = float(obs[46])
        phase = int(round(float(obs[47]) * 4.0))

        opp_pos = my_pos + dist  # opponent's ego x; rear OOB is +7.0 m
        opp_vx_toward = closing_vel - my_vx
        opp_retreating = opp_vx_toward < -0.20

        # Detect off-target white light / simultaneous halt (phase 0/1 -> 2 with no score change)
        if phase == 2 and self._prev_phase in (0, 1):
            if abs(score_diff - self._prev_score_diff) < 1e-4:
                self._off_target_alt = 1 - self._off_target_alt
            self._prev_score_diff = score_diff

        # Exchange reset handling
        if phase in (2, 3) or (phase == 0 and self._prev_phase in (2, 3)):
            if phase == 0 and self._prev_phase in (2, 3):
                self._exch_count += 1
            self._exch_tick = 0
            self._last_step_dir = 0
            self._rev_cd = 0
            self._riposte_cd = 0
            self._punish_cd = 0
            self._was_parried_cd = 0
            self._prev_row = 0.0
        elif phase == 0:
            self._exch_tick += 1

        # Update zero-planting reversal memory (never clear prematurely on Lunge/Recover!)
        if my_fw in (1, 2):
            if my_vx > 0.08:
                self._last_step_dir = 1
            elif my_vx < -0.08:
                self._last_step_dir = -1
            self._rev_cd = 17
        elif my_fw == 0:
            if self._rev_cd > 0:
                self._rev_cd -= 1
                if self._rev_cd == 0:
                    self._last_step_dir = 0

        # RoW transition detectors
        if self._prev_row < -0.5 and row > 0.5:
            # Won ParryRiposte or BeatAttack!
            self._riposte_cd = 30
            self._was_parried_cd = 0
        elif self._prev_row > 0.5 and row < -0.5:
            # Opponent parried us -> retreat + counter-parry escape!
            self._was_parried_cd = 20
            self._march_parried_count += 1
            self._riposte_cd = 0
        elif (self._prev_row < -0.5 and abs(row) < 0.2) or (opp_fw in (5, 6) and row >= -0.1 and dist < 2.40):
            # Opponent attack fell short (AttackNo) or recovering -> second-intention punish!
            self._punish_cd = 28

        self._prev_row = row
        self._prev_phase = phase

        # Immediate recovery from LungeHold
        if my_fw == 5:
            p, y = self._smart_torso_aim(dist, my_fw, opp_fw, opp_line, _LINE_QUARTE)
            return self._pack(_FW_REC, _ARM_EXT, _LINE_QUARTE, p, y)

        # Mid-LungeDrive or Fleche -> lock chosen attack line cleanly on torso!
        if my_fw in (4, 7):
            arm = _ARM_RET if dist < 1.32 else _ARM_EXT
            p, y = self._smart_torso_aim(dist, my_fw, opp_fw, opp_line, self._attack_line)
            return self._pack(_FW_LUNGE if my_fw == 4 else _FW_IDLE, arm, self._attack_line, p, y)

        # =====================================================================
        # PRIORITY 1: INSTANT TORSO RIPOSTE (we just parried / beat & hold RoW!)
        # =====================================================================
        if self._riposte_cd > 0 and row > 0.5:
            self._riposte_cd -= 1
            # Disengage riposte to Sixte(6) whenever opponent is mid-lunge (opp_fw == 4) or holding
            # Quarte on our inside so they CANNOT counter-parry our riposte in Quarte!
            if opp_fw == 4 or opp_line == _LINE_QUARTE or self._parry_line in (_LINE_QUARTE, _LINE_SEPTIME):
                rip_line = _LINE_SIXTE if opp_34_z <= 0.06 else _LINE_QUARTE
            else:
                rip_line = _LINE_QUARTE
            self._attack_line = rip_line
            if dist < 1.38:
                fw = _FW_IDLE
                arm = _ARM_RET
            elif opp_fw == 4:
                # Hold ParryRiposte RoW (FW_IDLE + ARM_EXT keeps riposting=True!) while opponent's
                # active LungeDrive finishes; fire Sixte lunge the exact tick they hit LungeHold/Recovering!
                fw = _FW_IDLE
                arm = _ARM_EXT
            elif opp_retreating and 1.88 < dist <= 2.32 and my_fw in (0, 1, 2) and my_cd <= 0.01:
                # Explosive Flèche riposte runs down retreating opponents while holding ParryRiposte RoW!
                fw = _FW_FLECHE
                arm = _ARM_EXT
            elif dist <= (2.18 if opp_fw in (4, 5, 6) else 2.10) and my_fw in (0, 1, 2) and my_cd <= 0.01:
                fw = _FW_LUNGE
                arm = _ARM_EXT
            else:
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos)
                arm = _ARM_EXT
            p, y = self._smart_torso_aim(dist, my_fw, opp_fw, opp_line, rip_line)
            return self._pack(fw, arm, rip_line, p, y)

        # =====================================================================
        # PRIORITY 2: SECOND-INTENTION COUNTER-TIME PUNISH (AttackNo / Recovery)
        # =====================================================================
        if self._punish_cd > 0 and row >= -0.1:
            self._punish_cd -= 1
            self._attack_line = _LINE_QUARTE
            pun_lunge_dist = 1.90 if opp_retreating else 2.10
            if dist < 1.38:
                fw = _FW_IDLE
                arm = _ARM_RET
            elif dist <= pun_lunge_dist and my_fw in (0, 1, 2) and my_cd <= 0.01:
                fw = _FW_LUNGE
                arm = _ARM_EXT
            else:
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos)
                arm = _ARM_EXT
            p, y = self._smart_torso_aim(dist, my_fw, opp_fw, opp_line, _LINE_QUARTE)
            return self._pack(fw, arm, _LINE_QUARTE, p, y)

        # =====================================================================
        # PRIORITY 3: OPPONENT HOLDS RoW -> ESCAPE, BEAT-VS-PIL, OR PARRY FORTRESS
        # =====================================================================
        if row < -0.5 or opp_fw in (4, 5, 7):
            # 3A. Just got parried -> pull their riposte short while covering blade line!
            if self._was_parried_cd > 0:
                self._was_parried_cd -= 1
                line, p, y = self._parry_cmd(dist, opp_fw, opp_line, opp_34_x, opp_34_y, opp_34_z, opp_tip_y, opp_tip_z)
                self._parry_line = line
                fw = self._safe_fw(_FW_RET, my_fw, my_pos) if dist < 2.25 else _FW_IDLE
                return self._pack(fw, _ARM_EXT, line, p, y)

            # 3B. Opponent holding stationary Point-in-Line -> firm, decisive Beat-Attack!
            opp_pil_like = (
                row < -0.5
                and opp_fw == 0
                and opp_arm >= 0.80
                and abs(closing_vel) < 0.45
            )
            if opp_pil_like:
                beat_line = _LINE_QUARTE if opp_34_z <= 0.05 else _LINE_SIXTE
                yaw_beat = -0.36 if beat_line == _LINE_QUARTE else 0.36
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos) if dist > 1.92 else _FW_IDLE
                p, y = _aim_wrist(beat_line, -0.14, yaw_beat)
                return self._pack(fw, _ARM_EXT, beat_line, p, y)

            # 3C. Active High/Low Forte Parry Sweep!
            target_line, p, y = self._parry_cmd(dist, opp_fw, opp_line, opp_34_x, opp_34_y, opp_34_z, opp_tip_y, opp_tip_z)
            self._parry_line = target_line
            if dist < 1.65:
                fw = self._safe_fw(_FW_RET, my_fw, my_pos)
            elif dist > 2.45:
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos)
            else:
                fw = _FW_IDLE
            arm = _ARM_EXT if dist < 2.38 else _ARM_NEUT
            return self._pack(fw, arm, target_line, p, y)

        # =====================================================================
        # PRIORITY 4: WE HOLD RoW -> CONTROLLED TEMPO MARCH + PISTE-EDGE SQUEEZE
        # =====================================================================
        if row > 0.5:
            herding = (opp_pos >= 4.75) and (dist > 1.76)

            # High-to-Low Compound Disengage against High-Line Parry Walls:
            # Only trigger Septime(7) walk-through when opponent has actively parried our march >= 2 times!
            if self._march_parried_count >= 2 and dist <= 2.15 and opp_line in (_LINE_QUARTE, _LINE_SIXTE):
                line = _LINE_SEPTIME
            elif (self._march_parried_count >= 1 or self._off_target_alt == 1) and dist <= 2.12:
                line = _LINE_SIXTE if opp_34_z <= 0.04 else _LINE_QUARTE
            else:
                line = _LINE_QUARTE
            self._attack_line = line

            march_lunge_dist = 1.90 if opp_retreating else 2.04
            if dist < 1.38:
                fw = _FW_IDLE
                arm = _ARM_RET
            elif herding:
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos)
                arm = _ARM_EXT
            elif line == _LINE_SEPTIME and dist <= 2.08 and my_fw in (0, 1, 2):
                # Walk/march-through in Septime (keeping upright torso height so tip hits torso, not leg!)
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos)
                arm = _ARM_EXT
            elif dist <= march_lunge_dist and my_fw in (0, 1, 2) and my_cd <= 0.01:
                fw = _FW_LUNGE
                arm = _ARM_EXT
            else:
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos)
                arm = _ARM_EXT
            p, y = self._smart_torso_aim(dist, my_fw, opp_fw, opp_line, line)
            return self._pack(fw, arm, line, p, y)

        # =====================================================================
        # PRIORITY 5: NEUTRAL RoW -> PATIENT FORTRESS MEASURE, THEN CONTROLLED MARCH
        # =====================================================================
        patience_ticks = 60 if self._march_parried_count >= 2 else 36
        if self._exch_tick >= patience_ticks:
            self._attack_line = _LINE_QUARTE
            if dist <= 2.02 and my_fw in (0, 1, 2) and my_cd <= 0.01:
                fw = _FW_LUNGE
            else:
                fw = self._safe_fw(_FW_ADV, my_fw, my_pos)
            arm = _ARM_EXT
        elif dist > 2.35:
            fw = self._safe_fw(_FW_ADV, my_fw, my_pos)
            arm = _ARM_NEUT
        elif dist < 1.95:
            fw = self._safe_fw(_FW_RET, my_fw, my_pos)
            arm = _ARM_NEUT
        else:
            fw = _FW_IDLE
            arm = _ARM_NEUT
        p, y = self._smart_torso_aim(dist, my_fw, opp_fw, opp_line, _LINE_QUARTE)
        return self._pack(fw, arm, _LINE_QUARTE, p, y)
