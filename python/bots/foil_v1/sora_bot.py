"""SoraBot — Adaptive Olympic FIE Foil Bot for `foil_v1` (Phase 7.0.1, blade_segments=10).

Synthesizes three pure-Python heuristic engines:
1. Out-of-measure Point-in-Line (`>= 2.80 m`, `0.150 s`) + within-cone Derobement + Counter-Time.
2. Compact `ARM_NEUT` 3D cross-line Forte Parry-Riposte (anti-march sweep + Pull-Short AttackNo).
3. Closed-loop Beat-Attack + Broken-Tempo Compound Feint-Disengage March (`Q4/S6/S7/O8` torso aim).
"""

from __future__ import annotations

import math
import numpy as np

from bots.base import BaseFencerBot

# Guard line constants from crates/sim-core/src/fencer.rs:
# (shoulder_rel_y, shoulder_rel_z, intrinsic_low_line_pitch_bias)
_GUARD_INFO: tuple[tuple[float, float, float], ...] = (
    (0.02, -0.15, 0.04),   # 0: Quarte (high inside)
    (0.02, 0.16, 0.04),    # 1: Sixte (high outside)
    (-0.34, -0.16, -0.14), # 2: Septime (low inside)
    (-0.34, 0.18, -0.14),  # 3: Octave (low outside)
)

_FW_IDLE = 0
_FW_ADV = 1
_FW_RET = 2
_FW_LUNGE = 3
_FW_RECOVER = 4
_FW_FLECHE = 5

_ARM_NEUT = 0
_ARM_EXT = 1
_ARM_RET = 2

_Q4 = 0
_S6 = 1
_S7 = 2
_O8 = 3

_MAX_WRIST_RAD = 0.85


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def _est_hip_y(fw_code: int) -> float:
    if fw_code == 4:
        return 0.58
    if fw_code == 5:
        return 0.48
    if fw_code == 6:
        return 0.68
    if fw_code == 7:
        return 0.78
    if fw_code in (1, 2):
        return 0.81
    return 0.84


class SoraBot(BaseFencerBot):
    """Deterministic, pure-Python heuristic Olympic Foil coach bot (`SoraBot`)."""

    name: str = "SoraBot"

    def __init__(self) -> None:
        self.reset(0, "foil")

    def reset(self, side: int = 0, weapon: str = "foil") -> None:
        self.side = int(side)
        self.weapon = str(weapon)
        self.tick = 0
        self.phrase_idx = 0
        self.phrase_ticks = 0
        self.prev_phase = 0
        self.prev_score_diff = 0.0

        # Zero-planting reversal tracking
        self._rev_dir = 0
        self._rev_mem = 0
        self._last_step_cmd = 0

        # Phrase-local state
        self.prev_row = 0.0
        self.prev_rr = 0.0
        self.opp_rec_ticks = 0
        self.opp_pil_ticks = 0
        self.parry_sweep_ticks = 0
        self.derobe_ticks = 0
        self.derobe_line = _S6
        self.lunge_lock_line: int | None = None
        self.off_target_streak = 0
        self.pil_beaten_this_phrase = False
        self.parry_lost_this_phrase = False
        self.phrase_saw_opp_pil = False
        self.phrase_saw_opp_parry = False

        # Online opponent adaptation EMAs (persist across phrases within a bout)
        self.opp_pil_ema = 0.0
        self.opp_beat_pil_ema = 0.0
        self.opp_parry_ema = 0.0
        self.opp_retreat_ema = 0.15

        self.phrase_plan = "PIL"

    def _select_phrase_plan(self, score_diff: float, clock_norm: float) -> str:
        # Trailing late -> force initiative via Beat-Attack / Broken-Tempo March
        if score_diff < -1e-4 and clock_norm < 0.35:
            return "MARCH"
        # Against dedicated PiL holders -> Beat-Attack / Compound March
        if self.opp_pil_ema > 0.38:
            return "MARCH"
        # If opponent beats our Point-in-Line -> permanently pivot to Parry-Riposte & Compound March
        if self.opp_beat_pil_ema >= 0.28:
            return "PARRY" if (self.phrase_idx % 2 == 0) else "MARCH"
        # Primary high-EV Foil foundation: Out-of-measure Point-in-Line + Counter-Time
        # with periodic Parry/March mixups so we stay unpredictable
        if self.phrase_idx % 5 == 3:
            return "PARRY"
        if self.phrase_idx % 5 == 4:
            return "MARCH"
        return "PIL"

    def _on_phrase_end(self, scored: bool) -> None:
        a = 0.38
        self.opp_pil_ema = (1.0 - a) * self.opp_pil_ema + a * (1.0 if self.phrase_saw_opp_pil else 0.0)
        self.opp_parry_ema = (1.0 - a) * self.opp_parry_ema + a * (1.0 if self.phrase_saw_opp_parry else 0.0)
        if self.phrase_plan == "PIL":
            self.opp_beat_pil_ema = (1.0 - a) * self.opp_beat_pil_ema + a * (
                1.0 if self.pil_beaten_this_phrase else 0.0
            )
        if not scored:
            self.off_target_streak += 1
        else:
            self.off_target_streak = 0

    def _begin_phrase(self, score_diff: float, clock_norm: float) -> None:
        self.phrase_idx += 1
        self.phrase_ticks = 0
        self.opp_rec_ticks = 0
        self.opp_pil_ticks = 0
        self.parry_sweep_ticks = 0
        self.derobe_ticks = 0
        self.lunge_lock_line = None
        self.pil_beaten_this_phrase = False
        self.parry_lost_this_phrase = False
        self.phrase_saw_opp_pil = False
        self.phrase_saw_opp_parry = False
        self.phrase_plan = self._select_phrase_plan(score_diff, clock_norm)

    def _safe_fw(self, desired_fw: int, me_fw: int, me_x: float, me_cd: float) -> int:
        # Rear-boundary protection (piste edge at -7.0 m)
        if me_x < -5.85 and desired_fw == _FW_RET:
            desired_fw = _FW_IDLE
        elif me_x < -6.15 and desired_fw in (_FW_IDLE, _FW_RET):
            desired_fw = _FW_ADV

        # Explosive lunge/fleche cooldown & state gate
        if desired_fw in (_FW_LUNGE, _FW_FLECHE):
            if me_cd > 0.01 or me_fw in (4, 5, 6, 7):
                desired_fw = _FW_IDLE
            elif desired_fw == _FW_FLECHE and me_fw != 0:
                desired_fw = _FW_LUNGE

        # Zero-Planting reversal guard (never reverse direction during StepReach/Close or 0.22s window)
        if desired_fw == _FW_ADV and (
            (me_fw in (1, 2) and self._rev_dir == -1)
            or (me_fw == 0 and self._rev_mem > 0 and self._rev_dir == -1)
        ):
            desired_fw = _FW_IDLE
        elif desired_fw == _FW_RET and (
            (me_fw in (1, 2) and self._rev_dir == 1)
            or (me_fw == 0 and self._rev_mem > 0 and self._rev_dir == 1)
        ):
            desired_fw = _FW_IDLE

        if desired_fw == _FW_ADV:
            self._last_step_cmd = 1
        elif desired_fw == _FW_RET:
            self._last_step_cmd = -1
        return desired_fw

    def _torso_aim(
        self,
        sep: float,
        me_fw: int,
        me_arm: float,
        opp_fw: int,
        target_line: int,
        y_offset: float = 0.24,
        z_offset: float = 0.0,
    ) -> tuple[float, float]:
        ly, llat, bias = _GUARD_INFO[target_line]
        my_guard_y = _est_hip_y(me_fw) + 0.50 + ly
        my_guard_z = 0.105 + llat
        opp_target_y = _est_hip_y(opp_fw) + y_offset
        dx = _clamp(sep - (0.06 + 0.525 * me_arm) - 0.06, 0.45, 0.90)
        dy = opp_target_y - my_guard_y
        dz = z_offset - my_guard_z
        pitch_rad = math.atan2(dy, dx)
        yaw_rad = math.atan2(dz, dx)
        cmd_p = _clamp((pitch_rad - bias) / _MAX_WRIST_RAD, -0.70, 0.70)
        cmd_y = _clamp(yaw_rad / _MAX_WRIST_RAD, -0.70, 0.70)
        return cmd_p, cmd_y

    def _active_blade_intercept(
        self,
        sep: float,
        me_fw: int,
        me_line: int,
        opp_fw: int,
        opp_line: int,
        opp_mid: tuple[float, float, float],
        opp_foible: tuple[float, float, float],
        sweep: bool = True,
    ) -> tuple[int, float, float]:
        """3D forte-on-foible intercept with crisp cross-centerline active parry sweep."""
        cur_ly, cur_llat, _ = _GUARD_INFO[me_line]
        my_chest_y = _est_hip_y(me_fw) + 0.50
        pt_x, pt_y, pt_z = opp_foible if sep >= 1.90 else opp_mid
        world_y = my_chest_y + cur_ly + pt_y
        world_z = 0.105 + cur_llat + pt_z
        opp_hip = _est_hip_y(opp_fw)

        low_threat = (opp_line in (_S7, _O8)) or (world_y < opp_hip + 0.14)
        if low_threat:
            target_line = _S7 if world_z <= 0.04 else _O8
        else:
            target_line = _Q4 if world_z <= 0.06 else _S6

        tgt_ly, tgt_llat, bias = _GUARD_INFO[target_line]
        dx = max(pt_x, 0.28)
        dy = pt_y + (cur_ly - tgt_ly)
        dz = pt_z + (cur_llat - tgt_llat)

        # Crisp active sweep vs walking marches; clean non-oscillating intercept on LungeDrive
        if sweep and opp_fw != 4:
            self.parry_sweep_ticks += 1
            cyc = self.parry_sweep_ticks % 8
            sweep_off = 0.09 if cyc < 4 else -0.04
            if world_z > 0.02:
                dz -= sweep_off
            else:
                dz += sweep_off

        pitch_rad = _clamp(math.atan2(dy, dx), -0.44, 0.24)
        yaw_rad = _clamp(math.atan2(dz, dx), -0.44, 0.44)
        cmd_p = _clamp((pitch_rad - bias) / _MAX_WRIST_RAD, -0.75, 0.75)
        cmd_y = _clamp(yaw_rad / _MAX_WRIST_RAD, -0.75, 0.75)
        return target_line, cmd_p, cmd_y

    def _pack(
        self,
        fw: int,
        arm: int,
        line: int,
        pitch: float,
        yaw: float,
        me_fw: int,
        me_x: float,
        me_cd: float,
    ) -> np.ndarray:
        fw = self._safe_fw(fw, me_fw, me_x, me_cd)
        if me_fw == 4:
            if self.lunge_lock_line is None:
                self.lunge_lock_line = line
            else:
                line = self.lunge_lock_line
        else:
            self.lunge_lock_line = None

        if not (math.isfinite(pitch) and math.isfinite(yaw)):
            pitch, yaw = -0.15, 0.05
        return np.array(
            [
                float(fw),
                float(arm),
                float(line),
                float(_clamp(pitch, -1.0, 1.0)),
                float(_clamp(yaw, -1.0, 1.0)),
            ],
            dtype=np.float32,
        )

    def act(self, obs: np.ndarray) -> np.ndarray:
        self.tick += 1

        phase = int(round(float(obs[47]) * 4.0))
        score_diff = float(obs[46])
        clock_norm = float(obs[45])

        if phase == 0 and self.prev_phase != 0:
            scored = abs(score_diff - self.prev_score_diff) >= 1e-5
            self._on_phrase_end(scored)
            self._begin_phrase(score_diff, clock_norm)
        elif phase != 0:
            self.lunge_lock_line = None

        self.prev_phase = phase
        self.prev_score_diff = score_diff

        sep = float(obs[0]) * 7.0
        closing = float(obs[1]) * 5.0
        me_x = float(obs[2]) * 7.0
        me_vx = float(obs[3]) * 5.0
        me_fw = int(round(float(obs[5]) * 7.0))
        me_cd = float(obs[6])
        me_arm = float(obs[7])
        me_line = int(round(float(obs[8]) * 3.0))

        opp_fw = int(round(float(obs[10]) * 7.0))
        opp_arm = float(obs[12])
        opp_line = int(round(float(obs[13]) * 3.0))
        opp_vx = me_vx - closing

        # Update Zero-Planting direction memory
        if me_fw in (1, 2):
            if me_vx > 0.08:
                self._rev_dir = 1
            elif me_vx < -0.08:
                self._rev_dir = -1
            elif self._last_step_cmd != 0:
                self._rev_dir = self._last_step_cmd
            self._rev_mem = 16
        elif self._rev_mem > 0:
            self._rev_mem -= 1
            if self._rev_mem == 0:
                self._rev_dir = 0

        if opp_fw in (5, 6):
            self.opp_rec_ticks += 1
        else:
            self.opp_rec_ticks = 0

        if opp_arm >= 0.84 and opp_fw in (0, 1, 2) and abs(opp_vx) < 0.8:
            self.opp_pil_ticks += 1
        else:
            self.opp_pil_ticks = 0

        if phase == 0:
            self.phrase_ticks += 1
            self.opp_retreat_ema = 0.96 * self.opp_retreat_ema + 0.04 * (1.0 if opp_vx > 0.18 else 0.0)

        row = float(obs[43])
        rr = round(float(obs[48]) * 5.0) / 5.0
        opp_bl = float(obs[50])

        opp_mid = (float(obs[33]), float(obs[34]), float(obs[35]))
        opp_foible = (float(obs[36]), float(obs[37]), float(obs[38]))
        my_mid = (float(obs[21]), float(obs[22]), float(obs[23]))

        if phase == 0:
            if row < -0.5:
                if abs(rr - 0.2) < 0.05:
                    self.phrase_saw_opp_pil = True
                elif abs(rr - 0.8) < 0.05:
                    self.phrase_saw_opp_parry = True
                    self.parry_lost_this_phrase = True
                if self.prev_row > 0.5 and abs(self.prev_rr - 0.2) < 0.05 and abs(rr - 0.6) < 0.05:
                    self.pil_beaten_this_phrase = True
            if opp_fw == 0 and opp_arm < 0.55 and sep < 2.50:
                self.phrase_saw_opp_parry = True

        self.prev_row = row
        self.prev_rr = rr

        if phase != 0:
            return self._pack(_FW_IDLE, _ARM_EXT, _Q4, -0.14, 0.06, me_fw, me_x, me_cd)

        # 1. Recover cleanly from completed lunge (always before infighting gate)
        if me_fw == 5:
            return self._pack(_FW_RECOVER, _ARM_EXT, _Q4, -0.15, 0.06, me_fw, me_x, me_cd)

        # 2. Close-quarters infighting (< 1.38 m)
        if sep < 1.38:
            p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, _Q4, y_offset=0.22)
            return self._pack(_FW_IDLE if sep > 1.05 else _FW_RET, _ARM_RET, _Q4, p, y, me_fw, me_x, me_cd)

        # 3. Holding Point-in-Line (row > 0.5 and rr == 0.2)
        if row > 0.5 and abs(rr - 0.2) < 0.05:
            dist_blades = math.hypot(opp_foible[1] - my_mid[1], opp_foible[2] - my_mid[2])
            if opp_fw == 4 and sep < 2.25:
                line = _S6 if opp_line == _Q4 else _Q4
                p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, line, y_offset=0.25)
                return self._pack(_FW_IDLE, _ARM_EXT, line, _clamp(p, -0.40, 0.40), _clamp(y, -0.40, 0.40), me_fw, me_x, me_cd)
            if sep < 2.04 and opp_arm < 0.75:
                fin_line = _S6 if opp_line == _Q4 else _Q4
                y_off = 0.20 if self.off_target_streak >= 1 else 0.25
                p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, fin_line, y_offset=y_off)
                return self._pack(_FW_LUNGE, _ARM_EXT, fin_line, p, y, me_fw, me_x, me_cd)
            if self.derobe_ticks > 0:
                self.derobe_ticks -= 1
                p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, self.derobe_line, y_offset=0.25)
                fw = _FW_RET if (sep < 2.35 and me_x > -5.2) else _FW_IDLE
                return self._pack(fw, _ARM_EXT, self.derobe_line, _clamp(p, -0.40, 0.40), _clamp(y, -0.40, 0.40), me_fw, me_x, me_cd)
            if sep < 2.75 and dist_blades < 0.30:
                self.derobe_line = _S6 if me_line == _Q4 else _Q4
                self.derobe_ticks = 6
                p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, self.derobe_line, y_offset=0.25)
                fw = _FW_RET if (sep < 2.40 and me_x > -5.2) else _FW_IDLE
                return self._pack(fw, _ARM_EXT, self.derobe_line, _clamp(p, -0.40, 0.40), _clamp(y, -0.40, 0.40), me_fw, me_x, me_cd)

            # Advance smoothly inside PiL cone if opponent stalls passively out of measure
            if opp_fw == 0 and opp_arm < 0.72 and sep > 2.04:
                fw = _FW_ADV
                line = _S6 if opp_line == _Q4 else _Q4
            else:
                fw = _FW_RET if (sep < 2.30 and me_x > -5.0) else _FW_IDLE
                line = me_line if me_line in (_Q4, _S6) else _Q4
            y_off = 0.20 if self.off_target_streak >= 1 else 0.25
            p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, line, y_offset=y_off)
            return self._pack(fw, _ARM_EXT, line, _clamp(p, -0.38, 0.38), _clamp(y, -0.38, 0.38), me_fw, me_x, me_cd)

        # 4. Holding Attack / BeatAttack / ParryRiposte (row > 0.5)
        if row > 0.5:
            is_riposte = abs(rr - 0.8) < 0.05
            if is_riposte:
                if opp_bl > 0.12:
                    line = me_line if me_line in (_Q4, _S6) else _Q4
                elif opp_fw == 4:
                    line = _S6 if me_line in (_Q4, _S7) else _Q4
                else:
                    line = _S6 if opp_line == _Q4 else _Q4
                y_off = 0.20 if self.off_target_streak >= 1 else 0.25
                p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, line, y_offset=y_off)
                if sep < 2.08:
                    return self._pack(_FW_LUNGE, _ARM_EXT, line, p, y, me_fw, me_x, me_cd)
                return self._pack(_FW_ADV, _ARM_EXT, line, p, y, me_fw, me_x, me_cd)

            # Broken-tempo Compound Feint-Disengage March
            opp_parrying = (opp_fw == 0 and opp_arm < 0.60 and sep < 2.45) or (self.opp_parry_ema > 0.30 and sep < 2.35)
            lunge_dist = 1.88 if opp_parrying else (1.92 if (opp_vx > 0.15 or self.opp_retreat_ema > 0.35) else 1.98)
            use_pause = (
                2.32 <= sep <= 2.65
                and self.opp_retreat_ema < 0.30
                and self.phrase_ticks < 100
                and (14 <= (self.phrase_ticks % 28) <= 17)
            )
            fw = _FW_IDLE if use_pause else _FW_ADV

            if opp_parrying and sep > 2.08:
                # Feint opposite line above 2.08 m to draw defender's guard before disengaging inside
                line = _Q4 if opp_line == _S6 else _S6
            elif sep < 2.40:
                if opp_line == _Q4:
                    line = _O8 if (self.parry_lost_this_phrase and self.off_target_streak % 2 == 1) else _S6
                elif opp_line == _S6:
                    line = _S7 if self.parry_lost_this_phrase else _Q4
                elif opp_line == _S7:
                    line = _S6
                else:
                    line = _Q4
            else:
                line = _S6 if (opp_line == _Q4 and self.opp_parry_ema > 0.30) else _Q4

            # Mid-chest aim (0.25) avoids mask/arm halts while clearing low (-0.35) parries; drop to 0.20 on halts
            y_off = 0.20 if self.off_target_streak >= 1 else 0.25
            p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, line, y_offset=y_off)
            if sep <= lunge_dist and (opp_arm < 0.80 or sep <= 1.88 or opp_bl > 0.10):
                return self._pack(_FW_LUNGE, _ARM_EXT, line, p, y, me_fw, me_x, me_cd)
            return self._pack(fw, _ARM_EXT, line, p, y, me_fw, me_x, me_cd)

        # 5. Opponent has PointInLine (row < -0.5 and rr == 0.2) or neutral sustained PiL -> BeatAttack!
        if (row < -0.5 and abs(rr - 0.2) < 0.05) or (abs(row) < 0.5 and self.opp_pil_ticks >= 4):
            if sep > 2.55:
                p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, _Q4, y_offset=0.24)
                return self._pack(_FW_ADV, _ARM_EXT, _Q4, p, y, me_fw, me_x, me_cd)
            line, p, y = self._active_blade_intercept(
                sep, me_fw, me_line, opp_fw, opp_line, opp_mid, opp_foible, sweep=True
            )
            return self._pack(_FW_ADV, _ARM_EXT, line, p, y, me_fw, me_x, me_cd)

        # 6. Opponent holds Attack / BeatAttack / ParryRiposte -> Pull-Short OR Active 3D Parry-Riposte!
        if row < -0.5:
            if opp_fw == 4 and sep > 2.06:
                line, p, y = self._active_blade_intercept(
                    sep, me_fw, me_line, opp_fw, opp_line, opp_mid, opp_foible, sweep=True
                )
                return self._pack(_FW_RET, _ARM_NEUT, line, p, y, me_fw, me_x, me_cd)
            line, p, y = self._active_blade_intercept(
                sep, me_fw, me_line, opp_fw, opp_line, opp_mid, opp_foible, sweep=True
            )
            return self._pack(_FW_IDLE, _ARM_NEUT, line, p, y, me_fw, me_x, me_cd)

        # 7. Neutral / AttackNo (|row| < 0.5)
        if self.opp_rec_ticks >= 5 and sep < 2.25:
            line = _S6 if opp_line == _Q4 else _Q4
            p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, line, y_offset=0.24)
            return self._pack(_FW_LUNGE if sep < 2.12 else _FW_ADV, _ARM_EXT, line, p, y, me_fw, me_x, me_cd)

        # Anti-stall: break long passive standoffs with Beat-Attack March
        if self.phrase_ticks > 110:
            line, p, y = self._active_blade_intercept(
                sep, me_fw, me_line, opp_fw, opp_line, opp_mid, opp_foible, sweep=True
            )
            return self._pack(_FW_ADV, _ARM_EXT, line, p, y, me_fw, me_x, me_cd)

        if self.phrase_plan == "PIL" and not self.pil_beaten_this_phrase:
            if sep >= 2.80 or sep >= 2.45:
                fw = _FW_RET if (2.80 <= sep < 3.10 and me_x > -5.0) else _FW_IDLE
                p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, _Q4, y_offset=0.24)
                return self._pack(fw, _ARM_EXT, _Q4, _clamp(p, -0.38, 0.38), _clamp(y, -0.38, 0.38), me_fw, me_x, me_cd)

        parry_hold = 90 if self.opp_parry_ema < 0.30 else 32
        if self.phrase_plan == "PARRY" and self.phrase_ticks < parry_hold and sep > 2.15:
            line, p, y = self._active_blade_intercept(
                sep, me_fw, me_line, opp_fw, opp_line, opp_mid, opp_foible, sweep=True
            )
            return self._pack(_FW_ADV if sep > 2.55 else _FW_IDLE, _ARM_NEUT, line, p, y, me_fw, me_x, me_cd)

        # March / Beat-Attack initiative
        if sep < 2.55:
            line, p, y = self._active_blade_intercept(
                sep, me_fw, me_line, opp_fw, opp_line, opp_mid, opp_foible, sweep=True
            )
            return self._pack(_FW_ADV, _ARM_EXT, line, p, y, me_fw, me_x, me_cd)

        p, y = self._torso_aim(sep, me_fw, me_arm, opp_fw, _Q4, y_offset=0.22)
        return self._pack(_FW_ADV, _ARM_EXT, _Q4, p, y, me_fw, me_x, me_cd)
