# `sabre_v0` Tournament Postmortem — `MakoBot` (#3 Semifinalist)

- **Bot:** [mako_bot.py](file:///Users/dylan/fencing/python/bots/sabre_v0/mako_bot.py) (`MakoBot`)
- **Final Placement:** **#3 Semifinalist** — Pool **4/5 (0.80)**, **+3** indicator (`21 TS / 18 TR`); **DE Semifinal 2: L 11–15** vs `#2 RazeBot` (`DE_SF2_RazeBot_vs_MakoBot_s16002.replay.json`, `3850` ticks, `0` simultaneous halts).
- **Invariants:** 100% pure-Python deterministic heuristic (`math`, `numpy`, `bots.base`), `0` NaNs, `0` `Planting` ticks, no `Fleche`, `< 0.004 ms/tick`.

---

## 1. Architecture & 3 Pre-Season Sabre Tactical Seeds

`MakoBot` was engineered from the ground up for Phase 7.1.2 10-segment FIE Sabre (`weapon="sabre"`), synthesizing three pre-season seeds into an 8-tier priority state machine in [mako_bot.py](file:///Users/dylan/fencing/python/bots/sabre_v0/mako_bot.py):

1. **Seed 1 — Sideways-Flex Flank, Cheek & Mask Cut Specialist:**
   - Exploits Sabre's blade anisotropy (`k_yaw = 0.95` vs `k_pitch = 1.75`) and above-waist valid target (`Mask | Torso | Arm`, ignoring `Leg`) via three cutting styles (`0`: `S6` sideways-flex flank/arm whip, `1`: high vertical `S6` Mask-to-Chest slice, `2`: `Q4` inside cheek/chest whip), lifted `+0.14 rad` during `LungeDrive` hip drop (`0.84 -> 0.58 m`) and accompanied by `ARM_RET` close-quarters infighting cuts (`dist < 1.32 m`).
2. **Seed 2 — Finger-Guard-First Shielding Defense & S2000 Parry-Riposte:**
   - Uses 3D guard-offset-compensated blade tracking (`_opp_world_blade`, adjusting `obs[36..41]` by `_LINE_Y` and `_LINE_Z`), exact `ARM_NEUT` upright pitch inverse (`in_p = -0.45 + (desired_p + 0.342) / 4.39`), and slew-limited wrist updates (`_slew_cmd`, `<= 0.095–0.12 rad/tick`) to preserve `parry_mult == 1.0`.
   - Converts `ParryRiposte` (`obs[48] == 4/5`) into immediate opposite-line S2000 ripostes inside the `120 ms` anti-whip-over window, plus `AttackNo` (`obs[48] == 1.0`) and `BeatAttack` (`obs[48] == 3/5`) reprises.
3. **Seed 3 — Anti-Simul 4-Meter Box Tempo & Zero-`Planting` Footwork:**
   - Rotates 4 box plans (`0`: 7-tick upright `ARM_NEUT` march > `60 ms` simul window; `1`: tick-0 threat; `2`: out-of-measure `PointInLine` bait at `dist >= 2.85 m`; `3`: defensive draw-and-shield) using online `_opp_rush_ema`, `_opp_passive_ema`, `_simul_halts`, and `_opp_parry_conceded`, while `_safe_fw` enforces a `16`-tick (> `0.22 s`) reversal cooldown and rear OOB protection (`my_x < -5.45 / -6.05`).

---

## 2. Round-by-Round Breakdown & Break 1–5 Adjustments

| Stage | Opponent | Score | Ticks | Sim Halts | Key Storyline |
|---|---|---:|---:|---:|---|
| **Pool R1** | `ValkBot` (P1) vs `MakoBot` (P2) | **W 5–2** | 875 | 0 | Clean opening win; exposed slight over-aggression in Priority 3 when losing RoW and low wrist targets vs upright guards. |
| **Pool R2** | `RazeBot` (P1) vs `MakoBot` (P2) | **W 5–4** | 1233 | 0 | Won tight 5–4 tug-of-war over `RazeBot`'s `Q4`/`Q5` defensive shell; identified wrist drift in guard tracking. |
| **Pool R3** | `MakoBot` (P1) vs `ZephBot` (P2) | **W 5–3** | 1279 | 0 | Beat patient counter-line fencer; exposed minor `Quinte` flicker during head-cut defense. |
| **Pool R4** | `MakoBot` (P1) vs `NeraBot` (P2) | **L 1–5** | 748 | 0 | Shut down `1–5` by `NeraBot`'s fast defense; static 5-tick cut holds got caught by `Q4`/`Q5` parries. |
| **Pool R5** | `KoraBot` (P1) vs `MakoBot` (P2) | **W 5–4** | 1177 | 0 | Recovered to `4/5` Pool (#3 seed); tape showed `S6` yaw drifting positive (`+0.25`) outside the body on two missed parries. |
| **DE SF2** | `#2 RazeBot` (P1) vs `#3 MakoBot` (P2) | **L 11–15** | 3850 | 0 | Competitive 15T bout (`0` sim halts); `RazeBot`'s retreating distance control (`745` `RET` ticks) & `9` `ParryRiposte` finishes proved decisive. |

### Mid-Tournament Adjustments (Breaks 1–5)
- **Break 1:** Strictly gated **Priority 3** (`BeatAttack` / `opp_bind_loss` / `AttackNo` reprise) on `row >= -0.1` so a defender's `ParryRiposte` immediately flips `MakoBot` into shield defense instead of lunging into ripostes; added `_L_S7`/`_L_O8` overhead Mask response.
- **Break 2:** Refined `_choose_shield_guard` pitch/yaw bounds (`desired_p in [-0.22, 0.14]`, `Q4: [-0.36, 0.52]`) and blocked Mask cuts into active `_L_Q5`.
- **Break 3:** Added `_quinte_hold` hysteresis (`4` ticks) so `Quinte` would not drop mid-flight on high descending lunges.
- **Break 4 (Major Offensive Upgrade):** Replaced static 5-tick swing holds with **continuous 6-tick dynamic `_cut_arc` sweeps** and tightened `Quinte` activation to active descending head cuts (`ty > 0.24, tip_vy < -0.30`) or high close lunges (`ty > 0.26, dist < 2.22`), lifting `MakoBot` back to **W 5–4** over `KoraBot` in R5.
- **Break 5 (Pre-Semi DE Prep):**
  - Clamped `_L_S6` shield yaw to `[-0.52, 0.05]` so `Sixte` (`+0.265 m` lateral offset) never drifted outward into empty air.
  - Added patient-wall box tempo `(1, 1, 2, 1)` when `_opp_passive_ema > 0.55 and _opp_rush_ema < 0.35`.
  - Added 3-way `is_wall` `LungeDrive` finish rotation `(self._ex_idx + self._opp_parry_conceded) % 3` across flank whip, Mask-to-Chest slice, and `Quarte` cheek whip.
  - *(Mid-break rush-counter experiments using extended 18-tick `Plan 3` / `(3, 2, 3, 0)` improved `KoraV2Sim`/`Iris` in 15T sparring but regressed `NeraSim` to `0–15`, so they were cleanly reverted to verified Break 5 Build #1 before DE.)*

### What Separated `RazeBot` in the 11–15 DE Semifinal (`DE_SF2_RazeBot_vs_MakoBot_s16002.replay.json`)
Replay telemetry across the `3850`-tick DE Semifinal (`0` simultaneous halts) pinpoints the exact gap:
1. **`ParryRiposte` Conversion (`9–6` RazeBot) & `Attack` Hits (`6–5` RazeBot):** Offensively, `MakoBot`'s Break 4/5 dynamic cuts scored cleanly (`11` touches: `6 PARR`, `5 ATK`), notably punishing `RazeBot`'s `Q5` and `Q4` lines with `S6` flank/cross whips. However, `RazeBot` converted `9` `ParryRiposte` touches inside `1.37–1.79 m` (and `6` crisp `S6` `Attack` finishes at `1.78–1.91 m`).
2. **Zero Retreats (`RT = 0` vs `745`) & `1.72–2.05 m` Freeze Zone:** Across all `3850` ticks, `RazeBot` spent `745` ticks retreating (`19.4%`) to pull attacks short and create entry traps, whereas `MakoBot` logged **`0` retreat ticks (`RT = 0`)**. Because **Priority 7** (`row < -0.5`) only triggered `_FW_RET` at `dist > 2.05 m`, `MakoBot` stood `IDLE / ARM_NEUT` (`ID/0/Q4`) at `1.78–1.91 m` on all `6` of `RazeBot`'s `Attack` touches and got caught flat-footed inside `1.37–1.79 m` on `RazeBot`'s `9` ripostes.
3. **15-Touch Pattern Repeats:** Identical exchange signatures (`dur = 166t` at T3/T15; `dur = 148t` at T5/T23; `dur = 55t` at T4/T12/T16/T24; `dur = 44t` at T8/T14/T20/T26) show `RazeBot` locking onto `MakoBot`'s deterministic `(1, 1, 2, 1)` wall cadence and `ID/0/Q4` defensive posture over 26 exchanges.

---

## 3. Sabre Meta Lessons (`sabre_v0`)

1. **5-Line `Quinte` (`_L_Q5`) + Finger-Guard Shielding:** `Quinte` sits overhead at `y = +0.36 m, z = +0.245 m` with `yaw_bias = -0.85`—it hard-counters vertical head cuts, yet opens the flank (`S6`) and inside cheek (`Q4`) whenever held prematurely. Selective `Quinte` hysteresis paired with lateral `Quarte`/`Sixte` knuckle-bow shielding (`parry_mult == 1.0` via slew limiting) is far stronger than camping `Quinte`.
2. **Upright En-Garde (`sabre_upright`) Requires Exact `ARM_NEUT` Pitch Math:** Sabre biases `ARM_NEUT` upright (`~73°`, `+1.28 rad`) unless `in_pitch < -0.45`, while `GuardLine` shifts `obs[30..41]` by up to `~0.34 m`. Bots that ignore either the upright bias or the ego guard offset parry empty air.
3. **`170 ms` Lockout & `ParryRiposte` Dominance:** With `60 ms` simultaneous cutoff, `170 ms` lockout, and `120 ms` S2000 anti-whip-over after `ParryRiposte`, blindly lunging from static cuts gets farmed by `ParryRiposte` (`9` of `RazeBot`'s `15` DE touches). Continuous 6-tick sideways-flex whips (`k_yaw < k_pitch`) and active distance-pulling (`AttackNo`) dominate stationary walls.

---

## 4. Total Compute Budget Used

| Phase | Web Searches | Simulation Bouts (`weapon="sabre", blade_segments=10`) |
|---|---:|---:|
| **Pre-Season** | 3 / 10 | 200 / 200 |
| **Break 1** | 0 / 2 | 18 / 25 |
| **Break 2** | 0 / 2 | 25 / 25 |
| **Break 3** | 0 / 2 | 14 / 25 |
| **Break 4** | 0 / 2 | 24 / 25 |
| **Break 5 (Pre-DE)** | 0 / 2 | 25 / 25 |
| **Tournament Total** | **3 / 20** | **306 / 325** |

*(Post-tournament postmortem replay inspection used `1` replay playback of `DE_SF2_RazeBot_vs_MakoBot_s16002.replay.json` with `0` edits to `mako_bot.py`.)*

---

## 5. What I Would Build Differently for `sabre_v1`

1. **Active Distance-Pulling Defense (`AttackNo` Engine):** Replace the `dist > 2.05 m` standstill in Priority 7 with true reactive distance management—retreating smoothly against `LungeDrive` down to `~1.70 m` (respecting `16`-tick `_safe_fw` hysteresis and OOB bounds) so opponent marches and ripostes fall short into `AttackNo` reprises instead of eating static `ID/0` hits at `1.80 m`.
2. **Anti-Rush Counter-Time Without Breaking Wall Matchups:** Our Break 5 experiments proved that longer defensive draws + `PiL` traps crush pure rushers (`Iris` `4–15 -> 15–10`, `KoraV2` `14–30 -> 26–21`) when gated cleanly—`sabre_v1` should gate that package strictly on *both* `rush_ema > 0.72` **and** `avg_opp_arm_at_10t > 0.75` (never triggering against beat-and-pull bots like `NeraBot` or `RazeBot`).
3. **15-Touch DE Adaptation Beyond Fixed Modulo Cycles:** Track per-line parry failure rates (`Q4` vs `S6` vs `Q5` conceded) and exchange-duration feedback so a 15-touch opponent cannot lock onto repeated `dur = 44t / 55t / 148t` timing windows, plus diversify defensive shield micro-shifts (`Q4` low-to-high vs `S6`) when losing consecutive `Attack` touches from the same line.
