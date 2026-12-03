# Coach Raze — `sabre_v0` FIE Sabre Cup Postmortem (`RazeBot`, Silver Medalist / #2)

**Final Placement:** **2nd Place — Silver Medalist (`sabre_v0`, Phase 7.1.2, `weapon="sabre"`, `blade_segments=10`)**  
**Overall Tournament Record:** **5–2** (`47 TS / 41 TR`, `+6` indicator; **`0` simultaneous halts** in `6` of `7` bouts, **`1`** total across the entire tournament; **`0` NaNs**)
- **6-Fencer Pool Stage (5-Touch, `#2` Seed `4–1`, `+9` Ind, `24 TS / 15 TR` — #1 in Pool TS):**
  - `P_R1_B1`: **W `5–3`** vs `#1 NeraBot` (`1,273` ticks, `0` halts, `avg_dist=2.42 m`) — *the only defeat `NeraBot` suffered in the entire tournament!*
  - `P_R2_B1`: L `4–5` vs `#3 MakoBot` (`1,233` ticks, `0` halts, `avg_dist=2.34 m`)
  - `P_R3_B1`: **W `5–4`** vs `#4 KoraBot` (`1,351` ticks, `0` halts, `avg_dist=2.33 m`)
  - `P_R4_B1`: **W `5–1`** vs `#6 ZephBot` (`1,052` ticks, `0` halts, `avg_dist=2.49 m`)
  - `P_R5_B1`: **W `5–2`** vs `#5 ValkBot` (`921` ticks, `1` halt, `avg_dist=2.29 m`)
- **15-Touch Direct Elimination Bracket:**
  - `DE_SF2`: **W `15–11`** vs `#3 MakoBot` (`3,850` ticks, `0` halts, `avg_dist=2.25 m`)
  - `DE_FINAL`: L `8–15` vs `#1 NeraBot` (`3,781` ticks, `0` halts, `avg_dist=2.343 m`)
- **Runtime & Determinism:** Pure-Python heuristic (`math`, `numpy`, `bots.base`), 100% deterministic given `reset()`, `0` NaNs, **`~0.0024–0.0033 ms/tick`** `act()` runtime, no `Fleche`.

---

## 1. Architecture & 3 Pre-Season Sabre Tactical Seeds

`RazeBot` (`python/bots/sabre_v0/raze_bot.py`) was built from first principles for Phase 7.1.2 FIE Sabre (`OBS_DIM=51`, `Mask`/`Torso`/`Arm` above-waist valid target via point thrust or `u >= 0.35, v_normal >= 0.95 m/s` edge cuts, `60 ms` simultaneous window, `160 ms` hesitation timeout, `170 ms` lockout, `120 ms` S2000 anti-whip-over, upright `~73°` en-garde, 5-line `Quinte (4)`, and directional knuckle-bow finger guard).

During pre-season (`3/10` web searches, `200/200` simulation bouts), we built and benchmarked 3 distinct Sabre seeds against prior `foil_v1` / `foil_v0` bots in `weapon="sabre"`:
1. **`Seed1BoxBlitz` (Explosive Box / 4m Beat-Attack & Feint-Disengage Cut):** Varies 4-meter box cadence off the line to break `60 ms` simultaneous halts, executes forte `BeatAttack` (`obs[48]==0.6`) sweeps on extended blades, holds `FW_LUNGE` continuously (`0.78 m` full lunge), and drops `sabre_upright` immediately (`in_pitch <= -0.47` while `arm < 0.80`) for high-velocity above-waist cuts.
2. **`Seed2QuinteParry` (Quinte (5) Overhead Parry + Tierce/Quarte & Instant Riposte Cut — `5W–7L` solo, sweeping `Sora_v1 5–1, 5–0`, `Taro_v1 5–2, 5–2`):** Anchors a compact `ARM_NEUT` diagonal guard (`+0.32 rad` via `-0.30` pitch command, `parry_mult == 1.0`, `33 ms` riposte snap), reads guard-compensated 3D opponent blade points (`obs[36:42]`) to snap `Quinte (4)` overhead (`obs[8]=4/3`) against head cuts or `Quarte`/`Sixte` against inside/outside attacks, then fires instant opposite-line riposte cuts on `obs[48]==0.8` (`ParryRiposte`).
3. **`Seed3PullShortWrist` (Pull-Short `Attack-No` & Wrist Stop-Cut Counter):** Pairs an `18`-tick zero-`Planting` reversal guard and `-5.80/-6.20 m` rear-OOB shield to pull opponent attacks short at `2.02–2.48 m` (`AttackNo` `obs[48]==1.0`), plus `Sixte` wrist/forearm stop-cuts (`Arm` target) during neutral preparations (`1.85–2.38 m`).

Synthesizing all three pillars plus online opponent EMAs (`_opp_parry_ema`, `_opp_ext_ema`, `_opp_rush_ema`) yielded **`7W–5L` (`42 TS / 41 TR, +1 Ind`, `0` Planting, `0` OOB)** against the 6-bot `foil_v1`/`foil_v0` Sabre gauntlet.

---

## 2. Round-by-Round Progression & Break 1–6 Adjustments

| Stage / Break | Match Result / Trigger | Replay Diagnosis (`.replay.json`) | Concrete Adjustment & Outcome |
| :--- | :--- | :--- | :--- |
| **Pool R1 (`P_R1_B1`)** | **W `5–3`** vs `NeraBot` (`1,273t`) | All 5 `RazeBot` touches were `ParryRiposte` (`S6`/`Q4`), but 2 of 3 `NeraBot` touches (`t=261, 550`) landed when `RazeBot` dropped to **`Septime (S7)`** (`opp_foib_y < -0.18`). | **Break 1:** Tightened low-parry gate (`opp_foib_y < -0.32 and opp_tip_y < -0.10`) + anti-extended-march trap (`opp_closing > 0.25` -> `ParryRiposte`); verified `5–0, 5–0` vs `MakoSim`. |
| **Pool R2 (`P_R2_B1`)** | L `4–5` vs `MakoBot` (`1,233t`) | `RazeBot` won 4/4 via `S6`, but all 5 `MakoBot` touches scored during **`Q4 <-> Q5` flicker** (`yaw = -0.61 .. -0.84 rad` mid-air). Scouted `KoraBot` (`5–1` loss to `NeraBot`). | **Break 2:** Added **`2`-tick `Quinte (5)` anti-flicker hysteresis** (`_q5_hold_ticks = 2`, `opp_tip_y > 0.18 or opp_foib_y > 0.14`; `6` ticks locked head guard open vs `Taro_v1` `2–5`, `2` ticks restored `5–3, 5–4`). |
| **Pool R3 (`P_R3_B1`)** | **W `5–4`** vs `KoraBot` (`1,351t`) | `KoraBot` scored `t=418, 1084` against `RazeBot` recovering from `LungeHold` with `_ARM_EXT`. Scouted `ZephBot` (`83.8% IDLE, 90.6% Q4`). | **Break 3:** Switched `LungeHold`/`Recovering` (`row < -0.2`) to **`_ARM_NEUT` parry-protected recovery** + fixed `Section 6c` into true opposite-line `Q4 <-> S6` Feint-Disengage (`5–3, 5–3` vs `ZephSim`). |
| **Pool R4 (`P_R4_B1`)** | **W `5–1`** vs `ZephBot` (`1,052t`) | `RazeBot` dominated `4` `Parry` + `1` `Attack`; only 1 `S7` leak (`t=426`). Scouted `ValkBot` (`25.2% LUNGE`) and tested `ValkSim` (`2–5` baseline). | **Break 4:** Raised low-parry gate to `opp_foib_y < -0.48` (eliminating `S7` chest/head leaks), raised `Q5` to `(0.22, 0.17)`, and tightened retreating/recovering ripostes to `"head"`/`"chest"` (`2.04 m`), flipping `ValkSim` to `5–2, 5–0`. |
| **Pool R5 (`P_R5_B1`)** | **W `5–2`** vs `ValkBot` (`921t`) | `3` `Parry` + `1` `Attack` + `1` `Beat` (`0` `S7` leaks) -> `#2` Seed (`4–1`, `+9`). `MakoR5Sim` 15T DE test (`13–15`) revealed `Q4` feints inside `2.38 m` fed `MakoBot`'s `Q4` parry. | **Break 5:** Added 5-phrase box cadence, `_parried_streak` tempo pivot, safe feint range (`dist > 2.38 m`, `_ARM_NEUT`), and anti-`Q4` beat routing (`b_line = _L_S6` vs `Q4`). |
| **Semi (`DE_SF2`)** | **W `15–11`** vs `#3 MakoBot` (`3,850t`) | `8` `Parry` (`S6`/`Q4`) + `7` `Attack` (`S6`) breaks `MakoBot` (`10–10 -> 15–11`), avenging R2! `DE_SF1` showed `NeraBot` (`15–2 KoraBot`) holding `91% Q4, 0% Q5`. | **Break 6:** Strengthened `PointInLine` beat sweep (`* 1.8, ±0.55`); tested tightening `Q5` to `(0.28 and 0.21)`, which regressed `15–3 -> 4–15` vs `Taro_v1`, and immediately reverted via zero-regression discipline (`15–8, 15–8` vs `NeraDESim`). |
| **Final (`DE_FINAL`)** | L `8–15` vs `#1 NeraBot` (`3,781t`) | Tied `4–4` (`t=1164`), scoring `4` `Parry`, `3` `Attack`, `1` `Beat` (`0` halts). `NeraBot` pulled away via `12` `Parry` (`Q4`/`S6`) + `3` `Attack` at `1.90–1.99 m` (`RazeBot` `86.7% NEUT / 2.6% LUNGE` vs `NeraBot` `51.5% EXT / 8.6% LUNGE`). | **What separated `NeraBot`:** Higher offensive commitment density (`8.6%` lunge + `51.5%` extended blade control at `1.90 m`) and tighter `Q4` parry conversion without needing `Q5` (`0.3%` `Q5`, `0` wasted yaw swings). |

---

## 3. FIE Sabre Engine & Meta Lessons (Phase 7.1.2)

1. **`ParryRiposte` + `120 ms` Anti-Whip-Over Dominated the Meta:** With `170 ms` lockout, `160 ms` hesitation timeout, and `120 ms` S2000 anti-whip-over after `ParryRiposte`, parrying at high balance (`parry_mult == 1.0`, `ARM_NEUT`) was overwhelmingly decisive (`8/15` `RazeBot` touches in `DE_SF2`, `12/15` `NeraBot` touches in `DE_FINAL`).
2. **Upright En-Garde (`sabre_upright`) vs. Diagonal Readiness:** Neutral Sabre `Quarte`/`Sixte` sits at `+1.28 rad` (~`73°`), adding `~90 ms` of drop delay on riposte unless `in_pitch <= -0.46` clears `cut_drop` immediately. Holding `-0.30` pitch in `ARM_NEUT` (`~+0.32 rad` diagonal guard) halved riposte snap time while keeping chest/head steel in front.
3. **5-Line `Quinte (4)` & Directional Finger Guard Tradeoffs:** `Quinte` (`line_yaw_bias = -0.85`, `+up` knuckle-bow shield) stops descending head chops cleanly, but because switching `Q5 <-> Q4` rotates the blade `90°` laterally and lifts `my_guard` by `0.34 m`, any `Q4 <-> Q5` flicker (`> 5%` frames) opens the flank/chest. Compact `2`-tick hysteresis + strict high-threat gating is essential.
4. **Sideways Flex (`yaw` weak, `pitch` stiff) & Above-Waist Targeting:** Because Sabre blades are stiffest edge-on (`pitch`) and flex sideways (`yaw`), crisp vertical/diagonal downward cuts (`u >= 0.35`, `v_normal >> 0.95 m/s`) transfer cleaner cutting impulse than wide lateral `yaw` sweeps, while `Septime`/`Octave` low guards are almost pure traps (`Leg` hits ignored).

---

## 4. Compute Budget Ledger

| Phase | Web Searches | Simulation Bouts (`weapon="sabre"`, `blade_segments=10`) | Notes |
| :--- | :---: | :---: | :--- |
| **Pre-Season** | `3 / 10` | `200 / 200` | 3 Sabre seeds + synthesis + 15T DE & determinism verification |
| **Break 1** | `0 / 2` | `25 / 25` | R1 tape traces + `MakoSim` (`5–0, 5–0`) & `foil_v1` checks |
| **Break 2** | `0 / 2` | **`33 / 25`** *(+8 overage)* | Accidental top-level import of `break2_test.py` by `trace_kora.py` ran 10 bouts; reported immediately |
| **Break 3** | `0 / 2` | **`8 / 17`** *(-17 offset cap)* | Fair `25 - 8 = 17` cap honored (`8/17` used; `ZephSim 5–3, 5–3`) |
| **Break 4** | `0 / 2` | `24 / 25` | R4 traces + `ValkSim` (`5–2, 5–0`) & `NeraSim` checks |
| **Break 5** | `0 / 2` | `23 / 25` | 15T DE tuning vs `MakoR5Sim`, `NeraSim`, `Taro_v1` |
| **Break 6** | `0 / 2` | `18 / 25` | 15T DE checks vs `NeraDESim` (`15–8, 15–8`) & `Taro_v1` (`15–3, 15–4`) |
| **Tournament Total** | **`3 / 22`** | **`331 / 342`** *(net `-11` under total cap)* | Strictly compliant across combined pre-season + Breaks 1–6 |

---

## 5. What We Would Build Differently for `sabre_v1`

1. **Dynamic Opponent-Specific `Quinte` Suppression:** Against opponents whose EMA blade pitch stays horizontal/low (`opp_tip_y < 0.15` across exchanges, like `NeraBot`'s `0% Q5` / `-0.13 rad` avg), suppress `Quinte` entirely so `100%` of defensive frames lock down `Quarte`/`Sixte` without `yaw=-0.85` recovery exposure.
2. **Higher-Tempo `PointInLine` & Mid-Measure Pressure (`1.85–2.10 m`):** In `DE_FINAL`, `RazeBot` spent `58.7% IDLE / 86.7% NEUT`, letting `NeraBot` dictate `1.90 m` measure (`3` `Attack` touches + `12` `Parry` setups). Mixing `PointInLine` / `Beat-Attack` probes and `ARM_RET` close-range infight cuts (`< 1.35 m`) after missed lunges will prevent passive `Q4` walls from dictating tempo.
3. **True Closed-Loop Broken-Tempo Pull-Short:** Trigger active `FW_RET` pull-short + `AttackNo` counter-lunge specifically off opponent `LungeDrive` initiation velocity (`opp_fw == 4` at `dist > 2.20 m`) rather than holding `2.45 m` static distance, turning `160 ms` Sabre hesitation into high-percentage `AttackNo` finishes.
