# Coach Kora — `sabre_v0` FIE Sabre Cup Postmortem (`KoraBot`, #4 Seed / DE Semifinalist)

**Final Placement:** **#4 Semifinalist (`2–3` Pool, `-1` Ind, `19 TS / 20 TR` | `0–1` DE)** (`weapon="sabre"`, `blade_segments=10`, Phase 7.1.2 engine)
- **Pool Stage (5-Touch):**
  - `P_R1_B3`: **W `5–3`** vs `ZephBot` (`2,435` ticks, `0` sim halts, `avg_dist=2.53 m`)
  - `P_R2_B2`: L `1–5` vs `NeraBot` (`665` ticks, `0` sim halts, `avg_dist=2.34 m`)
  - `P_R3_B1`: L `4–5` vs `RazeBot` (`1,351` ticks, `0` sim halts, `avg_dist=2.33 m`)
  - `P_R4_B2`: **W `5–2`** vs `ValkBot` (`962` ticks, `1` sim halt, `avg_dist=2.43 m`)
  - `P_R5_B3`: L `4–5` vs `MakoBot` (`1,177` ticks, `0` sim halts, `avg_dist=2.28 m`)
- **15-Touch Direct Elimination (`DE_SF1`):**
  - `DE_SF1`: L `2–15` vs `#1 NeraBot` (`2,147` ticks, `0` sim halts)
- **Runtime & Stability Invariants (Verified Across All 6 Tournament Replays, `8,737` Ticks):** **`0` `Planting` ticks**, **`0` illegal `Fleche` commands**, **`0` rear-boundary OOB losses**, **`0` NaNs**, **`~0.0024–0.0034 ms/tick`** pure-Python runtime, **100% deterministic** given `reset()`.

---

## 1. Architecture & 3 Pre-Season Sabre Seeds

`KoraBot` ([kora_bot.py](file:///Users/dylan/fencing/python/bots/sabre_v0/kora_bot.py)) was built from scratch specifically for Phase 7.1.2 FIE Sabre (`OBS_DIM = 51`, `170 ms` lockout, `60 ms` simultaneous window, `160 ms` hesitation timeout, `120 ms` S2000 anti-whip-over, upright `~73°` Sabre en-garde, 5-line `Quinte (4)` overhead parry, directional knuckle-bow finger guard, sideways-flexing blade cross-section, and banned `Fleche`).

### Three Pre-Season Tactical Seeds (`178 / 200` Bouts, `3 / 10` Web Searches)
1. **Seed 1 — `Seed1_HybridCutThrustV3` (Hybrid Point-Thrust & Overhead/Flank Cut):**
   - Implemented an exact closed-form inverse (`_sabre_wrist_cmd`) of `fencer.rs:1011-1056`'s Sabre `Quarte`/`Sixte` upright-to-horizontal pitch transition (`in_pitch in [-0.45, -0.10]`), plus `Septime`/`Octave` (`-0.14` pitch) and `Quinte` (`+0.08` pitch, `-0.85` yaw).
   - Attacked `Quinte` guards with flat `Sixte`/`Quarte` `torso` thrusts, attacked `Quarte`/`Sixte`/low guards with downward `head`/`flank` edge cuts (`u >= 0.35`, `v_normal >= 0.95 m/s`), and beat upright Sabre `foible` nodes (`3/4` blade up to `+0.78 rad`). Swept `TaroBot` `5–0 / 5–0` in `weapon="sabre"` (`3W–5L, -3 Ind` vs `foil_v1` bots).
2. **Seed 2 — `Seed2_ParryCounterV3` (5-Line Parry-Counter-Riposte):**
   - Held high-balance `ARM_NEUT` (`parry_mult == 1.0`) 3D blade-tracked `Quinte (4)` overhead head parries and `Quarte (0)` / `Sixte (1)` knuckle-bow parries (`GuardBlock`), firing immediate `<160 ms` opposite-line ripostes, `AttackNo` (`obs[48] == 1.0`) reprises, and lunge-abort counter-parries (`_FW_REC`). Went **`5W–3L (+4 Ind)`** vs `foil_v1` bots (`IrisBot 5–0 / 5–2`, `SoraBot 5–3 / 3–5`, `TaroBot 5–2 / 5–2`).
3. **Seed 3 — `Seed3_BrokenRhythmV3` (Broken-Rhythm Box-to-Long-Attack):**
   - Varied box openers across `BEAT`, `PULL`, `HIGH_MARCH` (4-tick micro-hesitation safely under `160 ms`), and out-of-measure `PointInLine` (`>= 2.80 m`) to avoid `60 ms` simultaneous halts and beat `KaelBot` (`5–4 / 5–4`).

**Synthesized Pre-Season `KoraBot`:** Unified all three engines with a zero-Planting `16`-tick reversal guard, `-5.55 / -6.05 m` rear-OOB shield, forearm stop-cuts strictly gated to actively advancing preparations (`opp_fw in (1, 2)`), and online within-bout `_plan_scores` + EMA adaptation (`5–1 / 5–1` vs `Synth_SabreQuinteWall`, `5–0 / 5–0` vs `Synth_SabreBoxRusher`, `5–2 / 5–3` vs `Seed3`).

---

## 2. Round-by-Round Breakdown & Break 1–5 Evolution

| Round / Break | Result / Scouted Findings | Key Diagnosis & Code Adjustments |
| :--- | :--- | :--- |
| **Pool R1 (`P_R1_B3`)** | **W `5–3`** vs `ZephBot` (`2,435t`, `0` sim) | Beat `ZephBot`'s `Quinte (49.8%)` / `Quarte (45.1%)` retreat wall, but leaked `2` `ParryRiposte` touches (`t=273, 795`) to `+0.34..+0.36` overhead ripostes over our `-0.18` `Q4` parry. |
| **Break 1** (`0/2` searches, `25/25` bouts) | Scouted `NeraBot` (`3–5` vs `RazeBot`: tick-0 `(Adv, Ext, Q4, -0.20, 0.04)`, `BeatAttack` at `2.26 m`, `Q4: 73.4%`) | **Fixed `_exchange_start_sd` bug:** `_prev_score_diff` had been overwritten during the 60-tick `TouchScored` pause (`phase == 2`), zeroing `score_delta` in `_on_exchange_end()`. Raised `_parry_3d()` high-line ceiling (`0.28 -> 0.38`) and widened `Quinte` trigger. |
| **Pool R2 (`P_R2_B2`)** | **L `1–5`** vs `NeraBot` (`665t`, `0` sim) | `NeraBot` (`Q4/S6`, `p=-0.05..-0.09`) hit over `KoraBot`'s `ARM_NEUT Q4` (`p=-0.21..-0.22`) `4` times (`t=49, 277, 441, 557`), even winning `Parry`/`Beat` against our lowered foible. |
| **Break 2** (`0/2` searches, `25/25` bouts) | Scouted `RazeBot` (`4–5` vs `MakoBot`: `(Adv, Neut, Q4, -0.30, 0)` prep, `K5: 26.7%`, sudden `S6` lunges) | **Point-Up Parry Floor (`_parry_3d()`):** Raised `Q4`/`S6` floor from `-0.22` to `+0.06` (`-0.08` only if `pt[1] < -0.10`) and `PARRY_WALL` idle pitch to `+0.25`. **Deadlock-Free `Section 3`:** Gated passive `Beat` defense past `42` ticks so sweep taps don't indefinitely refresh `BeatAttack`. |
| **Pool R3 (`P_R3_B1`)** | **L `4–5`** vs `RazeBot` (`1,351t`, `0` sim) | `KoraBot` scored `4/4` attacking touches (`t=284, 418, 1084, 1211`), but `Section 3`'s `opp_fw == LungeDrive` trigger forced `KoraBot` to freeze and surrender active `row > 0.25` attacks (`4` times: `t=528, 742, 856, 970`). |
| **Break 3** (`0/2` searches, `25/25` bouts) | Scouted `ValkBot` (`1–5` vs `NeraBot`, `5–3` vs `ZephBot`: `Q4 -0.26` defense, `47.4%` high `Lunge` spam) | **`Section 3` RoW Gate:** Gated `opp_fw == LungeDrive` parry trigger behind `row < 0.25` so `KoraBot` finishes earned attacks. Raised `p_floor = +0.16` vs high `LungeDrive` threats (`opp_tip_y >= 0.0`). |
| **Pool R4 (`P_R4_B2`)** | **W `5–2`** vs `ValkBot` (`962t`, `1` sim) | Clean bubble win (`4` touches in `1.89–2.25 m`); only minor leak (`t=839`, `sep=1.34 m`) from holding `_FW_ADV` (`StepReach`) while `my_cd > 0`. |
| **Break 4** (`0/2` searches, `21/25` bouts) | Scouted `MakoBot` (`1–5` vs `NeraBot`: `6t` Q4 prep -> `(Adv, Ext, S6, +0.25, +0.50)`, `K5: 2.5%`) | **Close-Range Over-Run Guard (`act()`):** Clamped `_FW_ADV -> _FW_IDLE` when `sep <= 1.85 m` to terminate `StepReach` cleanly before colliding onto a defender's forte. |
| **Pool R5 (`P_R5_B3`)** | **L `4–5`** vs `MakoBot` (`1,177t`, `0` sim) | Rallied `1–3 -> 4–4` via `3` straight `ParryRiposte` touches (`t=670, 784, 944`), dropping `4–5` at `t=1057` (`Q4 +0.03` vs `MakoBot S6 +0.22`). Clinched `#4` DE seed. |
| **Break 5** (`0/2` searches, `12/25` bouts) | Scouted `NeraBot` (`5–2` vs `ZephBot`: `K5: 0%`, `Q4: 88.8%`, `p=-0.21..-0.40` on abort, mixed `-0.34`/`+0.30` `S6`) | **15T DE Bandit Resilience:** Relaxed `_plan_scores` viable floor (`-0.45 -> -1.25`) with `0.75` decay clamped `[-2.0, 2.5]`. Added `p_floor = -0.18` in `_parry_3d()` strictly when `pt[1] < -0.14 and opp_tip_y < 0.05`. |
| **DE Semifinal (`DE_SF1`)** | **L `2–15`** vs `#1 NeraBot` (`2,147t`, `0` sim) | `0` Planting, `0` OOB, `0` simuls, `0` Fleche. Forensic diagnosis below. |

### Why `#1 NeraBot` Dominated Both H2H Matchups (`1–5` in R2, `2–15` in `DE_SF1`)
1. **Standing Chest-Guard Dip (`p = -0.08..-0.18` vs `NeraBot`'s Flat `-0.05..-0.11`):** In `DE_SF1`, `NeraBot` stayed razor-flat in `Q4`/`S6` at `p = -0.05..-0.11`. When `NeraBot` lunged (`hip = 0.58 m`), `NeraBot`'s blade sat lower than `KoraBot`'s standing `1.36 m` guard (`pt[1] < -0.10`), triggering `KoraBot`'s `-0.08` / `-0.18` `p_floor` in `_parry_3d()`. That angled `KoraBot`'s `Q4` blade downward at **`p = -0.08..-0.18`** (`t=49, 311, 479, 1034, 1144, 1254`), allowing `NeraBot`'s flat `-0.05..-0.09` thrusts/cuts to strike `KoraBot`'s lowered foible (`Parry`/`Beat`) and score over `KoraBot`'s guard (`10` `Parry` + `3` `Beat` touches!).
2. **Unbeaten Attacks Into `NeraBot`'s `Q4` Forte:** On `t=167, 588, 705, 863, 1669, 1787`, `KoraBot` lunged into `NeraBot`'s compact `Q4`/`S6` guard without first securing `BeatAttack` (`opp_bl == 0.00`), got parried, aborted (`fw=6`), and ate `NeraBot`'s immediate `-0.05..-0.11` riposte.
3. **Simulation Gap in Break 5 Scouting:** Our `NeraBotR5Sim` model tested `-0.32` low cuts on even exchanges (overfitting to `MakoBot vs NeraBot` `t=174, 553`), whereas in `DE_SF1` `NeraBot` attacked flat at `-0.05..-0.11` (`14/15` touches) and won `13/15` touches via `Parry`/`Beat`.

---

## 3. Sabre Meta Lessons (Phase 7.1.2)

1. **Never Angle Standing `Quarte`/`Sixte` Parries Negative Against Sabre Attacks:** Because a lunging opponent's hip drops `0.26–0.38 m` (`0.84 -> 0.58/0.46 m`), chasing `opp_foible` `pt[1]` below `0.0 rad` points your blade downward at the floor, exposing your chest/mask and presenting your foible to the attacker's forte. Point-up guards (`+0.15..+0.45 rad`) keep your forte and knuckle-bow directly in front of valid torso/mask targets.
2. **`ParryRiposte` + `170 ms` Lockout Dominates Over-Extended Marches:** With `170 ms` lockout and `120 ms` S2000 anti-whip-over, a defender who cleanly wins `ParryRiposte` (`GuardBlock` or forte-on-foible) and fires a flat `-0.05..-0.12` riposte scores reliably before a parried attacker can recover and counter-parry.
3. **Upright En-Garde (`~73°`) & Exact Pitch Inversion:** Sabre's `sabre_upright` blend (`fencer.rs:1011`) turns `in_pitch in [-0.45, -0.10]` under `ARM_NEUT` into a steep non-linear drop (`+1.28 -> -0.34 rad`), and `is_attacking_sabre` requires `|root_pitch| <= 0.85`. Any bot ignoring that curve floats unintentionally at `+0.65 rad` or dips below chest height.
4. **Exposed Forearm Target (`sep ~ 2.40 m`) & `Quinte (4)` Tradeoff:** Extending `ARM_EXT` early in the box exposes the wrist/forearm as a `~1.75 m` valid target, while `Quinte (4)` pulls the wrist tight above the head (`reach <= 0.14 m`) and leaves torso/flank open to flat `-0.10` thrusts if overused (`>20%`).

---

## 4. Total Compute Budget Used

| Stage | Web Searches | Simulation Bouts (`sabre`, `10`-seg) |
| :--- | :---: | :---: |
| **Pre-Season** | `3 / 10` | `178 / 200` |
| **Break 1** | `0 / 2` | `25 / 25` |
| **Break 2** | `0 / 2` | `25 / 25` |
| **Break 3** | `0 / 2` | `25 / 25` |
| **Break 4** | `0 / 2` | `21 / 25` |
| **Break 5** | `0 / 2` | `12 / 25` |
| **Total** | **`3 / 20`** | **`286 / 325`** |

---

## 5. What We Would Build Differently for `sabre_v1`

1. **Strict Point-Up Chest Floor (`p_floor >= +0.10 rad` Always in `Quarte`/`Sixte`):** Never chase low `pt[1]` downward in high lines; use **arm extension/line switches (`Quarte <-> Sixte`, `Quinte`)** and **compact lateral forte sweeps** while keeping `p_rad in [+0.12, +0.48]` so flat `-0.05` lunges always hit our forte rather than sailing over a dipped foible.
2. **True `Beat-Before-Lunge` Verification (`opp_bl > 0.12` Gate):** Never commit to `LungeDrive` inside `2.20 m` against a poised `Q4`/`S6` defender unless `opp_bl > 0.12`, `reason in (BeatAttack, ParryRiposte, AttackNo)`, or we are executing a **disengage/compound feint-cut** (`Q4` high feint -> `S6` flank/cheek cut) timed to slip past their parry sweep.
3. **Active Second-Intention Pull-Back (`Recover` + Distance Break):** Against strong `Q4` parry-riposte bots like `NeraBot`, pair a short micro-advance feint (`2.45 m`) with an immediate `StepReach` retreat (`2.55 -> 2.75 m`) to pull their riposte/lunge short into `AttackNo` (`160 ms` timeout) instead of standing stationary at `1.67–1.92 m`.
4. **Automated Replay-Fidelity Scouting:** Extract opponent empirical `(pitch, yaw, line, arm)` distributions per `(sep, row, fw)` bucket directly from `.replay.json` tapes rather than hand-approximating opponent models, preventing overfitting to rare outlier touches (`-0.32` vs `-0.07`).
