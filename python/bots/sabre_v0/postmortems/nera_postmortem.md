# Coach Nera — `sabre_v0` FIE Sabre Cup Postmortem (`NeraBot`, Tournament Champion)

**Final Placement:** **1st Place — Champion (`sabre_v0`, Phase 7.1.2, `weapon="sabre"`, `blade_segments=10`)**
- **Full Tournament Record:** **`6–1` overall** (`53` TS / `20` TR, `+33` Ind; **`0` simultaneous halts across all 7 bouts**)
- **Pool Stage (5-Touch, 6-Fencer Round Robin):** **`#1` Overall Seed (`4–1`, `23` TS / `10` TR, `+13` Ind)**
  - `P_R1_B1`: L `3–5` vs `RazeBot` (`1,273` ticks, `0` halts, `avg_dist = 2.42 m`)
  - `P_R2_B2`: **W `5–1`** vs `KoraBot` (`665` ticks, `0` halts, `avg_dist = 2.34 m`)
  - `P_R3_B3`: **W `5–1`** vs `ValkBot` (`705` ticks, `0` halts, `avg_dist = 2.36 m`)
  - `P_R4_B3`: **W `5–1`** vs `MakoBot` (`748` ticks, `0` halts, `avg_dist = 2.32 m`)
  - `P_R5_B2`: **W `5–2`** vs `ZephBot` (`1,353` ticks, `0` halts, `avg_dist = 2.63 m`)
- **15-Touch Direct Elimination Bracket:**
  - `DE_SF1`: **W `15–2`** vs `#4 KoraBot` (`2,147` ticks, `0` halts, `avg_dist = 2.34 m`)
  - `DE_FINAL`: **W `15–8`** vs `#2 RazeBot` (`3,781` ticks, `0` halts, `avg_dist = 2.343 m`, `finalHash = 9a6ae23f6b36415a`)
  - **Closing Streak:** `6` straight wins (`50–15` total touches after dropping Pool R1 `3–5` to `RazeBot`).
- **Telemetry & Invariants:** Pure-Python deterministic heuristic ([`nera_bot.py`](file:///Users/dylan/fencing/python/bots/sabre_v0/nera_bot.py)), **`0` NaNs**, **`no Fleche`**, **`~0.0024–0.0033 ms/tick`** runtime, **`0` `Planting` ticks** in 15T DE verification.

---

## 1. Architecture & 3 Pre-Season Sabre Seeds

`NeraBot` was built from first principles around the **Phase 7.1.2 FIE Sabre** physics and RoW engine ([`sabre.rs`](file:///Users/dylan/fencing/crates/sim-core/src/rules/sabre.rs), [`foil.rs`](file:///Users/dylan/fencing/crates/sim-core/src/rules/foil.rs), [`fencer.rs`](file:///Users/dylan/fencing/crates/sim-core/src/fencer.rs), [`collision.rs`](file:///Users/dylan/fencing/crates/sim-core/src/collision.rs), [`blade.rs`](file:///Users/dylan/fencing/crates/sim-core/src/blade.rs), [`obs.rs`](file:///Users/dylan/fencing/crates/sim-core/src/obs.rs)).

During Pre-Season (`3 / 10` web searches, `200 / 200` simulation bouts), we prototyped and benchmarked **3 distinct Sabre tactical seeds**:
1. **`Seed1_PhaseSM` (9-Priority RoW Phase State Machine):** Explicit priority cascade covering `LungeHold -> FW_REC` exit, `ParryRiposte` (`rsn == 4`), `bind_loss` escape (`obs[49] > 0.14`), anti-`PointInLine` (`rsn == 1`) beat-and-lunge, `AttackNo` / opponent recovery reprises (`rsn == 5` or `opp_fw in {LHOLD, REC}`), parry/pull-short defense (`row < -0.5`), stop-cut in preparation, anti-parry-wall beat-first (`opp_parry_conceded >= 1` or `opp_idle_ticks >= 12`), and a 4-cadence neutral `4 m` box rotation.
2. **`Seed2_CounterTime` (Distance & Reversal-Safe Counter-Time):** Focused on `Zero-Planting` footwork transitions (`_safe_fw` + `16`-tick reversal cooldown), `pull_short` into `AttackNo` reprises (`dist > 1.82 m` on non-lunge attacks), and defensive `Quinte` (`_L_Q5 = 4`) / `Quarte` (`_L_Q4 = 0`) / `Sixte` (`_L_S6 = 1`) containment.
3. **`Seed3_UprightWhip` (Active Whip-Cut Geometry & Cross-Line Ripostes):** Exploited Sabre's upright guard offset (`_GUARD_DY`, `_GUARD_DZ`), hip-drop compensation (`_my_lunge_ticks` vs `_opp_lunge_ticks`), and cross-line `Q4 <-> S6` cut swings satisfying `detect_sabre_cut` edge-velocity requirements (`u >= 0.35`, `v_normal >= 0.95 m/s`) while staying below the `SABRE_HESITATION_TIMEOUT_SECS = 0.160 s` limit.

**Synthesized `NeraBot`:** Merged Seed 1's 9-priority RoW hierarchy and 4-cadence box diversity, Seed 2's Zero-Planting `_safe_fw` chassis and `pull_short` defense, and Seed 3's adaptive chest/head parry selector (`_parry_select`) + continuous whip-cut generator (`_whip_cut`).

---

## 2. Round-by-Round Breakdown & Break 1–6 Adjustments

| Stage / Break | Match Result / Budget | Forensic Tape Diagnosis & Action Taken |
| :--- | :--- | :--- |
| **Pool R1 -> Break 1** | L `3–5` vs `RazeBot` (`0/2` s, `25/25` b) | R1 tape showed `NeraBot` leading `3–1` via `Beat` and `Atk` before losing `4` straight points to `RazeBot` `PRip`s (`0` `Atk` conceded); scouting `KoraBot` showed an extended upright marcher (`73% Ext`). **Applied Break 1 updates:** 2-tier chest parry pitch (`-0.415` when `n3_y_chest > 0.05`, `-0.47..-0.52` otherwise), defensive `Octave`/`Septime` only on low non-lunges (`n3_y_chest < -0.26`), `Quinte` clamped inside `dist < 2.25 m`, outer-measure counter-beat (`2.05..2.42 m`) vs extended marchers, and Zero-`Planting` `_safe_fw` direction fallback (`|my_vx| <= 0.05` + `rev_cool = 16`). |
| **Pool R2 -> Break 2** | **W `5–1`** vs `KoraBot` (`0/2` s, `25/25` b) | `KoraBot` fell in `665` ticks. Scouting `ValkBot` R1/R2 tapes showed clean chest cuts & fast parries. **Applied Break 2 updates (final competition code):** prevented `Quinte` activation while `Recovering` (`_prev_fw in {LUNGE, LHOLD, REC}`), tightened `Quinte` threshold (`dist < 2.20 m`), replaced stepped whip angles with continuous `sweep_prog` in `_whip_cut` to guarantee `v_normal >= 0.95 m/s`, and added the **`dist <= 2.10 m`** (or `< 2.18 m` with `closing >= 0.8`) anti-fall-short lunge gate. |
| **Pool R3 -> Break 3** | **W `5–1`** vs `ValkBot` (`0/2` s, `25/25` b) | `ValkBot` beat in `705` ticks; scouted `MakoBot` R2/R3 (`S6` cuts). Tested raising `_parry_select` chest pitch to `-0.365`/`-0.385`, which regressed (`4W–10L` vs `ValkBotSim`, `1W–7L` vs `KoraBotSim`) by lifting `sabre_upright` and letting low chest cuts slip under. **Zero-regression hold:** preserved Break 2 `nera_bot.py`. |
| **Pool R4 -> Break 4** | **W `5–1`** vs `MakoBot` (`0/2` s, `21/25` b) | Dominated the #1 vs #2 pool showdown (`748` ticks) to lock Top-4 DE. Scouted `ZephBot` R3/R4 & verified `5–1, 5–2` and `11–5` (15T) vs `RazeBotR4Sim`; rejected a `dist < 2.88 m` parry-wall beat experiment (`3W–3L`). **Zero-regression hold.** |
| **Pool R5 -> Break 5** | **W `5–2`** vs `ZephBot` (`0/2` s, `8/25` b) | Locked **`#1` Seed (`4/5, +13`)**. Scouted `KoraBot`'s R4/R5 counter-parrier pivot (`66.2% Idle, 78.8% Q4, 23.7% Ext`). Validated `5W–0L` across 15T DE checks (`15–11` [P1] and `15–4` [P2] vs `KoraBotR5Sim`, `15–5` & `14–6` vs `RazeBotR4Sim`, `15–10` vs `Sabre_QuinteWall`, `max_plant = 0`). **Zero-regression hold.** |
| **`DE_SF1` -> Break 6** | **W `15–2`** vs `KoraBot` (`0/2` s, `25/25` b) | Crushed `KoraBot` in `2,147` ticks (`64.0% Idle, 25.1% Adv, 10.4% Lng, 91.0% Q4 / 9.0% S6`). Scouted `RazeBot`'s `DE_SF2` (`15–11` vs `MakoBot`: `55.6% Idle, 19.4% Ret, 89.1% Neut, 67.1% Q4 / 23.8% Q5`). Tested a candidate (`[-0.36, 0.22]` `Q4` yaw, `> 2.24 m` counter-beat, `> 2.04 m` `pull_short`, wide `S6` wrap, `1.96 m` closing lunge), which gave identical `5–15` vs `RazeBotDEFinalSim` and added `sim = 2` vs `KoraBotR5Sim`. **Zero-regression hold** (`15–6 [P1]` / `15–5 [P2]` vs `RazeBotR1StyleSim`). |
| **`DE_FINAL`** | **W `15–8`** vs `#2 RazeBot` (`3,781` ticks, `0` halts) | Held Break 2 `nera_bot.py`: `NeraBot` (`47.5% Idle, 41.1% Adv, 8.6% Lng, 51.5% Ext, 79.2% Q4 / 20.4% S6`) seized tempo from `RazeBot` (`58.7% Idle, 19.8% Ret, 18.7% Adv, 2.6% Lng, 86.7% Neut, 87.1% Q4`), avenging R1 for the title. |

---

## 3. FIE Sabre Meta Lessons (`sabre_v0`)

1. **Upright En-Garde Pitch Cliff (`fencer.rs`):** With `ARM_NEUT` in `Quarte`/`Sixte`, `sabre_upright = clamp((0.82 - arm_extension)/0.32, 0, 1) * clamp((in_pitch + 0.45)/0.35, 0, 1)` pulls `line_pitch_bias` up toward `+1.28 rad` (`~73°` upright). Setting chest parry pitch `<= -0.47` (`-0.415` only for `n3_y_chest > 0.05`) keeps `sabre_upright == 0` for airtight horizontal torso protection, whereas `-0.365..-0.385` lifts the blade enough for low chest cuts to sneak underneath.
2. **5-Line `Quinte` Overhead Discipline:** `Quinte` (`_L_Q5 = 4`) is indispensable for stopping downward mask cuts inside `dist < 2.20 m`, but holding it during `Recovering` or out of threat distance exposes the entire chest and flank (`-0.34 m` downward) to free `S6`/`Q4` sweeps. Hysteresis latching (`5` ticks) plus immediate cancel on `in_rec` or `tip_y_chest < 0.16` prevented flank farming.
3. **Finger-Guard Shielding & Sideways Blade Anisotropy (`collision.rs`, `blade.rs`):** Sabre blades are stiff front-to-back (`1.75 * k_base` pitch) and flexible laterally (`0.95 * k_base` yaw), and the sabre finger guard actively intercepts hand/forearm thrusts. Because edge cuts require continuous normal velocity (`u >= 0.35`, `v_normal >= 0.95 m/s`), Break 2's smooth `sweep_prog` arcs across `Q4 <-> S6` both bypassed static guards via sideways whip/flex and eliminated stalled edge touches.
4. **`170 ms` Lockout & `ParryRiposte` Dominance (`sabre.rs`, `foil.rs`):** Shorter `170 ms` lockout (`60 ms` simultaneous window, `160 ms` hesitation timeout) makes falling short fatal: missing a lunge leaves you in `LHOLD -> REC` against immediate reprises or `ParryRiposte`s (`PRip` was the decisive scoring engine across Pools and DE). Enforcing `dist <= 2.10 m` before lunging and exiting `LHOLD` after `2` losing ticks (`8` max) turned long exchanges cleanly in our favor while maintaining **`0` simultaneous halts across all 7 bouts**.

---

## 4. Total Compute Budget Used

- **Pre-Season:** `3 / 10` web searches, `200 / 200` simulation bouts (`weapon="sabre", blade_segments=10`)
- **Break 1:** `0 / 2` web searches, `25 / 25` simulation bouts
- **Break 2:** `0 / 2` web searches, `25 / 25` simulation bouts
- **Break 3:** `0 / 2` web searches, `25 / 25` simulation bouts
- **Break 4:** `0 / 2` web searches, `21 / 25` simulation bouts
- **Break 5:** `0 / 2` web searches, `8 / 25` simulation bouts
- **Break 6:** `0 / 2` web searches, `25 / 25` simulation bouts
- **Cumulative Total:** **`3 / 22` web searches** and **`329 / 350` simulation bouts** (100% within every stage budget).

---

## 5. What We Would Build Differently for `sabre_v1`

1. **Closing-Velocity-Adaptive Lunge Gate & Broken-Tempo Feint-Pause:** Against high-retreat `ParryRiposte` specialists (up to `19.8% Ret` in `DE_FINAL`), replace a mostly fixed `2.10 m` lunge threshold with a continuous `closing` + opponent deceleration predictor (`dist <= 1.94 m` when `closing < -0.35` and `my_x < 4.8 m`) paired with a `< 0.14 s` compound feint-step before committing to `FW_LUNGE`.
2. **Closed-Loop Riposte Target Selection:** Use live `opp_line` + `n3_y_chest` + `opp_arm` velocity on `rsn == 4` to dynamically pick cheek/head (`Quarte -> Sixte`), under-guard flank (`Octave` when opponent over-commits to `Quinte`), or wrist stop-cuts when an opponent retracts slowly.
3. **Measure-Gated Counter-Beat vs. Cut-Windup Discrimination:** Distinguish true upright extended marchers (`KoraBot`) from `S6` cut windups (`RazeBot`) using `n3_y_chest` + `tip_vy` so `ARM_EXT` counter-beats only trigger in safe outer measure (`> 2.22 m`) and never expose the forearm mid-lunge.
