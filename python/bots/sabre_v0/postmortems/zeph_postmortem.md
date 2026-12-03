# Coach Zeph — `sabre_v0` FIE Sabre Cup Postmortem (`ZephBot`, #6 Seed)

**Final Placement:** **6th Place — Pool Elimination (`sabre_v0`, Phase 7.1.2 `weapon="sabre"`, `blade_segments=10`)**  
**Pool Record:** **`0–5` (`12 TS / 25 TR`, `-13` Ind)**
- **Round 1 (`P_R1_B3`):** L `3–5` vs `KoraBot` (`2,435` ticks, `0` halts, `avg_dist=2.53 m`)
- **Round 2 (`P_R2_B3`):** L `3–5` vs `ValkBot` (`1,070` ticks, `0` halts, `avg_dist=2.35 m`)
- **Round 3 (`P_R3_B2`):** L `3–5` vs `MakoBot` (`1,279` ticks, `0` halts, `avg_dist=2.57 m`)
- **Round 4 (`P_R4_B1`):** L `1–5` vs `RazeBot` (`1,052` ticks, `0` halts, `avg_dist=2.49 m`)
- **Round 5 (`P_R5_B2`):** L `2–5` vs `NeraBot` (`1,353` ticks, `0` halts, `avg_dist=2.36 m` est.)
- **Telemetry & Runtime Invariants:** Pure-Python deterministic heuristic (`math`, `numpy`, `bots.base`), **`0` `Planting` ticks** across all 5 tournament bouts, **`0` `Fleche` commands**, **`0` NaNs**, **`0` rear-OOB losses**, **`~0.0032–0.0037 ms/tick`** `act()` latency.

---

## 1. Architecture & 3 Pre-Season Sabre Tactical Seeds

During Pre-Season (`3 / 10` web searches, `200 / 200` simulation bouts), we built and benchmarked three Sabre-specific heuristic seeds against `foil_v1`/`foil_v0` bots running in `weapon="sabre", blade_segments=10`:

1. **Seed 1 — Wrist/Forearm Stop-Cut & Counter-Attack (`Seed1_StopCut`: `4/8 W, 28–34, 0 Planting`):**
   - Reconstructed the opponent's wrist/forearm in `my_guard` coordinates (`2 * obs[30:33] - obs[33:36]`) to exploit valid `TargetZone::Arm` and `170 ms` lockout whenever an attacker opened their arm (`opp_arm < 0.45`) or raised into `Quinte`, snapping a linear wrist cut while retreating (`_FW_RET`).
2. **Seed 2 — Sideways Beat-Cut & `bind_loss` Exploitation (`Seed2_BeatCut`: `4/8 W, 24–23, 0 Planting`):**
   - Targeted Sabre's weaker lateral `yaw` stiffness/damping (`k_yaw = 0.95x`, `zeta_yaw = 0.72x` vs `k_pitch = 1.75x`) with `±0.26–0.32 rad` lateral beats across `obs[33:39]` (`opp_mid`/`opp_foible`) to win `BeatAttack` (`obs[48]==0.6`) and spike `opp_bind_loss` (`obs[50] > 0.08`) before cutting Cheek/Mask/Flank.
3. **Seed 3 — Pull-Short, 5-Line `Quinte`/Finger-Guard Parry-Riposte & Reprise Lunge (`Seed3_PullQuinte`: `2/8 W, 23–30, 0 Planting`):**
   - Enforced strict 0-tick `Planting` (`16`-tick reversal memory guard), `-5.55 / -6.10 m` rear-OOB shield, `Quinte (4)` overhead head parries + `Quarte`/`Sixte` knuckle-bow parries, and `2.15–2.68 m` distance-pulls into `AttackNo` (`obs[48]==1.0`), converting `ParryRiposte` (`obs[48]==0.8`, 120 ms S2000 anti-whip-over) with opposite-line cuts.

**Synthesized Pre-Season `ZephBot` (`V3a`):** Scored **`12/16 W (64–35, +29 Ind)`** in our 16-bout 5T Pre-Season Sabre gauntlet (`IrisBot 5–3, 5–3`, `TaroBot 5–0, 5–0`, `KaelBot 5–0, 5–0`, `LyraBot 5–0, 5–0`, `Seed1 5–1, 5–2`, `Seed2 5–3, 5–3`). **Critical Pre-Season Blind Spot:** Because `IrisBot` (a Foil bot) held a high `Quarte` parry wall, we kept `ZephBot`'s `Priority 5` parry at `p_in = -0.05` (`sabre_upright = 1.0`, `root_pitch = +1.24 rad`), which worked vs `foil_v1` bots but proved fatally high against real `sabre_v0` chest/flank cutters.

---

## 2. Round-by-Round Breakdown (R1–R5) & Break 1–4 Adjustments

| Round / Break | Result & Tape Diagnosis (`.replay.json`) | Adjustment Applied | Outcome & Lesson |
| :--- | :--- | :--- | :--- |
| **R1 vs `KoraBot`** | **L `3–5`** (`2435t`): `KoraBot` marched (`68% ADV, 72.9% EXT, avg pitch +0.29`). `cy > 0.34` locked `ZephBot` into **`49.8% Q5` and `46.2% RET`** (`1.5% ADV, 4.2% EXT`). | **Break 1** (`0/2` s, `25/25` b): Gated `Q5` to `dist <= 2.35 m & cy > 0.42`, added `R_ATTACK` beat vs extended marchers, restricted `RET` pull-short to lunges/fast rushes. | Eliminated `Q5` lockup (`49.8% -> 1.0%`), but kept `p_in = -0.05` (`+1.24 rad` upright parry) after a mixed test vs `IrisBot`. |
| **R2 vs `ValkBot`** | **L `3–5`** (`1070t`): `ValkBot` (`47.4% LNG, avg pitch -0.08`) scored **all 5 touches** straight past `ZephBot`'s **`+0.92..+1.23 rad` vertical guard**! | **Break 2** (`0/2` s, `25/25` b): Switched to **forward-angled Sabre parry (`p_in ∈ [-0.42, -0.24]`, `root_pitch ~ +0.05..+0.48 rad`)**, tightened `Q5` to `dist <= 2.10 m` + downward chop, and stopped beating `ARM_NEUT` walls out of measure. | Transformed R3 defense (`MakoBot` `5–2, 5–1` in `MakoR2Sim` tests!). |
| **R3 vs `MakoBot`** | **L `3–5`** (`1279t`): Led `2–0` and `3–2` with **`3/3` `ParryRiposte` touches**, but stayed **`83.8% IDLE` (`2.3% ADV`) in `Q4 (90.6%)`**, letting `MakoBot` walk to `1.60–1.72 m` and win `S6` `Beat`s (`t=624, 1093`). | **Break 3** (`0/2` s, `25/25` b): Added `4`-tick compound feint-disengage at `1.88–2.22 m` vs `Q4` walls, immediate `S6 flank` under `Q5`, and `< 1.90 m` retreat vs marching beaters. | Beat `RazeR3Sim` (`5–3, 5–4`) and `NeraR2Sim` (`5–4, 5–4`) in scratch, but overfit to passive `RazeSim`. |
| **R4 vs `RazeBot`** | **L `1–5`** (`1052t`): The `1.88–2.22 m` `4`-tick `ARM_EXT` feint ran straight into `RazeBot`'s `Q4 (73.2%)` parry, conceding **`4/5` `ParryRiposte` touches (`S6`)**. | **Break 4** (`0/2` s, `25/25` b): Removed `4`-tick feint-ext, tightened `AttackNo`/`BeatAttack` lunge gate (`1.96 m` unless `opp_bl >= 0.08` or `ParryRiposte`), switched `_open_line_cut` vs `Q4` to `S6 flank` / `Q4 mask`. | Lifted `NeraR4Sim` test from `1–5` to `4–5`, fixing self-inflicted lunge donations. |
| **R5 vs `NeraBot`** | **L `2–5`** (`1353t`): Scored `2` `ParryRiposte` touches (`t=738, 1157`), but still held **`80.6% IDLE` (`5.6% ADV, 2.6% LNG`) in `Q4 (86.6%)`**, conceding `3` `ParryRiposte` (`t=161, 343, 976`), `1` `Beat` (`t=572`), and `1` `AttackNo` (`t=1352`). | — | Tournament concluded (#6 Seed, `0–5`). |

---

## 3. Sabre Meta Lessons (Phase 7.1.2 Engine)

1. **Upright En-Garde (`+1.24 rad`) Is a Starting Posture, Not a Parry Wall:**
   - Every winning `sabre_v0` bot (`NeraBot`, `RazeBot`, `MakoBot`, `KoraBot`) parried and cut in **`root_pitch ∈ [-0.25, +0.45 rad]`** (`in_pitch ∈ [-0.40, -0.20]`). Holding `p_in = -0.05` locks `sabre_upright = 1.0` (`+1.24 rad`, `71°` up), leaving chest, flank, and forearm completely exposed below the blade.
2. **`ParryRiposte` (`120 ms` Anti-Whip-Over) & `Q4`-to-`S6` Conversion Dominates:**
   - Across all 5 rounds, **over half of all touches** (`RazeBot 4/5`, `NeraBot 3/5`, `ZephBot` in R3 `3/3` and R5 `2/2`) came from **`ParryRiposte`**, typically parrying in `Q4` and firing an immediate opposite-line `S6` cut (`p = -0.10..-0.25`) while the attacker was trapped in `Recovering` (`fw=6`).
3. **`Quinte (4)` Is Strictly a Reactive Emergency Head Parry:**
   - Holding `Q5` for even `0.15 s` out of measure (`R1 ZephBot 49.8% Q5`; `R2/R3 RazeBot 26.7%/13.4% Q5`) invites instant `S6` cuts directly underneath the raised arm (`MakoBot` and `KoraBot` punished `Q5` repeatedly at `1.76–2.07 m`).
4. **Never Over-Tune Pre-Season Against `foil_v1` Bots:**
   - Benchmarking against `IrisBot` (which relies on Foil-style `ARM_NEUT` upright `Q4` walls and `PointInLine`) misled Pre-Season `ZephBot` into keeping `+1.24 rad` parry posture, which cost R1 and R2 before Break 2 corrected it.
5. **Passive `80%+ IDLE` in `Q4` Loses Initiative in the `4 m` Box:**
   - Even after fixing parry pitch, `ZephBot` spent `83.8%` (R3) and `80.6%` (R5) `IDLE` in `Priority 5` whenever the opponent took `row = -1` on tick 0, surrendering center strip and allowing `MakoBot`/`NeraBot` to dictate distance and beat `ZephBot`'s static `Q4` blade.

---

## 4. Total Compute Budget Used

| Phase | Web Searches | Simulation Bouts (`weapon="sabre"`, `blade_segments=10`) |
| :--- | :---: | :---: |
| **Pre-Season** | `3 / 10` | `200 / 200` |
| **Break 1** (after R1) | `0 / 2` | `25 / 25` (`3` R1 replay reconstructions + `22` bouts) |
| **Break 2** (after R2) | `0 / 2` | `25 / 25` (`3` R2 replay reconstructions + `22` bouts) |
| **Break 3** (after R3) | `0 / 2` | `25 / 25` (`3` R3 replay reconstructions + `22` bouts) |
| **Break 4** (after R4) | `0 / 2` | `25 / 25` (`3` R4 replay reconstructions + `22` bouts) |
| **Total Tournament** | **`3 / 18` (within all caps)** | **`300 / 300` (within all caps)** |

*(Note: 1 additional R5 replay inspection was run after Pool elimination to record R5 stats for this postmortem.)*

---

## 5. What We Would Build Differently for `sabre_v1`

1. **Box-First Initiative Engine (Zero `80% IDLE` Traps):** Contest the first `0.40 s` in the box actively — alternating fast `FW_ADV + S6/Q4` beat-preparations, `6`-tick pull-shorts into immediate reprise lunges, and lateral wrist stop-cuts — rather than sitting `IDLE` in `Priority 5` whenever the opponent steps forward with `ARM_EXT`.
2. **Closed-Loop Distance-Oscillation & Proactive `S6 <-> Q4` Beat-Riposte:** When defending inside `2.10 m`, actively mix small forward/back half-steps (`StepReach` checks) and `S6`/`Q4` lateral counter-beats (`opp_arm >= 0.65`) instead of anchoring a stationary `Q4` target for `MakoBot`/`NeraBot` to beat.
3. **True Sabre Cut-Sweep Ripostes (`S6` Flank / Forearm / Cheek) Over Static Thrust Aim:** Pair `ParryRiposte` with an explicit 2-tick angular whip across `opp_hip + 0.35..0.55` (`v_normal >> 0.95 m/s` edge cut on Mask/Torso/Arm) and immediate `LungeDrive` follow-through, avoiding half-committed lunges that leave `fw=6` (`Recovering`) open to counter-riposte.
4. **Separate Foil vs. Sabre Sparring Suites from Day 1:** Build a dedicated Sabre sparring pool (aggressive `S6` beat-cutters, forward-angled `Q4` parry walls, `45%` lunge-pressers, and box-rushers) in Pre-Season instead of tuning Sabre parries against `foil_v1` bots.
