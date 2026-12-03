# Coach Bryn — `sabre_v1` FIE Sabre Cup Postmortem (`BrynBot`, Tournament Champion)

**Final Placement:** **1st Place — Champion (`sabre_v1`, Phase 7.1.3 Tunable ROM, `weapon="sabre"`, `blade_segments=10`)**
- **Full Tournament Record:** **`4–1` overall** (`40` TS / `27` TR, `+13` Ind; **`2` simultaneous halts across all 5 bouts**: `0` in Pools, `1` in `DE_SF2`, `1` in `DE_FINAL`)
- **Pool Stage (5-Touch, 4-Fencer Round Robin):** **`#2` Seed (`2–1`, `10` TS / `11` TR, `-1` Ind)**
  - `P_R1_B2`: **W `5–2`** vs `CadeBot` (`1,703` ticks, `0` sim halts, `avg_dist = 2.99 m`)
  - `P_R2_B2`: L `0–5` vs `DaraBot` (`912` ticks, `0` sim halts, `avg_dist = 2.81 m`)
  - `P_R3_B1`: **W `5–4`** vs `#1 AxelBot` (`1,894` ticks, `0` sim halts, `avg_dist = 2.84 m`)
- **15-Touch Direct Elimination Bracket:**
  - `DE_SF2`: **W `15–14`** vs `#3 DaraBot` (`5,783` ticks, `1` sim halt, `avg_dist = 2.82 m`)
  - `DE_FINAL`: **W `15–2`** vs `#4 CadeBot` (`4,814` ticks, `1` sim halt, `avg_dist = 2.87 m`, [DE_FINAL_CadeBot_vs_BrynBot_s18501.replay.json](file:///Users/dylan/fencing/replays/sabre_v1/DE_FINAL_CadeBot_vs_BrynBot_s18501.replay.json))
- **Telemetry & Invariants:** Pure-Python deterministic heuristic ([bryn_bot.py](file:///Users/dylan/fencing/python/bots/sabre_v1/bryn_bot.py)), **`0` NaNs**, **`0` illegal `Fleche`**, **`0` `Planting` ticks**, **`0` self-OOB losses**, **`~0.0030 ms/tick`** `act()` runtime, bit-exact determinism verified across P1 & P2.

---

## 1. Architecture & 3 Pre-Season Phase 7.1.3 Sabre Seeds

`BrynBot` was engineered from first principles for the **Phase 7.1.3 Tunable ROM 10-segment Sabre engine** ([blade.rs](file:///Users/dylan/fencing/crates/sim-core/src/blade.rs), [fencer.rs](file:///Users/dylan/fencing/crates/sim-core/src/fencer.rs), [sim.rs](file:///Users/dylan/fencing/crates/sim-core/src/sim.rs), [rules/foil.rs](file:///Users/dylan/fencing/crates/sim-core/src/rules/foil.rs), [rules/sabre.rs](file:///Users/dylan/fencing/crates/sim-core/src/rules/sabre.rs), [obs.rs](file:///Users/dylan/fencing/crates/sim-core/src/obs.rs)).

During Pre-Season (`2 / 10` web searches, `200 / 200` simulation bouts), we prototyped and benchmarked **3 distinct Phase 7.1.3 Sabre seeds** against the top-4 `sabre_v0` champions (`NeraBot`, `RazeBot`, `MakoBot`, `KoraBot`):
1. **`Seed1_Whip` (Wide-Yaw Sideways-Flex Flank & Cheek Whip Specialist — `6W–2L, +16` vs `sabre_v0`):** Exploited `max_wrist_yaw = 1.30 rad` (`±74°`) and sideways-flex anisotropy (`k_yaw = 0.95x < k_pitch = 1.75x`) via continuous `S6` wide flank whips, `Q4` cross-cheek whips, under-`Quinte` flank slices, and `ARM_RET` close-quarters infighting (`dist < 1.32 m`), paired with exact Phase 7.1.3 `sabre_upright` inverses.
2. **`Seed2_PullStop` (Active Distance-Pulling `AttackNo` & Counter-Time Wrist Stop-Cut Engine — `5W–3L, +5` vs `sabre_v0`):** Focused on Zero-`Planting` `_safe_fw` (`14`-tick reversal cooldown matching `REVERSAL_MEMORY_SECS = 0.22 s`), shielded `Recovering`, active `FW_RET` distance-pulling into `AttackNo` (`obs[48] == 1.0`) reprises, and wrist/forearm stop-cuts into advancing preparations.
3. **`Seed3_BeatOverhead` (Phase-Driven `obs[48]` Counter-Beat + High-to-Low `83°` Overhead Cut Pressure — `4W–4L, +1` vs `sabre_v0`, `2–0` vs `Seed1`):** Combined outer-measure counter-beats (`BeatAttack`), `obs[50]` bind-loss chops, brief `> 0.85 rad` overhead wind-ups (`max_wrist_pitch_up = 1.45 rad`) staying safely inside the `160 ms` hesitation window, and staggered 4-cadence box tempos.

**Synthesized `BrynBot`:** Merged Seed 1's exact Phase 7.1.3 ROM inverse kinematics (`_inv_pitch_neut`, `_inv_pitch_ext`, `_inv_yaw`) and multi-angle continuous `_dynamic_cut` sweeps, Seed 2's shielded `Recovering` (`Priority 2b`), closing-velocity-adaptive lunge gate (`1.94 m` vs retreating defenders), and pull-short defense, and Seed 3's `obs[48]`/`obs[50]` counter-beat & anti-parry-wall Beat-First protocol + compact `ARM_NEUT` (`+0.28 rad`) approach until `dist <= 2.38 m` (never dangling `ARM_EXT` from `4.0 m`). Pre-season `BrynBot` finished **`12W–4L (+21)`** in 5T and **`6W–2L (+33)`** in 15T DE vs `sabre_v0` top-4 (sweeping both `NeraBot 15-10, 15-13` and `RazeBot 15-2, 15-8`).

---

## 2. Round-by-Round Breakdown & Break 1–4 Adjustments

| Stage / Break | Result & Telemetry | Forensic Tape Diagnosis & Concrete Adjustment |
| :--- | :--- | :--- |
| **Pool R1 (`P_R1_B2`) -> Break 1** | **W `5–2`** vs `CadeBot` (`1703t`, `0` sim) / `0/2` s, `24/25` b | Scored `5/5` touches via `PRip`, but conceded both touches (`t=355, 1127`) during `Recovering` while `parry_latch = 4` locked `BrynBot` in `Q4` against `CadeBot`'s `S6` ripostes; scouted `DaraBot` R1 (`51.4% EN`, `89.9% Q4`, `0% Q5`). **Break 1:** Added `opp_line`-aware `_parry_select` (`want_s6 = n3_z_ego > 0.09 or (opp_line == _L_S6 and n3_z_ego > 0.03)`) and reduced `parry_latch` to `3` (`DaraSim 5-1, 5-1`; `NeraBot 4-5, 5-3`; `MakoBot 5-3, 5-4`). |
| **Pool R2 (`P_R2_B2`) -> Break 2** | L `0–5` vs `DaraBot` (`912t`, `0` sim) / `0/2` s, `25/25` b | `DaraBot` pivoted to a `96.0% A0` / `95.6% Q4` / `0% Q5` parry-wall (`AxelBot` similarly ran `95.8% A0`). Frame dump (`t=56..70`) revealed `Priority 9` entered `_dynamic_cut` at `dist < 2.14 m` while `is_parry_wall` held `Lunge` until `2.04 m`, waving our `S6` foible into `DaraBot`'s parry before lunging, and `_dynamic_cut` still cycled `sel=3` (`Q4` inside whip) into `Q4` walls. **Break 2:** Gated `_dynamic_cut` strictly on `rsn == 3 or opp_bl > 0.08 or dist <= lunge_lim or fw == _ST_LUNGE`, suppressed `sel=3` when `opp_parry_conceded >= 1`, and reverted 3 mid-break experiments that hurt `NeraBot`/`MakoBot` (`AxelSim 5-0`, `DaraSimV2 5-0`). |
| **Pool R3 (`P_R3_B1`) -> Break 3** | **W `5–4`** vs `#1 AxelBot` (`1894t`, `0` sim) / `0/2` s, `25/25` b | Upset unbeaten `#1 AxelBot` with `4` `PRip` + the winning `4–4 -> 5–4` `S6` `Atk` (`t=1776`) to clinch `#2` seed. Scouted `DaraBot` R3 (`0% Q5`, `-0.60` low `Q4` guard) and traced `DaraSimV2` 15T DE (`10–15`), finding flat horizontal `S6` cuts (`-0.11`) and `2`-tick `Q4` feints still collided with `Q4` walls. **Break 3:** Added close/riposte high-to-outside descending chops (`+0.86 -> -0.28 rad`) when `opp_q5_seen == 0`, raised `sel=0` `S6` entry (`+0.54 -> -0.26 rad`), and shortened `sel=2` `Q4 -> S6` feint to `1` tick (`ph == 0`), lifting `DaraSimV2(15T)` P1 `10-15 -> 15-9` and `NeraBot(15T)` to `15-12, 15-4`. |
| **`DE_SF2` -> Break 4** | **W `15–14`** vs `#3 DaraBot` (`5783t`, `1` sim) / `0/2` s, `25/25` b | Rallied from `10–13` (`5` of last `6` touches) to avenge Pool R2 (`14` `PRip` + `1` `Beat`). Scouted `CadeBot` upsetting `#1 AxelBot` (`15–12`) via rotating `(1,1)` / `(2,0)` pull-traps and a **2-tick `Q4` feint -> 6-tick `S6` sweep** (`13` `Atk` + `2` `PRip`). 15T `CadeSim` trace exposed `parry_latch` holding `Q4` across `CadeBot`'s `2`-tick feints and `+0.86 rad` ripostes falling short at `dist = 2.10 m`. **Break 4:** Broke `parry_latch` (`= 2`) immediately on `opp_line` switches inside `dist < 2.08 m` (`want_s6` threshold `n3_z_ego > 0.02`), and distance-gated the steep `+0.86 rad` riposte chop strictly to `dist < 1.92 m` while keeping full-reach `S6` flank whips (`+0.54 -> -0.26 rad`) at `dist >= 1.92 m` (`CadeSim 15-14` P2, `NeraBot 13-15, 15-4`). |
| **`DE_FINAL`** | **W `15–2`** vs `#4 CadeBot` (`4814t`, `1` sim) | Break 4 neutralizations completely dismantled `CadeBot`'s `Q4 (2t) -> S6` disengage engine, turning a `15–12` upset artist into a **`15–2` Championship blowout** (`0` Planting, `0` OOB, `0` NaNs). |

---

## 3. Phase 7.1.3 Sabre ROM Meta Lessons

1. **Smooth `sabre_upright` Blend & `1.30 rad` Yaw Scaling (`fencer.rs:1009-1059`):** Replacing `sabre_v0`'s `-0.10..-0.45` cliff with `cut_drop = clamp((in_pitch + 0.75) / 0.75, 0, 1)` and widening `max_wrist_yaw` to `1.30 rad` invalidates all `sabre_v0` hardcoded parry/yaw constants (`1.30 / 0.85 = 1.53x` lateral overshoot). Exact closed-form inverses (`(desired - 1.28) / 2.7033333` for `ARM_NEUT`, `1.45 / 1.05 / 1.30` for `ARM_EXT`) are essential for airtight guard placement.
2. **RoW Cone Discipline vs. `83°` (`1.45 rad`) Overhead ROM (`rules/foil.rs:282`):** Because `is_attacking_sabre` requires `|root_pitch| <= 0.85, |root_yaw| <= 0.85`, deep overhead wind-ups (`+0.92..+1.02 rad`) must be brief (`<= 2` ticks, `<< 160 ms` hesitation timeout) and only launched *after* RoW is claimed inside the cone (`dist <= lunge_lim`) — and restricted to `dist < 1.92 m` on ripostes so upward blade pitch never shortens reach at `2.10 m`.
3. **Anti-Wall Counter-Geometry & Zero `Quinte` Exploitation:** All three `sabre_v1` opponents (`AxelBot`, `DaraBot`, `CadeBot`) converged on `0% Quinte` (`0.0%–0.4%`) horizontal `Q4`/`S6` `ARM_NEUT` parry walls (`88–98% A0` for `AxelBot`/`DaraBot`). Never waving `_dynamic_cut` in the `2.04–2.14 m` pre-lunge zone, suppressing inside `Q4` whips vs `Q4` walls, and snapping high-to-outside `S6` chops (`+0.54..+0.86 -> -0.26 rad`) unlocked both `DaraBot` (`15–14`) and `AxelBot` (`5–4`).
4. **Anti-Feint `parry_latch` Breaking:** Static multi-tick `parry_latch` windows (`3–4` ticks) get farmed by fast `2`-tick feint-disengages (`CadeBot`'s `Q4 -> S6`). Breaking `parry_latch` instantaneously when `opp_line` switches inside `2.08 m` (`n3_z_ego > 0.02`) completely shut down `CadeBot` in `DE_FINAL` (`15–2`).

---

## 4. Total Compute Budget Used

| Stage | Web Searches | Simulation Bouts (`weapon="sabre", blade_segments=10`) |
| :--- | :---: | :---: |
| **Pre-Season** | `2 / 10` | `200 / 200` |
| **Break 1** | `0 / 2` | `24 / 25` |
| **Break 2** | `0 / 2` | `25 / 25` |
| **Break 3** | `0 / 2` | `25 / 25` |
| **Break 4** | `0 / 2` | `25 / 25` |
| **Tournament Total** | **`2 / 18`** | **`299 / 300`** *(100% compliant across every stage)* |

---

## 5. What We Would Build Differently for `sabre_v2`

1. **True Second-Intention Feint-Draw & Beat-Release vs `98% A0` Walls:** Against hyper-passive `98% A0` `Q4` walls (`DaraBot` `DE_SF2` `15–14` with `0` `Atk` touches), `BrynBot` won via `PRip` patience rather than cleanly breaking the wall on offense. Adding a deliberate **2-tick `PointInLine`/step-in draw -> `FW_RET` pull -> counter-parry** or **heavy `S6->Q4` beat-disengage** when `opp_a0_ratio > 0.90` would score reliable `Atk`/`Beat` touches without relying on `14` `PRip`s.
2. **Closed-Loop Guard-Line Failure Adaptation in 15-Touch DE:** Track per-line parry concessions (`_q4_conceded` vs `_s6_conceded`) and exchange-duration locks so `15`-touch DE opponents cannot repeat identical `dur = 204t / 264t` setups across consecutive phrases.
3. **Dynamic `PointInLine` Exploitation (`dist >= 2.80 m`) vs Passive Campers:** Hold `PointInLine` longer (`18–25` ticks) on `cadence == 3` when `opp_a0_ratio > 0.85` to force passive `4 m` `EnGarde` campers to step forward and swing first rather than waiting in `Q4` at `2.0 m`.
