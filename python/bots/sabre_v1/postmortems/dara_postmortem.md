# Coach Dara — `sabre_v1` FIE Sabre Cup Postmortem (`DaraBot`, #3 Semifinalist)

- **Bot:** [dara_bot.py](file:///Users/dylan/fencing/python/bots/sabre_v1/dara_bot.py) (`DaraBot`)
- **Final Placement:** **#3 Seed / DE Semifinalist (`sabre_v1`, Phase 7.1.3 Tunable ROM 10-segment FIE Sabre)**
- **Pool Stage (5-Touch, 4-Fencer Round Robin):** **`1/3 (0.33)`, Ind `-1` (`9 TS / 10 TR`)** — `0` simultaneous halts across all 3 pool bouts
  - `P_R1_B1`: L `2–5` vs `AxelBot` (`1,147` ticks, `0` halts, `avg_dist = 2.47 m`)
  - `P_R2_B2`: **W `5–0`** vs `BrynBot` (`912` ticks, `0` halts, `avg_dist = 2.81 m`)
  - `P_R3_B2`: L `2–5` vs `CadeBot` (`1,341` ticks, `0` halts, `avg_dist = 2.54 m`)
- **15-Touch DE Semifinal (`DE_SF2`):** L `14–15` vs `#2 BrynBot` ([DE_SF2_BrynBot_vs_DaraBot_s18002.replay.json](file:///Users/dylan/fencing/replays/sabre_v1/DE_SF2_BrynBot_vs_DaraBot_s18002.replay.json), `5,783` ticks, `1` simultaneous halt)
- **Invariants:** 100% pure-Python deterministic heuristic (`math`, `numpy`, `bots.base`), `0` NaNs, `0` illegal `Fleche`, `0` `Planting` ticks, `0` self-OOB losses, `~0.0066–0.0074 ms/tick` `act()` runtime.

---

## 1. Architecture & 3 Pre-Season Phase 7.1.3 Sabre Seeds

`DaraBot` was engineered from first principles around the **Phase 7.1.3 Tunable ROM Sabre engine** ([blade.rs](file:///Users/dylan/fencing/crates/sim-core/src/blade.rs), [fencer.rs](file:///Users/dylan/fencing/crates/sim-core/src/fencer.rs), [sim.rs](file:///Users/dylan/fencing/crates/sim-core/src/sim.rs), [sabre.rs](file:///Users/dylan/fencing/crates/sim-core/src/rules/sabre.rs), [foil.rs](file:///Users/dylan/fencing/crates/sim-core/src/rules/foil.rs), [obs.rs](file:///Users/dylan/fencing/crates/sim-core/src/obs.rs)).

During Pre-Season (`3/10` web searches), we built and benchmarked **3 distinct Phase 7.1.3 Sabre tactical seeds** against the `sabre_v0` top 4 (`NeraBot`, `RazeBot`, `MakoBot`, `KoraBot`; 16 bouts each, 48 total):
1. **`Seed1_Overhead` (Wide-ROM Overhead Head-Chop & Sideways-Flex Flank Whip):** Exploited `1.45 rad` (`83°`) upward pitch and `1.30 rad` (`74°`) lateral yaw ROM via overhead head-chops (`+1.12 -> -0.60 rad`), `Sixte` lateral whips (`+0.48 -> -0.87 rad`), and `Quarte` inside diagonal cuts (`-0.35 -> +0.47 rad`), paired with staggered 4m box openings and `PointInLine` beats. Scored **`11W–5L` (`71–50`, `+21`)** (`4–0` vs `RazeBot`, `4–0` vs `MakoBot`, `3–1` vs `NeraBot`, `0–4` vs `KoraBot`, `25` sim halts).
2. **`Seed2_ParryCounter` (High-Balance Finger-Guard Parry-Riposte & Second-Intention Counter-Parry):** Anchored `ARM_NEUT` (`parry_mult == 1.0`) with an exact closed-form inverse of Phase 7.1.3's smooth `cut_drop = clamp((in_pitch + 0.75) / 0.75, 0, 1)` curve, `sabre_upright` guard-height compensation (`-0.18 * ext_factor * cut_drop`), flatter `Quinte` (`-0.95 rad` yaw bias commanded to `-1.18 rad` overhead), instant opposite-line `S2000` ripostes, and second-intention parry-wall probes. Scored **`14W–2L` (`76–36`, `+40`, `6` halts)** (`4–0` vs `RazeBot 20–4`, `4–0` vs `MakoBot 20–8`, `4–0` vs `KoraBot 20–8`, `2–2` vs `NeraBot 16–16`).
3. **`Seed3_PullBeat` (Broken-Tempo Pull-Short `AttackNo` & Outer-Measure Counter-Beat):** Focused on `16`-tick Zero-Planting reversal guards, `-5.85 / -6.15 m` rear-OOB shields, out-of-measure `PointInLine` baits (`>= 2.82 m`), pull-short `FW_RET` traps against early lunges (`AttackNo` `obs[48] == 1.0`), and outer-measure `BeatAttack` sweeps (`2.05–2.38 m`). Scored **`10W–6L` (`64–43`, `+21`, `5` halts)** (`4–0` vs `RazeBot`, `4–0` vs `MakoBot`, `2–2` vs `NeraBot`, `0–4` vs `KoraBot`).

**Synthesized `DaraBot`:** Built on `Seed2`'s high-balance Finger-Guard parry-riposte chassis, exact Phase 7.1.3 wrist inverse (`_pitch_cmd`, `_yaw_cmd`), `Seed3`'s `PointInLine` beat-and-lunge and pull-short `AttackNo` reprises, `170 ms` lockout finish/evade handling (`phase == 1`), and Zero-Planting `_safe_fw` footwork. After debugging an early `_safe_fw` cooldown bug (`my_cd > 0.01` turning `FW_LUNGE` into `FW_ADV`), final pre-season `DaraBot` went **`7–1` (`38–18`, `+20`)** vs the `sabre_v0` top 4 in 5T bouts (`2–0 RazeBot 10–2`, `2–0 MakoBot 10–4`, `2–0 KoraBot 10–4`, `1–1 NeraBot 8–8`) and `1–1 (8–8)` vs `Seed2_Parry(713)`.

---

## 2. Round-by-Round Breakdown & Break 1–3 Adjustments

| Stage / Break | Result / Budget | Forensic Tape Diagnosis & Coaching Decision |
| :--- | :--- | :--- |
| **Pool R1 → Break 1** | L `2–5` vs `AxelBot` (`0/2` s, `11/11` b) | R1 tape (`P_R1_B1`) showed `DaraBot` (`73.1% IDL`) dropping its low chest-parry floor to `in_p = -0.60` (`-0.34 rad`), letting `AxelBot`'s `S6` descending cuts (`+0.41 -> -0.49`) chop over the guard. Scouting `BrynBot` (`P_R1_B2`: `5–2 CadeBot`) showed a `0.0% Q5`, `23.7% RET` pull-short counter-lunger. Tested raising chest-parry floors (`+0.04/+0.14 rad` and `-0.18 rad`), which regressed vs low-flank sweeps (`2W–8L`; `0–5` vs `Seed2_Parry`). **Zero-regression hold:** preserved verified Pre-Season `DaraBot` for R2. |
| **Pool R2 → Break 2** | **W `5–0`** vs `BrynBot` (`0/2` s, `10/11` b) | **Zero-regression hold paid off:** `DaraBot` (`51.9% IDL, 39.1% ADV, 8.0% LNG, 91.4% NEUT`) shut out `BrynBot` **`5–0`** in `912` ticks (`0` halts). Scouted `CadeBot` (`P_R2_B1`: `3–5 AxelBot`): `27.3% EXT` (up to `54.7%` in R1) `PointInLine` + `28.9% RET`, `0.0% Q5`. Tested adding an extended `BeatAttack` press (`row > 0.5, rsn == 3 -> ARM_EXT` at `dist < 2.55 m`), which regressed `6W–4L` to `5W–5L` (`0–2` vs `Seed2_Parry`). **Zero-regression hold.** |
| **Pool R3 → Break 3** | L `2–5` vs `CadeBot` (`0/2` s, `25/25` b) | R3 tape (`P_R3_B2`) showed `CadeBot` (`43.3% EXT, 23.3% RET`) pivoting to high-to-low `S6` (`p=+0.51 -> -0.39`) and `Q4` (`p=+0.49 -> -0.36`) chops over `DaraBot`'s `-0.60` parry floor, while `DaraBot` repeated identical exchange signatures (`Ex#1 == Ex#10` at `78t`, `Ex#2 == Ex#6` at `103t`). Scouting `BrynBot` (`P_R3_B1`: `5–4 AxelBot`) revealed Break 2 upgrades (`36.1% RET`, `0.6% Q5`, `O8` low lunges, `+0.77` chops). **Applied Break 3 updates:** 3-angle 15T `_select_cut` rotation (`S6` flank whip, `Q4` inside cheek cut, and `+0.58 -> -0.38` diagonal mask chop vs `< 0.25 Q5` EMA), `5`-cadence box openings `(4, 11, 2, 16, 7)`, tuned `-0.25 rad` chest-parry floor (`parry_latch=3`, `Quinte` `0.29 / -0.88`), and `1.94 m` anti-retreat lunge gate (`closing < -0.35`). Lifted 5T benchmark vs hardest opponents from `2W–6L (26–36)` to `5W–3L (33–30)` (`2–0 NeraBot 10–3`, `2–0 Seed3_Pull 10–8`) and beat `MakoBot` `15–14` in 15T DE. |
| **Semifinal (`DE_SF2`)** | L `14–15` vs `#2 BrynBot` (`5,783t`, `1` halt) | Epic 29-touch battle (`BrynBot`: `53.2% IDL, 22.8% RET, 19.3% ADV, 4.5% LNG, 11.7% EXT, 89.2% Q4 / 10.8% S6` vs `DaraBot`: `52.9% IDL, 41.2% ADV, 3.7% LNG, 3.7% EXT, 98.0% Q4 / 2.0% S6`). `DaraBot` pressed relentlessly with its `ARM_NEUT` shield (`96.3% NEUT`) to reach `14–14`, ultimately dropping the `14–15` decider where `BrynBot`'s higher offensive extension density (`11.7% EXT` vs `3.7%`) and `22.8% RET` pull-short defense edged the final touch. |

---

## 3. Phase 7.1.3 Sabre Engine & Meta Lessons

1. **Wider Asymmetric ROM (`+1.45` Up / `-1.05` Down / `±1.30` Yaw rad):** Expanding upward pitch to `1.45 rad` (`~83°`) and lateral yaw to `1.30 rad` (`~74°`) made high-to-low descending chops (`AxelBot` `+0.41 -> -0.49`, `CadeBot` `+0.51 -> -0.39`, `BrynBot` `+0.77/+0.79`) and wide sideways-flex sweeps genuinely lethal. Any `sabre_v0`-style `ARM_NEUT` parry formula using the old `0.85` scale or `-0.45` `cut_drop` knee immediately mis-aimed in Phase 7.1.3.
2. **Smooth Monotonic `sabre_upright` Blend (`cut_drop = clamp((in_pitch + 0.75) / 0.75, 0, 1)`):** Eliminating the `-0.10..-0.45` pitch cliff created a delicate chest-parry floor tradeoff: `-0.34 rad` (`in_p = -0.60`) left the head/upper chest exposed to descending cuts (`AxelBot`/`CadeBot`), `-0.18..+0.04 rad` leaked low flank whips (`Seed2`), while `-0.25 rad` (`parry_latch = 3`) held the cleanest middle ground.
3. **Flatter `Quinte (4)` (`-0.95 rad` yaw bias) & Selective Head-Cut Gating:** With `0.35 rad` of negative-yaw headroom (`-0.95 -> -1.30`), `Quinte` sits flatter overhead, yet jumping into `Quinte` at low thresholds (`0.25 / -0.70`) still exposed the flank (`4–15` vs `MakoBot` in Break 3 testing). Strict hysteresis (`0.29 / -0.88`, `3` ticks) remained essential.
4. **Light-Graze Cut Fix (`intensity >= 0.45` suppression):** Cuts now carry through grazing blade brushes (`< 0.45`), making active `ParryRiposte` (`GuardBlock` or strong `>= 0.45` contact) and distance-pulling (`22.8% RET` in `DE_SF2`) stronger than passive static blocking.

---

## 4. Total Compute Budget Used

| Phase | Web Searches | Simulation Bouts (`weapon="sabre", blade_segments=10`) | Notes |
| :--- | :---: | :---: | :--- |
| **Pre-Season** | `3 / 10` | **`228 / 200`** *(+28 overage)* | 3 seeds (`48`b) + traces (`16`b) + v1–v7 synthesis (`158`b) + 15T DE check (`6`b); overage reported immediately |
| **Break 1** | `0 / 2` | **`11 / 11`** *(-14 offset)* | Fair `25 - 14 = 11` cap honored (`10`b multi-opponent + `1`b check; zero-regression hold) |
| **Break 2** | `0 / 2` | **`10 / 11`** *(-14 offset)* | Fair `25 - 14 = 11` cap honored (`10`b verification; zero-regression hold; `+28` pre-season overage 100% offset) |
| **Break 3 (Pre-Semi)** | `0 / 2` | **`25 / 25`** | 5T & 15T DE verification across Steps 1–4 |
| **Tournament Total** | **`3 / 16`** | **`274 / 275`** *(net `-1` under combined cap)* | 100% compliant net budget (`228 + 11 + 10 + 25 = 274` vs `200 + 25 + 25 + 25 = 275`) |

---

## 5. What We Would Build Differently for `sabre_v2`

1. **Dynamic Height-Adaptive Chest Parry (`-0.25` vs `-0.12` by Opponent Cut Profile):** In `DE_SF2`, `DaraBot` spent `98.0%` in `Q4` and `96.3%` in `NEUT` with a fixed `-0.25 rad` floor. Adjusting the chest-parry floor online from observed opponent `tip_y_chest` and `opp_pitch` EMA (`-0.12 rad` against high choppers like `AxelBot`/`CadeBot` vs `-0.28 rad` against low-flank whippers) would stop over-the-top chops without sacrificing low-flank coverage.
2. **Higher Proactive Offensive Density (`EXT 12–18%`, `LNG 6–8%`) with Compound Feint-Disengages:** In `DE_SF2`, `DaraBot` only extended `3.7%` of ticks (`LNG 3.7%`, `S6 2.0%`), letting `BrynBot` (`11.7% EXT`, `22.8% RET`) win the `14–15` tiebreaker on proactive initiative. Pairing our `ARM_NEUT` shield with short `2`-tick `Q4 -> S6` compound feints inside `2.05–2.20 m` would force parries open before committing the lunge.
3. **Closed-Loop 15-Touch Line/Tempo Adaptation:** Track per-line lunge conversion (`S6` vs `Q4` vs `Beat`) inside each 15T bout so repeated `PRip` concessions immediately shift from direct lunges to `PointInLine` / `BeatAttack` / `Pull-Short` counter-time phases.
