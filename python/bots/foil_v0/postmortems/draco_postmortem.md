# Coach Draco — `foil_v0` FIE Foil Cup Postmortem (`DracoBot`, DE Semifinalist)

**Final Placement:** **3rd-T (15-Touch DE Semifinalist) — `#4` Pool Seed**
- **6-Fencer Pool Stage (5T, `weapon="foil"`, `blade_segments=10`):** **`2–3`** (`#4` Seed, `-2` Ind, `17 TS / 19 TR`)
  - `P_R1_B1`: **W `5–3`** vs `CyrusBot` (`1,213` ticks, `halts=0`, `0` Planting)
  - `P_R2_B2`: L `3–5` vs `AltairBot` (`1,079` ticks, `halts=0`, `0` Planting)
  - `P_R3_B3`: L `2–5` vs `#1 LyraBot` (`1,251` ticks, `halts=2`, `0` Planting) — only bout in `LyraBot`'s final 6 matches (`50–2`) where an opponent scored 2 touches!
  - `P_R4_B3`: L `2–5` vs `#2 CassioBot` (`2,031` ticks, `halts=8`, `0` Planting) — led `2–1` early via parry-riposte.
  - `P_R5_B2`: **W `5–1`** vs `VegaBot` (`1,765` ticks, `halts=2`, `0` Planting) — clutch Play-In win to clinch the `#4` DE Semifinal berth!
- **15-Touch DE Semifinal (`DE_SF1`):** `#4 DracoBot 0–15` **#1 LyraBot** (eventual Champion, who also swept `#3 AltairBot 15–0` in `DE_FINAL`).
- **Telemetry Invariants:** **`0` `Planting (3)` ticks**, **`0` Rear-Boundary OOB penalties (`±7.0 m`)**, **`0` NaNs**, **`~0.003 ms/tick`** runtime, bit-exact deterministic across all pre-season, pool, and DE bouts.

---

## 1. Design Philosophy & 3 Pre-Season Foil Tactical Seeds

`DracoBot` was engineered from first principles for `sim-core`'s **FIE Foil ruleset** (`weapon="foil"`, `blade_segments=10`, FIE Right-of-Way `obs[43]`, torso-only lamé valid target, `300 ms` lockout, `forte × balance` `bind_loss` control, and `±7.0 m` rear OOB penalty). During pre-season (`4/10` web searches, `193/200` simulation bouts), we benchmarked **3 distinct Foil seeds** against Foil sparring archetypes (`FoilRusher`, `FoilPiL`, `FoilParryRiposte`, `FoilMarcher`) and `epee_v1` bots (`SeleneBot`, `HeliosBot`, `OrionBot`, `NyxBot`):

1. **Seed 1 — Online Gear-Shifting Foil Tactician (`10–2, +38` solo):**
   - Maintained online EMAs (`_opp_rush_ema`, `_opp_pil_ema`, `_opp_parry_ema`, `_opp_lunge_ema`) to rotate dynamically across Patient Forte Parry-Riposte, Beat-Attack March, and Pull-Short Attack-No Reprise with anti-simultaneous staggered openings. Swept `FoilPiL`, `FoilParryRiposte`, `SeleneBot`, and `HeliosBot` `10–0` each, but static outward-yaw parries leaked against `FoilRusher`.
2. **Seed 2 — Compound Feint-Disengage & Anti-Parry Finisher (`12–0, +49` solo):**
   - Strongest solo offensive engine: kept `RowReason::Attack` alive through broken-tempo marches (`arm >= 0.55`, `|pitch|, |yaw| <= 0.55`, pauses `< 11` ticks `< HESITATION_TIMEOUT_SECS`), presented high-line feints (`Quarte`/`Sixte`), and disengaged around defender parry sweeps onto center-lamé torso (`y = opp_hip_y + 0.27`, `z = -0.01`) with dynamic lunge hip-drop tracking.
3. **Seed 3 — Forte Counter-Parry & Bind-Breaker (`11–1, +47` solo):**
   - Exploited `collision.rs`'s `forte × balance` `bind_loss` mechanic by staying compact (`parry_mult ≈ 1.0`, `FW_IDLE`, `ARM_NEUTRAL`/`RETRACT`) during close exchanges, firing an immediate Counter-Parry on `+1 -> -1` RoW flips and an instant 0-tick Counter-Riposte upon flipping `obs[43]` back to `+1.0`.

**Final Synthesized `DracoBot`:** Combined Seed 1's online opponent-profiled gear-shifting and hard Zero-Planting (`18`-tick reversal memory + velocity gate) / Rear-Boundary (`-5.50 m` / `-6.05 m`) invariants, Seed 2's compound feint-disengage marches and forte Beat-Attacks vs Point-in-Line, and Seed 3's cross-line forte parry + Counter-Parry/Counter-Riposte engine. Pre-season benchmarks: **`8–0` (`39–2`, `+37`)** vs 4 Elite Foil Archetypes, **`20–2` (`105–21`, `+84`)** in 5T regression (sweeping all 4 `epee_v1` bots `10–0`), and **`14–2` (`232–65`, `+167`)** in 15T DE stress testing.

---

## 2. Round-by-Round Evolution Across Breaks 1–5

| Break | Matchup / Trigger | Forensic `.replay.json` Diagnosis | Upgrade Applied | Result |
| :--- | :--- | :--- | :--- | :--- |
| **Break 1** (`0/2` web, `25/25` bouts) | Post-R1 (`W 5–3` vs `CyrusBot`) -> Pre-R2 vs `AltairBot` | All 3 touches conceded vs `CyrusBot` (`t=121, 303, 916`) were identical low-line `Octave (3)` riposte lunges (`p=+0.28`) under our high `Q4` guard. `AltairBot` (`64% Idl, 0.1% Ret`) had an outward-yaw `Q4` defense hole. | Added low-line `Septime`/`Octave` parry support; added `_opp_passive_ema` for `0`-tick proactive marches vs passive defenders; removed off-target-prone low-line offensive lunges & added `_consec_halted` line alternation. | `AltairR1Sim 5–0`, `CyrusR1Sim 10–0`; `3–5` vs `AltairBot` in R2. |
| **Break 2** (`0/2` web, `25/25` bouts) | Post-R2 (`L 3–5` vs `AltairBot`) -> Pre-R3 vs `LyraBot` | Our Break 1 `opp_n2_y < -0.22` heuristic caused false `Septime` drops (`17.8%` of R2!) vs `AltairBot`'s `0%` low-line offense; our march also waited 6 ticks in `Q4` into `AltairBot`'s `d=2.34 m` parry. Scouted `LyraBot` (`5–0` vs `VegaBot`) as a **1-tick reactive `Q4 <-> S6` disengage walker** (`0.3% Lng`). | Restricted `low_threat` strictly to `opp_line in (2, 3)`; added **1-Tick Reactive Disengage** (`dist < 2.68 m`); added **Priority 1B `LungeDrive`/`Flèche` Torso-Lock**; tightened close-range counter-sweep to `3` ticks inside `2.05 m`. | `AltairR2Sim 10–0`; scored 2 touches on `#1 LyraBot` (`2–5`) in R3. |
| **Break 3** (`0/2` web, `25/25` bouts) | Post-R3 (`L 2–5` vs `LyraBot`) -> Pre-R4 vs `#1 CassioBot` | `atan2(opp_n2_y, max(opp_n2_x, 0.24))` plunged our parry pitch to **`p = -0.45`** (into the floor!) at close range in R2 (`t=781`) and R3 (`t=235, 1104`). Switching lines on `gained_row` also crossed back into the attacker's blade. | Clamped high-line parry pitch **razor-flat `[-0.22, +0.15]`** (`denom >= 0.55`) with inward centerline yaw (`±0.06`); switched to **Direct Opposition Riposte** in the same line that won the parry; biased rusher/post-halt openings to `PARRY_RIPOSTE`. | Led undefeated `CassioBot` `2–1` via clean parry-ripostes before falling `2–5`. |
| **Break 4** (`0/2` web, `17/25` bouts) | Post-R4 (`L 2–5` vs `CassioBot`) -> Pre-R5 Play-In vs `VegaBot` | `VegaBot` (`46% Idl, 39% Ret, 0% low lines`) retreated continuously and punished lunges that fell short of its retreat. `_opp_passive_ema` did not yet include `opp_vx > 0.15`. | Added retreating (`opp_vx > 0.15`) to `_opp_passive_ema`; tightened retreater `lunge_measure` to **`1.98 m`**; suppressed march pauses vs retreaters; extended 1-tick disengage to `2.85 m`. | **Won R5 Play-In `5–1` over `VegaBot`** (exact `5–1` score predicted by `VegaR4Sim`!) to clinch `#4` DE Seed! |
| **Break 5** (`0/2` web, `25/25` bouts) | Pre-15T DE Semifinal vs `#1 LyraBot` | Traced `P_R3_B3` & `LyraR5Sim`: launching a lunge at `2.09 m` in `Simultaneous (row == 0)` hit `LungeHold` at `1.96 m` and handed `row = -1` to `LyraBot`'s walking march; `opp_is_pil` also falsely fired on close `Recovering`. | Tightened Simultaneous `lunge_measure` to `1.92 m` with 1-tick `Q4 <-> S6` reactive disengage march (`Priority 5D`); removed march pauses inside `2.65 m`; gated `opp_is_pil` to `EnGarde` + `dist > 2.05 m`. | `LyraR5Sim (15T)` jumped `0–6 -> 6–7`; fell `0–15` to buzzsaw Champion `LyraBot` in `DE_SF1`. |

---

## 3. Foil Physics & FIE Right-of-Way Takeaways

1. **Torso-Only Valid Target (`TargetZone::Torso`) & Off-Target Halts:**
   - Removing mask/arm/leg targets completely invalidated Épée's `2.36–2.54 m` forearm-snipe meta (`SeleneBot`, `HeliosBot`, `OrionBot`, `NyxBot` all lost `0–10` / `0–30`). Effective Foil strike range sits **~35–45 cm closer (`1.80–2.05 m`)**, requiring razor-flat mid-sternum targeting (`y = opp_hip_y + 0.27`, tracking lunge hip-drop `0.84 -> 0.48 m`) and `< 1.48 m` `ARM_RETRACT` infighting.
   - Offensive low-line (`Septime`/`Octave`) lunges carry high white-light risk by clipping the opponent's hip/leg/arm unless the defender is strictly committed high.
2. **Right-of-Way (`obs[43]`) Mechanics Govern Every Exchange:**
   - **Never surrender Simultaneous (`row == 0`):** Dropping `ARM_EXTEND -> ARM_NEUTRAL` OR lunging prematurely into `LungeHold` at `1.96 m` while the opponent keeps walking (`Adv + Ext`) instantly awards `RowOwner::Opp` (`foil.rs:293-300`).
   - **Why `LyraBot`'s 1-Tick Reactive Disengage Walk Dominated `foil_v0`:** By marching continuously with `Adv + Ext` (almost zero premature lunges) and flipping `Q4 <-> S6` 1 tick after the defender switches lines, `LyraBot` avoided both premature `LungeHold` RoW losses and static high-line parries, forcing opponents to beat a moving blade at close range.
3. **Forte × Balance Bind Control (`bind_loss`) & Direct Ripostes:**
   - Parrying with **`FW_IDLE` (`parry_mult ≈ 1.0`, `_ret_mem == 0`)**, **`ARM_NEUTRAL`/`RETRACT` (`u < 0.45`)**, **razor-flat pitch `[-0.22, +0.15]`**, and **inward centerline yaw (`±0.06`)** wins both `ParryRiposte` and `bind_loss` control suppression, enabling an instant **0-tick Direct Opposition Riposte** down the same line (never crossing back into the attacker's forte).

---

## 4. Lessons for `foil_v1` & Future Sabre AI

1. **For `foil_v1` — Cracking the 1-Tick Reactive Disengage Walker (`LyraBot`):**
   - Static or slow-alternating parries (`3–5` ticks) cannot reliably intercept a 1-tick reactive `Q4 <-> S6` walker once it owns RoW. `foil_v1` defenders need **tempo-deceptive second-intention parries** (inviting one line with guard while driving a **wrist-only circular *contra-parry* sweep** across centerline at the exact `d = 1.90–2.05 m` impact frame) paired with **true `d = 2.05 m` Forte Beat-Attacks** in `Simultaneous` that physically strike the opponent's blade (`BeatAttack` has no simultaneous window!) rather than endlessly mirroring disengages.
   - **True Point-in-Line + Dérobement:** None of the `foil_v0` top bots fully weaponized FIE `PointInLine` (`250 ms` hold -> priority over non-beaten attacks) with reactive *dérobement* (evading the opponent's beat attempt while staying inside `|pitch|, |yaw| <= 0.48`). That is a huge untapped tactical counter to walking marchers in `foil_v1`.
2. **For Future Sabre AI (Phase 8):**
   - **Right-of-Way + Off-the-Line Tempo Is Even More Extreme:** Sabre's shorter lockout (`170 ms`), cut + thrust mechanics, and above-waist target (including mask and arms!) will make **off-the-line 4-meter box cadence** (simultaneous avoidance, attack-in-preparation vs. bent-arm marchers, and pull-short fall-short reprises) decisive from tick 0.
   - **Zero-Planting & Velocity-Matched Measure Carry Directly Over:** Our exact `18`-tick reversal memory (`0` Planting ticks across the entire `foil_v0` tournament) and velocity-adaptive `lunge_measure` (`1.94 m` vs retreaters, `2.08 m` vs advancers) provide a rock-solid athletic chassis for high-speed Sabre footwork and cut-parry-riposte exchanges.
