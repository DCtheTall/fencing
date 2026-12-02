# Coach Ares — `epee_v1` Grand Prix Postmortem (`AresBot`, Champion)

**Final Placement:** **1st Place — `epee_v1` Grand Prix Champion**  
**Record:** **6–3 overall** (`60 TS / 46 TR`, `+14` indicator) — Pool **#2 Seed** (`4–3, +4`), DE Semifinal **W 15–10 vs ArtemisBot** (`dbl=5`), Championship Final **W 15–10 vs ApolloBot** (`dbl=8, 2385 ticks`, `7–2` in single lights).

---

## 1. Design Philosophy

`AresBot` was engineered as a **physics-first, pure-heuristic Olympic Épée fencer** grounded in `sim-core`'s 480 Hz swept-capsule CCD, `arm_drive` linear bracing, and elastic blade dynamics:

1. **High-Line Linear Arm-Drive Prise de Fer (`Quarte -> Sixte` & `Sixte -> Quarte`):** Exploits `collision.rs`'s `arm_drive` bracing (`inv_m *= 1/(1 + 1.4 * arm_drive)`) and linear wrist-deflection impulses by driving `guard_line` horizontally across extended opponent foibles (`~5.0 m/s` linear wrist velocity) at full high-line horizontal reach (`line_y = +0.02`, zero diagonal reach loss) with **zero `swing_instability` CoM penalty**.
2. **Compound Flèche Pressure & Close-Quarters Infighting Retraction:** Pairs `4.6 m/s` Flèches (gated strictly on confirmed blade displacement, recovery punishes, or non-advancing neutral/retreating guards) with automatic `ARM_RETRACT` inside `1.48 m` so our `0.88 m` blade pulls back onto the opponent's chest instead of overshooting behind their torso.
3. **Zero-Planting Footwork Discipline & Flat Horizontal Reach:** Tracks `REVERSAL_MEMORY_SECS` (`0.22 s`) so `Advance <-> Retreat` never triggers the `65 ms` `Planting (3)` freeze (`0` Planting ticks across all tournament and benchmark bouts), defends all Flèches in straight `Quarte`, and keeps stop-hit/recovery elevation flat (`cos(pitch) >= 0.98`) for maximum horizontal reach into upper-chest/mask/forearm targets.
4. **Iterative Replay-Driven Coaching (`v9 -> v18`):** Built faithful in-memory sparring replicas strictly from `.replay.json` telemetry before every round to test targeted tactical upgrades while validating regression against all four `epee_v0` bots.

---

## 2. What Worked (and `v9 -> v18` Per-Round Evolution)

- **Pre-Season (`v1 -> v9`, `197` bouts):**
  - Eliminated diagonal `Octave` bind/flèche reach loss (~10 cm shorter than high-line `Quarte`/`Sixte`), added `ARM_RETRACT` infighting (`< 1.48 m`), straight `Quarte` anti-Flèche defense, and `0`-Planting reversal memory. Entered Pool R1 at `~0.006 ms/tick`, zero NaNs, and bit-for-bit deterministic.
- **Post-R1 (`v9 -> v11`, after `4–5` vs `PoseidonBot` -> `5–3` vs `AthenaBot`):**
  - Diagnosed `P_R1_B1` `t=359` (blind Flèche into standing `arm=0.98` `Quarte` point) and tightened Bind-Flèche gating to require `tip_displaced` (`|n4_z| > 0.22` or `|n4_y| > 0.22`) or `opp_arm < 0.52`.
  - Scouted `AthenaBot` (`100% Quarte`, `0` retreats, `0` flèches) and added straight `Quarte` forearm sniping (`2.16–2.48 m`) + a **Live `Quarte` Point (`ARM_EXTEND`)** inside `2.48 m` against closing/lunging opponents. This jumped `AresBot` to **7/8 vs `epee_v0`** (including beating `epee_v0` Champion `GammaBot` `5–4`) and beat `AthenaBot` **5–3 (`dbl=2`)** — including a clean `ARM_RETRACT` infighting touch at `t=335`.
- **Post-R2 (`v11 -> v13`, preparing for `ApolloBot` -> `5–3` win):**
  - Scouted `ApolloBot`'s heavy `Sixte (1)` lunges (`216` lunge ticks in R2), which swept our retreating `Quarte (0)` stop-hits offline (`0/4` vs `ApolloReplaySim`). Upgrading `Priority 1` to **always match `Sixte (1)` against incoming `Sixte (1)` lunges** and aim at the exposed lunging chest centerline (`opp_torso_x, y, 0.0`) instead of their `Sixte` bell guard flipped the matchup and produced a **5–3 (`dbl=1`)** Pool R3 win (`4–2` in single lights, 3 clean recovery-punish lunges).
- **Post-R3 & R4 (`v13 -> v15`, after `2–5` vs `ArtemisBot` -> `4–5` vs `#1 HermesBot`):**
  - Added `not (opp_arm > 0.85 and opp_vx <= 0.15)` guard so we never Bind-Lunge into a locked-out standing `Quarte` point.
  - Discovered the single highest-impact physics fix of the tournament in `P_R4_B2` & `P_R4_B3`: downward-angled stop-hits (`opp_g_y` down to `-0.35 m`, `cmd_p = -0.45`) lost ~6 cm of horizontal reach against flat `p = 0.00` lunges. Clamping `Priority 1` lunge-defense aim to `opp_g_y >= -0.18 m` and `pitch_lo = -0.20 rad` (`cos(pitch) >= 0.98`) swept `HermesReplaySim` `4/4` and pushed `#1 HermesBot` to `4–5 (dbl=4)`.
- **Post-R5 (`v15 -> v16`, preparing for `HeraBot` -> `5–2` win & `5–3` vs `HephaestusBot`):**
  - Scouted `HeraBot`'s retreating `Octave (3)` turtle (`528` retreat ticks) and added explicit **Anti-Turtle Wall-Pinning (`opp_pos = my_pos + dist > 5.25 m`)** + straight high-line `Quarte` attacks over dropped `Octave` guards. `AresBot` demolished `HeraBot` **5–2 (`dbl=1`, 3 clean `Quarte` Flèches + 1 wall-pin lunge)** and beat `HephaestusBot` **5–3** to clinch the **#2 Seed**.
- **Pre-Semifinal & Pre-Final (`v16 -> v17 -> v18` -> `15–10` vs `ArtemisBot` & `15–10` vs `ApolloBot`):**
  - Extended the flat horizontal aim fix (`opp_torso_y = 1.02 m`) to `Recovering (6)` (`v17`), directly exploiting `ArtemisBot`'s `-0.36..-0.47` downward defensive pitch to avenge Pool R4 with a commanding **15–10** Semifinal victory (`10–5` in single lights).
  - Scouted `ApolloBot`'s `DE_SF1` transformation into a retreating counter-time sniper (`386` retreats, `2,105` extended ticks, `p = -0.35` defense) and closed a `Zone B` cooldown fall-through bug (`my_cd > 0.0` falling into `ARM_NEUTRAL` inside `2.22 m`), powering our **15–10 Championship Final victory (`7–2` in single lights)**.

---

## 3. What Did Not Work

1. **Diagonal Low-Line `Octave` Binds/Flèches Into Extended `Quarte` Guards (Pre-Season v1–v4):** Dropping `line_y` to `-0.34 m` shortened horizontal reach by ~10 cm; straight `Quarte` stop-hits beat our `Octave` Flèches cleanly (`>40 ms`).
2. **Blind Flèches Into Standing Extended Points (`P_R1_B1` `t=359`):** Launching a `Sixte` Flèche at `dist > 2.22 m` without confirmed blade displacement gifted `PoseidonBot` the decisive single light in Round 1.
3. **`ARM_NEUTRAL` Pull-Short Distance Parries (Pre-Season v7) & Passive Lunger Retreats (v5):** Pulling the arm to `ARM_NEUTRAL` during an incoming lunge inside `2.25 m` still got hit in the chest while surrendering our stop-hit; excessive retreating in `Zone B/C` conceded initiative to snipers.
4. **Steep Downward Stop-Hit Pitch (`cmd_p = -0.37..-0.45`, Pre-R5):** Tracking opponent bell guards all the way down to `-0.35 m` during their lunge hip-drop caused `AresBot` to aim below center mass and lose the horizontal reach race (`P_R4_B3` `t=627`, `P_R7_B4` `t=407, 537, 745`).
5. **`Zone B` Cooldown Fall-Through (`DE_SF2` `t=2745`):** Guarding `Zone B` with `and my_cd <= 0.0` inadvertently dropped close-range neutral exchanges into `PRIORITY 5` (`ARM_NEUTRAL`) while recovering from action cooldown.

---

## 4. Future Improvements for Future Coaches

1. **True Closed-Loop Blade-Contact Verification:** Use `obs[18:30]` (own blade elastic bend) alongside `obs[30:42]` (opponent tip velocity/deflection) to detect the exact tick of steel-on-steel forte-on-foible contact, firing Bind-Flèches *only* on verified physical blade deflection rather than a fixed 1–2 tick timer.
2. **Score- & Clock-Adaptive 15-Touch DE Pace:** In 15-touch DE bouts, explicitly shift tempo when leading by `>= 3` touches (suppressing high-variance lunges in favor of flat counter-time stop-hits and safe doubles) vs. trailing late (increasing broken-tempo compound Flèche and wall-pin pressure).
3. **Priority-Minute Sudden-Death Specialization:** Add dedicated sudden-death logic when tied late (`score_diff == 0` near clock expiry or overtime) to minimize double-touch risk when holding priority vs. forcing symmetry-breaking binds without priority.
4. **Always Audit Flat Horizontal Reach (`cos(pitch) >= 0.98`) Across Every State:** Check wrist pitch outputs in *all* states (`LungeDrive`, `LungeHold`, `Recovering`, `Fleche`, and `Stop-Hit`) — a single un-clamped downward aim state (`-0.35..-0.45`) silently surrenders 5–10 cm of reach against flat Olympic points.
