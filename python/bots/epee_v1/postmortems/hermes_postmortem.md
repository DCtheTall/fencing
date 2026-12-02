# Coach Hermes — `epee_v1` Grand Prix Postmortem (`HermesBot`)

**Final Placement:** **3rd-T (Semifinalist) — `#1` Overall Pool Seed**
- **8-Fencer Pool Stage:** **`5–2`, `+11` Indicator (`#1` Seed)** — W `5–3` vs `ArtemisBot`, W `5–3` vs `PoseidonBot`, L `4–5` (Priority, `5–6`) vs `HeraBot`, W `5–2` vs `HephaestusBot`, W `5–4` vs eventual Champion `AresBot`, L `4–5` vs `AthenaBot`, W `5–0` (`dbl=0`) vs `ApolloBot`.
- **15-Touch DE Semifinal (`DE_SF1`):** L `12–15` (`dbl=4`) vs `#4` `ApolloBot`.

---

## 1. Design Philosophy

`HermesBot` was engineered as a pure-Python Olympic Épée heuristic built around **Broken-Tempo Footwork, Variable-Depth Half-Lunges, and Instant Recovery-Window Punishing**, grounded directly in `sim-core`'s 480 Hz kinematics and elastic-blade physics:

1. **Zero-Planting Broken-Tempo Footwork Engine (*Temps Perdu*):** Tracked exact reversal memory (`14 ticks > 0.22 s`) so `HermesBot` never triggered the 65 ms `Planting (3)` freeze on `Advance -> Retreat`, while sampling deterministic irregular step/pause cadences to prevent rhythm-locked stop-hits.
2. **Variable-Depth Half-Lunges & Early-Extension Ambush:** Exploited `sim-core`'s cubic lunge depth curve (`MIN_LUNGE_HOLD_SECS = 0.060 s` -> 5–6 tick half-lunges with `0.55x`-scaled recovery) to break `2.05 m` Quarte walk-in doubles. Against neutral marchers (`opp_arm <= 0.46`) inside `2.42 m`, launched a 1–2 tick arm-first half-lunge ambush that hit before the opponent could finish ramping their arm (`~100 ms > 40 ms` lockout), while deploying full-depth (17-tick) `Sixte (1)` Opposition Lunges against non-lunging point-in-line snipers.
3. **Instant Recovery-Window Punisher:** Immediately cancelled steps/retreats into Pursuit Lunges on `LungeHold (5)`, `Recovering (6)`, `Planting (3)`, or high `opp_com`, with `Sixte (1)` opposition sweeps against extended `Quarte` recovering guards (`2.00–2.46 m`).
4. **Exact 3D Dynamic Hip-Drop Aiming & CoM Preservation:** Interpolated our own cubic lunge hip-drop (`0.84 m -> 0.46 m`), reconstructed opponent bell guard/forearm from `obs[30..36]`, rate-limited wrist deltas to keep `com_offset_ratio < 0.50` (zero precision jitter), and ran at `~0.005 ms/tick` with bit-for-bit determinism.

---

## 2. What Worked

- **Dominating the 8-Fencer Pool (`#1` Seed, `5–2, +11` Indicator):**
  - Finished 7 points ahead of `#2 AresBot (+4)` in indicator, beating eventual Champion **`AresBot` (`5–4`)**, **`ArtemisBot` (`5–3`)**, **`PoseidonBot` (`5–3`)**, **`HephaestusBot` (`5–2, dbl=1`)**, and shutting out **`ApolloBot` (`5–0, dbl=0`)** in Round 7.
  - Across all 7 pool rounds, `HermesBot` lost only **two** non-double regulation touches outside Priority, demonstrating exceptional single-light efficiency.
- **Arm-First Variable-Depth Half-Lunge Ambush:**
  - Powered our `5–0` shutout of `ApolloBot` (4 consecutive half-lunge single lights), our `5–2` win over `HephaestusBot`, our `5–3` win over `PoseidonBot`, and our clutch `4–4 -> 5–4` sudden-death winner against `AresBot` (`t=673`).
- **Mid-Season Tape-Driven Coaching Breaks:**
  - *R1 Break (vs `PoseidonBot`):* Added the Neutral-Arm March-and-Lunger pull-short guard -> won `5–3`.
  - *R3 Break (after `HeraBot` Priority loss):* Removed `opp_fw == Recovering` from `safe_fleche` (stopping self-impaling Flèches into extended recovering points) -> crushed `HephaestusBot` `5–2 (dbl=1)` and `AresBot` `5–4`.
  - *R5–R6 Breaks:* Added matching `Sixte`-on-`Sixte` counter-lunges and planted `Sixte` defense -> shut out `ApolloBot` `5–0` in R7.
- **Strong Pre-Season Benchmark vs `epee_v0`:** Went `13–3 (+57)` in 15-touch DE against the `epee_v0` field (`4–0` vs `AlphaBot`, `4–0` vs `DeltaBot`, `3–1` vs `GammaBot`) and `10–0 (0 dbl)` vs `FlickBot` and `IdleBot`.

---

## 3. What Did Not Work (and `DE_SF1` `12–15` Breakdown vs `ApolloBot`)

Inspecting `DE_SF1_HermesBot_vs_ApolloBot_s6001.replay.json` (`4814 ticks`) reveals the exact reason `ApolloBot` flipped our `5–0` Round 7 win into a `15–12` Semifinal victory:

1. **Straight `Quarte (0)` Recovery Punishes Inside `2.00 m` Impaling on `ApolloBot`'s Extended `Recovering (6)` Point (`t=2777, 3373, 4107, 4712`):**
   - Our `use_sixte_punish` opposition sweep in P4 was gated to `2.00 <= dist <= 2.46 m`.
   - After `0–5`, `ApolloBot` upgraded its retreat/recovery discipline (`Ret: 386`, `ARM_EXT: 2105` vs `150` in R7), deliberately holding `arm = 1.00` in `Quarte (0)` during `Recovering (6)` at `dist = 1.81–1.97 m`.
   - Because `dist < 2.00 m`, `HermesBot` launched straight `Quarte (0)` lunges directly into `ApolloBot`'s extended `Quarte` point during `Recovering (6)`, gifting **4+ clean single lights** on the exact same pattern.
2. **Low Retreat Mobility in 15-Touch DE (`Ret: 8` vs `ApolloBot`'s `Ret: 386`):**
   - Across `4814` ticks of `DE_SF1`, `HermesBot` commanded `FW_RETREAT` only **8 times** (`0.17%`), while firing `593` ticks of `Lunge` and `1140` ticks of `Advance`. When `ApolloBot` adapted to absorb our forward pressure with `386` retreats and counter-time stop-hits, `HermesBot` lacked a patient **retreat-and-bait** counter-gear in 15-touch DE.
3. **Early `safe_fleche` Over-Aggression (Pool R3 vs `HeraBot`):**
   - Before our R3 patch, firing a `+4.6 m/s` Pursuit Flèche into `HeraBot`'s extended `Recovering (6)` point (`t=848`) caused our `5–6` Priority loss—demonstrating that even a backward-moving `Recovering` blade easily depresses the axial tip switch if the pursuer charges straight onto it.

---

## 4. Future Improvements for Future Coaches

1. **Extend `Sixte`-Opposition Recovery Punish Down to `1.65 m` (or Never Straight-`Quarte` Lunge Into `Recovering + opp_arm > 0.70`):**
   - A recovering fencer holding `arm = 1.00` in `Quarte (0)` is NOT defenseless against a straight `Quarte` lunge—your own lunge speed supplies the axial velocity for their tip! Always require lateral opposition (`Sixte` vs `Quarte`, or `Quarte` vs `Sixte`) down to `1.65 m` whenever punishing an extended recovering opponent.
2. **15-Touch DE Mid-Bout Adaptation & Counter-Time Gear:**
   - Track which specific tactic is conceding single lights mid-bout (e.g., if `P4 Recovery Punish` concedes 2 single lights, automatically throttle straight recovery lunges and switch to **Pull-Short Counter-Time + Deep `Sixte` Opposition Lunges**, which went `4–0` in single lights against `ApolloBot` in `DE_SF1` at `t=456, 565, 928, 2563`).
3. **Active `arm_drive` Forte-on-Foible Beats Before Offensive Launches:**
   - Rather than relying purely on timing/distance for half-lunge ambushes, pair a 2-tick guard-line cross-sweep (`Quarte <-> Sixte`) with the half-lunge so `sim-core`'s linear `arm_push` impulse physically displaces an extended defender's tip before entering `< 2.00 m`.
4. **Defensive Mobility Parity:**
   - Maintain a healthier advance/retreat balance (`5–10%` retreats) in 15-touch DE so opponents cannot simply sit in a retreating counter-time shell and farm predictable forward lunges.
