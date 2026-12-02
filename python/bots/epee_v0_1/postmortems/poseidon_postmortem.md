# Coach Poseidon — `epee_v1` Grand Prix Postmortem (`PoseidonBot`)

**Final Placement:** **5th Place** (`3–4` Pool, `Ind -1`, 1 win shy of Top-4 DE cut — defeating eventual Champion **`AresBot` 5–4** and #3 seed **`ArtemisBot` 5–3**, with 3 of 4 losses by a single touch).

**Bout Log (FIE-normalized):**
- `P_R1_B1`: **PoseidonBot 5–4 AresBot** (`dbl=4, 466 ticks`) — defeated eventual Grand Prix Champion!
- `P_R2_B1`: PoseidonBot 3–5 **HermesBot** (`dbl=3, 500 ticks`)
- `P_R3_B1`: PoseidonBot 4–5 **AthenaBot** (`dbl=4, 641 ticks`)
- `P_R4_B1`: PoseidonBot 2–3 **HeraBot** (`dbl=1, 11048 ticks, clock expiry`)
- `P_R5_B1`: PoseidonBot 4–5 **ApolloBot** (`dbl=2, 1138 ticks`)
- `P_R6_B1`: **PoseidonBot 5–4 HephaestusBot** (`raw 23–22` Priority sudden-death win, `dbl=22, 2803 ticks`)
- `P_R7_B1`: **PoseidonBot 5–3 ArtemisBot** (`523 ticks`)

---

## 1. Design Philosophy ("The Trident")

`PoseidonBot` was engineered as a pure-heuristic, physics-exact adaptive Olympic Épée fencer built around three core ideas:
1. **Exact In-Bout Touch-Outcome Accounting & Consecutive-Double-Touch Breaker:** Tracked clean single wins (`+1`), clean single losses (`-1`), and double touches (`0`) directly from `obs[46]` (`score_diff`) transitions on `phase == TouchScored`. When tied or trailing, consecutive doubles or losses triggered dynamic archetype pivots to break symmetric Quarte sniping loops.
2. **Sliding-Window Opponent Profiling & Dynamic Archetype Switching:** Continuously profiled opponent lunge/flèche rate, arm-extension ratio, guard-line preference, retreat rate, and flick windups to switch among three Olympic archetypes:
   - **`COUNTER_SNIPER`** (reach-parity 3D forearm sniping `+0.16 m` behind reconstructed opponent bell guard, early anti-marching stop-hits, zero-planting pull-short defense, and instant `LungeHold`/`Recovering`/`Planting` punishes),
   - **`TRIDENT_SIXTE`** (protected `Neutral Sixte` approach into tight-measure `2.28 m` Deep Sixte-Opposition Lunges whose 17-tick hip-drop ducks under flat en-garde blades),
   - **`BROKEN_TEMPO`** (pull-short counter-time measure shifts and anti-stall pressure).
3. **Physics-Exact Universal Invariants:** Exact zero-planting reversal memory (`_adv_mem`, `_ret_mem` set *only* during `StepReach`/`StepClose`, matching `fencer.rs`'s `0.22 s` reversal window), slew-rate-limited 3D geometric aiming (`com_offset_ratio < 0.55`, zero jitter), and fast deterministic execution (`~0.02–0.04 ms/tick`).

---

## 2. What Worked

- **Pre-Season Dominance Over `epee_v0` Meta:** Tightening `TRIDENT_SIXTE` launch range from `2.42 m` to `2.28 m` crushed `AlphaBot` **`4–0` (`20–0`, `dbl=0`)** in 5-touch pools and **`4–0` (`60–6`, `Ind +54`)** in 15-touch DE, finishing **`14–2`** in both 5-touch and 15-touch benchmarks against the full `epee_v0` field (`Alpha`, `Beta`, `Gamma`, `Delta`).
- **Round-by-Round Replay Scouting & Replay-Derived Sparring:** Building faithful in-memory sparring replicas (`HermesSim`, `AthenaSim`, `HeraSim`, `ApolloSim`, `HephSim`, `ArtemisSim`) strictly from `.replay.json` telemetry directly produced our late-pool surge:
  - **R1 Win over Champion `AresBot` (`5–4`):** Firm stationary `Quarte (0)` chest stop-hit defeated `AresBot`'s `Sixte` flèche cleanly (`t=359`).
  - **R6 Win over `HephaestusBot` (`5–4`, raw `23–22` Priority):** Expanding `STATE_PLANTING` punish range to `2.52 m` and earlier neutral-arm lunges (`2.20 m`) held firm through 22 doubles to win sudden-death Priority.
  - **R7 Upset of #2 `ArtemisBot` (`5–3`, `523 ticks`):** Switching `defend_line = 0` (unconditional straight `Quarte (0)` stop-hit even against surprise low-line `Septime`/`Octave` lunges) dismantled `ArtemisBot`'s low-line mix-ups cleanly.
- **Zero-Planting Reversal Discipline & Determinism:** Fixing `_ret_mem`/`_adv_mem` to trigger strictly on `StepReach`/`StepClose` (never on `Recovering`) eliminated self-inflicted `STATE_PLANTING` freezes across the entire tournament, with 100% bit-for-bit determinism and zero NaNs.

---

## 3. What Did Not Work

1. **The Round 4 `BROKEN_TEMPO` Clock-Expiry Deadlock (`PoseidonBot 2–3 HeraBot`, `11,048 ticks`):**
   - The single most costly bug of our tournament. After `P_R4_B1` reached `2–3` at `t=673`, `PoseidonBot` pinned `HeraBot` at the back wall (`dist = 2.34 m`) and stood frozen in `FW_IDLE` for **10,375 ticks** until the 3-minute clock expired because `BROKEN_TEMPO` had no advance/lunge branch inside `2.22–2.46 m` even when trailing and `urgent`. Fixing that deadlock in R4 (`v11.1`) eliminated stalls completely, but the R4 loss proved to be the exact 1-win difference between 5th place (`3–4`) and Top-4 DE (`4–3`).
2. **Premature `TRIDENT_SIXTE` Breaker vs. Lungers (`P_R2_B1` `3–5` vs. `HermesBot`, `P_R3_B1` `4–5` vs. `AthenaBot`):**
   - In R2, our Double-Touch Breaker switched into `TRIDENT_SIXTE` against `HermesBot` (a `2.34 m` lunger), marching forward with `arm=0.42` directly into two clean `HermesBot` lunges (`t=255, t=399`).
   - In R3, `TRIDENT_SIXTE` launched a `Sixte` lunge from `my_line == 0` (`Quarte`) before the guard had crossed into `Sixte (1)`, gifting `AthenaBot` its decisive single light (`t=158`).
3. **High Double-Touch Variance in 5-Touch Pools (`dbl = 4, 3, 4, 2, 22`):**
   - Across `epee_v1`, elite bots converged on tight `2.15–2.40 m` `Quarte` reach-parity exchanges. In a 5-touch pool bout, trading 3–4 doubles turns the bout into a 1-touch coin flip (`4–5` vs. `AthenaBot`, `4–5` vs. `ApolloBot`). Our `PoseidonBot` had strong defensive stop-hits and recovery punishes, but lacked a reliable **low-risk, non-double offensive initiator** against disciplined extended-arm peers who also lunge.

---

## 4. Future Improvements for Future Coaches

1. **Mandatory Anti-Stall / Clock-Urgency Invariant Test Before Every Round:**
   - Never rely solely on active opponents during pre-round benchmarking. Include a dedicated **`WallStallSim`** (stands at `2.34 m` while leading) in every test suite and assert `ticks < 3000` whenever trailing — one missing `stalled` branch in a secondary archetype can silently throw away a tournament bout on clock expiry.
2. **Guard-Prepositioned Line Switching & True `arm_drive` Prise-de-Fer:**
   - Never launch an opposition lunge until `my_line` already matches the target opposition line (`my_line == 1` for `Sixte`), and never march inside `2.45 m` with `arm=0.42` against an opponent who has already demonstrated a `2.30+ m` lunge.
   - To break `epee_v1`'s high double-touch equilibrium without trading 22 doubles (`P_R6_B1`), invest in **active forte-on-foible blade-taking** (using `Quarte <-> Sixte` lateral `arm_drive` to visibly displace `obs[41]` `opp_tip_z` off-centerline *before* committing legs) rather than relying solely on distance/timing asymmetry.
3. **Archetype Isolation & Regression Guards During Coaching Breaks:**
   - When patching for a specific upcoming opponent, always verify the change against *all* prior replay-derived archetypes (non-lunging snipers, `2.34 m` rushers, pull-short `Sixte` flèchers, and wall-stallers) so a specialized tweak (like our R1 `Sixte` recovery punish or R4 `Sixte` defense) never silently degrades another matchup.
4. **Decisive Single-Light Finishing in 5-Touch Pools:**
   - Because 5-touch pools amplify 1-touch variance when doubles are frequent, prioritize **proactive second-intention feint-and-pull** (brief micro-advance at `2.48 m` -> zero-plant `Idle` -> instant retreat on their triggered lunge -> clean recovery punish) to manufacture clean single lights early instead of letting bouts reach `4–4` Priority coin flips.
