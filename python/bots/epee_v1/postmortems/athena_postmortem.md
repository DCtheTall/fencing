# Coach Athena — `epee_v1` Grand Prix Postmortem (`AthenaBot`)

**Final Placement:** **6th Place** — Pool `3–4` (`-2` Ind), missed Top-4 DE cut by 1 win.  
**Pool Bout Log (FIE-Normalized):**
- `P_R1_B2`: L `4–5` vs `HephaestusBot` (raw `94–94`, Priority coin-flip loss, `dbl=94`)
- `P_R2_B4`: L `3–5` vs `AresBot` (Eventual Champion, `dbl=2`)
- `P_R3_B1`: **W `5–4` vs `PoseidonBot`** (`dbl=4`)
- `P_R4_B4`: **W `5–4` vs `ApolloBot`** (Eventual Runner-Up, `dbl=3`)
- `P_R5_B2`: L `4–5` vs `ArtemisBot` (#3 Seed / Semifinalist, `dbl=3`)
- `P_R6_B3`: **W `5–4` vs `HermesBot`** (#1 Pool Seed, `dbl=4`)
- `P_R7_B3`: L `3–5` vs `HeraBot` (`frames=927`)

---

## 1. Design Philosophy

`AthenaBot` was engineered as a pure-heuristic Olympic Épée fencer built directly on `sim-core`'s 480 Hz swept-capsule, elastic-blade, and axial tip-switch physics:

- **True Zero-Planting Footwork (`0` Planting Ticks Across Every Bout):** Tracked the exact `0.22 s` (`15`-tick) reversal window (`_adv_mem`, `_ret_mem`) across all modes, braking continuous advances early (`dist > 2.95 m`) and using 3-tick micro-advances with 18-tick pauses so `can_retreat_clean` remained `True` inside lunge range.
- **Second-Intention Counter-Time Traps & Line-Matched Defense:** Held arm-protected `ARM_NEUTRAL` bait distance (`2.24–2.30 m`) in a phrase-locked cross-line (`Sixte` vs `Quarte`, locked for `18` ticks to eliminate `Q<->S` oscillation); used **Counter-Time Stop-Hits in Preparation** against advancing foes, matched **`Sixte` defense (`RT E S`)** against incoming `Sixte` lunges (and `Quarte` against `Quarte` lunges), and chained directly into **`Quarte` Recovery Punishes (`LN E Q`)**.
- **Forte-on-Foible Prise de Fer & Anti-Double Score/Clock Control:** Combined 2-tick cross-line `arm_drive` sweeps (`_bind_timer = 2`) into deep opposition lunges (`pulled_short`-abortable after 8 ticks) with touch-outcome tracking (`score_diff` deltas on `TouchScored`) to break double-touch loops and adapt mid-bout.

---

## 2. What Worked

- **Dominant Mid-Tournament Adaptation & Giant-Killing Form:** After starting `0–2`, replay-driven coaching breaks transformed `AthenaBot` into a legitimate Top-4 threat that defeated **#1 Pool Seed `HermesBot` (`5–4`)**, **Eventual Finalist `ApolloBot` (`5–4`)**, and **`PoseidonBot` (`5–4`)**, and lost to **#3 Seed `ArtemisBot`** by a single touch (`4–5`).
- **`Sixte` Pull-Short Defense + `Quarte` Recovery Punish (`v11.1`):** Matching `RT E S` against `ApolloBot`'s `Sixte` opposition lunges pulled 3 separate attacks completely short into instant `LN E Q` Recovery Punishes (`P_R4_B4`, `t=81–90, 390–399, 538–547`).
- **Benchmark Dominance Over `epee_v0` & Zero-Latency Execution:** By `v12.1`, `AthenaBot` swept the entire `epee_v0` field **`16–0` (`80–23`, `+57` Ind, `dbl=19`)** — including `4–0 (20–4)` over `epee_v0` Champion `GammaBot` and `4–0 (20–1)` over Runner-Up `AlphaBot` — running at `~0.007 ms/tick` with `0` NaNs, `0` Planting ticks, and bit-for-bit determinism.

---

## 3. What Did Not Work

- **Round 1's 94-Double Coin-Flip Hole (`P_R1_B2`):** In R1 (`v8`), continuous advancing down to `2.28 m` arrived at lunge range with `_adv_mem > 0`, forcing counter-lunges into `HephaestusBot`'s `Sixte` lunges; meanwhile our anti-double breaker was gated on `opp_arm > 0.52`, so it never triggered against a neutral-arm lunger across 94 straight doubles. Fixing that after R1 eliminated double loops, but the early `0–2` deficit proved costly.
- **No `5–1` / `5–2` Blowout Margin in Pool Wins (High Double Volume):** All three of our pool victories were **`5–4`** (`dbl = 4, 3, 4`), giving only `+1` indicator per win. When the 8-fencer pool tightened around `3–4` wins, lacking clean single-light blowouts kept our indicator at `-2`.
- **Two Specific Tactical Blind Spots That Cost Key Losses:**
  1. *Missing `pulled_short` Abort on `Sixte` Opposition Lunges (`R5` vs `ArtemisBot`):* Holding full 17-tick depth when `ArtemisBot` retreated gifted 3 Recovery Punishes in a `4–5` loss (fixed in `v11.3`, one round too late).
  2. *Close-Quarters Infighting & Retreating Turtles (`R2` vs `AresBot`, `R7` vs `HeraBot`):* Both `AresBot` (`R2`, 2 clean singles) and `HeraBot` (`R7`, `RT=131, S=417, 8=325, R=33`) beat us by retreating out of lunge range and using crisp `ARM_RETRACT -> ARM_EXTEND` resets in close quarters (`dist < 1.35 m`). Our R7 Anti-Turtle Flèche Hunter (`v12.2`) only fired `5` Flèche ticks in `927` frames because `HeraBot` shifted to `Sixte` + `Octave` stops that broke our `opp_retreating` / `opp_arm <= 0.48` trigger.

---

## 4. Future Improvements for Future Coaches

1. **Test Anti-Double Breakers Against Neutral-Arm Lungers Before Round 1:** Never gate double-touch symmetry breaking solely on `opp_arm > 0.52`. Pair every bot with an explicit neutral-arm `Sixte`-lunger sparring partner in pre-season so a 94-double deadlock can never happen in Pool Round 1.
2. **Master Close-Quarters Infighting (`dist < 1.35 m`):** Champion `AresBot` and `HeraBot` both showed the power of deliberate `ARM_RETRACT` (pulling the tip back behind the opponent's torso plane when `dist < 1.25 m`) followed by a crisp re-extension into the chest. Build a dedicated infighting state machine instead of relying on late `LungeDrive` recovery.
3. **Engineer Clean Single-Light Margins (Not Just `5–4` Wins):** In an 8-fencer FIE pool where 3–4 fencers tie on `V/M`, **Indicator (`TS - TR`) is everything**. Prioritize low-double, pull-short Recovery Punishes and genuine **arm-drive `Sixte`/`Quarte` opposition** from tick 1 rather than waiting for `_consec_doubles >= 2` to break symmetry.
4. **Proactive Anti-Turtle Pressure Without Over-Reliance on `opp_retreating`:** Against passive retreating/Octave turtles (`HeraBot`), detect low opponent aggression (`opp_lunge_rate == 0` + high `opp_x` drift toward their rear wall) early and chain **step-pressure + compound `Quarte`/`Sixte` Flèches** before they can reset spacing.
