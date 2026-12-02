# Coach Apollo — `epee_v1` Grand Prix Postmortem (`ApolloBot`)

**Final Placement:** **2nd Place (Silver Medal / Runner-Up)**  
- **Pool Stage (8-Fencer 5-Touch):** `4–3` (`#4` Seed, `-4` Ind): W vs `HeraBot` (`11–10` Priority), W vs `HephaestusBot` (`5–4` Priority), L vs `AresBot` (`3–5`), L vs `AthenaBot` (`4–5`), W vs `PoseidonBot` (`5–4`), W vs `ArtemisBot` (`5–4` Priority), L vs `HermesBot` (`0–5`).
- **DE Bracket (15-Touch):**
  - `DE_SF1`: **#4 `ApolloBot` 15–12 #1 `HermesBot`** (`dbl=4`, `4814 ticks`) — avenged 0–5 Pool R7 loss!
  - `DE_FINAL`: `#4 ApolloBot` 10–15 **#2 `AresBot`** (`dbl=8`, `2385 ticks`).

---

## 1. Design Philosophy

`ApolloBot` was engineered as a pure-Python Olympic Épée heuristic around **French-Grip Distance Puppetry, Surgical Forearm/Wrist Sniping & Zero-Plant Micro-Measure**:

- **True Zero-Plant Micro-Measure Engine:** Modeled `fencer.rs`'s exact `REVERSAL_MEMORY_SECS = 0.22 s` (14-tick) advance/retreat reversal window (`_adv_mem`, `_ret_mem`) and enforced an absolute zero-plant invariant (**`0` `Planting` ticks** across every benchmark and regression bout). Early-braked micro-advances outside opponent lunge range so `_adv_mem` drained to `0` before contact, preserving clean pull-short retreats.
- **Exact 3D Geometry & Surgical Forearm Sniping:** Estimated our own 3D guard/wrist with cubic lunge hip-drop, reconstructed the opponent's bell guard from `obs[30..36]` (`2*n1 - n2`) with blade-clash noise clamping, and aimed `0.15 m` behind their `0.068 m` guard onto the `0.045 m` forearm capsule. Kept the sword arm protected in `ARM_NEUTRAL` outside `2.14 m` against neutral opponents while firing retreating/standing/half-lunge forearm snipes against premature extensions.
- **Physics-Safe Counter-Time & Sliding-Window Adaptation:** Enforced strict anti-impale recovery-punish rules (`opp_arm < 0.68`, never lunging into an `arm=1.00` recovering wall), online double-touch streak detection via `obs[46]` across `TouchScored` transitions, sliding-window opponent profiling (`_opp_lunge_ema`, `_opp_ext_ema`, `_opp_ret_ema`), and CoM-safe wrist slew limiting (`com_offset_ratio < 0.55`).
- **Performance & Determinism:** `~0.006 ms/tick` (16× under budget), zero NaNs, bit-for-bit deterministic, and **`30–2` (93.8%)** in 5-touch / **`7–1` (87.5%)** in 15-touch pre-season benchmarks vs all four `epee_v0` bots (`GammaBot`, `AlphaBot`, `BetaBot`, `DeltaBot`).

---

## 2. What Worked (and the 15–12 Semifinal Upset Over `#1 HermesBot`)

1. **Forensic Tape Coaching Breaks (Flipping `0–5` into `15–12` vs `#1 HermesBot`):**
   - Inspecting `P_R7_B2` (`HermesBot 5–0 ApolloBot`) revealed that all 5 pool touches stemmed from our `opp_extended = opp_arm > 0.56` threshold reacting **2 full ticks (33 ms) late** to `HermesBot`'s 2-tick Hand-Before-Foot `Quarte` lunges (`arm: 0.42 -> 0.55 -> 0.65 -> Lng`), combined with late reach-parity (`dist < 2.48 m`) and advancing too close against `HermesBot`'s `29% Adv` march.
   - Lowering `opp_extended` to **`opp_arm > 0.46`** (reacting on tick 1 at `0.548`), raising reach-parity extension to **`2.82 m`**, and early-braking advances against marching opponents (`opp_vx_toward <= 0.15–0.20`) completely inverted the matchup in 15-touch DE: **`ApolloBot 15–12 HermesBot` (`dbl=4`, 11–8 in clean single lights, `Adv 9.0%, Ret 8.0%, Lng 2.1%`)**.
2. **Clutch Sudden-Death Priority Discipline (`3–0` in Pool Overtime):**
   - Won all three sudden-death Priority Minute bouts in the pool (`11–10` vs `HeraBot`, `5–4` vs `HephaestusBot`, `5–4` vs `ArtemisBot`) by refusing to counter-lunge into incoming lunges and keeping `0` `Planting` freezes.
3. **Sliding-Window Archetype Gating:**
   - Replacing monotonic `_opp_total_lunges == 0` with sliding-window `_opp_lunge_ema < 0.015` (R4 break) and adding `_opp_ret_ema <= 0.025` (R5 break) powered back-to-back clutch pool wins over `PoseidonBot` (`5–4`) and `#2 ArtemisBot` (`5–4`) to clinch Top 4.
4. **Razor-Flat `LungeDrive` Pitch Clamping & Sixte-Lunge Chest Lock:**
   - Eliminated ceiling-pitch spikes (`+0.33` -> `<= +0.14 rad`) during lunges and removed the 50 ms sideways yaw whip against `Sixte` lunges spotted in `DE_SF1`.

---

## 3. What Did Not Work (and the 10–15 Championship Final vs `AresBot`)

Inspecting `DE_FINAL_ApolloBot_vs_AresBot_s7001.replay.json` (`ApolloBot 10–15 AresBot`, `dbl=8`, `2385 ticks` — `2–7` in clean single lights) pinpoints three clear failure modes:

1. **`AresBot`'s Standing `Sixte` Stop-Hit + `Quarte` Recovery-Punish Counter (`t=49..55`, `t=700..706`, `t=819..825`, `t=1906..1912`):**
   - In `DE_SF2`, `AresBot` had retreated `5.6%` of ticks. In `DE_FINAL`, `AresBot` dropped its retreat rate to **`1.1%`**, staying just *below* our `_opp_ret_ema > 0.025` gate!
   - That re-enabled `ApolloBot`'s `Sixte` opposition lunges (`t=49, 203, 336, 449, 587, 700, 819, 1906`). Instead of retreating, `AresBot` met our `Sixte` lunges in place with **`Idle, Ext, Sixte (p=-0.36..-0.40, y=-0.28..-0.32)`**, neutralizing our `Sixte` opposition, and immediately punished our `Recovering` with a **`Quarte` lunge (`t=51, 705, 824, 1912`)**—accounting for **4 of `AresBot`'s 7 clean single lights**.
2. **Static `Sixte` Lunge Over-Reliance When Trailing (`_opp_ret_ema` Only Checked Retreats, Not `Sixte` Match-Defense):**
   - Our `is_static_sniper` / `break_doubles` logic assumed any low-retreat opponent in `Quarte` would fail to defend a `Sixte` lunge (true vs `AlphaBot` and `PoseidonBot`, false vs `AresBot`, who actively switched into `Sixte` defense `66.0%` of the Final!).
3. **Late-Bout `Idle` Forearm Standoffs Against `Quarte` Lunges (`t=1415..1421`, `t=2028..2034`, `t=2262..2268`):**
   - In the final third of the bout, `ApolloBot` still got caught in `FW_IDLE` (`Ret 3.9%` vs `8.0%` in SF1) right after micro-advances (`t=2262`), giving `AresBot` clean straight `Quarte` lunges without pull-short separation.

---

## 4. Future Improvements for Future Coaches

1. **Track Lunge-Success / Recovery-Punish Feedback Online (Not Just Retreat Rate):**
   - Do not gate `Sixte` opposition lunges solely on `_opp_ret_ema`. Track whether our last 2 lunges resulted in a clean single, a double, or an opponent recovery-punish (`score_diff` delta right after `my_fw == _ST_RECOVERING`). If an opponent punishes our `Recovering` even once (whether by retreating like `ArtemisBot`/`AthenaBot` *or* by standing `Sixte` opposition like `AresBot`), immediately **suppress deep `Sixte` lunges** and force them to initiate into our counter-time game.
2. **True 2-Stage Blade-Take (*Prise de Fer* Beat-Disengage) Against Standing `Sixte` Defenders:**
   - Against an opponent who mirrors our `Sixte` lunge with `Idle, Ext, Sixte`, a direct `Sixte` lunge runs blade-into-blade. Execute a crisp 2-tick **cross-line `Sixte -> Quarte` linear arm-drive beat** (`collision.rs` `arm_drive` bracing) and only release the lunge once `opp_tip_z` is physically displaced off-axis.
3. **Pure Counter-Time Discipline in 15-Touch DE:**
   - In `DE_SF1` (`15–12` vs `#1 HermesBot`), `ApolloBot` lunged only `2.1%` of ticks and retreated `8.0%`. In `DE_FINAL`, lunging `4.3%` and retreating `3.9%` played directly into `AresBot`'s recovery-punish trap. Making our **low-lunge, high-retreat French-grip counter-time** the default whenever an opponent's `Sixte` usage exceeds `40%` would have kept the Final in our highest-EV phase.
4. **Never Assume an Opponent's Semifinal Tendency Stays Static in the Final:**
   - `AresBot` shifted from `Ret 5.6%` in SF2 to `Ret 1.1%` in the Final. Always build **outcome-driven online switches** (adapting to who is actually scoring single lights every 2–3 touches) rather than relying purely on pre-match kinematic thresholds.
