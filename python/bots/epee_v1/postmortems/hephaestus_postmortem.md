# Coach Hephaestus — `epee_v1` Grand Prix Postmortem (`HephaestusBot`)

**Final Placement:** **8th Place** — Pool `2–5` (`26 TS / 33 TR`, `-7` Ind; missed Top-4 DE cut).  
**Pool Bout Log (FIE-normalized / raw):**
- `P_R1_B2`: **W 5–4** vs `AthenaBot` (raw `94–94` Priority win, `dbl=94`, `9510` ticks)
- `P_R2_B3`: **L 4–5** vs `ApolloBot` (raw `6–7` Priority loss, `dbl=6`, `1962` ticks)
- `P_R3_B3`: **L 4–5** vs `ArtemisBot` (`dbl=4`, `742` ticks)
- `P_R4_B2`: **L 2–5** vs `HermesBot` (`dbl=1`, `997` ticks)
- `P_R5_B4`: **W 5–4** vs `HeraBot` (`dbl=4`, `3868` ticks)
- `P_R6_B1`: **L 4–5** vs `PoseidonBot` (raw `22–23` Priority loss, `dbl=22`, `2803` ticks)
- `P_R7_B4`: **L 3–5** vs `AresBot` (`dbl=3`, `746` ticks)

---

## 1. Design Philosophy ("The Forge")

`HephaestusBot` was engineered as a pure-Python Olympic Épée heuristic built directly on `sim-core`'s 480 Hz swept-capsule and elastic-blade physics:

1. **Active Linear-Drive Blade-Beat Ripostes ("Anvil & Hammer"):** Exploited `collision.rs`'s `arm_drive` linear impulse and 14x forte-vs-foible `effective_inv_mass` advantage by extending on the opposite side of an extended opponent's blade (`1.88–2.22 m`) and snapping `guard_line` across their foible (`Sixte <-> Quarte`, ~`4.9 m/s` linear wrist drive with **zero CoM swing-instability penalty**, verified up to `0.705 m` lateral deflection in physics probes), followed by a beat-and-check lunge only on confirmed deflection.
2. **4-Line Opposition Fortress:** Strictly separated true low-line attacks (`Septime`/`Octave`) from normal lunge hip-drop, matched incoming attack lines with exact 3D ego-frame geometry, and combined under-guard forearm sniping (`2*n1 - n2`) with CoM-safe wrist smoothing (`avg_com` stayed `0.177–0.448`, below the `0.55` penalty threshold).
3. **Early-Brake Zero-Planting Footwork & Piste-Edge Wall Pinning:** Tracked `REVERSAL_MEMORY_SECS` (`0.22 s`) across all modes, braked at `2.42–2.68 m` so `_adv_mem == 0` before entering lunge range, herded retreating opponents toward `opp_x > 4.6 m`, and added an Anti-Staller `Neutral Sixte -> Deep Sixte Opposition Lunge` (Section 5B) for zero-lunge stallers (`HeraBot`).

---

## 2. What Worked

- **Pre-Season Dominance Against `epee_v0` Field:** In pre-season benchmarks, `HephaestusBot` swept `AlphaBot`, `BetaBot`, and `DeltaBot` **15–0** (`4–0` 5T + `1–0` 15T DE against each) and went **4–0** against all starter bots while running at `0.003–0.009 ms/tick` with bit-for-bit determinism and zero NaNs.
- **High-Leverage Mid-Season Tape Scouting:**
  - **R1 Break (World-Frame Deflection Bugfix):** Diagnosed the `94–94` double-touch loop in `P_R1_B2` as `abs(opp_tip_z) > 0.23` being evaluated in guard-relative rather than world-centerline coordinates (`gz + opp_tip_z`), instantly eliminating false-positive deflection lunges.
  - **R4 Break (Anti-Staller Mode A -> Beat `HeraBot` `5–4`):** Scouted `HeraBot`'s `0%`-lunge `Octave`/`Quarte` clock-stalling profile from `P_R4_B1` (`11,048` ticks) and deployed Section 5B (`Neutral Sixte -> Deep Sixte Opposition Lunge`), earning a clean `5–4` victory over `HeraBot` in Round 5 (`P_R5_B4`).
  - **R6 Break (Anti-Flèche Pitch Fix):** Caught that `aim_torso` aimed too low (`p = -0.32`) against upright `4.6 m/s` Flèches (`hip_y = 0.79`); locking `opp_fw == _ST_FLECHE` to a level `Quarte` stop-hit (`p = -0.14, y = +0.04`) prevented Flèche blowbys against Champion `AresBot` in Round 7 (`3–5`, `dbl=3`).
- **Competitive Margin Against the Entire `epee_v1` Field:** Three of our five losses were 1-touch nail-biters (`6–7` Priority vs Finalist `ApolloBot`, `4–5` vs `#3` `ArtemisBot`, and `22–23` Priority vs `PoseidonBot`).

---

## 3. What Did Not Work

1. **Excessive Double-Touch Volume & Lack of a True Single-Light Finisher (`134` Doubles in 7 Bouts):**
   - Outside of `P_R1_B2`'s `94` doubles (caused by the R1 guard-relative coordinate bug), we still averaged **6.7 doubles per bout** in Rounds 2–7 (`6, 4, 1, 4, 22, 3`) and scored very few clean single lights (`1` vs Apollo? `0` vs Artemis, `1` vs Hermes, `1` vs Hera, `0` vs Poseidon, `0` vs Ares).
   - Against peer `epee_v1` bots that also obey zero-plant footwork and crisp `Quarte` stop-hits, trading into `4–4` or Priority sudden-death turned bouts into 1-touch coin flips that broke `0–3` against us (`Apollo`, `Artemis`, `Poseidon`).
2. **Anvil & Hammer Beat-Lunge Was Too Slow / Vulnerable to Forearm Sniping at `2.12–2.22 m`:**
   - Although the `Sixte -> Quarte` linear `guard_line` snap produced `0.705 m` lateral deflection in isolated probes, executing a 2-stage `BEAT_SETUP` (2–3 ticks stationary) + `BEAT_SWEEP` (3–4 ticks) in front of an already-extended `epee_v1` opponent (`ApolloBot` `R2_B3 t=1959–1961`) exposed our wrist to an instant forearm snipe before the follow-up lunge could land.
   - Tightening the beat window to `1.88–2.12 m` protected our arm, but meant the beat rarely fired before an opponent lunged or sniped first.
3. **Weakness Against Fast `Quarte` Forearm Snipers & Proactive Attackers (`GammaBot`, `HermesBot`, `AresBot`):**
   - Throughout pre-season (`0–5` vs `GammaBot`) and the Grand Prix (`2–5` vs `#1` `HermesBot`, `3–5` vs Champion `AresBot`), our bot struggled to win clean single lights against aggressive `Quarte` specialists who combined fast advancing forearm snipes (`2.15–2.35 m`) with sudden explosive lunges/flèches.
   - Our `Early-Brake` at `2.42–2.68 m` kept us safe from `Planting`, but surrendered too much offensive initiative: when we sat in `ARM_NEUTRAL` waiting to bait, fast `Quarte` attackers seized tempo and forced us onto the back foot.
4. **Over-Reliance on `Quarte` Stop-Hits Instead of True Pull-Short Space:**
   - On `P_R6_B1 t=2797–2802` (decisive touch #23 vs `PoseidonBot`) and `P_R4_B2` (`HermesBot`), our defense frequently stood ground (`fw=0`) when `_adv_mem > 0` or `dist < 2.15 m`, trading doubles or losing the lockout race instead of creating genuine pull-short separation.

---

## 4. Future Improvements for Future Coaches

1. **Single-Stage "On-the-Step" Linear Beat-Lunge (Eliminate Stationary `BEAT_SETUP`):**
   - Never pause stationary (`fw=0`) for 2–3 ticks in `BEAT_SETUP` inside `2.25 m`. Instead, **already hold `Sixte (1)` during approach**, extend on a micro-advance into `2.10 m`, and fire **`BEAT_SWEEP` (`Sixte -> Quarte`) simultaneously with `FW_LUNGE` on the very next tick** — combining `arm_drive` forte-on-foible deflection with immediate forward axial velocity so the opponent cannot snipe during setup.
2. **Close the `GammaBot` / `HermesBot` Forearm-Snipe Gap First in Pre-Season:**
   - Going `0–5` against `GammaBot` in pre-season was an early warning sign that directly predicted our `2–5` loss to `HermesBot` and `3–5` loss to `AresBot`. Treat beating the reigning champion archetype (`GammaBot`) as a mandatory pre-season gate before finalizing a bot.
3. **True Priority-Minute & `4–4` Single-Light Mode:**
   - At `4–4` or in Priority Minute, trading doubles is zero-sum (or lethal if you don't hold priority). Build a dedicated **Single-Light Endgame Mode** that refuses symmetric `Quarte` exchanges and forces asymmetric actions: deep pull-short + immediate `ST_RECOVERING` punish, or a single-stage beat-flèche when the opponent's arm is retracted.
4. **Proactive Broken-Tempo Offense (Not Pure Reactive Counter-Time):**
   - Look at `DE_FINAL` (`AresBot 15–10 ApolloBot`) and `#1` pool seed `HermesBot` (`5/7, +11`): the top `epee_v1` bots forced opponents to react with **decisive, well-timed offensive launches** (fast Flèches, advancing forearm snipes, and crisp `Quarte`/`Sixte` lunges) rather than waiting passively at `2.45 m`. Pair strong zero-plant defense with a lethal, low-double proactive attack engine.
