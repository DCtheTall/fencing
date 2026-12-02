# Coach Hera — `epee_v1` Grand Prix Postmortem (`HeraBot`)

**Final Placement:** **7th Place** (`3–4` Pool, `-2` Ind; 1 win shy of DE cut line)  
**Pool Log (FIE-normalized):**
- `P_R1_B3`: **L 4–5 vs ApolloBot** *(raw `10–11` Priority, `dbl=10`, `1211` ticks — DE Runner-Up)*
- `P_R2_B2`: **L 4–5 vs ArtemisBot** *(raw `5–6` Priority, `dbl=5`, `1591` ticks — DE Semifinalist)*
- `P_R3_B4`: **W 5–4 vs HermesBot** *(raw `6–5` Priority, `dbl=5`, `849` ticks — `#1` Pool Seed)*
- `P_R4_B1`: **W 3–2 vs PoseidonBot** *(`dbl=1`, `11048` ticks, clock expiry)*
- `P_R5_B4`: **L 4–5 vs HephaestusBot** *(`dbl=4`, `3868` ticks)*
- `P_R6_B2`: **L 2–5 vs AresBot** *(`dbl=1`, `1417` ticks — Tournament Champion)*
- `P_R7_B3`: **W 5–3 vs AthenaBot** *(`927` ticks — spoiler win knocking AthenaBot out of DE)*

---

## 1. Design Philosophy

`HeraBot` ("The Phantom Serpent") was engineered as a pure-heuristic Olympic Épée specialist exploring **Absence-of-Blade, Anisotropic Whip-Coupled Flicks & Vertical-Angle Deception** grounded in `sim-core`'s 480 Hz physics:

- **Absence-of-Blade Neutral Guard (`Octave (3)` / `Sixte (1)`):** Held `ARM_NEUTRAL` in `Octave` (`y=-0.34, z=+0.285`) outside striking distance to stay completely clear of `epee_v0`'s high-`Quarte` forearm-sniping corridor, blind opponent blade-feel, and bait neutral-arm marches or low-line guard drops.
- **Anisotropic Whip-Coupled Over-Guard Transitions (`Octave -> Quarte/Sixte`):** Exploited `blade.rs`'s anisotropic V-channel cross-section (`k_down = 0.78*k`, `zeta_down = 0.72*zeta`) and vertical linear-acceleration whip coupling (`wrist_acc.y -> -whip_p`). Snapping UP from `Octave` Absence to high-line `Quarte`/`Sixte` simultaneously with forward arm extension/lunge (`wrist_axial >= 0.45`) injected downward foible whip over the opponent's `0.068 m` bell guard while preserving full `0.876 m` horizontal reach.
- **Hand-Before-Foot Discipline & Zero-Planting Footwork:** Pre-extended the sword arm (`my_arm >= 0.76–0.78`) before driving legs on offensive launches, tracked `StepReach`/`StepClose` reversal memory (`0.22 s`) separately from lunges, and braked advances early (`>= 2.50 m`) to guarantee **0 `Planting` ticks** across every benchmark and coaching validation.

---

## 2. What Worked

- **Complete Dominance Over the `epee_v0` Meta:** In pre-season and mid-season verification, `HeraBot` went **37–3 (`92.5%`, `+151` Ind)** against the entire `epee_v0` field (`16–0` in 15-touch DE, including `10–0` vs `epee_v0` Champion `GammaBot` and `10–0` vs `AlphaBot`), proving that Absence-of-Blade + Whip-Coupled `Octave -> Quarte/Sixte` transitions decisively broke the `epee_v0` meta.
- **High-Leverage Mid-Season Coaching Adaptations:**
  - *Post-R2 Lunging Elevation Fix:* Raising defensive lunge aim from `opp_hip_y + 0.40` (`p = -0.36`, diving too low) to `opp_hip_y + 0.54` (`p in [-0.25, +0.20]`) immediately upset undefeated `#1` seed **`HermesBot` (`5–4`)** in Round 3 (stopping Hermes's sudden-death Flèche cold at `t=848`).
  - *`Octave -> Quarte` Whip-Coupled Retreating Forearm Snipe:* Produced both clean single lights (`t=449, t=565`) in our Round 4 victory over **`PoseidonBot` (`3–2`, `dbl=1`)** and powered our Round 7 **`5–3`** spoiler win over **`AthenaBot`**.
- **Razor-Thin Competitiveness vs. the Top 4:** All 3 non-Champion losses (`ApolloBot 4–5`, `ArtemisBot 4–5`, `HephaestusBot 4–5`) were decided by a **single touch** (two in sudden-death Priority Minute), while running at `~0.007–0.012 ms/tick` with `0` NaNs and bit-for-bit determinism.

---

## 3. What Did Not Work

1. **Vulnerability to High-Speed `4.6 m/s` Flèches (`P_R6_B2`: `AresBot 5–2 HeraBot`):**
   - Champion `AresBot` won **3 of its 4 single lights** (`t=136, t=252, t=1416`) via identical `Quarte` Flèches (`p = -0.30..-0.35`) straight through our retreating `Quarte` stop-hit (`p = -0.25`).
   - Retreating backward (`root_vx = -2.2 m/s`) while aiming slightly low (`-0.25`) reduced our forward `wrist_axial` velocity against `AresBot`'s `4.6 m/s` charge, letting `AresBot`'s downward-angled tip depress the switch first on our lower torso/lead leg.
2. **Early-Season Aim & Recovery Leaks Cost 2 Sudden-Death Priority Bouts (`R1` & `R2`):**
   - In `R1` vs `ApolloBot` (`10–11`), `aim_forearm` from `Sixte` swung to `yaw = -0.56, pitch = -0.42` on the deciding touch (`t=1210`).
   - In `R2` vs `ArtemisBot` (`5–6`), our defensive pitch (`-0.36`) aimed below `ArtemisBot`'s lunging chest on `t=1590`, and tick-1 `Recovering` punishes (`t=325, t=437`) traded doubles because `heavy_push_s = p^2(2-p)` has near-zero backward velocity on ticks 1–2. Fixing these after R2 turned our season around (`3–2` over R3–R7), but the `0–2` start left zero margin for error.
3. **Passive Retreat Creep Toward the Rear Wall (`P_R5_B4`: `HephaestusBot 5–4`):**
   - Against relentless forward marchers (`HephaestusBot`: `447` Adv, `231` Lunge ticks), passive retreating (`528` Ret ticks) backed us to `-5.2 m` where `near_back_wall` disabled emergency retreats, costing the pivotal single light at `t=2954`.
4. **Cosine Reach Loss in Direct Low-Line Sniping:**
   - Early prototypes that sniped directly *from* `Octave (3)` lost `~10 cm` of horizontal reach (`0.88 * cos(pitch) * cos(yaw) ≈ 0.78 m`) against flat `Quarte` blades (`0.876 m`), forcing us to use `Octave` strictly as a detached Absence stance and transition *upward* into `Quarte`/`Sixte` on impact.

---

## 4. Future Improvements for Future Coaches

1. **Dedicated Anti-Flèche Counter-Lunge / Low-Line Opposition:** Against `epee_v1` Champion-caliber Flèchers (`AresBot`), retreating in `Quarte` is insufficient — either hold ground with a flat/slightly upward `Quarte`/`Sixte` stop-hit into their charging chest *or* execute a **forward counter-lunge with lateral `Sixte` opposition** so `v_axial` is strongly positive and their blade is physically swept offline before contact.
2. **True Active Blade-Taking (`Prise de Fer` / Beat-Lunge) Before Offensive Launches:** `HeraBot`'s Absence-of-Blade excelled at denying opponent blade-feel, but against disciplined `epee_v1` fencers who hold `ARM_EXTEND` at `2.05–2.25 m`, adding a deliberate **cross-line beat (`Sixte <-> Quarte` linear `arm_drive`)** and launching *only* once `obs[41]` (`opp_tip_z`) confirms blade displacement would convert `5–4` double-heavy pool bouts into clean `5–1 / 5–2` wins.
3. **Dynamic Strip-Position Control (`my_x` Territory Management):** Never let a marching opponent push you past `-3.5 m` without reclaiming ground via a broken-tempo feint-advance or beat-lunge; treat piste real estate as a first-class resource alongside distance.
4. **Priority-Minute Sudden-Death Mode:** In sudden-death overtime (where doubles repeat infinitely and a single light ends the bout immediately), switch to a dedicated low-variance **counter-time & single-light-only** policy rather than repeating regulation lunge patterns that produced 10+ consecutive doubles.
