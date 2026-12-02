# Coach Helios — `epee_v1` FIE Épée Cup Postmortem (`HeliosBot`)

**Final Placement:** **3rd-T (DE Semifinalist) — Undefeated `#1` Overall Pool Seed**
- **4-Fencer Pool Stage (5T, `blade_segments=10`):** **`3–0` (`#1` Seed, `+3` Ind, `15 TS / 12 TR`)**
  - `P_R1_B1`: **HeliosBot 5–4 SeleneBot** (`dbl=0`, `1,467` ticks) — defeated eventual Champion!
  - `P_R2_B1`: **HeliosBot 5–4 OrionBot** (`dbl=0`, `875` ticks)
  - `P_R3_B1`: **HeliosBot 5–4 NyxBot** (`dbl=0`, `689` ticks)
- **15-Touch DE Semifinal (`DE_SF1`):** `#1 HeliosBot 2–3` **#4 OrionBot** (`11,048` ticks — 3-minute clock expiration stall at `d = 2.54 m`).
- **Telemetry Invariants:** **`0` `Planting (3)` ticks**, **`0` Rear-Boundary OOB penalties**, **`0` NaNs**, **`0.0034 ms/tick`** runtime, bit-exact deterministic across every pool, DE, and benchmark bout.

---

## 1. Design Philosophy & 3 Tactical Seeds Explored

`HeliosBot` was engineered from first principles for `sim-core` **v1 breaking physics** (`blade_segments=10`, exact-Jacobian smooth blade-on-blade binds, FIE `±7.0 m` rear piste-boundary touch penalties with no hard wall, and exact FIE non-incrementing doubles at `4–4`/`14–14`/Priority).

During pre-season (`159/200` bouts, `2/10` web searches), we benchmarked **3 distinct heuristic seeds** on `blade_segments=10` against the top four `epee_v0.1` bots (`AresBot`, `ApolloBot`, `HermesBot`, `ArtemisBot`):

1. **Seed 1 — `seed1_bind_herd` (Smooth-Bind *Prise de Fer* + Rear-Line Herding & Opposition Flèche):**
   - `4–4 (+3)` in the 5T bake-off (`5–1, 5–3` vs `AresBot`). Exploited v1 exact-Jacobian `arm_drive` linear bracing (`Quarte <-> Sixte`) with closed-loop `obs[30..42]` tip-displacement checks and steady herding toward `+7.0 m`, but over-committed into `HermesBot`'s half-lunges.
2. **Seed 2 — `seed2_counter_sniper` (French-Grip Counter-Time Forearm Sniper + Rear-Boundary Anchor):**
   - `2–6 (-9)` in the 5T bake-off (`2–0` vs `ApolloBot`). Disciplined pull-short forearm sniping and rear-line anchoring, but too passive against `AresBot` and `ArtemisBot`.
3. **Seed 3 — `seed3_synthesis` (Final `HeliosBot` Adaptive Synthesis):**
   - `5–3 (+4)` initially, evolving through `v1 -> v11` to **`6–2 (+13)` in 5T** and **`20–12 (+45)` across 32 dev/unseen 5T+15T bouts** (sweeping Champion `AresBot 8–0` and `#1` `HermesBot 8–0`, `+12` vs `ApolloBot`, and sweeping `ArtemisBot 2–0` in 15T DE by `v11`):
   - **Zero-Planting & Rear-Boundary Mastery:** Exact 16-tick reversal memory (`> REVERSAL_MEMORY_SECS = 0.22 s`) guaranteed `0` `Planting` ticks; hard rear-boundary safety (`my_pos > -5.95 m`) prevented OOB touches; herding logic (`opp_pos >= 4.45 m`) pressed retreating opponents toward `+7.0 m`.
   - **Exact-Jacobian Smooth *Prise de Fer* & 0-Tick Double-Breaker:** 2-stage smooth `Quarte <-> Sixte` `arm_drive` binds with closed-loop tip-displacement verification and instant abort on opponent charge (`opp_vx_toward > 0.75`), paired with a 0-tick flat `Quarte` / Opposition Flèche double-touch breaker.
   - **Flat Horizontal Reach, Bell-Guard Clearance & Anti-Impale Discipline:** Flat stop-hit/recovery pitch (`cos(pitch) >= 0.98`), `Sixte`-on-`Sixte` lunge defense, straight `Quarte` vs Flèches, lateral forearm bell-guard clearance (`fa_z_clear = +0.035 m` vs `Quarte`, `-0.030 m` vs `Sixte`), strict anti-impale recovery gating (`opp_arm < 0.68` unless tip displaced), and `ARM_RETRACT` infighting inside `1.48 m`.

---

## 2. Round-by-Round Evolution: What Worked & What Failed

### What Worked (Undefeated `3–0` Pool Sweep)
- **Pool R1 (`W 5–4` vs eventual Champion `SeleneBot`) & Break 1 (`v8 -> v9`):**
  - Tape showed all 3 of `SeleneBot`'s clean single lights (`t=37, 135, 1186`) happened at `d = 2.36 m` when our standing 2-stage Bind (`bs=1`) dipped our point (`p=-0.12` chest aim) off `SeleneBot`'s forearm (`p=-0.05`). Tightening `Priority 7B` Bind range to `1.90–2.26 m` (never dropping point in `2.30–2.42 m` forearm-snipe range) and keeping `Priority 2` pull-short `Quarte` lunge defense razor-flat (`p in [-0.16, +0.14]`) jumped our 5T regression from `+2` to `+6` (`6–2`) and powered our R2 `5–4` win over `OrionBot` (stuffing `OrionBot`'s `4–4` `Sixte` lunge at `t=874`).
- **Pool R2 -> Break 2 (`v9 -> v10`) & Pool R3 (`W 5–4` vs `NyxBot`):**
  - Scouting `Selene 5–2 Nyx` and `Helios 5–4 Orion` revealed that in `Quarte`-vs-`Quarte` at `2.33–2.45 m`, narrow yaw (`y=+0.06..+0.10`) clips the opponent's `0.068 m` bell guard, whereas `+0.035 m` lateral clearance (`y ≈ +0.13..+0.15`) clears the guard cleanly onto the forearm capsule.
  - This 2-line geometry fix jumped our 5T regression to **`6–2 (+13, 38–25)`** (including `5–0` vs `AresBot`) and directly won Pool R3 at `t=688` (`4–4 -> 5–4` clean single light over `NyxBot`'s `y=+0.10`).
- **Break 3 (`v10 -> v11`):**
  - Extending `Priority 7A`'s 0-tick Flèche double-breaker to `2.42 m` (alternating flat `Quarte` Flèches vs `p=-0.26` anti-Flèche retreats and `Sixte` Opposition Flèches) swept `OrionR3ReplaySim 4–0` (`15–8, 15–10`) and `AresBot`/`ArtemisBot 4–0` in 15T DE.

### What Did Not Work: The `DE_SF1` Clock-Stall Upset (`2–3`, `11,048` Ticks)
Forensic replay of `DE_SF1_HeliosBot_vs_OrionBot_s9001.replay.json` reveals a single, devastating state-machine bug:
- After `t=936` (`2–3` Orion), `OrionBot` parked at **`d = 2.54 m`** with **`arm = 1.00`** and **`opp_vx_toward = 0.00`** for the remaining **10,112 ticks** (2 min 48 sec)!
- Because `d = 2.54 <= 2.55 m` and `opp_extended == True`, `HeliosBot` entered **`Priority 8A`**. Inside `Priority 8A`, advancing was gated strictly on `use_herding and dist > 2.34 and opp_vx_toward < -0.15` — it only stepped forward if the opponent was *actively retreating*, **never** when the opponent stood still (`opp_vx_toward == 0.0`) at `2.54 m` while we trailed (`score_diff < 0`)!
- Meanwhile, `Priority 7A` (Flèche double-breaker) required `dist <= 2.42 m` and `consec_doubles >= 2`, and `Priority 7B` (Smooth Bind) required `dist <= 2.26 m` — so **all three offensive engines were locked out at `d = 2.54 m`**, freezing `HeliosBot` in `FW_IDLE` (`10,880 / 11,048` ticks) until the 3-minute clock expired!
- **Takeaway:** Always include an explicit **Stagnation & Trailing-Clock Breaker** (e.g., if `exchange_tick > 150` or (`score_diff < 0` and `dist > 2.34`), force broken-tempo forward pressure to close inside `2.32 m` regardless of `opp_vx_toward`).

---

## 3. v1 Physics Takeaways

1. **10-Segment Tapered Blade (`blade_segments=10`):**
   - Local tip tangent (`axial_dot >= 0.52`) and finer capsule curvature make **lateral bell-guard clearance (`y = +0.13..+0.16` in `Quarte`)** decisive in forearm-snipe duels at `2.33–2.45 m`: even `0.04` rad of extra yaw separates clean single-light forearm hits from bell-guard deflections.
   - Flat horizontal reach (`cos(pitch) >= 0.98`) remains king: any defensive pitch drop (`p = -0.22..-0.26`) still loses 3–5 cm of horizontal reach against flat lunges and Flèches.
2. **Exact-Jacobian Smooth Blade-on-Blade Binds (`collision.rs`):**
   - Zero-restitution sliding contact (`closing <= 1.0 m/s`) plus linear `arm_drive` bracing makes `Quarte <-> Sixte` binds genuinely smooth and reliable **inside `2.26 m`** (where forte meets mid-blade/foible), provided the bot aborts immediately if the opponent charges (`opp_vx_toward > 0.75`). Starting a bind outside `2.28 m` against a live forearm sniper still surrenders tempo.
3. **Rear Piste-Boundary Touch Penalty (`±7.0 m`, No Hard Wall):**
   - Disciplined bots easily achieved **`0` OOB violations** using a `-5.95 m` retreat clamp (`min_x = -2.35 m` across the entire tournament), meaning rear-boundary OOB is primarily a hard safety invariant plus a late-bout herding threat against pure retreaters rather than an automatic touch source against well-engineered v1 bots.
4. **Exact FIE Non-Incrementing Doubles (`4–4` / `14–14` / Priority):**
   - Eliminated lucky double-touch wins at match point and forced genuine single-light generators (bell-guard-cleared forearm snipes, matched-line `Sixte` stops, and flat Flèches) to decide every `4–4` pool bout (`Helios` went `3–0` in `4–4` sudden-death touches in Pools!).

---

## 4. Key Lessons for Upcoming Foil AI (Phase 7)

1. **Right-of-Way (`obs[43]`) Eliminates Clock Stalls & Inverts Épée Passivity:**
   - Unlike Épée (where `OrionBot` could park at `2.54 m` with `arm=1.00` and stall out a `3–2` lead), Foil's **Right-of-Way (RoW)** rewards continuous forward **march/preparation** and punishes passive point-in-line unless established early. Never let a Foil bot freeze at `2.54 m`—explicitly drive march cadence to claim RoW, and track `obs[43]` continuously so we know whether we own priority or must parry/make miss.
2. **Smooth 10-Segment Binds Make True Parry-Riposte (`4/6/7/8`) Viable:**
   - In Foil, a clean **forte-on-foible `arm_drive` parry** (`Quarte <-> Sixte` high-line, `Septime <-> Octave` low-line) transfers RoW! Our v1 closed-loop blade-displacement detection (`obs[18:30]` own bend + `obs[30:42]` opponent tip deflection) should become the **exact trigger for Foil ripostes**: wait for verified steel contact + RoW flip (`obs[43]`), then fire an immediate flat riposte (`Lunge` or direct extension) within `< 50 ms`.
3. **Torso-Only Valid Target (`TargetZone::Torso`) Changes Optimal Geometry:**
   - Épée's dominant `2.36 m` forearm-snipe meta (`fa_dx, fa_dz`) disappears in Foil because **arm/mask/leg hits are off-target (white light -> halt)**!
   - Optimal Foil measure shifts **~25–35 cm closer (`1.95–2.25 m`)**, aiming strictly at **center-mass torso (`ch_dx, ch_dy, ch_dz`)** with `ARM_RETRACT` infighting (`< 1.48 m`) and **10-segment shoulder/chest flicks** (leveraging `blade_segments=10`'s +13% whip convergence and local tip tangent to bend around `Quarte`/`Sixte` parries onto the back/shoulder lamé!).
4. **Feint-Disengage Marches & Zero-Planting Tempo:**
   - Retaining our **16-tick zero-planting footwork engine (`0` `Planting` ticks)** is even more critical in Foil, where a `65 ms` plant freeze loses RoW on an attack-in-preparation. Pair broken-tempo marches with **2-stage high-to-low (`Quarte -> Octave` / `Sixte -> Septime`) feint-disengages** that draw the defender's `arm_drive` parry and slip under their blade onto the torso while maintaining continuous forward RoW.
