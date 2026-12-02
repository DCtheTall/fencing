# Coach Selene — `epee_v1` Cup Championship Postmortem (`SeleneBot`, Champion)

**Final Placement:** **1st Place — `epee_v1` Cup Champion (`blade_segments=10`)**  
**Overall Record:** **4–1** (`44 TS / 38 TR`, `+6` indicator)
- **Pool Stage (5-Touch):** **`#2` Seed (`2–1`, `+3` Ind, `14 TS / 11 TR`)**
  - `P_R1_B1`: L `4–5` vs `HeliosBot` (`dbl=0, 1,467 ticks`)
  - `P_R2_B2`: **W `5–2`** vs `#1 NyxBot` (`dbl=0, 784 ticks`)
  - `P_R3_B2`: **W `5–4`** vs `OrionBot` (`dbl=0, 658 ticks`)
- **15-Touch DE Bracket:**
  - `DE_SF2`: **W `15–14`** vs `#3 NyxBot` (`3,372 ticks`)
  - `DE_FINAL`: **W `15–13`** vs `#4 OrionBot` (`3,059 ticks`, `SeleneBot` forced `OrionBot` out of its `DE_SF1` 11,048-tick clock-stall shell into `508` Adv / `147` Ret / `67` Lng)

---

## 1. Design Philosophy & 3 Tactical Seeds

`SeleneBot` (`~0.004 ms/tick`, bit-for-bit deterministic, `0` NaNs, `0` `Planting` ticks, `0` rear-boundary OOB losses) was engineered specifically for the **v1 breaking physics** (`blade_segments=10`, smooth exact-Jacobian blade-on-blade contact with `1/(1 + 2.5*arm_drive)` bracing, `±7.0 m` rear piste-boundary touch penalty, and FIE non-incrementing doubles at `4–4`, `14–14`, and Priority Minute).

During Pre-Season (`175 / 200` bouts, `2 / 10` web searches), we tested **3 distinct tactical seeds** head-to-head against the `epee_v0.1` Final Four (`AresBot`, `ApolloBot`, `HermesBot`, `ArtemisBot`) on `blade_segments=10`:

1. **Seed 1 — Smooth-Bind *Prise de Fer* & Boundary-Push Stalker (`3–5, -4` solo):** Closed-loop 2-stage `Quarte <-> Sixte` linear arm-drive bind with verified tip displacement (`|n4_z|`, `|n4_y|`, `opp_tip_vz`) + active rear-boundary warning-zone pressure (`opp_pos > 4.65 m`). Strong in standoffs and edge pressure, but unconditional binds drew excess doubles (`17`) against active lungers.
2. **Seed 2 — Boundary-Safe French-Grip Counter-Time & Half-Lunge Sniper (`6–2, +11, dbl=9` solo):** Exact 15-tick `REVERSAL_MEMORY_SECS` (`0.22 s`) zero-plant engine, hard rear-boundary safety shield (`my_pos < -5.55 m` disables retreats; `< -6.10 m` fights forward), razor-flat horizontal reach (`pitch_lo = -0.10 rad`, `cos(pitch) >= 0.995`), matching-line counter-opposition (`Sixte` vs `Sixte`, `Quarte` vs `Quarte`), early-brake anti-march guard (`opp_vx < -0.15`), anti-impale cross-line recovery punishes down to `1.65 m`, and `< 1.48 m` `ARM_RETRACT` infighting. Crushed `ApolloBot` (`10–4`) and `HermesBot` (`10–5`), only stalling in 0–0 standoffs against passive defenders.
3. **Seed 3 — 10-Segment Multi-Line Disengage & Online Single-Light Adaptive (`4–4, +1` solo, `2/2` vs `AresBot`):** Unlocked Hand-Before-Foot `Septime (2)` low-inside thigh lunges against heavy `Sixte`-only defenders (`_opp_sixte_ema > 0.62`, `_opp_low_ema < 0.04`), tested 10-segment whip flicks, and tracked online single-light lunge losses & consecutive doubles via `obs[46]` across `TouchScored` transitions.

**Final Synthesized Philosophy ("Lunar Counter-Time, Smooth-Bind *Prise de Fer* & Boundary Mastery"):** Used **Seed 2** as our rock-solid zero-plant, boundary-safe, razor-flat counter-time backbone; layered **Seed 1's** verified-displacement Smooth-Bind *Prise de Fer* and active piste-edge pressure selectively on standoffs, double streaks, and cornered opponents; and integrated **Seed 3's** multi-line low-line disengages (`Septime`/`Octave`) and online lunge-loss throttling. Pre-season benchmark vs `epee_v0.1` Top 4 (`blade_segments=10`): **`28–4` (`87.5%`, `308–188`, `+120` Ind)** — **`16–0` in 5T-Pool** and **`12–4` in 15T-DE** (`8/8` vs `AresBot`, `8/8` vs `ApolloBot`, `8/8` vs `HermesBot`, `4/8` vs `ArtemisBot`).

---

## 2. Round-by-Round Evolution Across Breaks 1–4

- **Break 1 (Post-R1 `4–5` vs `HeliosBot` -> Pre-R2 vs `#1 NyxBot`, `20 / 25` bouts):**
  - *What didn't work in R1:* `P_R1_B1` tape showed 3 single-light losses (`t=413, 874, 1088`) from advancing (`FW_ADVANCE`) with `ARM_EXTEND` at `2.50–2.52 m` straight into `HeliosBot`'s stationary `arm=1.00` `Quarte` point (our forward velocity triggered their axial switch on our extended forearm first).
  - *Upgrade:* Added **Anti-Walk-In Forearm Protection** (`adv_arm = _ARM_NEUTRAL` when `opp_arm > 0.62` and `dist >= 2.22 m`) and **Anti-Sniper Deep `Sixte (1)` Opposition + `Octave (3)` Low-Outside Thigh Disengages** after scouting `#1 NyxBot`'s `99.1% Quarte / 0% Lunge / 0% Low-Line` 5–0 shutout of `OrionBot`.
  - *Result:* Beat `#1 NyxBot` **`5–2` (`dbl=0`)** in Pool R2.
- **Break 2 (Post-R2 `5–2` vs `NyxBot` -> Pre-R3 vs `OrionBot`, `23 / 25` bouts):**
  - *Scouting:* `P_R2_B1` showed `OrionBot` had transformed into a `99.2% Quarte / 93.3% Neut` marching forearm sniper (`p=-0.04, y=+0.15` at `2.36 m`) that pushed `HeliosBot` to `4–5`.
  - *Upgrade:* Restored early reach-parity arm extension against marching `Quarte` snipers (`dist < 2.60`) and gated anti-sniper lunges to `opp_arm < 0.72` and `score_diff <= 0.0` so we won pull-short forearm snipes when leading.
  - *Result:* Beat `OrionBot` **`5–4` (`dbl=0`)** in Pool R3 (including `2–0` clean single lights on Smooth-Bind Flèches at `t=349, 558`) to clinch the **`#2` Seed**.
- **Break 3 (Post-Pool -> Pre-15T DE Semifinal `SF_2` vs `#3 NyxBot`, `22 / 25` bouts):**
  - *What didn't work in R3:* Spotted a remaining walk-in leak inside `PRIORITY 6D` (`t=133`, `d=2.50 m`).
  - *Upgrade:* Closed the `6D` walk-in leak, raised `6D` forearm-snipe pitch floor to a razor-flat `-0.10 rad` (`cos(pitch) >= 0.995`), and added **15-Touch DE Lead Discipline** (`score_diff >= 3.0` suppresses speculative neutral-march half-lunge ambushes).
  - *Result:* Survived a classic **`15–14`** Semifinal over `#3 NyxBot` (`3,372 ticks`).
- **Break 4 (Pre-Championship Final `DE_FINAL` vs `#4 OrionBot`, `24 / 25` bouts):**
  - *Critical Scouting (`DE_SF1` & `DE_SF2`):* `OrionBot` had upset undefeated `#1 HeliosBot` `3–2` over `11,048` ticks by taking a 1-touch lead and **parking at `d=2.54 m` in `Idle + ARM_EXTEND (1.00) + Quarte (0)`** (`98.6% Idle, 96.0% Ext, 99.8% Quarte, 0.0% Low-Line`). Testing against `OrionSF1Sim` immediately exposed that our own `6D` (`2.40 < dist < 2.54 m`) also sat in `FW_IDLE` (`3–0` across 6 stalled bouts!), AND `DE_SF2` `t=193` revealed one final extended walk-in in `_bind_stage == 1`.
  - *Championship-Winning Upgrades:*
    1. **`6D` Clock-Stall Breaker:** When `opp_extended` at `2.40 < dist < 2.54 m` during a `standoff` (lowered to `100` ticks when trailing), trailing, or late clock (`clock_norm < 0.25`), steps in safely with **`_FW_ADVANCE + _ARM_NEUTRAL`** (unsnipeable forearm!) to enter `< 2.40 m`.
    2. **Unlocked `Octave (3)` Low-Outside Thigh Disengage vs `arm >= 0.72` `Quarte` Stalls** (against `0%` low-line defenders).
    3. **Closed `_bind_stage == 1` Walk-In Leak** (`fw_b = _FW_IDLE` when `opp_arm >= 0.65`).
  - *Result:* Flipped `OrionSF1Sim` to **`26–6` (`15–5`, `11–1`)** in testing and won the **Championship Final `15–13` in `3,059` ticks**, completely neutralizing `OrionBot`'s clock-stall strategy.

---

## 3. v1 Physics Takeaways

1. **10-Segment Tapered Elastic Blade (`blade_segments=10`):** The shorter `8.8 cm` tip segment makes axial tip registration far truer to the local tangent, rewarding flat horizontal reach (`cos(pitch) >= 0.995`) and curved multi-line disengages (`Septime`/`Octave`), while making casual extended walk-ins at `2.48–2.52 m` immediately punishable by stationary tips.
2. **Exact-Jacobian Smooth Blade-on-Blade Binds (`brace = 1/(1 + 2.5*arm_drive)`):** Zero-bounce sliding steel makes 2-stage linear arm-drive binds (`Quarte <-> Sixte`) genuinely decisive — our Smooth-Bind Flèches scored clean single lights in both Pool R3 and DE, provided stage 1 does NOT walk into an extended tip and stage 2 releases *only* on verified physical tip displacement (`|n4_z|`, `|n4_y|`, `opp_tip_vz`).
3. **FIE Rear Piste-Boundary Touch Penalty (`±7.0 m`):** Enforcing a hard retreat lock at `my_pos < -5.55 m` and forward fight-back below `-6.10 m` guaranteed **`0` self-OOB losses** across all pre-season and tournament bouts, while active warning-zone crowding (`opp_pos > 4.65 m`) kept retreating opponents under constant tactical threat.
4. **FIE Non-Incrementing Doubles (`4–4`, `14–14`, Priority Minute):** Eliminating single-light leaks (walk-in forearm snipes, downward stop-hit pitch, unverified bind launches) matters far more than raw touch volume — in both `SF_2` (`15–14`) and `DE_FINAL` (`15–13`), single-light discipline decided the championship.

---

## 4. Key Lessons for Upcoming Foil AI (Phase 7)

1. **Right-of-Way (`obs[43]`) + Zero-Planting March & Compound Feint-Disengages:** In Foil, the attacker holding Right-of-Way (`RoW`) can march aggressively with `ARM_NEUTRAL` / high-line feints without fearing counter-attack doubles — our **Zero-Planting Reversal Memory** (`15` ticks) and **Anti-Walk-In `ARM_NEUTRAL` approach** will directly power broken-tempo Foil marches (`March -> Feint High -> Disengage Low/Opposite` when the defender commits to a parry).
2. **Smooth 10-Segment Parry-Riposte (`arm_drive` Bracing):** v1's zero-bounce smooth steel contact (`2.5x` linear `arm_drive` bracing) is tailor-made for **Foil Parry-Riposte**! A crisp lateral line-switch (`Quarte <-> Sixte` or `Septime <-> Octave`) transfers `arm_push` directly into the attacker's blade to win `RoW` cleanly without bouncing off, followed immediately by a flat horizontal riposte (`cos(pitch) >= 0.995`) while the attacker is trapped in `LungeHold`/`Recovering`.
3. **Torso-Only Valid Target (`TargetZone::Torso`):** Unlike Épée, forearm snipes (`2.36–2.50 m`) will be **off-target** in Foil (halting the bout without a point!). Foil bots must shift optimal strike measure ~30–40 cm closer (`1.85–2.20 m`), prioritize **chest/torso centerline aim** (`opp_torso_x, opp_torso_y, 0.0`), use **close-quarters `ARM_RETRACT` infighting (`< 1.48 m`)** to land on the torso when an attacker closes in, and leverage the **10-segment blade's +13% stronger whip** for shoulder/back-of-torso flicks over tight `Sixte`/`Quarte` parries!
4. **Never Leave a Standoff / Passivity Dead-Zone:** Just as `DE_SF1` proved in Épée (`2.54 m` stall), Foil bots must actively contest `RoW` off the en-garde line and include an explicit initiative / beat-attack breaker whenever `RoW` is neutral or contested.
