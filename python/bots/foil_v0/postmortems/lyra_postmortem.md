# Coach Lyra — `foil_v0` Inaugural FIE Foil Cup Championship Postmortem (`LyraBot`, Champion)

**Final Placement:** **1st Place — Inaugural `foil_v0` FIE Foil Cup Champion (`weapon="foil"`, `blade_segments=10`)**  
**Overall Tournament Record:** **6–1** (`50 TS / 7 TR`, `+43` indicator) — **6 consecutive wins (`50–2`)** after an `0–5` opener!
- **6-Fencer Pool Stage (5-Touch):** **`#1` Overall Seed (`4–1`, `+13` Ind, `20 TS / 7 TR`)**
  - `P_R1_B2`: L `0–5` vs `CassioBot` (`1,705` ticks, `halts=4`)
  - `P_R2_B3`: **W `5–0`** vs `VegaBot` (`896` ticks, `halts=2`)
  - `P_R3_B3`: **W `5–2`** vs `DracoBot` (`1,251` ticks, `halts=2`)
  - `P_R4_B2`: **W `5–0`** vs `AltairBot` (`913` ticks, `halts=0`)
  - `P_R5_B1`: **W `5–0`** vs `CyrusBot` (`827` ticks, `halts=0`)
- **15-Touch Direct Elimination Bracket:**
  - `DE_SF1`: **W `15–0`** vs `#4 DracoBot` (`3,789` ticks, `halts=9`)
  - `DE_FINAL`: **W `15–0`** vs `#3 AltairBot` (`halts=0`, **back-to-back `15–0` DE shutouts!**)
- **Telemetry Invariants:** **`0` `Planting` ticks** across every tournament bout, **`0` self-OOB losses**, **`0` NaNs**, **`~0.0024 ms/tick`** runtime, bit-exact deterministic.

---

## 1. Design Philosophy & 3 Pre-Season Tactical Seeds

`LyraBot` was engineered as a pure-Python heuristic (zero ML/RL) specifically for `sim-core` **FIE Foil (`blade_segments=10`, torso-only valid target, `300 ms` lockout, `obs[43]` Right-of-Way, and `forte × balance` `bind_loss`)**. During pre-season (`3 / 10` web searches, `156 / 200` bouts), we benchmarked three distinct Foil seeds against 4 synthetic Foil archetypes (`FoilRusher`, `FoilMarcher`, `FoilParrier`, `FoilPiL`) plus `SeleneBot`/`HeliosBot` in Foil mode:

1. **Seed 1 — Distance Pull-Short ("Attack-No") & Reprise Specialist (`9–3, +40`):**
   - Controlled measure at `2.04–2.58 m` (with a hard `-5.20 m` rear-boundary shield) to pull over-eager lungers short into `LungeHold`/`Recovering` (`RowReason::AttackNo`), then launched zero-Planting reprise lunges (`Lunge` bypasses `Planting` in `fencer.rs`) into the opponent's dropping torso. Only standalone seed to beat `FoilRusher` (`5–3`), but stalled `0–0` vs `FoilPiL`.
2. **Seed 2 — Multi-Line Forte Parry & Bind-Control Riposter (`6–6, +15`):**
   - Preserved compact balance (`parry_mult == 1.0`, wrist slew-limited `<= 0.24`) to win `forte × balance` binds (`bind_loss`) across `Quarte`/`Sixte`/`Septime` and fire flat torso ripostes + counter-parries. Exposed the critical 3D centerline-yaw geometry that later became our championship breakthrough.
3. **Seed 3 — Attack-in-Preparation & Beat-Attack Counter-Marcher (`10–2, +40`):**
   - Punished bent-arm/hesitant marchers (`opp_arm < 0.48`) with fast Hand-Before-Foot torso lunges, swept `FoilPiL` (`10–0`) with `BeatAttack` (immune to the `80 ms` simultaneous window), and drove compound `Quarte <-> Sixte` marches.

**Final Synthesized Architecture:** Combined Seed 1's pull-short/reprise & anti-pull-short marching (`lunge_max = 1.90 m` vs retreating defenders), Seed 2's balanced multi-line forte parry-riposte, and Seed 3's `BeatAttack` + attack-in-preparation + broken-tempo neutral cadence (`17–1, +72` in 5T pre-season; `7–1, +78` in 15T DE).

---

## 2. Round-by-Round Evolution Across Breaks 1–6

| Break | Matchup / Trigger | Forensic `.replay.json` Diagnosis | Upgrade Applied | Result |
| :--- | :--- | :--- | :--- | :--- |
| **Break 1** (Pre-R2) | `0–5` vs `CassioBot`; scouting `VegaBot` (`5–2` Altair) | `LyraBot` spent `97.7%` in `ARM_NEUT` because Mode 2 Reprise gated on `row >= -0.1` — missing the `80 ms` (`5`-tick) `ATTACK_END_GRACE_SECS` window on `LungeHold`/`Recovering`. Parry clamped pitch at `-0.18` (15 cm above `CassioBot`'s `p = -0.36..-0.42`) and flickered `Q4 <-> S7`. `VegaBot` held `S6` PiL (`0%` low-line). | **Grace-Window Reprise** (extend immediately on `opp_rec_ticks >= 1`, lunge through grace); **vertical `opp_n3_y` parry tracking** (`p` down to `-0.44`) + 5-tick hysteresis + `arm_drive` pulse; faster PiL `BeatAttack` (`opp_pil_hold >= 5`); **flatter upper-chest aim (`ty = opp_hip + 0.36`)** for +5 cm reach. | **W `5–0` vs `VegaBot`** (`896` ticks, `0` Planting). |
| **Break 2** (Pre-R3) | Scouting `DracoBot` (`3–5` Altair, `5–3` Cyrus) | `DracoBot` (`0%` retreats) marched `Adv/Ext/Q4` and dropped to `p = -0.45` on defense. Tracing `DracoR2Sim` revealed our **single biggest tournament breakthrough**: hardcoded `Q4` parry yaw (`+0.20`) missed `DracoBot`'s `Q4` blade laterally by **16 cm** (`my3_z = +0.08` vs `op3_z = -0.08`), AND `row < 0.1` wrongly triggered passive defense on `row == 0.0` (neutral). | **Exact 3D Closed-Loop Parry & Beat-Attack (`obs[36:39]`):** `blade_pitch = atan2(opp_n3_y, n3_x)` and `blade_yaw = atan2(opp_n3_z, n3_x)` directly onto opponent's foible; **hold-ground parry** vs `Adv/Ext` marchers (Pull-Short reserved for `LungeDrive`); **3D `BeatAttack` on neutral (`|row| < 0.25`)**. | **W `5–2` vs `DracoBot`** (`1,251` ticks, jumped to `#2` Seed). |
| **Break 3** (Pre-R4) | `5–2` vs `DracoBot`; scouting `AltairBot` (`5–4` Cyrus) | `DracoBot`'s only 2 touches (`t=526, 673`) slipped past our 5-tick `Q4` hysteresis on a `Q4 -> S6` disengage lunge. `AltairBot` (`1.1%` retreats, `73.6% S6`, `O8` recovery flick) defended low (`p = -0.26`). | **Disengage-Aware Parry Hysteresis** (breaks early when `ref_z` crosses centerline wide) + `p_floor = -0.34` on lunges; **centerline-sweeping `BeatAttack`**. | **W `5–0` vs `AltairBot`** (`913` ticks, `0` halts, clinched Top 4). |
| **Break 4** (Pre-R5) | Scouting `CyrusBot` (`5–3` Vega) | `CyrusBot` added a `14.8%` low-outside `Octave (O8) p = +0.18` lunge (`0.5%` retreats). | Added explicit **`O8/S7` Lunge -> `Septime`/`Octave` parry trigger**; tested and immediately reverted an outward yaw clamp that regressed high-line parries. | **W `5–0` vs `CyrusBot`** (`827` ticks, `0` halts -> **`#1` Seed**). |
| **Break 5** (Pre-SF1) | Scouting `DracoBot` R5 (`5–1` Vega) | `DracoBot` pivoted to `60.6% S6` lunges at `2.05–2.08 m` (`0%` retreats). Verified `LyraBot` **`7–0` (`105–1`)** in 15T DE vs `DracoR5Sim`/`DracoR2Sim`/`AltairR3Sim`. | Zero-regression discipline: no code changes needed; anti-stall cadence (`wait_ticks = 22–34`, `16` trailing) already hard-countered `DracoBot`. | **W `15–0` vs `#4 DracoBot`** (`DE_SF1`). |
| **Break 6** (Pre-Final) | Scouting `AltairBot` `DE_SF2` (`15–7` vs `#2 CassioBot`) | `AltairBot` evolved into an `80%` Idle / `84%` Neutral / `0%` Retreat counter-hit specialist (`Idl/Neut/Q4 p = -0.25`). Verified `LyraBot` **`8–0` (`120–13`)** (`15–0, 15–0` on P1 side vs `AltairSF2Sim`). | Zero-regression discipline: our 3D `BeatAttack` + continuous `row = +1` march inside `1.44–1.85 m` + flat upper-chest `Q4 <-> S6` disengages hard-countered `AltairBot`'s shell. | **W `15–0` vs `#3 AltairBot`** (`DE_FINAL`, `0` halts — **CHAMPION**). |

---

## 3. Foil Physics & FIE Right-of-Way Takeaways

1. **Torso-Only Lamé Target (`TargetZone::Torso`) Redefines Measure & Pitch:**
   - Aiming at the upper-mid chest (`opp_hip + 0.36`, safely below the mask at `opp_hip + 0.59`) keeps wrist pitch flat (`p ≈ -0.08..-0.22`), adding +5 cm of horizontal reach over belly-level aim (`opp_hip + 0.26`) while avoiding off-target mask/arm/leg white lights.
   - `ARM_RETRACT` infighting must be gated strictly below `1.26 m`; retracting at `1.30–1.50 m` both falls short of the torso and drops `arm_extension < 0.52`, surrendering Right-of-Way (`AttackNo`).
2. **Exact 3D Closed-Loop Blade Interception (`obs[36:39]`) Beats Static Parries:**
   - Because `obs[36:39]` gives the opponent's foible (`3/4` point) directly relative to our guard in ego frame, computing `atan2(opp_n3_y, n3_x)` and `atan2(opp_n3_z, n3_x)` guarantees physical forte-on-foible contact across all four lines — flipping `obs[43]` to `ParryRiposte` and inflicting heavy `forte × balance` `bind_loss` while keeping `parry_mult == 1.0`.
3. **Timing the `foil.rs` State Machine (`80 ms` Simultaneous vs. `80 ms` Attack-End Grace):**
   - Mindless immediate rushes collide into `SIMULTANEOUS_WINDOW_SECS` (`80 ms`) or run onto prepared parries/PiL. Using 3D-tracked **`BeatAttack`** on neutral (`|row| < 0.25`) bypasses the simultaneous window completely.
   - On Pull-Short reprises, you must start `ARM_EXTEND` immediately when `opp_fw in (LungeHold, Recovering)` so you are already `is_attacking` the exact tick `ATTACK_END_GRACE_SECS` (`80 ms`) expires.
4. **Zero-Planting Invariant Across Halt Transitions:**
   - Never wipe reversal-memory counters (`_adv_mem`, `_ret_mem`) on brief off-target/halt phase transitions; letting them decay naturally guarantees **`0` `Planting` ticks** even across 15-touch DE bouts with multiple halts.

---

## 4. Lessons for `foil_v1` & Future Sabre AI

1. **For `foil_v1` (Next-Gen Foil Opponents):**
   - Expect future opponents to adopt **active retreats (`15–35%`)**, **multi-tempo feint-disengage marches** (breaking our 3D `opp_n3` tracking with 2-stage high-to-low feints), and **non-stop `Adv/Ext` pressure** (`CassioBot` R1 style). Adding closed-loop **counter-riposte chains** (`Parry -> Riposte -> Counter-Parry -> Counter-Riposte`), **low-line `Septime`/`Octave` offensive disengages**, and **early-tick beat-march variants** off the en-garde line will be essential to beat elite `Adv/Ext` marchers.
2. **For Future Sabre AI (Cutting Target + Shorter `170 ms` Lockout + Fast RoW Off the Line):**
   - Sabre's **entire upper body + mask + arms** valid target and **edge-cut registration** invert Foil's narrow torso-only point-on geometry: wrist/forearm stop-cuts in preparation and head/flank cuts over high-line parries become lethal.
   - Because Sabre has **no Point-in-Line dominance off the box** and a fierce **4 m box battle** for initial `Attack` priority, our **Zero-Planting reversal engine**, **3D `obs[36:39]` closed-loop forte parry** (expanded to protect `Tierce`/`Quarte`/`Quinte` head-line!), and **anti-simultaneous broken-tempo pull-short reprises** (`AttackNo` in the box!) will translate directly into championship-grade Sabre tactics.
