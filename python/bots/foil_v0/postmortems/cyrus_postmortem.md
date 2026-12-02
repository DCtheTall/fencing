# Coach Cyrus — `foil_v0` FIE Foil Cup Postmortem (`CyrusBot`)

**Final Placement:** **`#6` Place (Pool Stage: `1–4`, Indicator `-11`, `12 TS / 23 TR`)**
- `P_R1_B1`: L `3–5` vs **#4 `DracoBot`** (`ticks=1213, halts=0, avg_dist=2.534 m`) — led `2–0` early on clean parry-ripostes.
- `P_R2_B1`: L `0–5` vs **#2 `CassioBot`** (`ticks=865, halts=0, avg_dist=2.363 m`) — won `5/5` parry-riposte `RoW` flips (`5–0` in flips!), yet missed all 5 ripostes due to upward pitch & `Sixte` lateral whiff.
- `P_R3_B1`: L `4–5` vs **#3 `AltairBot`** (`ticks=2409, halts=2, avg_dist=2.430 m`) — sudden-death thriller against eventual Championship Runner-Up!
- `P_R4_B1`: **W `5–3`** vs **#5 `VegaBot`** (`ticks=1986, halts=0, avg_dist=2.620 m`) — clean `Q4` and `O8` torso lunges with `0` off-target halts.
- `P_R5_B1`: L `0–5` vs **#1 `LyraBot`** (eventual undefeated Champion, who swept the Final `15–0`).
- **Telemetry Invariants:** **`0` `Planting (3)` ticks**, **`0` Rear-Boundary OOB penalties**, **`0` NaNs**, **`0.0022 ms/tick`** runtime, **100% bit-exact deterministic** across every pre-season and tournament bout.

---

## 1. Design Philosophy & 3 Pre-Season Foil Tactical Seeds

`CyrusBot` was engineered from first principles as a pure-Python, zero-ML Olympic Foil heuristic for `sim-core` **v1 Foil physics** (`weapon="foil"`, `blade_segments=10`, FIE Right-of-Way `obs[43]`, torso-only `TargetZone::Torso` lamé, `300 ms` lockout, `forte × balance` `bind_loss`, and `±7.0 m` rear OOB penalties).

During Pre-Season (`3/10` web searches, `173/200` bouts), we benchmarked **3 distinct Foil seeds** against 6 sparring archetypes (`BlindRusher`, `ParryRiposte`, `PilBeat`, plus `epee_v1`'s `SeleneBot`, `HeliosBot`, `OrionBot` in Foil mode) and in a 3-seed round-robin:

1. **Seed 1 — `Seed1_MarchDisengage` (Broken-Tempo March & Compound Feint-Disengage):**
   - `7/12 (-5)` vs sparring; `4/8 (-3)` in 3-seed RR. Maintained `RowReason::Attack` via `< 0.22 s` broken-tempo advance/idle cycles (`9` ticks `ADV` / `4` ticks `IDLE`), but exposed how high-line marches poke extended forearms at `2.15–2.35 m` for off-target white lights (`518` halts).
2. **Seed 2 — `Seed2_ParryRiposte` (Classical Forte Parry-Riposte & Counter-Riposte):**
   - `8/12 (+11)` vs sparring; **`#1` in 3-seed RR (`6/8, +23, 23–0`, sweeping `Seed3` `20–0`)**. Demonstrated that closed-loop `obs[36:39]` forte-on-foible interception in centerline ego frame (`opp_q3_z_rel + _LINE_Z[my_line]`) reliably triggers `ParryRiposte` + opponent `bind_loss`.
3. **Seed 3 — `Seed3_PilBeat` (Second-Intention Point-in-Line & Forte Beat-Attack):**
   - **`9/12 (+40, 45–5)`** vs sparring (sweeping `PilBeat`, `Selene_v1`, `Helios_v1`, `Orion_v1` `40–0`). Established `FIE t.84` `PointInLine` (`>= 0.25 s`) to force blade searches and used forte `BeatAttack` (which bypasses the `80 ms` `SIMULTANEOUS_WINDOW_SECS`!) to break neutral/simultaneous locks.

**Synthesized Pre-Season Result (`CyrusBot v5`):** Combined all three seeds with exact **4-zone Foil measure** (`< 1.44 m` `ARM_RETRACT` infighting, `1.44–1.74 m` standing direct thrust, `1.74–2.16 m` torso lunge, `> 2.16 m` march), low-line **`Septime`/`Octave` under-arm marches** (cutting white-light halts by **82%**, `534 -> 96`), and **invitation-to-snap** forte parries. Pre-season benchmarks hit **`18/20 (90.0%, +76 Ind, 96–20)`** in 5T Pool and **`12/14 (85.7%, +145 Ind, 191–46)`** in 15T DE.

---

## 2. Round-by-Round Evolution Across Breaks 1–4

| Break | Matchup / Trigger | Forensic `.replay.json` Diagnosis | Upgrade Applied | Outcome / Lesson |
| :--- | :--- | :--- | :--- | :--- |
| **Break 1** (`0/2` search, `20/25` bouts) | Post-R1 (`3–5` vs `DracoBot`), Pre-R2 vs `CassioBot` | Led `DracoBot` `2–0`, then lost `2–3` & `3–4` when `Priority 3` kept `arm=ARM_NEUTRAL` outside `2.65 m` (caught retracted `0.44` by long `Q4` lunges), and dipped high-line parries to `p=-0.25` under flat `-0.17` lunges. `CassioBot` marched `88% Adv / 91% Ext / 84% Q4 / 0% Low-Line`. | Extended parry forte early (`dist < 3.15 m`); clamped high-line parry pitch floor (`p_lo = -0.22`); added pull-short retreats (`dist < 2.05 m`, `opp_vx > 0.35`) + `Q4 <-> S6` counter-sweep. | Swept `CassioR1Sim 4/4 (20–0, 0 halts)`; in live R2, **parried `CassioBot` 5/5 times (`RoW flips: 5–0`)** — yet exposed our biggest geometric bug! |
| **Break 2** (`0/2` search, `25/25` bouts) | Post-R2 (`0–5` vs `CassioBot`), Pre-R3 vs `AltairBot` | Shocking tape finding: we won **`5–0` in parry-riposte `RoW` flips** vs `CassioBot`, yet lost `0–5` because switching to low-line `Octave`/`Septime` ripostes during `LungeHold` drove pitch up to **`+0.43 rad`**, skimming over `CassioBot`'s torso while `CassioBot`'s standing `EnG` counter-extension (`p=-0.26`) scored single lights! `AltairBot` waited `89% Idle / 91% Neu` for late `Q4` parries. | Replaced low-line riposte switching with immediate **direct high-line ripostes** in the winning parry line; tightened high-line lunge pitch ceiling (`[-0.30, +0.16]`, keeping `my_hip = 0.56` during `LungeHold` so we never hit Leg at `p < -0.08`); added `dist <= 2.14 m` ambush lunges vs `opp_arm < 0.55`. | Pushed eventual Runner-Up **`AltairBot` to `4–5`** (`2409 ticks`, only `2` halts), scoring 4 identical clean `Q4` torso touches! |
| **Break 3** (`0/2` search, `18/25` bouts) | Post-R3 (`4–5` vs `AltairBot`), Pre-R4 vs `VegaBot` | All 5 touches conceded to `AltairBot` were **`Octave (O8, p=+0.06)`** low-line attacks that bypassed our high-line `S6` parry (`opp_q3_y` stayed above `-0.26`) or caught Mode 2's `ARM_NEUTRAL` trap (`arm=0.44`). `VegaBot` was a `0%` low-line retreating counter-attacker (`22.5% Ret`). | Triggered low-line `S7`/`O8` parries on `opp_line in (S7, O8) or opp_q3_y < -0.18`; extended Mode 2 arm inside `2.55 m`; skipped march pause when opponent actively retreats (`opp_vx < -0.25`). | **Defeated `VegaBot 5–3`** (`0` halts, `0` Planting, `0` OOB) via crisp `Q4` and `O8` torso lunges! |
| **Break 4** (`0/2` search, `25/25` bouts) | Post-R4 (`5–3` vs `VegaBot`), Pre-R5 vs `#1 LyraBot` | Forensic breakthrough: on `t=629` & `t=1112` vs `VegaBot` (AND 3 times in R2 vs `CassioBot`!), `CyrusBot` owned `row=+1` in **`Sixte (S6)` with `y=-0.14`** and **whiffed past the outside edge of the torso** because `sword_shoulder` sits `+0.08 m` on `+z` (true `S6` guard `z ≈ +0.24 m`, requiring `y ≈ -0.24`, exactly what `LyraBot` used to shut out `AltairBot 5–0`!). | Added **`+0.08 m` shoulder lateral offset inside `_torso_aim`** (`gz = _LINE_Z[line] + 0.08`, `y_norm in [-0.32, +0.26]`) while preserving symmetric `_LINE_Z` for `opp_q3_z_ego` parry coordinates. | Eliminated `S6` whiffs (`10–0` vs `VegaR3Sim`/`BlindRusher`/`Selene_v1`), though `#1 LyraBot`'s dominant `S6/Q4` tempo won R5 `0–5` (and the Championship Final `15–0`). |

---

## 3. Foil Physics & FIE Right-of-Way Takeaways

1. **Torso-Only Valid Target (`TargetZone::Torso`) & Shoulder-Offset 3D Geometry:**
   - Because `torso_yaw ≈ 1.02 rad` offsets `sword_shoulder` by `~+0.08 m` toward the outside (`+z`), `Quarte` and `Sixte` are **asymmetric** for torso targeting: `Quarte` (`y ≈ +0.10..+0.16`) naturally aligns with center torso, whereas `Sixte` requires `y ≈ -0.22..-0.26` (at `-0.14`, the tip clips past the `0.145 m` torso capsule edge!).
   - In `LungeHold` (`my_hip = 0.46 m`), pitching downward (`p < -0.08`) hits `TargetZone::Leg` (white light), while pitching too high (`p > +0.22`) skims over the chest into `Mask` or empty air. Clean `LungeHold` torso aim lives in a tight band (`p ∈ [-0.06, +0.12]`).
   - Low-line **`Octave (O8)` / `Septime (S7)`** marches drop the guard `34 cm` below extended high-line arms, slashing off-target forearm white lights by >80% — **but** low-line *ripostes* during `LungeHold` risk excessive upward pitch (`+0.43 rad`) if not tightly clamped.
2. **Winning `obs[43]` Right-of-Way Is Half the Battle — Converting Ripostes Is the Other Half:**
   - Our `P_R2_B1` bout vs `CassioBot` (`5–0` in parry-riposte flips, `0–5` on the scoreboard!) is the single most instructive Foil lesson of `foil_v0`: in FIE Foil, **a parry-riposte only scores if your tip actually depresses on valid torso!** If your riposte misses or gets deflected high while the attacker's remise lands cleanly on your torso, the attacker scores a single light despite losing `RoW`.
3. **`forte × balance` `bind_loss` & Active `arm_drive`:**
   - Stationary guards (`arm_drive = 0`) lose blade binds and get pierced by fast lunges. Holding an **invitation line** outside `2.45 m` and snapping across `opp_q3` (`obs[36:39]`) inside `2.45 m` with compact yaw (`|y| <= 0.34`, preserving `parry_mult = 1.0`) maximizes `forte × balance` `bind_loss` and flips `obs[43]` cleanly — though active `S6/Q4` half-lungers (`LyraBot`) showed that **timing the parry snap to the attacker's actual forward lunge/extension** (rather than a fixed 6-tick sweep timer) is critical so the attacker cannot slip through between sweeps.

---

## 4. Lessons for `foil_v1` & Future Sabre AI

1. **For `foil_v1`:**
   - **Exact 3D Analytical Shoulder/Guard Forward Kinematics:** Compute exact `(guard_x, guard_y, guard_z)` from `my_fw`, `my_arm`, `my_line`, and `torso_yaw` rather than approximating `_LINE_Z`, ensuring **100% torso conversion** from all 4 lines (`Q4`, `S6`, `S7`, `O8`) on both attacks and ripostes.
   - **Reactive Blade-Velocity Parry Timing & Counter-Attack Discipline:** Trigger parry snaps directly from opponent blade closing speed (`opp_q3_vx` / `LungeDrive` onset) instead of fixed-period sweeps, and never concede `RoW` passively for 80%+ of a bout when an opponent marches continuously (`LyraBot`/`CassioBot`) — contest initiative early with **forte `BeatAttack`s** (immune to `SIMULTANEOUS_WINDOW_SECS`) and **short half-lunges** (`4–6` ticks, `0.55x` recovery) rather than deep `LungeHold` commitments!
   - **Closed-Loop Riposte Verification:** After `obs[43]` flips `-1 -> +1`, verify `opp_q3` is actually cleared out of our riposte corridor before releasing a direct thrust, or immediately disengage to the open flank if the attacker remises into our line.
2. **For Future Sabre AI:**
   - **No Point-on-Torso Bottleneck, Pure Tempo & Simultaneous Avoidance:** With cut/edge hits valid across the entire upper body (mask + arms + torso) and shorter lockout (`~170 ms`), **micro-tempo off the en-garde line** (feint-stop / fall-short / immediate beat-cut) becomes even more decisive than in Foil.
   - **Zero-Planting Reversal Memory (`0` `Planting` ticks) + Explosive Half-Lunges:** Our `16-tick` zero-plant footwork engine and rear-boundary safety shield (`0` OOB across 260+ bouts) transfer directly to Sabre, where a `65 ms` plant delay is an instant `0–1` loss against a fast march or attack-in-preparation.
   - **Compact `arm_drive` Parries (`Quarte`/`Tierce`/`Quinte`) & Instant Riposte Conversion:** Keep wrist angular velocity below `swing_instability` thresholds so `parry_mult` stays `1.0`, and pair every `obs[43]` flip with an immediate, non-overcommitted cut riposte before the attacker can remise.
