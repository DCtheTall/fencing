# Coach Taro — `foil_v1` FIE Foil Cup Postmortem (`TaroBot`, #3 Seed / DE Semifinalist)

**Final Placement:** **3rd-T (15-Touch DE Semifinalist) — `#3` Pool Seed (`1–2`, `0` Ind)**
- **Pool Stage (5-Touch, `weapon="foil"`, `blade_segments=10`):**
  - `P_R1_B2` (replayed with `1.0s` En-Garde halt rule): L `1–5` vs `IrisBot` (`2,164` ticks, `7` halts — ran pre-Break-1 build)
  - `P_R2_B2`: **W `5–0`** vs `KaelBot` (`660` ticks, `0` halts, `avg_dist=2.531m`)
  - `P_R3_B1`: L `4–5` vs `SoraBot` (`1,793` ticks, `1` halt, `avg_dist=2.440m`, `0` `Planting` ticks)
- **15-Touch Direct Elimination (`DE_SF2`):**
  - `DE_SF2`: L `1–15` vs `#2 SoraBot` (`2,761` ticks, `0` halts, `0` `Planting` ticks, `hash=0ada036a2a32766e`)
- **Telemetry Invariants:** **`0` `Planting (3)` ticks**, **`0` Rear-Boundary OOB losses**, **`0` NaNs**, **`0.0030–0.0038 ms/tick`** pure-Python `act()` runtime, **100% bit-exact deterministic**.

---

## 1. Three Pre-Season Foil Tactical Seeds & Evolution (Pre-Season + Breaks 1–3)

During Pre-Season (`3/10` web searches, `173/200` bout simulations), we benchmarked three distinct pure-heuristic seeds against `foil_v0` opponents (`LyraBot`, `AltairBot`, `CassioBot`, `DracoBot`, `VegaBot`, `CyrusBot`) under the Phase 7.0.1 engine:

1. **Seed 1 (`Seed1_PhaseSM` — `9W-0L-1D, +35 Ind, 45–10`):**
   - Explicit `obs[48]` (`RowReason`) state machine tailoring actions to `PointInLine (0.2)`, `Attack (0.4)`, `BeatAttack (0.6)`, `ParryRiposte (0.8)`, and `AttackNo (1.0)`, paired with `obs[49:51]` (`bind_loss`) escape retreats, 3D `obs[36:39]` forte-on-foible parry sweeps, and a 16-tick zero-`Planting` reversal memory.
2. **Seed 2 (`Seed2_CloseFlick` — `7W-3L-0D, +20 Ind, 36–16`):**
   - Close-quarters angulated torso & downward flick specialist (`1.38–1.82 m` `Sixte` high-outside-to-inward wrist whip exploiting `blade.rs`'s anisotropic V-channel downward compliance, plus `< 1.32 m` `ARM_RET` torso punches with `obs[44]` corps-à-corps escapes). Weak against static `ARM_NEUT` parry walls (`0–5, 2–5` vs `AltairBot`) if entered slowly.
3. **Seed 3 (`Seed3_FalseLineTrap` — `4W-4L-2D, +2 Ind, 24–22`):**
   - False-Line Invitation Trap & Counter-Time exploiting Phase 7.0.1's `>= 2.80 m` / `0.150 s` `PointInLine` rule, baiting opponent beats into `ParryRiposte` (`5–0` vs `CassioBot` P2 and `AltairBot` P2, but stalled vs continuous `Adv/Ext` marchers like `DracoBot`).

**Synthesized `TaroBot` Pre-Season Validation:** Combined Seed 1's `obs[48]` state machine + 3D `obs[36:39]` parry-riposte, Seed 2's `< 1.78 m` angulated flick / `< 1.34 m` `ARM_RET` infighting, and Seed 3's selective out-of-measure False-Line trap, plus dynamic hip-drop interpolation (`_lunge_ticks`, `_opp_lunge_ticks`) and right-handed `sword_shoulder` (`z = +0.105 m`) offsets. Finished pre-season **`12W-0L-0D (+57, 60–3)`** in 5T and **`12W-0L-0D (+170, 180–10)`** in 15T DE vs all 6 `foil_v0` bots (`0` `Planting`, `0` corps-à-corps, `0` OOB).

### Round-by-Round Adjustment Breaks

| Break | Scouting Trigger | Root-Cause Tape Diagnosis (`.replay.json`) | Upgrade Applied | Verification / Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Break 1** (`0/2` searches, `24/25` sims) | `R1_B2` (`IrisBot`, `10,942t` stall) & `R1_B1` (`Sora 2–5 Kael`) | `b_line` picked `Sixte (+0.265 m)` vs `Iris`'s `Sixte (-0.12..-0.26 m)` PiL, leaving yaw-clamped (`0.46`) tip `14 cm` short at `2.28 m`; `KaelBot` marched tick-0/1 in `Q4 -> S6 (82.6%)` scoring `BeatAttack` (`rsn=3`). | Matched same lateral guard (`Q4` for `opp_z < 0.08`) with `0.72` yaw + `1.88 m` beat creep; added active 3D sweep in `BeatAttack` defense + 1-tick parry latch. | **`P_R2_B2`: W `5–0` vs `KaelBot`** (`660` ticks, `0` halts). |
| **Break 2** (`0/2` searches, `25/25` sims) | `R2_B1` (`Sora 5–4 Iris`) & `R1_B2` replay (`Iris 5–1 Taro`) | `_opp_foible_torso` fell back to `opp 2/4` whenever `op3_x < 0.12 m` and `z_lead = ±0.07` oscillated parry yaw off target; `SoraBot` (`80% Idle, 91% Q4`) parried `-0.52` low and beat-lunged `S6 -> Q4` at `1.92 m`. | Raised `op3` fallback threshold to `-0.12 m`, removed `±0.07` parry oscillation, added `2.04 m` `BeatAttack` pull-short + `y_bias=+0.06` vs low `Q4` shells. | `SoraSim` P2 `5–0` (`736t`); `P_R3_B1`: narrow L `4–5` vs `SoraBot`. |
| **Break 3** (`0/2` searches, `17/25` sims) | `R3_B1` (`Sora 5–4 Taro`, `1,793t`) & `R3_B2` (`Kael 4–5 Iris`) | At `t=1790` (`4–4`), `TaroBot` lunged on `opp_rec_ticks == 1` during the `80 ms` (`5`-tick) `ATTACK_END_GRACE_SECS` while `SoraBot` still held `row = -1`; `±0.16` step beat missed `Sora`'s `-0.28` `Quarte` PiL (`t=1087`); `-0.28` parry floor sat above `Sora`'s `-0.34` `Sixte` beat (`t=1480`). | Gated reprise lunges on `row > -0.25` (holding ticks `1–2`, pre-extending ticks `3–5`); lowered parry floor to `-0.38 rad`; smoothed PiL beat into a 12-tick triangle sweep (`>= 1.98 m`). | `14W-0L-0D` (`210–2`) in 15T DE sparring (`SoraSim`/`SoraPiLSim`/`IrisSim`/`KaelSim`/`Lyra`/`Cassio` `15–0`). |

---

## 2. What Worked & What Broke Under Phase 7.0.1 Rules (`DE_SF2` & Pool Play)

### What Worked
1. **`OBS_DIM = 51` (`obs[48..50]`) + `BeatAttack` Dominance:** Against `KaelBot` (`5–0` in `660` ticks) and in `P_R3_B1` (`4` `BeatAttack` touches against `SoraBot` with `opp_bind_loss = 0.85`), using `obs[48]` to confirm `BeatAttack` priority before committing enabled decisive finishes while `obs[49]` (`my_bind_loss > 0.12`) triggered timely retreats/disengages.
2. **Walking-March Parryability (`rules/foil.rs`):** Standing firm (`_FW_IDLE`, `parry_mult = 1.0`) with `obs[36:39]` 3D forte-on-foible tracking reliably stole `ParryRiposte` against `KaelBot` and `foil_v0` Champion `LyraBot` (`15–0 / 15–0` in validation).
3. **Zero-Planting & Torso Precision:** `0` `Planting` ticks and `0` OOB losses across every Pool and DE bout, and `0` off-target halts in `P_R2_B2` (`660t`) and `DE_SF2` (`2,761t`).

### What Broke in `DE_SF2` (`SoraBot 15–1 TaroBot`, `2,761` ticks, `0` halts)
Reconstructing `DE_SF2` (`P1=SoraBot, P2=TaroBot`) revealed an identical 14-touch failure loop (`t=268, 446, 624, ..., 2582`, exact `178`-tick period) after `TaroBot` took an early `1–0` lead (`t=96`):
1. **Conceded-Touch Blindness (No Rotation on Conceded Touches, Only on Halts):**
   - `TaroBot` rotated `_finish_line` and `open_wait` on `_consec_halts`, **not on conceded touches (`opp_score` increments)**. Because `DE_SF2` had **`0` halts**, `_consec_halts` remained `0` for all 15 phrases!
2. **Right-Handed Shoulder-Offset Over-Steer (`y2 = +0.26 rad`) on `Quarte` Ripostes (`t=406..429`):**
   - On every phrase, `TaroBot` won `ParryRiposte` (`row2=+1, rsn=4`) at `d = 2.16 m` (`t=406`) and launched a `Quarte (0)` riposte lunge.
   - Because `SoraBot` (`P1`) adapted in `DE_SF2` (`86.1% Ext`, `59.5% Q4 / 40.5% S6`, `sora=[0, 0, 0, -0.56, -0.24]`), `SoraBot`'s low-inside guard deflected/avoided `TaroBot`'s `Quarte` lunge (`p2` drifted to `+0.26 rad` right at `d = 1.64 m`), stalling `TaroBot` in `LungeHold (5)` for `6` ticks (`t=423..427`) until `ATTACK_END_GRACE_SECS` (`80 ms`) expired (`t=428, rsn=5 AttackNo`) and `SoraBot` hit `TaroBot`'s `Recovering (6)` torso cleanly (`t=429`)!
   - Meanwhile, our Break 3 `BeatAttack` adjustments made `TaroBot` overly passive (`81.8% Idle, 85.0% ARM_NEUT, 98.3% Quarte` in `DE_SF2` vs `67.4% Idle, 79.7% ARM_NEUT, 85.7% Quarte` in `R3_B1`), giving `SoraBot` free entry to `2.16 m` every exchange.

---

## 3. Concrete Lessons for `foil_v2` & Phase 7.1 Sabre AI

1. **Adapt on Conceded Touches (`_consec_losses`), Not Just Off-Target Halts (`_consec_halts`):**
   - In `DE_SF2`, `0` halts meant `_consec_halts == 0` while losing 14 consecutive identical exchanges. Any bot must track `_consec_losses` (and missed-lunge recoveries in `LungeHold`) and immediately rotate attack/riposte lines (`Quarte -> Sixte -> Septime`), measure (`2.16 m` lunge vs `1.85 m` step-lunge), and opening cadence.
2. **Never Hold Static `LungeHold` (`6` ticks) at `1.64 m` After a Missed Riposte:**
   - If a riposte lunge reaches `LungeHold (5)` without triggering `Lockout` (`phase == 1`), start immediate recovery (`_FW_REC` on tick 1 of `LungeHold`) or execute an `ARM_RET` infighting remise (`< 1.45 m`) with active `3D` parry rather than sitting `6` ticks in `LungeHold` until `AttackNo` expires.
3. **Closed-Loop Riposte Line Selection & Shoulder-Offset Discipline:**
   - When `SoraBot` defended `Quarte` with `p=-0.56, y=-0.24`, `TaroBot`'s `Quarte` riposte pushed `y2 = +0.26 rad` wide of torso. Riposting in **`Sixte (1)`** (`z = +0.265 m`) or checking `abs(opp_34_z)` before locking `_finish_line` prevents blade-deflection misses.
4. **Translating to Phase 7.1 Sabre AI (`170 ms` lockout, cutting edge, whole upper body + mask + arms valid):**
   - **No off-target white lights + valid arms/mask:** Foil's `y_bias` / `opp_hip + 0.22 m` arm-avoidance constraint flips into **aggressive forearm/mask stop-cuts** against extended preparations, while `TaroBot`'s **zero-Planting reversal engine** and **5-tick `ATTACK_END_GRACE_SECS` discipline** become even deadlier in Sabre's `170 ms` lockout.
   - **4-Meter Box Initiative + Conceded-Touch Adaptation:** Because Sabre has no out-of-measure `PointInLine` dominance, winning the initial box (`Attack` vs `BeatAttack` vs pull-short `AttackNo`) and rotating box tempos immediately on `_consec_losses >= 1` (plus adding **Quinte (head)** parry coverage above `Quarte`/`Sixte`) will be essential to avoid `14`-touch streaks in 15-touch Sabre DE.
