# Coach Valk — `sabre_v0` FIE Sabre Cup Postmortem (`ValkBot`, #5 Seed)

**Final Placement:** **5th Place (`sabre_v0` Pool Stage — `1–4` V/M `0.20`, `-11` Ind, `12 TS / 23 TR`)**  
**Ruleset & Engine:** Phase 7.1.2 FIE Sabre (`weapon="sabre"`, `blade_segments=10`, `OBS_DIM=51`, `170 ms` lockout, above-waist `Mask | Torso | Arm` cut+thrust target, `Quinte (4)` 5-line overhead parry, directional knuckle-bow finger guard, `120 ms` S2000 anti-whip-over, banned `Fleche`).  
- **Pool Results (5-Touch):**
  - `P_R1_B2`: L `2–5` vs `MakoBot` (`875` ticks, `0` halts, `avg_dist=2.32 m`)
  - `P_R2_B3`: **W `5–3`** vs `ZephBot` (`1,070` ticks, `0` halts, `avg_dist=2.35 m`)
  - `P_R3_B3`: L `1–5` vs `NeraBot` (`705` ticks, `0` halts, `avg_dist=2.36 m`)
  - `P_R4_B2`: L `2–5` vs `KoraBot` (`962` ticks, `1` halt, `avg_dist=2.43 m`)
  - `P_R5_B1`: L `2–5` vs `RazeBot` (`920` ticks, `0` halts, `avg_dist=2.45 m`)
- **Runtime & Stability Invariants:** Pure-Python deterministic heuristic (`math`, `numpy`, `bots.base`), `0` NaNs, `0` `Fleche` calls, `0` `Planting` ticks across all 5 tournament bouts (`16`-tick reversal memory + `-5.85 m` rear OOB shield), `0` OOB losses, `~0.0048–0.0054 ms/tick` `act()` runtime.

---

## 1. Architecture & 3 Pre-Season Sabre Tactical Seeds

During pre-season (`2/10` web searches, `200/200` simulation bouts), we built and benchmarked three distinct pure-heuristic Sabre seeds before synthesizing `ValkBot`:

1. **Seed 1 — 3-Line Sabre Parry Fortress (`Quarte 4` / `Sixte 6` / `Quinte 5` + Finger Guard + S2000 Riposte):**
   - *V1 -> V2 breakthrough:* In V1 (`0W–8L, 8–30`), neutral `ARM_NEUT` held the Sabre upright (`1.28 rad`, `~73°`), letting horizontal attacks pass underneath and causing riposte lunges to hang upward (`+0.97 rad`). Dropping `in_pitch` into `[-0.45, -0.29]` inside `Quarte`/`Sixte` (`sabre_upright` blend in `fencer.rs`) placed the forte squarely in the horizontal chest/arm parry plane (`cos(pitch) ~ 0.95–1.00`), while snapping `Quinte (4)` (`obs[8] = 4/3`) overhead against descending head cuts and driving immediate S2000 ripostes. `Seed1_ParryV2` swept `foil_v1` bots in Sabre **`8W–0L (40–5, +35)`**, though it fell `0–5, 0–5` to both `Seed2` and `Seed3`.
2. **Seed 2 — Sabre Long-March Compound Feint (`Head -> Flank/Arm/Mask` + `BeatAttack`):**
   - Staggered box openings (`0/3/6` ticks) to avoid `60 ms` simultaneous collisions, maintained `ARM_EXT` + broken-tempo forward momentum (`7/8 ADV`) inside the `160 ms` hesitation timeout (`SABRE_HESITATION_TIMEOUT_SECS`), used 3D `obs[36:39]` beat sweeps (`opp_bind_loss > 0.08`), and feinted high toward `Mask` (`2.06–2.34 m`) before cutting down into `Sixte` flank/arm (`v_normal >= 0.95 m/s`). Finished `5W–3L (+4)` vs `foil_v1` and swept `Seed1_ParryV2` **`5–0, 5–0`**.
3. **Seed 3 — Out-of-Measure Sabre `PointInLine` (`>= 2.80 m, 0.150 s`) & Dérobement:**
   - Extended horizontally (`ARM_EXT`, `±0.36 rad`) off the `4.00 m` starting line (snapping pitch down ticks 1–4), deceived approaching beats via `Quarte <-> Sixte` dérobements, and fell back to counter-time parries if beaten. `Seed3_PiLV2` swept both `Seed1_ParryV2` (`5–0, 5–0`) and `Seed2_MarchV2` (`5–0, 5–0`) in seed round-robins, while trailing dedicated `BeatAttack` bots (`1W–7L` vs `foil_v1`).

**Synthesized `ValkBot`:** Integrated `PARRY_WALL`, `BOX_MARCH`, and `PIL_TRAP` behind an online EMA opponent profiler (`opp_pil_ema`, `opp_beat_pil_ema`, `opp_parry_ema`, `opp_rush_ema`, `opp_q5_ema`, `opp_retreat_ema`), full-depth locked `LungeDrive` holding (`my_fw == 4 -> _FW_LUNGE`), and anti-feint `Quinte` distance/velocity gating (`dist <= 2.24 m`, `LungeDrive`, or `vy < -0.65`). Pre-season `ValkBotV05` went **`17W–7L (+38, 100–62)`** in 5T and **`15–8`** vs `Iris_v1`, **`15–1`** vs `Synth_Compound`, **`15–6`** vs `Synth_HeadRush`, **`15–12`** vs `Seed1_ParryV2` in 15T DE.

---

## 2. Round-by-Round Breakdown (R1–R5) & Adjustment Breaks (1–4)

| Round / Break | Matchup & Score | Root-Cause `.replay.json` Diagnosis | Adjustment Applied (Next Break) | What Worked / What Didn't |
| :--- | :--- | :--- | :--- | :--- |
| **Pool R1** (`P_R1_B2`) | L `2–5` vs **`MakoBot`** (`875t`, `0` halts) | Led `2–0`, then `MakoBot` (`BeatAttack + ParryRiposte` marcher) beat `PIL_TRAP` (`t=866`), beat `PARRY_WALL` at `2.43–2.56 m` (`t=299, 569`), and counter-parried a `-0.58 rad` stale-yaw riposte (`t=727..731`). | **Break 1** (`0/2` s, `25/25` b): Added `_pil_beat_losses >= 1` `PiL` lockout, clamped riposte yaw (`±0.36`), added `opp_q5_ema` + `opp_rush_ema < 0.18` pressure and `1.94 m` anti-retreat lunge for next opponent `ZephBot`. | Verified `ZephBotR1Sim[P2] 5–3`, `MakoBotR1Sim[P1] 5–1`; reverted an overly late `2.42 m` upright drop test (`0–5` vs `HeadRush`) back to `2.90 m`. |
| **Pool R2** (`P_R2_B3`) | **W `5–3`** vs **`ZephBot`** (`1,070t`, `0` halts) | Beat `ZephBot`'s `Quinte/Quarte` wall cleanly, **but** scouting `P_R2_B3` uncovered a silent bug: `_pack()` overwrote `prev_score_diff` during `TouchScored` (`phase == 2`), so `score_diff == prev_score_diff` at `ex_tick == 1` — disabling `_pil_beat_losses`, `_parry_loss_count`, and `_finish_pref`! | **Break 2** (`0/2` s, `25/25` b): Fixed `_phrase_start_score_diff` snapshot at `ex_tick == 1`; gated anti-passive `BOX_MARCH` on `opp_q5_ema > 0.25`; removed `_consec_losses` `Quarte` override in `_riposte_target` to target open `Sixte` vs `NeraBot`. | Verified `NeraBotR2Sim 5–1 / 5–0`, `MakoBotR1Sim 5–3`, `ZephBotR1Sim 5–1`. |
| **Pool R3** (`P_R3_B3`) | L `1–5` vs **`NeraBot`** (`705t`, `0` halts) | `ValkBot` actually **won `ParryRiposte` on 4 straight phrases** (`t=44, 313, 555, 678` at `d=2.32–2.37 m`)! However, Section 4 (`if my_bl > 0.13: _FW_RET`) lacked a `row <= 0.5` guard, so residual `bind_loss` forced `ValkBot` to **retreat off its own `ParryRiposte`**, handing `NeraBot` 4 touches. Pre-contact `_FW_ADV -> _FW_RET` also triggered `_rev_mem` blocking at `2.44 m`. | **Break 3** (`0/2` s, `25/25` b): Added `row <= 0.5` guard on Section 4 `my_bl > 0.13` and held `PARRY_WALL` firm (`_FW_IDLE <= 2.90 m`) so `ParryRiposte -> _FW_ADV/_FW_LUNGE` fires unblocked. | Verified 5/5 sweep: `KoraBotR3Sim 5–2 / 5–3`, `NeraBotR2Sim 5–1`, `Synth_HeadRush 5–1`, `ZephBotR1Sim 5–1`. |
| **Pool R4** (`P_R4_B2`) | L `2–5` vs **`KoraBot`** (`962t`, `1` halt) | On `t=48..55` (`1–0`) and `t=587..601` (`3–2`), `ValkBot` won `ParryRiposte` in **`Quinte (4)`** (`yaw ≈ -0.76 rad`) and immediately fired `_FW_LUNGE` while `root_yaw` was still `-0.54..-0.82 rad` (`31–47°` left!), missing/getting parried. | **Break 4** (`0/2` s, `25/25` b): Added `abs(my_yaw) > 0.42` `Quinte` yaw-centering delay (`_FW_ADV` 1–2 ticks before `_FW_LUNGE`), `opp_retreat_ema` `1.92 m` lunge discipline, and `24`-tick passive timeout for `RazeBot`. | Verified `15W–3L (+46)` across 18 bouts (`RazeBotR4Sim 5–1 / 5–0`, `KoraBotR3Sim 5–3 / 5–2`, `NeraBotR2Sim 5–0 / 5–1`) and `60–11` across four 15T DE sims! |
| **Pool R5** (`P_R5_B1`) | L `2–5` vs **`RazeBot`** (`920t`, `0` halts) | `RazeBot` pivoted from passive `20%`-retreat (`R4`) to relentless `Quarte/Sixte` pressure (`row[2]=233`, `0` retreats). `ValkBot` won `ParryRiposte` 4 times (`t=293, 554, 677, 802`), converted `t=554` (`2–1`), but got counter-parried on `Quarte` ripostes (`t=296, 681`) and missed `t=802` (`y=-0.37`) + `PIL_TRAP` beaten at `t=906`. | Tournament concluded (`#5`, `1–4`). | `0` Planting, `0` halts in R5; exposed riposte predictability (`Quarte` vs `RazeBot`'s `Sixte->Quarte` switch) and `PIL_TRAP` vulnerability on phrase 5. |

---

## 3. Sabre Meta Lessons (Phase 7.1.2 Engine)

1. **Upright En-Garde (`1.28 rad`) vs. Chest-Plane Parry Geometry (`in_pitch in [-0.45, -0.29]`):** Leaving `Quarte`/`Sixte` in default `ARM_NEUT` holds the blade at `73°` upright, where `cos(pitch) = 0.29` kills lateral yaw reach and lets chest/flank cuts slip underneath. Dropping `in_pitch` to `[-0.45, -0.29]` unlocks horizontal forte coverage, but dropping it too late (`<= 2.42 m`) gets caught mid-drop (`6–8` ticks settling time).
2. **`Quinte (4)` Yaw Coupling (`yaw_bias = -0.85 rad`) & Anti-Feint Gating:** `Quinte` is indispensable for blocking downward head cuts and utilizing the top knuckle-bow finger guard, **but** (a) snapping `Quinte` at `> 2.25 m` falls for Sabre compound `Head -> Flank` feints, and (b) riposting out of `Quinte` without waiting 1–2 ticks for `abs(root_yaw)` to return from `-0.85` inside `±0.42 rad` sends the riposte lunge `30–45°` wide left (`P_R4_B2` vs `KoraBot`).
3. **`170 ms` Lockout, `120 ms` S2000 Anti-Whip-Over & `ParryRiposte` Dominance:** Across `sabre_v0`, almost every decisive exchange was decided by `ParryRiposte` (`rsn=4`) and `BeatAttack` (`rsn=3`), with near-zero simultaneous halts (`1` total in all 5 `ValkBot` bouts). However, **winning `ParryRiposte` at `2.30–2.45 m` is a double-edged sword**: advancing slowly from `2.35 m` with `ARM_EXT` gives agile opponents time to recover and counter-parry or beat-steal (`NeraBot` R3, `RazeBot` R5), whereas `ParryRiposte` inside `2.15 m` converts reliably inside the `120 ms` S2000 window.
4. **In-Game `PointInLine` Risk:** While `PIL_TRAP` crushed pre-season bots that ignored the blade (`Seed1`/`Seed2`), live `sabre_v0` opponents (`MakoBot`, `NeraBot`, `KoraBot`, `RazeBot`) almost universally possessed active 3D `BeatAttack` sweeps, turning `PIL_TRAP` into a liability whenever it wasn't immediately locked out on beat loss.

---

## 4. Total Compute Budget Used

| Phase | Web Searches | Bout Simulations (`weapon="sabre", blade_segments=10`) |
| :--- | :---: | :---: |
| **Pre-Season** | `2 / 10` | `200 / 200` |
| **Break 1 (Post-R1)** | `0 / 2` | `25 / 25` |
| **Break 2 (Post-R2)** | `0 / 2` | `25 / 25` |
| **Break 3 (Post-R3)** | `0 / 2` | `25 / 25` |
| **Break 4 (Post-R4)** | `0 / 2` | `25 / 25` |
| **Total** | **`2 / 18` max (`2/10` pre + `0/8` breaks)** | **`300 / 300` max** |

---

## 5. What We Would Build Differently for `sabre_v1`

1. **Test Riposte & Transition Bugs *First* via Automated Replay Assertions:** Two critical silent bugs (`prev_score_diff` overwritten in `phase == 2` and `my_bl > 0.13` forcing `_FW_RET` while holding `row > 0.5`) survived pre-season sparring and directly cost us R1–R3. For `sabre_v1`, we will add pre-season unit assertions on synthetic 1-phrase telemetry confirming `row > 0.5` NEVER emits `_FW_RET` and phrase-loss counters increment on every conceded touch.
2. **Closed-Loop Riposte Feint-Disengage (Breaking Counter-Parries):** When winning `ParryRiposte` at `2.20–2.40 m` (`dist > 2.12 m`), instead of marching straight into the opponent's counter-parry (`RazeBot` R5, `MakoBot` R1), execute a **compound riposte** (feint `Quarte`/`Sixte` during the `ADV` closing step, then cut the opposite line `Sixte flank` / `Octave` / `Mask` on `LungeDrive` once `opp_line` commits).
3. **Retire Static `PIL_TRAP` as a Default Rotation:** Reserve `PointInLine` strictly as a conditional counter against verified 0-beat blind rushers (`opp_beat_pil_ema == 0` AND `opp_rush_ema > 0.70`), replacing Phrase 1/2 `PIL_TRAP` slots with **active `BeatAttack` / false-march pull-short traps** (`AttackNo` baits in the box).
4. **Symmetric `Quarte`/`Sixte` + `Octave` Low-Flank Finishes:** `ValkBot` relied too heavily on `Quarte (0)` (`~55–65%`) when counter-parrying and riposting; adding fast **`Octave (3)` / low `Sixte (1)` flank & forearm cuts** underneath opponents' recovering `Quarte` / `Quinte` guards will cleanly break counter-parry loops.
