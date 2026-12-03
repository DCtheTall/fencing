# Coach Sora — `foil_v1` FIE Foil Cup Postmortem (`SoraBot`, Silver Medalist / Runner-Up)

**Final Placement:** **2nd Place — Silver Medalist (`foil_v1`, Phase 7.0.1, `weapon="foil"`, `blade_segments=10`)**
- **Pool Stage (5-Touch, 4-Fencer Round Robin):** **`#2` Overall Seed (`2–1`, `12 TS / 13 TR`, `-1` Ind)**
  - `P_R1_B1`: L `2–5` vs `KaelBot` (`988` ticks, `0` halts)
  - `P_R2_B1`: **W `5–4`** vs `#1 IrisBot` (`1,448` ticks, `0` halts)
  - `P_R3_B1`: **W `5–4`** vs `#3 TaroBot` (`1,793` ticks, `1` halt)
- **15-Touch Direct Elimination Bracket:**
  - `DE_SF2`: **W `15–1`** vs `#3 TaroBot` (`2,761` ticks, **`0` halts**, `15–0` closing run after trailing `0–1`)
  - `DE_FINAL`: L `4–15` vs `#1 IrisBot` (`3,703` ticks, `3` halts, `HASH VERIFIED`)
- **Telemetry Invariants:** **`0` `Planting (3)` ticks** across all 5 tournament bouts, **`0` rear-boundary OOB losses**, **`0` NaNs**, **`~0.0028–0.0030 ms/tick`** pure `act()` runtime, 100% bit-exact deterministic.

---

## 1. Design Philosophy & 3 Pre-Season Foil Tactical Seeds

`SoraBot` was engineered from first principles as a pure-Python deterministic heuristic for **Phase 7.0.1 FIE Foil (`blade_segments=10`, `OBS_DIM=51`, torso-only valid target, `300 ms` lockout, active parry sweep vs. walking marches, `>= 2.80 m / 0.150 s` out-of-measure `PointInLine`, and `forte × balance` `bind_loss`)**.

During Pre-Season (`2 / 10` web searches, `219` simulation bouts — a `19`-bout arithmetic overage past the `200`-bout target), we benchmarked **3 distinct Foil tactical seeds** against `foil_v0` benchmarks (`LyraBot`, `CassioBot`, `AltairBot`, `DracoBot`, `VegaBot`, `CyrusBot`):

1. **Seed 1 — `Seed1_PiLCounterTime` (Out-of-Measure `PointInLine` + Dérobement + Counter-Time — `9W–1L, +33 Ind, 7 halts`):**
   - Established `PointInLine` at `>= 2.80 m` (`0.150 s`), held within the `<= 0.40 rad` cone, executed `6`-tick `Quarte <-> Sixte` *dérobements* when the opponent's foible (`obs[36:39]`) approached `my_mid` (`obs[21:24]`), and launched Counter-Time lunges when opponents stalled or fell short. Swept `Lyra_v0` (`5–2, 5–4`), `Cassio_v0` (`10–0`), `Altair_v0` (`10–0`), and `Draco_v0` (`10–0`), splitting only `Vega_v0` (`3–5, 5–4`).
2. **Seed 2 — `Seed2_ParryRiposteWall` (Compact `ARM_NEUT` 3D Cross-Line Forte Parry-Riposte — `8W–2L, +27 Ind, 2 halts`):**
   - Defended with `FW_IDLE` (`parry_mult == 1.0`) and `ARM_NEUT`, aiming `obs[33:39]` (`opp_mid`/`opp_foible`) with crisp `0.09 / -0.04` cross-line sweeps against walking marches, pulling `LungeDrive` short (`AttackNo` reprise), and firing disengage ripostes on `obs[48] == 0.8`. Swept `Cassio_v0` (`10–0`), `Altair_v0` (`10–0`), `Draco_v0` (`10–5`), and `Lyra_v0[P2]` (`5–0`) with only `2` off-target halts across 10 bouts.
3. **Seed 3 — `Seed3_CompoundMarch` (Beat-Attack & Broken-Tempo Feint-Disengage March — `6W–4L, +11 Ind, 9 halts`):**
   - Took initiative via 3D `BeatAttack` (`obs[48] == 0.6`) to bypass the `80 ms` simultaneous window, maintained `arm >= 0.60` through `2.35–2.65 m` broken-tempo pauses (`< 0.22 s` hesitation timeout), and disengaged `Quarte <-> Sixte / Octave / Septime` onto exact hip-drop-compensated torso coordinates (`_torso_aim`).

**Synthesized `SoraBot` Architecture:** Combined Seed 1's `PointInLine` + dérobement opener, Seed 2's 3D active parry-riposte + `AttackNo` pull-short, Seed 3's broken-tempo `BeatAttack` + compound disengage march, an online EMA opponent profiler (`opp_pil_ema`, `opp_beat_pil_ema`, `opp_parry_ema`, `opp_retreat_ema`), `LungeHold -> FW_RECOVER` priority ahead of `< 1.38 m` `ARM_RET` infighting, mid-lunge line locking, `16`-tick Zero-Planting reversal memory, and a `-5.85 / -6.15 m` rear-OOB shield.

---

## 2. Round-by-Round Evolution Across Breaks 1–4

| Break | Trigger / Matchup | Forensic `.replay.json` Diagnosis | Upgrade Applied | Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Break 1** (`0/2` s, `25/25` b) | L `2–5` vs `KaelBot`; scouting `IrisBot` (`0–1` vs `TaroBot`) | `KaelBot` (`47.5% Adv, 82.6% S6`) scored 4/5 via `BeatAttack` vs repeated `PIL` openings (`opp_beat_pil_ema >= 0.42` took 3 losses to pivot); `±0.58 rad` parry yaw snapped to `-0.62` at `t=76`. `IrisBot` was a `99.5% S6` `PiL` statue (`99.2% Idle`). | Lowered `opp_beat_pil_ema` pivot to `0.28`; tightened parry yaw clamp to `±0.44 rad`; lowered `LungeDrive` pull-short threshold to `2.06 m`; clean `BeatAttack` straight to `Lunge` vs `PiL`. | **W `5–4` vs `#1 IrisBot`** (`1,448` ticks, `0` halts); `IrisSim 5–0, 5–0`; `KaelSim 5–2, 5–2`. |
| **Break 2** (`0/2` s, `25/25` b) | W `5–4` vs `IrisBot`; scouting `TaroBot` (`5–0` vs `KaelBot`, `1–5` vs `IrisBot`) | `TaroBot` was a `93% Idle / 93% ARM_NEUT / 94% Quarte (p=-0.35)` parry wall that `IrisBot` broke by sailing `Sixte` over `-0.35`. Against passive `TaroBot`, our `PIL` stalled at `4.0 m` and high `y_offset` caused mask/arm halts. | Active `PointInLine` advance (`FW_ADV` inside `±0.38 rad`) vs passive defenders; high-outside `_S6` preference vs `_Q4` parry walls; `1.88 m` lunge depth vs `opp_parrying`; `y_offset = 0.25 -> 0.20` on `off_target_streak >= 1`. | **W `5–4` vs `TaroBot`** (`1,793` ticks, `1` halt) -> **`#2` Seed**; `10W–0L (+39)` in Break 2 suite (`15–0` DE vs `TaroSim`). |
| **Break 3** (`0/2` s, `25/25` b) | W `5–4` vs `TaroBot` -> `DE_SF2` 15T rematch | `TaroBot` added an `18.9% Adv` `Sixte` `BeatAttack` vs `PIL` (`3/4` touches, inflicting `bl = 0.85`). `cyc % 8` yaw oscillation also snapped `Q4` parry yaw to `-0.52` during incoming lunges, and `PARRY` timed out after `18` ticks. | Permanent anti-beat pivot (`PARRY / MARCH` 50/50 once `opp_beat_pil_ema >= 0.28`); disabled `cyc % 8` oscillation when `opp_fw == 4`; adaptive `parry_hold` (`32` ticks vs parry walls, `90` vs marchers) and `1.98 m` march lunge. | **W `15–1` vs `#3 TaroBot` in `DE_SF2`** (`2,761` ticks, **`0` halts**)! |
| **Break 4** (`0/2` s, `25/25` b) | W `15–1` vs `TaroBot`; scouting `IrisBot` (`15–5` vs `KaelBot` in `DE_SF1`) | `IrisBot` evolved into an active `Q4 (70.9%) / S6 (27.4%)` `BeatAttack + ParryRiposte (14.5% Lng)` fencer, scoring all 15 touches vs `KaelBot` via `ParryRiposte` (`S6/Q4`). | Extended `opp_parrying` detection to `opp_parry_ema > 0.30 and sep < 2.35` + `> 2.08 m` high-line feint-disengage (`_Q4 <-> _S6`). | **Runner-Up (`4–15` vs `#1 IrisBot` in `DE_FINAL`)**; `15–10 [P2] / 15–0 [P1]` vs `IrisSF1Sim`. |

---

## 3. `DE_SF2` (`15–1`) vs. `DE_FINAL` (`4–15`) & Phase 7.0.1 Engine Lessons

1. **Why `DE_SF2` (`SoraBot 15–1 TaroBot`) Was a Clinic:**
   - `TaroBot` beat `SoraBot`'s Phrase 0 `PIL` (`0–1` at `t=96`), immediately triggering `opp_beat_pil_ema >= 0.28` -> permanent `PARRY / MARCH` rotation. Because `TaroBot` (`81.8% Idle, 85.0% ARM_NEUT, 98.3% Q4`) triggered `opp_parry_ema >= 0.30`, `SoraBot` alternated crisp `32`-tick `PARRY` holds with deep `1.88 m` `Sixte <-> Quarte` broken-tempo marches, rattling off **15 unanswered touches (`0` halts, `0` Planting)**.
2. **What Broke in `DE_FINAL` (`IrisBot 15–4 SoraBot`):**
   - `IrisBot` (`59.4% Idle, 26.2% Adv, 9.7% Lng, 62.2% Q4 / 35.2% S6`) paired proactive `Attack`/`BeatAttack` marches (`1,489` combined ticks) with fast `ParryRiposte` conversions (`445` ticks), avoiding the prolonged `Idle + ARM_NEUT` signature that would have tripped `opp_parry_ema >= 0.30`.
   - As a result, `SoraBot` stayed locked in `parry_hold = 90` (`86.6% Idle, 13.0% Adv`), surrendering center-piste tempo while `IrisBot` repeatedly initiated `BeatAttack` / `Sixte (-0.16, -0.32)` and `Septime -> Sixte` attacks (`@786, @977, @1123`) past `SoraBot`'s `Quarte` parry.
3. **Impact of Phase 7.0.1 Breaking Changes (`foil.rs`, `obs.rs`):**
   - **Parryable Walking Marches (`rules/foil.rs`):** Eliminated `foil_v0`'s uncontested `Adv/Ext` march meta; `ParryRiposte` decided `DE_SF1` (`15/15` Iris touches), `DE_SF2`, and `DE_FINAL`. However, static parries fail against `LungeDrive` unless `cyc % 8` sweep discontinuities are suppressed during `opp_fw == 4` and `parry_mult == 1.0` balance is preserved.
   - **Out-of-Measure `PointInLine` (`>= 2.80 m, 0.150 s`):** Turned `PointInLine` into a legitimate opening weapon (`9W–1L` solo pre-season), but static `PiL` cannot survive dedicated `BeatAttack` specialists without fast `opp_beat_pil_ema` pivoting and active `FW_ADV` pressure inside the `±0.48 rad` cone.
   - **`OBS_DIM = 51` (`obs[48..50]`) & Shoulder-Offset Asymmetry (`obs.rs`):** Reading `obs[48]` (`row_reason`) separated `PointInLine (0.2)`, `BeatAttack (0.6)`, `ParryRiposte (0.8)`, and `AttackNo (1.0)` cleanly—driving our permanent `opp_beat_pil_ema` pivot—while `obs[50]` (`opp_bind_loss`) gated direct-line ripostes. Compensating `Sixte (+0.265 m)` vs `Quarte (-0.045 m)` guard-relative offsets in `_torso_aim` and `_active_blade_intercept` kept `SoraBot` at `0–3` halts across 15-touch DE bouts.

---

## 4. Lessons for `foil_v2` & Phase 7.1 Sabre AI

1. **For `foil_v2` — Measure-Based `PARRY` Timeout & Active Counter-Time:**
   - Never gate `parry_hold` on a static `90`-tick timer when an active opponent (`IrisBot`) marches and beats inside `2.45 m`. Instead, release `PARRY` dynamically via **distance + opponent velocity (`sep < 2.40` while `opp_arm < 0.70`)** to launch **attack-in-preparation / counter-time `BeatAttack`** before the opponent sets up their beat-lunge.
   - Replace `1`-stage `2.08 m` feint-disengages with **closed-loop reactive disengages** triggered directly by `opp_blade` lateral velocity (`obs[36:39]` delta), breaking active `Q4 <-> S6` parry walls like `DE_FINAL` `IrisBot`.
2. **For Phase 7.1 Sabre AI (Upper-Body Cut+Thrust, `170 ms` Lockout, 4 m Box RoW):**
   - **No Passive `PARRY` Waiting in the Box:** Sabre removes `PointInLine` dominance off the line and amplifies `80 ms` simultaneous / `AttackNo` tempo in the `4 m` box; our **`16`-tick Zero-Planting reversal engine** and **pull-short `AttackNo` reprise** will be the core defensive chassis, paired with **proactive tick-0 box cadence variation** (attack-in-prep, false-march pull-short, and immediate beat-attack).
   - **Cut+Edge Geometry & Expanded High/Outside Guards:** Unlike Foil's narrow torso-only tip switch, Sabre rewards wide wrist/forearm stop-cuts and mask/flank cuts over `Quarte`/`Sixte` parries—requiring smooth, slew-safe **head/outside parry coverage** and fast opposite-line ripostes before `170 ms` lockout expires.
