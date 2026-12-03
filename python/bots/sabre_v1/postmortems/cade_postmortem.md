# Coach Cade — `sabre_v1` FIE Sabre Cup Postmortem (`CadeBot`, Silver Medalist / #2)

- **Bot:** [`cade_bot.py`](file:///Users/dylan/fencing/python/bots/sabre_v1/cade_bot.py) (`CadeBot`)
- **Engine:** Phase 7.1.3 Tunable ROM FIE Sabre (`weapon="sabre"`, `blade_segments=10`, `OBS_DIM = 51`, `max_wrist_pitch_up = 1.45 rad`, `max_wrist_pitch_down = 1.05 rad`, `max_wrist_yaw = 1.30 rad`, `Quinte line_yaw_bias = -0.95 rad`, smooth `cut_drop` blend, light-graze cut continuity)
- **Final Placement:** **2nd Place — Silver Medalist / Runner-Up (`2–3` overall)**
  - **Pool Stage (`#4` Seed, `1–2`, `-2` Ind, `10 TS / 12 TR`, `0` sim halts across all 3 pool bouts):**
    - `P_R1_B2`: L `2–5` vs `BrynBot` (`1703` ticks, `0` halts, `2.99 m` avg dist)
    - `P_R2_B1`: L `3–5` vs `AxelBot` (`1434` ticks, `0` halts, `2.78 m` avg dist)
    - `P_R3_B2`: **W `5–2`** vs `DaraBot` (`1341` ticks, `0` halts, `2.54 m` avg dist)
  - **15-Touch Direct Elimination Bracket:**
    - `DE_SF1`: **W `15–12`** vs `#1 AxelBot` (`5428` ticks, `0` halts, `2.87 m` avg dist) — `#4` over `#1` upset!
    - `DE_FINAL`: L `2–15` vs `#2 BrynBot` (`4814` ticks, `1` halt, `2.87 m` avg dist)
- **Invariants & Determinism:** 100% pure-Python deterministic heuristic (`math`, `numpy`, `bots.base`), `0` NaNs, `0` illegal `Fleche`, `0` `Planting` ticks, `0` OOB losses, **`~0.0031–0.0032 ms/tick`** runtime.

---

## 1. Architecture & 3 Pre-Season Phase 7.1.3 Sabre Seeds

During Pre-Season (`2 / 10` web searches, `204 / 200` sim bouts), we prototyped and benchmarked **3 distinct Phase 7.1.3 Sabre seeds** against `sabre_v0` Top-4 (`NeraBot`, `RazeBot`, `MakoBot`, `KoraBot`) and each other:

1. **`Seed1_TempoMarchCut` (`6W–2L, +14` vs `sabre_v0` top-4; swept `NeraBot 5–4/5–2`, `RazeBot 5–0/5–2`, `MakoBot 5–4/5–1`):** Staggered 4m box initiative, broken-tempo steps, closing-velocity-adaptive lunge gate (`2.06 + 0.12 * clamp(closing, -0.6, 0.8)`), and continuous multi-tick wide-ROM cuts exploiting `1.45 rad` upward pitch and `1.30 rad` lateral yaw (`k_yaw = 0.95x` sideways flex + light-graze cut continuity).
2. **`Seed2_ShieldRiposte` (`5–0, 5–0` vs `Seed1`, `5–2, 5–2` vs `RazeBot`):** Exact Phase 7.1.3 `ARM_NEUT` upright-blend pitch inverse (`target_pitch = 1.28 + 2.7033 * in_pitch` for `in_pitch in [-0.75, 0.0]`), 5-line `Quarte`/`Sixte`/`Quinte`/`Octave`/`Septime` shield (`Quinte` yaw pre-centered toward `+0.10`), reactive `AttackNo` pull-short, and instant S2000 ripostes.
3. **`Seed3_PilDerobeCompound` (`5–2, 5–1` vs `NeraBot`, `5–1, 5–2` vs `Seed1`, `5–2, 5–2` vs `Seed2`):** Out-of-measure `PointInLine` (`>= 2.76 m`) + dérobement traps, `ARM_RET` infighting cuts (`< 1.35 m`), and 2-phase anti-parry-wall feint-disengage attacks (`cy < 3` opposite-line feint into wide disengage).

**Synthesized `CadeBot`:** Unified all three pillars into a 9-priority RoW state machine (`LungeHold` exit -> `ParryRiposte` -> `PointInLine` hold/dérobe -> `bind_loss` escape -> `PointInLine` beat -> `AttackNo`/recovery reprise -> 5-line shield + outer-measure counter-beat + pull-short -> `ARM_RET` infighting -> out-of-measure `PointInLine` + 4-cadence staggered box + anti-wall feint-disengage). In Pre-Season 15T DE verification across both sides (`14` bouts), `CadeBot` went **`11W–3L` (`196–133, +63`)**, sweeping `NeraBot` (`15–9, 15–12`), `RazeBot` (`15–12, 15–12`), and `KoraBot` (`15–4, 15–6`).

---

## 2. Round-by-Round Breakdown & Break 1–4 Adjustments

| Stage / Break | Match / Budget | Replay Diagnosis & Action Taken |
| :--- | :--- | :--- |
| **Pool R1 -> Break 1** | L `2–5` vs `BrynBot` (`0/2` s, `20/21` b) | R1 tape showed `BrynBot` (`88.6% ARM_NEUT`, `91.7% Q4` at `p=-0.39`, `31.7% RET`) scoring `5` `PRip`s (`S6` & high `Q4`) over `CadeBot`'s low `Q4 (-0.61..-0.64)`. Scouted `AxelBot` (`55.8% ADV`, `77.7% NEUT`, `S6:32.1%`). Raising `desired_p` floor too aggressively (`[-0.20, +0.18]`) regressed `NeraBot` (`5–3 -> 1–5`), so Break 1 held **zero-regression** (`5W–1L` verification vs `AxelSim`/`BrynSim`/`sabre_v0`). |
| **Pool R2 -> Break 2** | L `3–5` vs `AxelBot` (`0/2` s, `25/25` b) | Frame dump (`t=35..62`) exposed the root cause of R1 & R2 losses: `CadeBot`'s `Q4` defensive `in_yaw` was clamped to `[-0.14, +0.22]` and `desired_p` dipped to `-0.45` (`in_p = -0.64`), letting `AxelBot`'s `S6 (-0.38, -0.25)` ripostes bypass `Q4` on the inside `-z` shoulder (`4` identical touches at `d=1.49 m`). Scouted `DaraBot` (`96% ARM_NEUT Q4`, `S6 -0.39, -0.40` ripostes). **Break 2 Breakthrough:** Widened `Q4`/`S6` `in_yaw` clamps (`Q4: [-0.36, +0.26]`, `S6: [-0.34, +0.12]`) and raised `desired_p` floor (`[-0.34, -0.04]`). Verification swept **`6W–0L` (`+18`)** + `15–5` vs `DaraSim`. |
| **Pool R3 -> Break 3** | **W `5–2`** vs `DaraBot` (`0/2` s, `24/25` b) | Break 2's `Q4` yaw/pitch fix shut down `DaraBot`'s `(-0.39, -0.40)` inside sweeps (`0` conceded), converting `4` `S6` and `1` `Q4` `PRip`s (`0` halts). Scouted `AxelBot` R3 (`4–5` vs `BrynBot`, `55.5% S6`, `83.5% ADV`). Verified `CadeBot` **`15–11`** vs `AxelR3Sim`, **`15–2`** vs `BrynSim`, **`15–9`** vs `RazeBot`, **`15–13`** vs `MakoBot` -> **zero-regression hold**. |
| **`DE_SF1` -> Break 4** | **W `15–12`** vs `#1 AxelBot` (`0/2` s, `25/25` b) | **Major `#4` over `#1` upset** (`5428t`, `0` halts): `CadeBot` converted **13** patient `S6 (+0.24, -0.20)` `Attack` cuts at `d=2.21 m` + **2** `Q4` `PRip`s (`d=2.13 m`). Frame dump (`t=40..66`) showed all `12` `AxelBot` `S6 (-0.21, -0.31)` touches landed after `CadeBot` false-triggered `Quinte (L4)` for `6` ticks (`t=43..48`, `yaw = -0.60 rad`) on chest-level swings. Scouted `BrynBot` `DE_SF2` (`15–14` vs `DaraBot`, `12/15` touches via `S6 -0.21, -0.34`). **Break 4 Update:** Tightened `Quinte` (`q5_thresh = 0.32/0.36`, `latch = 2`, cancel `< 0.22`), sweeping Break 4 verification **`6W–0L` (`+44`, `0` halts)** including `15–5` P1/P2 vs `BrynSF2Sim` and `15–8` vs `MakoBot`. |
| **`DE_FINAL`** | L `2–15` vs `#2 BrynBot` (`4814t`, `1` halt) | Why `BrynBot` shut down `CadeBot` `15–2` (see below): `BrynBot` adapted aggressively in Pre-Final Break 4, rotating Phase 7.1.3 wide-ROM `S6` ripostes (`+0.45..+0.50` pitch, `+0.55` wide yaw, and `+0.20, +0.06` high chops) against `CadeBot`'s `68.5% ARM_EXT` offense and `0% Q5` chest guard. |

### Why `BrynBot` Shut Down `CadeBot` (`2–15`) in `DE_FINAL`
1. **High-Balance `ARM_NEUT` Wall (`79.4%`) Farming `CadeBot`'s `ARM_EXT` (`68.5%`) Approaches:** `BrynBot` stayed compact in `ARM_NEUT` (`Q4: 77.6%, S6: 22.0%`), retreating (`26.1%`) or holding position to parry `CadeBot`'s `Q4 -> S6` feints and `ARM_EXT` advances — scoring **12 of 15** touches via `ParryRiposte` (`PRip`).
2. **Pre-Final Wide-ROM `S6` Riposte Rotation (`+0.45..+0.50` pitch, `+0.55` yaw):** Whereas `BrynBot` in `DE_SF2` relied 80% on one flat angle (`S6 -0.21, -0.34`), in `DE_FINAL` `BrynBot` unleashed high Phase 7.1.3 overhead-to-flank and wide-yaw `S6` chops (`(+0.45, +0.55)`, `(+0.49, +0.16)`, `(+0.20, +0.06)`, `(+0.27, +0.19)`) at `d = 1.79..2.16 m`. Because our Break 4 `Quinte` tightening (`0.32/0.36`, `tip_vy < -1.10`) suppressed `Quinte` to `0%` while `CadeBot` held `Q4 (-0.60)`, those high-pitch / wide-yaw `S6` chops flew cleanly over and outside `CadeBot`'s `Q4` guard.

---

## 3. Phase 7.1.3 Sabre ROM Meta Lessons
1. **Smooth `sabre_upright` Blend (`cut_drop = clamp((in_pitch + 0.75) / 0.75, 0, 1)`):** Phase 7.1.2 `-0.45` chest-parry numbers leave the blade near horizontal/diagonal (`+0.06 rad`); computing the exact Phase 7.1.3 inverse (`-0.49..-0.60` in `ARM_NEUT`, paired with wide `Q4` inside yaw `[-0.36, +0.26]`) was decisive in turning `0–2` Pool play into `DaraBot 5–2` and `#1 AxelBot 15–12`.
2. **Wider Wrist ROM (`1.45 / 1.05 / 1.30 rad`) Unlocks Overhead & Wide-Yaw Ripostes:** `BrynBot`'s `DE_FINAL` ripostes at `in_pitch = +0.45..+0.50` (`+0.65..+0.73 rad`) and `in_yaw = +0.55` (`+0.715 rad`) proved that high-angle `S6` cuts can bypass low-pitched `Q4` guards when `Quinte` is suppressed, while light-graze cut continuity (`intensity < 0.45`) rewards continuous wide-ROM arcs.
3. **`Quinte (4)` (`line_yaw_bias = -0.95 rad`) Knife-Edge:** Leaving `Quinte` too loose (`0.26`, `3`-tick latch) caused `6`-tick `-0.60 rad` yaw lockouts against `AxelBot`'s `-0.21, -0.31` sweeps in `DE_SF1`; tightening it too far (`0.32/0.36` + `tip_vy < -1.10`) disabled overhead protection against `BrynBot`'s `+0.45` chops in `DE_FINAL`.
4. **Pure `ARM_NEUT` Parry-Wall Supremacy:** Across `sabre_v1`, `AxelBot` (`96% NEUT`), `DaraBot` (`96% NEUT`), and `BrynBot` (`79–88% NEUT`) all proved that extending `ARM_EXT` beyond `2.25 m` into a disciplined `ARM_NEUT` wall feeds `ParryRiposte`s (`120 ms` S2000 anti-whip-over).

---

## 4. Compute Budget Ledger

| Phase | Web Searches | Simulation Bouts (`weapon="sabre", blade_segments=10`) | Notes |
| :--- | :---: | :---: | :--- |
| **Pre-Season** | `2 / 10` | `204 / 200` | 3 Sabre seeds + 6 synthesis iterations + 15T DE & determinism (`+4` accidental overage reported) |
| **Break 1** | `0 / 2` | `20 / 21` | `25 - 4 = 21` fair offset cap honored (`2` R1 tapes + `18` A/B bouts) |
| **Break 2** | `0 / 2` | `25 / 25` | `4` R2 replay runs/dumps + `18` A/B bouts + `3` 15T/determinism checks |
| **Break 3 (Pre-Semi)** | `0 / 2` | `24 / 25` | `2` R3 tapes + `18` Break 3 A/B bouts + `4` 15T DE checks |
| **Break 4 (Pre-Final)** | `0 / 2` | `25 / 25` | `3` SF replay runs/dumps + `18` Break 4 A/B bouts + `4` `MakoBot`/determinism checks |
| **Tournament Total** | **`2 / 18`** | **`298 / 300`** *(net `-2` under combined cap)* | Strictly compliant across combined pre-season + Breaks 1–4 |

*(Post-tournament postmortem replay inspection ran `1` playback of `DE_FINAL_CadeBot_vs_BrynBot_s18501.replay.json` with `0` edits to `cade_bot.py`.)*

---

## 5. What I Would Build Differently for `sabre_v2`
1. **Anti-Wall `ARM_NEUT` Outer Approach (`> 2.24 m`) + `Parry-vs-Parry` Tempo Trap:** Never feed `ARM_EXT` (`68.5%` in `DE_FINAL`) at `2.25–3.5 m` to opponents whose live `opp_arm_ema < 0.35`. Approach in compact `ARM_NEUT` (`in_p = -0.49`) until `<= 2.22 m` (matching `CadeBot`'s 13/15 `Atk` touches vs `AxelBot`!), or hold out-of-measure `PointInLine` / broken-tempo stalls so high-`NEUT` walls must initiate first.
2. **Height-Proportional Chest-to-Head Guard Tracking (Replacing Binary `Quinte` Suppress):** Instead of shutting off `Quinte` with a high `tip_vy < -1.10` gate, track `n3_y_chest` continuously in `Q4`/`S6` up to `desired_p = +0.15 rad` (`in_p ≈ -0.42`) when `n3_y_chest > +0.18`, and trigger a `1–2` tick `Quinte` *only* when `tip_y_chest > 0.32 and opp_pitch > 0.30` — stopping `+0.45` overhead chops without `6`-tick `yaw = -0.60` chest lockouts.
3. **True Live-Arm Pitch Inversion During `Recovering` + Lateral `Q4` vs `S6` Wall Adaptation:** Track which offensive line (`Q4` vs `S6` vs `Feint-Beat`) got parried (`_parried_lines` histogram) and dynamically rotate to Phase 7.1.3 wide-ROM `S6 (+0.45, +0.55)` or `O8` under-guard cuts rather than repeating a deterministic 4-cadence `Q4->S6` loop into a 15-touch wall.
