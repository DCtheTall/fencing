# Coach Axel — `sabre_v1` FIE Sabre Cup Postmortem (`AxelBot`, #1 Pool Seed / Semifinalist)

- **Bot:** [`axel_bot.py`](file:///Users/dylan/fencing/python/bots/sabre_v1/axel_bot.py) (`AxelBot`)
- **Engine:** Phase 7.1.3 Tunable ROM Sabre (`weapon="sabre"`, `blade_segments=10`, `OBS_DIM = 51`)
- **Final Placement:** **#1 Pool Seed / DE Semifinalist** — Pool **`2/3 (0.67)`**, **`+4`** indicator (`14 TS / 10 TR`); **DE Semifinal 1 (`DE_SF1`): L `12–15`** vs `#4 CadeBot` (`DE_SF1_AxelBot_vs_CadeBot_s18001.replay.json`, `5,428` ticks, `0` simultaneous halts, `finalHash = de09d69a140c8b28`).
- **Invariants (Verified Across All 4 Tournament Bouts):** Pure-Python deterministic heuristic (`math`, `numpy`, `bots.base`), `0` NaNs, `0` `Planting` ticks, `0` illegal `Fleche` commands, `0` rear-OOB losses, `0` simultaneous halts across the entire Pool + DE_SF1 (`8,700+` ticks), `~0.031 ms/tick` `act()` runtime.

---

## 1. Architecture & 3 Pre-Season Phase 7.1.3 Sabre Seeds

During Pre-Season (`2 / 10` web searches, `200 / 200` simulation bouts), we built and benchmarked 3 distinct Phase 7.1.3 Sabre tactical seeds against `sabre_v0` benchmarks (`NeraBot`, `RazeBot`, `MakoBot`, `KoraBot`) and Phase 7.1.3 synthetic opponents:

1. **`Seed1HighArcChop` (`2–6` vs `sabre_v0`, `29–36`, `sim=6`; `2–0` vs Seed 3):**
   - Leveraged Phase 7.1.3's expanded `max_wrist_pitch_up = 1.45 rad` (`83°`) and `max_wrist_yaw = 1.30 rad` (`74°`) via brief overhead head-chop wind-ups (`+0.92 -> -0.58 rad` -> `-0.32 rad`) and compound `Quarte -> Sixte` head-feint-to-flank disengages (`5–3, 5–3` vs `RazeBot`).
2. **`Seed2SmoothQuinteFortress` (`4–4` vs `sabre_v0`, `31–26`, `0` sim halts; `4–0` vs Seed 1 & Seed 3):**
   - Derived the exact closed-form Phase 7.1.3 inverse (`_sabre_pitch_cmd`, `_sabre_yaw_cmd`) of `fencer.rs:1009-1058`'s smooth `cut_drop = clamp((in_pitch + 0.75) / 0.75, 0, 1)` and flatter `Quinte (4)` (`line_yaw_bias = -0.95 rad`, targeting `-1.02 rad` yaw).
   - Paired a point-up `ARM_NEUT` chest shield (`+0.10..+0.44 rad`, slew-limited for `parry_mult == 1.0`) with instant opposite-line S2000 ripostes (`obs[48] == 0.8`), sweeping `NeraBot` (`5–1, 5–1`) and `RazeBot` (`5–2, 5–2`) with `0` sim halts.
3. **`Seed3WideBeatPullReprise` (`2–6` vs `sabre_v0`, `19–37`, `sim=2`):**
   - Explored wide-yaw (`1.30 rad`) sideways beat-attacks, out-of-measure `PointInLine` baits (`>= 2.80 m`), 16-tick zero-`Planting` `_safe_fw` retreats (`AttackNo` pull-short reprises), and `LungeDrive` aborts (`FW_REC`) on conceded parries.

### Synthesized `AxelBot`
[`AxelBot`](file:///Users/dylan/fencing/python/bots/sabre_v1/axel_bot.py) unified all three seeds around:
- **Physical-Angle Slewing (`_slew_rad`):** Slewing in world radians (`_last_p_rad`, `_last_y_rad`) rather than normalized `in_pitch` commands eliminated the `+1.28 rad` `sabre_upright` spike when switching `Quinte <-> Quarte/Sixte`.
- **2-Tier Guard-Offset Shield + Selective `Quinte` (`_parry_shield`):** Compensated `obs[36..41]` by `_guard_world_offset` and `_GUARD_DZ`, clamped `Quarte`/`Sixte` inward to prevent empty-air drift, and latched `Quinte (4)` (`3` ticks, `-1.02 rad` yaw) strictly on close descending head threats (`dist < 2.26 m`), never while `Recovering`.
- **4-Style Continuous Cut Engine (`_dynamic_cut_arc`) + Lunge Abort:** Cycled High-Arc Head Chop, Compound Head-to-Flank Disengage, Wide-Yaw Cheek Whip (`k_yaw = 0.95x`), and Under-`Quinte` Flank Cut with `ARM_RET` close infighting (`dist < 1.28 m`) and immediate `FW_REC` abort if parried mid-lunge.
- **Anti-Simul Box & Online EMAs:** Adaptive 4-cadence plans (`_plan`), outer-measure `Beat` sweeps against `PointInLine` / extended arms, and closing-velocity lunge gating (`1.94–2.18 m`). Verified `5–1` vs `NeraBot` and `5–2` vs `TunedParry713` (`0` sim halts) at the end of Pre-Season.

---

## 2. Round-by-Round Breakdown & Break 1–3 Adjustments

| Stage | Result / Opponent | Ticks | Sim Halts | Key Scouting & Adjustments |
|---|---|---:|---:|---|
| **Pool R1** (`P_R1_B1`) | **W `5–2`** vs `DaraBot` | `1,147` | `0` | Clean opener (`65.3%` steps, `7.4%` lunge). Conceded 2 touches on a `-0.45 rad` low lunge (`t=137`) and a flat `+0.04 -> -0.03` beat (`t=957`). |
| **Break 1** (`0/2` s, `25/25` b) | Scouted `CadeBot` (`2–5` vs `BrynBot`: `72.9% Ext`, `82.2% Q4`, `p=-0.09..-0.12`) | — | — | Clamped `_dynamic_cut_arc` bottom `>= -0.32 rad`; added 2-tier low chest parry (`+0.01..+0.12` when `n3_y < -0.02`); added `FW_RET` when `row < -0.5 and opp_arm > 0.70 and dist < 2.28`. |
| **Pool R2** (`P_R2_B1`) | **W `5–3`** vs `CadeBot` | `1,434` | `0` | Break 1 flipped `CadeBot` cleanly (`3–0` start off `ParryRiposte`); `CadeBot` dropped Ext to `37.2%` and clipped `2` touches (`t=431, 1174`) near the `-0.02` `n3_y` cliff. |
| **Break 2** (`0/2` s, `24/25` b) | Scouted `BrynBot` (`0–5` vs `DaraBot`: `89.3% Q4`, `0.0% Q5`, `p_med=+0.11`) | — | — | Tested lowering `p_des` at `n3_y=0`, which regressed `BrynSim` (`5–2 -> 4–5`); exercised zero-regression hold on `_parry_shield` and added `opp_quinte_ema < 0.15` preference for Style 0 overhead chops vs `Q4` walls. |
| **Pool R3** (`P_R3_B1`) | **L `4–5`** vs `BrynBot` | `1,894` | `0` | Led `3–1` and `4–3`, clinching **#1 Seed** (`2/3, +4`), but lost `3` straight (`t=326, 967, 1238`) when high `+0.55..+0.67` ripostes ran into `BrynBot`'s timed `Quinte (4)` (`0.9%`). |
| **Break 3** (`0/2` s, `25/25` b) | Scouted `CadeBot` (`5–2` vs `DaraBot`: `57.0% Ext`, added `S7`) | — | — | Flattened S2000 riposte (`0.16 + 0.08*lift - 0.42*prog`) under `Quinte` & inside `|pitch| <= 0.60`; tightened `Q4` parry yaw (`[-0.10, +0.24]`) + `±0.08 rad` anti-poke micro-sweep (`15–0` vs `CadeR3Sim`, `15–0` vs `DaraSim`, `15–14` vs `RazeBot`). |
| **DE SF1** (`DE_SF1`) | **L `12–15`** vs `#4 CadeBot` | `5,428` | `0` | Marathon 27-touch battle (`0` sim halts, `0` Planting); forensic diagnosis below. |

### What Separated `CadeBot` in the `12–15` DE Semifinal (`DE_SF1`)
Replay telemetry across the `5,428`-tick semifinal (`hash = de09d69a140c8b28`) pinpoints the exact mechanical pattern:
1. **100% `ParryRiposte` Offense vs. Zero Offensive/Beat Pressure (`Ext = 2.3%`, `Lunge = 2.0%`):** All `12` of `AxelBot`'s touches came via `ParryRiposte` (`rsn = 4`). Because `CadeBot` opened every exchange with `ARM_EXT` (`32.8% Ext`, `90.4% Q4`, `p_med = -0.04`) and took `row = -1.0` (`Attack`), `AxelBot`'s Section 8 beat rule (`row >= 0.0`) **never fired**. `AxelBot` spent `97.7%` of ticks in `ARM_NEUT` passive defense.
2. **The `dur = 181t` Rear-Boundary Pin (`12` Identical `CadeBot` `Attack` Touches):** Whenever `CadeBot` did not immediately lunge into our parry, `AxelBot` retreated (`36.3%` `StepClose`) all the way back to the `-5.55 m` rear-OOB safety limit (`my_x > -5.55` became `False`). At that exact wall (`12` times, each `dur = 181` ticks!), `AxelBot` froze `FW_IDLE` (`fw = 0`) at `dist = 2.21 m`, `p1 = +0.11`, `y1 = +0.15` while `CadeBot` (`fw = 1`, `arm = 0.99`, `p2 = -0.07`, `y2 = +0.03`) walked in and scored `Attack` (`rsn = 2`) — plus `2` late `ParryRiposte`s (`t=2680, 5176`) at `dist = 2.13 m`.

---

## 3. Phase 7.1.3 Sabre ROM Meta Lessons

1. **Smooth `cut_drop` & Physical-Angle Slewing (`fencer.rs:1009-1058`):** Phase 7.1.3's smooth `cut_drop = clamp((in_pitch + 0.75) / 0.75, 0, 1)` replaces the `-0.10..-0.45` cliff, making `ARM_NEUT` guard tracking far smoother — *provided* bots slew in **world radians** rather than normalized `in_pitch` commands (command-space slewing across `Quinte <-> Quarte` causes `+1.28 rad` upright chest-opening spikes).
2. **Wider `1.45 / 1.05 / 1.30 rad` ROM vs. `|pitch|, |yaw| <= 0.85` Attack Cone (`foil.rs:282`):** The `83°` upward pitch and `74°` lateral yaw unlock devastating brief-windup overhead chops and wide cheek/flank whips (`wide_arm_follow` adds up to `±12 cm` carry), but holding `|pitch| > 0.85` or `|yaw| > 0.85` during an advance drops `is_attacking_sabre` to `False` and risks the `160 ms` hesitation timeout.
3. **Flatter `Quinte (4)` (`-0.95 rad` bias) & Under-`Quinte` Ripostes:** With `-0.95 rad` bias and `1.30 rad` yaw rail, `Quinte` sits flatter overhead (`-1.02 rad` gives crisp mask protection), while flat-diagonal S2000 ripostes (`+0.24 -> -0.18 rad`) slip cleanly underneath `Quinte` and stay inside `foil.rs:472`'s `|pitch| <= 0.60` riposte cone.
4. **Light-Graze Cut Fix (`sim.rs:730-735`):** Grazing blade contacts (`intensity < 0.45`) no longer suppress same-substep Sabre cuts, rewarding continuous multi-tick dynamic sweeps over static holds.

---

## 4. Total Compute Budget Used

| Stage | Web Searches | Simulation Bouts (`weapon="sabre"`, `blade_segments=10`) |
|---|---:|---:|
| **Pre-Season** | `2 / 10` | `200 / 200` |
| **Break 1** | `0 / 2` | `25 / 25` |
| **Break 2** | `0 / 2` | `24 / 25` |
| **Break 3 (Pre-Semi)** | `0 / 2` | `25 / 25` |
| **Tournament Total** | **`2 / 16`** | **`274 / 275`** |

*(Post-tournament postmortem inspected `1` replay playback of `DE_SF1_AxelBot_vs_CadeBot_s18001.replay.json` with `0` edits to `axel_bot.py`.)*

---

## 5. What I Would Build Differently for `sabre_v2`

1. **Counter-Beat Escape When Backed Near `-4.5 m` (Eliminate the `181t` Rear-Wall Pin):** Never gate Section 8 beats on `row >= 0.0` when `my_x < -4.2 m` or when retreating repeatedly against an `ARM_EXT` marcher (`opp_arm > 0.72`). Instead, execute a sharp `Beat` + forward step at `2.15–2.45 m` *before* reaching the `-5.55 m` rear-OOB stop so a passive extended poker can never walk us down to the end of the piste.
2. **Smooth `p_des` Tracking Without `+0.10` Floor Gaps vs. Flat Pokes:** `CadeBot`'s `12` `Attack` touches hit at `p2 = -0.07` while `AxelBot` sat at `p1 = +0.11` (above `-0.07` once `n3_y` crept past `+0.03`). Track `n3_y` continuously (`clamp(0.06 + 0.40 * n3_y, 0.01, 0.36)`) with a slightly wider `±0.11 rad` defensive micro-sweep when `my_fw == _ST_ENGARDE` and `opp_arm > 0.75`.
3. **Proactive Broken-Tempo Offense Mix (`> 10%` Lunge Rate):** Relying on `97.7% ARM_NEUT` / `2.0%` lunge ceded `100%` of exchange initiative in 15-touch DE. Mixing a broken-tempo beat-feint (`dist ~ 2.25 m` -> micro-pause -> Style 0/1 disengage lunge) every 3rd exchange forces extended-arm opponents onto the defensive instead of letting them dictate `5,428` ticks at our back line.
