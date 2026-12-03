# `sabre_v0` — Inaugural 6-Fencer FIE Sabre Cup (Phase 7.1.2, 10-Segment Sabre)

- **Date:** 2026-12-03
- **Engine:** Phase 7.1.2 (`weapon="sabre"`, `blade_segments=10`, `OBS_DIM = 51`)
  - FIE Sabre Right-of-Way (`60 ms` simultaneous window, `160 ms` hesitation, `120 ms` S2000 anti-whip-over after `ParryRiposte`, `0.150 s` / `>= 2.80 m` out-of-measure `PointInLine`)
  - Above-waist cutting + point-thrust targeting (`Mask | Torso | Arm`, `v_normal >= 0.95 m/s`, `170 ms` lockout; leg hits ignored without halt)
  - Offensive `FootworkCmd::Fleche` banned (sanitized to `Idle`)
  - `GuardLine::Quinte = 4` (`5 Quinte` overhead head parry) + directional blade-locked knuckle-bow / finger-guard capsule + upright Sabre en-garde posture (`~73°` perpendicular to ground in neutral `Quarte`/`Sixte`) + sideways-flex anisotropic blade (`k_pitch=1.75x, zeta_pitch=1.55x` vs `k_yaw=0.95x, zeta_yaw=0.72x`)
- **Format:** 6 isolated pure-Python heuristic coach sub-agents (`Model="flash"`): `NeraBot`, `RazeBot`, `MakoBot`, `KoraBot`, `ValkBot`, `ZephBot`.
  - **Pre-Season:** 3 distinct Sabre tactical seeds, ≤ 10 web searches, ≤ 200 simulation bouts (`weapon="sabre", blade_segments=10`), full access to prior Épée & Foil bots/results/postmortems, strict isolation within `python/bots/sabre_v0/`.
  - **Mid-Season Adjustment Breaks:** After **every round** (Breaks 1–4 in Pool, Pre-Semi Break 5 for Top 4, Pre-Final Break 6 for the 2 Finalists): ≤ 2 web searches, ≤ 25 simulation bouts, `.replay.json` match-tape scouting only (opponent `sabre_v0/*.py` strictly off-limits).
  - **Structure:** 5-round Berger Round-Robin Pool (15 bouts, 5 touches, `3:00` + `1:00` Priority) → Top 4 advance to 15-touch DE Semifinals (`#1 vs #4`, `#2 vs #3`) & Championship Final.

---

## Final Standings & DE Bracket

| Seed | Bot | Pool V/M | Pool Ind | Pool TS–TR | Final Finish | Postmortem |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **#1** | **`NeraBot`** | `4/5 (0.80)` | `+13` | `23–10` | **CHAMPION (`6–1`)** | [nera_postmortem.md](postmortems/nera_postmortem.md) |
| **#2** | **`RazeBot`** | `4/5 (0.80)` | `+9` | `24–15` | **Runner-Up (`5–2`)** | [raze_postmortem.md](postmortems/raze_postmortem.md) |
| **#3** | **`MakoBot`** | `4/5 (0.80)` | `+3` | `21–18` | DE Semifinalist (`4–2`) | [mako_postmortem.md](postmortems/mako_postmortem.md) |
| **#4** | **`KoraBot`** | `2/5 (0.40)` | `-1` | `19–20` | DE Semifinalist (`2–4`) | [kora_postmortem.md](postmortems/kora_postmortem.md) |
| **#5** | **`ValkBot`** | `1/5 (0.20)` | `-11` | `12–23` | Pool Stage (`1–4`) | [valk_postmortem.md](postmortems/valk_postmortem.md) |
| **#6** | **`ZephBot`** | `0/5 (0.00)` | `-13` | `12–25` | Pool Stage (`0–5`) | [zeph_postmortem.md](postmortems/zeph_postmortem.md) |

### Direct Elimination (15 Touches + FIE Priority)
- **DE Semifinal 1 (`DE_SF1`):** **#1 `NeraBot` 15–2** #4 `KoraBot` (`2147` ticks, `0` sim halts, `2.34 m` avg dist, `HASH VERIFIED`)
- **DE Semifinal 2 (`DE_SF2`):** **#2 `RazeBot` 15–11** #3 `MakoBot` (`3850` ticks, `0` sim halts, `2.25 m` avg dist, `HASH VERIFIED`)
- **Championship Final (`DE_FINAL`):** **#1 `NeraBot` 15–8** #2 `RazeBot` (`3781` ticks, `0` sim halts, `2.34 m` avg dist, `HASH VERIFIED`)

---

## Pool Stage Results (Rounds 1–5)

| Round | Bout ID | P1 (Left) | Score | P2 (Right) | Winner | Ticks | Sim Halts | Avg Dist |
| :---: | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| R1 | `P_R1_B1` | `RazeBot` | `5–3` | `NeraBot` | **`RazeBot`** | `1273` | `0` | `2.42 m` |
| R1 | `P_R1_B2` | `ValkBot` | `2–5` | `MakoBot` | **`MakoBot`** | `875` | `0` | `2.32 m` |
| R1 | `P_R1_B3` | `ZephBot` | `3–5` | `KoraBot` | **`KoraBot`** | `2435` | `0` | `2.53 m` |
| R2 | `P_R2_B1` | `RazeBot` | `4–5` | `MakoBot` | **`MakoBot`** | `1233` | `0` | `2.34 m` |
| R2 | `P_R2_B2` | `NeraBot` | `5–1` | `KoraBot` | **`NeraBot`** | `665` | `0` | `2.34 m` |
| R2 | `P_R2_B3` | `ValkBot` | `5–3` | `ZephBot` | **`ValkBot`** | `1070` | `0` | `2.35 m` |
| R3 | `P_R3_B1` | `RazeBot` | `5–4` | `KoraBot` | **`RazeBot`** | `1351` | `0` | `2.33 m` |
| R3 | `P_R3_B2` | `MakoBot` | `5–3` | `ZephBot` | **`MakoBot`** | `1279` | `0` | `2.57 m` |
| R3 | `P_R3_B3` | `NeraBot` | `5–1` | `ValkBot` | **`NeraBot`** | `705` | `0` | `2.36 m` |
| R4 | `P_R4_B1` | `RazeBot` | `5–1` | `ZephBot` | **`RazeBot`** | `1052` | `0` | `2.49 m` |
| R4 | `P_R4_B2` | `KoraBot` | `5–2` | `ValkBot` | **`KoraBot`** | `962` | `1` | `2.43 m` |
| R4 | `P_R4_B3` | `MakoBot` | `1–5` | `NeraBot` | **`NeraBot`** | `748` | `0` | `2.32 m` |
| R5 | `P_R5_B1` | `RazeBot` | `5–2` | `ValkBot` | **`RazeBot`** | `921` | `1` | `2.29 m` |
| R5 | `P_R5_B2` | `ZephBot` | `2–5` | `NeraBot` | **`NeraBot`** | `1353` | `0` | `2.63 m` |
| R5 | `P_R5_B3` | `KoraBot` | `4–5` | `MakoBot` | **`MakoBot`** | `1177` | `0` | `2.28 m` |

---

## Key Sabre Meta & Coaching Takeaways

1. **Near-Zero Simultaneous Halts (`2` across 18 bouts, `0` in DE):** Every coach engineered staggered box cadences (`4 m` off-the-line) and clean Right-of-Way phase transitions (`obs[48]`), producing only **2 simultaneous halts across 189 total touches** (`0` across all 83 DE touches).
2. **`NeraBot`'s Break 1–2 Breakthrough & Zero-Regression Discipline:** After losing Round 1 (`3–5`) to `RazeBot`, Coach Nera installed a 2-tier chest-height parry + outer-measure counter-beat (Break 1) and continuous `sweep_prog` whip cuts + `<= 2.10 m` anti-fall-short lunge gate (Break 2), then held zero-regression discipline across Breaks 3–6 to rattle off **6 straight wins (`50–15` combined touches)** — including three straight `5–1` pool wins, a `15–2` semifinal over `KoraBot`, and a `15–8` Championship Final revenge win over `RazeBot`.
3. **Sabre Upright En-Garde & Cut-Velocity Physics (`sabre_upright`, `v_normal >= 0.95 m/s`):**
   - Holding a static target wrist angle during a lunge stalls angular velocity (`v_normal -> 0`), causing cut misses during the `170 ms` lockout window; both `NeraBot` (Break 2) and `MakoBot` (Break 4) gained massive conversion leaps by switching to continuous multi-tick wrist sweeps.
   - Upright neutral `Quarte`/`Sixte` (`~73°`) must be actively pitch-compensated (`in_pitch ≈ -0.41..-0.47`) to parry horizontal chest/flank cuts; leaving `Quarte` upright (`+1.24 rad`) or dropping too low (`-0.22..-0.40 rad` / false `Septime` drops) immediately leaked touches over the guard.
4. **5-Line `Quinte (4)` Discipline:** Over-triggering `Quinte` (`49.8%` in R1 for `ZephBot`, or `8`-tick holds for `MakoBot`) exposed open flank/chest under-cuts, while failing to center `Quinte`'s `-0.85 rad` yaw bias before lunging caused sideways riposte misses (`ValkBot`). Compact `2–4` tick `Quinte` latches (`RazeBot`, `MakoBot`) gave the best overhead head-cut protection without leaving the flank open.
5. **Replaying the Tournament:** All 18 `.replay.json` + `1280×720` 60 FPS `.mp4` videos are generated via:
   ```bash
   for stage in pool-r1 pool-r2 pool-r3 pool-r4 pool-r5 semis final; do
     PYTHONPATH=python .venv/bin/python python/bots/sabre_v0/run_sabre_v0.py --stage "$stage" --out-dir replays/sabre_v0 --render-mp4
   done
   ```
