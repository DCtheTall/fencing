# `sabre_v1` — 4-Fencer FIE Sabre Cup (Phase 7.1.3 Tunable ROM, 10-Segment Sabre)

- **Date:** 2026-12-03
- **Engine:** Phase 7.1.3 (`weapon="sabre"`, `blade_segments=10`, `OBS_DIM = 51`)
  - **Per-weapon tunable wrist ROM (`BladeParams::for_weapon`):** Sabre `1.45 rad` up (`83°`) / `1.05 rad` down (`60°`) / `1.30 rad` yaw (`74°`) > Foil `1.00 / 1.00 / 1.00 rad` > Épée `0.85 / 0.85 / 0.85 rad`.
  - **Smooth monotonic `sabre_upright` blend (`fencer.rs`):** `cut_drop = clamp((in_pitch + 0.75) / 0.75, 0, 1)` from upright en-garde (`in_pitch = 0.0`) down to horizontal/low cuts (`-0.75`), with full extended overhead wind-up (`in_pitch * 1.45`).
  - **Flatter `Quinte (4)` (`line_yaw_bias = -0.95 rad`)** + **firm-contact-only same-substep cut suppression** (`BladeBeat`, `GuardBlock`, or `BladeContact` with `intensity >= 0.45`; `120 ms` S2000 anti-whip-over after `ParryRiposte` intact).
- **Format:** 4 isolated pure-Python heuristic coach sub-agents (`Model="flash"`): `AxelBot`, `BrynBot`, `CadeBot`, `DaraBot`.
  - **Pre-Season:** 3 distinct Sabre tactical seeds, ≤ 10 web searches, ≤ 200 simulation bouts (`weapon="sabre", blade_segments=10`), full access to prior Épée, Foil, and `sabre_v0` code/postmortems, strict isolation within `python/bots/sabre_v1/`.
  - **Mid-Season Adjustment Breaks:** After **every round** (Breaks 1–2 in Pool, Pre-Semi Break 3, Pre-Final Break 4 for the 2 Finalists): ≤ 2 web searches, ≤ 25 simulation bouts, `.replay.json` match-tape scouting only.
  - **Structure:** 3-round Berger Pool (6 bouts, 5T + `1:00` Priority) → All 4 advance by FIE seeding (`V/M > Ind > TS`) to 15-touch DE Semifinals & Championship Final.

---

## Final Standings & DE Bracket

| Seed | Bot | Pool V/M | Pool Ind | Pool TS–TR | Final Finish | Postmortem |
| :---: | :--- | :---: | :---: | :---: | :--- | :--- |
| **#1** | `AxelBot` | `2/3 (0.67)` | `+4` | `14–10` | DE Semifinalist (`2–2`) | [axel_postmortem.md](postmortems/axel_postmortem.md) |
| **#2** | **`BrynBot`** | `2/3 (0.67)` | `-1` | `10–11` | **CHAMPION (`4–1`)** | [bryn_postmortem.md](postmortems/bryn_postmortem.md) |
| **#3** | `DaraBot` | `1/3 (0.33)` | `-1` | `9–10` | DE Semifinalist (`1–3`) | [dara_postmortem.md](postmortems/dara_postmortem.md) |
| **#4** | `CadeBot` | `1/3 (0.33)` | `-2` | `10–12` | **Runner-Up (`2–3`)** | [cade_postmortem.md](postmortems/cade_postmortem.md) |

### Direct Elimination (15 Touches + FIE Priority)
- **DE Semifinal 1 (`DE_SF1`):** #1 `AxelBot` 12–15 **#4 `CadeBot`** (`5428` ticks, `0` sim halts, `2.87 m` avg dist, `HASH VERIFIED`)
- **DE Semifinal 2 (`DE_SF2`):** **#2 `BrynBot` 15–14** #3 `DaraBot` (`5783` ticks, `1` sim halt, `2.82 m` avg dist, `HASH VERIFIED`)
- **Championship Final (`DE_FINAL`):** #4 `CadeBot` 2–15 **#2 `BrynBot`** (`4814` ticks, `1` sim halt, `2.87 m` avg dist, `HASH VERIFIED`)

---

## Pool Stage Results (Rounds 1–3)

| Round | Bout ID | P1 (Left) | Score | P2 (Right) | Winner | Ticks | Sim Halts | Avg Dist |
| :---: | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| R1 | `P_R1_B1` | `AxelBot` | `5–2` | `DaraBot` | **`AxelBot`** | `1147` | `0` | `2.47 m` |
| R1 | `P_R1_B2` | `BrynBot` | `5–2` | `CadeBot` | **`BrynBot`** | `1703` | `0` | `2.99 m` |
| R2 | `P_R2_B1` | `AxelBot` | `5–3` | `CadeBot` | **`AxelBot`** | `1434` | `0` | `2.78 m` |
| R2 | `P_R2_B2` | `DaraBot` | `5–0` | `BrynBot` | **`DaraBot`** | `912` | `0` | `2.81 m` |
| R3 | `P_R3_B1` | `AxelBot` | `4–5` | `BrynBot` | **`BrynBot`** | `1894` | `0` | `2.84 m` |
| R3 | `P_R3_B2` | `CadeBot` | `5–2` | `DaraBot` | **`CadeBot`** | `1341` | `0` | `2.54 m` |

---

## Replaying the Tournament

```bash
for stage in pool-r1 pool-r2 pool-r3 semis final; do
  PYTHONPATH=python .venv/bin/python python/bots/sabre_v1/run_sabre_v1.py --stage "$stage" --out-dir replays/sabre_v1 --render-mp4
done
```
