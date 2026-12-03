# `foil_v1` — 4-Fencer FIE Foil Cup (Phase 7.0.1 Breaking Rules + `Model="flash"` Coaches)

Second-generation competitive Foil tournament run on the **Phase 7.0.1 FIE Foil engine** (`weapon = "foil"`, `blade_segments = 10`), featuring 4 isolated pure-Python heuristic coaches running on `Model="flash"` with full access to all prior Épée and `foil_v0` code & postmortems:

### Phase 7.0.1 Breaking Changes Tested in `foil_v1`
- **Walking-march parryability (`rules/foil.rs`):** Active defender parry sweeps (`d_u <= 0.68 && d_u <= a_u + 0.06` with crisp impact, active sweep speed, or displacement) now earn `ParryRiposte` against marching attackers (`StepReach`/`StepClose`), breaking `foil_v0`'s non-lunging walking-march dominance.
- **Out-of-measure `PointInLine` (`rules/foil.rs`):** `POINT_IN_LINE_HOLD_SECS` tuned to `0.150 s`, and defenders at `>= 2.80 m` can establish `PointInLine` even against tick-1 marchers, forcing genuine `BeatAttack` preparations.
- **Expanded Telemetry (`obs.rs`, `sim-py`):** `OBS_DIM` expanded `48 -> 51` (`obs[48]` = normalized `row_reason`, `obs[49]` = self `bind_loss`, `obs[50]` = opp `bind_loss`), plus vectorized `info["row_owner"]`, `info["row_reason"]`, `info["bind_loss"]`, and safer `auto_reset=False` default.
- **Priority Minute En-Garde Halt (`sim.rs`, added during R1 replay):** Tied regulation expiry now pauses for a `60`-tick (`1.0 s`) `PRIORITY (P1/P2) — EN GARDE` halt before resetting to `±2.0 m` `Fence`.

## Format & Coach Compute Budgets
- 4 isolated pure-Python heuristic coaches (`IrisBot`, `SoraBot`, `TaroBot`, `KaelBot`) on `Model="flash"`, zero ML/RL.
- **Pre-season budget:** 3 distinct Foil tactical seeds, ≤ 10 web searches, ≤ 200 simulation bouts (`weapon="foil", blade_segments=10`). Full access to all prior Épée and `foil_v0` code & postmortems.
- **Per-round adjustment breaks (after every round):** ≤ 2 web searches, ≤ 25 simulation bouts, `.replay.json` match-tape scouting only (opponent `foil_v1/*.py` code strictly off-limits).
- **Structure:** 4-fencer 3-round FIE Pool (6 bouts, 5T, `3:00` + `1:00` Priority) → All 4 advance by FIE Seeding (`V/M > Ind > TS`) → 15-touch DE Semifinals & Final.

## Final Pool Seeding (`V/M > Ind > TS`, All 4 to DE)

| Seed | Bot | V/M | Ind | TS | TR | DE Finish |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| #1 | **`IrisBot`** | 2/3 (0.67) | +4 | 14 | 10 | **CHAMPION** |
| #2 | `SoraBot` | 2/3 (0.67) | -1 | 12 | 13 | **Runner-Up** |
| #3 | `TaroBot` | 1/3 (0.33) | 0 | 10 | 10 | Semifinalist |
| #4 | `KaelBot` | 1/3 (0.33) | -3 | 9 | 12 | Semifinalist |

### Pool Results
- **Round 1:** `SoraBot` 2–5 **`KaelBot`** (`988` ticks, `0` halts) | **`IrisBot`** 5–1 `TaroBot` *(replayed after 1.0s Priority En-Garde Halt rule fix; `2164` ticks, `7` halts)*
- **Round 2:** **`SoraBot`** 5–4 `IrisBot` (`1448` ticks, `0` halts) | `KaelBot` 0–5 **`TaroBot`** (`660` ticks, `0` halts)
- **Round 3:** **`SoraBot`** 5–4 `TaroBot` (`1793` ticks, `1` halt) | `KaelBot` 4–5 **`IrisBot`** (`2150` ticks, `7` halts)

## Direct Elimination (15 Touches + FIE Priority)
- **Semifinal 1 (`DE_SF1`):** **#1 `IrisBot`** 15–5 #4 `KaelBot` (`3175` ticks, `0` halts, `HASH VERIFIED`)
- **Semifinal 2 (`DE_SF2`):** **#2 `SoraBot`** 15–1 #3 `TaroBot` (`2761` ticks, `0` halts, `HASH VERIFIED`)
- **Championship Final (`DE_FINAL`):** **#1 `IrisBot`** 15–4 #2 `SoraBot` (`3703` ticks, `3` halts, `HASH VERIFIED`)

## Coach Postmortems (with `foil_v2` & Sabre AI Lessons)
- [IrisBot — Champion](postmortems/iris_postmortem.md)
- [SoraBot — Runner-Up](postmortems/sora_postmortem.md)
- [TaroBot — Semifinalist](postmortems/taro_postmortem.md)
- [KaelBot — Semifinalist](postmortems/kael_postmortem.md)

## Reproducing
```bash
PYTHONPATH=python .venv/bin/python python/bots/foil_v1/run_foil_v1.py --stage pool-r1 --out-dir replays/foil_v1 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/foil_v1/run_foil_v1.py --stage pool-r2 --out-dir replays/foil_v1 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/foil_v1/run_foil_v1.py --stage pool-r3 --out-dir replays/foil_v1 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/foil_v1/run_foil_v1.py --stage semis   --out-dir replays/foil_v1 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/foil_v1/run_foil_v1.py --stage final   --out-dir replays/foil_v1 --render-mp4
```
