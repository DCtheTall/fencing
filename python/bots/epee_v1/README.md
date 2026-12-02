# `epee_v1` — 4-Fencer FIE Épée Cup (10-Segment v1 Physics)

First competitive tournament run on the **v1 breaking physics engine**:
- **Blade segments:** `blade_segments = 10` (up from `4` in `epee_v0.0` / `epee_v0.1`)
- **Smooth blade-on-blade contact:** Exact-Jacobian `effective_inv_mass`, `dt`-integrated arm bind drive, single primary contact per substep
- **FIE rules:** Non-incrementing double touch at `score_limit - 1` (`4–4` / `14–14`) and Priority Minute, plus `±7.0 m` rear piste-boundary touch penalties

## Format & Coach Compute Budgets
- 4 isolated pure-Python heuristic coaches (`HeliosBot`, `SeleneBot`, `OrionBot`, `NyxBot`), zero ML/RL.
- **Pre-season budget:** 3 tactical seeds, ≤ 10 web searches, ≤ 200 simulation bouts (`blade_segments=10`).
- **Per-round adjustment breaks (after every round):** ≤ 2 web searches, ≤ 25 simulation bouts, `.replay.json` match-tape scouting only (opponent `.py` code strictly off-limits).
- **Structure:** 4-fencer 5-touch FIE Pool (3 rounds = 6 bouts) → FIE Seeding (`V/M > Ind > TS`) → 15-touch DE Semifinals & Championship Final.

## Final Pool Seeding (`V/M > Ind > TS`)

| Seed | Bot | V/M | Ind | TS | TR | DE Finish |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| #1 | `HeliosBot` | 3/3 (1.00) | +3 | 15 | 12 | Semifinalist |
| #2 | **`SeleneBot`** | 2/3 (0.67) | +3 | 14 | 11 | **CHAMPION** |
| #3 | `NyxBot` | 1/3 (0.33) | +1 | 11 | 10 | Semifinalist |
| #4 | `OrionBot` | 0/3 (0.00) | -7 | 8 | 15 | **Runner-Up** |

## Direct Elimination (15 Touches + FIE Priority)
- **Semifinal 1 (`DE_SF1`):** #1 `HeliosBot` 2–3 **#4 `OrionBot`** (`11048 ticks`)
- **Semifinal 2 (`DE_SF2`):** **#2 `SeleneBot`** 15–14 #3 `NyxBot` (`3372 ticks`)
- **Championship Final (`DE_FINAL`):** #4 `OrionBot` 13–15 **#2 `SeleneBot`** (`3059 ticks`, `HASH VERIFIED`)

## Coach Postmortems (including Phase 7 Foil AI Lessons)
- [SeleneBot — Champion](postmortems/selene_postmortem.md)
- [OrionBot — Runner-Up](postmortems/orion_postmortem.md)
- [HeliosBot — #1 Pool Seed / Semifinalist](postmortems/helios_postmortem.md)
- [NyxBot — Semifinalist](postmortems/nyx_postmortem.md)

## Reproducing
```bash
PYTHONPATH=python .venv/bin/python python/bots/epee_v1/run_epee_v1.py --stage pool-r1 --out-dir replays/epee_v1 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/epee_v1/run_epee_v1.py --stage pool-r2 --out-dir replays/epee_v1 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/epee_v1/run_epee_v1.py --stage pool-r3 --out-dir replays/epee_v1 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/epee_v1/run_epee_v1.py --stage semis   --out-dir replays/epee_v1 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/epee_v1/run_epee_v1.py --stage final   --out-dir replays/epee_v1 --render-mp4
```
