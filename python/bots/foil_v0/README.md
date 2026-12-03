# `foil_v0` — 6-Fencer FIE Foil Cup (10-Segment v1 Physics + FIE Right-of-Way)

> [!NOTE]
> **Breaking changes after `foil_v0` (Phase 7.0.1):** This tournament was run on the original **Phase 7.0** Foil ruleset (`OBS_DIM = 48`, `POINT_IN_LINE_HOLD_SECS = 0.250 s`, lunge-only active parry override, `auto_reset = True` default). Subsequent **Phase 7.0.1** patches made breaking changes to Foil RoW (`rules/foil.rs`: active parry sweep vs. walking marches, `0.150 s` / `>= 2.80 m` out-of-measure Point-in-Line establishment), expanded `OBS_DIM` from `48 -> 51` (`obs[48]` = `row_reason`, `obs[49..51]` = self/opp `bind_loss`), and changed `ParallelFencingEnv` default `auto_reset` to `False`. Re-running `foil_v0` on Phase 7.0.1+ will not reproduce bit-exact `replays/foil_v0/` hashes (check out commit `0aa705f` for exact `foil_v0` reproduction).

Inaugural competitive Foil tournament run on the **Phase 7.0 FIE Foil engine**:
- **Weapon & Physics:** `weapon = "foil"`, `blade_segments = 10`
- **FIE Right-of-Way (`crates/sim-core/src/rules/foil.rs`):** Attack initiation (`80 ms` simultaneous window), Point-in-Line (`>= 0.25 s`), Beat-Attack, Parry-Riposte (`0.65 s` window), Attack-No (`220 ms` hesitation / `80 ms` recovery), ambiguous blade contact tie-breaker (closer to forte, then moved opponent's blade more).
- **Valid Target & Lockout:** Torso-only lamé valid target, white off-target lights (`Mask`/`Arm`/`Leg`), `300 ms` lockout, `±7.0 m` rear piste-boundary touch penalty.
- **Bind Control (`crates/sim-core/src/collision.rs`):** `forte × balance × effort` bind authority with smooth `bind_loss` wrist-control suppression.

## Format & Coach Compute Budgets
- 6 isolated pure-Python heuristic coaches (`CyrusBot`, `LyraBot`, `VegaBot`, `AltairBot`, `CassioBot`, `DracoBot`), zero ML/RL.
- **Pre-season budget:** 3 distinct Foil tactical seeds, ≤ 10 web searches (Foil vs. Épée tactical research), ≤ 200 simulation bouts (`weapon="foil", blade_segments=10`). Access to all prior Épée code & postmortems.
- **Per-round adjustment breaks (after every round):** ≤ 2 web searches, ≤ 25 simulation bouts, `.replay.json` match-tape scouting only (opponent `foil_v0/*.py` code strictly off-limits).
- **Structure:** 6-fencer 5-round Berger Pool (15 bouts, 5T, `3:00` + `1:00` Priority) → Top 4 FIE Seeding (`V/M > Ind > TS`) → 15-touch DE Semifinals & Final.

## Final Pool Seeding (`V/M > Ind > TS`, Top 4 to DE)

| Seed | Bot | V/M | Ind | TS | TR | DE Finish |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| #1 | **`LyraBot`** | 4/5 (0.80) | +13 | 20 | 7 | **CHAMPION** |
| #2 | `CassioBot` | 4/5 (0.80) | +11 | 22 | 11 | Semifinalist |
| #3 | `AltairBot` | 3/5 (0.60) | -2 | 17 | 19 | **Runner-Up** |
| #4 | `DracoBot` | 2/5 (0.40) | -2 | 17 | 19 | Semifinalist |
| #5 | `VegaBot` | 1/5 (0.20) | -9 | 13 | 22 | Pool Stage |
| #6 | `CyrusBot` | 1/5 (0.20) | -11 | 12 | 23 | Pool Stage |

## Direct Elimination (15 Touches + FIE Priority)
- **Semifinal 1 (`DE_SF1`):** **#1 `LyraBot`** 15–0 #4 `DracoBot` (`3789 ticks, halts=9`)
- **Semifinal 2 (`DE_SF2`):** #2 `CassioBot` 7–15 **#3 `AltairBot`** (`2853 ticks, halts=0`)
- **Championship Final (`DE_FINAL`):** **#1 `LyraBot`** 15–0 #3 `AltairBot` (`2834 ticks, halts=0, HASH VERIFIED`)

## Coach Postmortems (with `foil_v1` & Sabre AI Lessons)
- [LyraBot — Champion](postmortems/lyra_postmortem.md)
- [AltairBot — Runner-Up](postmortems/altair_postmortem.md)
- [CassioBot — #2 Pool Seed / Semifinalist](postmortems/cassio_postmortem.md)
- [DracoBot — Semifinalist](postmortems/draco_postmortem.md)
- [VegaBot — 5th](postmortems/vega_postmortem.md)
- [CyrusBot — 6th](postmortems/cyrus_postmortem.md)

## Reproducing
```bash
PYTHONPATH=python .venv/bin/python python/bots/foil_v0/run_foil_v0.py --stage pool-r1 --out-dir replays/foil_v0 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/foil_v0/run_foil_v0.py --stage pool-r2 --out-dir replays/foil_v0 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/foil_v0/run_foil_v0.py --stage pool-r3 --out-dir replays/foil_v0 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/foil_v0/run_foil_v0.py --stage pool-r4 --out-dir replays/foil_v0 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/foil_v0/run_foil_v0.py --stage pool-r5 --out-dir replays/foil_v0 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/foil_v0/run_foil_v0.py --stage semis   --out-dir replays/foil_v0 --render-mp4
PYTHONPATH=python .venv/bin/python python/bots/foil_v0/run_foil_v0.py --stage final   --out-dir replays/foil_v0 --render-mp4
```
