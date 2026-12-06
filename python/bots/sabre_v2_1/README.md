# Sabre Bots — `v2.1`

First sequential FIE tournament evolution (5-touch Poules → mid-season 1 web search + ≤16 sim bouts → 15-touch DE).

## Tournament Results
- **Poules (5-touch):** 1. BoxParryBot (5/6) · 2. PullShortBot (3/6) · 3. OffTheLineBot (2/6) · 4. SkyHookBot (2/6)
- **DE Podium (15-touch):** Gold **BoxParryBot** (15–7) · Silver **OffTheLineBot** · Bronze **SkyHookBot** (15–12) · 4th **PullShortBot**
- **Final 15-Touch Round-Robin (`replays/v2_1/sabre/`):** 1. BoxParryBot `5-1 (+48)` · 2. SkyHookBot `4-2 (-13)` · 3. OffTheLineBot `2-4 (-14)` · 4. PullShortBot `1-5 (-21)`

## Per-Bot Adjustments
- **SkyHookBot:** Added `BeatAttack` vs waiting guards (`blade_gap_m < 0.32`), reactive compound `SabreCut(FLANK, feint_high=True)` vs high guards (`opp_tip_y > 1.35`), and tighter strike measure (`2.24 m`).
- **OffTheLineBot:** Tightened 4m-box strike measure (`2.32 m`) plus `BeatAttack` and reactive `feint_high=True` flank cuts to break box-parry defenders.
- **PullShortBot:** Widened `counter_time_flank` (`feint_high=True`) trigger to `2.26 m` and increased `CheckStep` distance brakes.
- **BoxParryBot:** Extended `ParryRiposte` patience (`dist < 2.42 m`, `max_parry_ticks=15`) to catch the end of compound feints, and widened `indirect_flank` to `2.24 m`.

## Breaking Changes
- None vs `v2`.
