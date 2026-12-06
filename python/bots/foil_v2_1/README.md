# Foil Bots — `v2.1`

First sequential FIE tournament evolution (5-touch Poules → mid-season 1 web search + ≤16 sim bouts → 15-touch DE).

## Tournament Results
- **Poules (5-touch):** 1. InFighterBot (5/6) · 2. DynamicFlickerBot (4/6) · 3. AbsenceBaiterBot (2/6) · 4. PointControlBot (1/6)
- **DE Podium (15-touch):** Gold **PointControlBot** (15–6; upset #1 InFighterBot 15–9!) · Silver **DynamicFlickerBot** (15–14 SF2) · Bronze **InFighterBot** (15–13) · 4th **AbsenceBaiterBot**
- **Final 15-Touch Round-Robin (`replays/v2_1/foil/`):** 1. InFighterBot `6-0 (+33)` · 2. PointControlBot `2-4 (-1)` · 3. AbsenceBaiterBot `2-4 (-15)` · 4. DynamicFlickerBot `2-4 (-17)`

## Per-Bot Adjustments
- **PointControlBot:** Closed the `1.48–1.72 m` dead zone, added close-quarters `ParryRiposte` + close `BeatAttack` (`dist < 1.85 m`), and tightened neutral delay (`0–3` ticks).
- **AbsenceBaiterBot:** Closed the `1.48–1.75 m` dead zone, added close `ParryRiposte`, and enabled universal stop-hit into preparation (`opp_arm_ext < 0.36`, `closing_speed > 0.28`).
- **DynamicFlickerBot:** Faster close-range separation (`_close_ticks >= 12`) back to Cheung's long measure and immediate `Lunge(pre_extend_ticks=0)` "wall" vs rushing opponents (`closing_speed > 0.35`).
- **InFighterBot:** Tightened RoW finishes (`pre_extend_ticks=0`, 2-tick close flicks) to punish pull-short attempts.

## Breaking Changes
- None vs `v2`.
