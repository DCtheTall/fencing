# Épée Bots — `v2.1`

First sequential FIE tournament evolution (5-touch Poules → mid-season 1 web search + ≤16 sim bouts → 15-touch DE).

## Tournament Results
- **Poules (5-touch):** 1. PriseDeFerBot (4/6) · 2. FootTouchBot (4/6) · 3. HandSniperBot (3/6) · 4. FlecheFlickerBot (1/6)
- **DE Podium (15-touch):** Gold **PriseDeFerBot** (15–12) · Silver **FootTouchBot** · Bronze **HandSniperBot** (15–8) · 4th **FlecheFlickerBot**
- **Final 15-Touch Round-Robin (`replays/v2_1/epee/`):** 1. FootTouchBot `5-1 (+12)` · 2. HandSniperBot `4-2 (-1)` · 3. PriseDeFerBot `2-4 (-1)` · 4. FlecheFlickerBot `1-5 (-10)`

## Per-Bot Adjustments
- **FlecheFlickerBot:** Active close-range ducking flank counter-hit; immediate high `FRONT_ARM`/`CHEST` counter vs low dives (`opp_tip_y < 0.78`); shorter `broken_time_fleche` freeze (`2–4` ticks) + `match_line` opposition.
- **HandSniperBot:** Pull-foot-back + high counter-attack vs low foot dives (`opp_tip_y < 0.78`); French-grip yield into `Disengage` or zero-pre-extend `FRONT_ARM` half-lunge when `blade_gap_m < 0.18`.
- **FootTouchBot:** Dedicated early stop-hit (`lead_ticks=3.0`) against rushing flèches (`opp_footwork_code == 7` / `closing_speed_mps > 0.70`), especially RvL.
- **PriseDeFerBot:** Immediate high-line counter-opposition when opponent dips tip below `0.78 m` for a foot touch.

## Breaking Changes
- None vs `v2` (same stamina physics and `OBS_DIM = 64`).
