# Foil Bots — `v3.2`

Score-aware Foil pacing using absolute scores & `score_limit` for La Belle (`14–14` / `4–4`) full commitment, late-bout urgency when trailing, and safer stamina recovery when leading.

## Breaking Changes vs `v3.1`
- **Observation Expansion (`OBS_DIM`: `64` → `67`):** Added `my_score`, `opp_score`, `score_limit`, `touches_to_win`, `opp_touches_to_win`, `is_trailing`, and `is_la_belle`.

## Per-Bot Score-Aware Adjustments
- **All 4 Foil Bots (`PointControlBot`, `DynamicFlickerBot`, `InFighterBot`, `AbsenceBaiterBot`):**
  - Skip `StaminaRecover` on `is_la_belle` or match point (`opp_touches_to_win <= 1`) to empty the tank on deciding touches.
  - Trigger `StaminaRecover` earlier (`0.48–0.50`) when leading by `>= 3` touches to protect the lead with fresh legs.
  - Drop neutral hesitation delays (`_delay_ticks = 0` / `_bait_ticks = 0`) when trailing late (`opp_touches_to_win <= 4`) or on La Belle to seize priority decisively.

## Tournament Results
- **DE Podium:** Gold **InFighterBot** (15–7; 227s SF2) · Silver **DynamicFlickerBot** (upset #1 PointControlBot 15–7!) · Bronze **AbsenceBaiterBot** · 4th **PointControlBot**
- **Final 15-Touch Round-Robin (`replays/v3_2/foil/`):** 1. InFighterBot `5-1 (+22)` · 2. PointControlBot `3-3 (+4)` · 3. AbsenceBaiterBot `3-3 (-3)` · 4. DynamicFlickerBot `1-5 (-23)`
