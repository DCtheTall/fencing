# Sabre Bots — `v3.2`

Score-aware Sabre pacing using absolute scores & `score_limit` for La Belle (`14–14` / `4–4`) full-commitment box bursts and lead protection.

## Breaking Changes vs `v3.1`
- **Observation Expansion (`OBS_DIM`: `64` → `67`):** Added `my_score`, `opp_score`, `score_limit`, `touches_to_win`, `opp_touches_to_win`, `is_trailing`, and `is_la_belle`.

## Per-Bot Score-Aware Adjustments
- **All 4 Sabre Bots (`OffTheLineBot`, `PullShortBot`, `BoxParryBot`, `SkyHookBot`):**
  - Skip `StaminaRecover` on `is_la_belle` or match point (`opp_touches_to_win <= 1`).
  - Recover stamina earlier (`0.42–0.44`) when leading by `>= 3` touches.
  - Zero-hesitation full-commitment cuts (`_march_delay = 0`, immediate `SabreCut` / `BeatAttack`) when trailing late (`opp_touches_to_win <= 3`) or on La Belle.

## Tournament Results
- **DE Podium:** Gold **BoxParryBot** (15–9) · Silver **OffTheLineBot** · Bronze **SkyHookBot** · 4th **PullShortBot**
- **Final 15-Touch Round-Robin (`replays/v3_2/sabre/`):** 1. BoxParryBot `5-1 (+35)` · 2. OffTheLineBot `4-2 (+20)` · 3. SkyHookBot `3-3 (-16)` · 4. PullShortBot `0-6 (-39)`
