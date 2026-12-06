# Épée Bots — `v3.2`

Score-aware Épée evolution focused on **avoiding double touches when trailing** and emptying the tank on La Belle (`14–14` / `4–4`).

## Breaking Changes vs `v3.1`
- **Observation Expansion (`OBS_DIM`: `64` → `67`):** Appended `my_score / 15.0`, `opp_score / 15.0`, and `score_limit / 15.0` (`obs[64..67]`), exposed in `ObservationView` as `my_score`, `opp_score`, `score_limit`, `touches_to_win`, `opp_touches_to_win`, `is_trailing`, and `is_la_belle`.

## Per-Bot Anti-Double & Score-Aware Adjustments
- **FlecheFlickerBot:** When trailing (`is_trailing` late/down ≥2), pulls short at `dist > 2.04 m` or executes `ParryRiposte` instead of trading counter-attack doubles; only flèches when `opp_arm_ext < 0.30`; skips `StaminaRecover` on La Belle.
- **HandSniperBot:** Pulls short cleanly at `dist > 2.18 m` when trailing to punish recovery for a single light, and prioritizes shallow `FRONT_ARM` snipes over body trades; skips `StaminaRecover` on La Belle.
- **PriseDeFerBot:** Uses tight `16/16`-torque `ParryRiposte` (`extend_on_parry=False`) against incoming attacks when trailing to lock out double touches; skips `StaminaRecover` on La Belle.
- **FootTouchBot:** Pulls short cleanly at `dist > 2.16 m` when trailing, targets `FRONT_ARM` on counter-hits, and requires `opp_arm_ext < 0.28` before diving to the foot; skips `StaminaRecover` on La Belle.

## Tournament Results
- **DE Podium:** Gold **PriseDeFerBot** (15–11; 15–14 SF2) · Silver **FlecheFlickerBot** (upset #1 FootTouchBot 15–11!) · Bronze **HandSniperBot** · 4th **FootTouchBot**
- **Final 15-Touch Round-Robin (`replays/v3_2/epee/`):** 1. PriseDeFerBot `4-2 (+17)` · 2. FootTouchBot `4-2 (+2)` · 3. HandSniperBot `3-3 (0)` · 4. FlecheFlickerBot `1-5 (-19)`
