# Sabre Bots — `v3`

Bout-scale stamina physics (`~4×` slower drain/regen, `+10%` halt recovery), `TempoObserver` (`self.tempo`), `StaminaRecover`, and mid-season 60-pt stat tuning.

## Breaking Changes vs `v2.1`
- **Stamina Physics:** Halts now recover only **+10%** stamina (no 100% reset); drain and regen rates slowed ~4×.
- **SDK:** Added `TempoObserver` (`self.tempo`) and shared skills (`StaminaRecover`, `DefensiveParry`, `BeatPrep`, `CloseQuartersInfight`).

## Stat & Tactical Adjustments
- **PullShortBot** `(10, 8, 12, 13, 9, 8)` *(+2 trq, +1 eff, +1 reg)*: Added `StaminaRecover` + `opp_is_fatigued` explosive punish.
- **OffTheLineBot** `(7, 10, 15, 11, 9, 8)` *(+1 trq, +1 eff)*: Added `StaminaRecover` + `opp_is_fatigued` compound flank/mask punish.
- **SkyHookBot** `(8, 15, 10, 10, 9, 8)` *(+1 trq, +1 eff)*: Added `StaminaRecover` + `opp_is_fatigued` whip-over flank punish.
- **BoxParryBot** `(14, 9, 7, 11, 10, 9)` *(+1 eff)*: Added `StaminaRecover` + `opp_is_fatigued` heavy `BeatAttack`.

## Tournament Results
- **DE Podium:** Gold **BoxParryBot** (15–11) · Silver **OffTheLineBot** · Bronze **SkyHookBot** · 4th **PullShortBot**
- **Final 15-Touch Round-Robin (`replays/v3/sabre/`):** 1. BoxParryBot `6-0 (+42)` · 2. OffTheLineBot `2-4 (-5)` · 3. PullShortBot `2-4 (-12)` · 4. SkyHookBot `2-4 (-25)`
