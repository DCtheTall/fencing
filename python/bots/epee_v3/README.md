# Épée Bots — `v3`

Bout-scale stamina physics (`~4×` slower drain/regen, `+10%` halt recovery), new SDK `TempoObserver` (`self.tempo`) & `StaminaRecover`, and mid-season 60-pt stat fine-tuning.

## Breaking Changes vs `v2.1`
- **Stamina Physics:** Halts (valid touches & corps-à-corps) now recover only **+10%** stamina instead of resetting to 100%; drain and regen rates slowed ~4×.
- **SDK:** `FencerAgent` auto-updates `self.tempo` (`TempoObserver`); added `StaminaRecover`, `DefensiveParry`, `BeatPrep`, `CloseQuartersInfight`.

## Stat & Tactical Adjustments
- **FlecheFlickerBot** `(6, 13, 14, 9, 10, 8)` *(+3 eff)*: Added `StaminaRecover`, `Standard` spacing outside `2.28 m`, selective `Fleche` on `opp_is_fatigued`/`opp_is_stalling` when opponent arm relaxed.
- **HandSniperBot** `(12, 5, 10, 12, 10, 11)` *(+2 spd)*: Added `StaminaRecover` + French-grip reach snipe on `opp_is_fatigued`.
- **FootTouchBot** `(9, 7, 12, 13, 10, 9)` *(+1 eff)*: Added `StaminaRecover` + flat-footed toe-touch trigger on `opp_is_stalling`/`opp_is_fatigued`.
- **PriseDeFerBot** `(16, 5, 10, 8, 11, 10)` *(+1 reg)*: Added `StaminaRecover` + `BindTransport`/`BeatAttack` punish on `opp_is_fatigued`.

## Tournament Results
- **DE Podium:** Gold **PriseDeFerBot** (15–10) · Silver **FootTouchBot** (15–14 SF2) · Bronze **HandSniperBot** · 4th **FlecheFlickerBot**
- **Final 15-Touch Round-Robin (`replays/v3/epee/`):** 1. HandSniperBot `4-2 (+13)` · 2. FootTouchBot `4-2 (+7)` · 3. PriseDeFerBot `2-4 (-5)` · 4. FlecheFlickerBot `2-4 (-15)`
