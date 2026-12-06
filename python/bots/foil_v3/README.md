# Foil Bots — `v3`

Bout-scale stamina physics (`~4×` slower drain/regen, `+10%` halt recovery), `TempoObserver` (`self.tempo`), `StaminaRecover`, and mid-season stat tuning.

## Breaking Changes vs `v2.1`
- **Stamina Physics:** Valid touches, Foil off-target halts, and Corps-à-Corps halts now recover only **+10%** stamina (instead of 100% / 50%); drain and regen rates slowed ~4×.
- **SDK:** Added `TempoObserver` (`self.tempo`) and shared skills (`StaminaRecover`, `DefensiveParry`, `BeatPrep`, `CloseQuartersInfight`).

## Stat & Tactical Adjustments
- **DynamicFlickerBot** `(8, 13, 9, 10, 11, 9)` *(+2 eff, +2 reg)*: Added `StaminaRecover`, `BeatAttack`/`ParryRiposte` against `opp_is_rushing` when without RoW, and `Flick`/`Lunge` on `opp_is_fatigued`.
- **PointControlBot** `(13, 5, 9, 12, 11, 10)` *(+1 eff)*: Added `StaminaRecover` + `BeatAttack` punish on `opp_is_fatigued`.
- **AbsenceBaiterBot** `(10, 7, 12, 12, 10, 9)` *(+2 eff, +1 reg)*: Added `StaminaRecover` + `Fleche`/`Lunge` punish on `opp_is_fatigued`.
- **InFighterBot** `(8, 11, 7, 14, 11, 9)` *(+1 reg)*: Added `choose_pre_action_stance` (`Standard` when `< 0.55` stamina), `StaminaRecover`, and pocket collapse on `opp_is_fatigued`.

## Tournament Results
- **DE Podium:** Gold **AbsenceBaiterBot** (15–10 upset!) · Silver **InFighterBot** (15–14 SF1) · Bronze **DynamicFlickerBot** (15–14) · 4th **PointControlBot**
- **Final 15-Touch Round-Robin (`replays/v3/foil/`):** 1. InFighterBot `6-0 (+39)` · 2. DynamicFlickerBot `3-3 (-1)` · 3. PointControlBot `3-3 (-8)` · 4. AbsenceBaiterBot `0-6 (-30)`
