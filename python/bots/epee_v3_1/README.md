# Épée Bots — `v3.1`

Tuned stamina drain into the competitive sweet spot with explosive lunge/flèche burst costs and ~2.2× higher active drain while keeping slow regen & +10% halt recovery.

## Breaking Changes vs `v3`
- **Stamina Burst Costs:** Launching a `Lunge` immediately costs `-5.5%` stamina and a `Fleche` costs `-9.5%` (scaled by `stamina_burn_mult`); active footwork/lunge drain raised ~2.2× so unpaced 15-touch bouts genuinely approach/cross the 35% fatigue cliff.

## Stat & Tactical Adjustments
- **FlecheFlickerBot** `(6, 13, 13, 9, 11, 8)` *(+1 eff)*: Earlier `StaminaRecover` (`< 0.42`), gated `Fleche` at `my_stamina > 0.50`.
- **HandSniperBot** `(12, 5, 10, 11, 11, 11)` *(+1 eff)*: Energy-saving `Stance.HIGH` neutral guard outside `2.38 m` + `StaminaRecover(stance=HIGH)` at `< 0.42`.
- **FootTouchBot** `(9, 7, 12, 13, 10, 9)`: Earlier `StaminaRecover(stance=HIGH)` at `< 0.42` + compact `0.82` toe-lunge depth.
- **PriseDeFerBot** `(16, 5, 10, 8, 11, 10)`: `choose_pre_action_stance` drops to `Standard` when `< 0.60` stamina + `StaminaRecover(stance=HIGH)` at `< 0.42`.

## Tournament Results
- **DE Podium:** Gold **PriseDeFerBot** (15–13) · Silver **HandSniperBot** (15–14 SF2) · Bronze **FootTouchBot** (15–14) · 4th **FlecheFlickerBot**
- **Final 15-Touch Round-Robin (`replays/v3_1/epee/`):** 1. HandSniperBot `5-1 (+15)` · 2. FootTouchBot `4-2 (+11)` · 3. PriseDeFerBot `2-4 (-9)` · 4. FlecheFlickerBot `1-5 (-17)`
