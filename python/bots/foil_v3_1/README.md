# Foil Bots — `v3.1`

Burst-cost stamina physics (`-5.5%` lunge, `-9.5%` flèche, ~2.2× active drain) making 15-touch Foil bouts true endurance battles where unpaced bots hit `0%` stamina.

## Breaking Changes vs `v3`
- **Stamina Burst Costs:** Lunges (`-5.5%`) and flèches (`-9.5%`) immediately deduct stamina; active footwork drain raised ~2.2× while keeping slow idle regen and +10% halt recovery.

## Stat & Tactical Adjustments
- **AbsenceBaiterBot** `(10, 6, 11, 11, 12, 10)` *(+2 eff, +1 reg)*: `Stance.HIGH` neutral recovery outside `2.34 m`, `StaminaRecover(stance=HIGH)` at `< 0.44`, gated `Fleche` at `> 0.56` stamina. (Surged from `0/6` in Poules to `4-2` in final 15-touch replays!)
- **PointControlBot** `(13, 5, 9, 11, 12, 10)` *(+1 eff)*: `Stance.HIGH` recovery + low-energy non-lunging `BeatAttack(lunge=(dist > 1.94))` on fatigued opponents.
- **DynamicFlickerBot** `(8, 12, 9, 10, 11, 10)` *(+1 reg)*: `Stance.HIGH` recovery + leg-saving non-lunging `Flick(lunge=False)` when `< 0.52` stamina inside `2.02 m`.
- **InFighterBot** `(8, 11, 7, 13, 12, 9)` *(+1 eff)*: `choose_pre_action_stance` shifts to `Stance.HIGH` when `< 0.65` stamina + `StaminaRecover(stance=HIGH)` at `< 0.42`.

## Tournament Results
- **DE Podium:** Gold **InFighterBot** (15–11, 185s) · Silver **DynamicFlickerBot** (15–14 SF2) · Bronze **AbsenceBaiterBot** (15–14) · 4th **PointControlBot**
- **Final 15-Touch Round-Robin (`replays/v3_1/foil/`):** 1. InFighterBot `5-1 (+34)` · 2. AbsenceBaiterBot `4-2 (-4)` · 3. PointControlBot `2-4 (-11)` · 4. DynamicFlickerBot `1-5 (-19)`
