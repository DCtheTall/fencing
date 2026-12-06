# Sabre Bots — `v3.1`

Burst-cost stamina physics (`-5.5%` lunge, ~2.2× active drain) making 15-touch Sabre bouts true leg-economy battles.

## Breaking Changes vs `v3`
- **Stamina Burst Costs:** Lunges immediately deduct `-5.5%` stamina and active footwork drain increased ~2.2× while keeping slow idle regen and +10% halt recovery.

## Stat & Tactical Adjustments
- **PullShortBot** `(10, 7, 12, 13, 10, 8)` *(+1 eff)*: Sabre-safe `StaminaRecover(stance=HIGH)` only outside `2.52 m` + non-lunging step-cuts (`lunge=False` inside `1.92 m`) when `< 0.50` stamina.
- **SkyHookBot** `(8, 14, 10, 10, 10, 8)` *(+1 eff)*: Sabre-safe `StaminaRecover(stance=HIGH)` outside `2.52 m` + leg-saving step-cuts when `< 0.50` stamina.
- **OffTheLineBot** `(7, 9, 15, 11, 10, 8)` *(+1 eff)*: Sabre-safe `StaminaRecover(stance=HIGH)` + non-lunging close cuts when `< 0.50` stamina. (**Dethroned BoxParryBot 15–11 for Sabre Gold!**)
- **BoxParryBot** `(14, 8, 7, 11, 11, 9)` *(+1 eff)*: Sabre-safe `StaminaRecover(stance=HIGH)` outside `2.52 m` while keeping stationary ground-holding parries (`retreat_on_parry=False`).

## Tournament Results
- **DE Podium:** Gold **OffTheLineBot** (15–11 upset!) · Silver **BoxParryBot** · Bronze **SkyHookBot** · 4th **PullShortBot**
- **Final 15-Touch Round-Robin (`replays/v3_1/sabre/`):** 1. BoxParryBot `5-1 (+43)` · 2. OffTheLineBot `4-2 (+23)` · 3. SkyHookBot `2-4 (-37)` · 4. PullShortBot `1-5 (-29)`
