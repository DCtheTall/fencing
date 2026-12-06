# Foil v3.3 Bots

- **Engine/Sim Changes:** Organic body-movement dynamics in `sim-core` (second-order spring pelvis/torso/off-arm/recoil/head stabilization, momentum-coupled off-arm counterbalance, blade-to-torso recoil, smooth 1D noise foot-lift & knee/elbow variation, en-garde bounce with hand isolation, fatigue breathing & softer spring settle).
- **Mid-Season Budget:** Reduced by 75% (1 lean batch of 4 10-touch sim bouts, zero web searches).
- **Bot Adjustments:** `DynamicFlickerBot` tightened close-range breakout (`dist < 1.62`, `_close_ticks >= 8`) and nudged stats toward speed/direction-change (`from_60pt(8,11,10,11,10,10)`).
- **DE Podium (15-touch):** 1. `InFighterBot` (GOLD, `15–8` over `DynamicFlickerBot`) | 2. `DynamicFlickerBot` (upset `#1` `PointControlBot` `15–13` in SF1) | 3. `AbsenceBaiterBot` | 4. `PointControlBot`.
- **15-Touch Round-Robin (RvR + RvL):** `InFighterBot` (`5-1`, `+32`), `PointControlBot` (`3-3`, `+5`), `AbsenceBaiterBot` (`3-3`, `-12`), `DynamicFlickerBot` (`1-5`, `-25`).
- **Replays:** `replays/v3_3/foil/` (12 bouts, 15-touch, RvR + RvL).
