# Épée Bots — `v2`

Baseline Olympic-archetype Épée roster built on `fencing_sdk` with anti-S-curve 16-segment blade physics and rolling `15 aps` action-change throttling.

## Roster & 60-pt Stats (`torque, whip, speed, agility, efficiency, regen`)
- **HandSniperBot** *(Koki Kano — French grip, Extra-Firm)*: `(12, 5, 8, 12, 10, 13)`
- **PriseDeFerBot** *(Yannick Borel — Extra-Firm)*: `(16, 6, 10, 8, 11, 9)`
- **FootTouchBot** *(Rubén Limardo — Firm, `0.7 cm` arc)*: `(9, 8, 12, 13, 9, 9)`
- **FlecheFlickerBot** *(Romain Cannone — Flexible, `0.95 cm` arc)*: `(6, 14, 15, 9, 7, 9)`

## Key Adjustments & Breaking Changes
- **Breaking Changes:** Introduced rolling 60-fps `15 aps` throttle (`ActionRateLimiter`), `OBS_DIM = 64` (added `opp_hand_pos`), and anti-S-curve 16-segment blade physics.
- **Stalemate Fix:** Updated `PriseDeFerBot` close-quarters block (`< 1.46 m`) to extend or step out instead of freezing in `Footwork.IDLE` + `Arm.RETRACT`.
- **Replays:** `replays/v2_round2_15aps/epee/`
