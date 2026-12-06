# Foil Bots — `v2`

Baseline Olympic-archetype Foil roster built on `fencing_sdk` with anti-S-curve 16-segment blade physics, rolling `15 aps` throttling, and close-range stalemate fixes.

## Roster & 60-pt Stats (`torque, whip, speed, agility, efficiency, regen`)
- **PointControlBot** *(Alessio Foconi — Extra-Firm)*: `(13, 6, 9, 12, 10, 10)`
- **DynamicFlickerBot** *(Cheung Ka-long — Flexible, `0.8 cm` arc)*: `(7, 15, 11, 11, 9, 7)`
- **InFighterBot** *(Lee Kiefer — Flexible, `0.9 cm` arc)*: `(8, 12, 7, 14, 11, 8)`
- **AbsenceBaiterBot** *(Alexander Choupenitch — Firm, `0.3 cm` arc)*: `(10, 8, 13, 13, 8, 8)`

## Key Adjustments & Breaking Changes
- **Breaking Changes:** Introduced rolling 60-fps `15 aps` throttle (`ActionRateLimiter`), `OBS_DIM = 64`, and 16-segment anti-S-curve blade physics.
- **Close-Range Stalemate Fix:** Eliminated `Footwork.IDLE + Arm.RETRACT` deadlocks below `1.58 m` across all 4 Foil bots (added active standing `Flick`s, alternating close extensions, rear-wall pin handling, and `_close_ticks` breakout retreats; max Foil 15-touch bout dropped from `569.9 s` to `143.8 s`).
- **Replays:** `replays/v2_round2_15aps/foil/`
