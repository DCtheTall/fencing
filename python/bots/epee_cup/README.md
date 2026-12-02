# `epee_v0.0` — 4-Fencer FIE Épée Cup Bots

Coach bots from tournament Round 1 (`AlphaBot`, `BetaBot`, `GammaBot`, `DeltaBot`), the runner
`run_fie_cup.py`, and coach postmortems in `postmortems/`. Results are in the
[main README](../../../README.md#round-1--epee_v00-fie-épée-cup-2026-12-01).

> [!IMPORTANT]
> **Physics & replay compatibility:** These bots were developed, scouted, and run with the **4-segment reference blade** (`--blade-segments 4`) **prior to the v1 breaking physics patches** (FIE double-touch non-increment, progressive bend limits, exact-Jacobian smooth blade-bind contact, and rear piste-boundary touch penalties). Changing the blade segment count (see [docs/blade_physics.md](../../../docs/blade_physics.md)) or running on v1 physics breaks bit-exact replay compatibility with archived `replays/epee_v0.0/` hashes and may alter bot performance.
>
> `run_fie_cup.py` always uses the default 4-segment blade, and the archived replays under
> `replays/epee_v0.0/` are 4-segment v0 replays.
