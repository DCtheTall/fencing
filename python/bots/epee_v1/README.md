# `epee_v1` — 8-Fencer FIE Épée Grand Prix Bots

Coach bots from tournament Round 2 (`AresBot`, `AthenaBot`, `ApolloBot`, `ArtemisBot`, `HermesBot`,
`HeraBot`, `HephaestusBot`, `PoseidonBot`), the Berger-pool runner `run_epee_v1.py`, and coach
postmortems in `postmortems/`. Results are in the
[main README](../../../README.md#round-2--epee_v1-8-fencer-fie-grand-prix-2026-12-01).

> [!IMPORTANT]
> **Physics & replay compatibility:** These bots were developed, scouted, and run with the **4-segment reference blade** (`--blade-segments 4`) **prior to the Phase 6.2/6.3 physics patches** (FIE double-touch non-increment, progressive bend limits, and exact-Jacobian smooth blade-bind contact). Changing the blade segment count (see [docs/blade_physics.md](../../../docs/blade_physics.md)) or running on post-patch collision physics breaks bit-exact replay compatibility with archived `replays/epee_v1/` hashes and may alter bot performance.
>
> `run_epee_v1.py` always uses the default 4-segment blade, and the archived replays under
> `replays/epee_v1/` are 4-segment replays.
