# `epee_v0.1` — 8-Fencer FIE Épée Grand Prix Bots

Coach bots from tournament Round 2 (`AresBot`, `AthenaBot`, `ApolloBot`, `ArtemisBot`, `HermesBot`,
`HeraBot`, `HephaestusBot`, `PoseidonBot`), the Berger-pool runner `run_epee_v0_1.py`, and coach
postmortems in `postmortems/`. Results are in the
[main README](../../../README.md#round-2--epee_v01-8-fencer-fie-grand-prix-2026-12-01).

> [!IMPORTANT]
> **Physics & replay compatibility:** These bots were developed, scouted, and run with the **4-segment reference blade** (`--blade-segments 4`) **prior to the v1 breaking physics patches** (FIE double-touch non-increment, progressive bend limits, exact-Jacobian smooth blade-bind contact, and rear piste-boundary touch penalties). Changing the blade segment count (see [docs/blade_physics.md](../../../docs/blade_physics.md)) or running on v1 physics breaks bit-exact replay compatibility with archived `replays/epee_v0.1/` hashes and may alter bot performance.
>
> `run_epee_v0_1.py` always uses the default 4-segment blade, and the archived replays under
> `replays/epee_v0.1/` are 4-segment v0 replays.
