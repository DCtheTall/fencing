# Foil v4 Bots (Group A Neural Footwork Skills, `footwork_only=True`)

- **Neural Integration:** Integrated frozen Group A (`skills_v0_footwork_evasion_policy.ts.pt`, `15 Hz` / `frame_skip=4`) with **`footwork_only=True` + `abort_on_opp_row=True`** (neural policy drives `footwork` + `stance` while `AimSolver` retains torso blade control and yields instantly on opponent RoW):
  - `PointControlBot`, `DynamicFlickerBot`, `InFighterBot`, `AbsenceBaiterBot`: `NeuralPullShort(footwork_only=True, abort_on_opp_row=True)`
- **DE Podium (15-touch):** 1. `AbsenceBaiterBot` (GOLD, `15–12` over `PointControlBot`) | 2. `PointControlBot` | 3. `DynamicFlickerBot` (`15–14` La Belle Bronze over `InFighterBot`) | 4. `InFighterBot`.
- **15-Touch Round-Robin (RvR + RvL):** `InFighterBot` (`4-2`, `+25`), `DynamicFlickerBot` (`3-3`, `+6`), `PointControlBot` (`3-3`, `-16`), `AbsenceBaiterBot` (`2-4`, `-15`).
- **Cross-Version `v4 vs v3.3` Mirror (15-touch, RvR + RvL):** **`6-2` (`+7` Ind)** (flipped from `0-8, -43` before `footwork_only=True`!) — `PointControlBot` (`2-0`, `+7`), `DynamicFlickerBot` (`2-0`, `+7`), `InFighterBot` (`1-1`, `-4`), `AbsenceBaiterBot` (`1-1`, `-3`).
- **Highlighted Replays (`replays/v4/foil/`):**
  - `V4_DynamicFlickerBot_vs_InFighterBot_RvL_s9454.replay.json` (`14–15` La Belle thriller)
  - `V4_PointControlBot_vs_AbsenceBaiterBot_RvR_s9403.replay.json` (`14–15` La Belle)
