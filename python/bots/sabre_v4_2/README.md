# Sabre v4 Bots (Group A Neural Footwork Skills)

- **Neural Integration:** Integrated frozen Group A (`skills_v0_footwork_evasion_policy.ts.pt`, `15 Hz` / `frame_skip=4`) neural footwork skills into `sabre_v4` without modifying scripted bladework, loadouts, or 60-pt stats:
  - `OffTheLineBot`: `NeuralBoxLaunch` + `NeuralPullShort`
  - `PullShortBot`: `NeuralPullShort` + `NeuralBoxLaunch`
  - `BoxParryBot`: `NeuralBoxLaunch`
  - `SkyHookBot`: `NeuralSkyhookCounter` + `NeuralBoxLaunch`
- **Mid-Season Adjustment (Neural Gating Only):** Tuned `OffTheLineBot` (`NeuralBoxLaunch` `duration_ticks=16` at `dist >= 3.65 m` + `NeuralPullShort` `duration_ticks=20`; beat `#1` `BoxParryBot` `10–9` in mid-season sim).
- **DE Podium (15-touch):** 1. `PullShortBot` (GOLD, `15–14` La Belle over `OffTheLineBot` in SF2, `15–8` over `SkyHookBot` in Final) | 2. `SkyHookBot` (upset `#1` `BoxParryBot` `15–12` in SF1) | 3. `OffTheLineBot` | 4. `BoxParryBot`.
- **15-Touch Round-Robin (RvR + RvL):** `BoxParryBot` (`6-0`, `+32`), `PullShortBot` (`3-3`, `+10`, up from `0-6, -40` in `v3.3`!), `OffTheLineBot` (`2-4`, `-25`), `SkyHookBot` (`1-5`, `-17`).
- **Cross-Version `v4 vs v3.3` Mirror (15-touch, RvR + RvL):** **`6-2` (`+13` Ind)** — `PullShortBot` (`2-0`, `+9`), `BoxParryBot` (`2-0`, `+9`), `OffTheLineBot` (`1-1`, `-1`), `SkyHookBot` (`1-1`, `-4`).
- **Highlighted Replays (`replays/v4/sabre/`):**
  - `V4_PullShortBot_vs_SkyHookBot_RvR_s9505.replay.json` (`14–15` La Belle battle of `NeuralPullShort` vs `NeuralSkyhookCounter`)
  - `V4_OffTheLineBot_vs_SkyHookBot_RvR_s9503.replay.json` (`15–14` La Belle thriller)
