# Épée v4 Bots (Group A Neural Footwork Skills)

- **Neural Integration:** Integrated frozen Group A (`skills_v0_footwork_evasion_policy.ts.pt`, `15 Hz` / `frame_skip=4`) neural footwork skills into `epee_v4` without modifying scripted bladework, loadouts, or 60-pt stats:
  - `HandSniperBot`: `NeuralPullShort` + `NeuralMicroSpacing` (`footwork_only=True`)
  - `PriseDeFerBot`: `NeuralFlecheBurst` (`footwork_only=True`)
  - `FootTouchBot`: `NeuralPullShort` + `NeuralEsquiveVoid` (`footwork_only=True`)
  - `FlecheFlickerBot`: `NeuralPullShort` + `NeuralEsquiveVoid` + long-range `NeuralFlecheBurst` (full 6D)
- **DE Podium (15-touch):** 1. `PriseDeFerBot` (GOLD, `15–5` over `FlecheFlickerBot`) | 2. `FlecheFlickerBot` (upset `#1` `FootTouchBot` `15–11` in SF1) | 3. `FootTouchBot` | 4. `HandSniperBot`.
- **15-Touch Round-Robin (RvR + RvL):** `FootTouchBot` (`5-1`, `+20`), `HandSniperBot` (`4-2`, `+11`), `PriseDeFerBot` (`3-3`, `+6`), `FlecheFlickerBot` (`0-6`, `-37`).
- **Cross-Version `v4 vs v3.3` Mirror (15-touch, RvR + RvL):** `3-5` (`-10` Ind) — `FlecheFlickerBot` (`2-0`, `+12`), `FootTouchBot` (`1-1`, `-4`), `HandSniperBot` (`0-2`, `-4`), `PriseDeFerBot` (`0-2`, `-14`).
- **Highlighted Replays (`replays/v4/epee/`):**
  - `V4_HandSniperBot_vs_FootTouchBot_RvR_s9302.replay.json`
  - `V4_PriseDeFerBot_vs_FootTouchBot_RvL_s9354.replay.json`
