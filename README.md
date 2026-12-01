# Fencing — Deterministic 3D Sport Fencing Engine

A deterministic, fixed-timestep (`60 Hz` outer ticks, `8` physics sub-steps = `480 Hz`) 3D sport fencing simulation engine written in Rust, targeting **WebAssembly + WebGPU**, **Native CLI (`sim-cli`)**, and **Parallel Python RL / Bot SDK (`sim-py`)** from a single zero-dependency simulation core (`sim-core`).

---

## Architecture

| Crate / Directory | Role |
| :--- | :--- |
| `crates/sim-core` | Zero-dependency deterministic physics, 3D skeleton/footwork, 4-segment elastic blade, swept CCD, balance/corps-à-corps, Épée ruleset + FIE Priority Minute, 48-float ego-centric obs, and FNV-1a replay log. |
| `crates/sim-wasm` | `wasm-bindgen` wrapper exposing zero-copy `BoneInstance` & torso prism buffers, live sparring bots, and deterministic `.replay.json` (`FNC1`) export/load/seek for WebGPU. |
| `crates/sim-cli` | Native headless CLI for single matches, bit-exact replay verification (`verify`), Rayon-parallel tournaments (`tournament`), and timeout-enforced NDJSON stdio bot matches (`ipc-match`, `bot-stdio`). |
| `crates/sim-py` | `PyO3` + `NumPy` + `Rayon` parallel RL environment (`ParallelFencingEnv`, >400k env-steps/sec on 64 envs with GIL release) and deterministic replay export. |
| `web/` | TypeScript + WebGPU interactive front end (Épée Playground, Replay Theater, Posture/Blade/Form Sandboxes, live Olympic scoreboard, and orbit/broadcast cameras). |
| `python/` | Gymnasium wrapper (`fencer_env`), Python Bot SDK (`BaseFencerBot`), round-robin tournament CLI (`python/bots/tournament.py`), pure-NumPy PPO self-play (`train_selfplay.py`), and `pytest` suite. |

---

## Feature Tracker

### Completed
- [x] **Phase 1 — Skeleton, Forms & Footwork (`sim-core` + WebGPU Form Sandbox)**
  - Deterministic `60 Hz` / `480 Hz` simulation with FNV-1a 64-bit state hashing and 60-tick replay snapshots.
  - Hold-duration variable step sizing (`Advance` / `Retreat`), variable-depth squat lunge (`Space`) with depth-scaled recovery, flèche (`Shift`), and 4 anatomical guard lines (`4 / 6 / 7 / 8`) with torso-clearing retraction.
  - Zero-copy `BoneInstance` + oriented trapezoidal torso prism rendering in WebGPU with 4 selectable wireframe styles.
- [x] **Phase 2 — Elastic Blade Physics & Swept CCD (`blade.rs`, `collision.rs`)**
  - 4-segment elastic blade with forte-to-foible stiffness gradient and anisotropic directional bending stiffness/damping (`down < up < sideways`).
  - PD wrist torque controller (fast, precise) + linear shoulder/arm mechanical drive (stronger in binds/parries).
  - `480 Hz` swept-capsule CCD for blade-on-blade, blade-on-bell-guard, and flick mechanics.
- [x] **Phase 3 — Balance, Corps-à-Corps & Body Deflection**
  - Mass-weighted center-of-mass (CoM) plumb line and reactive angular-momentum swing penalties.
  - Soft body capsule separation with `200 ms` corps-à-corps grace window and automatic halt/en-garde reset.
  - 10 swept anatomical body capsules with blade-side deflection and padded 800N fencing jacket damping (zero contact flicker).
- [x] **Phase 4 — Épée Ruleset & Interactive Playground**
  - Axial tip-switch hit detection requiring genuine point-on forward axial force (rejects lateral side-swipes).
  - `40 ms` simultaneous double-touch lockout window, full-body valid target, Olympic scoring lights, bout clock, and 3 built-in deterministic sparring bots (`Idle`, `Reactive`, `Aggressive`).
  - Wide-mouse forearm follow for natural pointer control and live `.replay.json` (`FNC1`) export.
- [x] **Phase 5 — Multi-Target Parity, Bot SDK, Parallel RL & Replay Theater**
  - Shared 48-float ego-centric mirrored observation tensor (`obs.rs`).
  - `sim-cli` (`match`, `verify`, Rayon `tournament`, `bot-stdio`, NDJSON `ipc-match`).
  - `sim-py` (`ParallelFencingEnv` at ~415k env-steps/sec on 64 envs) + Gymnasium wrapper + Python Bot SDK + pure-NumPy PPO self-play + cross-target `sim-py` → `sim-cli verify` determinism tests.
  - WebGPU **Replay Theater** tab with drag-and-drop / file picker / Watch Current Bout loader, timeline scrubber, `0.1x–2.0x` playback, `-1 / +1 Tick` stepping, orbit camera, and `HASH VERIFIED` badge.
- [x] **Phase 5.1 — FIE 1-Minute Priority Tie-Breaker**
  - Sudden-death `1:00` overtime triggered on tied regulation expiry or tied `score_limit` double-touch.
  - Deterministic random coin flip assigns `P1` or `P2` priority; single touch wins immediately, double touch continues overtime, and priority holder wins if `1:00` expires tied.
- [x] **Phase 5.2 — Headless 3D Replay-to-MP4 Pipeline (`sim-cli render`)**
  - Pure-Rust `1280×720` 60 FPS software 3D renderer piped directly into `ffmpeg` (`libx264` `.mp4`) at ~480–500 render FPS with zero browser dependencies.
- [x] **Phase 6 — `epee_v0` Sub-Agent FIE Épée Cup (`python/bots/epee_cup/`)**
  - 4 isolated coach sub-agents (`AlphaBot`, `BetaBot`, `GammaBot`, `DeltaBot`) competing in a 4-fencer FIE Pool + 15-touch DE bracket with mid-pool & pre-final match-tape coaching breaks, MP4 archives, and postmortems.

### Upcoming
- [ ] **Phase 7 — Foil & Sabre Rulesets (Right-of-Way, Off-Target, Edge Cuts)**
- [ ] **Phase 8 — WebGPU Visual Upgrade (3D Character Models, Piste Scene Props & Broadcast HUD)**

---

## Quick Start

### 1. Rust Workspace & Headless CLI (`sim-cli`)
```bash
cargo test --workspace
cargo build --release -p sim-cli

# Run a Rayon-parallel native bot tournament and export replays
./target/release/sim-cli tournament --bots idle,reactive,aggressive --seeds 2 --out-dir replays

# Bit-exact replay verification
./target/release/sim-cli verify --replay replays/aggressive_vs_reactive_s1000.replay.json

# Headless 3D replay -> 1280x720 60fps H.264 MP4 (requires ffmpeg, no browser)
./target/release/sim-cli render \
  --replay replays/aggressive_vs_reactive_s1000.replay.json \
  --out replays/aggressive_vs_reactive_s1000.mp4

# NDJSON stdio IPC match
./target/release/sim-cli ipc-match \
  --p1-cmd "./target/release/sim-cli bot-stdio --bot reactive" \
  --p2-cmd "./target/release/sim-cli bot-stdio --bot aggressive" \
  --matches 2 --out-dir replays
```

### 2. Python RL Engine & Bot SDK (`sim-py`)
```bash
python3 -m venv .venv
.venv/bin/pip install maturin numpy gymnasium pytest
.venv/bin/maturin develop --release -m crates/sim-py/Cargo.toml

# Run pytest suite (throughput, cross-target determinism, Gymnasium, PPO smoke)
PYTHONPATH=python .venv/bin/pytest python/tests/ -v

# Run Python starter bot tournament & export replays
PYTHONPATH=python .venv/bin/python python/bots/tournament.py --seeds 2 --max-ticks 900 --export-replays replays/

# Run PPO self-play smoke test
PYTHONPATH=python .venv/bin/python python/train_selfplay.py --smoke-test
```

### 3. WebGPU Playground & Replay Theater (`web/`)
```bash
cd web
npm install
npm run build:wasm
npm run dev -- --host 127.0.0.1 --port 5173
```
Open `http://127.0.0.1:5173/` in a WebGPU-enabled browser (Chrome / Edge / Safari Technology Preview). Drag any `.replay.json` from `replays/` into the **Replay** tab to inspect matches frame-by-frame.

---

## Controls (WebGPU Playground)

| Input | Action |
| :--- | :--- |
| `D` / `A` | Advance / Retreat (hold duration scales step size) |
| `Space` | Lunge (hold duration scales lunge depth & recovery) |
| `Shift` | Flèche |
| `E` / `W` / `LMB` | Extend sword arm |
| `Q` / `RMB` | Retract sword arm |
| `S` | Recover from lunge |
| `1` / `2` / `3` / `4` (or `Tab`) | Guard lines: Quarte (4), Sixte (6), Septime (7), Octave (8) |
| `Mouse` (click canvas to lock) | Fine wrist point control + wide-swing forearm follow |
| `C` | Center wrist aim |
| `R` | Reset bout (or rewind to tick 0 in Replay Theater) |

---

## Tournament History

Each competitive bot tournament round is logged below with format, standings, notable takeaways, and replay archive notes.

### Round 0 — Phase 5 Starter Baseline (2026-12-01)
- **Format:** Épée round-robin, 2 seeds per pairing (home & away), `score_limit = 5`, `max_ticks = 900` (Python SDK) / `600` (Rust native `sim-cli`), pre-priority-minute baseline.
- **Python SDK Starter Standings** (`python/bots/tournament.py`):

| Rank | Bot | W | D | L | Touches For | Touches Against | Diff |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `FlickBot` | 8 | 3 | 1 | 51 | 24 | +27 |
| 2 | `AggressiveLungerBot` | 5 | 7 | 0 | 38 | 25 | +13 |
| 3 | `ParryRiposteBot` | 0 | 8 | 4 | 18 | 30 | -12 |
| 4 | `IdleBot` | 0 | 4 | 8 | 0 | 28 | -28 |

- **Rust Native `sim-cli` Starter Standings** (`sim-cli tournament`):

| Rank | Bot | W | D | L | Touches For | Touches Against | Diff |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `aggressive` | 8 | 0 | 0 | 16 | 4 | +12 |
| 2 | `reactive` | 0 | 4 | 4 | 4 | 12 | -8 |
| 3 | `idle` | 0 | 4 | 4 | 0 | 4 | -4 |

- **Notes & Takeaways:**
  - `FlickBot` led the Python field on touch volume (+27 diff) while `AggressiveLungerBot` stayed undefeated (0 losses, 7 draws).
  - High draw counts in passive matchups motivated adding the **FIE 1-Minute Priority Tie-Breaker** (Phase 5.1) ahead of Round 1.

---

### Round 1 — `epee_v0` FIE Épée Cup (2026-12-01)
- **Format:** 4 isolated pure-Python heuristic coach sub-agents (no RL; max 10 web searches + 200 sim bouts pre-tournament; mid-pool coaching break after Round 2 for all 4 coaches and pre-final coaching break for the 2 finalists with max 2 web searches + 50 sim bouts + `.replay.json` match-tape scouting, opponent source code off-limits). FIE 5-touch Pool (`3:00` + `1:00` Priority) → FIE Seeding (`V/M > Indicator > TS`) → 15-touch DE Semifinals & Final.
- **Pool Stage Results (Rounds 1–3):**
  - `P_R1_B1`: `AlphaBot` 3–5 **`BetaBot`** (`dbl=1`)
  - `P_R1_B2`: **`GammaBot`** 5–2 `DeltaBot` (`dbl=2`)
  - `P_R2_B1`: **`AlphaBot`** 5–1 `GammaBot` (`dbl=0`)
  - `P_R2_B2`: `BetaBot` 4–5 **`DeltaBot`** (`dbl=3`)
  - *Mid-Pool Coaching Break (4-way tie at 1–1)*
  - `P_R3_B1`: `AlphaBot` 4–5 **`DeltaBot`** (`dbl=3`)
  - `P_R3_B2`: `BetaBot` 3–5 **`GammaBot`** (`dbl=2`)
- **Final FIE Pool Seeding (`V/M > Ind > TS`):**

| Seed | Bot | V/M | Indicator | TS | TR |
| :---: | :--- | :---: | :---: | :---: | :---: |
| #1 | `GammaBot` | 2/3 (0.67) | +1 | 11 | 10 |
| #2 | `DeltaBot` | 2/3 (0.67) | -1 | 12 | 13 |
| #3 | `AlphaBot` | 1/3 (0.33) | +1 | 12 | 11 |
| #4 | `BetaBot` | 1/3 (0.33) | -1 | 12 | 13 |

- **Direct Elimination (15 Touches + FIE Priority):**
  - **Semifinal 1 (`DE_SF1`):** **#1 `GammaBot`** 15–8 #4 `BetaBot` (`dbl=5`, `1954 ticks`)
  - **Semifinal 2 (`DE_SF2`):** #2 `DeltaBot` 14–15 **#3 `AlphaBot`** (`dbl=10`, `2305 ticks`)
  - *Pre-Final Coaching Break (`GammaBot` & `AlphaBot`)*
  - **Championship Final (`DE_FINAL`):** **#1 `GammaBot`** 15–9 #3 `AlphaBot` (`dbl=6`, `4167 ticks`, `HASH VERIFIED`)
- **Champion:** **`GammaBot`** (Coach Gamma) | **Runner-Up:** `AlphaBot` | **Semifinalists:** `DeltaBot`, `BetaBot`
- **Coach Postmortems:**
  - [Coach Gamma (`GammaBot` — Champion)](python/bots/epee_cup/postmortems/gamma_postmortem.md)
  - [Coach Alpha (`AlphaBot` — Runner-Up)](python/bots/epee_cup/postmortems/alpha_postmortem.md)
  - [Coach Delta (`DeltaBot` — Semifinalist)](python/bots/epee_cup/postmortems/delta_postmortem.md)
  - [Coach Beta (`BetaBot` — Semifinalist)](python/bots/epee_cup/postmortems/beta_postmortem.md)
- **Key Takeaways:**
  - Mid-tournament tape scouting dramatically shifted outcomes: `DeltaBot` rose from #4 to #2 after fixing its high pitch and adding hand-before-foot pre-extension, while `GammaBot` flipped a `1–5` Pool R2 loss to `AlphaBot` into a `15–9` Championship Final victory by eliminating `Planting` freezes and adding an adaptive Deep `Sixte` Opposition Lunge.
  - All 9 tournament `.replay.json` files and 1280×720 60 FPS `.mp4` videos were exported under `replays/epee_v0/` with `HASH VERIFIED` parity.
  - Engine polish item flagged from `P_R1_B1` video inspection: clamp maximum single-segment elastic blade bend angle on high-impulse guard-block + body-deflect rebounds before `epee_v1`.
