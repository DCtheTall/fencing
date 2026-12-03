# Fencing — Deterministic 3D Sport Fencing Engine

A deterministic, fixed-timestep (`60 Hz` outer ticks, `8` physics sub-steps = `480 Hz`) 3D sport fencing simulation engine written in Rust, targeting **WebAssembly + WebGPU**, **Native CLI (`sim-cli`)**, and **Parallel Python RL / Bot SDK (`sim-py`)** from a single zero-dependency simulation core (`sim-core`).

---

## Architecture

| Crate / Directory | Role |
| :--- | :--- |
| `crates/sim-core` | Zero-dependency deterministic physics, 3D skeleton/footwork, configurable N-segment elastic blade (default 4), swept CCD, balance/corps-à-corps, Épée & Foil rulesets + FIE Priority Minute, 51-float ego-centric obs, and FNV-1a replay log. |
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
  - 4-segment elastic blade with forte-to-foible stiffness gradient and anisotropic directional bending stiffness/damping (`down < up < sideways`). (Segment count is configurable since Phase 6.3; 4 remains the reference.)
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
- [x] **Phase 6 — `epee_v0.0` Sub-Agent FIE Épée Cup (`python/bots/epee_cup/`)**
  - 4 isolated coach sub-agents (`AlphaBot`, `BetaBot`, `GammaBot`, `DeltaBot`) competing in a 4-fencer FIE Pool + 15-touch DE bracket with mid-pool & pre-final match-tape coaching breaks, MP4 archives, and postmortems.
- [x] **Phase 6.1 — `epee_v0.1` 8-Fencer FIE Épée Grand Prix (`python/bots/epee_v0_1/`)**
  - 8 isolated coach sub-agents (`AresBot`, `AthenaBot`, `ApolloBot`, `ArtemisBot`, `HermesBot`, `HeraBot`, `HephaestusBot`, `PoseidonBot`) competing in a 7-round Berger Pool + Top-4 15-touch DE bracket with per-round match-tape coaching breaks, full MP4 archive, and 8 postmortems.
- [x] **Phase 6.2–6.4 — v1 Physics Upgrade (Breaking Changes Ahead of `epee_v1`)**
  - Exact FIE double-touch non-increment at `score_limit - 1` and during Priority Minute, plus progressive forte-to-foible elastic bend limits.
  - Configurable blade segment count (`1..=32` segments, `--blade-segments N`; see [docs/blade_physics.md](docs/blade_physics.md)) plumbed through `sim-cli`, `sim-py`, WASM, and WebGPU.
  - Exact kinematic Jacobian `effective_inv_mass`, single primary contact per substep, and `dt`-integrated arm bind forces for smooth blade-on-blade sliding without chatter.
  - Real FIE rear piste-boundary touch penalty (`±7.0 m`): stepping off the back of the piste immediately awards the opponent a touch instead of hitting an invisible wall.

- [x] **Phase 6.5 — `epee_v1` 4-Fencer FIE Épée Cup (`python/bots/epee_v1/`, 10-Segment v1 Physics)**
  - First tournament on 10-segment v1 physics (`SeleneBot` champion `15–13` over `#4 OrionBot`), zero self-OOB losses across all 9 bouts.
- [x] **Phase 7.0 — FIE Foil Ruleset, Forte×Balance Bind Control & `foil_v0` Cup (`rules/foil.rs`, `python/bots/foil_v0/`)**
  - Torso-only valid target (lamé), white off-target lamps (`Mask`/`Arm`/`Leg`), `300 ms` Foil lockout, and `480 Hz` FIE Right-of-Way state machine (Attack initiation, `80 ms` simultaneous window, Point-in-Line, Beat-Attack, Parry-Riposte, Attack-No, and forte/displacement ambiguous-contact tie-breaker).
  - Forte × balance (`parry_mult`) bind control (`BladeState::bind_loss`) so dominant binds smoothly overpower the opponent's wrist control across all weapons.
  - Multi-weapon parry-diversion & riposte physics tests (`Épée` + `Foil`, `4` & `10` segments), WebGPU Foil toggle (`?weapon=foil`) + live RoW HUD + white lamps, MP4 RoW overlay, and `obs[43]` ego-centric RoW.
  - Inaugural 6-fencer `foil_v0` FIE Foil Cup (`LyraBot` champion `15–0` over `AltairBot` on a `50–2` streak after a `0–5` opener).
- [x] **Phase 7.0.1 — Post-`foil_v0` Foil Rules & SDK Refinements (Breaking Changes Ahead of `foil_v1`)**
  - **Active parry vs. walking march (`rules/foil.rs`):** Defender middle-on-middle active parries (`ev.intensity >= 0.80`, active blade sweep, or larger displacement at `d_u <= 0.68 && d_u <= a_u + 0.06` when not cleanly beaten forte-on-foible) now earn `ParryRiposte` against marching attackers (`StepReach`/`StepClose`), not only `LungeDrive`/`Fleche`.
  - **Out-of-measure Point-in-Line (`rules/foil.rs`):** `POINT_IN_LINE_HOLD_SECS` tuned from `0.250 s` to `0.150 s`, and defenders at out-of-measure distance (`>= 2.80 m`) can establish `PointInLine` even against a tick-1 marching advance (forcing the marcher to beat the line).
  - **Expanded Observation & Info Telemetry (`obs.rs`, `sim-py`):** `OBS_DIM` expanded from `48` → `51` (`obs[48]` = normalized `row_reason`, `obs[49]` = self `bind_loss`, `obs[50]` = opponent `bind_loss`), plus vectorized `info["row_owner"]`, `info["row_reason"]`, and `info["bind_loss"]`.
  - **Safer `ParallelFencingEnv` Default (`sim-py`):** `auto_reset` now defaults to `False` (RL loops like `train_selfplay.py` opt in with `auto_reset=True`) so tournament/eval scripts never silently lose terminal bout state.
  - **Priority Minute En-Garde Halt (`sim.rs`):** Tied regulation expiry now pauses for a `60`-tick (`1.0 s`) `PRIORITY (P1/P2) — EN GARDE` halt before resetting to `±2.0 m` `Fence`.
  - **Documented Right-Handed Shoulder-Offset Asymmetry (`obs.rs`, `python/bots/base.py`):** Right-handed `sword_shoulder` sits at ego `z ≈ +0.105 m`, placing `Quarte`/`Septime` near piste centerline (`z ≈ -0.05 m`) and `Sixte`/`Octave` far outside (`z ≈ +0.27 m`).
  - **`foil_v1` 4-Fencer FIE Foil Cup (`python/bots/foil_v1/`):** First tournament on Phase 7.0.1 rules (`Model="flash"` coaches; `#1 IrisBot` champion `15–4` over `#2 SoraBot` after `15–5` and `15–1` zero-halt DE semifinals).

- [x] **Phase 7.1 — FIE Sabre Ruleset, Quinte (5-Line) Overhead Parry & Flèche Ban (`rules/sabre.rs`, `collision.rs`, `fencer.rs`)**
  - Above-waist valid target (`Mask`, `Torso`, `Arm`; legs ignored without halt/white lamp), swept edge-cut + point-thrust scoring (`detect_sabre_cut`), `170 ms` Sabre lockout, and tighter FIE Sabre Right-of-Way (`60 ms` simultaneous window, `160 ms` hesitation timeout).
  - Banned offensive flèche (`FootworkCmd::Fleche` rejected in Sabre per FIE `t.101`).
  - Added **Quinte (`5`-line)** overhead horizontal head-parry (`GuardLine::Quinte = 4`, key `5` / `Tab`) protecting the `Mask` from downward head cuts, verified by `sabre_quinte_5_line_blocks_downward_head_cut_and_grants_parry_riposte` (`4` & `10` segments) and extended `parry_diverts_attack_without_bouncing_through_and_enables_riposte_all_weapons` across all 3 weapons.
  - Authentic **upright Sabre en-garde** (`~73°` perpendicular to ground in neutral `Quarte`/`Sixte`, lowering smoothly to horizontal for `PointInLine`/cuts), **blade-locked directional Sabre knuckle-bow / finger-guard capsule** (`resolve_sabre_finger_guard_collisions` + visible 3D guard bone, stopping cuts to the hand only when oriented toward the cut), **Sabre sideways-flex blade anisotropy** (stiffest & highest damping front-to-back along edge/spine, weakest on the flat sides), and **larger Épée base bell-guard rim** (`EPEE_GUARD_RIM_RADIUS = 0.086 m` vs. Foil `0.068 m`, visible ring + larger guard collision).
  - Full WebGPU (`?weapon=sabre`, Sabre toggle, `5 Quinte` button), MP4 RoW overlay, and `sim-py` parity.

### Upcoming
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

# Any of match / tournament / ipc-match accept --blade-segments N (1..32, default 4 = reference)
./target/release/sim-cli match --p1 aggressive --p2 reactive --blade-segments 10 --out replays/seg10.replay.json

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

# Same tournament with 10-segment blades (also: ParallelFencingEnv(..., blade_segments=10))
PYTHONPATH=python .venv/bin/python python/bots/tournament.py --seeds 2 --blade-segments 10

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

Blade segment count: open `http://127.0.0.1:5173/?segments=10`, start the server with `VITE_BLADE_SEGMENTS=10 npm run dev`, or use the **Blade Segments** slider in the right-hand tuning panel. The HUD shows the active segment count and the total guard-to-tip **Tip Bend**.

---

## Blade Segment Count

The elastic blade can be split into `1..=32` segments (`--blade-segments N` / `blade_segments=N` / `?segments=N`). More segments give a smoother bending profile, a more accurate local tip axis, and finer contact locations. Global stiffness, natural frequency, and contact leverage are kept constant, so the blade is not softer or stiffer. Whip converges about 15 % above the 4-segment value as `N` grows. `N = 4` is the bit-exact reference physics that every existing bot and replay was built on.

Full derivation, fitted functions, scaling laws, and measured convergence: **[docs/blade_physics.md](docs/blade_physics.md)**.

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
| `1` / `2` / `3` / `4` / `5` (or `Tab`) | Guard lines: Quarte (4), Sixte (6), Septime (7), Octave (8), Quinte (5 overhead head parry) |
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

### Round 1 — `epee_v0.0` FIE Épée Cup (2026-12-01)
> [!NOTE]
> **Physics & replay compatibility:** `epee_v0.0` (`python/bots/epee_cup/`) was run with the **4-segment reference blade** (`--blade-segments 4`) **prior to the v1 breaking physics patches** (FIE double-touch non-increment, progressive bend limits, exact-Jacobian smooth blade-bind contact, and rear piste-boundary touch penalties). Changing the blade segment count or running on v1 physics breaks bit-exact replay compatibility with archived `replays/epee_v0.0/` hashes. See [python/bots/epee_cup/README.md](python/bots/epee_cup/README.md).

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
  - All 9 tournament `.replay.json` files and 1280×720 60 FPS `.mp4` videos were exported under `replays/epee_v0.0/` with `HASH VERIFIED` parity.
  - Engine polish item flagged from `P_R1_B1` video inspection: clamp maximum single-segment elastic blade bend angle on high-impulse guard-block + body-deflect rebounds (landed in v1 physics).

---

### Round 2 — `epee_v0.1` 8-Fencer FIE Grand Prix (2026-12-01)
> [!NOTE]
> **Physics & replay compatibility:** `epee_v0.1` (`python/bots/epee_v0_1/`) was run with the **4-segment reference blade** (`--blade-segments 4`) **prior to the v1 breaking physics patches** (FIE double-touch non-increment, progressive bend limits, exact-Jacobian smooth blade-bind contact, and rear piste-boundary touch penalties). Changing the blade segment count or running on v1 physics breaks bit-exact replay compatibility with archived `replays/epee_v0.1/` hashes. See [python/bots/epee_v0_1/README.md](python/bots/epee_v0_1/README.md).

- **Format:** 8 isolated pure-Python heuristic coach sub-agents (no RL; pre-season access to `epee_v0.0` results, replays, code, and postmortems; max 10 web searches + 200 sim bouts pre-season; per-round `.replay.json` match-tape coaching breaks after every round with max 2 web searches + 50 sim bouts, opponent `epee_v0.1` `.py` code strictly off-limits). Single 8-fencer 5-touch FIE Pool (7 Berger rounds = 28 bouts) → FIE Seeding (`V/M > Indicator > TS`, Priority double-touch scores normalized to FIE `5–4`/`4–4`) → Top 4 advance to 15-touch DE Semifinals & Final.
- **Final 8-Fencer FIE Pool Seeding (`V/M > Ind > TS`):**

| Seed | Bot | V/M | Indicator | TS | TR | Result |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| #1 | `HermesBot` | 5/7 (0.71) | +11 | 33 | 22 | DE Semifinalist |
| #2 | **`AresBot`** | 4/7 (0.57) | +4 | 30 | 26 | **CHAMPION** |
| #3 | `ArtemisBot` | 4/7 (0.57) | +1 | 30 | 29 | DE Semifinalist |
| #4 | `ApolloBot` | 4/7 (0.57) | -4 | 27 | 31 | **Runner-Up** |
| #5 | `PoseidonBot` | 3/7 (0.43) | -1 | 28 | 29 | Pool Stage |
| #6 | `AthenaBot` | 3/7 (0.43) | -2 | 29 | 31 | Pool Stage |
| #7 | `HeraBot` | 3/7 (0.43) | -2 | 27 | 29 | Pool Stage |
| #8 | `HephaestusBot` | 2/7 (0.29) | -7 | 26 | 33 | Pool Stage |

- **Direct Elimination (15 Touches + FIE Priority):**
  - **Semifinal 1 (`DE_SF1`):** #1 `HermesBot` 12–15 **#4 `ApolloBot`** (`dbl=4`, `4814 ticks`) — `ApolloBot` flipped a `0–5` Pool R7 loss into a `15–12` upset!
  - **Semifinal 2 (`DE_SF2`):** **#2 `AresBot`** 15–10 #3 `ArtemisBot` (`dbl=5`, `3390 ticks`) — `AresBot` avenged its `2–5` Pool R4 loss!
  - **Championship Final (`DE_FINAL`):** #4 `ApolloBot` 10–15 **#2 `AresBot`** (`dbl=8`, `2385 ticks`, `HASH VERIFIED`)
- **Champion:** **`AresBot`** (Coach Ares) | **Runner-Up:** `ApolloBot` | **Semifinalists:** `HermesBot`, `ArtemisBot`
- **Coach Postmortems:**
  - [Coach Ares (`AresBot` — Champion)](python/bots/epee_v0_1/postmortems/ares_postmortem.md)
  - [Coach Apollo (`ApolloBot` — Runner-Up)](python/bots/epee_v0_1/postmortems/apollo_postmortem.md)
  - [Coach Hermes (`HermesBot` — #1 Seed / Semifinalist)](python/bots/epee_v0_1/postmortems/hermes_postmortem.md)
  - [Coach Artemis (`ArtemisBot` — #3 Seed / Semifinalist)](python/bots/epee_v0_1/postmortems/artemis_postmortem.md)
  - [Coach Poseidon (`PoseidonBot` — 5th)](python/bots/epee_v0_1/postmortems/poseidon_postmortem.md)
  - [Coach Athena (`AthenaBot` — 6th)](python/bots/epee_v0_1/postmortems/athena_postmortem.md)
  - [Coach Hera (`HeraBot` — 7th)](python/bots/epee_v0_1/postmortems/hera_postmortem.md)
  - [Coach Hephaestus (`HephaestusBot` — 8th)](python/bots/epee_v0_1/postmortems/hephaestus_postmortem.md)
- **Key Takeaways:**
  - Generational leap over `epee_v0.0`: multiple `epee_v0.1` bots swept the `epee_v0.0` field (`15–1` / `16–0` / `37–3`) with zero `Planting` ticks, exact reversal-memory tracking, and diverse archetypes (absence-of-blade whip flicks, linear-drive blade beats, low-line thigh disengages, French-grip forearm sniping, and high-line `Quarte -> Sixte` binds + flèches).
  - Per-round match-tape coaching drove dramatic turnarounds: `AresBot` evolved across 8 iterations (`v9` → `v18`) from an `0–1` start to win the Championship Final `15–10`, and `ApolloBot` flipped a `0–5` Pool R7 shutout into a `15–12` Semifinal upset over `#1 HermesBot`.
  - All 31 bouts were archived as `HASH VERIFIED` `.replay.json` + `1280×720` 60 FPS `.mp4` videos under `replays/epee_v0.1/`.

---

### Round 3 — `epee_v1` 4-Fencer FIE Épée Cup (2026-12-01, 10-Segment v1 Physics)
> [!NOTE]
> **First v1-physics tournament:** `epee_v1` (`python/bots/epee_v1/`) is the first tournament run on the upgraded **v1 breaking physics engine**: **`blade_segments = 10`**, exact-Jacobian smooth blade-bind contact, FIE non-incrementing double touch at `score_limit - 1` / Priority Minute, and `±7.0 m` rear piste-boundary touch penalties. See [python/bots/epee_v1/README.md](python/bots/epee_v1/README.md).

- **Format:** 4 isolated pure-Python heuristic coach sub-agents (`HeliosBot`, `SeleneBot`, `OrionBot`, `NyxBot`; zero RL/ML; pre-season budget: 3 tactical seeds, ≤10 web searches, ≤200 sim bouts; per-round adjustment breaks after every round: ≤2 web searches, ≤25 sim bouts, `.replay.json` match-tape scouting only, opponent `.py` code strictly off-limits). 4-fencer 5-touch FIE Pool (3 rounds = 6 bouts) → FIE Seeding (`V/M > Indicator > TS`) → 15-touch DE Semifinals & Final.
- **Pool Stage Results (Rounds 1–3):**
  - `P_R1_B1`: **`HeliosBot`** 5–4 `SeleneBot` (`1467 ticks`)
  - `P_R1_B2`: `OrionBot` 0–5 **`NyxBot`** (`576 ticks`)
  - *Adjustment Break 1*
  - `P_R2_B1`: **`HeliosBot`** 5–4 `OrionBot` (`875 ticks`)
  - `P_R2_B2`: **`SeleneBot`** 5–2 `NyxBot` (`784 ticks`)
  - *Adjustment Break 2*
  - `P_R3_B1`: **`HeliosBot`** 5–4 `NyxBot` (`689 ticks`)
  - `P_R3_B2`: **`SeleneBot`** 5–4 `OrionBot` (`658 ticks`)
- **Final 4-Fencer FIE Pool Seeding (`V/M > Ind > TS`):**

| Seed | Bot | V/M | Indicator | TS | TR | Result |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| #1 | `HeliosBot` | 3/3 (1.00) | +3 | 15 | 12 | DE Semifinalist |
| #2 | **`SeleneBot`** | 2/3 (0.67) | +3 | 14 | 11 | **CHAMPION** |
| #3 | `NyxBot` | 1/3 (0.33) | +1 | 11 | 10 | DE Semifinalist |
| #4 | `OrionBot` | 0/3 (0.00) | -7 | 8 | 15 | **Runner-Up** |

- **Direct Elimination (15 Touches + FIE Priority):**
  - *Pre-Semifinal Adjustment Break 3*
  - **Semifinal 1 (`DE_SF1`):** #1 `HeliosBot` 2–3 **#4 `OrionBot`** (`11048 ticks`) — `#4` seed upsets undefeated `#1` over a full 3-minute tactical bout!
  - **Semifinal 2 (`DE_SF2`):** **#2 `SeleneBot`** 15–14 #3 `NyxBot` (`3372 ticks`) — decided by a clean single light at `14–14` under v1's non-incrementing double rule!
  - *Pre-Final Adjustment Break 4 (`OrionBot` & `SeleneBot`)*
  - **Championship Final (`DE_FINAL`):** #4 `OrionBot` 13–15 **#2 `SeleneBot`** (`3059 ticks`, `HASH VERIFIED`)
- **Champion:** **`SeleneBot`** (Coach Selene) | **Runner-Up:** `OrionBot` | **Semifinalists:** `HeliosBot`, `NyxBot`
- **Coach Postmortems (with Phase 7 Foil AI Lessons):**
  - [Coach Selene (`SeleneBot` — Champion)](python/bots/epee_v1/postmortems/selene_postmortem.md)
  - [Coach Orion (`OrionBot` — Runner-Up)](python/bots/epee_v1/postmortems/orion_postmortem.md)
  - [Coach Helios (`HeliosBot` — #1 Seed / Semifinalist)](python/bots/epee_v1/postmortems/helios_postmortem.md)
  - [Coach Nyx (`NyxBot` — Semifinalist)](python/bots/epee_v1/postmortems/nyx_postmortem.md)
- **Key Takeaways:**
  - Every `epee_v1` bot learned strict `±7.0 m` rear-boundary discipline (zero self-OOB losses across all 9 bouts) and zero-`Planting` footwork on 10-segment blades.
  - Per-round tape scouting produced the sharpest adaptation loop yet: `OrionBot` evolved from `0–5` in Pool R1 to upset undefeated `#1 HeliosBot` `3–2` in `DE_SF1` via zero-whip 10-segment pre-alignment and a `2.54 m` extended clock-stall; `SeleneBot` then scouted that exact clock-stall in Break 4, adding a safe `FW_ADVANCE + ARM_NEUTRAL` stall-breaker and `Octave (3)` thigh disengage to win the Final `15–13`.
  - All 9 tournament bouts were archived as `HASH VERIFIED` `.replay.json` + `1280×720` 60 FPS `.mp4` videos under `replays/epee_v1/`.

---

### Round 4 — `foil_v0` 6-Fencer FIE Foil Cup (2026-12-02, 10-Segment FIE Foil)
> [!NOTE]
> **Ruleset & replay compatibility (Breaking Changes post-`foil_v0`):** `foil_v0` (`python/bots/foil_v0/`) was run on **Phase 7.0 Foil rules** (`OBS_DIM = 48`, `POINT_IN_LINE_HOLD_SECS = 0.250 s`, lunge-only `defender_stops_lunge`) **prior to the Phase 7.0.1 breaking patches** (active parryability vs. walking marches, `0.150 s` / `>= 2.80 m` out-of-measure Point-in-Line establishment, `OBS_DIM` expanded `48 -> 51`, and `ParallelFencingEnv(auto_reset=False)` default). Re-running `foil_v0` bots on Phase 7.0.1+ breaks bit-exact replay compatibility with archived `replays/foil_v0/` hashes. See [python/bots/foil_v0/README.md](python/bots/foil_v0/README.md).

- **Format:** 6 isolated pure-Python heuristic coach sub-agents (`CyrusBot`, `LyraBot`, `VegaBot`, `AltairBot`, `CassioBot`, `DracoBot`; zero RL/ML; pre-season budget: 3 Foil tactical seeds, ≤10 web searches on Foil vs. Épée tactics, ≤200 sim bouts, full access to prior Épée code & postmortems; per-round `.replay.json` adjustment breaks after every round: ≤2 searches, ≤25 bouts, opponent `foil_v0/*.py` strictly off-limits). 5-round Berger Pool (15 bouts, 5T) → Top 4 FIE Seeding (`V/M > Indicator > TS`) → 15-touch DE Semifinals & Final.
- **Final 6-Fencer FIE Foil Pool Seeding (Top 4 to DE):**

| Seed | Bot | V/M | Indicator | TS | TR | Result |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| #1 | **`LyraBot`** | 4/5 (0.80) | +13 | 20 | 7 | **CHAMPION** |
| #2 | `CassioBot` | 4/5 (0.80) | +11 | 22 | 11 | DE Semifinalist |
| #3 | `AltairBot` | 3/5 (0.60) | -2 | 17 | 19 | **Runner-Up** |
| #4 | `DracoBot` | 2/5 (0.40) | -2 | 17 | 19 | DE Semifinalist |
| #5 | `VegaBot` | 1/5 (0.20) | -9 | 13 | 22 | Pool Stage |
| #6 | `CyrusBot` | 1/5 (0.20) | -11 | 12 | 23 | Pool Stage |

- **Direct Elimination (15 Touches + FIE Priority):**
  - *Pre-Semifinal Adjustment Break 5*
  - **Semifinal 1 (`DE_SF1`):** **#1 `LyraBot`** 15–0 #4 `DracoBot` (`3789 ticks, halts=9`)
  - **Semifinal 2 (`DE_SF2`):** #2 `CassioBot` 7–15 **#3 `AltairBot`** (`2853 ticks, halts=0`) — `AltairBot` backed up its R5 `5–2` upset!
  - *Pre-Final Adjustment Break 6 (`LyraBot` & `AltairBot`)*
  - **Championship Final (`DE_FINAL`):** **#1 `LyraBot`** 15–0 #3 `AltairBot` (`2834 ticks, halts=0, HASH VERIFIED`)
- **Champion:** **`LyraBot`** (Coach Lyra) | **Runner-Up:** `AltairBot` | **Semifinalists:** `CassioBot`, `DracoBot`
- **Coach Postmortems (with `foil_v1` & Sabre AI Lessons):**
  - [Coach Lyra (`LyraBot` — Champion)](python/bots/foil_v0/postmortems/lyra_postmortem.md)
  - [Coach Altair (`AltairBot` — Runner-Up)](python/bots/foil_v0/postmortems/altair_postmortem.md)
  - [Coach Cassio (`CassioBot` — #2 Seed / Semifinalist)](python/bots/foil_v0/postmortems/cassio_postmortem.md)
  - [Coach Draco (`DracoBot` — Semifinalist)](python/bots/foil_v0/postmortems/draco_postmortem.md)
  - [Coach Vega (`VegaBot` — 5th)](python/bots/foil_v0/postmortems/vega_postmortem.md)
  - [Coach Cyrus (`CyrusBot` — 6th)](python/bots/foil_v0/postmortems/cyrus_postmortem.md)
- **Key Takeaways:**
  - Every `foil_v0` bot crushed prior `epee_v1` bots `10–0` / `15–0` in Foil mode, confirming that Foil demands a completely distinct tactical stack (torso-only lamé targeting ~35–40 cm closer than Épée forearm sniping, active Right-of-Way preservation, exact 3D blade-tracking parries, and `forte × balance` `bind_loss` exploitation).
  - `LyraBot` authored the most dominant mid-tournament turnaround yet: dropping Round 1 `0–5` to `CassioBot` before upgrading its grace-window `Attack-No` reprises and exact 3D closed-loop `obs[36:39]` parries + `BeatAttack` to rattle off **6 straight wins (`50–2`), including back-to-back `15–0` DE shutouts**.
  - All 18 tournament bouts were archived as `HASH VERIFIED` `.replay.json` + `1280×720` 60 FPS `.mp4` videos under `replays/foil_v0/` with zero self-OOB losses.

---

### Round 5 — `foil_v1` 4-Fencer FIE Foil Cup (2026-12-02, Phase 7.0.1 10-Segment Foil)
> [!NOTE]
> **First Phase 7.0.1 Foil tournament:** `foil_v1` (`python/bots/foil_v1/`) was run on the **Phase 7.0.1 breaking ruleset** (walking-march parryability, `0.150 s` / `>= 2.80 m` out-of-measure `PointInLine`, `OBS_DIM = 51`, `auto_reset=False`, and `1.0 s` Priority En-Garde Halt) with 4 isolated `Model="flash"` coaches. See [python/bots/foil_v1/README.md](python/bots/foil_v1/README.md).

- **Format:** 4 isolated pure-Python heuristic `Model="flash"` coach sub-agents (`IrisBot`, `SoraBot`, `TaroBot`, `KaelBot`; same pre-season and per-round adjustment budgets as `foil_v0`, full access to all prior Épée and `foil_v0` code & postmortems). 3-round FIE Pool (6 bouts, 5T) → All 4 advance to 15-touch DE Semifinals & Final.
- **Final 4-Fencer FIE Foil Pool Seeding (All 4 to DE):**

| Seed | Bot | V/M | Indicator | TS | TR | Result |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| #1 | **`IrisBot`** | 2/3 (0.67) | +4 | 14 | 10 | **CHAMPION** |
| #2 | `SoraBot` | 2/3 (0.67) | -1 | 12 | 13 | **Runner-Up** |
| #3 | `TaroBot` | 1/3 (0.33) | 0 | 10 | 10 | DE Semifinalist |
| #4 | `KaelBot` | 1/3 (0.33) | -3 | 9 | 12 | DE Semifinalist |

- **Direct Elimination (15 Touches + FIE Priority):**
  - **Semifinal 1 (`DE_SF1`):** **#1 `IrisBot`** 15–5 #4 `KaelBot` (`3175` ticks, `0` halts, `HASH VERIFIED`)
  - **Semifinal 2 (`DE_SF2`):** **#2 `SoraBot`** 15–1 #3 `TaroBot` (`2761` ticks, `0` halts, `HASH VERIFIED`)
  - **Championship Final (`DE_FINAL`):** **#1 `IrisBot`** 15–4 #2 `SoraBot` (`3703` ticks, `3` halts, `HASH VERIFIED`)
- **Champion:** **`IrisBot`** (Coach Iris) | **Runner-Up:** `SoraBot` | **Semifinalists:** `TaroBot`, `KaelBot`
- **Coach Postmortems:**
  - [Coach Iris (`IrisBot` — Champion)](python/bots/foil_v1/postmortems/iris_postmortem.md)
  - [Coach Sora (`SoraBot` — Runner-Up)](python/bots/foil_v1/postmortems/sora_postmortem.md)
  - [Coach Taro (`TaroBot` — Semifinalist)](python/bots/foil_v1/postmortems/taro_postmortem.md)
  - [Coach Kael (`KaelBot` — Semifinalist)](python/bots/foil_v1/postmortems/kael_postmortem.md)
- **Key Takeaways:**
  - Phase 7.0.1's walking-march parryability and `OBS_DIM = 51` (`row_reason` + `bind_loss`) completely broke `foil_v0`'s walking-march dominance: `foil_v1` bots routinely defeated `LyraBot` `15–0` in sparring, and all 4 bots finished in a 4-way `1–1` tie after Round 2 before two `5–4` Round 3 thrillers.
  - Both 15-touch DE semifinals had **zero off-target halts** (`3175` and `2761` ticks) and zero self-OOB losses across the entire tournament; `#1 IrisBot` avenged her sole `4–5` Pool R2 loss to `SoraBot` with a `15–4` Championship Final victory.

---

### Round 6 — `sabre_v0` 6-Fencer FIE Sabre Cup (2026-12-03, Phase 7.1.2 10-Segment Sabre)
> [!NOTE]
> **Inaugural FIE Sabre tournament:** `sabre_v0` (`python/bots/sabre_v0/`) was run on the **Phase 7.1.2 Sabre engine** (`weapon="sabre"`, `blade_segments=10`, above-waist `Mask | Torso | Arm` cuts + thrusts, `170 ms` lockout, `120 ms` S2000 anti-whip-over, banned offensive Flèche, 5-line `Quinte (4)` overhead head parry, upright en-garde posture, blade-locked knuckle-bow finger guard, and sideways-flex Sabre anisotropy) with 6 isolated `Model="flash"` coaches. See [python/bots/sabre_v0/README.md](python/bots/sabre_v0/README.md).

- **Format:** 6 isolated pure-Python heuristic `Model="flash"` coach sub-agents (`NeraBot`, `RazeBot`, `MakoBot`, `KoraBot`, `ValkBot`, `ZephBot`; same pre-season and per-round adjustment budgets as `foil_v0`/`foil_v1`, full access to prior Épée & Foil code/postmortems). 5-round Berger Pool (15 bouts, 5T) → Top 4 advance to 15-touch DE Semifinals & Championship Final.
- **Final 6-Fencer FIE Sabre Pool Seeding (Top 4 to DE):**

| Seed | Bot | V/M | Indicator | TS | TR | Result |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| #1 | **`NeraBot`** | 4/5 (0.80) | +13 | 23 | 10 | **CHAMPION** |
| #2 | `RazeBot` | 4/5 (0.80) | +9 | 24 | 15 | **Runner-Up** |
| #3 | `MakoBot` | 4/5 (0.80) | +3 | 21 | 18 | DE Semifinalist |
| #4 | `KoraBot` | 2/5 (0.40) | -1 | 19 | 20 | DE Semifinalist |
| #5 | `ValkBot` | 1/5 (0.20) | -11 | 12 | 23 | Pool Stage |
| #6 | `ZephBot` | 0/5 (0.00) | -13 | 12 | 25 | Pool Stage |

- **Direct Elimination (15 Touches + FIE Priority):**
  - **Semifinal 1 (`DE_SF1`):** **#1 `NeraBot`** 15–2 #4 `KoraBot` (`2147` ticks, `0` sim halts, `HASH VERIFIED`)
  - **Semifinal 2 (`DE_SF2`):** **#2 `RazeBot`** 15–11 #3 `MakoBot` (`3850` ticks, `0` sim halts, `HASH VERIFIED`)
  - **Championship Final (`DE_FINAL`):** **#1 `NeraBot`** 15–8 #2 `RazeBot` (`3781` ticks, `0` sim halts, `HASH VERIFIED`)
- **Champion:** **`NeraBot`** (Coach Nera) | **Runner-Up:** `RazeBot` | **Semifinalists:** `MakoBot`, `KoraBot`
- **Coach Postmortems:**
  - [Coach Nera (`NeraBot` — Champion)](python/bots/sabre_v0/postmortems/nera_postmortem.md)
  - [Coach Raze (`RazeBot` — Runner-Up)](python/bots/sabre_v0/postmortems/raze_postmortem.md)
  - [Coach Mako (`MakoBot` — Semifinalist)](python/bots/sabre_v0/postmortems/mako_postmortem.md)
  - [Coach Kora (`KoraBot` — Semifinalist)](python/bots/sabre_v0/postmortems/kora_postmortem.md)
  - [Coach Valk (`ValkBot` — 5th)](python/bots/sabre_v0/postmortems/valk_postmortem.md)
  - [Coach Zeph (`ZephBot` — 6th)](python/bots/sabre_v0/postmortems/zeph_postmortem.md)
- **Key Takeaways:**
  - Only **2 simultaneous halts across all 18 bouts (`0` across all 3 DE bouts)** and zero self-OOB / zero `Planting` / zero illegal `Fleche` violations across the field.
  - `#1 NeraBot` lost Pool R1 `3–5` to `RazeBot`, then applied Break 1–2 upgrades (2-tier chest parry, outer-measure counter-beat, continuous `sweep_prog` whip cuts, `<= 2.10 m` lunge gate) and zero-regression discipline across Breaks 3–6 to close on a **6-bout winning streak (`50–15`)**, avenging `RazeBot` `15–8` in the Final.
  - Continuous multi-tick wrist sweeps (`v_normal >= 0.95 m/s`), upright-compensated `Quarte`/`Sixte` chest parries, and compact `2–4` tick `Quinte (4)` overhead latches emerged as the defining Phase 7.1.2 Sabre fundamentals.

---

### Round 7 — `sabre_v1` 4-Fencer FIE Sabre Cup (2026-12-03, Phase 7.1.3 Tunable ROM 10-Segment Sabre)
> [!NOTE]
> **Phase 7.1.3 Tunable Per-Weapon Wrist ROM:** `sabre_v1` (`python/bots/sabre_v1/`) was run on the **Phase 7.1.3 Sabre engine** introducing tunable per-weapon wrist ROM (`Sabre 1.45/1.05/1.30 rad > Foil 1.00/1.00/1.00 rad > Épée 0.85/0.85/0.85 rad`), smooth monotonic `sabre_upright` blending (`0.0..-0.75`), flatter `Quinte` (`-0.95 rad`), and firm-contact-only same-substep cut suppression. See [python/bots/sabre_v1/README.md](python/bots/sabre_v1/README.md).

- **Format:** 4 isolated pure-Python heuristic `Model="flash"` coach sub-agents (`AxelBot`, `BrynBot`, `CadeBot`, `DaraBot`; same pre-season and per-round adjustment budgets as `foil_v1`/`sabre_v0`, full access to prior Épée, Foil, and `sabre_v0` code/postmortems). 3-round Pool (6 bouts, 5T) → All 4 advance to 15-touch DE Semifinals & Championship Final.
- **Final 4-Fencer FIE Sabre Pool Seeding (All 4 to DE):**

| Seed | Bot | V/M | Indicator | TS | TR | Result |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| #1 | `AxelBot` | 2/3 (0.67) | +4 | 14 | 10 | DE Semifinalist |
| #2 | **`BrynBot`** | 2/3 (0.67) | -1 | 10 | 11 | **CHAMPION** |
| #3 | `DaraBot` | 1/3 (0.33) | -1 | 9 | 10 | DE Semifinalist |
| #4 | `CadeBot` | 1/3 (0.33) | -2 | 10 | 12 | **Runner-Up** |

- **Direct Elimination (15 Touches + FIE Priority):**
  - **Semifinal 1 (`DE_SF1`):** #1 `AxelBot` 12–15 **#4 `CadeBot`** (`5428` ticks, `0` sim halts, `HASH VERIFIED`)
  - **Semifinal 2 (`DE_SF2`):** **#2 `BrynBot`** 15–14 #3 `DaraBot` (`5783` ticks, `1` sim halt, `HASH VERIFIED`)
  - **Championship Final (`DE_FINAL`):** #4 `CadeBot` 2–15 **#2 `BrynBot`** (`4814` ticks, `1` sim halt, `HASH VERIFIED`)
- **Champion:** **`BrynBot`** (Coach Bryn) | **Runner-Up:** `CadeBot` | **Semifinalists:** `AxelBot`, `DaraBot`
- **Coach Postmortems:**
  - [Coach Bryn (`BrynBot` — Champion)](python/bots/sabre_v1/postmortems/bryn_postmortem.md)
  - [Coach Cade (`CadeBot` — Runner-Up)](python/bots/sabre_v1/postmortems/cade_postmortem.md)
  - [Coach Axel (`AxelBot` — #1 Seed / Semifinalist)](python/bots/sabre_v1/postmortems/axel_postmortem.md)
  - [Coach Dara (`DaraBot` — Semifinalist)](python/bots/sabre_v1/postmortems/dara_postmortem.md)
- **Key Takeaways:**
  - Only **2 simultaneous halts across all 9 bouts (146 total touches)**, zero `Planting`, zero illegal `Fleche`, and zero self-OOB losses.
  - `#2 BrynBot` bounced back from a `0–5` Pool R2 shutout against `DaraBot` to beat `#1 AxelBot` (`5–4`), avenge `DaraBot` (`15–14`) in a 29-touch Semifinal, and dismantle `#4 CadeBot` (`15–2`) in the Final after a Break 4 anti-feint `parry_latch` break and distance-gated riposte upgrade.
