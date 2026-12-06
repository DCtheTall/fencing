# FIE Tournament `v4` Handoff Guide (Neural Skills Edition)

This guide specifies how to set up, benchmark, tune, and run the **`v4` FIE Tournament** when integrating trained **neural `Skill` modules** into the 12 Olympic-archetype bots. It mirrors the `v3`–`v3.3` tournament format while adding a dedicated **Pre-Season Neural Integration & Regression Budget** against `v3.3` baselines.

---

## 1. Roster & Directory Setup

Clone the `v3.3` roster (same 12 Olympic archetypes across 3 weapons) into `v4` directories so prior versions remain immutable benchmarks:

- **Épée (`python/bots/epee_v4/`):** `HandSniperBot`, `PriseDeFerBot`, `FootTouchBot`, `FlecheFlickerBot`
- **Foil (`python/bots/foil_v4/`):** `PointControlBot`, `DynamicFlickerBot`, `InFighterBot`, `AbsenceBaiterBot`
- **Sabre (`python/bots/sabre_v4/`):** `OffTheLineBot`, `PullShortBot`, `BoxParryBot`, `SkyHookBot`
- **Runner (`python/bots/fie_tournament_v4.py`):** Clone from `python/bots/fie_tournament_v3_3.py` and add a `preseason` subcommand (details below).
- **Replays Output:** `replays/v4/{epee,foil,sabre}/` (36 final 15-touch `.replay.json` files: 6 pairings × 2 handedness modes × 3 weapons).

```bash
for w in epee foil sabre; do
  cp -r "python/bots/${w}_v3_3" "python/bots/${w}_v4"
  rm -f "python/bots/${w}_v4/README.md"
  sed -i '' 's/v3_3/v4/g; s/V33/V4/g; s/v3\.3/v4/g' python/bots/${w}_v4/*.py
done
cp python/bots/fie_tournament_v3_3.py python/bots/fie_tournament_v4.py
```

---

## 2. Engine, Observation, & SDK Contract (Do Not Break)

All `v4` bouts run on the exact `v3.3` deterministic physics engine (`sim-core` + `sim-py`):

| Setting | Required Value | Code Pointer |
| :--- | :--- | :--- |
| **Blade Physics** | `blade_segments=16` (anti-S-curve FIE elastic blade) | `crates/sim-core/src/blade.rs` |
| **Action Throttle** | `max_actions_per_sec=15` (`ActionRateLimiter`, rolling 60-fps window) | `python/fencing_sdk/eval/arena.py` |
| **Observation Space** | `OBS_DIM = 67` (`obs[0..64]` kinematics/RoW/stamina + `obs[64..67]` `my_score/15`, `opp_score/15`, `score_limit/15`) | `crates/sim-core/src/obs.rs`, `python/fencing_sdk/obs.py` |
| **Bout-Scale Stamina** | Slowed regen (`High 0.065/s`, `Standard 0.035/s`, `Deep 0.012/s`, `Duck -0.055/s`), burst costs (`-5.5%` Lunge, `-9.5%` Flèche), **+10% halt recovery** | `crates/sim-core/src/fencer.rs`, `crates/sim-core/src/sim.rs` |
| **Zero-Sum 60-Pt Stats** | `FencerStats.from_60pt(torque, whip, move_speed, dir_speed, burn_eff, regen)` — exact 60-point budget, each stat in `[4, 16]` | `python/fencing_sdk/types.py`, `crates/sim-core/src/fencer.rs` |
| **Shared SDK Skills & Tempo** | `StaminaRecover`, `DefensiveParry`, `BeatPrep`, `CloseQuartersInfight`, `self.tempo` (`TempoObserver`) | `python/fencing_sdk/skills/`, `python/fencing_sdk/tempo.py` |

### Integrating Neural Skills into Bots
- Wrap each trained RL policy as a standard `fencing_sdk.Skill` subclass (implementing `reset(obs)`, `step(obs) -> RawAction`, `is_done(obs) -> bool`) so it composes seamlessly with `self.runner` inside `FencerAgent.decide(obs)` (`python/fencing_sdk/agent.py`).
- **Action-rate discipline:** Neural skills are subject to the exact same `15 aps` `ActionRateLimiter` as scripted skills. Avoid noisy frame-to-frame jitter in discrete commands (`footwork`, `arm`, `line`, `stance`) or quantize continuous wrist outputs slightly if the policy exceeds the throttle budget.
- **Handedness symmetry:** Every matchup is evaluated in both **RvR** (`left_handed=False` vs `False`) and **RvL** (`left_handed=False` vs `True`). Ensure neural skills operate in the ego-centric `ObservationView` frame (`obs.raw`, `obs.same_handed`, `AimSolver`) so they generalize to both hands.
- **Inference speed & determinism:** Run neural inference on CPU in `eval()` / `torch.no_grad()` (or ONNX/NumPy weights) with deterministic greedy/seeded sampling so replay hashes remain reproducible.

---

## 3. Tournament Structure & Budgets

### Phase 0 — Pre-Season Neural Skill Integration Budget (New in `v4`)
**Goal:** Wire neural skills into each bot's `decide(obs)` state machine and **prove** that the neural skills improve performance over the scripted `v3.3` baseline before the official tournament starts.

- **Budget per Bot:** Up to **12 simulated 10-touch bouts** against **prior `v3.3` bots** (e.g., 2 batches of 6 bouts: facing the 3 `v3.3` opponents in RvR + RvL, and optionally a mirror bout against its own `v3.3` self!).
- **Recommended `preseason` CLI subcommand to add to `fie_tournament_v4.py`:**
  ```bash
  PYTHONPATH=python .venv/bin/python python/bots/fie_tournament_v4.py preseason \
    --weapon epee --bot HandSniperBot --bouts 6 --seed 8400 --score-limit 10
  ```
  - Pits `bots.<weapon>_v4.<Bot>` against `bots.<weapon>_v3_3` opponents (including optional `--include-mirror` to pit `v4` directly against its own `v3.3` version!).
  - **Acceptance Gate:** Keep a neural skill integration only if the `v4` bot matches or beats its `v3.3` baseline on **V/M or Touch Indicator (`TS - TR`)** and does not regress catastrophically in `RvL` or stamina pacing. If a neural skill hurts a particular trigger window, narrow its gating conditions (e.g. measure, stamina, RoW, or score state) within the 12-bout pre-season budget.

### Phase 1 — FIE Poules (Official Group Stage)
- **Format:** Full round-robin per weapon across all 4 `v4` bots, **RvR + RvL** (12 bouts per weapon, 6 matches per bot).
- **Rules:** `score_limit=5`, `bout_duration_secs=180.0`, `max_ticks=10800`, `blade_segments=16`, `max_actions_per_sec=15`.
- **Seeding Tiebreakers (FIE Standard):** `V/M` (Win Rate) → `Indicator (TS - TR)` → `Touches Scored (TS)`.
- **Seeds:** Use fresh deterministic `v4` seed bases (e.g. Épée `8501`, Foil `8601`, Sabre `8701`, with `+50` offset for `RvL`).
- **Command:**
  ```bash
  for w in epee foil sabre; do
    PYTHONPATH=python .venv/bin/python python/bots/fie_tournament_v4.py poules --weapon $w
  done
  ```

### Phase 2 — Modest Mid-Season Adaptation Budget
**Goal:** Allow each bot to adapt to the live `v4` field based **strictly on Poule match logs/scouting** (no peeking at opponent source code or weights!).

- **Budget per Bot:** **1 lean batch of 4–6 simulated 10-touch bouts** (`score_limit=10`, `bout_duration_secs=360.0`, `max_ticks=24000`, `max_aps=15`), **no web searches** (matching the lean `v3.3` budget).
- **Allowed Adjustments:**
  - Trigger thresholds & gating between neural skills and scripted SDK skills (measure, `self.tempo`, `obs.is_trailing`, `obs.is_la_belle`, `obs.my_stamina`, `obs.same_handed`).
  - Small 60-point stat fine-tuning (`FencerStats.from_60pt(...)`) to complement the bot's neural skill cadence.
  - **No** retraining RL models from scratch mid-season (keep weights frozen from Pre-Season so mid-season tests tactical integration, not extra RL compute).
- **Command:**
  ```bash
  PYTHONPATH=python .venv/bin/python python/bots/fie_tournament_v4.py sim \
    --weapon epee --bot FlecheFlickerBot --bouts 4 --seed 8810 --score-limit 10
  ```

### Phase 3 — FIE Direct Elimination (DE) Finals (15-Touch)
- **Format:** `#1 vs #4` (SF1), `#2 vs #3` (SF2), **Gold Final** (SF1 W vs SF2 W), **Bronze Bout** (SF1 L vs SF2 L).
- **Rules:** `score_limit=15`, `bout_duration_secs=540.0`, `max_ticks=32400`, `blade_segments=16`, `max_actions_per_sec=15`.
- **Command:**
  ```bash
  PYTHONPATH=python .venv/bin/python python/bots/fie_tournament_v4.py de \
    --weapon epee --seeds Bot1,Bot2,Bot3,Bot4
  ```

### Phase 4 — Final 15-Touch Replay Suite Export
- **Format:** All 6 pairings × 2 handedness modes (`RvR` + `RvL`) × 3 weapons = **36 full 15-touch replays** saved under `replays/v4/{epee,foil,sabre}/V4_<BotA>_vs_<BotB>_{RvR,RvL}_s<seed>.replay.json`.
- **Command:**
  ```bash
  PYTHONPATH=python .venv/bin/python python/bots/fie_tournament_v4.py replays
  ```
- **Visual Playback:** Drop any `.replay.json` onto the WebGPU viewer (`http://127.0.0.1:5174/?render=cel3d`, or `?render=cel3d&lights=0` for lights-out light-painting mode).

---

## 4. Fair-Play & Evaluation Rules

1. **Match Scouting Only:** During Pre-Season and Mid-Season, tune each bot using only observed bout outcomes, scores, durations, and telemetry—do **not** inspect rival bot Python code or hardcode opponent names.
2. **Preserve Archetype Identity:** Each bot should keep its signature weapon setup (grip, blade firmness, rest arc, shoe color) and Olympic fencing archetype while using neural skills to sharpen execution.
3. **No Sub-Agent Bot Tuning:** Tune bots sequentially in the main loop so budgets are strictly accounted for.
4. **Verify Cross-Version Progress:** After DE Finals, run a quick benchmark summary comparing `v4` vs `v3.3` (win rate & net touch differential) to quantify the real-world gain from neural skills.

---

## 5. Documentation & Deliverables Checklist

When `v4` completes, update:
- [ ] `python/bots/epee_v4/README.md`, `python/bots/foil_v4/README.md`, `python/bots/sabre_v4/README.md` — document which neural skills were added, pre-season `v4 vs v3.3` delta, mid-season adjustments, DE podium, and 15-touch round-robin standings.
- [ ] `python/bots/README.md` — add the `v4` row to the master version table (including any new neural-skill dependencies or breaking changes).
- [ ] Highlight **2 exciting 15-touch replays per weapon** from `replays/v4/` (especially close La Belle `14–14` bouts or showcases where a neural skill clearly decided the exchange).

---

## 6. Key Code Pointers

- **Tournament Runner Reference:** `python/bots/fie_tournament_v3_3.py`
- **Arena Evaluator & Replay Export:** `python/fencing_sdk/eval/arena.py` (`run_match`, `ActionRateLimiter`)
- **Agent Base & Skill Runner:** `python/fencing_sdk/agent.py` (`FencerAgent`, `SkillRunner`)
- **Typed Observations (`OBS_DIM = 67`):** `python/fencing_sdk/obs.py` (`ObservationView`, `BatchObservationView`)
- **Existing Scripted Skills:** `python/fencing_sdk/skills/{blade.py,footwork.py,tactical.py}`
- **Tempo & Fatigue Observer:** `python/fencing_sdk/tempo.py` (`TempoObserver`)
- **Prior Baseline Bots (`v3.3`):** `python/bots/{epee,foil,sabre}_v3_3/`
- **Master Version History:** `python/bots/README.md`
