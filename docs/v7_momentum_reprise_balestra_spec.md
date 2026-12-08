# v7 Design Spec: Allometric Footwork Momentum, Balestra, Reprise & Momentum Style Bonuses

## 1. Engine Physics (`crates/sim-core/src/fencer.rs` & `sim_py`)

### A. Continuous Directional Footwork Momentum (`footwork_momentum ∈ [-1.0, +1.0]`)
- Signed in facing-relative coordinates (`+1.0` = full forward march momentum, `-1.0` = full backward retreat momentum).
- **Two-Gear Stride Coupling (purely via step hold duration `hold_t`, zero extra buttons):**
  - **Short / choppy steps (`hold_t < 0.35`, quick taps):** Terminal momentum target **`±0.50` (`+20%` max speed)**. If currently above `|0.50|` from sweeping strides, short steps act as an **active gather / brake**, smoothly bleeding excess momentum down to `±0.50` while keeping Right-of-Way alive so the fencer regains direction-change agility without stopping dead.
  - **Long sweeping strides (`hold_t >= 0.55`, held advance/retreat):** Terminal momentum target **`±1.00` (`+40%` max speed)** — builds more momentum per stride and unlocks maximum march cruising speed and balestra carry, at the cost of higher stamina burn and heavier reversal inertia.
  - Idle `EnGarde` decays `footwork_momentum` smoothly back toward `0.0`.
- **Allometric Height Scaling (`s = height_m / 1.80`):**
  - **Acceleration / momentum ramp rate:** scales as `s^-0.85` (short fencers reach `+20%` agile gear & pivot quickly; tall fencers build speed more gradually due to inertia).
  - **Top-end sustained speed cap:** scales as `s^+0.45` across both gears (`+40%` baseline at `1.80m` → `~+35%` at `1.66m` compact, `~+45%` at `1.94m` tall once fully rolled up).
  - **Direction-change / braking cost:** reversing direction scales `FootworkState::Planting.remaining` by:
    `plant_dur = base_delay * (1.0 + 1.6 * |footwork_momentum|) * s^+1.0`
    with a brief deceleration slide instead of an instantaneous snap to `root_vx = 0.0`.
  - **Target Balance Calibration (`1.66m` vs `1.80m` vs `1.94m`):**
    | Height (`s`) | Accel Rate (`s^-0.85`) | Max Speed Bonus (full gear) | Reversal Plant @ `|m|=1.0` |
    |---|---:|---:|---:|
    | **`1.66m` (`0.922`)** | **`1.07×`** (snappy) | **`+35%`** | `2.40×` base (quick brake) |
    | **`1.80m` (`1.000`)** | `1.00×` | `+40%` | `2.60×` base |
    | **`1.94m` (`1.078`)** | `0.94×` (slower ramp) | **`+45%`** (cruising threat) | `2.80×` base (needs gather-step) |

### B. Balestra & Reprise (Zero Action-Space Change)
Triggered via the existing 6 `FootworkCmd` inputs so all `v6`/`v6.1` models warm-start cleanly:
- **Balestra (forward hop-lunge):** Pressing `Lunge` while `footwork_momentum >= 0.35` (or mid-forward `StepReach`) launches a balestra-boosted lunge (`+12%` initial drive speed, `+10%` reach, slight vertical hip hop).
- **Reprise (forward recovery → second lunge):** Pressing `Lunge` (or `Advance` → `Lunge`) during `LungeHold` or early `LungeRecover` pulls the rear foot forward to the front foot (forward recovery) and immediately chains a second lunge.

### C. Observations (`OBS_DIM: 69 → 71`)
Append 2 normalized floats to ego observations:
- `obs[69] = my_momentum` (`[-1.0, +1.0]`)
- `obs[70] = opp_momentum` (`[-1.0, +1.0]`)

All `v6` / `v6.1` checkpoints warm-start seamlessly by zero-padding the 2 new input columns in the first encoder layer.

### D. Replay & Legacy Backward Compatibility (`momentum_enabled`)
To guarantee that **all pre-`v7` replays (`v1`–`v6.1`) remain 100% deterministic and never desync**:
- Add a boolean config flag `momentum_enabled: bool` (default `true` for new `v7+` matches, **`false` when absent in replay JSON metadata**) on `SimConfig` / `MatchConfig` in `crates/sim-core`, `crates/sim-py`, `crates/sim-wasm`, and `python/fencing_sdk/eval/arena.py`.
- When `momentum_enabled == false`, the engine bypasses the `v7` momentum accumulation, speed/plant scaling, and balestra/reprise state transitions (behaving identically to the `v6` footwork physics), and `footwork_momentum` stays `0.0`.
- `v7+` replays explicitly serialize `"momentum_enabled": true` in their replay header; any legacy replay file lacking this field automatically loads with `momentum_enabled: false` in both the web replay viewer (WASM) and Python playback tools.
- Likewise, all legacy `v3.3–v6.1` bots remain runnable against `v7` bots in live matches via existing `obs[:self._obs_dim]` slicing in `neural.py` / `tactical_v5.py`.

---

## 2. RL Warm-Start & Momentum Style Bonuses

### A. Minimal Autonomous Warm-Start Pipeline (~1.5–2 hours total, no from-scratch retrain)
1. **Stage-1.5 Adversarial Fine-Tuning (warm-started from `v6` Stage-1.5 `u=2000`):** ~500–800 updates so all 37 micro-skills recalibrate advance-lunge carry, balestra bursts, reprise chains, and braking/reversal timing.
2. **Stage-2.2 PFSP League (warm-started from `v6.1` 2-Layer ALiBi Transformer League):** ~400–600 updates so the Transformer learns to exploit `my_momentum` and `opp_momentum` across touches.

### B. New `v7` Momentum & Leap Archetype Style Bonuses (strictly gated on `ep_scored`, `+0.10` each, cap `+0.25`)
Added to `StyleBonusTracker` in `python/rl_skills/tactics_v5_2_league.py`:
1. **High-Momentum Surge Finish** (`OffTheLineBot`, `BoxParryBot`, `SkyHookBot`, `FlecheFlickerBot`, `DynamicFlickerBot`):
   - Reward `+0.10` when scoring with strong forward carry (`max(my_momentum) >= 0.50` in the last `0.8s`) — encouraging authentic high-speed marches, balestra-lunges, and explosive box initiatives.
2. **Forward-Leap / Balestra / Reprise Distance-Close** (`InFighterBot`, `PointControlBot`, `FlecheFlickerBot`, `FootTouchBot`):
   - Reward `+0.10` when scoring right after a forward leap / balestra / reprise or high-speed forward distance-steal (`max(my_vx) >= 2.2 m/s` or balestra/reprise trigger in last `0.8s`) that closes inside an opponent's extension without getting hit.
3. **Opponent-Momentum Counter-Punish** (`PullShortBot`, `HandSniperBot`, `AbsenceBaiterBot`, `PriseDeFerBot`):
   - Reward `+0.10` when scoring while the opponent is over-committed forward (`max(opp_momentum) >= 0.45` in the last `0.8s`) — rewarding defensive counter-attackers and pull-short specialists for punishing opponents who can't brake in time.
