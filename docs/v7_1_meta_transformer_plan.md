# v7.1 Design & Training Plan: 0.5 Hz Bout-Scale In-Context Meta-Transformer

## 1. Goal
Add a **Tier-3 Bout-Scale Strategic Controller** (`BoutMetaTransformer`) above our existing `v7` 5–7.5 Hz Tactics Transformer (`Tier 2`) and 15 Hz Micro-Skill GRUs (`Tier 1`) on the proven 12-bot `v7` foundation — **before** scaling the roster and infighting mechanics in `v8`.

Specifically, `v7.1` targets **mid-bout opponent modeling and adaptation** across a 15-touch bout:
- Reading what an opponent is doing over the first 2–4 touches (e.g., aggressive high-momentum surges, pull-short traps, heavy binds, absence-of-blade flicks).
- Dynamically switching strategic posture mid-bout (e.g., shifting Sabre `v7` out of over-committed high-gear surges when facing a tight counter-timer like `v6.1` or `PullShortBot`, or switching to `PRESS_SURGE` when trailing late).

---

## 2. Architecture: 3-Tier Hierarchy

```text
Tier 3 (NEW): BoutMetaTransformer   [0.5 Hz & touch resets] -> Strategic Mode m ∈ {0..5} + temp
      │  (Residual logit bias Δlogits[skill_id, m, 10] + optional mode_oh[6] input)
      ▼
Tier 2 (v7):  TacticalOptionTransformer [5.0–7.5 Hz]       -> Tactical Option ∈ {0..9}
      │
      ▼
Tier 1 (v7):  MultiSkillGRU (A/B/C)     [15 Hz]            -> 6D Motor Commands -> sim-core (60 Hz)
```

### A. `BoutMetaTransformer` Spec (`python/rl_skills/meta_transformer.py`)
- **Model:** 2-layer Pre-LN ALiBi Causal Transformer (`d_model=128`, `n_layers=2`, `n_heads=4`, `seq_len=64`, ~400K params) with rolling KV-cache preserved across the entire 15-touch bout.
- **Decision cadence:** Fires on **every touch reset** AND every **2.0 seconds (`0.5 Hz`)** during long phrases. A full 15-touch bout is ~25–60 tokens — fitting completely inside `seq_len=64`.
- **Compute overhead:** `~0.08 ms` once every ~120 physics ticks (`0.0007 ms/frame` amortized — negligible on both desktop and Miyoo Flip v2).

### B. Meta-Observation Token (`META_OBS_DIM = 40`)
Aggregated over the just-completed segment / touch:
1. **Bout & Score Context (8):** `my_score/15`, `opp_score/15`, `score_diff/15`, `time_remaining`, `last_touch_outcome (-1/0/+1)`, `consec_losses/5`, `consec_wins/5`, `segment_dur_s/5`.
2. **Matchup & Biomechanics (9):** `arch_oh[4]`, `weapon_oh[3]`, `my_height_norm`, `opp_height_norm` (+ `same_handed` folded or 10th).
3. **Opponent Behavior Profile over Last Segment (11):** `opp_mean_dist`, `opp_min_dist`, `opp_max_fwd_mom`, `opp_mean_mom`, `opp_lunge_rate`, `opp_parry_rate`, `opp_blade_contact_rate`, `opp_mean_closing_vel`, `opp_mean_arm_ext`, `opp_low_stance_rate`, `opp_high_gear_frac`.
4. **Self Plan & Execution Summary (11):** `prev_mode_oh[6]`, `my_max_fwd_mom`, `my_mean_dist`, `my_blade_contact_rate`, `my_high_gear_frac`, `my_stamina_end`.

### C. 6 Universal Strategic Modes (`m ∈ {0..5}`)
1. `0: PRESS_SURGE` — High-momentum forward march, balestra bursts, box initiative.
2. `1: GATHER_PROBE` — Agile `+20%` choppy-step probes, feints, broken-time rhythm.
3. `2: COUNTER_TRAP` — Absorb forward momentum, pull short, stop-hit / counter-attack.
4. `3: BLADE_DOMINATE` — Heavy beats, binds, prise-de-fer, opposition drives.
5. `4: EVADE_ANGLE` — Absence of blade, flicks, esquive/void, off-angle whip-overs.
6. `5: CLOSE_INFIGHT` — Crash-in jam, reprise chains, close infighting remises.

### D. Zero-Degradation Conditioning Interface (Residual Logit Bias)
- The Meta-Transformer outputs `mode_m ∈ {0..5}` and a bounded temperature multiplier `τ ∈ [0.65, 1.35]`.
- Mode `m` indexes a small learned **residual logit bias table** `Δlogits[num_skills=8, num_modes=6, num_options=10]` (initialized from fencing category priors at small scale `±0.25`, clamped to `[-2.5, +2.5]`) added directly to Tier-2's `opt_logits` before sampling:
  `final_logits = v7_tactics_logits + Δlogits[skill_id, m]`
- **Why this works on the first try:** At update 0, the bot preserves 100% of `v7` skill quality with zero collapse, and every mode immediately nudges Tier-2 toward coherent tactical families without retraining Tier-1 or Tier-2 from scratch.

---

## 3. Two-Phase `v7.1` Training Regime (~1.5 hours total)

### Phase 1 — Multi-Touch Bout Meta-RL (Frozen `v7` Tactics, ~45 min × 3 parallel weapons)
- **Script:** `python/rl_skills/meta_v7_1_rl.py` (supports `--weapon {epee,foil,sabre}`, `--updates 400`, `--bout-score-limit 10`).
- **Environment:** `N = 128` parallel **multi-touch bouts** (`score_limit = 10` touches during training so every rollout spans multiple touches and forces cross-touch adaptation; KV-cache resets only on full bout end, **never** on touch reset!).
- **Opponent Pool (Designed to Force In-Context Adaptation):**
  - **40% Diverse Frozen Champions:** `v7`, `v6.1`, `v5.2`, `v4.5` across all 4 archetypes, heights, and handedness.
  - **30% Fixed-Mode Exploiters:** `v7` opponents locked to a single hidden strategic mode (`PRESS_SURGE`, `COUNTER_TRAP`, `BLADE_DOMINATE`, `EVADE_ANGLE`, etc.) — guarantees that reading the opponent in touches 1–2 and counter-picking yields huge, unambiguous reward!
  - **30% Self-Play PFSP Snapshots:** Historical `v7.1` Meta-Transformer snapshots (prevents cyclic exploitation and encourages mixed strategies / second-intention conditioning).
- **Reward Shaping:**
  - `+1.0` / `-1.0` per touch scored / conceded.
  - `+2.0` / `-2.0` bout victory / loss terminal bonus.
  - Small `+0.05` **adaptation bonus** when switching mode after a loss and scoring the next touch (encourages active exploration of mode switches early in training, annealed to `0.0` in the final 25%).
  - Entropy regularization (`ent_coef = 0.03`) to prevent collapsing to a single static mode.

### Phase 2 (Optional) — Light Joint Co-Adaptation (~25 min × 3 parallel weapons)
- Only if Phase 1 shows strong gains and we want even tighter Tier-2/Tier-3 synergy: unfreeze Tier-2 (`lr = 4e-5`) with `mode_oh[6]` zero-padded into Tier-2's input (`108 → 114`) for ~200 updates.

---

## 4. Verification & Success Criteria (`v7.1` vs. `v7.0`)
1. **Direct 15-Touch A/B (`v7.1` vs. `v7.0`):** 96 bouts (Olympic + `1.80m`) — specifically tracking:
   - Overall Win Rate & Indicator (`target: >= 55%+` over `v7.0`, especially reversing Sabre `v7` vs `v6.1`!).
   - **Late-Bout Split:** Touches `1–5` WR vs. Touches `8–15` WR (verifying genuine mid-bout adaptation!).
   - **Comeback Rate:** Win rate when trailing by `>= 3` touches.
2. **Adaptation Diagnostic:** Measure mode distribution against fixed-style opponents (e.g., `PullShortBot` vs. `OffTheLineBot`) to confirm `BoutMetaTransformer` actually picks distinct counter-modes rather than collapsing to one constant mode.
3. **48 `v7.1` 15-Touch Replays** + `fie_tournament_v7_1.py` once verified.
