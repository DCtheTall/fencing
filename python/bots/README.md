# Fencing Simulator Bot Versions (`v2` → `v3.3`)

This directory tracks the iterative evolution of the 12 Olympic-archetype bots (4 Épée, 4 Foil, 4 Sabre) across sequential FIE tournaments, physics upgrades, and SDK expansions.

## Version Overview & Breaking Changes

| Version | Key Simulation / SDK Changes | Breaking Changes vs Prior Version | Replay Directory |
| :--- | :--- | :--- | :--- |
| **`v2`** | Anti-S-curve 16-segment blade physics, 12 Olympic archetypes, rolling 60-fps `15 aps` throttle (`ActionRateLimiter`), close-range stalemate fixes | Introduced `15 aps` action-change cap; `OBS_DIM = 64` (added `opp_hand_pos`) | `replays/v2_round2_15aps/` |
| **`v2.1`** | First sequential FIE tournament (5-touch Poules → mid-season 1 web search + ≤16 sim bouts → 15-touch DE) | None (same physics & `OBS_DIM = 64`) | `replays/v2_1/` |
| **`v3`** | **Bout-scale stamina physics** (~4× slower drain/regen, **+10% halt recovery** instead of 100%/50% reset); added `TempoObserver` (`self.tempo`) + shared Skills (`StaminaRecover`, `DefensiveParry`, `BeatPrep`, `CloseQuartersInfight`); mid-season 60-pt stat tuning | **Physics breaking change:** touches & off-targets only recover +10% stamina (no full reset) | `replays/v3/` |
| **`v3.1`** | **Explosive burst stamina costs** (`-5.5%` lunge, `-9.5%` flèche) + ~2.2× higher active drain (keeping slow idle regen & +10% halt recovery) | **Physics breaking change:** lunges/flèches incur immediate burst drain; unpaced 15-touch Foil/Sabre bouts now hit `0%` stamina | `replays/v3_1/` |
| **`v3.2`** | **Absolute score & bout limit in observation** (`my_score`, `opp_score`, `score_limit`, `touches_to_win`, `opp_touches_to_win`, `is_trailing`, `is_la_belle`); Épée anti-double-touch comeback mode when trailing; La Belle stamina dumps | **Observation breaking change:** `OBS_DIM` expanded from `64` → `67` (`obs[64..67]`) | `replays/v3_2/` |
| **`v3.3`** | **Organic body-movement dynamics** in `sim-core` (second-order springs on pelvis/torso/off-arm/recoil/head, momentum-coupled off-arm counterbalance, blade-to-torso recoil, smooth 1D noise foot-lift & knee/elbow variation, en-garde bounce with hand isolation, fatigue breathing); **75% smaller mid-season budget** (4 bouts, no web search) | **Kinematics change:** second-order body/posture dynamics & recoil coupling (same `OBS_DIM = 67`) | `replays/v3_3/` |
| **`v4`** | **Group A Neural Footwork Skills** (`skills_v0_footwork_evasion_policy.ts.pt` wrapped as `fencing_sdk` `Skill` subclasses with `footwork_only=True` + `abort_on_opp_row=True` support); isolated footwork-only integration vs `v3.3` | **Runtime dependency:** frozen TorchScript CPU inference (`15 Hz` / `frame_skip=4`); **`v4` beats `v3.3` `15–9` (`62.5%`, `+10` Ind)** overall (`Sabre 6–2 +13`, `Foil 6–2 +7`, `Épée 3–5 -10`) | `replays/v4/` |

## Per-Version Documentation
Each version folder (`{epee,foil,sabre}_{v2,v2_1,v3,v3_1,v3_2,v3_3}/README.md`) documents the exact per-bot tactical adjustments, 60-point stat allocations, tournament results, and breaking changes for that weapon and version.
