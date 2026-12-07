# v5.2 PFSP League + 36 Archetype Style Bonuses Plan

## Opponent Pool Mix (v5.2 League)
- **45% PFSP Self-Play League**: Frozen `v5.1` + rolling `v5.2` snapshots covering **all 4 archetypes including mirrors** (`(s + 0, 2, 4, 6) % 8`) and **per-handedness (`RvR`/`RvL`) PFSP weighting**, prioritized toward whichever opponent archetype/handedness currently has the lowest win rate against us.
- **15% Stochastic Self-Play (`T = 0.6`)**: Opponent snapshot samples non-deterministically so policies learn variance and secondary-chain defense.
- **25% Frozen Prior-Gen Anchors**: `10%` live `v4.5` + `8%` live `v4.4` + `7%` live `v3.3` bots (prevents specializing to a single prior version's timing).
- **15% Targeted Stress Drills**:
  - ~40% sudden single-tempo ambushes (`force_attack` ticks `0–1`, `2.1–2.5m`)
  - ~35% rear-wall traps (`< 1.8m`) and La Belle / trailing Épée anti-double states
  - ~25% weapon disruption stress (`V45PointInLine`+`V45BoxLaunch` Sabre, close-pocket+`V45AbsenceOfBlade` Foil, `V45EpeeHandPick`+`LungeFoot` Épée)

## Concrete Engineering Fixes Discovered in `v5.1` Evaluation
1. **Cosine LR Decay + Best-Checkpoint Selection**: In `v5.1`, Foil (`7–1 +27` vs `v4.5` at `u=1000` → `3–5 -6` at `u=2000`) and Épée (`6–2 +14` → `5–3 +6`) peaked mid-run and oscillated under constant `lr=1.5e-4`, while Sabre kept climbing (`2–6` → `4–4`). Add cosine LR decay (`1.5e-4 → 3e-5`) and run a fast live-bout validation gate every `200` updates to save `best_policy.ts.pt` automatically.
2. **Fix `OffTheLineBot` (Sabre) `MarchPause` stall**: `[0] Oh_DualGear_4mBox_Init` spent `35%` of ticks in `MarchPause`, forfeiting RoW off the 4m line (`0–2` vs `v4.5`, `0–2 -26` vs `v4.4`). Replace passive `MarchPause` pressure with aggressive box-tempo options + fast-box style bonus.
3. **Include `v4.4` in the Prior-Gen Anchor**: Training only against `v4.5` + `v3.3` caused Sabre `v5.1` to crush `v3.3` (`7–1 +42`) and tie `v4.5` (`4–4 -1`), while dropping `1–7` to `v4.4`. Splitting the 25% anchor across `v4.5`/`v4.4`/`v3.3` prevents single-version overfitting.
4. **Handedness-Aware PFSP (`RvR` vs `RvL`)**: Foil `v5.1` dominated `RvL` (`3–1 +10` vs `v4.5`, `3–1 +29` vs `v4.4`) while trailing `RvR` (`0–4` vs `v4.5`, `1–3` vs `v4.4`). Tracking PFSP win rates separately by `(archetype, handedness)` automatically allocates extra `RvR` reps to Foil.

## 36 Archetype Style Bonuses (Strictly Gated on `ep_scored`, `+0.10` each, capped at `+0.25`)

### Épée
1. **HandSniperBot (Kano)**: (a) `dist >= 2.05m` arm/hand snipe (`V45EpeeHandPick`/`LungeArm`), (b) laser point (`|wrist_omega| < 2.0`, `my_arm_ext > 0.80`), (c) clean single-light while trailing/tied.
2. **PriseDeFerBot (Borel)**: (a) blade contact (`blade_gap < 0.22m`) within `0.8s`, (b) bind/coule finish (`V45PriseDeFer`/`V45OppositionBind`/`V45CouleGlide`), (c) closing pressure (`closing_speed > 0.5`, `dist < 1.95m`).
3. **FootTouchBot (Limardo)**: (a) low-line finish (`tip_y < 0.55m` or `LungeFoot`/`V45LimbStopHitFoot`), (b) high-to-low feint (`tip_y > 1.15m` within `0.8s` prior), (c) tempo-chess punish (`closing_speed > 0.4` or `opp_recovering`).
4. **FlecheFlickerBot (Cannone)**: (a) flèche burst (`my_vx > 2.2` or `V45FlecheBurst`), (b) flick whip speed (`|wrist_omega|` / tip-speed spike on flick), (c) broken-time/duck-void (`DUCK` or `IdleFreeze` within `0.8s`).

### Foil
5. **PointControlBot (Foconi)**: (a) parry-riposte (`blade_gap < 0.20m` or parry within `0.8s` with `have_row`), (b) surgical low-whip point (`|wrist_omega| < 2.2` on `V45PrecisionThrust`/`LungeTorso`), (c) mid-measure march (`1.55–2.20m`, `have_row`).
6. **DynamicFlickerBot (Cheung)**: (a) high-whip flick snap (`V45AngledFlick`/`V45UnderGuardFlick`), (b) long-reach floating march (`dist >= 1.85m`, `have_row`, `AdvanceFloat`/`CheckFwd`), (c) pocket breakout counter (`dist < 1.65m` or `opp_lunging` → `RetreatBreakout`/`Breakout`).
7. **InFighterBot (Kiefer)**: (a) close-pocket finish (`dist < 1.50m`), (b) retracted-arm infighting (`my_arm_ext < 0.45` or `RetractClose`/`V45InfightingPrimeQuinte` within `0.6s`), (c) distance-steal collapse (`closing_speed > 1.0` from `> 2.1m` into `< 1.65m`).
8. **AbsenceBaiterBot (Choupenitch)**: (a) absence-of-blade setup (`blade_gap > 0.45m` or `V45AbsenceOfBlade`/`AbsenceBounce` within `0.8s`), (b) counter-in-prep (`opp_arm_ext > 0.45` without losing RoW), (c) long lunge (`dist >= 1.95m`).

### Sabre
9. **OffTheLineBot (Oh)**: (a) lightning box burst (`<= 1.4s` with `have_row`), (b) compound line-change within `0.6s`, (c) full-reach lunge speed (`my_vx > 2.0`, `dist >= 1.90m`).
10. **PullShortBot (Szilágyi)**: (a) pull-short punish (`opp_recovering` within `0.8s` of `V45PullShort`/`MicroRetreat`), (b) slip-distance discipline (`rear_wall_margin > 1.6m`), (c) crisp direct counter-cut (`V45EdgeCutArc`/`SabreCutMask` within `0.4s` of regaining RoW).
11. **BoxParryBot (Bazadze)**: (a) stand-your-ground parry-riposte (`blade_gap < 0.22m` or parry within `0.8s` while `|my_vx| < 0.8`), (b) torque blade-beat (`V45BladeBeat`/`V45LowLineSweepParry` within `0.8s`), (c) heavy march pin (`have_row`, `opp_wall_margin < 3.0m`).
12. **SkyHookBot (Dershwitz)**: (a) whip-over tip speed (`|wrist_omega_pitch|` / tip-speed spike on `V45SabreWhipOver`/`V45SkyhookCounter`), (b) high-prep overhead snap (`my_wrist_pitch > 0.30` within `0.6s`), (c) long-arm counter-cut (`opp_lunging` or `opp_arm_ext > 0.55` at `dist >= 1.85m`).
