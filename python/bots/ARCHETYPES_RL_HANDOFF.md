# 12 Olympic Fencing Archetypes — RL Low-Level Strategy Handoff

This document summarizes all **12 weapon-archetype bots** (`4 Épée`, `4 Foil`, `4 Sabre`) developed across `v2`–`v3.3`, including their **real-world Olympian inspiration**, **tactical research**, **design philosophy**, **evolved `v3.3` loadouts & 60-point stats**, and **concrete low-level RL strategy skill ideas** each archetype inspires.

> **Why use these for low-level RL strategy skills?**  
> Each archetype was designed around a distinct Olympic fencing micro-meta (distance manipulation, blade-taking, infighting, pull-short defense, broken-time disruption, etc.) and stress-tested across sequential FIE tournaments (`v2`, `v2.1`, `v3`, `v3.1`, `v3.2`, `v3.3`) under `15 aps` throttling, `16`-segment elastic blades, bout-scale stamina (`+10%` halt recovery, `-5.5%` lunge / `-9.5%` flèche burst costs), and `OBS_DIM = 67` score awareness. Decomposing their strengths into **modular low-level RL skills** (`fencing_sdk.Skill` subclasses) lets a higher-level policy or tactical state machine compose specialized neural skills cleanly.

---

## Quick Reference: All 12 Archetypes (`v3.3` Loadouts)

Stats format: `FencerStats.from_60pt(torque, whip, move_speed, dir_speed, burn_eff, regen)`.

| Weapon | Bot | Olympian Inspiration | Grip / Blade | `v3.3` 60-pt Stats | Core Archetype |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Épée** | `HandSniperBot` | **Koki Kano** (JPN) | French / Extra-Firm `0.0 cm` | `(12, 5, 10, 11, 11, 11)` | Counter-offensive hand/wrist sniper |
| **Épée** | `PriseDeFerBot` | **Yannick Borel** (FRA) | Pistol / Extra-Firm `0.0 cm` | `(16, 5, 10, 8, 11, 10)` | Heavy blade-taking & phone-booth pressure |
| **Épée** | `FootTouchBot` | **Rubén Limardo** (VEN) | Pistol / Firm `0.7 cm` | `(9, 7, 12, 13, 10, 9)` | Low-line tempo chess & toe-pick counter |
| **Épée** | `FlecheFlickerBot` | **Romain Cannone** (FRA) | Pistol / Flexible `0.95 cm` | `(8, 12, 12, 10, 10, 8)` | Spatial disruptor, duck-invite & flèche/flick |
| **Foil** | `PointControlBot` | **Alessio Foconi** (ITA) | Pistol / Extra-Firm `0.0 cm` | `(13, 5, 9, 11, 12, 10)` | Classical Italian tempo & point control |
| **Foil** | `DynamicFlickerBot` | **Cheung Ka-long** (HKG) | Pistol / Flexible `0.8 cm` | `(8, 11, 10, 11, 10, 10)` | Long-range floating-point march & flicks |
| **Foil** | `InFighterBot` | **Lee Kiefer** (USA) | Pistol / Flexible `0.9 cm` | `(8, 11, 7, 13, 12, 9)` | Distance-stealing & close-quarters infighter |
| **Foil** | `AbsenceBaiterBot` | **Alexander Choupenitch** (CZE) | Pistol / Firm `0.3 cm` | `(10, 6, 11, 11, 12, 10)` | Absence-of-blade vacuum & pull-short counter |
| **Sabre** | `OffTheLineBot` | **Oh Sang-uk** (KOR) | Pistol / Flexible `0.0 cm` | `(7, 9, 15, 11, 10, 8)` | Explosive 4m-box bursts & probing march |
| **Sabre** | `PullShortBot` | **Áron Szilágyi** (HUN) | Pistol / Firm `0.0 cm` | `(10, 7, 12, 13, 10, 8)` | Economy of motion & pull-short counter-cutter |
| **Sabre** | `BoxParryBot` | **Sandro Bazadze** (GEO) | Pistol / Extra-Firm `0.0 cm` | `(14, 8, 7, 11, 11, 9)` | Heavy 4m-box presence & stand-ground parries |
| **Sabre** | `SkyHookBot` | **Eli Dershwitz** (USA) | Pistol / Flexible `0.0 cm` | `(8, 14, 10, 10, 10, 8)` | High-line prep & whip-over sky-hook cuts |

---

## 1. Épée Archetypes (`python/bots/epee_v3_3/`)

Épée has **no Right-of-Way**, full-body target (mask to toe), and a `40 ms` double-touch lockout window. The `v3`–`v3.3` meta centers on **measure control, hand/foot target selection, bind leverage, and anti-double-touch discipline when trailing**.

### 1.1 `HandSniperBot` — **Koki Kano** (Paris 2024 Olympic Gold)
- **Code:** `python/bots/epee_v3_3/hand_sniper_bot.py`
- **Design Philosophy:** Exploits French grip (`+5.5 cm` reach, slightly softer bind torque) to win the outer-edge neutral game without committing into heavy blade binds. Uses provocative micro-probes (`CheckStep`), quick wrist/forearm "tinker" half-lunges, occasional low foot probes to pull the opponent's guard down, and second-intention counter-opposition stop-hits.
- **Research & Tournament Findings:**
  - Research on Kano's Paris 2024 Gold run highlighted *provocative distance-probing* and *second-intention forearm sniping* rather than passive back-foot posting.
  - Because French grip trades bind torque for reach, `v3`–`v3.3` stat tuning shifted points into `torque (12)` and stamina (`burn_eff 11, regen 11`) so it can survive `PriseDeFerBot`'s pressure and win 15-touch endurance bouts (**v3.3 DE Gold**).
  - **Score-state discipline (`v3.2+`):** When trailing (`obs.is_trailing`), suppresses risky simultaneous counter-hits in favor of pull-short misses or clean `ParryRiposte` to avoid conceding double touches.
- **Low-Level RL Skill Inspiration:**
  - **`HandSnipeProbe`:** Short-horizon skill operating at `2.05–2.55 m` that reads `obs.opp_hand_pos` & `obs.opp_arm_ext`, timing quick wrist/forearm half-lunges or stop-hits while retreating out of double-touch range (`+1` single light, `-0.7` double touch when trailing).

### 1.2 `PriseDeFerBot` — **Yannick Borel** (Paris 2024 Silver, Rio 2016 Team Gold)
- **Code:** `python/bots/epee_v3_3/prise_de_fer_bot.py`
- **Design Philosophy:** Maximum blade torque (`16/16`) + extra-firm straight blade. Traps opponents in a "phone booth" of suffocating forward pressure, taking the opponent's foible with forte-on-foible binds (`Sixte → Octave`, `Quarte → Septime`), heavy `BeatAttack`s, and sudden single-tempo opposition lunges or flèches.
- **Research & Tournament Findings:**
  - Research on Borel emphasized *constant forward measure pressure* and *taking the blade on the preparation* rather than waiting for an attack.
  - Proven to be the **hardest Épée counter to `FlecheFlickerBot`** (`+13` net in `v3.2`, swept `15–10` / `15–10` in `v3.3`), because stiff high-torque binds sweep flexible curved blades completely offline.
  - Mid-season `v3.1+` tuning balanced stamina (`burn_eff 11, regen 10`) so Deep-stance pressure doesn't exhaust leg stamina before touch 12.
- **Low-Level RL Skill Inspiration:**
  - **`BindAndFinish` (Prise-de-Fer):** Continuous wrist-torque + closing-step skill triggered when `obs.blade_gap_m < 0.35 m`; rewarded for gaining bind dominance (`obs.opp_bind_loss > 0.3`), sweeping the opponent's tip off-axis, and finishing with an opposition thrust without getting counter-hit.

### 1.3 `FootTouchBot` — **Rubén Limardo** (London 2012 Olympic Gold)
- **Code:** `python/bots/epee_v3_3/foot_touch_bot.py`
- **Design Philosophy:** Hyper-agile (`dir_speed 13, move_speed 12`) clinical distance chess. Uses micro-bounces, `CheckStep` tempo probes, and deceptive high-line `Quarte` feints to lift the opponent's bell guard before diving into low-line toe/ankle/knee lunges timed specifically to the opponent's forward half-step.
- **Research & Tournament Findings:**
  - Research on Limardo's style highlighted *low-risk patience* and *high-to-low vertical level changes* timed to opponent forward weight transfer (when the front foot is planted and cannot retract).
  - Consistent top contender (multiple `14–15` La Belle thrillers against `PriseDeFerBot` in `v3.2`), though vulnerable in `RvL` against `HandSniperBot` when opposite-hand geometry exposes its leading wrist during a low dive.
- **Low-Level RL Skill Inspiration:**
  - **`FeintHighFootPick`:** Vertical level-change skill that uses `self.tempo` / `obs.closing_speed_mps` to detect an opponent's forward step, flashes a high-line feint to lift `obs.opp_tip_y`, then executes a low-angle toe/flank lunge and immediate recovery.

### 1.4 `FlecheFlickerBot` — **Romain Cannone** (Tokyo 2020 Olympic Gold)
- **Code:** `python/bots/epee_v3_3/fleche_flicker_bot.py`
- **Design Philosophy:** Unorthodox spatial disruptor using a flexible `0.95 cm` curved blade and high whip (`12`). Mixes dramatic low `Stance.DUCK` invitations beneath the opponent's point, "broken-time" advance-and-freeze pauses, explosive `Fleche` bursts from unexpected measure, and angled whip-flicks around the bell guard.
- **Research & Tournament Findings:**
  - Research on Cannone's Tokyo 2020 upset run emphasized *rhythm disruption* (freezing mid-advance to break opponent timing) and *ducking under straight extensions* to counter-attack the flank.
  - Because `v3.1+` introduced `-9.5%` burst stamina cost per flèche, `v3.2`–`v3.3` tightened its flèche window (`2.02–2.42 m`) and bumped `torque` (`6 → 8`) so it stops burning stamina on blocked long-range flèches against `PriseDeFerBot`.
- **Low-Level RL Skill Inspiration:**
  - **`BrokenTimeDisrupt` / `DuckCounterFlick`:** Timing-disruption skill that varies cadence (`IDLE` freeze vs. sudden burst), ducks under high extensions (`obs.opp_tip_y > 1.15 m`), and fires either an explosive flèche or whip-flick around the guard.

---

## 2. Foil Archetypes (`python/bots/foil_v3_3/`)

Foil enforces **Right-of-Way (RoW)**, torso-only valid target, `300 ms` lockout, and off-target halts (resuming at the halt location at FIE `t.22.5` `3.50 m` distance for `v4+`). Bouts are long (`120–250 s`), making **stamina pacing (`High` stance recovery) and close-quarters infighting** decisive.

### 2.1 `PointControlBot` — **Alessio Foconi** (World #1 / Italian School)
- **Code:** `python/bots/foil_v3_3/point_control_bot.py`
- **Design Philosophy:** Classical Italian Foil technician with an extra-firm straight blade (`0.0 cm`), high torque (`13`), and strong stamina efficiency (`12`). Prioritizes clean RoW structure: patient `CheckStep` tempo checks, razor-sharp `Sixte`/`Quarte` `ParryRiposte`, structured `BeatAttack`s, tight `Disengage`s, and surgical torso lunges.
- **Research & Tournament Findings:**
  - Research on Italian Foil (Foconi / Marini) emphasized *tight point-on-target discipline* (minimizing wide swings that degrade CoM balance and leak off-targets) and *controlled marches* that punish premature counter-attacks.
  - Dominated `v3.3` Poules (`5–1`, `+12`) and consistently counters `DynamicFlickerBot` (`+13` net in `v3.2`) by shutting down whip flicks with straight-line tempo pressure.
- **Low-Level RL Skill Inspiration:**
  - **`ItalianMarchAndFinish`:** RoW-preserving compound march skill that maintains `obs.have_row`, tracks `obs.opp_tip_pos` to execute minimal-displacement `Disengage`s around attempted parries, and finishes cleanly on valid torso target (penalizing off-targets and balance loss).

### 2.2 `DynamicFlickerBot` — **Cheung Ka-long** (Tokyo 2020 & Paris 2024 Double Olympic Gold)
- **Code:** `python/bots/foil_v3_3/dynamic_flicker_bot.py`
- **Design Philosophy:** Long-range floating-point attacker with a flexible `0.8 cm` curved blade and high whip (`11`). Keeps a floating, deceptive point during compound marches, evades parries via `Disengage`, fires over-the-guard whip `Flick`s in the `1.74–2.04 m` sweet spot, and uses quick breakouts to escape close pockets.
- **Research & Tournament Findings:**
  - Research on Cheung Ka-long highlighted *long-measure floating-point marches* (delaying final extension to read the defender's parry) and *flicking over tight guards* to the shoulder/upper back.
  - **Hard counter discovered in tournaments:** `InFighterBot` consistently countered `DynamicFlickerBot` (`+16` net in `v3.2`) by collapsing inside `1.50 m` where the flick arc jams. `v3.3`'s earlier breakout trigger (`dist < 1.62 m`) enabled a `15–13` SF1 DE upset over `#1` seed `PointControlBot`.
- **Low-Level RL Skill Inspiration:**
  - **`FloatingPointFlick`:** Medium-range (`1.65–2.10 m`) wrist-whip skill that holds an ambiguous high/floating tip until the defender commits to a parry line, then whips a downward/angulated flick onto the valid upper torso while avoiding off-target mask/arm grazes.

### 2.3 `InFighterBot` — **Lee Kiefer** (Tokyo 2020 & Paris 2024 Double Olympic Gold)
- **Code:** `python/bots/foil_v3_3/in_fighter_bot.py`
- **Design Philosophy:** Relentless distance-stealer and close-quarters specialist (`dir_speed 13, burn_eff 12, whip 11`, flexible `0.9 cm` blade). Steals measure with sudden advances and rapid `CheckStep` reversals, ducks into dynamic `ParryRiposte`, and dominates `< 1.60 m` infighting using retracted-arm torso angulations and close flicks.
- **Research & Tournament Findings:**
  - Research on Lee Kiefer emphasized *fearless distance collapse*, *rapid direction changes*, and *retracted-arm close-pocket hits* (pulling the elbow back/down to clear the torso and land valid torso touches at `< 1.35 m` where straight-arm fencers overshoot or trigger corps-à-corps).
  - **Multi-version Foil champion** (`5–1`, `+32` in `v3.3`, DE Gold in `v3.2` & `v3.3`), proving that close-quarters infighting + stamina efficiency is the strongest Foil meta pillar.
- **Low-Level RL Skill Inspiration:**
  - **`ClosePocketInfight`:** Specialized `< 1.55 m` skill combining `Arm.RETRACT` / `Arm.EXTEND` switching, `Stance.DUCK`, lateral wrist angulation, and micro-footwork to land valid torso touches without triggering corps-à-corps or off-target hits.

### 2.4 `AbsenceBaiterBot` — **Alexander Choupenitch** (Tokyo 2020 Olympic Bronze)
- **Code:** `python/bots/foil_v3_3/absence_baiter_bot.py`
- **Design Philosophy:** Defensive counter-time artist (`burn_eff 12, move_speed 11, dir_speed 11`, firm `0.3 cm` blade). Creates a deliberate *absence-of-blade vacuum* (dropping the blade into `Octave`/`Seconde`) so marchers cannot find the blade to beat; uses pull-short `CheckStep`s to draw `ATTACK_NO`, snaps into dynamic `ParryRiposte`, and punishes over-extended preparations.
- **Research & Tournament Findings:**
  - Research on Choupenitch focused on *giving the opponent "nothing to hit"* (absence of blade) to force sloppy searches, then immediately counter-attacking into preparation or pulling short to take RoW.
  - **Notable handedness insight (`RvR` vs `RvL`):** Handed `InFighterBot` its ONLY loss in both `v3.2` (`15–6`) and `v3.3` (`15–10`) in `RvR`, but suffered a massive **17–18 touch swing in `RvL`** (`6–15 → 15–7`) because left-handed absence invitations invert the inside line. Prime target for an **RL handedness-aware defense skill**!
- **Low-Level RL Skill Inspiration:**
  - **`AbsenceVacuumAndPullShort`:** Defensive skill trained across both `same_handed=True` and `same_handed=False` that keeps `obs.blade_gap_m` wide during an opponent's march, triggers `ATTACK_NO` via timed retreat/check-step, and immediately converts into a high-percentage riposte or flèche.

---

## 3. Sabre Archetypes (`python/bots/sabre_v3_3/`)

Sabre has **Right-of-Way**, above-waist cutting/thrusting target, `170 ms` lockout, no offensive flèche, and ultra-fast `4m`-box exchanges (`35–90 s` per 15-touch bout). Handedness (`RvR` vs `RvL`) produces huge swings (`14–16` touches) because cut angles and `Quarte`/`Tierce`/`Quinte` parries mirror across the centerline.

### 3.1 `OffTheLineBot` — **Oh Sang-uk** (Paris 2024 Olympic Gold)
- **Code:** `python/bots/sabre_v3_3/off_the_line_bot.py`
- **Design Philosophy:** Explosive speedster (`move_speed 15, dir_speed 11`, flexible blade) combining blistering off-the-line 4m-box bursts with Oh Sang-uk's *patient probing march* (pausing mid-march to herd defenders toward the rear boundary or draw a premature pull-short), plus feint-high → flank cuts and `BeatAttack`s vs `Point-in-Line`.
- **Research & Tournament Findings:**
  - Research on Oh Sang-uk's Paris 2024 Gold run emphasized *dual-gear 4m-box pacing* (mixing immediate explosions with deceptive slow marches) and *long-reach compound cuts*.
  - In `v3.3`, a single targeted fix — switching from `Quarte` to `Tierce` + `BeatAttack` in `Tierce` against left-handed opponents (`not obs.same_handed`) — flipped its `0–3` RvL Poule slump into `2–1` RvL in finals and a **`15–14` La Belle DE Gold** over `BoxParryBot`.
- **Low-Level RL Skill Inspiration:**
  - **`DualGearBoxMarch`:** 4m-box initiation & march skill that modulates advance cadence (burst vs. hesitation probe) based on `obs.distance_m`, `self.tempo.opp_speed_mps`, and `obs.same_handed`, finishing with a feint-high flank/chest/mask cut.

### 3.2 `PullShortBot` — **Áron Szilágyi** (3× Individual Olympic Gold: 2012, 2016, 2020)
- **Code:** `python/bots/sabre_v3_3/pull_short_bot.py`
- **Design Philosophy:** Economy-of-motion master (`dir_speed 13, move_speed 12, torque 10`, firm blade). Uses sharp mid-strip braking and tempo checks to make long attacks fall short by inches, draws premature extensions, and punishes opponent recovery with instant counter-time cuts or crisp `ParryRiposte`.
- **Research & Tournament Findings:**
  - Research on Szilágyi highlighted *razor-thin pull-short distance control* (making the attacker miss by centimeters without surrendering the entire piste) and *instantaneous reversal from retreat to counter-cut*.
  - **Hard counter discovered in tournaments:** `BoxParryBot` was the strongest cross-version counter (`+16` to `+20` net across `v3`–`v3.3`) because passive retreating handed `BoxParryBot` free RoW and room to set up marches. Needs an active RL *stop-cut / beat-into-march* counter when the opponent refuses to over-commit!
- **Low-Level RL Skill Inspiration:**
  - **`PullShortCounterCut`:** High-precision distance-braking skill that maintains the exact edge of opponent lunge reach (`2.05–2.35 m`), baits `obs.opp_lunging`, pulls back just enough to force `obs.opp_recovering`, and explodes forward into an unopposed recovery cut.

### 3.3 `BoxParryBot` — **Sandro Bazadze** (World #1 / European Champion)
- **Code:** `python/bots/sabre_v3_3/box_parry_bot.py`
- **Design Philosophy:** Heavy physical 4m-box presence (`torque 14, dir_speed 11, burn_eff 11`, extra-firm blade). Stands its ground on defense (`retreat_on_parry=False`), uses torque-heavy `Quarte`/`Tierce`/`Quinte` `ParryRiposte`, disrupts marches with adaptive `PointInLine`, and punishes passive defenders with heavy `BeatAttack`s and indirect flank/arm cuts.
- **Research & Tournament Findings:**
  - Research on Bazadze emphasized *standing firm in the box* (absorbing attacks with strong blade parries rather than retreating to the back line) and *asserting physical blade dominance*.
  - Highest overall round-robin consistency in Sabre (`5–1`, `+33` in `v3.3`; `5–1` in `v3.2`), hard-countering both `PullShortBot` (`+16`) and `SkyHookBot` (`+15`).
- **Low-Level RL Skill Inspiration:**
  - **`StandGroundBoxParry`:** Reactive defense skill that predicts incoming cut line (head `Quinte`, chest `Quarte`, flank `Tierce`/`Seconde`) from `obs.opp_tip_pos` / `obs.opp_tip_vel` and executes a high-torque blade interception + immediate riposte without giving up piste ground.

### 3.4 `SkyHookBot` — **Eli Dershwitz** (2023 World Champion)
- **Code:** `python/bots/sabre_v3_3/sky_hook_bot.py`
- **Design Philosophy:** Relentless work-rate whip specialist (`whip 14`, flexible blade). Uses crisp high-line `Quarte`/`Prime` preparations to launch explosive overhead *sky-hook* mask cuts and sweeping whip-over flank cuts (`feint_high=True`) that bend around a static parry guard.
- **Research & Tournament Findings:**
  - Research on Dershwitz focused on *high-tempo wrist-whip cuts* that wrap over the defender's blade guard (sky-hooks to the top of the mask or whipping down onto the flank).
  - Produced one of the biggest `RvR → RvL` handedness swings (`16` touches in `v3.2`, `19` touches in `v3`): when left-handed, its whip-over sky-hook drops across the opposite shoulder line where right-handed flank guards are exposed.
- **Low-Level RL Skill Inspiration:**
  - **`WhipOverSkyHook`:** High-whip curved-trajectory cut skill that uses blade flexibility (`16`-segment elastic whip) to bend the tip over/around an active parry guard (`obs.opp_line`), rewarded for clean valid cuts that bypass `GuardBlock` / `BladeContact`.

---

## 4. Recommended Low-Level RL Strategy Skill Roadmap

Rather than training 12 separate monolithic policies, these 12 archetypes naturally distill into **8 reusable low-level RL strategy skills** that can be plugged into any `v4` bot's `decide(obs)` state machine:

| # | Low-Level RL Skill | Inspired By | Primary Weapons | Key `ObservationView` Inputs | Core Reward Signal |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **`MeasureControlProbe`** | Kano, Limardo, Szilágyi | All 3 | `distance_m`, `closing_speed_mps`, `tempo`, `my_stamina`, `rear_wall_margin_m` | Baited opponent lunge/miss (`opp_recovering`) + low stamina burn |
| 2 | **`HandAndFootSnipe`** | Kano, Limardo | Épée | `opp_hand_pos`, `opp_tip_y`, `distance_m`, `is_trailing` | Single-light valid hit (`+1.0`), penalize double touch when trailing |
| 3 | **`PriseDeFerBind`** | Borel, Foconi, Bazadze | Épée, Foil, Sabre | `blade_gap_m`, `opp_bind_loss`, `opp_tip_pos`, `same_handed` | Positive `opp_bind_loss` + blade deflection + follow-up hit |
| 4 | **`ClosePocketInfight`** | Kiefer, Cannone | Foil, Épée | `distance_m < 1.6`, `arm_ext`, `stance`, `opp_tip_pos` | Valid torso/flank touch without corps-à-corps halt or off-target |
| 5 | **`DynamicParryRiposte`** | Bazadze, Foconi, Choupenitch | All 3 | `opp_tip_pos`, `opp_tip_vel`, `opp_arm_ext`, `same_handed`, `opp_has_row` | Blade parry (`Parry-Riposte` RoW gain) + fast riposte hit |
| 6 | **`PullShortCounter`** | Szilágyi, Choupenitch | Sabre, Foil, Épée | `distance_m`, `opp_lunging`, `opp_recovering`, `rear_wall_margin_m` | Force opponent miss (`ATTACK_NO` / `opp_recovering`) + counter touch |
| 7 | **`CompoundMarchAndWhip`** | Cheung, Oh, Dershwitz | Foil, Sabre | `have_row`, `opp_line`, `blade_gap_m`, `distance_m`, `same_handed` | Maintain RoW + bypass parry via disengage/flick/sky-hook + valid touch |
| 8 | **`BrokenTimeDisrupt`** | Cannone, Oh | Épée, Sabre | `tempo.opp_tempo_hz`, `opp_stamina_est`, `distance_m`, `is_la_belle` | Surprise hit on stalling/fatigued opponent with clean stamina discipline |

### Key Implementation Reminders for RL Training
- **Train with both `same_handed=True` (RvR) and `same_handed=False` (RvL):** Tournament data showed `14–18` touch swings in Foil and Sabre when switching hands (`AbsenceBaiterBot`, `OffTheLineBot`, `SkyHookBot`). Randomizing `p2_left_handed` during skill training is essential.
- **Respect the `15 aps` `ActionRateLimiter`:** Include action-change regularization or frame-skip (e.g., 4–6 ticks per decision = `10–15 Hz`) during RL training so learned skills transfer cleanly to the official `15 aps` tournament runner.
- **Use `v3.3` bots as training opponents & regression benchmarks:** See `python/bots/TOURNAMENT_V4_GUIDE.md` for the Pre-Season `v4 vs v3.3` validation protocol.
