# v8 Plan: 18 Modern Olympians, Infighting Mechanics (`#40–#48`), & Autonomous 3-Tier Training

## 1. Engine Foundation (Already Live in `5026eae`, `OBS_DIM = 71`)
- **Sword-Arm Translational Blade-Binding:** Sweeping the defender's sword upper-arm/forearm against the side/edge of the opponent's blade applies firm push-out, full-blade linear carry, and `bind_loss` wrist torque suppression (up to `0.72`) while preserving FIE rules (`BodyDeflect` only).
- **Deep Infighting Retraction:**
  - **Prime (1):** High-shoulder clear in front of mask + extra `+15°` downward pronation pitch.
  - **Quinte (5):** High behind shoulder for overhead infighting clearance.
  - **Duck (`Stance.LOW`) + Septime (7):** Deep front-of-torso retraction for low-inside infighting.
- **Self-Forearm Collision:** Prevents blade clipping through the fencer's own forearm during deep retractions.
- **Legacy Replay Compatibility:** Gated behind `infighting_enabled` (`true` for new matches, `false` when absent in pre-`v8` replay JSONs).

---

## 2. 18-Bot Olympic Roster (6 per Weapon, Named After Olympic Inspirations)

### Épée (6 Olympians)
| Bot Name | Inspiration | Height / Hand / Grip / Firmness | Core Identity |
|---|---|---|---|
| `KanoBot` | Koki Kano (JPN) | `1.73m`, R, French, Extra-Firm | Score-aware anti-double hand sniper |
| `BorelBot` | Yannick Borel (FRA) | `1.96m`, R, Pistol, Extra-Firm | Towering blade-crushing prise-de-fer & overhead Prime infighting |
| `LimardoBot` | Rubén Limardo (VEN) | `1.79m`, L, Pistol, Firm | Low-line foot-touch & Duck-Septime specialist |
| `CannoneBot` | Romain Cannone (FRA) | `1.80m`, R, French, Medium | Explosive flèche, flick & balestra surprise |
| **`KongBot` *(NEW)*** | **Vivian Kong (HKG)** | **`1.78m`, Left-Handed, Pistol, Firm** | **Absorptive southpaw distance-trap, angled line bind & clutch counter-attack** |
| **`ParkBot` *(NEW)*** | **Park Sang-young (KOR)** | **`1.77m`, Right-Handed, Pistol, Firm** | **Explosive balestra → forward-recovery reprise piston & close infighting** |

### Foil (6 Olympians)
| Bot Name | Inspiration | Height / Hand / Grip / Firmness | Core Identity |
|---|---|---|---|
| `FoconiBot` | Alessio Foconi (ITA) | `1.74m`, R, Pistol, Firm | Crisp point-control, parry-riposte & sword-arm infight trap |
| `CheungBot` | Cheung Ka Long (HKG) | `1.93m`, L, Pistol, Flexible (`1.5cm`) | Towering broken-time dynamic flicker & breakout |
| `KieferBot` | Lee Kiefer (USA) | `1.66m`, L, Pistol, Medium (`1.0cm`) | Compact infighting dynamo (Prime/Quinte/Duck-Septime + Sword-Arm trap) |
| `ChoupenitchBot` | Alexander Choupenitch (CZE) | `1.94m`, R, Pistol, Flexible (`1.5cm`) | Absence-of-blade baiter & long-range punish |
| **`BianchiBot` *(NEW)*** | **Guillaume Bianchi (ITA)** | **`1.78m`, Right-Handed, Flexible (`2.5cm`)** | **"The Frogman" — deep-crouch duck voids, Duck-Septime infighting & sword-arm trap (zero classical parries)** |
| **`MassialasBot` *(NEW)*** | **Alexander Massialas (USA)** | **`1.89m`, Left-Handed, Firm (`0.5cm`)** | **Cerebral southpaw *misura* controller, Point-in-Line & counter-time parry** |

### Sabre (6 Olympians)
| Bot Name | Inspiration | Height / Hand / Grip / Firmness | Core Identity |
|---|---|---|---|
| `OhBot` | Oh Sang-uk (KOR) | `1.92m`, R, Flexible | Dual-gear box initiative & long-reach compound finish |
| `SzilagyiBot` | Áron Szilágyi (HUN) | `1.80m`, R, Firm | Razor-edge pull-short & anti-box disruptor |
| `BazadzeBot` | Sandro Bazadze (GEO) | `1.86m`, R, Extra-Firm | Heavy box parry wall & armored march punish |
| `DershwitzBot` | Eli Dershwitz (USA) | `1.83m`, R, Flexible | Skyhook arm counter & high-prep whip-over |
| **`HeathcockBot` *(NEW)*** | **Colin Heathcock (USA)** | **`1.85m`, Right-Handed, Medium** | **2024–2026 staccato 4m stutter-step gather prep → explosive balestra cut** |
| **`SameleBot` *(NEW)*** | **Luigi Samele (ITA)** | **`1.93m`, Left-Handed, Firm** | **Towering southpaw counter-time maestro, tight parry-riposte & centerline point thrust** |

---

## 3. 9 New Tier-1 Micro-Skills (`37 → 46` Total, Shared + Signature + `v8` Infighting)

### Group A — Footwork / Evasion (`8 → 11` skills)
- **`A8 (#40) Balestra_Burst_Entry`** (`epee, foil, sabre` — **shared**): Builds `v7` forward momentum `>= 0.35` and launches an explosive balestra hop-lunge (`ParkBot`, `HeathcockBot`, `OhBot`, `CannoneBot`).
- **`A9 (#41) Stutter_Step_Gather_Feint`** (`sabre, foil` — **shared**): Rapid choppy `+20%` gather-step hesitation in the 4m box to freeze opponent reads, then explodes or pulls short (`HeathcockBot`, `CheungBot`, `SzilagyiBot`).
- **`A10 (#42) Deep_Crouch_Duck_Void`** (`foil, epee` — **shared**): Sustained `Stance.LOW` duck voiding chest/high-line thrusts while countering upward (`BianchiBot`, `KieferBot`, `KongBot`).

### Group B — Blade Defense (`13 → 16` skills)
- **`B13 (#43) Sword_Arm_Blade_Trap`** (`foil, epee` — **shared `v8` infighting defense**): Sweeps the sword arm/forearm into the opponent's blade shaft at `< 1.35m` to trigger `v8` translational carry + `bind_loss` while smothering their point (`BianchiBot`, `KieferBot`, `FoconiBot`, `ParkBot`).
- **`B14 (#44) Counter_Time_Parry_Punish`** (`epee, foil, sabre` — **shared**): Launches a half-probe to provoke a stop-hit/counter-attack, then immediately parries and ripostes (`SameleBot`, `MassialasBot`, `KongBot`, `BazadzeBot`).
- **`B15 (#45) Southpaw_Angled_Line_Trap`** (`epee, foil` — **shared**): Retreating angled Point-in-Line + opposition bind punishing forward-momentum entries (`KongBot`, `MassialasBot`, `KanoBot`).

### Group C — Offense / Execution (`16 → 19` skills)
- **`C16 (#46) Overhead_Prime_Quinte_Infight`** (`foil, epee` — **shared `v8` infighting offense**): Uses `v8` deep retracted `Prime` (1) / `Quinte` (5) high-shoulder clearance at `< 1.35m` to hook over the opponent's guard for downward infighting touches (`KieferBot`, `ParkBot`, `FoconiBot`, `BorelBot`).
- **`C17 (#47) Low_Septime_Duck_Infight`** (`foil, epee` — **shared `v8` infighting offense**): Drops into `Stance.LOW` Ducking pose + `v8` deep retracted `Septime` (7) pocket to void high-line attacks and drive a close low-inside thrust/flick (`BianchiBot`, `KieferBot`, `LimardoBot`, `KongBot`).
- **`C18 (#48) Forward_Reprise_Chain`** (`epee, foil, sabre` — **shared**): Lunge → forward-recovery `v7` reprise second lunge when opponent pulls short or retreats (`ParkBot`, `HeathcockBot`, `OhBot`, `CannoneBot`).

---

## 4. Autonomous Overnight `v8` Training Pipeline (~4.0–4.5 Hours Total)
1. **Stage-1 Targeted Pretrain (3 parallel groups, ~35 min):** Warm-start `v7` Stage-1.5 GRUs with zero-padded `skill_oh` expansion (`8→11`, `13→16`, `16→19`) and train the 9 new micro-skills (`u=1000`, `blade_segments=8`).
2. **Stage-1.5 Adversarial Co-Training (`u=1000`, ~35 min):** Fine-tune all **46/46** skills head-to-head with expanded pairing matrix (including `v8` infighting offense vs. `Sword_Arm_Blade_Trap` and `Balestra`/`Reprise` vs. `Counter_Time`!).
3. **Stage-2.2 PFSP Tactics Transformer League (3 parallel weapons, `u=750`, ~95 min):** Expand `8 → 12` tactical skills per weapon (zero-padded warm-start from `v7`), add **`v8` infighting style bonuses** (Prime/Quinte overhead infight, Duck+Septime low infight, Sword-Arm bind counter), and train all 6 Olympians per weapon.
4. **Stage-3 Bout-Scale Meta-Transformer (3 parallel weapons, `u=350`, ~65 min):** Expand `arch_oh` `4 → 6`, enable **gated archetype meta-style rewards (`+0.12`) from update 1**, `±8cm` + `1.80m` height jitter, learned strength gate `g ∈ [0,1]`, and 50% PFSP self-play.
5. **Wiring, Benchmarks & 18-Bot FIE Tournament (~15 min):**
   - Wire `python/bots/{epee,foil,sabre}_v8/` with Olympic names (`KanoBot`, `BorelBot`, ..., `KongBot`, `ParkBot`, `BianchiBot`, `MassialasBot`, `HeathcockBot`, `SameleBot`) + `fie_tournament_v8.py`.
   - Benchmark **`v8` vs. `v7.1`, `v7.0`, and `v5.2–v3.3`** (Olympic & `1.80m`).
   - Run the 6-fencer FIE Poule + DE tournament per weapon and generate fresh `replays/v8/{epee,foil,sabre}/` 15-touch replays, then commit cleanly!
