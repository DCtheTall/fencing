# Modern Olympic Fencing Archetypes & Expanded Roster Research (v8+ Planning)

This document maps the modern Olympic fencing meta (Paris 2024 / 2024–2026 FIE World Cup circuit) onto our simulator's biomechanics (`height_m`, `left_handed`, `french_grip`, `firmness`, `rest_arc_cm`, 60-pt stats), `v7` physics (**2-gear directional momentum**, **gather-braking**, **balestra**, **reprise**), and our **37-skill library** (`A0–A7`, `B0–B12`, `C0–C15`).

The goal is breadth: **21 candidate Olympians (7 per weapon)** representing genuinely distinct visual styles, tactical identities, and adversarial RL training challenges — so we can cherry-pick the strongest 6–12 additions for future versions.

---

## 1. Current 12-Bot Baseline & Tactical Gaps

| Weapon | Current 4 Archetypes | Key Gaps in Current Meta / Adversarial Training |
|---|---|---|
| **Épée** | `HandSniperBot` (Kano, 1.73m French), `PriseDeFerBot` (Borel, 1.96m Pistol), `FootTouchBot` (Limardo, 1.79m), `FlecheFlickerBot` (Cannone, 1.80m) | Missing a **tall patient defensive anchor**, a **left-handed absorptive counter-attacker**, a **high-tempo bounce-and-reprise swarm**, a **high-sixte French-grip baiter**, and a **body-fade counter-timer**. |
| **Foil** | `PointControlBot` (Foconi, 1.74m), `DynamicFlickerBot` (Cheung, 1.93m), `InFighterBot` (Kiefer, 1.66m), `AbsenceBaiterBot` (Choupenitch, 1.94m) | Missing an **unorthodox low-crouch void/evasion artist**, a **slow hypnotic open-blade marcher**, a **high-momentum balestra/reprise grinder**, a **tall southpaw distance/line controller**, and a **heavy blade-takeover steamroller**. |
| **Sabre** | `OffTheLineBot` (Oh, 1.92m), `PullShortBot` (Szilágyi, 1.80m), `BoxParryBot` (Bazadze, 1.86m), `SkyHookBot` (Dershwitz, 1.83m) | Missing the defining 2024–2026 **staccato 4m stutter-step prep**, a **single-tempo long-range advance-lunge specialist**, an **erratic broken-time disruptor**, a **tall southpaw counter-timer**, a **prep-crasher**, and an **armored attack-remise grinder**. |

---

## 2. Expanded Épée Candidate Roster (7 Olympians)

### E1. Vivian Kong (HKG) — *Absorptive Southpaw Distance-Trap*
- **Profile:** `1.78m`, **Left-Handed**, Pistol Grip, `FIRM`, `rest_arc_cm=0.0` | High Agility/Timing/Footwork.
- **Why she looks & bouts differently:** Floats backward at deceptive distance, inviting right-handers to over-extend into her angled southpaw inside/wrist line, then shifts instantaneously from passive absorption into explosive counter-attacks when trailing.
- **Existing Skill Fit:** `A1 Pull_Short_Whiff_Punish`, `B9 Opposition_Counter_Hit_Shield`, `B12 Counter_Attack_Bind_Out`, `C3 Limb_Stop_Hit_Snipe`, `C8 Epee_Bell_Guard_Hand_Pick`.
- **New Skill / Adversarial Value:** Forces every right-handed épée bot to solve **left-handed retreating traps** and punishes `v7` forward-momentum over-commitment (`v7_opp_mom_punish`).

### E2. Gergely Siklósi (HUN) — *Patient Geometric Anchor & Second-Intention Riposte*
- **Profile:** `1.94m`, Right-Handed, Pistol Grip, `EXTRA_FIRM` | High Reach/Blade Control/Composure (low aggression).
- **Variant Contrast vs. Borel (`PriseDeFerBot`, 1.96m):** Borel drives forward to crush blades; Siklósi is a **tall defensive fortress** who absorbs pressure, refuses to break structure, and finishes with surgical low-line/counter-parry ripostes.
- **Existing Skill Fit:** `B0 Active_Parry_Deflect`, `B4 Circular_Counter_Parry`, `B7 Low_Invitation_Parry_Riposte`, `B10 Low_Line_Sweep_Parry_Riposte`, `C1 Precision_Thrust_360`.
- **New Skill / Adversarial Value:** Trains aggressive bots (`Cannone`, `Borel`, `El-Sayed`) to break through a **tall patient wall** using compound feints and second-intention instead of single-tempo drives.

### E3. Kazuyasu Minobe (JPN) — *High-Sixte French-Grip Invito Baiter*
- **Profile:** `1.77m`, Right-Handed, **French Grip (pommelled)**, `FIRM` | High Finger Dexterity/Timing/Footwork.
- **Variant Contrast vs. Kano (`HandSniperBot`, 1.73m):** Kano plays tight low-profile anti-double sniping; Minobe holds a **high sixte invitation** that deliberately teases the opponent into searching for a blade that is 5 cm further away than it looks, then derobes/snipes wrist or flank.
- **Existing Skill Fit:** `C7 Derobement_Blade_Evade`, `C8 Epee_Bell_Guard_Hand_Pick`, `C9 Under_Guard_Flank_Flick`, `C13 False_Beat_Bait_Entry`, `A1 Pull_Short_Whiff_Punish`.
- **New Skill Opportunity:** `#43 Sixte_Invito_Wrist_Trap` (holds high-sixte invitation → instant derobement + wrist counter on opponent blade search).

### E4. Mohamed El-Sayed (EGY) — *High-Tempo Bounce-and-Swarm Hand-Hunter*
- **Profile:** `1.82m`, Right-Handed, Pistol Grip, `MEDIUM` | Max Footwork/Acceleration/Explosiveness.
- **Why he looks & bouts differently:** Constant athletic bouncing and sudden **Push + Attack** surges (`v7` choppy-gather → full-gear burst + balestra) targeting the hand/wrist *on the march* before opponents can set their point.
- **Existing Skill Fit:** `A0 Micro_Spacing_Footwork`, `C12 Attack_In_Prep_Snap`, `C8 Epee_Bell_Guard_Hand_Pick`, `A7 Crash_In_Jam_Evade`.
- **New Skill Opportunity:** `#40 Balestra_Burst_Entry` (explicitly builds `v7` momentum `>= 0.35` and fires a balestra-boosted hand/chest strike). Stress-tests slow/patient anchors (`Siklósi`, `Kano`).

### E5. Park Sang-young (KOR) — *Explosive Clutch Reprise & Close-Infighting Piston*
- **Profile:** `1.77m`, Right-Handed, Pistol Grip, `FIRM` | Max Explosiveness/Stamina/Infighting.
- **Why he looks & bouts differently:** Compact speedster who thrives on **second-wave reprises** and sudden flèches — if his first lunge falls short or is parried, he immediately chains a `v7` forward-recovery **Reprise** or crashes into close infighting remises.
- **Existing Skill Fit:** `A3 Fleche_Crossing_Burst`, `A7 Crash_In_Jam_Evade`, `C6 Infighting_Close_Remise`, `B8 Infighting_Prime_Quinte_Parry`.
- **New Skill Opportunity:** `#41 Forward_Reprise_Chain` (lunge → instant forward-recovery reprise on opponent retreat/parry). Directly weaponizes `v7` reprise physics!

### E6. Auriane Mallo-Breton (FRA) — *Relentless Centerline March & Deep-Lunge Lockout*
- **Profile:** `1.83m`, Right-Handed, Pistol Grip, `FIRM` | High Drive/Blade Strength/Reach.
- **Why she looks & bouts differently:** Proactive, linear French-school pressure — marches down the centerline actively hunting blade contact (`coule` / `beat`) to lock out passive counter-attackers with deep, penetrating lunges.
- **Existing Skill Fit:** `B1 Blade_Beat_Takeover`, `B2 Opposition_Bind_Drive`, `C14 Coule_Glide_Pressure_Entry`, `C1 Precision_Thrust_360`.
- **Adversarial Value:** Punishes bots that rely on passive waiting or non-combativity stalling.

### E7. Ruslan Kurbanov (KAZ) — *Rhythm-Breaker & Body-Fade Counter-Timer*
- **Profile:** `1.85m`, Right-Handed, Pistol Grip, `FIRM` | High Timing/Evasion/Counter-Time.
- **Why he looks & bouts differently:** Disrupts opponent cadence with subtle body fades (`esquive`) and micro-retreats, baiting opponents into lunging at empty air before punishing their recovery or over-commitment.
- **Existing Skill Fit:** `A4 Esquive_Counter_Void`, `A1 Pull_Short_Whiff_Punish`, `B11 Extended_Counter_Parry_Riposte`, `C12 Attack_In_Prep_Snap`.
- **New Skill Opportunity:** `#44 Counter_Time_Parry_Punish` (feint-probe to draw a stop-hit, then immediately parry-riposte the counter-attack).

---

## 3. Expanded Foil Candidate Roster (7 Olympians)

### F1. Guillaume Bianchi (ITA) — *"The Frogman" Low-Crouch Void & Aerial Counter*
- **Profile:** `1.78m`, Right-Handed, `FLEXIBLE`, `rest_arc_cm=2.5` | Max Agility/Evasion/Stance-Flexibility.
- **Why he looks & bouts differently:** Visually unmistakable in 3D — fences in an **extremely low, wide crouch** with an upward-angled blade, almost never uses classical parries, and scores via hyper-fluid direction changes, deep ducking voids (`esquive`), and off-angle counter-attacks.
- **Existing Skill Fit:** `A4 Esquive_Counter_Void`, `A7 Crash_In_Jam_Evade`, `C2 Angled_Flick_Thrust`, `C9 Under_Guard_Flank_Flick`, `C7 Derobement_Blade_Evade`.
- **New Skill Opportunity:** `#45 Deep_Crouch_Upward_Void` (sustained low-stance duck + upward shoulder/flank counter-attack). **Massive adversarial value:** breaks bots that only aim at standard upright torso height!

### F2. Takahiro Shikine (JPN) — *Hypnotic Slow Open-Blade March → Explosive Flick/Coupé*
- **Profile:** `1.74m`, Right-Handed, `FLEXIBLE`, `rest_arc_cm=2.0` | High Timing/Wrist-Whip/Acceleration.
- **Why he looks & bouts differently:** Marches **slowly and deliberately** with a low/open blade (keeping `v7` momentum in the agile `+20%` gather gear) to hypnotize opponents into twitching — the instant they search or counter-attack, he explodes into a flick or coupé.
- **Existing Skill Fit:** `C11 Absence_Of_Blade_Entry`, `C2 Angled_Flick_Thrust`, `C5 Coupe_Cut_Over_Entry`, `C0 Feint_Disengage_Evade`.
- **New Skill Opportunity:** `#46 Slow_Crawl_March_Freeze` (controlled low-momentum march with open line that holds RoW and triggers an explosive burst on any opponent blade movement).

### F3. Nick Itkin (USA) — *Relentless Balestra-Pressure & Mid-March Reprise Grinder*
- **Profile:** `1.80m`, Right-Handed, `MEDIUM`, `rest_arc_cm=1.0` | Max Stamina/Acceleration/Grit.
- **Variant Contrast vs. Kiefer (`InFighterBot`, 1.66m):** Kiefer dives into ultra-close infighting; Itkin wins the **mid-range RoW grind** using relentless high-momentum surges, sudden balestra bursts, and immediate reprises to break defensive structure.
- **Existing Skill Fit:** `A2 Box_Explosive_Launch`, `C12 Attack_In_Prep_Snap`, `C0 Feint_Disengage_Evade`, `B1 Blade_Beat_Takeover`.
- **New Skill Opportunity:** `#40 Balestra_Burst_Entry` + `#41 Forward_Reprise_Chain`.

### F4. Tommaso Marini (ITA) — *Towering Counter-Time Showman & Broken-Time Pause*
- **Profile:** `1.91m`, Right-Handed, `MEDIUM`, `rest_arc_cm=1.5` | High Reach/Blade Creativity/Counter-Time.
- **Variant Contrast vs. Cheung (`DynamicFlickerBot`, 1.93m):** Cheung floats and flicks; Marini uses **dramatic mid-march pauses** (`v7` gather-brake) to steal priority and lure opponents into counter-attacks that he sweeps into sweeping counter-time parries.
- **Existing Skill Fit:** `B4 Circular_Counter_Parry`, `B6 Yielding_Parry_Cede`, `C5 Coupe_Cut_Over_Entry`, `C13 False_Beat_Bait_Entry`.
- **New Skill Opportunity:** `#44 Counter_Time_Parry_Punish`.

### F5. Alexander Massialas (USA) — *Cerebral Southpaw Misura Controller*
- **Profile:** `1.89m`, **Left-Handed**, `FIRM`, `rest_arc_cm=0.5` | Max Precision/Distance/Point-Control.
- **Why he looks & bouts differently:** Tall, methodical left-hander who controls microscopic distance (*misura*), uses Point-in-Line to freeze marches, and punishes any over-extension with laser-accurate inside-line thrusts.
- **Existing Skill Fit:** `B3 Point_In_Line_Hold`, `A1 Pull_Short_Whiff_Punish`, `C1 Precision_Thrust_360`, `B2 Opposition_Bind_Drive`.
- **Adversarial Value:** Forces right-handed foilists to handle **tall southpaw Point-in-Line** without eating counter-attacks.

### F6. Enzo Lefort (FRA) — *Long-Limbed Elastic Stop-Hit & Avoidance Specialist*
- **Profile:** `1.87m`, Right-Handed, `MEDIUM`, `rest_arc_cm=1.0` | Max Reach/Flexibility/Direction-Change.
- **Variant Contrast vs. Choupenitch (`AbsenceBaiterBot`, 1.94m):** Choupenitch hides the blade to bait beats; Lefort absorbs full marches with elastic retreating footwork and lands **avoidance stop-hits** + impossibly deep recovery lunges.
- **Existing Skill Fit:** `A4 Esquive_Counter_Void`, `A1 Pull_Short_Whiff_Punish`, `B12 Counter_Attack_Bind_Out`, `C1 Precision_Thrust_360`.

### F7. Arianna Errigo / Martina Favaretto (ITA) — *Commanding Blade-Takeover Steamroller*
- **Profile:** `1.80m` (Errigo) or `1.72m` (Favaretto), Right-Handed, `FIRM`, `rest_arc_cm=0.5` | Max Blade Strength/Initiative/Precision.
- **Why she looks & bouts differently:** Anti-trickster powerhouse who seizes priority immediately on "Allez", marches with heavy blade beats/glides (`coule` + `bind`), and smashes straight through passive parries with relentless forward momentum.
- **Existing Skill Fit:** `B1 Blade_Beat_Takeover`, `B2 Opposition_Bind_Drive`, `B5 Prise_De_Fer_Transport`, `C14 Coule_Glide_Pressure_Entry`.
- **Adversarial Value:** Stress-tests evasion/absence bots (`Bianchi`, `Choupenitch`, `Shikine`) against heavy centerline blade dominance.

---

## 4. Expanded Sabre Candidate Roster (7 Olympians)

### S1. Colin Heathcock (USA) — *Staccato 4m Stutter-Step Prep & Hyper-Explosive Balestra*
- **Profile:** `1.85m`, Right-Handed, `MEDIUM` | Max Footwork/Acceleration/Reactivity.
- **Why he looks & bouts differently:** The signature **2024–2026 sabre meta** — rapid, staccato micro-steps in the 4-meter box (`v7` choppy gather-gear) that freeze the opponent's read, followed by an instantaneous full-gear balestra explosion.
- **Existing Skill Fit:** `A2 Box_Explosive_Launch`, `A0 Micro_Spacing_Footwork`, `C12 Attack_In_Prep_Snap`, `C4 Edge_Cut_Arc_360`.
- **New Skill Opportunity:** `#42 Stutter_Step_Gather_Feint` (rapid choppy-step hesitation in the 4m box to read opponent's first commit, then explode into balestra cut or pull-short). **Huge adversarial value** for `v7` momentum!

### S2. Gu Bon-gil (KOR) — *"80% Attack" Single-Tempo Long-Range Advance-Lunge*
- **Profile:** `1.82m`, Right-Handed, `FLEXIBLE` | Max Straight-Line Speed/Lunge-Range.
- **Variant Contrast vs. Oh (`OffTheLineBot`, 1.92m):** Oh plays dual-gear box + compound finish; Gu commits to an iconic **single-tempo, full-stretch long advance-lunge** from the middle line that covers massive ground in one breath and punishes anyone hesitating or trying to set up a slow march.
- **Existing Skill Fit:** `A2 Box_Explosive_Launch`, `C4 Edge_Cut_Arc_360`, `C15 Sabre_Centerline_Point_Thrust`, `C0 Feint_Disengage_Evade`.
- **New Skill Opportunity:** `#40 Balestra_Burst_Entry` (tuned for sabre long-range single-tempo cut).

### S3. Kim Jung-hwan (KOR) — *"Inspector Gadget" Broken-Time & Unorthodox Angles*
- **Profile:** `1.80m`, Right-Handed, `FLEXIBLE` | Max Timing/Deception/Wrist-Reach.
- **Why he looks & bouts differently:** Erratic, psychological sabre — mixes dramatic mid-march stops (`v7` gather-brake), deceptive low/high line shifts, and improbable late-angle cuts (`skyhook` + `whip-over` + `stop-cut`) that completely break standard 4m timing.
- **Existing Skill Fit:** `A5 Sabre_Skyhook_Arm_Counter`, `C10 Sabre_Whip_Over_Parry_Cut`, `C13 False_Beat_Bait_Entry`, `C3 Limb_Stop_Hit_Snipe`.

### S4. Luigi Samele (ITA) — *Towering Southpaw Counter-Time & Tight Parry-Riposte*
- **Profile:** `1.93m`, **Left-Handed**, `FIRM` | High Reach/Parry-Timing/Counter-Time.
- **Variant Contrast vs. Bazadze (`BoxParryBot`, 1.86m):** Bazadze stands his ground and crushes beats; Samele is a **tall left-handed counter-time maestro** who invites the march, draws a blade search, executes a razor-tight parry-riposte, or counter-times opponent stop-cuts.
- **Existing Skill Fit:** `B0 Active_Parry_Deflect`, `B11 Extended_Counter_Parry_Riposte`, `B7 Low_Invitation_Parry_Riposte`, `C15 Sabre_Centerline_Point_Thrust`.
- **Adversarial Value:** Adds a **tall southpaw defensive archetype** to Sabre (currently 0 left-handers in Sabre's default roster).

### S5. Fares Ferjani (TUN) — *Fearless Prep-Crasher & Stutter Counter-Attacker*
- **Profile:** `1.80m`, Right-Handed, `MEDIUM` | Max Agility/Transition-Speed/Boldness.
- **Why he looks & bouts differently:** Refuses to concede the march — reads opponent preparations mid-stream and **crashes straight into their prep-time** with sudden stutter transitions and wrist/mask snipes.
- **Existing Skill Fit:** `C12 Attack_In_Prep_Snap`, `C3 Limb_Stop_Hit_Snipe`, `A4 Esquive_Counter_Void`, `A7 Crash_In_Jam_Evade`.
- **Adversarial Value:** Hard-counters bots that take lazy or overly long marches (`Shielded_March_Advance`).

### S6. Manon Apithy-Brunet (FRA) — *Structured Micro-Distance Pull & Clean-Line Riposte*
- **Profile:** `1.78m`, Right-Handed, `FIRM` | Max Distance-Control/Discipline/Point-Control.
- **Variant Contrast vs. Szilágyi (`PullShortBot`, 1.80m):** Szilágyi leans into dramatic pull-short traps; Apithy-Brunet plays **anti-chaos structured sabre** — avoids simultaneous 4m coin-flips, uses millimeter-accurate micro-retreats to make attacks fall short, and converts with clean centerline thrusts/direct ripostes.
- **Existing Skill Fit:** `A1 Pull_Short_Whiff_Punish`, `A0 Micro_Spacing_Footwork`, `B0 Active_Parry_Deflect`, `C15 Sabre_Centerline_Point_Thrust`.

### S7. Ziad El-Sissy (EGY) — *Heavy-Momentum Armored March & Attack-Remise Grinder*
- **Profile:** `1.84m`, Right-Handed, `EXTRA_FIRM` | Max Strength/Forward-Momentum/Stamina.
- **Why he looks & bouts differently:** Grinds opponents down the entire 14m strip with relentless `v7` high-momentum armored marches, heavy blade control, and immediate **attack-remise / reprise** chains if the defender parries without riposting instantaneously.
- **Existing Skill Fit:** `A6 Sabre_Shielded_March_Advance`, `B1 Blade_Beat_Takeover`, `C6 Infighting_Close_Remise`, `C4 Edge_Cut_Arc_360`.
- **New Skill Opportunity:** `#47 Attack_Remise_Through_Parry` (chains an immediate remise/reprise on blade contact if opponent's riposte is delayed).

---

## 5. New Micro-Skills Wishlist (High-Leverage Adversarial Upgrades)

Adding 4–8 of these micro-skills in `v8+` directly unlocks the new Olympians **and** plugs specific rock-paper-scissors holes in Stage-1.5 / Stage-2.2 adversarial training:

| ID | Candidate Micro-Skill | Group | Weapons | Mechanics & Adversarial Training Value |
|---|---|---|---|---|
| `#40` | `Balestra_Burst_Entry` | A / C | All 3 | Builds `v7` momentum `>= 0.35` and triggers a balestra hop-lunge finish. Directly trains defenders to deal with `+20%` balestra carry speed. |
| `#41` | `Forward_Reprise_Chain` | C | All 3 | Executes a lunge → forward-recovery `v7` reprise second lunge when opponent pulls short or retreats out of initial reach. Counters `PullShortBot`! |
| `#42` | `Stutter_Step_Gather_Feint` | A | Sabre, Foil | Rapid choppy-step hesitation (`+20%` agile gear) to freeze opponent reads in the 4m box, then explodes or pulls short. Defines modern `Heathcock` sabre. |
| `#43` | `Sixte_Invito_Wrist_Trap` | B / C | Épée | Holds a high-sixte invitation to bait blade searches, then instantly derobes into a wrist/arm pick (`Minobe`). |
| `#44` | `Counter_Time_Parry_Punish` | B | All 3 | Launches a half-probe to provoke an opponent stop-hit/counter-attack, then immediately parries and ripostes it (`Marini`, `Samele`, `Kurbanov`). |
| `#45` | `Deep_Crouch_Upward_Void` | A | Foil, Épée | Drops into extreme low stance/crouch to void chest-level thrusts while countering upward (`Bianchi`). Forces bots to track vertical target elevation! |
| `#46` | `Slow_Crawl_March_Freeze` | A / C | Foil, Sabre | Low-speed, open-blade gather-gear march that holds RoW and punishes any defender panic twitch (`Shikine`). |
| `#47` | `Attack_Remise_Through_Parry` | C | Sabre, Foil | Immediate reprise/remise cut/thrust when an opponent parries sluggishly or fails to riposte cleanly (`El-Sissy`, `Park`). |
| `#48` | `Sword_Arm_Blade_Trap` | B | Foil, Épée | Uses the **sword arm / forearm + bell guard** (never the unarmed hand) to wedge/bind the shaft/edge of an opponent's blade in close quarters to smother their point. Especially lethal in **Foil** (sword arm is off-target, so trapping the shaft prevents valid torso hits cleanly) and useful in **Épée** infighting when shielding with the bell guard to pin the opponent's blade flat. *(v8 engine: sword-arm translational blade-binding.)* |
| `#49` | `Overhead_Prime_Quinte_Infight` | C | Foil, Épée | Uses the deeper `v8` retracted **Parry 1 (`Prime`)** and **Parry 5 (`Quinte`)** overhead lines to hook over the opponent's bell guard/shoulder at corps-à-corps range and score downward infighting thrusts/flicks. |
| `#50` | `Low_Septime_Duck_Infight` | C | Foil, Épée | Drops into **Ducking (`Stance.LOW`)** pose to unlock the `v8` deep-retracted **Line 7 (`Septime`)** infighting pocket — voiding high-line thrusts while driving a close low-inside thrust/flick up into the flank or torso (`Bianchi`, `Kiefer`, `Siklósi`). |

---

## 6. Cross-Weapon Historical Legend (All-3-Weapons "Neo-Classical Maestro")

### L1. Nedo Nadi (ITA, Antwerp 1920) — *The Neo-Classical All-Weapon Maestro*
- **Profile:** `1.80m`, Right-Handed, Classical Italian Grip (modeled as Pistol/Balanced or French in Épée), `EXTRA_FIRM`, `rest_arc_cm=0.0` | High Timing/Blade-Control/Precision/Speed (balanced 60-pt spread).
- **Concept:** The only fencer in Olympic history to win gold in all three weapons at a single Games. Runs across **Épée, Foil, and Sabre** with one shared visual/tactical identity (upright classical posture, extra-firm straight blade, textbook geometry), backed by each weapon's trained Transformer policy so he remains lethal under modern electric FIE rules.
- **Strictly Classical Skill Subset (Zero Modern Gimmicks):**
  - **Allowed:** `A0 Micro_Spacing_Footwork`, `A1 Pull_Short_Whiff_Punish`, `B0 Active_Parry_Deflect`, `B1 Blade_Beat_Takeover`, `B2 Opposition_Bind_Drive`, `B4 Circular_Counter_Parry`, `B5 Prise_De_Fer_Transport`, `B9 Opposition_Counter_Hit_Shield`, `C0 Feint_Disengage_Evade`, `C1 Precision_Thrust_360`, `C4 Edge_Cut_Arc_360` (Sabre), `C12 Attack_In_Prep_Snap`, `C14 Coule_Glide_Pressure_Entry`, `C15 Sabre_Centerline_Point_Thrust` (Sabre), plus `v7` balestra & reprise footwork.
  - **Excluded:** No flicks (`C2`, `C9`), no absence-of-blade (`C11`), no whip-over/skyhook (`A5`, `C10`), no deep esquive/ducking (`A4`).
- **Style Bonus Profile:** High reward for clean parry-riposte, direct opposition thrusts, centerline sabre point thrusts, and attacks-in-preparation.
- **Why He's Valuable in `v8+`:** Acts as an **"Anti-Gimmick" Adversarial Litmus Test** (preventing RL policies from overfitting to flicks/absence/stutter-steps and forgetting how to beat razor-sharp classical fundamentals) AND doubles as an iconic **3-Weapon Gauntlet / Boss** for players.

---

## 7. Suggested Selection Tiers (When We're Ready to Expand)

- **Tier 1 — "Maximum Visual & Adversarial Contrast" (+6 bots → 18-bot roster, 6/weapon):**
  - **Épée:** `Vivian Kong` (Lefty absorptive counter) + `Park Sang-young` (Explosive reprise/infighting)
  - **Foil:** `Guillaume Bianchi` ("Frogman" low-crouch void) + `Alexander Massialas` (Tall southpaw Point-in-Line)
  - **Sabre:** `Colin Heathcock` (4m stutter-step balestra) + `Luigi Samele` (Tall southpaw counter-time parry)
- **Tier 2 — "Deep Variant Expansion" (+6 more → 24-bot World Cup roster, 8/weapon):**
  - **Épée:** `Gergely Siklósi` (Tall patient anchor) + `Kazuyasu Minobe` (High-sixte French-grip baiter)
  - **Foil:** `Takahiro Shikine` (Slow crawl-march flick) + `Arianna Errigo` (Blade-takeover steamroller)
  - **Sabre:** `Gu Bon-gil` (Single-tempo long lunge) + `Ziad El-Sissy` (Armored march-remise grinder)
