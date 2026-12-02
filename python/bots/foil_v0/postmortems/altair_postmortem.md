# Coach Altair — `foil_v0` FIE Foil Cup Postmortem (`AltairBot`, Silver Medalist)

**Final Placement:** **2nd Place — Silver Medalist (`foil_v0`, `weapon="foil"`, `blade_segments=10`)**  
**Overall Record:** **4–3** (`32 TS / 41 TR`)
- **6-Fencer Pool Stage (5-Touch):** **`#3` Seed (`3–2`, `-2` Ind, `17 TS / 19 TR`)**
  - `P_R1_B3`: L `2–5` vs `VegaBot` (`1,523` ticks, `halts=2`)
  - `P_R2_B2`: **W `5–3`** vs `DracoBot` (`1,079` ticks, `halts=0`)
  - `P_R3_B1`: **W `5–4`** vs `CyrusBot` (`2,409` ticks, `halts=2`)
  - `P_R4_B2`: L `0–5` vs `LyraBot` (`913` ticks, `halts=0`)
  - `P_R5_B3`: **W `5–2`** vs undefeated `#1 CassioBot` (`827` ticks, `halts=0`) — handed `CassioBot` its lone pool loss!
- **15-Touch DE Bracket:**
  - `DE_SF2`: **W `15–7`** vs `#2 CassioBot` (`2,853` ticks, **`halts=0`**) — back-to-back decisive wins over `CassioBot` (`20–9` combined!)
  - `DE_FINAL`: L `0–15` vs Champion `#1 LyraBot` (`2,834` ticks)
- **Telemetry Invariants:** **`0` `Planting (3)` ticks**, **`0` Rear-Boundary OOB losses**, **`0` NaNs**, **`0.0024 ms/tick`** pure `act()` runtime, bit-exact deterministic across all pre-season and tournament bouts.

---

## 1. Design Philosophy & 3 Pre-Season Foil Tactical Seeds

`AltairBot` was engineered from first principles for `sim-core` FIE Foil physics (`weapon="foil"`, `blade_segments=10`, FIE Right-of-Way `obs[43]`, torso-only valid target, `300 ms` lockout, forte × balance `bind_loss`, and `±7.0 m` rear-boundary penalties).

During Pre-Season (`4/10` web searches, `197/200` simulation bouts), we benchmarked **3 distinct Foil tactical seeds** against 4 custom Foil archetypes (`FoilRusher`, `FoilMarcher`, `FoilParryBot`, `FoilPiLBot`) plus `epee_v1` baselines (`SeleneBot`, `HeliosBot`):

1. **Seed 1 — `Seed1_BeatRhythm` (Beat-Attack & Absence-of-Blade Rhythm Breaker — `6–6, +6 Ind`):**
   - Varied off-the-line tempo (`ARM_NEUTRAL` micro-yield vs `BeatAttack` preparation) to avoid `80 ms` simultaneous collisions and break Point-in-Line. Dominated `Selene_epee` (`10–2`) and `Helios_epee` (`10–0`), but retreated too early against pure rushers.
2. **Seed 2 — `Seed2_ParryAdapt` (Tactical Parry-Riposte with Online Line Adaptation — `5–7, +9 Ind`):**
   - Online EMA tracking of opponent finishing lines (`Quarte`/`Sixte`/`Septime`/`Octave`) + stationary high-balance forte parries (`FW_IDLE + ARM_NEUTRAL`) to maximize `parry_mult` and inflict `bind_loss`. Shut out `FoilRusher` (`10–0`, `0` halts) and `FoilPiLBot` (`10–0`, `0` halts), but was vulnerable to compound feint-disengages.
3. **Seed 3 — `Seed3_InfightControl` (Close-Quarters Infighting & Remise/Reprise Control — `8–4, +20 Ind`):**
   - Best solo seed: `< 1.50 m` `ARM_RETRACT` torso lamé targeting + immediate `LungeHold (5) -> FW_RECOVER` reprise, minimizing off-target halts (`24` across 12 bouts).

**Final Synthesized Architecture (`AltairBot`):** Combined a **16-tick zero-planting reversal memory** + **hard `-5.65 / -6.10 m` rear-boundary shield** with a 6-layer RoW state machine (`obs[43]`): Deadlock Breaker → `< 1.50 m` `ARM_RETRACT` Infighting → Post-Lunge Counter-Parry → Active Offense with RoW (flat high-line reach + line rotation on missed lunges) → Sweeping Blade-Height Forte Parry-Riposte → Neutral Rhythm Breaker. Pre-season validation hit **`14–2 (+46 Ind)`** in 5T across 8 opponents and **`4–0 (+39 Ind)`** in 15T DE.

---

## 2. Round-by-Round Evolution Across Breaks 1–6

| Break | Matchup / Trigger | Forensic Tape Diagnosis (`.replay.json`) | Upgrade Applied | Result |
| :--- | :--- | :--- | :--- | :--- |
| **Break 1** (Pre-R2) | L `2–5` vs `VegaBot`; scouting `DracoBot` | Three `VegaBot` touches (`t=443, 743, 1183`) sailed right over our `-0.49` parry pitch (calling `_torso_aim()` aimed at `VegaBot`'s lunging pelvis instead of incoming blade height!). `DracoBot` marched `76% Q4` and dropped to `-0.45` on defense. | Replaced pelvis-aimed parry pitch with **incoming blade-height tracking (`-0.26..+0.08`)**, added flat `-0.28` high-line riposte floor, gated `FW_FLECHE` to clean `EnGarde`. | **W `5–3` vs `DracoBot`** (`0` halts; 4/5 touches via clean Parry-Riposte!). |
| **Break 2** (Pre-R3) | W `5–3` vs `DracoBot`; scouting `CyrusBot` | All 3 touches conceded to `DracoBot` were stepping into extended `Recovering (fw=6, arm=1.00)` tips. `CyrusBot` stood `92.5%` Idle off the line. | Gated forward steps vs `opp_fw in (5,6)` on `opp_arm < 0.72`; added **early tick-8 initiative** against stationary opponents (`opp_vx < 0.20`). | **W `5–4` vs `CyrusBot`** (3 clean `O8` Beat-Attack disengages + clutch `4–4` Parry-Riposte). |
| **Break 3** (Pre-R4) | W `5–4` vs `CyrusBot`; scouting `LyraBot` | `CyrusBot`'s 3 lunges aimed high (`+0.04`) over our `-0.26` parry; `LyraBot` attacked with high `-0.09` `Sixte` ripostes and `0%` low-line defense. | Raised blade-height parry ceiling (`-0.25..+0.12`) and expanded low-line `O8`/`S7` disengages to `2.16 m`. | L `0–5` vs `LyraBot` (over-extended `O8` range to `2.17 m` + outward `-0.20` `Q4` parry yaw opened center chest). |
| **Break 4** (Pre-R5) | L `0–5` vs `LyraBot`; scouting `#1 CassioBot` | `P_R4_B2` exposed outward `Q4` parry yaw (`-0.20`) and `-0.37` downward `< 1.50 m` retraction. `CassioBot` (`99% Ext`) finished with `Q4`/`S6` lunges + `S7` reprises + `Flc` into `-0.58` retraction. | **Inward-clamped centerline parry yaw** (`Q4` ≥ `-0.04`, `S6` ≤ `+0.04`), **flat `< 1.50 m` `ARM_RETRACT` Flèche counter-punch (`-0.18..-0.20`)**, tightened `O8`/`S7` back to `<= 1.96 m`. | **W `5–2` Upset over undefeated `#1 CassioBot`** (`827` ticks, `0` halts) -> clinched **`#3` Seed**! |
| **Break 5** (Pre-SF2) | W `5–2` vs `CassioBot`; Pre-15T DE Rematch | Both of `CassioBot`'s R5 touches (`t=215, 592`) slipped past our `-0.04` yaw floor via `Beat-Attack -> S6(-0.16, -0.31)`, plus a 2-tick low-line `S7` latch lag (`t=588`). | Tightened inward parry yaw strictly across `z = 0` (`±0.06..±0.34`) and added **instant low-to-high latch release** when opponent raises to `Q4`/`S6`. | **W `15–7` vs `#2 CassioBot` in `DE_SF2`** (`2,853` ticks, **`0` halts**)! |
| **Break 6** (Pre-Final) | W `15–7` vs `CassioBot`; scouting `#1 LyraBot` (`15–0` in SF1) | `LyraBot` evolved into an `82.6% Ext / 57.0% Adv` continuous marcher walking all the way into **`d = 1.44 m`** (`Idl/Ext/S6(-0.30,-0.47)`). Testing showed retreating inside `1.85 m` hurt balance & `_ret_mem` (`2–15`), while stationary cross-line sweeps (`Q4 <-> S6`) improved `LyraSF1Sim` to `15–8`. | Added close-march (`< 1.85 m`) stationary 3-tick `Q4 <-> S6` forte sweep with `±0.08..±0.34` inward yaw. | **L `0–15` vs Champion `#1 LyraBot`** (`2,834` ticks) — **Silver Medalist**. |

### What Worked vs. `CassioBot` & `DracoBot` — And What `LyraBot` Exploited
- **What dominated (`20–9` vs `CassioBot`, `5–3` vs `DracoBot`, `5–4` vs `CyrusBot`):** Against lunging attackers (`CassioBot`, `DracoBot`), our **stationary high-balance (`parry_mult = 1.0`) inward-angled forte parry** (`cmd_p` at blade height, `cmd_y` strictly across `z = 0`) repeatedly intercepted incoming foibles, triggered `ParryRiposte` + `bind_loss`, and converted immediately with razor-flat `-0.24` torso ripostes (`0` off-target halts in both `5–2` and `15–7` wins over `CassioBot`!).
- **What Champion `LyraBot` exploited (`0–5` in R4, `0–15` in Final):** Unlike `CassioBot` (which committed to `LungeDrive` at `~2.15 m`, exposing its foible to our forte parry), `LyraBot` almost **never lunged (`0.2% Lng`)**. Instead, `LyraBot` yielded off the line to take priority, then executed a **continuous, non-lunging `Adv/Ext` march** (`57% Adv, 83% Ext`) that kept its forte close to its own body and collapsed distance smoothly into **`d = 1.44 m`**, where our stationary `ARM_NEUTRAL` parry couldn't generate enough relative closing velocity/leverage to steal `ParryRiposte` before `LyraBot`'s angled `S6(-0.30, -0.47)` tip penetrated our torso.

---

## 3. Foil Physics & FIE Right-of-Way Takeaways (`blade_segments=10`)

1. **Cross-Centerline Sweeping Parries & Guard-Relative `obs[30..42]`:**
   - Because `Quarte (-0.15 m)` and `Sixte (+0.16 m)` sit `15–16 cm` off centerline while bell-guard radius is `0.068 m`, parking passively on one side misses straight center-torso thrusts by `~7 cm`. Driving `guard_line` and inward wrist yaw (`±0.06..±0.34`) strictly **across `z = 0`** at **incoming blade height** (never pelvis height!) maximizes `arm_drive` bracing (`1 / (1 + 2.5*arm_drive)`) and reliably triggers `ParryRiposte` + `bind_loss`.
2. **Forte × Balance `bind_loss` Rewards Stationary Parries:**
   - Retreating during an active parry inside `1.90 m` both degrades `parry_mult` balance (weakening `ctrl = forte × balance × effort`) and triggers `16`-tick zero-planting reversal lockout (`_ret_mem`), delaying the riposte past `bind_loss` decay (`~0.30 s`). Standing firm (`FW_IDLE`) at `1.85–2.15 m` produces far crisper `ParryRiposte` conversions.
3. **Torso-Only Lamé & `obs[43]` Discipline:**
   - Aiming at low-center torso (`opp_hip_y + 0.21 m`, clamped flat `>= -0.24` on high lines) produced **`0` off-target halts** across our last 4 tournament bouts against `DracoBot`, `LyraBot`, and `CassioBot` (`2,853` ticks in `DE_SF2` with zero halts!).
   - Respecting `foil.rs` timers—especially `ATTACK_END_GRACE_SECS = 0.080 s` (5 ticks) before counter-lunging a recovering opponent, and `SIMULTANEOUS_WINDOW_SECS = 0.080 s` via `ARM_NEUTRAL` opening tempo variation—eliminated simultaneous loops and wasted priority.

---

## 4. Lessons for `foil_v1` & Future Sabre AI

1. **Anti-March Active Beat-Attack & Attack-in-Preparation (Key Fix for `LyraBot` Archetype):**
   - Against non-lunging `Adv/Ext` marchers that refuse to commit their foible at `2.15 m` and walk all the way into `1.44 m`, passive `ARM_NEUTRAL` parrying is insufficient. In `foil_v1`, defenders must detect a slow non-lunging march (`opp_fw in (1, 2)`, `dist < 2.20 m`) and **proactively counter-time with an active `ARM_EXTEND` forte beat-sweep (`closing > 1.8 m/s` -> `BladeBeat`)** or **distance-breaking false-retreat + stop-hit/reprise** well before `1.70 m`—never allowing an unchallenged march into `1.44 m`.
2. **True Point-in-Line Counterplay:**
   - Pre-season showed our continuous beat-sweep still struggled against pure stationary `Point-in-Line` holders (`FoilPiLBot`). Adding a dedicated **closed-loop steel-contact verifier** (checking `obs[18:30]` own blade bend + `obs[30:42]` opponent tip deflection + `obs[43]` flip before accelerating into the lunge) will make both PiL-breaking and anti-march beats 100% reliable.
3. **Translating to Future Sabre AI (Phase 8):**
   - Sabre introduces **entire upper-body valid target** (torso + arms + mask!), **cutting/slashing attacks** (tip + edge), **no Point-in-Line dominance**, and **explosive off-the-line 4-meter box tempo**.
   - Our `foil_v0` breakthroughs—**16-tick zero-planting reversal memory**, **blade-height inward sweeping forte parries** (extending to **Quinte (5)** head-parry coverage for Sabre!), **rhythm-breaking off-the-line opening variation** to avoid simultaneous calls, and **online opponent line/tempo adaptation**—transfer directly to Olympic Sabre, where winning the off-the-line box phrase and executing crisp parry-riposte / pull-short reprisals decides every touch.
