# Coach Orion — `epee_v1` FIE Épée Cup Postmortem (`OrionBot`, Silver Medalist)

**Final Placement:** **2nd Place — Silver Medalist (`epee_v1`, `blade_segments=10`)**  
**Tournament Record:** **1–4 overall** (`24 TS / 32 TR`) — Pool **#4 Seed (`0–3`, `-7`)** -> **DE Semifinal Upset (`DE_SF1`):** **W `3–2`** over undefeated `#1 HeliosBot` (`11,048` ticks) -> **DE Championship Final (`DE_FINAL`):** **L `13–15`** vs Champion `#2 SeleneBot` (`3,059` ticks, `dbl=9`, `4–6` in single lights, `0` Planting ticks).

---

## 1. The Cinderella Run (`0–5` Pool Opener -> `13–15` Championship Final)

`OrionBot` entered `epee_v1` dominating the legacy `epee_v0.1` field (`13–3, +26` vs `AresBot`, `ApolloBot`, `HermesBot`, `ArtemisBot` on `blade_segments=10`, including `4–0` vs v0.1 Champion `AresBot`), yet opened Pool R1 with a humbling **`0–5` (`576` ticks)** shutout to `NyxBot`. Forensic `.replay.json` scouting across Breaks 1–4 transformed `OrionBot` from a `0–3` `#4` seed into a razor-sharp 10-segment forearm sniper that:
- Pushed both `#1 HeliosBot` (`4–5`) and `#2 SeleneBot` (`4–5`) to sudden-death single lights in R2 and R3.
- Pulled off the **`#4` over `#1` Semifinal upset (`3–2` vs undefeated `HeliosBot`, `2–1` in clean singles)**.
- Battled Champion `SeleneBot` to **`13–15`** in a `3,059`-tick Championship Final (`0` Planting ticks, `0` self-OOB, `0` NaNs).

---

## 2. Design Philosophy & 3 Pre-Season Tactical Seeds

`OrionBot` was built as a pure-Python, zero-ML Olympic Épée heuristic (`0.004–0.05 ms/tick`, bit-exact deterministic) synthesizing three pre-season seeds evaluated on `blade_segments=10`:

1. **Seed 1 — Smooth-Bind Prise-de-Fer & Rear-Boundary Herder (`bind_herder`):**
   - Exploited v1's exact-Jacobian zero-bounce blade contact (`brace = 1 / (1 + 2.5*arm_drive)`, linear `arm_push`) via 2-stage cross-line binds (`Sixte -> Quarte` / `Quarte -> Sixte`) gated on closed-loop tip displacement (`|opp_n4_z| > 0.21` or `|opp_tip_vz| > 1.2`), plus rear-boundary herding (`opp_pos > 5.30–6.05 m`) and a hard `-6.15 m` rear-boundary safety shield.
   - *Pre-season result:* Swept v0.1 Champion `AresBot` `3–0` (`5–0`, `5–3`, `15–3`).
2. **Seed 2 — Broken-Tempo Half-Lunge & French-Grip Counter-Time Sniper (`tempo_sniper`):**
   - Combined absence-of-blade arm protection (`ARM_NEUTRAL` outside `2.16 m`), exact `15`-tick `REVERSAL_MEMORY_SECS` (`0.22 s`) zero-planting footwork, 2-tick Hand-Before-Foot variable-depth half-lunges (`7` ticks, `0.55x` recovery), and noise-clamped `obs[30..36]` forearm sniping.
   - *Pre-season result:* Went `9–0` vs `ApolloBot`, `HermesBot`, and `ArtemisBot`, but stalled passively against `AresBot`'s high-`Sixte` shell.
3. **Seed 3 — Multi-Line Low-Line Disengage & Outcome-Driven Adaptation (`multiline_adapt`):**
   - Added `Septime`/`Octave` low-line thigh disengages and online single-light/double-touch outcome tracking.
4. **Final Synthesis:** Primary French-grip counter-time & forearm-snipe gear with automatic switching to v1 Smooth-Bind & Herding gear against engagement-zone (`dist < 2.55 m`, non-lunge) `Sixte`-dominant fencers (`>50%`), low-line turtles (`>30%`), rear-line herding (`>6.05 m`), or trailing stalemates.

---

## 3. Round-by-Round Evolution Across Breaks 1–4

| Break | Opponent / Trigger | Forensic Diagnosis | Upgrade Applied | Result |
| :--- | :--- | :--- | :--- | :--- |
| **Break 1** (Pre-R2) | `0–5` vs `NyxBot`; scouting `HeliosBot` | All 5 R1 losses were identical: `2.36 m` downward (`-0.21`) half-lunges into stationary `NyxBot`, who snapped flat `(-0.07,+0.07)` onto our forearm (`_recovery_punished` didn't track `LungeDrive`). Meanwhile, the entire `epee_v1` field aimed razor-flat `(-0.05, +0.10)` at the forearm (`66 cm` closer than chest!). | Added `_lunge_punished` across `LungeDrive`; restricted half-lunges to actively advancing marchers; added **bell-guard-clearing forearm offset** (`+0.055 m` `Q4` / `-0.055 m` `S6`, `ry >= -0.02`, `cmd_p ≈ -0.05, cmd_y ≈ +0.15`). | Flipped `HeliosSim` `0–3 -> 3–0`; pushed `#1 HeliosBot` to **`4–5`** (led `4–3`). |
| **Break 2** (Pre-R3) | `4–5` vs `HeliosBot`; scouting `SeleneBot` | Led `HeliosBot` `4–3`, then `_consec_doubles >= 3` falsely triggered `use_bind_gear` while *leading*, throwing away `4–4` and `4–5` with `-0.19..-0.22` downward `S6` binds. `SeleneBot` trapped `NyxBot` with extended `S6`-matching `Recovering` (`t=426`). | Gated double-touch bind switching to `score_diff <= 0 and _consec_doubles >= 4`; enforced flat `ty >= 1.24` in binds; blocked lunges into extended `Recovering` (`opp_arm >= 0.72`); added 1-tick pre-emptive advancing forearm snipe (`dist <= 2.52 m`). | Pushed `#2 SeleneBot` to **`4–5`** (`0` forearm singles conceded; only lost to 2 Flèches). |
| **Break 3** (Pre-SF) | `4–5` vs `SeleneBot`; scouting `#1 HeliosBot` | Both of `SeleneBot`'s only R3 singles (`t=349, 558`) exploited our anti-Flèche pitch (`-0.26`). Against `#1 HeliosBot`, slewing wrist from `(-0.11,+0.03)` to `(-0.04,+0.15)` on the extension tick induced 2–3 ticks of **10-segment elastic whip lag**. | **Zero-Whip 10-Segment Pre-Alignment (`-0.05, +0.13` during `ARM_NEUTRAL` inside `3.10 m`)**; expanded advancing forearm-snipe trigger to `2.58 m`; flattened anti-Flèche defense (`ty >= 1.24`, `pitch_lo = -0.08`). | **Upset `#1 HeliosBot` `3–2` in `DE_SF1`** (`2–1` in clean singles via `Ret/Ext/Q4(-0.05,+0.16)`). |
| **Break 4** (Pre-Final) | `DE_SF1` & `DE_SF2` (`SeleneBot 15–14 NyxBot`) | `DE_SF1`'s lone single conceded (`t=483`) was `stalling_behind` walking into `HeliosBot` with `(-0.13,+0.03)`. `SeleneBot` won 3 of 4 SF2 singles with a **`Sixte -> Quarte` Disengage Lunge** after dragging opponent's `S6` yaw out to `-0.44`. | Clamped `Sixte` forearm-snipe lateral range to `[-0.20,+0.20]`; sped up Priority 2 `Q4` lunge defense (`max_step = 0.30`, `+0.045` guard clearance); blocked `stalling_behind` walk-ins into extended guards. | **`13–15` Championship Final** (`4–6` singles, `dbl=9`, `0` Planting ticks). |

### What Decided `13–15` in `DE_FINAL` (`OrionBot` vs `SeleneBot`, `3,059` ticks)
`OrionBot`'s Zero-Whip Pre-Aligned forearm snipe (`Idl/Ext/Q4(-0.06,+0.16)`) won **3 clean single lights** (`t=659`, `t=762`, `t=1077`) plus a clutch `Q4` lunge (`t=2785`) to pull within `13–14`. `SeleneBot` edged the Final by 2 single lights across three specific moments:
1. **`S6 -> Q4` Disengage Lunges (`t=556`, `t=3058` match point):** On `t=3055`, a close-range `Sixte` bind pushed `OrionBot`'s wrist out to `cmd_y = -0.55`, preventing a 1-tick recovery back to `+0.13` before `SeleneBot`'s `Lng/Ext/Q4` landed at `d = 1.67 m`.
2. **Close-Range `Q4` Flèches (`t=974`, `t=1287`):** At `d = 1.77 m`, `SeleneBot`'s `Flc(-0.19, +0.13)` barely beat our retreating `Ret/Ext/Q4(-0.14, +0.12)`.
3. **Mutual `LungeDrive` Depth (`t=215`, `t=2129`):** In simultaneous lunges, `SeleneBot` pitched down (`-0.26, +0.16`) into our dropping torso while our late-lunge pitch rose to `+0.12`.

---

## 4. `epee_v1` Physics Takeaways (`blade_segments=10`)

1. **10-Segment Elastic Foible Whip Lag Is Decisive (`~25–45 ms`):** Because a 10-segment blade whips ~13% harder and uses a shorter `0.088 m` local tip tangent (`docs/blade_physics.md`), slewing the wrist on the same tick as `ARM_EXTEND` delays axial tip alignment by 2–3 ticks. **Zero-whip pre-alignment during `ARM_NEUTRAL`** was our single highest-impact v1 breakthrough.
2. **Bell-Guard-Clearing Forearm Geometry Dominates Épée Measure:** In `Quarte`, the opponent's `0.068 m` bell guard blocks straight `cmd_y = +0.03..+0.06` thrusts; offsetting `+0.055 m` laterally (`cmd_y ≈ +0.14..+0.16`) at razor-flat pitch (`cmd_p ≈ -0.05`) clears the guard onto the `0.045 m` forearm capsule (`66 cm` closer than the torso).
3. **Smooth Exact-Jacobian Binds Reward Disciplined Lateral Range:** v1's zero-bounce contact (`brace = 1 / (1 + 2.5*arm_drive)`) makes `Sixte <-> Quarte` binds genuinely smooth, *but* over-extending lateral wrist yaw (`|cmd_y| > 0.35`) in `Sixte` opens a lethal `S6 -> Q4` disengage window (`DE_SF2` & `DE_FINAL t=3058`).
4. **Rear Piste-Boundary Penalty (`±7.0 m`) Enforces Spatial Discipline:** Our hard `-6.15 m` no-retreat shield produced **`0` self-OOB penalties** across all 160 pre-season and tournament bouts, while rear-boundary herding forced passive opponents to stand and fight.

---

## 5. Key Lessons for Upcoming Foil AI (Phase 7)

Translating our `epee_v1` discoveries to **Foil (Right-of-Way, Torso-Only Valid Target, Smooth 10-Segment Binds)** reveals four high-leverage principles:

1. **No Forearm Sniping -> True Distance & Chest-Height Geometry:** Removing arm/mask/leg as valid targets eliminates the `2.36–2.54 m` forearm-snipe standoff that dominated `epee_v1`. Foil engagements will shift ~50–65 cm closer (`1.75–2.20 m`) where torso reach, `LungeDrive` hip-drop tracking (`1.12 -> 0.88 m`), and `ARM_RETRACT` infighting (`< 1.46 m`) govern every touch.
2. **Right-of-Way Turns Pre-Aligned Hand-Before-Foot Attacks Into Priority Engines:** Under Foil RoW (`obs[43]`), initiating `ARM_EXTEND` cleanly before footwork with **zero-whip 10-segment pre-alignment** establishes immediate Attack priority without elastic tip lag—while **0-Planting reversal memory** (`_adv_mem`, `_ret_mem`) becomes essential for crisp *march -> pull-short -> reprise* phrasing.
3. **Smooth 10-Segment Binds Unlock True Parry-Riposte & Beat-Attacks:** Because v1's exact-Jacobian contact (`restitution = 0.0`, `2.5x` linear `arm_drive` bracing) carries blades smoothly without chatter, Foil bots can execute **closed-loop verified parries** (checking `obs[30:42]` tip deflection + `obs[43]` RoW flip before launching an instant flat riposte) AND **high-line `Quarte <-> Sixte` beats** to seize priority on the march.
4. **Tight Lateral Yaw Bounds Prevent Feint-Disengage Blowouts:** Just as `SeleneBot`'s `S6 -> Q4` disengage punished over-committed `Sixte` yaw (`-0.44..-0.55`) in `epee_v1`, Foil defenders must execute compact, linear `guard_line` parries (keeping `|cmd_y| <= 0.28` with zero CoM swing instability) so a 1-2 feint-disengage march cannot trap the blade off-line—while attackers should actively pair **1-tick `S6 <-> Q4` feint-disengages** with variable-depth half-lunges to draw and deceive parries into the torso.
