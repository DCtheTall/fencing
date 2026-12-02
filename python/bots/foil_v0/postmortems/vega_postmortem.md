# Coach Vega — `foil_v0` FIE Foil Cup Postmortem (`VegaBot`, `#5` Place)

**Final Placement:** **5th Place (`foil_v0`, `weapon="foil"`, `blade_segments=10`)**  
**Pool Record:** **`1–4` (`-9` indicator, `13 TS / 22 TR`)**  
- `P_R1_B3`: **W `5–2`** vs eventual runner-up **`AltairBot`** (`1,523` ticks, `55.1%` RoW, `0` Planting)
- `P_R2_B3`: L `0–5` vs eventual Champion **`LyraBot`** (`896` ticks, `0` Planting)
- `P_R3_B2`: L `4–5` vs **`#2 CassioBot`** (`2,610` ticks, `8` halts, `0` Planting — only pool fencer to push unbeaten `CassioBot` to sudden death!)
- `P_R4_B1`: L `3–5` vs **`CyrusBot`** (`1,986` ticks, `0` Planting)
- `P_R5_B2`: L `1–5` vs **`#4 DracoBot`** (Play-in decider)

---

## 1. Design Philosophy & 3 Pre-Season Foil Tactical Seeds

`VegaBot` was engineered as a pure-Python, zero-ML, bit-exact deterministic Olympic Foil heuristic (`0.0018 ms/tick`, `0` NaNs, `0` `Planting` ticks, `0` self-OOB losses across all pre-season and tournament bouts) built around 3 distinct Foil tactical seeds evaluated on `weapon="foil", blade_segments=10` (`3/10` web searches, `197/200` pre-season bouts):

1. **Seed 1 — Point-in-Line Maestro (`PiLMaestroSeed`, solo `3W–8D–1L, +4`, `64.3%` RoW):**
   - Established FIE t.84 `PointInLine` (`>= 0.25 s`, `arm >= 0.85`, `|pitch|, |yaw| <= 0.48`) at safe measure (`2.05–2.55 m`) with in-cone beat-deception and torso stop-hits against unbeaten lunges. Dominated `FlickBot` (`10–3`), but stalled passively against non-committing defenders.
2. **Seed 2 — Forte Bind (*Prise de Fer*) & Blade-Priority Enforcer (`ForteBindSeed`, won Seed RR `2W–0L, 10–0`):**
   - Exploited v1's `forte × balance` bind control (`bind_loss`) and `ParryRiposte`/`BeatAttack` rules via balanced `parry_mult = 1.0` cross-line `Quarte <-> Sixte` sweeps. Crushed `FoilMarcherSim` (`10–0`) and `epee_v1` Champion `SeleneBot` (`4–2`) once `Quarte (-z)` / `Sixte (+z)` lateral geometry was corrected.
3. **Seed 3 — 10-Segment High-to-Low Torso Flick & Broken-Tempo March (`WhipFlickSeed`):**
   - Leveraged the 10-segment blade's anisotropic downward flex (`0.78x` stiffness, `0.72x` damping in `blade.rs:558-575`) via a tight 2-tick high cock (`+0.50`, strictly inside the `0.60 rad` RoW cone) -> 3-tick downward whip snap (`-0.56`) -> axial upper-chest follow-through (`-0.22`).
4. **Pre-Season Synthesis (`VegaBot`):**
   - Combined exact 3D wrist-offset torso targeting (`Quarte` wrist `z ≈ -0.045 m` -> `yaw ≈ +0.06`; `Sixte` wrist `z ≈ +0.265 m` -> `yaw ≈ -0.36`, fixing an `8 cm` `Sixte` miss that flipped benchmarks from `6W–12L (-34)` to `16W–2D–0L (+61)`), opening Point-in-Line with automatic PiL-cooldown & Beat-Attack transitions, 3D Forte Parry-Riposte, `< 1.38 m` `ARM_RETRACT` infighting, 16-tick zero-Planting guard, and `-5.45 / -6.05 m` zero-OOB shield.
   - Pre-season benchmark (`blade_segments=10`): **`19W–2D–3L` (`91–17, +74`)** in 5T Pool and **`3W–1L` (`51–19, +32`)** in 15T DE (including `15–0` shutouts over `SeleneBot` and `ElitePiLSim`).

---

## 2. Round-by-Round Evolution Across Breaks 1–4

| Break | Matchup / Trigger | Forensic `.replay.json` Diagnosis | Upgrade Applied | Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Break 1** (`0/2` s, `25/25` b) | Post `W 5–2 AltairBot`; scouting `LyraBot` (`0–5` vs `CassioBot`) | Both conceded touches in `R1_B3` (`t=876, 1331`) came from `_parry_command` dropping to `-0.28` under flat `-0.09` lunges. `LyraBot` played `97.7% Neut / 94.3% Q4 / 48.5% Ret` in R1. | Added exact 3D blade-height tracking (`obs[34], obs[40]`) to `_parry_command`, early PiL exit vs `ARM_NEUT` defenders, and under-arm lower-torso pitch (`-0.31`) + `2.08 m` strike cap. | `L 0–5` vs `LyraBot` (who had completely overhauled into an aggressive `71.3% Adv / 69.5% Ext` marcher in Break 1!). |
| **Break 2** (`0/2` s, `24/25` b) | Post `L 0–5 LyraBot`; scouting unbeaten `CassioBot` (`2–0, 10–0`) | **Critical bug found in `P_R2_B3`:** `_opp_pil_ticks` checked `opp_fw in (0, 1, 2)`, misclassifying *marching attackers* as stationary Point-in-Line holders and walking `VegaBot` straight into `LyraBot`'s blade (`row = -1`)! | Restricted `_opp_pil_ticks` strictly to `opp_fw == 0 & opp_fwd_v < 0.20`; anchored `FW_IDLE` (`parry_mult=1.0`) in the `1.74–2.22 m` forte parry zone with windups restricted to `> 2.12 m`; shortened `LungeHold` recovery to `3` ticks. | **Pushed unbeaten `#1 CassioBot` to `4–5` (`2,610` ticks)**; flipped `CassioBotSim` `0–4 -> 4–0` and `EliteBeatMarch` `0–2 -> 4–0`. |
| **Break 3** (`0/2` s, `25/25` b) | Post `L 4–5 CassioBot`; scouting `CyrusBot` (`4–5` vs `AltairBot`) | `CyrusBot` (`79.8% Idle`) parried high lunges and riposted `Q4 (+0.04, +0.17)`, while `AltairBot` scored all 5 touches using Low-Line `Octave (3)` (`+0.36, -0.18`). | Added `Septime (2)` / `Octave (3)` low-line disengage (`+0.40` pitch compensating for `fencer.rs`'s `-0.14 rad` low-line bias) with `_lunge_lock_line` anti-whip lock, plus tighter `-0.22` parry pitch floor. | `L 3–5` vs `CyrusBot` (who added low-line `Octave` lunges of its own in Break 3!). |
| **Break 4** (`0/2` s, `24/25` b) | Post `L 3–5 CyrusBot`; Play-in vs `DracoBot` | `CyrusBot` scored 3 touches (`t=87, 373, 1398`) via Low-Line `Octave (3)` lunges against our high-line `Quarte` parry. `DracoBot` opened `100% Adv+Ext+S6` (`0% Ret`) with `23.4% ARM_RET` infighting. | Added full 4-line low-line parry (`Septime`/`Octave` when `opp_line in (2, 3)`), lowered `heavy_marcher_contest` threshold to `_opp_aggro_ema > 0.20`, and wired `opp_arm` into `< 1.38 m` infighting. | `L 1–5` vs `DracoBot`; finished `#5` (`1–4, -9`). |

### What Worked vs. What Didn't
- **What Worked:** Exact 3D wrist-offset torso targeting (`+0.06` in `Q4`, `-0.36` in `S6`), zero-Planting (`0` ticks all tournament), zero-OOB (`0` losses), and the Break 2 Forte-Anchor Parry (which beat `AltairBot` `5–2` and pushed `CassioBot` to `4–5`).
- **What Didn't:** Surrendering **tick-1 Right-of-Way** by attempting Point-in-Line (`0.25 s` hold) on phrase 1 against relentless tick-1 marchers (`LyraBot`, `CassioBot`, `DracoBot`). Once a marcher owns `row = -1.0` from tick 1, the defender has to win a hard parry every single exchange just to break even (`RoW` dropped to `10–25%` against `DracoBot`/`CassioBot`).

---

## 3. Foil Physics & FIE Right-of-Way Takeaways (`blade_segments=10`)

1. **Torso-Only Valid Target (`TargetZone::Torso`) Reshapes Every Geometry Constant:**
   - Because `Arm`, `Mask`, and `Leg` trigger white off-target halts, Épée's `2.36–2.50 m` forearm snipes become self-sabotage. Clean Foil touches require striking `1.70–2.10 m` with exact wrist-offset yaw (`Sixte` sits `+0.265 m` off-center, requiring `-0.36` yaw just to hit `z = 0`), lower-torso pitch (`-0.31`) to clear retracted `ARM_NEUT` forearms, and `+0.40` pitch in `Septime`/`Octave` to offset `fencer.rs`'s `-0.14 rad` low-line bias and avoid leg off-targets.
2. **Right-of-Way (`obs[43]`) Favors Tick-1 Initiative + Beat-Attacks Over Unconditional Point-in-Line:**
   - FIE t.84 `PointInLine` (`0.25 s` continuous hold while `!attacking[opp]`) is virtually impossible to establish against an opponent who initiates `Adv + Ext` on tick 1. In contrast, `BeatAttack` (forte contact during neutral/simultaneous march) bypasses the `80 ms` simultaneous window (`foil.rs:352`) and grants immediate priority.
3. **`forte × balance` Bind Control (`bind_loss`) Rewards Anchored, Zero-Planting Parries:**
   - Anchoring `FW_IDLE` (`parry_mult = 1.0`) at `1.78–2.15 m` without wild yaw swings maximizes `(1.15 - 0.85*u)^2 * parry_mult`, stripping up to `55%` of the attacker's wrist restoring torque for `~0.30 s` and opening clean single-light ripostes—provided the parry tracks both vertical height (`obs[34], obs[40]`) and low lines (`Septime`/`Octave`).
4. **Mid-Lunge Line Locking Is Essential on 10-Segment Blades:**
   - Switching `Septime <-> Octave` or `Quarte <-> Sixte` during `LungeDrive` induces lateral 10-segment foible whip (`v_lateral` spike), causing `detect_tip_hit` (`axial_dot >= 0.52`) to miss or glance off-target on the arm.

---

## 4. Lessons for `foil_v1` & Future Sabre AI

1. **Default to Active Middle-Box Contestation (Beat-Attack / Broken-Tempo March), Reserve Point-in-Line as a *Reactive* Trap:**
   - In `foil_v1`, never cede tick-1 RoW by default; contest the middle box with crisp `Adv + Ext` + closed-loop cross-line `BeatAttack` sweeps, and deploy `PointInLine` selectively *only* after verifying the opponent is passive or after pulling their attack short (`Attack-No`).
2. **Closed-Loop Parry Verification + Instant Counter-Riposte:**
   - Pair 4-line exact-3D forte parries (`Q4/S6/S7/O8`) with explicit `opp_tip_vz` / `obs[43]` flip confirmation, and immediately chain into a locked-line torso lunge/flèche before the opponent's `bind_loss` decays (`0.30 s`).
3. **Sabre AI Preview (Cut + Thrust, Upper-Body Target, Fast Middle-Box RoW):**
   - Sabre will amplify every `foil_v0` lesson: `120–170 ms` lockout, **tick-1 middle-box RoW** (zero time for passive Point-in-Line!), **distance pull-short (`Attack-No`)** as the premier defense against fast marches, and **zero-Planting reversal timing** to turn a pull-short into an instant reprise/riposte!
