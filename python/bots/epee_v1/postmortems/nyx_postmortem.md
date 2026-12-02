# Coach Nyx — `epee_v1` FIE Épée Cup Postmortem (`NyxBot`)

**Final Finish:** **3rd-T (DE Semifinalist)** — `#3` Pool Seed (`1–2, +1`) | **DE Semifinal (`DE_SF2`):** L **`14–15`** (`3,372 ticks`, `11` doubles, `3–4` single lights, `0` Planting ticks) vs eventual Champion **`SeleneBot`**.

---

## 1. Tournament Summary

| Stage | Bout | Opponent | Score | Notes |
| :--- | :--- | :--- | :---: | :--- |
| Pool R1 | `P_R1_B2` | `OrionBot` | **W 5–0** | `dbl=0, 576 ticks` — clean pull-short counter-time shutout (`0` lunges needed) |
| Pool R2 | `P_R2_B2` | `SeleneBot` | L 2–5 | `dbl=0, 784 ticks` — exposed `Priority 6` recovering-wall bug & `+0.04` yaw deficit |
| Pool R3 | `P_R3_B1` | `#1 HeliosBot` | L 4–5 | `dbl=0, 689 ticks` — tied `4–4`, edged by 1 arm-extension tick (`0.87` vs `0.90`) |
| DE Semi | `DE_SF2` | `#2 SeleneBot` | L 14–15 | `dbl=11, 3,372 ticks` — led `5–3`, battled to `14–14` sudden-death single light |

- **Overall Record:** `1–3` (`25 TS / 25 TR`, `0` indicator; `0` Planting ticks across all bouts; `0` rear-boundary OOB losses; `~0.003–0.012 ms/tick`, bit-exact deterministic, zero NaNs).
- **Pre-Season Benchmark (`blade_segments=10`, 32 unseen-seed bouts vs `epee_v0.1` Top 4):** **`20–12 (62.5%)`**, `276/246 (+30)`, `94–64` single lights (`HermesBot 8–0`, `AresBot 4–4`, `ApolloBot 4–4`, `ArtemisBot 4–4`), climbing to **`12–4 (75.0%, +18)`** on the 16-bout regression suite after Break 2.

---

## 2. Design Philosophy & 3 Tactical Seeds

`NyxBot` was engineered as a pure-Python heuristic (zero ML/RL) tailored specifically to **`epee_v1`'s breaking physics** through three progressive tactical seeds:

1. **Seed 1 — "Shadow Bind" (`7–9, -27` pre-season):**
   - Built around v1's **exact-Jacobian smooth blade-on-blade binds** (`collision.rs` `arm_drive` bracing + bounce-free linear `arm_push`), infighting `ARM_RETRACT` (`<1.48 m`), flat horizontal reach, and rear piste-boundary lock (`-5.30 m`).
   - *Key Discovery:* Checking ego-frame `obs[41]` (`n4_z`) directly caused false bind-release triggers because switching `Quarte -> Sixte` shifts `my_guard_z` by `+0.31 m`. Fixing this to true world-frame `opp_tip_world_z = n4_z + my_guard_z` paired with own-blade elastic bend (`obs[29] - 4 * obs[20]`) eliminated blind bind-lunges.
2. **Seed 2 — "Nightfall Counter-Time" (`6–10, -4` pre-season):**
   - Introduced **Second-Intention Pull-Short Counter-Time**, an **online per-action single-light ledger** (tracking whether losses came from attacks, recoveries, or defense rather than only double-touch streaks), and `15`-tick (`>0.22 s`) zero-Planting reversal memory.
   - *Key Discovery:* Cut single-light losses sharply, but overly conservative spacing (`brake_dist = 2.48 m`) stalled against passive opponents.
3. **Seed 3 — "10-Segment Whip & Smooth-Bind Synthesis" (`8–8 -> 20–12, +30`):**
   - Exploited the 10-segment blade's **+13% whip peak (`0.192 rad`)** and shorter `8.8 cm` tip tangent via a CoM-safe 2-stage **10-Segment Whip-Snipe** (`+0.22 -> -0.20 rad` wrist snap over static extended bell guards) and low-line **`Septime` thigh disengages** against `Sixte`-heavy defenders.
   - Synthesized all three seeds into a **3-gear online single-light rotation** (`Counter-Time` / `Closed-Loop Smooth-Bind` / `10-Seg Whip & Disengage`) backed by strict zero-impale recovery punishing (`opp_arm <= 0.66`), full-extension hand-before-foot lunge gating (`my_arm >= 0.86`), and early pull-short lunge aborts.

---

## 3. Round-by-Round Evolution (Breaks 1–3)

- **Break 1 (Post-R1 `5–0` vs `OrionBot`, Pre-R2 vs `SeleneBot`):**
  - *Scouted:* `SeleneBot` (`4–5` vs `HeliosBot`) marched early in high-line only (`58% Q / 42% S`, `0.2%` retreats), scoring at `2.36 m` while losing to stationary `2.42–2.52 m` forearm snipes.
  - *Changed:* Raised reach-parity extension to `dist < 3.05 m` and added a stationary `2.36–2.62 m` forearm-snipe hold against extended marchers.
  - *Outcome:* Jumped to `11–5 (68.8%, +17)` vs `epee_v0.1` Top 4, but lost `2–5` to `SeleneBot` in R2 due to two hidden bugs.
- **Break 2 (Post-R2 `2–5` vs `SeleneBot`, Pre-R3 vs `HeliosBot`):**
  - *Scouted (`P_R2_B2` & `P_R2_B1`):* `Priority 6` bypassed `Priority 3`'s zero-impale guard and lunged into `SeleneBot`'s `Recovering (fw=6), arm=1.00` wall (`t=282, 426`); meanwhile, both `SeleneBot` and `HeliosBot` aimed `y = +0.09..+0.10` in `Quarte` forearm standoffs while `NyxBot` aimed `y = +0.06..+0.07` (missing 4.5 cm inside).
  - *Changed:* Added `not opp_vulnerable` guard in `Priority 6`, aligned forearm aiming along the forearm->shoulder axis (`fa_dz = opp_g_z ± 0.045`), and capped `LungeDrive` pitch at `<= +0.02`.
  - *Outcome:* Jumped to **`12–4 (75.0%, +18)`** vs `epee_v0.1` Top 4 and pushed `#1 HeliosBot` to **`4–5`** in R3.
- **Break 3 (Post-R3 `4–5` vs `HeliosBot`, Pre-DE Semi `SF_2` vs `SeleneBot`):**
  - *Scouted (`P_R3_B1` & `P_R3_B2`):* `HeliosBot` edged `4–4` by 1 arm-extension tick (`0.90` vs `0.87`) and wider rim yaw (`y = +0.14`); `SeleneBot` debuted a `Quarte` Flèche (`fw=7, p=-0.18`) that beat `OrionBot` twice (`t=349, 558`).
  - *Changed:* Widened forearm->shoulder rim alignment to `±0.085` (`fa_dy = opp_g_y - 0.026`), added proactive `2.44 m` pre-extension, and locked in a razor-flat standing Anti-Flèche stop-hit (`FW_IDLE`, `pitch in [-0.12, +0.04]`).
  - *Outcome in `DE_SF2` (`14–15` vs eventual Champion `SeleneBot`):* **Completely inverted the forearm standoff** (jumping out to a `5–3` lead with 3 clean single lights at `2.41–2.53 m`, `t=193, 855, 1025`) and conceded **0 Flèche touches**. The bout hinged on two identical close-range `Quarte` lunges at `d = 1.90 m` (`t=1941` for `9–9` and `t=3371` for `15–14`), where `SeleneBot`'s flatter `p = -0.06` lunge beat our `p = -0.13` standing stop-hit by milliseconds.

---

## 4. `v1` Physics Takeaways

1. **10-Segment Tapered Blade (`blade_segments=10`):** Finer capsule resolution and the `8.8 cm` tip segment make **lateral rim clearance** (`fa_dz = opp_g_z ± 0.085`, `y ≈ +0.11..+0.14`) decisive in `2.36–2.53 m` forearm exchanges — a 4 cm yaw error that clipped through or glanced on 4-segment blades cleanly misses or catches the bell guard on 10 segments. The +13% whip also makes controlled wrist-snap angulations viable without tripping CoM instability.
2. **Exact-Jacobian Smooth Blade-on-Blade Binds:** Removing violent high-frequency bounce makes `arm_drive` bracing and linear `arm_push` genuinely controllable, *provided* bind verification uses true world-frame coordinates (`n4_z + my_guard_z`) and own-blade elastic bend rather than guard-relative `n4_z`.
3. **Rear Piste-Boundary Penalty (`±7.0 m`, No Hard Wall):** Hard-locking retreats at `my_pos < -5.30 m` guaranteed **`0` OOB losses** across all 270+ pre-season and tournament bouts. While `epee_v1`'s high-line standoff meta kept average bout positions near center (`±2.5 m`), edge-squeeze logic remains essential insurance against heavy retreaters.
4. **Non-Incrementing Double at `4–4` / `14–14`:** Eliminated cheap double-touch coin-flips at match point — forcing genuine single-light execution at `4–4` (`P_R3_B1`) and `14–14` (`DE_SF2`) where 1 tick of arm extension or `0.07 rad` of stop-hit pitch elevation (`-0.06` vs `-0.13`) decides the championship.

---

## 5. Key Lessons for Upcoming Foil AI (Phase 7)

1. **Smooth 10-Segment Parry-Riposte (`arm_drive` Prise de Fer):** In Foil, parrying an attacker's foible with `Quarte <-> Sixte` / `Septime <-> Octave` linear `arm_drive` transfers **Right-of-Way (RoW)** immediately. Our world-frame tip-deflection + own-blade bend (`obs[29] - 4*obs[20]`) detector translates directly into a **closed-loop parry-confirmation trigger** that fires the riposte on the exact tick steel-on-steel deflection is verified.
2. **Torso-Only Valid Target (`TargetZone::Torso`):** The `2.36–2.53 m` forearm-sniping meta that dominated `epee_v1` vanishes in Foil (arm hits are off-target halts!). That means Foil bots should suppress forearm-aiming, keep blades centered on the **torso lamé (`opp_chest_y ≈ 1.02–1.08 m`)** with razor-flat pitch (`-0.06` to `-0.10`), and use `ARM_RETRACT` (`<1.48 m`) aggressively for close-quarters infighting ripostes.
3. **Feint-Disengage Marches & RoW Ownership (`obs[43]`):** With RoW active, **0-Planting broken-tempo marches** become an offensive weapon rather than a forearm-snipe liability. Combining our `15`-tick reversal memory with **10-segment high-to-low whip-flicks** (landing point-on over a defender's `Quarte`/`Sixte` parry onto the shoulder/back of the torso lamé!) and **compound feint-disengage lunges** (`Quarte` feint -> `Sixte` or `Septime` finish) will be lethal when holding RoW.
4. **14–14 / Priority-Minute Micro-Optimization:** Never allow defensive stop-hit or parry-riposte pitch to sag below `-0.08 rad` inside `2.00 m` — `DE_SF2` `t=3371` proved that `0.07 rad` of vertical flatness (`-0.06` vs `-0.13`) is the difference between a Semifinal exit and a Championship ring.
