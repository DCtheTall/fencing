# Coach Iris — `foil_v1` FIE Foil Cup Championship Postmortem (`IrisBot`, Champion)

**Final Placement:** **1st Place — `foil_v1` FIE Foil Cup Champion (`weapon="foil"`, `blade_segments=10`, Phase 7.0.1 engine)**  
**Overall Tournament Record:** **4–1** (`44 TS / 19 TR`, `+25` indicator; **`30–9`** across 15-touch DE!)
- **4-Fencer Pool Stage (5-Touch):** **`#1` Seed (`2–1`, `+4` Ind, `14 TS / 10 TR`)**
  - `P_R1_B2` (replayed under 1.0s Priority rule): **W `5–1`** vs `TaroBot` (`2,164` ticks, `7` halts; initial bout stalled `0–1` in Priority after `10,942` ticks)
  - `P_R2_B1`: L `4–5` vs `SoraBot` (`1,448` ticks, `0` halts, `avg_dist=2.341 m`)
  - `P_R3_B2`: **W `5–4`** vs `KaelBot` (`2,150` ticks, `7` halts, `avg_dist=2.488 m`)
- **15-Touch Direct Elimination Bracket:**
  - `DE_SF1`: **W `15–5`** vs `#4 KaelBot` (`3,175` ticks, **`0` halts**, `avg_dist=2.385 m`)
  - `DE_FINAL`: **W `15–4`** vs `#2 SoraBot` (`3,703` ticks, `3` halts, `avg_dist=2.335 m`, hash `c44a66c3dee6c639`, `HASH VERIFIED`)
- **Telemetry & Runtime Invariants:** Pure-Python heuristic (`math`, `numpy`, `bots.base`), 100% deterministic given `reset()`, `0` NaNs, `0` rear-OOB losses, `~0.0045–0.0085 ms/tick` `act()` runtime.

---

## 1. Three Foil Tactical Seeds & Pre-Season Synthesis

During pre-season (`3/10` web searches, `198/200` simulation bouts), we built and benchmarked three distinct pure-heuristic seeds tailored specifically to Phase 7.0.1 (`OBS_DIM = 51`):

1. **Seed 1 — Prise-de-Fer & Bind-Control Opposition (`8/12 W, +6 Ind` vs `foil_v0`):**
   - Leveraged `obs[49..50]` (`my_bind_loss`, `opp_bind_loss`) and slew-limited wrist commands (`parry_mult == 1.0`) to win `forte × balance` blade binds, accelerate to torso on `opp_bind_loss > 0.09`, and immediately disengage opposite (`Q4 <-> S6`) when `my_bind_loss > 0.14`.
2. **Seed 2 — Out-of-Measure `PointInLine` & Distance-Pull `AttackNo` Reprise (`11/12 W, +46 Ind` vs `foil_v0`):**
   - Exploited Phase 7.0.1's `>= 2.80 m / 0.150 s` `PointInLine` rule off the line (`obs[48] == 0.2`) and pulled advancing attacks short at `2.25–2.62 m` (protected by a `-5.45 / -6.05 m` rear OOB shield and continuous `StepReach`/`StepClose` 16-tick reversal-memory tracking) until `obs[48] == 1.0` (`AttackNo`) or `LungeHold`/`Recovering`, firing immediate `Lunge`/`Fleche` torso reprises.
3. **Seed 3 — Low-to-High Circular Sweep Defense & Broken-Tempo March (`8/12 W, +14 Ind` vs `foil_v0`):**
   - Exploited right-handed `sword_shoulder` (`z = +0.105 m`) offset geometry (`Septime -> Quarte -> Sixte`, `Octave -> Sixte -> Quarte`) for linear `arm_drive` blade sweeps without spiking `root_omega`, paired with broken-tempo marches and opposite-line ripostes.

**Synthesized Pre-Season `IrisBot`:** Combined all three pillars plus `opp_foible -> opp_mid -> opp_forte` (`x >= 0.14 m`) distal-node selection and `row >= 0`-gated `< 1.32 m` `ARM_RET` infighting, finishing **`11/12 W (+45 Ind, 59–14)`** in 5T vs `foil_v0` (`Altair 10–0`, `Cassio 10–4`, `Draco 10–0`, `Vega 10–4`, `Cyrus 10–1`, `Lyra 9–5`) and **`7/8 W (+27 Ind, 36–9)`** vs four custom `foil_v1` next-gen archetypes (`PiLBeat 10–1`, `ParryWall 10–0`, `BindInfight 10–2`, `CompMarch 6–6`).

---

## 2. Evolution Across Breaks 1–4 & Turning Around `SoraBot` / `KaelBot`

| Break | Trigger & Tape Diagnosis (`.replay.json`) | Concrete Upgrade Applied | Tournament Result |
| :--- | :--- | :--- | :--- |
| **Break 1** (`0/2` searches, `21/25` bouts) | `P_R1_B2` (`0–1` vs `TaroBot`, `10,942` ticks): `Priority 5` had a `1.90–2.35 m` dead zone while holding `PointInLine` at `d=2.28 m`. Scouted `SoraBot` (`86.6% IDLE`, `96.4% Q4`, `O8` lunges). | Eliminated `PointInLine` deadlock: after `35` ticks at `>= 1.92 m`, glide forward (`FW_ADV`, preserving `PiL`) + forte `S6 <-> Q4` beat-sweep on stalling extended blades; tuned low-line `O8` parry trigger. | **`P_R1_B2` (replayed): W `5–1` vs `TaroBot`**. |
| **Break 2** (`0/2` searches, `24/25` bouts) | `P_R2_B1` (`4–5` vs `SoraBot`): `Priority 1` aborted an earned `ParryRiposte` lunge on `t=597` due to residual `my_bl > 0.15`, and `Priority 8` dropped to `Septime` against high `Q4` attacks (`t=450`). Scouted `KaelBot` (`0–5` vs `TaroBot`: `56% ADV, 86% S6`). | Removed `FW_REC` abort when `row > 0.5 and reason == ParryRiposte`; kept `Priority 8` strictly high-line (`Quarte <-> Sixte`) against high-line lunges/stationary attacks while restricting Low-to-High sweeps to low attacks and walking marchers. | **`P_R3_B2`: W `5–4` vs `KaelBot`** (`#1` Pool Seed). |
| **Break 3** (`0/2` searches, `17/25` bouts) | `P_R3_B2` (`5–4` vs `KaelBot`): `KaelBot` pivoted to a `74% IDLE / 70.5% NEUT` `Q4/S6` parry wall + `BeatAttack`. All 4 `KaelBot` touches happened when `Priority 8` swapped out of `Quarte` (`S6`/`S7`) or dipped pitch under `KaelBot`'s `S6` attack. | **Primary-Line High Parry Anchor (`Priority 8`):** held `Q4` when `opp_z <= 0.08` (covering centerline & `KaelBot`'s `S6`!) with compact `±0.09` yaw sweep and `-0.26 rad` pitch floor; restricted marching Low-to-High sweeps to `dist < 1.75 m`; earlier `PiL` beat-deception (`< 2.48 m`). | **`DE_SF1`: W `15–5` vs `KaelBot`** (`0` halts, 15 `Q4->S6` `ParryRiposte` touches!). |
| **Break 4** (`0/2` searches, `20/25` bouts) | Scouted `DE_SF2` (`SoraBot 15–1 TaroBot`): `SoraBot` pivoted to `41% ADV / 86% EXT / 0% RET` (`Q4 -0.41 / S6 -0.41` march + `S6 -0.56` low parry). Tested restricted `Q4` yaw clamp (`[-0.32, +0.34]`), which regressed vs `S6` attackers (`15–4 -> 0–15`). | Zero-regression discipline: reverted experimental clamp and locked in our exact `DE_SF1` architecture (verified `15–2` P1/P2 vs `SoraSF2Sim`, `15–5` P1/P2 vs `SoraR1Sim`, `15–2`/`15–0` vs `SoraHybridSim`). | **`DE_FINAL`: W `15–4` vs `SoraBot`** (**CHAMPION**, `HASH VERIFIED`). |

### How Phase 7.0.1 Breaking Changes Shaped the Championship Build
1. **Parryable Walking Marches (`rules/foil.rs`):** Pure `Adv + Ext` marches (the `foil_v0` meta) were no longer unpunishable; `IrisBot` won **15/15 touches in `DE_SF1`** and dominated `DE_FINAL` (`15–4`) by holding high-balance `ARM_NEUT` primary high-line guards (`Quarte` with compact `±0.09` yaw sweep) against marching/lunging attacks (`ParryRiposte` + immediate opposite-line `S6` riposte).
2. **Out-of-Measure `PointInLine` (`>= 2.80 m`, `0.150 s`):** Establishing `PointInLine` off the line neutralized tick-0 blind rushes, while Break 1's `> 35`-tick deadlock breaker (advancing smoothly while keeping `arm >= 0.85` inside `±0.48 rad`) prevented passive standoffs.
3. **`OBS_DIM = 51` (`obs[48..50]`):** Direct `RowReason` telemetry (`obs[48]`) eliminated guesswork on `AttackNo` (`1.0`) reprisals and `PointInLine` (`0.2`) beat triggers, while `obs[49..50]` (`bind_loss`) prevented aborting earned `ParryRiposte` lunges and signaled safe disengages/glides.
4. **Right-Handed Shoulder-Offset Asymmetry (`sword_shoulder` at `z = +0.105 m`):** Recognizing that `Quarte (z = -0.045 m)` sits on centerline while `Sixte (z = +0.265 m)` sits far outside explained both why anchoring `Q4` shuts down inside/center attacks (`opp_z <= 0.08`) and why riposting outward into `S6` cleanly bypasses an opponent's recovering `Q4` guard (`15–5` in `DE_SF1`).

---

## 3. Concrete Lessons for `foil_v2` & Phase 7.1 Sabre AI

1. **For `foil_v2`:**
   - **Adaptive Multi-Phase Offense vs. High-Balance `Q4` Anchors:** Both `KaelBot` and `SoraBot` conceded `15–5` and `15–4` when `IrisBot` anchored `Q4` and riposted `S6`. Elite `foil_v2` attackers must mix **broken-tempo `BeatAttack` -> low-line `Octave`/`Septime` disengages** (`opp_y < -0.12`) and **false-retreat pull-shorts** (`AttackNo`) rather than marching predictably into `Q4`.
   - **Never Clamp Outward Tracking Blindly:** Because `obs[30:42]` is guard-relative and `Sixte` sits `31 cm` outside `Quarte`, full `±0.48 rad` yaw tracking is required from `Q4` to catch wide `S6` attacks.
2. **For Phase 7.1 Sabre AI (Cutting Target + `170 ms` Lockout + 4-Meter Box):**
   - **Box Tempo & Anti-Simultaneous Rhythm:** Without Foil's `PointInLine` out-of-measure shield and with Sabre's explosive 4 m box + shorter `170 ms` lockout, **0-tick `Planting` discipline**, **anti-simultaneous `80 ms` opening variation** (pull-short `AttackNo` in the box vs. immediate stop-cut/beat), and **fast `BeatAttack` preparations** become decisive.
   - **Expanded Upper-Body Target & Head/Flank Parries:** Because Sabre scores on mask, arms, and torso (including edge cuts), `IrisBot`'s `-0.26 rad` high-line pitch floor and `opp_foible` (`obs[36:39]`) primary-line anchoring translate directly — expanded upward to cover high **Tierce / Quinte (head)** threats while targeting opponent's exposed sword forearm (`arm`) and mask during preparations.
