# Coach Kael — `foil_v1` FIE Foil Cup Postmortem (`KaelBot`, #4 Seed / DE Semifinalist)

**Final Placement:** **DE Semifinalist (`#4` Seed, `1–2` Pool / `0–1` DE)** (`weapon="foil"`, `blade_segments=10`, Phase 7.0.1 engine)
- **Pool Stage (5-Touch):**
  - `P_R1_B1`: **W `5–2`** vs `SoraBot` (`988` ticks, `0` halts, `avg_dist=2.581m`)
  - `P_R2_B2`: L `0–5` vs `TaroBot` (`660` ticks, `0` halts, `avg_dist=2.531m`)
  - `P_R3_B2`: L `4–5` vs `IrisBot` (`2,150` ticks, `7` halts, `avg_dist=2.488m`)
- **15-Touch Direct Elimination (`DE_SF1`):**
  - `DE_SF1`: L `5–15` vs `#1 IrisBot` (`3,175` ticks, **`0` halts**)
- **Runtime & Stability Invariants:** **`0` `Planting (3)` ticks** across every tournament bout (`P_R1_B1`, `P_R2_B2`, `P_R3_B2`, `DE_SF1`), **`0` rear-boundary OOB losses**, **`0` NaNs**, **`0.0021–0.0052 ms/tick`** pure-Python runtime, **100% deterministic** given `reset()`.

---

## 1. Design Philosophy & 3 Pre-Season Foil Tactical Seeds

`KaelBot` was built as a pure-Python deterministic heuristic (`math`, `numpy`, `bots.base` only) for Phase 7.0.1 `sim-core` FIE Foil (`blade_segments=10`, parryable walking marches, `>= 2.80 m / 0.150 s` out-of-measure `PointInLine`, `OBS_DIM = 51` telemetry `obs[48..50]`, and right-handed shoulder-offset asymmetry). During Pre-Season (`3/10` web searches, `200/200` bout simulations), we prototyped and benchmarked three distinct Foil seeds against `foil_v0` opponents (`LyraBot`, `AltairBot`, `CassioBot`, `DracoBot`, `VegaBot`, `CyrusBot`) and synthetic `foil_v1` archetypes (`Synth_PiLHold`, `Synth_ParryWall`):

1. **Seed 1 — Forte-on-Foible Beat-Attack Breaker & Out-of-Measure `PointInLine` (`2W–3L, +1` solo; `5–0` vs `AltairBot`, `5–0` vs `ParryWall`):**
   - Read `obs[48] == 0.2` (`PointInLine`) and `obs[50]` (`opp_bind_loss`), executed 3D `obs[36:39]` (`opp_n3`) forte-on-foible `BeatAttack` sweeps, and snapped straight to the open torso lamé line once `BeatAttack (0.6)` or `opp_bind_loss > 0.15` fired. Also established out-of-measure `PointInLine` (`>= 2.82 m`) against rushers.
2. **Seed 2 — Second-Intention Parry-Counter-Riposte & Grace-Window Reprise (`3W–2L, +9` solo, `1` halt; `5–0` vs `LyraBot`, `5–0` vs `CassioBot`, `5–0` vs `ParryWall`):**
   - Used `ARM_NEUT` (`parry_mult == 1.0`) 3D blade-height parries with centerline sweep pulses inside `2.14 m` to win Phase 7.0.1 `ParryRiposte (0.8)` against both lunges and walking marches, immediate opposite-line ripostes, counter-parries on `obs[49]` (`my_bind_loss > 0.14`) or parry-flips, and `80 ms` `ATTACK_END_GRACE_SECS` reprises.
3. **Seed 3 — Broken-Time Tempo March & Compound Feint-Disengage (`4W–1L, +5` solo; `5–2` vs `LyraBot`, `5–4` vs `AltairBot`, `5–1` vs `DracoBot`, `5–3` vs `ParryWall`):**
   - Varied off-the-line tempo to dodge `80 ms` `SIMULTANEOUS_WINDOW_SECS` collisions, inserted outer-measure tempo breaks within the `220 ms` `HESITATION_TIMEOUT_SECS` budget, and enforced anti-pull-short discipline (`lmax = 1.90 m` vs fast retreats).

**Synthesized `KaelBot` Pre-Season Benchmark (16-bout both-sides 5T suite):** **`10W–6L` (`61–44, +17`, `11` halts total)** — sweeping `CassioBot` (`5–4, 5–2`), `DracoBot` (`5–1, 5–3`), `CyrusBot` (`5–0, 5–0`), and `Synth_ParryWall` (`5–0, 5–0`), with `0` `Planting` ticks and `0` OOB losses.

---

## 2. Evolution Across Adjustment Breaks 1–3

| Break | Trigger / Scouted Tape | Forensic Diagnosis | Upgrade Applied | Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **Break 1** (`0/2` searches, `16/25` bouts) | `SoraBot 2–5 KaelBot`; scouting `TaroBot` (`P_R1_B2`) | `KaelBot` beat `SoraBot` via `BeatAttack` (`470` RoW ticks, `0` halts). `TaroBot` played a `99.4%` Idle `ARM_NEUT` parry wall (`Quarte` ripostes at `p=-0.28, y=+0.06`). | Dynamic counter-parry line breaking when `opp_line` changes or `LungeDrive` starts (`4d`); added `2.14–2.38 m` beat-sweep vs passive parry walls (`3c`). | Verified `5–0` (P1/P2) vs `TaroHardSim`, `5–4` vs `CassioBot`, `5–1` vs `DracoBot`. |
| **Break 2** (`0/2` searches, `22/25` bouts) | `KaelBot 0–5 TaroBot`; scouting `IrisBot` (`P_R1_B2`, `P_R2_B1`) | In `P_R2_B2`, `KaelBot` repeatedly won `BeatAttack` (`TaroBot` `bind_loss=0.14..0.17`) in `Sixte` at `d=2.41–2.45 m`, but stale `self._beat_line` defaulted to `_L_Q4` so `_OPP_LINE[_L_Q4]` kept `KaelBot` in `Sixte` into `TaroBot`'s `Quarte` parry. `TaroBot`'s `Sixte` ripostes (`y=-0.21`) also slipped past `-0.14` lunge parry clamp. | Recorded `self._beat_line = my_line` on `BeatAttack` transitions (`3b`), extended beat/bind-loss `lmax` to `2.34 m`, relaxed `is_lunge` parry yaw clamp to `±0.24`, and added `Octave`/`Septime` low-line beat finishes vs parry walls. | Flipped `TaroR2Sim` `0–5 -> 5–0` (P1/P2) & `IrisR2Sim 5–0` (P1/P2); reverted a `2.42 m` sweep pulse test that regressed `IrisR2Sim`. |
| **Break 3** (`0/2` searches, `9/25` bouts) | `KaelBot 4–5 IrisBot` (`P_R3_B2`, `2,150` ticks, `7` halts) | Break 2's low-line `Octave (3)` beat switch pitched up (`+0.28`) into `IrisBot`'s mask/arm (`3` wasted halts at `t=646, 1193, 1740`). All `3` of `IrisBot`'s touches (`t=508, 1055, 1602`) came from `Section 2` lunging at `opp_rec_ticks >= 3` (`d=1.74 m`) while `row == -1.0` (`80 ms` grace still active!). | Removed `_L_O8`/`_L_S7` from `_RR_BEAT` (`3b`); gated `Section 2` reprise on `row >= -0.1 or (opp_rec_ticks >= 5 and dist >= 1.88)`; widened `LungeDrive` hysteresis (`ref_z > 0.22 / < -0.12`). | `0` halts in `DE_SF1`; verified `15–7` (P1/P2) vs `IrisR3Sim`, `15–0` vs `SoraR3Sim`, `15–0` vs `CassioBot`, `15–7` vs `DracoBot` in 15T DE. |

---

## 3. Forensic Analysis of `DE_SF1` (`#1 IrisBot 15–5 #4 KaelBot`) & Phase 7.0.1 Meta

### What Worked
1. **Clean Target Discipline & Zero Footwork Penalties:** `KaelBot` recorded **`0` halts** across all `3,175` ticks of `DE_SF1` (and `0` halts in `P_R1_B1` and `P_R2_B2`), **`0` `Planting` ticks** (vs `20` for `IrisBot` in `DE_SF1`), **`0` OOB losses**, and low `max_bl = 0.08` (`max_bind_loss`).
2. **Beat-Attack & Out-of-Measure `PointInLine` Exploitation:** `KaelBot`'s `4a`/`5` 3D-tracked `BeatAttack` cleanly solved `SoraBot` (`5–2` in R1, `470` `BeatAttack` RoW ticks) and scored `KaelBot`'s repeating clean attacks in `DE_SF1` (`t=101, 748, 1395, 2042, 2689`, all `5` touches at `d=2.28 m`).

### What Broke in `DE_SF1` (`IrisBot 15–5 KaelBot`) & `P_R2_B2` (`TaroBot`)
1. **Low Pre-Lunge Parry Pitch Floor (`p = -0.44` vs `IrisBot`'s `-0.14..-0.24` `Sixte` Riposte):**
   - `DE_SF1` settled into a deterministic 4-touch cycle (`1–3 -> 2–6 -> 3–9 -> 4–12 -> 5–15`). On `10` of `IrisBot`'s `15` touches (`t=240, 447, 586, ...`), `IrisBot` parried `KaelBot` (`Parry: 1,370` RoW ticks!) and fired flat `Sixte` riposte lunges (`p = -0.14..-0.24, y = -0.26..-0.27`).
   - Because `KaelBot`'s `4d` parry used `p_floor = -0.44` when `opp_fw != _ST_LUNGE_DRIVE` (right before `IrisBot` lunged), `KaelBot` sat in `Quarte` pitched down at **`p = -0.44` (`-14417`)** — `0.20–0.30` normalized pitch below `IrisBot`'s incoming `Sixte` blade, letting `IrisBot` score `10` straight times over `KaelBot`'s low guard.
2. **Repeating Deterministic Line/Tempo Cycles in 15-Touch DE:**
   - Because `KaelBot`'s `wait_ticks` and `pref_line` alternated only on `self._ex_idx % 2`, `IrisBot` (which parried `KaelBot`'s predictable `Quarte`/`Sixte` entries at `2.20 m`) locked into a `3-for-1` loop (`4` touches repeated 5 times) without `KaelBot` shifting measure (`pull-back` / deeper `2.00 m` feint-disengage) or forcing `IrisBot` to initiate.
3. **Phase 7.0.1 Parryable Marches vs `TaroBot`'s Sweeping `ARM_NEUT` Wall (`P_R2_B2`):**
   - Under Phase 7.0.1 (`rules/foil.rs`: `attacker_marching` parryable via `defender_active_sweep` and `d_u <= a_u + 0.06`), marching forward with `ARM_EXT` at `2.35–2.45 m` without a genuine `ARM_NEUT` feint/withdrawal hands patient defenders (`TaroBot`, `IrisBot`) easy `ParryRiposte` flips (`1,370` ticks in `DE_SF1`).
4. **Right-Handed Shoulder-Offset Asymmetry (`obs[18..42]` & `obs[48..50]`):**
   - Because `Quarte` (`z ≈ -0.045 m`) sits near centerline while `Sixte` (`z ≈ +0.265 m`) sits far outside, `KaelBot`'s `50.1%` `Sixte` usage required sharp inward yaw (`-0.24..-0.38`), whereas `IrisBot` (`70.9%` `Quarte`) and `TaroBot` (`94.7%` `Quarte`) kept their forte naturally centered over torso with compact wrist angles.

---

## 4. Concrete Lessons for `foil_v2` & Phase 7.1 Sabre AI

1. **For `foil_v2`:**
   - **Never Drop High-Line Parry Pitch Below `-0.30` Inside `2.30 m`:** Reserve `p = -0.44` strictly for low-line `Septime`/`Octave` blades (`opp_n3_y < -0.22`). Keep `Quarte`/`Sixte` parry pitch clamped to `[-0.30, +0.16]` regardless of `opp_fw` so a defender's pre-lunge `Quarte` guard isn't baited downward right before a flat `-0.18` `Sixte` riposte.
   - **True Within-Bout Concede-Rate Adaptation (Breaking 3-for-1 DE Loops):** Track `opp_parry_conceded` per exchange; if an opponent parries our `Attack` twice (`>= 2` `ParryRiposte` losses), automatically shift out of deterministic `ex_idx % 2` marches into **longer `ARM_NEUT` defensive measure (`2.30–2.65 m`)**, **close-in `1.92 m` compound 1–2 disengages**, or **second-intention `AttackNo` pull-short baits**.
   - **Instant `obs[50]` (`opp_bind_loss > 0.12`) Exploitation:** Combine `BeatAttack` with immediate `StepReach`/`Lunge` acceleration and opposite-line targeting during the `~0.25 s` window where the opponent's wrist torque is suppressed.
2. **For Phase 7.1 Sabre AI:**
   - **4-Meter Box Tempo & Anti-Simultaneous Priority:** Sabre has no `PointInLine` dominance off the line and a much shorter lockout (`170 ms`) with edge-cut registration across the entire upper body (mask, torso, sword arm). `KaelBot`'s **zero-Planting reversal engine (`0` Planting ticks)**, **`obs[48]` `row_reason` state-machine awareness**, and **staggered opening / `AttackNo` grace timing (`80 ms`)** translate directly to winning the 4 m box battle.
   - **Upper-Body Target & High Parries (`Tierce` / `Quarte` / `Quinte`):** Unlike Foil's `-0.18` chest-lamé pitch (where dropping too low hits off-target legs), Sabre's valid upper-body + mask + arm target rewards **stop-cuts to the extending forearm (`opp_arm > 0.50` in preparation)**, **head/flank cuts over high-line parries**, and **compact `parry_mult == 1.0` parry-ripostes** that never dip below `-0.28`.
