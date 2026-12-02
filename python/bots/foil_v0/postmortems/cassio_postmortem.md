# Coach Cassio — `foil_v0` FIE Foil Cup Postmortem (`CassioBot`)

**Final Placement:** **3rd-T (15-Touch DE Semifinalist) — `#2` Pool Seed (`4–1`, `+11`)**
- **6-Fencer Pool Stage (5T, `weapon="foil"`, `blade_segments=10`):** **`4–1` (`#2` Seed, `+11` Ind, `22 TS / 11 TR`)**
  - `P_R1_B2`: **CassioBot 5–0 LyraBot** (`1,705` ticks, `4` halts) — shut out the eventual Champion!
  - `P_R2_B1`: **CassioBot 5–0 CyrusBot** (`865` ticks, `0` halts)
  - `P_R3_B2`: **CassioBot 5–4 VegaBot** (`2,610` ticks, `8` halts)
  - `P_R4_B3`: **CassioBot 5–2 DracoBot** (`2,031` ticks, `8` halts) — undefeated `4–0 (+14)` start!
  - `P_R5_B3`: **AltairBot 5–2 CassioBot** (`827` ticks, `0` halts)
- **15-Touch DE Semifinal (`DE_SF2`):** `#2 CassioBot 7–15` **#3 AltairBot** (`2,853` ticks)
- **Telemetry Invariants:** **`0` `Planting (3)` ticks**, **`0` rear-boundary OOB losses**, **`0` NaNs**, **`0.0023–0.0027 ms/tick`** runtime, **100% bit-exact deterministic** across every pre-season, pool, and DE bout.

---

## 1. Design Philosophy & 3 Tactical Foil Seeds Explored

`CassioBot` was engineered from first principles for FIE Foil (`blade_segments=10`, torso-only valid lamé, `300 ms` lockout, `obs[43]` Right-of-Way, and `forte × balance` `bind_loss` control). During Pre-Season (`3/10` web searches, `189/200` bouts), we benchmarked **3 distinct Foil seeds** against an 8-opponent suite (`AggressiveLungerBot`, `ParryRiposteBot`, `FlickBot`, `SeleneBot`, `HeliosBot`, plus synthetic Foil archetypes `FoilMarcherSim`, `FoilPILSim`, `FoilParryWallSim`):

1. **Seed 1 — High/Low Parry Fortress (`Quarte`/`Sixte` + `Septime`/`Octave`):**
   - `13W–1L–2D (+50, 58–8)` solo. Exploited the fact that lunging fencers drop hip height (`0.84 -> 0.46 m`), matching high marches with `Quarte`/`Sixte` and low-dropping lunges with `Septime`/`Octave` to win `ParryRiposte` + `bind_loss` and riposte to torso. Stalled `0–0` vs `FoilPILSim` without a dedicated Beat-Attack.
2. **Seed 2 — Patient Second-Intention Counter-Time:**
   - `7W–5L–4D (+25, 38–13)` solo. Yielded opening ticks to avoid simultaneous coin-flip rushes, pulled over-committed lunges short (`AttackNo`), and punished recoveries, but surrendered too much tempo to disciplined marchers.
3. **Seed 3 — Controlled Tempo March + Piste-Edge Squeeze:**
   - `7W–3L–6D (+15, 31–16)` solo. Crushed `FoilPILSim` (`10–1`) via decisive Beat-Attacks and kept `ARM_EXT` (`arm >= 0.55` inside the `±0.60` target cone) so priority never dropped to `HESITATION_TIMEOUT_SECS (0.22 s)` `AttackNo`, while herding retreating opponents toward `+7.0 m` OOB.

**Synthesized `CassioBot`:** Combined Seed 1's height-calibrated 4-line Parry Fortress, Seed 2's anti-simultaneous opening + `AttackNo` recovery punishes + Beat-vs-PIL, and Seed 3's priority-preserving RoW march + piste-edge herding + Flèche ripostes (`12W–3L–1D, +48` in 5T; `6W–1L–1D, +70` in 15T).

---

## 2. Round-by-Round Evolution Across Breaks 1–5

### What Drove the `4–0 (+14)` Start (Pools R1–R4)
- **Pool R1 (`W 5–0` vs eventual Champion `LyraBot`) & Break 1 (`0/2` searches, `25/25` bouts):**
  - Scouted `CyrusBot`'s R1 tape (`92.9% Idle`, `68.1% Sixte`, `0.0% Septime`, `Octave p=+0.08` riposte). Raised low-line parry pitch to `+0.02 rad` against upward low-line ripostes and added a gated **`Septime (7)` high-to-low disengage** when a high-line parry wall parries our march `>= 2` times.
  - **Result (`P_R2_B1`):** `Septime (7)` fired (`9.4%`) and shut out `CyrusBot` **`5–0` in `865` ticks (`0` halts)**.
- **Break 2 (`0/2` searches, `23/25` bouts) & Pool R3 (`W 5–4` vs `VegaBot`):**
  - Tape scouting of `VegaBot` (`Adv + Ext + Sixte` tick-0 march, `0%` low-line) + testing vs `VegaR2Sim` exposed a critical geometry flaw: our parry yaw signs (`Quarte: -0.30, Sixte: +0.30`) pointed *outward* away from the chest centerline (`z = 0.0`), causing `0` RoW flips and `21` off-target arm halts.
  - Flipping to a **Diagonal Centerline Forte Barrier** (`Quarte`/`Septime`: `+0.22 rad`; `Sixte`/`Octave`: `-0.26 rad`) flipped `VegaR2Sim` from `0–0` to **`10–0`**, propelled our regression suite to `11W–0L–1D (+54, 59–5)`, and carried us to **`5–4` over `VegaBot`**.
- **Break 3 (`0/2` searches, `25/25` bouts) & Pool R4 (`W 5–2` vs `DracoBot`):**
  - Scouted `DracoBot`'s `72.2% Adv / 58.8% Sixte` relentless march. Added a targeted deep-inside `Sixte` intercept (`opp_34_z < -0.09 -> Quarte yaw = -0.22` at exact `opp_34_y` height) while preserving full `balance = 1.0` (avoiding oscillating sweeps).
  - **Result (`P_R4_B3`):** Full 4-line versatility (`Q4: 55.9%, S6: 25.2%, Se7: 14.0%, O8: 5.0%`) + `ARM_RET` infighting (`16.5%`) defeated `DracoBot` **`5–2`** to reach **`4–0 (+14)`**.

### What Happened Against `AltairBot` (Pool R5 `2–5` & `DE_SF2` `7–15`)
- **Break 4 (`0/2` searches, `11/25` bouts) & Pool R5 (`L 2–5`):** Locked in our undefeated build (`45–0` in Break 4 verification). However, `AltairBot` exposed a specific 3-tick counter-parry trap on all 5 touches (`t=56, 332, 449, 709, 826`): after we parried `AltairBot`'s `Quarte` lunge in `Septime`, our immediate **`Quarte (4)` riposte** drove straight back into `AltairBot`'s active `LungeDrive` blade (`Quarte -0.24, +0.15`), getting counter-parried into a losing `LungeDrive`-vs-`LungeDrive` collision (`5–0`), whereas our two `Sixte (6)` attacks scored cleanly (`2–0`).
- **Break 5 (`0/2` searches, `25/25` bouts) & `DE_SF2` (`L 7–15`):**
  - Break 5 fixed the R5 counter-parry leak (disengaging ripostes to `Sixte(6)` and holding `ParryRiposte` priority while `opp_fw == 4`, flipping `AltairR5Sim` from `0–15` to `0–0`).
  - However, in `DE_SF2`, `AltairBot` **completely pivoted styles**: from an `11.5% Lng` attacker in R5 to an **`80.0% Idle / 84.2% ARM_NEUT / 0.5% Lng`** pure `Q4/S6` parry-riposte wall!
  - Because `CassioBot`'s `Priority 5` initiated a march after `36` ticks and marched **`82.4% Adv` (`87.9% Q4`, `13.1% Lng`)** with **`81.9% ARM_EXT`** straight into `AltairBot`'s `ARM_NEUT` guard (keeping its forte back in front of its chest), `AltairBot` repeatedly parried our `Quarte` lunges with superior forte leverage while our `Septime` disengage only triggered `0.5%` of ticks.

---

## 3. Foil Physics & FIE Right-of-Way Takeaways

1. **Torso-Only Valid Target (`TargetZone::Torso`, `y = 0.84..1.34 m`):**
   - Unlike Épée's flat `y = 1.35 m` forearm meta, Foil attackers must pitch downward (`-0.16..-0.22 rad`) to clear the opponent's extended forearm (`y ≈ 1.35 m`) and hit mid-lower torso (`y = 0.98–1.08 m`) without dropping into the front hip/leg capsule (`y <= 0.915 m`).
   - Online off-target detection (`phase 0/1 -> 2` with unchanged `obs[46]`) is essential to break repetitive white-light loops.
2. **Parry Geometry & `forte × balance` `bind_loss`:**
   - High-line Foil parries (`Quarte`/`Sixte`) must pitch to `-0.18 rad` (not flat `0.0 rad`) to meet descending torso-bound blades, and cross *diagonally across the chest centerline (`z = 0.0`)* rather than pointing outward.
   - Wild oscillating parry sweeps degrade CoM balance (`parry_mult`), losing `forte × balance` bind control; crisp, balanced, height-matched parries win `ParryRiposte` + `bind_loss` reliably.
   - Defending with `ARM_NEUT` (`arm ≈ 0.42`) keeps the bell-guard and forte closer to the chest so an advancing `ARM_EXT` attacker's foible hits your forte (`d_u < a_u`) — the exact mechanism `AltairBot` (`84.2% Neut`) used in `DE_SF2`.
3. **`obs[43]` Right-of-Way State Machine:**
   - Marching requires `arm >= 0.52` inside `±0.60 rad` to avoid `HESITATION_TIMEOUT_SECS (0.22 s)` `AttackNo`, but marching blindly with `ARM_EXT` into a passive `ARM_NEUT` parry wall hands them easy forte-on-foible parries.
   - Riposting back into the *same line* against an active `LungeDrive` invites instant counter-parries; disengaging to the opposite line (`Sixte` after `Quarte`/`Septime` parry) avoids collision counter-parries.

---

## 4. Lessons for `foil_v1` & Future Sabre AI

1. **Anti-Parry-Wall Broken-Tempo Feint-Disengage (Not Predictable `Quarte` Lunges):**
   - Against `> 70% Idle / > 70% Neut` parry walls (like `DE_SF2` `AltairBot`), never commit a straight `Quarte` lunge at `2.04 m`. Instead, detect high `opp_idle_ema` + `opp_neut_ema` online and execute **broken-tempo marches (`Adv` + `ARM_EXT` feint high -> crisp `Septime`/`Octave` or `Sixte` disengage -> close-range `1.70 m` finish or `ARM_RET` infighting)** so the defender's `ARM_NEUT` forte whiffs on air.
2. **`ARM_NEUT` Defensive Forte Positioning:**
   - Adopt `ARM_NEUT` (with `Quarte`/`Sixte` diagonal barrier) when defending at `1.85–2.35 m` against upright `ARM_EXT` marchers so their foible strikes our forte/bell-guard (`GuardBlock` -> instant `ParryRiposte`) rather than grazing our extended arm off-target.
3. **Transfer to Sabre AI:**
   - In Sabre, RoW + fast simultaneous-window tempo + whole-upper-body target (mask/arm/torso valid, cutting edge!) will amplify **zero-planting footwork (`0` Planting ticks)**, **anti-simultaneous second-intention pull-shorts**, and **fast high/outside-line parries** (Tierce/Quinte) paired with immediate opposite-line ripostes.
