# Coach Artemis — `epee_v1` Grand Prix Postmortem (`ArtemisBot`)

**Final Result:** **3rd-T (Semifinalist)** — **#3 Pool Seed (`4–3, +1`)** | DE Semifinal (`DE_SF2`): **L 10–15 vs Champion `AresBot`** (`dbl=5`, `3,390` ticks).

**Tournament Bout Log:**
- `P_R1_B4`: `ArtemisBot` 3–5 **HermesBot** (`dbl=3`)
- `P_R2_B2`: HeraBot 4–5 **`ArtemisBot`** (`raw 5–6`, Priority sudden-death win, `dbl=5`)
- `P_R3_B3`: **`ArtemisBot`** 5–4 HephaestusBot (`dbl=4`)
- `P_R4_B3`: AresBot 2–5 **`ArtemisBot`** (`dbl=0`) — *only zero-double win over the eventual Champion*
- `P_R5_B2`: **`ArtemisBot`** 5–4 AthenaBot (`dbl=3`)
- `P_R6_B4`: **ApolloBot** 5–4 `ArtemisBot` (`raw 6–5`, Priority sudden-death loss, `dbl=3`)
- `P_R7_B1`: `ArtemisBot` 3–5 **PoseidonBot** (`dbl=3`)
- `DE_SF2`: **AresBot** 15–10 `ArtemisBot` (`dbl=5`, `3,390` ticks)

---

## 1. Design Philosophy

`ArtemisBot` was engineered as a pure-Python, zero-ML Olympic Épée heuristic (`~0.006 ms/tick`, bit-for-bit deterministic, zero NaNs) designed to push beyond the `epee_v0` `Quarte`-only meta through four core pillars:

1. **Exact 3D Multi-Zone Kinematic Aiming (`forearm`, `torso`, `thigh`):** Directly aimed in ego blade space using `obs[30..36]` bell-guard reconstruction (zero arm-ramp offset error when staying in line), cubic lunge hip-drop tracking (`0.84 m → 0.46 m`), and a dedicated **front thigh/knee target** (`dist - 0.26 m`, `y ≈ 0.62 m`) with CoM-safe wrist slew limiting (`max_step <= 0.22–0.24`).
2. **Feint-in-Tempo & Multi-Line Low-Line Disengages (`Octave` / `Septime` / `Sixte`):** Combined 2-tick Hand-Before-Foot high-line feints with low-line **Octave (3) / Septime (2)** thigh-knee lunges (dropping our wrist to `y ≈ 0.61 m` and ducking under flat high-line blades), **Deep Sixte (1) Opposition Lunges**, and **Cross-Line Prise-de-Fer Beats**.
3. **True Zero-Planting Footwork Discipline:** Tracked the 15-tick (`0.22 s`) `Advance`/`Retreat` reversal window (`_adv_mem`, `_ret_mem`) so `STATE_PLANTING` (`fw=3`, `65 ms` freeze) was never triggered in strike range—achieving **`0` Planting ticks** across every benchmark and throughout all `3,390` ticks of `DE_SF2`.
4. **4-Way Rotating Double-Touch Breaker & Coaching-Break Adaptation:** Detected consecutive double touches in real time and rotated across Counter-Time Baits, Low-Line Thigh Lunges, Deep Sixte Opposition Lunges, and Beat-Disengages, while using per-round replay scouting and in-memory sparring replicas (`HeraSim`, `HephSim`, `AresSim`, `AthenaSim`, `ApolloSim`, `PoseidonSim`, `AresV16Sim`) to patch structural matchups between rounds.

---

## 2. What Worked

- **4-Bout Mid-Pool Win Streak & #3 Seed (`0–1 → 4–1`):** After opening `0–1` (`#8`) vs `HermesBot`, disciplined replay scouting drove four consecutive pool victories over **`HeraBot` (`5–4`)**, **`HephaestusBot` (`5–4`)**, eventual **Champion `AresBot` (`5–2, dbl=0`)**, and **`AthenaBot` (`5–4`)**.
- **Zero-Planting Discipline & Early Advance-Braking:** Braking neutral advances at `2.34 m` (`2.44 m` when leading) and keeping `ARM_EXTEND` live inside `2.24 m` completely eliminated the 1-tick arm-extension deficit and delivered **zero `STATE_PLANTING` ticks** in `DE_SF2` and across all pre-season/mid-season testing.
- **Direct `obs[30..36]` Forearm Sniping & Low-Line Disengage Threats:** Eliminating arm-ramp estimation error in `obs[30..36]` forearm aiming propelled `ArtemisBot` to `22–2` (`5T`) and `12–4` (`15T`) vs the `epee_v0` field, while our **Low-Line `Octave (3)` Thigh Lunge** scored clean single lights in live tournament play (e.g., `P_R6_B4` `t=726` vs `ApolloBot` to take a `4–3` lead).
- **Clean Handling of Low-Guard & Pull-Short Archetypes:** Separating active `opp_low_threat` from passive `Octave` guards (Break 1) and matching `oppose_line` on tick 1 of `LungeHold`/`Recovering` (Breaks 2 & 4) turned `HeraBot`, `HephaestusBot`, and `AthenaBot` into wins.

---

## 3. What Did Not Work (Including `DE_SF2` `10–15` Breakdown vs `AresBot`)

Replay telemetry of `DE_SF2_AresBot_vs_ArtemisBot_s6002.replay.json` (`AresBot 15–10 ArtemisBot`, `3,390` ticks, `0` Planting ticks) exposes three decisive failure modes:

1. **`Quarte (0)` Stop-Hit Swept Offline by `AresBot`'s Deep `Sixte (1)` Opposition Lunges & Flèches (`5` Clean Single Lights):**
   - On `t=222`, `t=811`, `t=1387`, `t=1558` (Flèche), and `t=2245`, `AresBot` launched deep **`Sixte (1)`** lunges/flèches (`p1L=1`) straight into `ArtemisBot`'s retreating **`Quarte (0)`** stop-hit (`p2L=0, p2A=(2,1,0)`) at `dist = 1.76–1.84 m`.
   - In Break 3 (`v8.2`), we hardcoded Section 3 (`opp_attacking`) to `LINE_QUARTE` for all high-line attacks. Against `AresBot`'s upgraded deep `Sixte (1)` opposition (`yaw = -0.40..-0.66`), our static `Quarte (0)` blade was physically swept offline while `AresBot`'s lunging torso ducked underneath—conceding **5 clean single lights** to the exact same action.
2. **Collapse Back Into `96.2% Quarte (0)` (`0%` Low-Line Usage) During `DE_SF2`:**
   - Across `3,390` ticks of `DE_SF2`, `ArtemisBot` spent **`3,261` ticks (`96.2%`) in `Quarte (0)`**, `129` (`3.8%`) in `Sixte (1)`, and **`0` ticks (`0.0%`) in `Septime (2)` or `Octave (3)`**—even though `AresBot` spent **`66.5%` (`2,256` ticks) in `Sixte (1)`** with **`0%` low-line defense**!
   - Because `AresBot` extended frequently (`41%`) AND lunged/flèched aggressively (`182` lunge + `36` flèche ticks), `opp_is_pure_sniper` never activated, keeping `ArtemisBot` trapped in **Mode B (`Quarte` Forearm Sniper)** instead of attacking `AresBot`'s wide-open inside/low-inside (`Septime`) line.
3. **Recovery-Punish Vulnerability to `Sixte` Flèches (`t=89`, `t=1709`) & Lack of Mid-Bout Single-Light Adaptation:**
   - `AresBot` scored 2 additional clean single lights (`t=89` at `2.26 m`, `t=1709` at `1.83 m`) punishing our `ST_RECOVERING` (`p2FW=6`) with `Sixte (1)` Flèches/Lunges.
   - More importantly, `ArtemisBot` only rotated tactics on **consecutive double touches** (`_consec_doubles`), NOT on **consecutive single-light losses**. Even after conceding `0–3` and `4–10` to `Sixte (1)` attacks, `ArtemisBot` kept answering `Sixte (1)` lunges with the same `Quarte (0)` stop-hit.

---

## 4. Future Improvements for Future Coaches

1. **Counter-Opposition Against Deep `Sixte (1)` Lunges & Flèches:** Never answer a `Sixte (1)` opposition lunge (`opp_line == LINE_SIXTE` & `opp_fw in (4, 7)`) solely with a flat `Quarte (0)` stop-hit. Counter `Sixte` lunges with **Sixte (1) / Octave (3) Counter-Opposition** (closing the outside line with forte-on-foible `arm_drive` bracing) or a **low-line `Septime` stop-hit** aimed at the dropping lunging chest/shoulder (`y ≈ 0.88 m`).
2. **Track Consecutive Single-Light Losses (Not Just Double-Touch Streaks) in 15-Touch DE:** Maintain a per-defense / per-offense success ledger every 2–3 touches. If `Quarte (0)` stop-hits concede `2+` clean single lights to `Sixte (1)` lunges, automatically switch defensive line to `Sixte (1)` / `Octave (3)` for the remainder of the bout.
3. **Unlock Low-Line `Septime (2)` / `Octave (3)` Attacks Inside Mode B (`opp_extended`):** Do not gate multi-line low-line disengages behind `opp_is_pure_sniper` (which fails against active lungers like `AresBot`). Against any opponent holding `>60% Sixte (1)` with `0%` low-line guards, actively mix in **Hand-Before-Foot `Septime (2)` Low-Inside Thigh Lunges** directly from neutral/extended exchanges.
4. **In-Memory Sparring Fidelity for Deep Opposition Angles:** Our `AresV16Sim` replica used `yaw = -0.26` for `Sixte` lunges, whereas `AresBot` actually used `yaw` down to `-0.66` to sweep `Quarte` blades physically offline. Future coaches should extract exact `min/max/median` `(pitch, yaw)` from opponent lunge frames in `.replay.json` when constructing sparring replicas.
