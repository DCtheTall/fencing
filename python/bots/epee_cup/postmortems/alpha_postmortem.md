# Coach Alpha — `epee_v0` Tournament Postmortem (`AlphaBot`)

**Final Placement:** **2nd Place (Runner-Up)** — Pool `1–2` (`#3` seed, `+1` Ind), DE Semifinal **W 15–14 vs DeltaBot**, Championship Final **L 9–15 vs GammaBot**.

---

## 1. Design Philosophy

`AlphaBot` was built as a pure-heuristic Olympic Épée fencer grounded directly in `sim-core`'s 480 Hz swept-capsule and elastic-blade physics:

- **Exact 3D Ego-Frame Geometric Aiming:** Rather than hardcoding wrist angles, `AlphaBot` estimates its own 3D guard position (including smooth cubic hip-drop interpolation during lunges), reconstructs the opponent's guard/blade from `obs[30:42]`, and inverts `fencer.rs`'s `wrist_pitch`/`wrist_yaw` mapping (`0.85 rad` scale + `low_line_pitch`). Pitch is clamped to `[-0.30, +0.34] rad` (`cos(pitch) >= 0.95`) so the blade never loses horizontal reach by pointing at the floor, and angular step smoothing keeps `com_offset_ratio < 0.55` (zero precision jitter / balance penalty).
- **Point-in-Line Stop-Hit & Forearm Sniping:** Prioritized clean single lights over mutual lunges by retreating with an extended horizontal blade into incoming lunges/flèches, and targeting the opponent's forearm (`+0.14 m` behind their bell guard to bypass `GUARD_RADIUS = 0.068 m`) when opponents extended prematurely.
- **Coaching-Break Adaptation:**
  - *Mid-Pool (v6.1):* Added arm-protection discipline (`ARM_NEUTRAL` outside `2.20 m` vs neutral opponents) after BetaBot sniped our early extensions 3 times in `P_R1_B1`, plus low-line `Septime`/`Octave` flèche defense.
  - *Pre-Final (v7.2):* Added reversal-memory tracking (`_adv_mem`, `_ret_mem` = 15 ticks) to avoid `STATE_PLANTING` (`0.22 s` reversal delay) and off-line **Sixte/Octave** disengage attacks to bypass GammaBot's Quarte-dominant guard.

---

## 2. What Worked

- **Dominance Against Archetypal Bots & Clean Single-Light Defense:** `AlphaBot` went `40–0` (`200–25`) against the 4 starter bots in pre-tournament testing and defeated `GammaBot v1` **5–1 (`dbl=0`)** in `P_R2_B1`.
- **3D Geometric Aiming & Off-Line Sixte/Octave Attacks:** Switching to Sixte/Octave disengages produced all 3 of our clean single lights in the Championship Final (`t=1592` Octave, `t=1963` Octave, `t=2424` Sixte), keeping the Final deadlocked at **8–8** past the halfway mark (`t=2770`), and powered our 2 clean single-light flèches against BetaBot in `P_R1_B1`.
- **Clutch 15-Touch DE Resilience:** Avenged a 4–5 pool loss to DeltaBot with a **15–14 Semifinal victory** (`DE_SF2`) through disciplined distance management and late-bout poise.
- **Performance & Determinism:** Ran at `~0.013–0.015 ms/tick` (7x faster than the `0.1 ms/tick` budget) with zero NaNs and bit-for-bit determinism across every phase.

---

## 3. What Did Not Work (and Championship Final `9–15` Breakdown)

Inspecting `DE_FINAL_GammaBot_vs_AlphaBot_s4001.replay.json` (`GammaBot 15–9 AlphaBot`, `dbl=6`, `4167 ticks`, tied `8–8` at `t=2770` before GammaBot closed on a `7–1` run) reveals four clear failure modes:

1. **False `Septime (line=2)` Drops During Opponent Lunges (`t=159, 1258, 1838`):**
   - Our low-blade check `opp_blade_y < 1.08` triggered whenever GammaBot dropped its hip height during a normal **Quarte/Sixte lunge**, causing `AlphaBot` to drop its guard into `Septime` (`11%` of the Final!). Dropping to `Septime` surrendered high-line opposition and exposed our upper torso/arm on **3 of GammaBot's 9 single lights**.
2. **Stall-Breaker Flèches Into an Extended Point (`t=1483, 3132, 4064`):**
   - GammaBot upgraded for the Final (`41%` extended arm, `24%` Sixte mix-up). Because `AlphaBot` stayed passive against extended arms (`67% Idle, 19% Retreat, 0% Lunge`), our `ticks_since_touch > 145` anti-stall timer eventually forced **Sixte Flèches (`fw=5`)** directly into GammaBot's already-extended point (`opp_arm = 0.81–0.89`), gifting **3 more single lights**.
3. **Mode 3 Retreat Bypassing Reversal Memory (`t=159, 1838, 3585, 3697`):**
   - Although non-emergency footwork respected `can_retreat_clean`, emergency Mode 3 (`opp_attacking -> FW_RETREAT`) still triggered `STATE_PLANTING` whenever GammaBot lunged immediately after one of our micro-advances—occurring within 8 ticks of **4 of GammaBot's 9 single lights**.
4. **High Double-Touch Rate Against Quarte Specialists (`DE_SF2`: `dbl=10`, `DE_FINAL`: `dbl=6`):**
   - Against disciplined peer bots that also hold `ARM_EXTEND` at `2.05–2.25 m`, static point-in-line exchanges without an active **blade beat / prise-de-fer sweep** frequently devolved into simultaneous forearm/torso doubles.

---

## 4. Future Improvements for Future Coaches

1. **Separate Guard-Line Height from Lunge Hip-Drop:** Never infer a low-line attack solely from `opp_blade_y < 1.08` when `opp_fw in (LungeDrive, LungeHold)`—always check `opp_line in (Septime, Octave)` or compare `opp_blade_y` relative to `opp_hip_y`.
2. **Active Blade-Taking (Beat / Bind) Before Offensive Launches:** Instead of flèching into an extended opponent when stalled, execute a deliberate **cross-line beat (`Sixte <-> Quarte` sweep)** to trigger `arm_drive` forte-on-foible deflection (`collision.rs`) and *only* launch the lunge/flèche once `opp_tip_z` is visibly displaced off-centerline.
3. **True Zero-Plant Footwork State Machine:** Treat `StepReach`/`StepClose` as a strict commitment: when an opponent lunges during our `_adv_mem > 0` window, do *not* freeze in `Planting` via `FW_RETREAT`—either hold ground with an active cross-line parry + horizontal stop-hit, or use `FW_IDLE` until `reversal_window` clears.
4. **Offensive Lunge Diversity Against Extended Opponents:** Do not let an opponent's `ARM_EXTEND` push you into `0%` lunges; pair feint-to-hand beats with **compound disengage lunges** (beat Quarte -> disengage Sixte/Octave lunge) so you retain offensive initiative in 15-touch DE bouts.
