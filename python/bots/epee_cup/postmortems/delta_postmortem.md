# Coach Delta — `DeltaBot` Postmortem (`epee_v0` FIE Épée Cup)

**Final Result:** **3rd-T** | Pool **2–1** (Seed #2: L 2–5 GammaBot, W 5–4 BetaBot, W 5–4 AlphaBot) | DE Semifinal: **L 14–15 AlphaBot** (`dbl=10`, `2305 ticks`).

---

## 1. Design Philosophy
`DeltaBot` was built as a pure-Python Olympic Épée heuristic bot grounded directly in the 480 Hz 3D physics engine (`fencer.rs`, `blade.rs`, `collision.rs`, `sim.rs`):
- **Exact 3D Skeleton & Blade Geometry Aiming**: Line-compensated lateral yaw (`Quarte` aligned at `z = -0.045 m` onto opponent torso/forearm; `Sixte`/`Octave` compensated inward) and posture-compensated elevation pitch (`+0.14` when lunging into a standing opponent, `-0.20` when countering a lunging opponent whose hips drop `0.38 m`).
- **CoM Balance Preservation**: Slew-rate-limited wrist outputs kept angular velocity/acceleration below the `swing_instability` deadzone (`com_offset_ratio < 0.55`), maintaining `100%` lunge reach, `100%` parry torque, and `0.0` tip jitter.
- **Early-Brake Accordion Distance Control & Recovery Punishing**: Braking advances early (`~2.48 m`) to avoid the `0.065 s` direction-reversal `Planting` freeze, pulling opponent lunges short, and punishing `ST_RECOVERING` (where backward `root_vx` makes it physically impossible for the opponent to depress the axial tip switch).
- **Mid-Pool v9 Evolution**: After scouting Pool Rounds 1–2 replays, added calibrated forearm/chest pitch (`-0.16` in Quarte), a **Hand-Before-Foot** `PRE_LUNGE` protocol (`arm >= 0.76` before driving legs), `WRIST_SNIPE` early extension matching (`dist <= 2.46 m`), anti-Flèche retreating stop-hits, and reversal-window tracking (`_ticks_since_advance`).

---

## 2. What Worked
1. **Mid-Pool Tape Scouting & Comeback to Seed #2**:
   - Diagnosing our Pool R1 loss to GammaBot (`2–5`) and early BetaBot touch revealed that our original Quarte base pitch (`-0.04`) sailed ~12 cm over opponents' forearms while lunging from `arm=0.42` caused us to impale ourselves on standing `pitch = -0.18` points.
   - Fixing our pitch to `-0.16`, adding `PRE_LUNGE`, and matching AlphaBot's `2.25–2.42 m` arm extensions with `WRIST_SNIPE` turned a `0–20` deficit against our extender sparring bot into a **5–4 Pool R3 upset of AlphaBot**, vaulting `DeltaBot` from Seed #4 (`1–1, Ind -2`) to **Seed #2 (`2–1`)**.
2. **Pool R2 Win over BetaBot (`5–4`)**:
   - Clean recovery-punishing lunges (`2` single touches) plus timely Flèche/stop-hit trades in the lead secured the 5–4 win.
3. **Zero-Latency, Deterministic Execution**:
   - `~0.003 ms/tick` average `act()` runtime, zero NaNs, zero `Planting`-retraction errors after adding `_ticks_since_advance`, and undefeated against `IdleBot`, `FlickBot`, and (post-v7) `AggressiveLungerBot`.

---

## 3. What Did Not Work
1. **The 14–15 Semifinal Loss to AlphaBot (`dbl=10`, `2305 ticks`)**:
   - Replay telemetry of `DE_SF2` shows the exact root cause: `DeltaBot` spent **`2305 / 2305` ticks (100%) in `Quarte (4)`**, fired only **`3` lunges** and **`0` Flèches**, and retreated only **`19` ticks** (vs. AlphaBot's `1180 Quarte / 1123 Sixte`, `58` retreats, and `2` Flèches).
   - Because `WRIST_SNIPE` triggered on nearly every exchange at `2.12–2.46 m`, both bots locked into a symmetric Quarte forearm-sniping duel that produced **10 double touches**. Our planned `Sixte`/`Octave` off-line attacks and low-line Flèches (which sit in Priority 5 at `dist <= 2.08 m` or `>= 2.34 m`) were preempted by `WRIST_SNIPE` before ever firing.
   - Over a 5-touch pool bout, `WRIST_SNIPE` edged AlphaBot `5–4`; over a 15-touch DE bout, AlphaBot's line variety (`Quarte`/`Sixte`), higher retreat mobility (`58` vs `19`), and occasional Flèche tipped the 9 single touches `5–4` in AlphaBot's favor.
2. **Double-Touch Volume Across the Tournament**:
   - Across our 4 tournament bouts, we had `2 + 3 + 3 + 10 = 18` double touches. While doubles help when leading, trading `10` doubles in a 15-touch DE semifinal turned the match into a high-variance coin flip on the remaining single touches, especially when trailing `14–14` / `13–14`.
3. **Lack of Active Blade-Contact / Prise-de-Fer Finishing**:
   - We stripped out our earlier `PARRY_RIPOSTE` / `BEAT_LUNGE` blade sweeps after they whiffed wide in pre-tournament v3, leaving `DeltaBot` reliant on distance and point-in-line geometry rather than physically binding or beating an extended opponent's foible before lunging.

---

## 4. Future Improvements for Future Coaches
1. **Score-Aware Double-Touch Breaker (`trailing` / `tied late`)**:
   - Never stay in a symmetric `WRIST_SNIPE` loop when tied or trailing in DE! Track consecutive double touches (`_consec_doubles`); after 2 doubles in a row, explicitly **suppress `WRIST_SNIPE`** and force a symmetry-breaking action: a low-line `Octave`/`Septime` Flèche from `>= 2.35 m`, a true forte-on-foible beat-lunge, or a deep retreat-and-bait.
2. **True 3D Forte-on-Foible Bind (Without Taking Tip Off-Target)**:
   - Instead of sweeping `wrist_yaw` to `-0.54` (which took our own tip off-target in v3), use **guard-line opposition** (`Quarte <-> Sixte` linear arm-drive, which `collision.rs` rewards with `arm_drive` bracing and linear wrist impulse!) while keeping `wrist_yaw` aimed within `±0.15` of the opponent's torso so our tip remains lethal immediately after deflecting their blade.
3. **Target-Zone Differentiation (Forearm vs. Chest vs. Foot)**:
   - Use `obs[30..36]` to distinguish when an opponent's guard is protecting the forearm vs. when their arm is retracted (`opp_arm < 0.50`), and vary line (`Quarte`, `Sixte`, `Octave`) on every phrase so opponents cannot settle into a single counter-angle.
4. **DE-Specific Endurance & Adaptation**:
   - A 15-touch DE bout is 3x longer than a 5-touch pool bout. Build explicit multi-phase adaptation (e.g., evaluate single-touch win rate per tactic every 3 touches and rotate away from any tactic producing `> 50%` doubles when not leading).
