# Coach Gamma — Postmortem (`GammaBot`, `epee_v0` Champion)

**Final Result:** **1st Place — Champion** (`#1` Pool Seed `2–1`, `15–8` Semifinal vs `BetaBot`, `15–9` Championship Final vs `AlphaBot`; **4–1 overall**, `41 TS / 27 TR`, `+14` indicator).

---

## 1. Design Philosophy

`GammaBot` was built as a **physics-first Olympic Épée heuristic** grounded in the exact 3D kinematics, elastic blade dynamics, and axial tip-switch rules of `sim-core`:

1. **Exact 3D Point-On Geometry:** Rather than hardcoding static wrist angles, `GammaBot` computes normalized `(wrist_pitch, wrist_yaw)` directly from ego-frame guard offsets (`Quarte/Sixte/Septime/Octave`) and opponent footwork posture (`0.88 m` target height for lunges, `1.06 m` for recovery, `1.18 m` for en garde), ensuring high axial alignment (`axial_dot`) and genuine forward axial velocity (`v_axial >= 0.60 m/s`) with zero wasted side-swipes.
2. **CoM Balance Preservation:** Wrist commands are rate-limited (`_smooth_wrist`) to stay inside the `swing_instability` deadzone, keeping `com_offset_ratio < 0.55` for 100% lunge reach, 100% parry torque, and zero tip precision jitter.
3. **Adaptive Olympic Tactical Modes:** Rather than relying on a single gimmick, `GammaBot` combines:
   - **Reach-Parity Forearm Sniping** (reconstructing opponent bell-guard 3D position from `obs[30..36]` via `2*n1 - n2` and aiming behind/underneath the `0.068 m` guard into the exposed forearm/elbow),
   - **Deep `Sixte (1)` Opposition Lunging** against non-lunging point-in-line snipers,
   - **Zero-Planting-Delay Footwork** (avoiding instant `Advance -> Retreat` reversals that trigger the `65 ms` `Planting` freeze),
   - **Retreating Stop-Hits, Instant Recovery Punishes (`LungeHold`/`Recovering`), and Anti-Turtle Wall-Pinning**.

---

## 2. What Worked

- **Forearm/Elbow Sniping in `sim-core` (Pre-Tournament Breakthrough):** Discovering that `obs[30..36]` allows exact 3D reconstruction of the opponent's bell guard relative to our own guard transformed `GammaBot`. Targeting `0.16–0.18 m` behind their guard at `2.08–2.36 m` (outside en-garde torso reach) produced clean single lights and swept `ParryRiposteBot` `40–0` and `DeltaBot` `5–2`.
- **Mid-Pool Coaching Break (Eliminating `Planting (3)` & Crushing `BetaBot`):**
  - Replay scouting of `P_R2_B1` revealed that on all 4 of `AlphaBot`'s single-light touches, `GammaBot` was stuck in **`Planting (3)`** (65 ms freeze) with a reach deficit (`arm = 0.53–0.65` vs `0.79–1.00`).
  - Tracking active forward motion (`moving_forward`) to replace `Advance -> Retreat` with `Advance -> Idle -> Retreat` (or zero-delay counter-lunges when attacked mid-advance), plus lowering early-extension detection (`opp_arm > 0.46`) and clamping forearm elevation, immediately turned `GammaBot` into a dominant all-rounder: **5–3** vs `BetaBot` in Pool R3 and **15–8** vs `BetaBot` in the Semifinal.
- **Pre-Final Coaching Break (Flipping `1–5` into `15–9` vs `AlphaBot`):**
  - Scouting `P_R3_B1` and `DE_SF2` revealed `AlphaBot v6.1`'s exact structural profile: **0 lunges across 1,723 active ticks**, pure `Quarte (0)` arm-sniping (`pitch = -0.12..-0.13`, `yaw = +0.04`) at `2.09–2.34 m`, plus occasional `Sixte` Flèches.
  - Trying to out-snipe `AlphaBot` in `Quarte` (our first v9 prototype) merely traded doubles or exposed our forearm. Instead, we built **Mode A (Deep `Sixte` Opposition Lunge)** for non-lunging snipers (`_opp_lunge_count == 0`):
    1. Approach to `2.42 m` with arm protected (`Neutral`) in **`Sixte (1)`** (`z = +0.265`, completely outside `AlphaBot`'s `Quarte` sniping line), denying the `2.30 m` arm snipe.
    2. Launch a full-depth **`Sixte (1)` Opposition Lunge** (`yaw = -0.28`, `pitch = -0.11..-0.12`), sweeping `AlphaBot`'s `Quarte` blade offline with outside opposition while our lunging torso ducks underneath its flat en-garde blade — with zero risk of a counter-lunge because `AlphaBot` does not lunge.
    3. Stop-hit `AlphaBot`'s rare `Sixte` Flèches cleanly in `Quarte (0)`.
  - This single structural adjustment flipped our `1–5` Pool loss into a commanding **15–9 Championship Final victory** (`9–3` in single lights, `6` doubles).

---

## 3. What Did Not Work

- **Early Slow Beats & Retracting on Incoming Lunges (v2/v3):** Attempting a 4-tick preparatory beat before lunging telegraphed attacks and lost timing against `AggressiveLungerBot`; pulling the arm to `Retract` while trying to pull short against lunges conceded free single lights when caught inside `2.20 m`.
- **Unconditional Early `Quarte` Extension (`dist < 2.95 m`, v9):** Extending early in `Quarte` against another `Quarte` sniper (`AlphaBot` / `ExtendedSniper`) turned our own forearm into a free target and degraded performance against lungers (`AggressiveLungerBot` dropped from `4–0` to `0–4`). Keeping the arm protected in `Neutral Sixte` until the `Sixte` opposition lunge was far superior.
- **Static Low-Line `Septime` Lunges Against High-Line Guards (v5):** Dropping to `Septime (2)` without lateral opposition failed to deflect the opponent's blade, leading to high double-touch counts (`38–30` vs `ParryRiposteBot`).

---

## 4. Future Improvements for Future Coaches

1. **Dynamic Archetype Switching Mid-Bout:** `GammaBot` v10 switches out of Mode A permanently once `_opp_lunge_count > 0`. Against a hybrid opponent that mixes occasional lunges with pure `Quarte` sniping, using a **sliding-window lunge rate** (rather than a monotonic counter) would allow seamless switching between Mode A and Mode B within a 15-touch bout.
2. **True Forte-on-Foible Prise de Fer (Envelopment / Bind):** `sim-core` models `arm_drive` bracing and forte-vs-foible leverage (`effective_inv_mass`). A dedicated 2-stage bind (engaging opponent's foible in `Sixte` with lateral arm drive, then transporting to `Octave`/`Quarte` while lunging) could reduce double touches even further against elite counter-attackers.
3. **Priority Minute / Tie-Breaker Specializations:** Adding explicit detection for sudden-death overtime (e.g., tighter single-light discipline when tied late at `14–14` vs accepting safe doubles when leading `14–12`) would sharpen end-game FIE DE performance.
4. **Online Replay-Style Self-Tuning During Sparring:** Building faithful in-memory sparring replicas of scouted replay tendencies (as we did with `AlphaV61Sim` and `LungerSniper` using strictly `.replay.json` telemetry) was the single highest-leverage coaching practice of the tournament.
