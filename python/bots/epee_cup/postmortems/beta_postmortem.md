# Coach Beta Postmortem — `epee_v0` (4-Fencer FIE Épée Cup)

**Final Result:** **3rd-T** (`1–2` Pool, #4 seed; lost DE Semifinal `8–15` to Champion `GammaBot`)  
**Bout Log:**
- `P_R1_B1`: **BetaBot 5–3 AlphaBot** (`dbl=1`)
- `P_R2_B2`: **BetaBot 4–5 DeltaBot** (`dbl=3`)
- `P_R3_B2`: **BetaBot 3–5 GammaBot** (`dbl=2`)
- `DE_SF1`: **BetaBot 8–15 GammaBot** (`dbl=5`, `1954 ticks`)

---

## 1. Design Philosophy

`BetaBot` was engineered as a pure heuristic Olympic Épée **"Forearm Sniper & Pull-Short Counter-Time"** specialist:
- **Exact 3D Geometric Aiming:** Reconstructed the opponent's wrist/guard from `obs[30..36]` and aimed `0.16 m` behind their `0.068 m` bell guard onto the forearm capsule, while compensating for guard-line offsets (`Quarte/Sixte/Septime/Octave`) and low-line pitch bias (`+0.04 / -0.14 rad`). Wrist deltas were rate-limited (`max_delta <= 0.28`) to stay inside the `4.5 rad/s` CoM swing-instability deadzone (zero precision jitter, 100% lunge/parry power).
- **Pull-Short Counter-Time Defense:** On opponent `LungeDrive` or `Fleche`, retreated smoothly with an extended opposition point aimed at the protruding forearm to land `>40 ms` ahead of lockout or pull the attack short, then cancelled retreat directly into a punish `Lunge`/`Flèche` on `LungeHold`/`Recovering`.
- **Anti-Double & Shallow Half-Lunge Discipline:** Refused to deep-lunge or flèche into extended/closing opponents; used 6-tick shallow half-lunges (`0.55x` recovery time) for stationary forearm snipes and commanded `FW_RECOVER` on tick 1 of `LungeHold`.

---

## 2. What Worked

- **Strong Matchup vs. Extended-Arm Measure Fencers (`AlphaBot 5–3`, `dbl=1`):** Against `AlphaBot` (who never lunged and played extended-arm measure control), our forearm-snipe geometry, line-switching, and disciplined recovery won cleanly in Pool R1.
- **Starter-Bot Dominance & Clean Physics Execution:** `BetaBot` ran at `0.0033 ms/tick`, passed strict determinism checks, stayed below CoM instability thresholds, and went `21–3` in pre-tournament pool benchmarks (`6–0` vs `IdleBot`, `ParryRiposteBot`, and `FlickBot`).
- **Mid-Pool Recovery Bugfix:** Inspecting `P_R2_B2` (`4–5` vs `DeltaBot`) revealed a close-range `"arm"` aim bug during `ST_RECOVERING` that spiked wrist pitch to `+0.54` (aiming over DeltaBot's recovery flèches). Locking recovery aim to `"chest"` and aborting lunges early when opponents retreated fixed that vulnerability cleanly.

---

## 3. What Did Not Work

- **Over-Reliance on `ARM_NEUTRAL` (90.5% of ticks in `DE_SF1`) vs. `GammaBot`:**
  - In Pool R1–R2, `GammaBot` had marched forward almost exclusively with `ARM_NEUTRAL` and minimal lunging (`Lng: 1` vs Delta, `Lng: 16` vs Alpha). Our Mid-Pool adjustment added an "Anti-Marching Stop-Hit Wall" only inside `1.70–2.12 m` when `opp_arm < 0.50`.
  - However, during the Mid-Pool break, `GammaBot` upgraded to launch explosive **Lunges (`56` ticks in R3, `117` ticks in SF1) and Flèches (`11` and `9` ticks)** from `2.15–2.35 m` — *just outside* our `2.12 m` wall! Because `BetaBot` spent `1769/1954` ticks (`90.5%`) in `ARM_NEUTRAL` and only `47` ticks lunging (`0` flèches in SF1), `BetaBot` was repeatedly caught with a bent arm when `GammaBot` exploded forward.
- **Too Passive When Trailing in 15-Touch DE:**
  - In `DE_SF1`, `BetaBot` attempted only `47` ticks of `Lunge` and `0` ticks of `Flèche` across `1954` ticks, conceding initiative and letting `GammaBot` control rhythm and launch attacks on its own terms (`5` doubles, `10` clean GammaBot touches vs. `3` clean BetaBot touches).
- **No Active Blade-Taking (Prise de Fer / Beat) in `Quarte`:**
  - Both `GammaBot` (`100% Quarte`) and `DeltaBot` (`99% Quarte`) lived exclusively in `Quarte (0)`. Because `BetaBot` avoided blade engagement and tried to disengage around `Quarte` from `Sixte`/`Octave` without first beating or binding the opponent's `Quarte` blade, `GammaBot` and `DeltaBot` had a clean straight corridor straight down the center line for lunges and flèches.

---

## 4. Future Improvements for Future Coaches

1. **Threaten the Line Earlier (Extension at `2.25–2.45 m`, Not `2.12 m`):** Against opponents who snap explosive lunges/flèches from `ARM_NEUTRAL` at `2.20–2.40 m`, staying in `ARM_NEUTRAL` is a trap — the `~0.10 s` arm-extension ramp loses the 40 ms lockout race. Hold a live, threatening point in `Quarte` at `~2.30 m` (or oscillate `Neutral <-> Extend` to break timing) rather than waiting passively until `2.12 m`.
2. **Weaponize True Forte-on-Foible Blade Beats (`Prise de Fer`):** Against `100% Quarte` opponents, actively step into blade-contact distance (`~2.05–2.25 m`) and sweep `guard_line` across their foible using `arm_drive` linear impulse to knock their tip off-line *before* firing a lunge or flèche — turning 50/50 doubles into clean single lights.
3. **Never Over-Fit Mid-Pool Adjustments to Pre-Break Tape:** Assume every opponent is ALSO patching their weaknesses during the coaching break. Design counters against the *archetype* (e.g., Neutral-arm pressure + sudden lunge/flèche burst), not just the narrow distance/extension signature observed in Rounds 1–2.
4. **Proactive Initiative in 15-Touch DE:** In 15-touch bouts (and whenever trailing), passive counter-time alone is too easy to read. Mix in genuine broken-tempo offensive bursts (beat-lunge, compound feint-disengage, and close-range flèche on hesitation) so the opponent cannot comfortably march into their ideal launch window.
