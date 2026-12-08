# v6 Biomechanical Fencer Height System & New In-Fighting Micro-Skill Spec

## 1. Design Principles
- **Separate from 60-pt zero-sum `FencerStats`**: Physical height `height_m` is an independent body attribute (`default = 1.80m` so all prior generations `v3.3`–`v5.2` remain bit-identical).
- **Constant FIE Weapons**: Blade length (`0.90m` Épée/Foil, `0.88m` Sabre), blade mass, and bell guard stay strictly constant regardless of fencer height.
- **Allometric Scaling ($s = H / 1.80\text{ m}$)**: Based on lean-athlete mass scaling ($m \propto s^{2.4}$: `1.66m ≈ 60 kg`, `1.80m ≈ 73 kg`, `1.96m ≈ 90 kg`).

| Attribute | Scaling Formula | Compact (`1.66m`, $s=0.922$) | Tall (`1.96m`, $s=1.089$) | Biomechanical Basis |
| :--- | :---: | :---: | :---: | :--- |
| **Model & Limb Scale** | $s^{1.00}$ | `-7.8%` (`-12 cm` reach) | `+8.9%` (`+14 cm` reach) | Arm + lunge stride scale linearly; blade fixed |
| **Valid Target Hitbox** | $s^{2.00}$ | `-15.0%` smaller | `+18.6%` larger | Torso, mask, limb surface area scales as $s^2$ |
| **Direction-Change / Reversal** | $s^{-1.10}$ | `+9.3%` faster | `-8.9%` slower | Horizontal braking/reversal inertia ($\propto m^{-0.45}$) |
| **First-Step Accel & Recovery** | $s^{-0.85}$ | `+7.1%` quicker | `-7.0%` slower | Power-to-weight advantage + shorter lunge arc |
| **Top Linear Footwork Speed** | $s^{+0.35}$ | `-2.8%` | `+3.0%` faster | Longer stride ($s$) offset by cadence ($s^{-0.65}$) |
| **Balance / CoM Stability** | $s^{-0.90}$ | `+7.5%` stabler | `-7.4%` less stable | Lower center of mass reduces recovery stun / off-balance |
| **Stamina Burn Rate** | $s^{+0.75}$ | `-6.0%` less burn | `+6.6%` more burn | Accelerating heavier mass costs more energy |
| **Stamina Regen Rate** | $s^{-0.45}$ | `+3.7%` faster | `-3.8%` slower | Aerobic / surface-to-volume recovery advantage |
| **Max Blade Torque** | $s^{+0.55}$ | `-4.4%` | `+4.8%` stronger | Larger shoulder/forearm cross-section vs constant blade |
| **Wrist Whip / Snap Agility** | $s^{-0.40}$ | `+3.3%` snappier | `-3.3%` heavier | Lower forearm rotational inertia on small disengages |

---

## 2. Olympian Archetype Heights (`v6`)
| Weapon | Bot | Olympian Counterpart | Real Height | Proposed Sim Height |
| :--- | :--- | :--- | :---: | :---: |
| **Épée** | `HandSniperBot` | Koki Kano | `1.73m` | `1.73m` |
| **Épée** | `PriseDeFerBot` | Yannick Borel | `1.96m` | `1.96m` |
| **Épée** | `FootTouchBot` | Rubén Limardo | `1.74m` | `1.74m` |
| **Épée** | `FlecheFlickerBot` | Romain Cannone | `1.80m` | `1.80m` |
| **Foil** | `PointControlBot` | Alessio Foconi | `1.74m` | `1.74m` |
| **Foil** | `DynamicFlickerBot` | Cheung Ka-long | `1.93m` | `1.93m` |
| **Foil** | `InFighterBot` | Lee Kiefer | `1.63m` | `1.66m` |
| **Foil** | `AbsenceBaiterBot` | Alexander Choupenitch | `1.93m` | `1.93m` |
| **Sabre** | `OffTheLineBot` | Oh Sang-uk | `1.92m` | `1.92m` |
| **Sabre** | `PullShortBot` | Áron Szilágyi | `1.80m` | `1.80m` |
| **Sabre** | `BoxParryBot` | Sandro Bazadze | `1.86m` | `1.86m` |
| **Sabre** | `SkyHookBot` | Eli Dershwitz | `1.83m` | `1.83m` |

---

## 3. Engine, Renderer & RL Integration Notes
- **Observations**: Expose `my_height_norm = (H_me - 1.80) / 0.20` and `opp_height_norm = (H_opp - 1.80) / 0.20` in ego obs / loadout features.
- **Stage 1 (`v6` Micro-Skills, pretrain → adversarial)**: Randomize `p1` and `p2` heights uniformly in `[1.66m, 1.96m]` and vary FIE blade firmness (`flexible`, `medium`, `firm`, `extra_firm`) so aim pitch, flicks, and parries adapt natively to tall vs compact targets and blade flex.
  - **Blade Resting Arc (`rest_arc_cm`) Augmentation**: Add per-bucket `rest_arc_cm` variation (`0.0`, `0.3`, `0.7`, `0.95` cm on Foil/Épée; `0.0` cm on Sabre) in **v6 Stage-1.5 Adversarial Fine-Tuning** (alongside height & firmness) so low-level skills pick up pre-bent blade pitch/whip compensation immediately without restarting Stage-1 pretrain; also include `rest_arc_cm` directly in Stage-1 pretrain for future runs (e.g., 16-segment retrains).
- **New Stage-1 Group A Micro-Skill — `CrashInJamEvade` (Closing-Distance Jam Evasion)**:
  - **Gap identified**: Existing Group A evasion skills (`PullShort`, `EsquiveVoid`) only evade by retreating or ducking; we do not yet train **jamming an attack by stepping forward inside the opponent's point**.
  - **Mechanic**: Against an incoming extended lunge/thrust (`dist 1.9–2.4m`), step *forward* into close pocket (`dist < 1.35m`) with slight torso/guard angle so the opponent's blade passes harmlessly past the shoulder/flank without landing on target and without triggering corps-à-corps, immediately setting up a retracted-arm infighting finish (`InfightingPrimeQuinte` / `InfightingRemise`).
  - **Tactical Variant (`PointInLine` → Collapse)**: Meet an advancing opponent with a fast Point-in-Line / stop-hit threat and immediately collapse forward inside their beat or counter-parry (`PointInLine` / `AttackInPrep` → `CrashInJamEvade` → `InfightingRemise`), jamming any riposte in the pocket.
  - **Synergy**: Gives compact fencers (`InFighterBot` `1.66m`, `HandSniperBot` `1.73m`, `PointControlBot` `1.74m`) an authentic counter-weapon against tall fencers (`1.92–1.96m`).
- **New Stage-1 Micro-Skill — `CounterAttackBindOut` (Reverse Beat-Attack / Counter-Attack into Closing Bind)**:
  - **Mechanic**: When defending without Right-of-Way against a marching/advancing opponent (`dist 1.9–2.5m`), fire an immediate counter-attack / stop-hit and **follow through directly into a closing blade bind / opposition sweep** (reverse order of a beat-attack) to deflect the opponent's incoming blade and keep their light off.
  - **Why it transforms the counter-attack meta**: In Foil and Sabre, a counter-attack without RoW only wins if the attacker's light stays off (single-light); in Épée, binding out immediately after the touch prevents double-touches. Ideal for distance/reach archetypes (`AbsenceBaiterBot`, `DynamicFlickerBot`, `HandSniperBot`, `PriseDeFerBot`).
- **Stage 2 (`v6` Tactical RL, pretrain → `v5.2`-style PFSP League + Style Bonuses)**: Train each archetype at its Olympic height with `±3 cm` jitter using the proven GRU tactical architecture, adding `CrashInJamEvade` (`#38`) and `CounterAttackBindOut` (`#39`) to the tactical palettes (clean A/B against `v5.2`).
- **Stage 2 (`v6.1` Transformer Tactics A/B)**: Reuse the exact same frozen `v6` Stage-1.5 GRU micro-skills and swap only the Stage-2 tactical brain to a 2-layer Pre-LN Causal Transformer (`d=192–256`, `L=64–128`, KV-cached rollout, cross-touch bout memory) for a clean head-to-head comparison against `v6` GRU tactics.
