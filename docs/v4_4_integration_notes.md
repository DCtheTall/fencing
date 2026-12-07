# `v4.4` Integration Notes (Post-Phase 1.5 Adversarial Co-Training)

**Core goal for `v4.4`:** Move all 12 bots beyond token/low-probability neural triggers and have **every archetype lean into its Phase 1.5 neural specialty skills** (replacing legacy scripted `Flick`, `ParryRiposte`, `Lunge`, `Fleche`, `BeatAttack`, `BindTransport`, and `SabreCut` fallbacks wherever the neural skill matches the bot's identity), then measure the exact head-to-head delta vs `v4.3`, `v4.2`, and `v3.3`.

---

## Per-Bot Specialty Neural Skill Targets

### Épée (4 Bots)
1. **`HandSniperBot` (Wrist & Counter-Time Sniper)**
   - **Primary specialties:** `V1EpeeHandPick` (`#21`), `V1LimbStopHit` (`#10`), `V1OppositionCounterShield` (`#30`), `V1AttackInPrep` (`#34`)
   - **Integration target:** Replace scripted `HandPick` / static arm-extend counter-hits with `V1EpeeHandPick` and `V1OppositionCounterShield` across neutral & defensive branches.
2. **`PriseDeFerBot` (Heavy Blade-Taking & Transport)**
   - **Primary specialties:** `V1PriseDeFer` (`#17`), `V1OppositionBind` (`#8`), `V1CouleGlide` (`#36`), `V1BladeBeat` (`#4`), `V1YieldingParry` (`#26`)
   - **Integration target:** Replace scripted `BindTransport` and `BeatAttack` calls with `V1PriseDeFer`, `V1OppositionBind`, and `V1CouleGlide` whenever `blade_gap_m < 0.34`.
3. **`FootTouchBot` (Low-Line & Foot Dive Specialist)**
   - **Primary specialties:** `V1LimbStopHit` (`#10`), `V1LowInvitationParry` (`#28`), `V1LowLineSweepParry` (`#31`), `V1UnderGuardFlick` (`#22`)
   - **Integration target:** Use `V1LowInvitationParry` as the primary trap into `V1LimbStopHit` / `V1UnderGuardFlick` low-line finishes.
4. **`FlecheFlickerBot` (Explosive Flèche, Duck-Void & Flick)**
   - **Primary specialties:** `V1FlecheBurst` (`#14`), `V1AngledFlick` (`#7`), `V1EsquiveVoid` (`#15`), `V1PullShort` (`#5`), `V1InfightingPrimeQuinte` (`#29`)
   - **Integration target:** Replace scripted `Fleche` and `Flick` branches with `V1FlecheBurst` and `V1AngledFlick` (which already showed `25%` conv / `0` hits conceded in `v4.3` but only triggered 4 times in 4 bouts).

### Foil (4 Bots)
5. **`PointControlBot` (Classical Italian Technician)**
   - **Primary specialties:** `V1PrecisionThrust` (`#6`), `V1ActiveParry` (`#2`), `V1CircularParry` (`#16`), `V1BladeBeat` (`#4`), `V1PointInLine` (`#9`), `V1DerobementEvade` (`#20`)
   - **Integration target:** Lean into Phase 1.5 `V1ActiveParry`/`V1CircularParry` + `V1PrecisionThrust` and `V1DerobementEvade` over scripted `ParryRiposte`/`BeatAttack`.
6. **`DynamicFlickerBot` (Modern Whip-Flick & Compound Attacker)**
   - **Primary specialties:** `V1AngledFlick` (`#7`), `V1UnderGuardFlick` (`#22`), `V1CoupeCutOver` (`#18`), `V1FalseBeatBait` (`#35`), `V1FeintDisengage` (`#1`)
   - **Integration target:** Replace scripted `Flick` (which fired `193` times at `3.1%` conv in `v4.3` vs `V1AngledFlick`'s `20.0%` and `V1UnderGuardFlick`'s `33.3%`!) across recovery-punish, La Belle, fatigue-punish, and RoW compound windows.
7. **`InFighterBot` (Close-Pocket Remise & High-Guard Parries)**
   - **Primary specialties:** `V1InfightingRemise` (`#19`), `V1InfightingPrimeQuinte` (`#29`), `V1ExtendedCounterParry` (`#32`), `V1YieldingParry` (`#26`)
   - **Integration target:** Use `V1InfightingPrimeQuinte` inside `< 1.60 m` (replacing scripted `ParryRiposte` in the pocket) and `V1InfightingRemise` as the primary close-quarters finisher.
8. **`AbsenceBaiterBot` (Absence-of-Blade & Counter-Time Baiter)**
   - **Primary specialties:** `V1AbsenceOfBladeEntry` (`#33`), `V1FalseBeatBait` (`#35`), `V1PullShort` (`#5`), `V1LowInvitationParry` (`#28`), `V1AngledFlick` (`#7`), `V1AttackInPrep` (`#34`)
   - **Integration target:** Make `V1AbsenceOfBladeEntry` + `V1FalseBeatBait` + `V1LowInvitationParry` the core neutral/bait loop, and wire `V1AngledFlick` / `V1UnderGuardFlick` so they actually trigger (0 triggers in `v4.3` 4-bout telemetry).

### Sabre (4 Bots)
9. **`OffTheLineBot` (Explosive Box Launch & March)**
   - **Primary specialties:** `V1BoxLaunch` (`#11`), `V1SabreShieldedMarch` (`#27`), `V1EdgeCutArc` (`#12`), `V1AttackInPrep` (`#34`)
   - **Integration target:** Chain `V1BoxLaunch` → `V1SabreShieldedMarch` → `V1EdgeCutArc` / `V1SabreCenterlineThrust` cleanly with zero dead-tick gaps.
10. **`PullShortBot` (Distance-Trap & Counter-Cut)**
    - **Primary specialties:** `V1PullShort` (`#5`), `V1SkyhookCounter` (`#25`), `V1SabreCenterlineThrust` (`#37`), `V1ExtendedCounterParry` (`#32`)
    - **Integration target:** Lean into Phase 1.5 `V1PullShort` (patched evasion gate) and `V1SabreCenterlineThrust` against high-guard marchers.
11. **`BoxParryBot` (High Quinte / Box Parry-Riposte)**
    - **Primary specialties:** `V1ActiveParry` (`#2`), `V1ExtendedCounterParry` (`#32`), `V1LowLineSweepParry` (`#31`), `V1BladeBeat` (`#4`), `V1SabreWhipOver` (`#23`)
    - **Integration target:** Let Phase 1.5 parries (`#2`, `#31`, `#32`) carry the primary defense against live `V1SabreWhipOver` and `V1EdgeCutArc` attacks.
12. **`SkyHookBot` (Whip-Over & Arm Counter-Cut)**
    - **Primary specialties:** `V1SkyhookCounter` (`#25`), `V1SabreWhipOver` (`#23`), `V1EdgeCutArc` (`#12`), `V1FalseBeatBait` (`#35`), `V1SabreCenterlineThrust` (`#37`)
    - **Integration target:** Replace remaining scripted `SabreCut` recovery/fatigue/La Belle calls with `V1SabreWhipOver` / `V1EdgeCutArc` / `V1SkyhookCounter` and benchmark against `v4.3`.

---

## Verification Protocol for `v4.4`
1. Log **per-skill trigger counts, scoring conversion, and hits conceded** for all 12 bots so we verify every specialty neural skill is actually firing meaningfully (not sitting at `0–5` triggers).
2. Run full **5-touch Poules → modest mid-season scouting → 15-touch DE** + **15-touch mirrors vs `v4.3`, `v4.2`, and `v3.3`**.
