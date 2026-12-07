# Phase 2 High-Level Tactical RL — Design Notes & Options

## Action Space Option (from `v4.4` vs `v4.2` A/B Analysis)
- **Hybrid Skill Palette (Option 3):** Expose the 4 fast atomic primitives (`Lunge`, `SabreCut`, `CheckStep`, `StaminaRecover`) as first-class discrete options alongside the 35 frozen Phase 1.5 neural micro-skills (`V1Adv*` / `v4.5`).
  - **Why:** In `v4.4` vs `v4.2` A/B tests, Phase 1.5 neural checkpoints beat `v0` checkpoints `14–10 (+8 Ind)` on identical bot code, while replacing instant scripted `SabreCut` recovery/La Belle calls with slower neural cuts cost Sabre `-24 Ind`. Letting the Phase 2 high-level planner choose dynamically between fast atomic finishers and compound neural skills captures the best of both worlds.
  - **Interruptible Skill Execution:** Allow the Phase 2 planner to interrupt an active skill after a short commitment floor (`4–8` ticks) when Right-of-Way flips, blade contact breaks, or distance opens — removing the need for hand-tuned `16–24` tick durations.
