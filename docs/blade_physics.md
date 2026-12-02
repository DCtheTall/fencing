# Elastic Blade Physics & Configurable Segment Count

The épée blade in `sim-core` (`crates/sim-core/src/blade.rs`) is a chain of `N` rigid segments joined
by `N` elastic hinges, driven at the root by a PD wrist torque controller. Hinge `j` sits at normalized
position `ξ_j = j / N` along the `0.88 m` blade (`ξ = 0` guard, `ξ = 1` tip).

`N` is configurable from `1` to `32` (default **4**).

| Target | Flag / API |
| :--- | :--- |
| `sim-cli` | `--blade-segments N` on `match`, `tournament`, `ipc-match` (`verify` / `render` read it from the replay) |
| `sim-py` | `ParallelFencingEnv(..., blade_segments=N)`, `FencingGymEnv(..., blade_segments=N)`, `env.blade_segments` |
| Python tournament | `python/bots/tournament.py --blade-segments N` |
| Web | `?segments=N` URL param (alias `?bladeSegments=N`), `VITE_BLADE_SEGMENTS=N` env default, or the **Blade Segments** slider |
| WASM | `WasmMatch.set_blade_segments(n)` / `blade_segments()` |
| Rust | `BladeParams::segments`, `MatchState::with_blade_segments`, `MatchState::set_blade_segments` |

Changing `N` changes the blade state layout, so it restarts the match from tick 0.

> [!IMPORTANT]
> **`N = 4` is the reference blade.** It uses the original hand-calibrated per-hinge tables bit for bit.
> All existing replays verify unchanged, and the `epee_v0` and `epee_v1` coach bots get the exact
> physics they were tuned against. Every other `N` uses the analytic profiles below.

---

## 1. Analytic forte-to-foible profiles

### Stiffness: a tapered triangular section

An épée blade has a triangular (V-channel) section with sides of at most `24 mm` at the forte, and it
narrows toward the point. Treat the section as geometrically similar with linear scale `h(ξ)`. Then:

- bending stiffness `EI ∝ h⁴` (second moment of area),
- mass per unit length `λ ∝ h²`.

The taper narrows slowly through the forte and faster through the foible:

$$
h(\xi) = 1 - a\,\xi^{11/8}, \qquad
\rho(\xi) = \frac{EI(\xi)}{EI(0)} = h(\xi)^4, \qquad
a = \frac{1 - r^{1/4}}{0.75^{11/8}}
$$

- `r` is the user-tunable `foible_stiffness_ratio`. `a` is solved so that `ρ(0.75) = r` exactly for
  any slider value.
- The exponent `11/8` comes from a log-space least-squares fit to the reference 4-segment table. The
  free-fit value is `1.3732`. `11/8 = 1.375` was picked because `ξ^{11/8} = ξ · ξ^{1/4} · ξ^{1/8}`
  needs only `sqrt`, which is IEEE-754 correctly rounded. That keeps results **bit-identical across
  native, WASM and Python**; `powf` makes no such guarantee.

| Hinge `ξ` | 0 | 0.25 | 0.50 | 0.75 |
| :--- | :---: | :---: | :---: | :---: |
| Reference table `ρ` | 1.000 | 0.666 | 0.349 | 0.120 |
| Model `ρ` | 1.000 | 0.683 | 0.341 | 0.120 |

### Inertia: a constant first-mode frequency

The hinge chain is decoupled: each hinge is its own oscillator driven by wrist acceleration. Its
"inertia" is therefore a **modal** inertia. In a continuous blade, every section vibrates at the
same first-mode frequency `ω₁`. The chain reproduces that only when `k_j / I_j = ω₁²` for every hinge:

$$
I(\xi) = I_0 \, \rho_{\text{ref}}(\xi), \qquad I_0 = 0.02815\ \text{kg·m}^2 \;\; (\omega_1 \approx 12.55\ \text{Hz at } k_{\text{forte}} = 175)
$$

A free power-law fit `I ∝ ρ^p` to the reference table gives `p = 0.977 ≈ 1`, which supports this
law. `ρ_ref` uses the reference taper (`r = 0.12`), because the mass distribution is geometry, while
`foible_stiffness_ratio` is a stiffness tunable.

| Hinge `ξ` | 0 | 0.25 | 0.50 | 0.75 |
| :--- | :---: | :---: | :---: | :---: |
| Reference table `I` | 0.0320 | 0.0170 | 0.0085 | 0.0038 |
| Model `I` | 0.0281 | 0.0192 | 0.0096 | 0.0034 |

The ±12 % residual is the small "frequency hump" in the hand-tuned table (11.8 → 13.5 → 11.8 Hz
across the hinges). A physical blade has none.

### Auxiliary tuning tables (least-squares fits)

| Quantity | Reference values | Fitted function |
| :--- | :--- | :--- |
| Whip lag weight | `[0.22, 0.42, 0.68, 0.95]` | `0.20 + 0.98 ξ` |
| Contact compliance | `[0.18, 0.38, 0.68, 1.0]` | `0.146 + 1.104 ξ` |
| Bend capacity (rad per reference segment) | `[0.14, 0.22, 0.30, 0.36]` | `0.144 + 0.296 ξ` |
| Contact flex term (at segment centers) | `[0.5, 1.8, 4.5, 9.5]` | `0.486 + 12.37 ξ^{19/8}` (rises steeply, like cantilever compliance) |
| Capsule radius (at segment centers) | `[0.011, 0.0085, 0.0065, 0.0045]` m | `0.01193 − 0.0086 ξ` m |

---

## 2. Scaling with `N`

Each hinge stands for a blade length of `Δℓ = L / N`. The scaling factors below keep the **global**
blade response independent of `N`, while extra segments add **curvature resolution**:

| Per-hinge quantity | Scaling | Preserves |
| :--- | :--- | :--- |
| Stiffness `k_j = k_forte · ρ(ξ_j) · N/4` | `∝ EI/Δℓ` | Static tip deflection: each of the `N` hinges bends `4/N` as much |
| Dynamic inertia `J_j = I(ξ_j) · N/4` | modal share `4/N` | Natural frequency `√(k/J)` and damping ratio `c / 2√(kJ)` |
| Whip torque `−α · I(ξ_j) · W(ξ_j)` | unchanged | Total whip: each hinge gets `4/N` of the angular acceleration |
| Bend limit `(0.144 + 0.296 ξ) · 4/N` | `∝ Δℓ` | Total bend capacity (~58°) |
| Hinge rate clamp `36 · 4/N` rad/s | `∝ Δℓ` | Peak tip angular rate |
| Contact impulse `Δω_j = lever_j · J · C(ξ_j) / J_j` | per hinge | Total contact deflection and forte-vs-foible leverage |
| Tip-button region | `1 − 0.0308 m / Δℓ` of the last segment | Physical `~3.1 cm` button length |
| Observation tensor | blade sampled at `ξ = ¼, ½, ¾, 1` | `OBS_DIM = 48` for every `N` |

Because the stiffness and inertia profiles are interpolated in their ratio, every hinge keeps the
reference first-mode frequency. That makes the explicit `480 Hz` integration stable for every `N`
without extra sub-stepping.

---

## 3. Convergence (measured)

Measured by `blade::tests::global_response_converges_with_segment_count`. Run it with:

```bash
cargo test -p sim-core global_response -- --nocapture
```

| N | Flick whip peak (rad) | Foible contact @ ξ=0.85 peak (rad) | Tip lateral displacement (m) | Settling freq (Hz)* | Mid-blade contact @ ξ=0.40 (rad) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | 0.133 | 0.085 | 0.043 | 14.5 | 0.0059 |
| 3 | 0.158 | 0.102 | 0.044 | 14.5 | 0.0081 |
| **4 (ref)** | **0.170** | **0.102** | **0.043** | **13.5** | **0.0079** |
| 6 | 0.182 | 0.092 | 0.041 | 14.5 | 0.0073 |
| 8 | 0.188 | 0.093 | 0.041 | 14.5 | 0.0068 |
| **10** | **0.192** | **0.095** | **0.041** | **14.5** | **0.0065** |
| 16 | 0.197 | 0.094 | 0.040 | 14.5 | 0.0065 |
| 32 | 0.202 | 0.093 | 0.040 | 14.5 | 0.0063 |

\*Counted from zero crossings over 1 s, so the resolution is ±0.5 Hz.

What the table shows:

- **Flick whip converges toward ~0.20 rad.** With 4 segments the inertial whip is under-resolved by
  about 15 % against the continuum limit. A 10-segment blade whips about 13 % harder than the
  reference, and its tip traces a smooth curve instead of 4 kinks.
- **Contact deflection and frequency stay within a few percent.** The blade is not "softer" or
  "stiffer" with more segments.
- **The tip axis is more local.** With more segments the last segment is shorter, so the axial
  tip-switch test uses a direction closer to the true tangent at the point. Strongly bent flicks
  therefore register as point-on more faithfully.
- **Contact locations are finer.** Blade-on-blade and blade-on-body capsules follow the bent shape,
  so beats, binds and body deflections happen where the curved blade actually is.
- Native bot tournaments (`sim-cli tournament --blade-segments N`) give near-identical standings for
  `N = 1..32`.

---

## 4. Determinism & replays

- 4-segment hashes are unchanged. `BladeParams::hash_into` writes `segments` only when it is not `4`,
  and the blade state hash covers only active hinges and nodes.
- Replays (`FNC1`) gain an optional `"bladeSegments": N` key. It is omitted for 4-segment bouts, so
  old files load as 4-segment replays and new 4-segment files are byte-compatible.
- Bit-exact cross-target parity for `N = 4, 10, 32` is checked by the `sim-py → sim-cli verify` and
  WASM `export_replay_json → sim-cli verify` round trips.

## 5. Calibration note: FIE flex test

The FIE blade-flex rule (m.16.5): clamp the blade `70 cm` from the tip, hang `200 g` at `3 cm` from
the tip, and the tip must deflect `4.5–7.0 cm`. A quasi-static estimate on the reference 4-hinge blade
(downward stiffness) gives about **2 cm**, so the simulated blade is roughly 2–3× stiffer than a
regulation épée. That value is a gameplay calibration and was deliberately left unchanged. A future
recalibration could lower `forte_stiffness` (or `I₀` to keep `ω₁`) so that a high-`N` blade passes the
FIE test, with bots retrained afterwards.
