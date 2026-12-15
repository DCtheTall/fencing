# Fencing Sim v2 — Fencer Model, Texturing & Specular Pipeline Technical Specification

> **Scope:** Technical specification for the **4 v2 Base Fencer Models** (Adult Female & Adult Male, in both **Realistic 3D PBR** and **Cel-Shaded Anime** styles with matching athletic physiques), their **shared-UV multi-skin + separate specular map** pipeline, and the **reference-locked Nano Banana → Tripo AI → Blender** generation protocol for repeatable lamé colors and mask flag decorations.

---

## 1. Base Character Roster (4 Master Models)

All 4 models share **identical `sim-core` standing proportions (`1.80 m` nominal)** and lean, athletic Olympic-fencer physiques so hitboxes, reach, animations, and weapon grips match 1:1 across genders and art styles:

| Model ID | Style | Body Type | Base Kit (Master UV Anchor) | Target Polycount |
|---|---|---|---|---|
| `fencer_female_3d_v2` | Realistic 3D PBR | Adult Female (lean athletic) | Pure White FIE 800N Épée | 18k–24k tris |
| `fencer_male_3d_v2` | Realistic 3D PBR | Adult Male (lean athletic) | Pure White FIE 800N Épée | 18k–24k tris |
| `fencer_female_cel_v2` | Cel-Shaded Anime | Adult Female (realistic anime athletic) | Pure White FIE 800N Épée | 16k–22k tris |
| `fencer_male_cel_v2` | Cel-Shaded Anime | Adult Male (realistic anime athletic) | Pure White FIE 800N Épée | 16k–22k tris |

### Physique Parity Rules (3D ↔ Cel)
- **No chibi or exaggerated anime proportions:** Cel models use the exact same head-to-body ratio (~`7.5` heads), leg length (`0.95 m` hip height), and shoulder/pelvis widths as the Realistic 3D models.
- **Silhouette differentiation (Male vs. Female):**
  - Male: slightly broader upper torso/deltoid cap, straighter waist-to-hip taper, slightly larger glove/shoe volume.
  - Female: subtly narrower ribcage, athletic waist-to-hip curve, slightly sleeker glove/shoe volume.
  - Both share the **exact same joint heights and limb segment lengths** so `bodyScale = dist(frontHip, frontKnee) / 0.44` stays `1.000x` at `1.80 m`.

---

## 2. Exact `sim-core` Skeleton & Geometry Contract

- **Coordinate Space:** Right-handed glTF 2.0, **Y-up**, meters:
  - Face / Chest Forward: `+Z`
  - Vertical Up: `+Y` (shoe soles resting flat at **`y = 0.000 m`**)
  - Right (Sword) Arm: **`-X`** | Left (Off) Arm: **`+X`**
- **Nominal `1.80 m` Calibration Anchors:**
  - Total standing height: `1.80 m` (`±0.01 m`)
  - Ankle height: `0.07 m` | Shin (`Knee → Ankle`): `0.44 m` | Thigh (`Hip → Knee`): `0.44 m` | Hip height: `0.95 m`
  - Torso (`Pelvis → Chest`): `0.50 m` | Shoulder height: `1.45 m` | Neck: `0.09 m` | Mask height: `0.24 m`
  - Pelvis half-width: `0.11 m` | Shoulder half-width: `0.20 m`
  - Upper arm: `0.31 m` | Forearm: `0.29 m` | Foot length: `0.23 m`
- **Strict T-Pose Bind Posture:**
  - Arms strictly horizontal at **90°** (not A-pose), palms facing straight down (`-Y`), **empty hands** (no weapon).
  - **5 cleanly separated, straight, slightly relaxed fingers** on both hands (right hand in padded white leather fencing glove with gauntlet cuff; left hand bare skin). Zero fused fists, zero hollow cavities.
  - Straight vertical legs, feet parallel `0.22 m` apart, soles flat on `y = 0.000 m`.
  - Full FIE dark steel wire-mesh mask facing straight forward (`+Z`) — **100% opaque dark charcoal/gunmetal wire-mesh texture with ZERO visible face, eyes, nose, or skin showing through the mesh** (faces baked into a flat mesh texture distort under 3D rotation).
- **Topology & Rigging Quality Gates (Fixing all v1 Issues at Source):**
  - **Single mesh, single primitive** (`meshes[0].primitives[0]`), `≤ 96` joints (standard 65-joint `mixamorig:*` hierarchy + optional native arm/forearm twist bones), **max 4 bone influences per vertex**, normalized weights.
  - **Watertight transitions:** Continuous or deep-overlapping (`≥ 3 cm` inner sleeve) geometry at right glove cuff, left sleeve cuff, neck/mask bib, and ankle/sock boundaries.
  - **Clean deformation loops:** Concentric edge loops around deltoids, elbows, wrists, hips/groin, knees, and all 15 finger knuckles per hand (`Thumb1–3`, `Index1–3`, `Middle1–3`, `Ring1–3`, `Pinky1–3`).
  - **Strict pelvis/thigh weight isolation:** Zero `RightUpLeg`/`LeftUpLeg` weight above hip joint height (`y > 0.95 m`) or across the pelvic floor/crotch centerline (`|x| < 0.07 m`), verified in the `?rigging` **Ducking Lunge** stress test.
  - **Cel-Shading Normal Integrity:** Continuous smooth normals across cloth folds; UV seams placed strictly along real garment tailoring seams (side torso, underarm, inseam, back of calf).
  - **Left-Handed Mirror Compatibility:** Base uniform remains logo/text-free so Z-reflection (`mirrorPoseZ`) mirrors the right-hand glove and left-side offset jacket placket cleanly into FIE-legal left-handed kit.

---

## 3. Shared-UV Multi-Texture & Separate Specular Map Architecture

Every base character model uses **one locked UV layout (`2048×2048`)** shared across all weapons and cosmetic skins, paired with a **separate linear Specular / Material Map**:

### 3.1 Texture Channels

| Texture | Format | Color Space | Resolution | Purpose |
|---|---|---|---|---|
| `*_albedo.jpg` | RGB JPEG (q92) | `rgba8unorm-srgb` | `2048×2048` | Pure diffuse/albedo color (shadowless in 3D; clean flat/gradient tone in Cel) |
| `*_spec.png` | RGBA PNG | `rgba8unorm` (Linear) | `2048×2048` | Separate optical material map driving specular, roughness, metallic, and AO |

### 3.2 Separate Specular Map Channel Packing (`*_spec.png`)
To support both **Realistic 3D PBR (`skinnedMesh.wgsl`)** and **Cel-Shaded Anime (`skinnedCel.wgsl`)** with one texture binding:
- **R — Specular Intensity (`0.0 – 1.0`):** Direct specular highlight strength (used by both 3D Blinn-Phong/GGX and Cel 1-tone crisp specular band).
- **G — Roughness (`0.0 – 1.0`):** Surface micro-roughness (`0.0` mirror → `1.0` chalk matte); maps to shininess exponent in 3D and specular band width in Cel.
- **B — Metallic / Lamé Mask (`0.0 – 1.0`):** `0.0` dielectric fabric/skin/leather → `1.0` conductive metallic lamé & steel mask mesh (tints specular toward albedo color and boosts Fresnel sheen).
- **A — Ambient Occlusion (`0.0 – 1.0`):** Subtle baked crevice occlusion in collar, armpit, groin, and knee folds.

### 3.3 Material Calibration Table (Values in `*_spec.png`)

| Surface Zone | R (Specular) | G (Roughness) | B (Metallic) | Visual Target |
|---|---:|---:|---:|---|
| 800N White Jacket & Breeches | `0.14` | `0.84` | `0.00` | Crisp matte woven ballistic nylon/cotton |
| Ribbed Fencing Socks | `0.08` | `0.92` | `0.00` | Soft knit fabric |
| Padded Leather Right Glove | `0.32` | `0.52` | `0.00` | Smooth semi-matte white leather |
| Bare Left Hand Skin | `0.22` | `0.58` | `0.00` | Natural soft skin sheen |
| Fencing Shoes (White Base) | `0.28` | `0.55` | `0.00` | Synthetic leather/mesh (shader `shoeTint` ready) |
| Conductive Lamé (Silver / Colored) | `0.85` | `0.32` | `0.82` | Woven metallic thread shimmer (Foil vest / Sabre jacket) |
| FIE Wire-Mesh Mask | `0.68` | `0.36` | `0.78` | Dark satin stainless steel mesh (supports painted flag overlays) |
| Mask Bib (White vs. Conductive) | `0.14` / `0.80` | `0.84` / `0.34` | `0.00` / `0.78` | Matte white (Épée) vs. conductive lamé (Foil/Sabre) |

### 3.4 Style-Specific Rendering Rules
- **Realistic 3D (`fencer_*_3d_v2`):**
  - Subtle high-frequency fabric weave, stitched seams, leather grain on right glove, fine diamond steel mesh detail on mask, realistic athletic cloth folds.
  - Albedo must remain **shadowless** (no baked directional sunlight or dark ambient smudges) so real-time WebGPU key/rim/shadow-map/touch-bounce lights drive all shading.
- **Cel-Shaded Anime (`fencer_*_cel_v2`):**
  - **Smooth-shaded 3D anime form (NO baked 2D black ink outlines!)**: Clean, high-craft stylized 3D anime geometry and smooth albedo shading with simplified athletic cloth folds and zero noisy photographic grain. Real-time 2-tone cel bands and 1px/3px outlines are applied in WebGPU postprocess (`skinnedCel.wgsl` + `celOutline.wgsl`), so the source turnaround and albedo texture must be completely free of drawn ink lines.
  - Clean albedo values (crisp off-white `#F2F4F8` for 800N kit, opaque dark slate-steel `#2A3346` wire-mesh mask, metallic silver `#C4CBD6` for lamé) with subtle modeled tailoring seams.
  - Specular map `R` & `B` channels selectively enable crisp 1-tone anime specular flares on the metallic mask, lamé vest/jacket, and leather glove while keeping matte cloth clean.

---

## 4. Repeatable Nano Banana → Tripo AI Consistency Protocol

To generate **consistent images of the exact same 4 models over and over** (for Foil/Sabre lamés, custom colored lamés like gold/cobalt/crimson/black, and national mask flag decorations), use a **2-Stage Reference-Locked Pipeline**:

### Stage 1 — Lock the 4 Master Anchor Turnarounds (Base White 800N Épée)
1. Generate the **Master Front View** (`1024×1024`, PNG) for each of the 4 models using the locked prompt template below.
2. Visually approve the physique, proportions, T-pose, fingers, and art style.
3. Generate **Left, Back, and Right** orthographic views (`1024×1024`) by passing the approved **Master Front View as a strict image reference** to Nano Banana (`"Exact same character, exact same proportions, exact same T-pose height and horizontal arm level, exact same neutral #808080 grey background and flat shadowless lighting, rotated exactly 90°/180°/270°"`).
4. Reconstruct each base 3D mesh **once** via Tripo AI `multiview_to_model` (`["front", "left", "back", "right"]`, quad topology, `face_limit: 20000`), then clean/rig/UV-lock in Blender as `fencer_<gender>_<style>_v2.glb`.

### Stage 2 — Repeatable Skin Variants (Lamé Colors, Mask Flags, National Trim)
- **Never regenerate the 3D mesh for skins!** Keep the locked v2 base mesh and UV layout.
- To create any new skin (e.g., **Foil Silver Lamé**, **Sabre Gold Lamé**, **Blue Metallic Lamé**, **USA / France / Italy / Japan / Korea Mask Flag**):
  1. Pass the character's locked **Master 4-View Base PNGs** into Nano Banana with an **Edit / Restyle Prompt** that locks the silhouette, pose, lighting, and camera 100%, modifying **ONLY** the specified kit region:
     - *Foil Lamé:* Sleeveless metallic lamé vest over torso front/back + metallic lower mask bib; sleeves and breeches stay pure white.
     - *Sabre Lamé:* Long-sleeved metallic lamé jacket down to waist cutline + full metallic mask + right-hand metallic manchette cuff; breeches stay pure white.
     - *Custom Colored Lamé:* Same cutlines as Foil or Sabre, tinted to target anodized metallic color (e.g., royal blue, crimson, gold, obsidian).
     - *Mask Flag Decoration:* Paint the target national flag graphic crisply onto the FIE wire-mesh mask shell while keeping the metallic mesh grid texture visible underneath.
  2. Feed the consistent 4-view variant PNGs into Tripo AI texture generation (or Blender camera projection / bake onto the locked base mesh UVs) to produce:
     - `skins/<skin_id>_albedo.jpg`
     - `skins/<skin_id>_spec.png` (combining the base material map with the skin's lamé/mask metallic mask).

### Locked Nano Banana Prompt Rules (Non-Negotiable Invariants)
Every Nano Banana prompt for v2 MUST preserve these exact invariants:
- **Framing:** Full-body orthographic view centered in a `1:1` (`1024×1024`) frame with ~8% empty margin above head and below shoes. Single character only. No text, no labels, no split panels, no floor shadows.
- **Background:** Solid uniform neutral mid-grey (`#808080`).
- **Lighting:** Flat, even, diffuse 5000K studio albedo lighting with zero harsh directional shadows or dramatic rim lights.
- **Pose:** Strict anatomical T-pose — arms straight out horizontally at exact 90°, palms facing down, 5 cleanly separated straight fingers on each hand, completely empty hands (no weapon), legs straight, feet shoulder-width (`0.22 m`) apart pointing forward, soles level on a flat horizontal ground line.
- **Base Kit:** Pure white FIE 800N fencing jacket (high collar, clean offset placket on left side, no logos), white knee-length breeches, knee-high white ribbed socks, **matching sleek unbranded white fencing shoes loosely inspired by Nike Air Zoom Ballestras** (low-profile aerodynamic synthetic upper, sculpted rounded heel cup, subtle light-grey inner-foot drag reinforcement, zero brand logos/swooshes), padded white leather fencing glove with gauntlet cuff on the **RIGHT hand only**, bare **LEFT hand**, full **100% opaque** dark steel wire-mesh FIE fencing mask with white padded bib facing straight forward.
- **Locked Mask Palette (Consistent Across Male & Female Pairs):**
  - **Realistic 3D pair (`female_3d` & `male_3d`):** Identical 100% opaque medium-dark satin gunmetal stainless-steel diamond wire-mesh (`#2E3238` base tone, fine uniform metallic grid, black rubberized edge trim, zero visible face).
  - **Smooth 3D Anime pair (`female_cel` & `male_cel`):** Identical 100% opaque clean dark slate-steel fine wire-mesh (`#3A404A` base tone, smooth uniform stylized grid, charcoal rubberized trim, zero visible face).
