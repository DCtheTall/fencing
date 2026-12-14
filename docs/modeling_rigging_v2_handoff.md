# Fencing Sim v2 — 3D Modeling, Texturing & Rigging Specialist Handoff

> **Purpose:** Complete technical handoff for a dedicated **Modeling & Rigging Specialist Agent** building **v2 fencer models**, **multi-texture/skin support on shared meshes**, and a **standalone Blender-integrated Rigging & Pose Studio frontend** for authoring exact weapon grips, hand poses, and footwork deformations.

---

## 1. Goals & Scope for v2

1. **Higher-Fidelity v2 Fencer & Weapon Models:**
   - Replace v1 AI-reconstructed + Mixamo auto-rigged meshes with cleaner, watertight, game-ready topology (female & male base meshes, plus optional stylized/cel variants) calibrated to the exact `sim-core` skeleton.
   - Eliminate all v1 structural workarounds (Mixamo thigh/waist weight bleed, wrist/collar seam splits, crooked AI blades, rigid single-bone finger approximations).
2. **Multi-Texture / Multi-Skin Support per Base Model:**
   - Share **one UV-unwrapped base mesh** across weapon kits (Épée white 800N, Foil sleeveless lamé + conductive bib, Sabre long-sleeved lamé + conductive mask/manchette) **and** additional visual skins (national/club trim, custom mask graphics, shoe colorways, metallic/roughness PBR maps).
3. **Standalone Rigging & Pose Studio Frontend + Blender Workflow:**
   - Build a dedicated browser tool (e.g. `?rigging` or `web/rigging.html`) that uses the **exact same WebGPU `Model3DRenderer`** as the live game so every deformation, grip, and footwork pose is 100% WYSIWYG.
   - Pair it with a lightweight **Blender Python bridge/exporter** so the user can pose hands (Pistol Épée, French Épée, Foil, Sabre, Off-Hand) and test footwork stances in Blender, export pose/grip calibration JSON + `.glb`, and immediately preview & fine-tune them in-browser.

---

## 2. Current Engine & 3D Rendering Architecture

### 2.1 Physics-to-Graphics Skeleton Contract (`sim-core` → WebGPU)
The Rust physics engine (`crates/sim-core/src/fencer.rs`) is the **single source of truth** for world-space joint positions. It emits a flat `Float32Array` of bone capsules (8 floats per bone: `[x0, y0, z0, radius, x1, y1, z1, style]`).

- **World Coordinate System:** Right-handed, **Y-up**, meters:
  - `+X`: P1 → P2 along the piste
  - `+Y`: Vertical up (`y = 0.0` is the piste floor)
  - `+Z`: Lateral right for P1
- **Per-Fencer Bone Stride:** `16 + N` bones per fencer (where `N = bladeSegments`, defaulting to **`16`** in live Bout/Drill modes, **`8`** in v7–v11 replays, and **`4`** in legacy replays):

| Local Index | Start → End Joint | Notes |
|---:|---|---|
| `0` | `pelvis` → `chest` | Torso axis (`torsoUp`) |
| `1` | `chest` → `neck` | Upper chest / collar |
| `2` | `neck` → `headTop` | Mask / head axis |
| `3` | `frontHip` → `frontKnee` | **Rigid thigh** (`0.44 m` at `1.80 m` height — used for `bodyScale`) |
| `4` | `frontKnee` → `frontAnkle` | Front shin (`0.44 m`) |
| `5` | `frontAnkle` → `frontToe` | Front foot (`0.23 m`) |
| `6` | `rearHip` → `rearKnee` | Rear thigh |
| `7` | `rearKnee` → `rearAnkle` | Rear shin |
| `8` | `rearAnkle` → `rearToe` | Rear foot |
| `9` | `offShoulder` → `offElbow` | Non-sword upper arm |
| `10` | `offElbow` → `offHand` | Non-sword forearm |
| `11` | `swordShoulder` → `swordElbow` | Sword upper arm (`0.31 m`) |
| `12` | `swordElbow` → `swordWrist` | Sword forearm (`0.29 m`) |
| `13` | Bell guard disk | Guard anchor |
| `14 .. 14+N-1` | Elastic blade segments `0 .. N-1` | `bladeNodes[0]` = exact guard center; `style % 10 == 2.0` |
| `14+N .. 15+N` | 2 CoM / BoS debug bones | Skipped by 3D renderer; P2 starts where `style >= 9.5` |

- **Reference Standing Dimensions (`1.80 m` nominal / `docs/phase8_asset_spec.json`):**
  - Ankle height: `0.07 m` | Shin: `0.44 m` | Thigh: `0.44 m` | Hip height: `0.95 m`
  - Torso (`pelvis → chest`): `0.50 m` | Shoulder height: `1.45 m` | Neck: `0.09 m` | Mask height: `0.24 m`
  - Pelvis half-width: `0.11 m` | Shoulder half-width: `0.20 m`
  - Upper arm: `0.31 m` | Forearm: `0.29 m` | Foot length: `0.23 m`
  - Blade length: `0.88 m` (guard center at `x = 0.0` → tip at `x = 0.88 m`)

### 2.2 GLB Loader (`web/src/renderer/glbLoader.ts`)
Zero-dependency binary glTF 2.0 parser. **Important current constraints to know (and extend in v2):**
- Reads `gltf.meshes[0].primitives[0]` only (**single mesh, single primitive**). Multi-material submeshes must either be merged into a single UV atlas or `glbLoader.ts` must be extended to support multiple primitives.
- Required vertex attributes: `POSITION`, `NORMAL`, `TEXCOORD_0`, and for skinned meshes `JOINTS_0` (u8/u16), `WEIGHTS_0` (f32/u8/u16), plus `skins[0].joints` and `skins[0].inverseBindMatrices`.
- Extracts rest-pose world joint positions directly by inverting each joint's `inverseBindMatrix` (`extractTranslationFromIBM`).
- Reads a single embedded `baseColorTexture` (`rgba8unorm-srgb`), which can be swapped at runtime via `createDrawSlot(texture)`.
- Hard joint buffer limit: `MAX_JOINTS = 96` (`model3dRenderer.ts:12`).

### 2.3 GPU Dual Quaternion Skinning & Shaders (`web/src/renderer/shaders/`)
- **`skinnedMesh.wgsl`** (PBR-lite 3D Model), **`skinnedCel.wgsl`** (2-tone Anime Cel Shaded), **`celOutline.wgsl`** (screen-space / 1px headless & 3px cel outlines + optional 2D pixel-art postprocess), **`shadowMap.wgsl`** (1024×1024 orthographic cast shadows).
- **Volume-Preserving Dual Quaternion Skinning (DQS) + Axial Scale:**
  Each joint in the storage buffer is a 64-byte `JointTransform`:
  ```wgsl
  struct JointTransform {
    qReal: vec4<f32>,      // unit quat (x, y, z, w) for rigid rotation R = L * R0^T
    qDual: vec4<f32>,      // dual quat encoding translation t = pLive - R * (pRest * uniformScale)
    restAxisDs: vec4<f32>, // xyz = rest primary bone axis (rx0), w = axialScale - 1.0
    pivotScale: vec4<f32>, // xyz = pRest * uniformScale, w = uniformScale
  };
  ```
  - All 4 joint influences per vertex are hemisphere-aligned against the dominant weight (shortest-path DQS) so joints never collapse or candy-wrapper.
  - `uniformScale` scales the entire rest skeleton uniformly to match each fencer's height (`0.85x – 1.20x` around `1.80 m`).
  - `axialScale` stretches only along the primary limb axis (used for `RightArm` and `RightForeArm`, clamped `0.80 – 1.25`, so the gloved palm stays locked 1:1 to the real-world weapon guard).
  - `shoeTint: vec4<f32>` in `ObjectUniform` applies per-fencer shoe recoloring in the fragment shader without requiring separate textures.

### 2.4 Procedural Retargeting & Current Assets (`web/src/renderer/model3dRenderer.ts`)
- **Current GLB & Texture Inventory (`web/public/models/`):**
  - Female base: `fencer_epee.glb` (880 KB) + `fencer_foil_tex.jpg` + `fencer_sabre_tex.jpg`
  - Male base: `fencer_epee_male.glb` (3.1 MB) + `fencer_foil_male_tex.jpg` + `fencer_sabre_male_tex.jpg` (lazy-loaded via `ensureMaleAssets()`)
  - Anime/Cel base: `fencer_epee_anime.glb` (2.9 MB) + `fencer_epee_anime_tex.jpg` + `fencer_foil_anime_tex.jpg` + `fencer_sabre_anime_tex.jpg`
  - Weapons: `weapon_epee.glb`, `weapon_epee_french.glb`, `weapon_foil.glb`, `weapon_sabre.glb`
- **Mixamo Rest-Pose Convention:**
  - glTF Y-up space: **Face = `+Z`**, **Up = `+Y`**, **Right (sword) arm = `-X`**, **Left (off) arm = `+X`**.
  - Expected joint names (`mixamorig:*`): `Hips`, `Spine`, `Spine1`, `Spine2`, `Neck`, `Head`, `HeadTop_End`, `RightShoulder`, `RightArm`, `RightForeArm`, `RightHand`, `RightHandThumb1..4` (and other `RightHand*`), `LeftShoulder`, `LeftArm`, `LeftForeArm`, `LeftHand` (and `LeftHand*`), `RightUpLeg`, `RightLeg`, `RightFoot`, `RightToe*`, `LeftUpLeg`, `LeftLeg`, `LeftFoot`, `LeftToe*`.
  - Plus 3 runtime-injected virtual bones: `virtual:RightArmRoll`, `virtual:RightForeArmRoll`, `virtual:LeftArmRoll`.
- **Weapon Attachment & Elastic Blade Skinning (`ensureWeaponBladeWeights`):**
  - Weapon local space: bell guard center at `(0, 0, 0)`, blade extending along **`+X`** to `x = 0.88 m`, grip extending into **`-X`**.
  - Vertices with `x <= rigidGuardEndX || hypot(y, z) > 0.026` bind 100% to **Joint 0** (rigid guard & grip). Cutoffs: Épée `0.078 m`, Foil `0.088 m`, Sabre `0.056 m`.
  - Vertices with `x > rigidGuardEndX` smoothly skin across **Joints `1..N`** matching the live `sim-core` elastic blade segments.
  - Palm-to-guard anchor offsets (`fwdBx`, `upBy`, `latBz` in `model3dRenderer.ts:1927-1943`) seat the gloved palm behind `pose.bladeNodes[0]`:
    - Épée Pistol: `(0.055, 0.020, -0.013)`
    - Épée French: `(0.088, 0.008, +0.024)`
    - Foil Pistol: `(0.055, 0.004, +0.001)`
    - Sabre: `(0.072, 0.008, +0.026)`
  - Right palm center in rest pose is hardcoded to `rHandRestPos + [-0.073, -0.015, 0]` (scaled by `bodyScale`).

---

## 3. T-Pose Reference Image & 3D Generation Strategy (What Worked in v1)

Reference spec in repo: `docs/phase8_asset_spec.json` and `scripts/tripo_generate.py`.

### 3.1 Single Base Mesh + Shared-UV Texture Variants
- **Key architectural win:** Generate **one** anatomically clean pure-white FIE 800N base fencer mesh per body type (female / male), then paint/bake Foil lamé vest + bib and Sabre lamé jacket + sleeves + conductive mask/manchette as **alternate textures on the exact same UV layout**.
- This guarantees 100% identical joint anchors across all 3 weapons, crisp lamé cutlines, and minimal VRAM/download overhead.

### 3.2 4-View T-Pose Turnaround Generation Rules
When generating 2D concept turnarounds for image-to-3D (Tripo3D `multiview_to_model` v3.1, slot order `["front", "left", "back", "right"]`) or Blender modeling sheets:
1. **Format & Framing:** `1024×1024` PNG, single subject per file (no collage grids, no labels/text), ~8% margin all around, solid neutral `#808080` grey background.
2. **Lighting:** Flat, diffuse, shadowless studio lighting ("albedo-ready") — directional shadows baked into the input images become permanent dark smudges on the 3D albedo texture.
3. **Strict Anatomical T-Pose:**
   - Arms horizontal at **90°** (not A-pose), palms facing down, fingers straight and slightly separated (easier to rig and separate than fused fists, **or** if hand-modeling in Blender, model clean 5-fingered neutral hands with dedicated knuckle edge loops).
   - **Empty hands** (no weapon in the character turnaround).
   - Straight legs, feet parallel ~`0.22 m` apart, flat soles aligned to `y = 0`.
   - Full FIE wire-mesh mask facing straight forward (`+Z`).
4. **Kit Specification (Base White 800N):**
   - Pure white competition jacket with high collar and left-side offset placket, clean back (no text/logos).
   - White knee-length breeches, knee-high white ribbed socks, low-profile white fencing shoes (so shader `shoeTint` or texture swaps work cleanly).
   - Padded white leather fencing glove with gauntlet cuff on **RIGHT hand only**; left hand bare.
5. **Weapon Turnarounds:**
   - Generate or model each weapon separately (`weapon_epee`, `weapon_epee_french`, `weapon_foil`, `weapon_sabre`). For AI generation, a 3/4 studio view captures bell-guard cup depth and Sabre knuckle-bow curvature; for v2, **modeling or cleaning weapons directly in Blender** is strongly recommended so blades are geometrically straight with uniform loop cuts along `+X` for 16-segment bending.

### 3.3 v1 Post-Processing Pipeline (and Where v2 Should Improve)
- v1 flow: `4-view PNGs → Tripo3D multiview_to_model (quad, ~20k faces) → Mixamo auto-rig (65 joints) → Blender seam/scale cleanup → glTF/GLB`.
- **v2 upgrade:** Keep AI turnaround/base-mesh generation for rapid iteration if desired, **but do final retopology, UV layout, seam sealing, hand modeling, and weight painting in Blender** (using either a clean Mixamo-compatible bone hierarchy or a v2 rig with native twist + finger bones).

---

## 4. Hard-Won Modeling & Rigging Lessons / Fixes

Every item below was a real visual bug discovered in live bouts/replays and patched in v1. **In v2, fix these at the mesh/rig source so the renderer stays clean and simple.**

### Lesson 1 — Elbow & Shoulder Pinching (`65345a2`)
- **Problem:** Standard Linear Blend Skinning (LBS) + Mixamo's single-bone upper arm/forearm caused severe candy-wrapper pinching at the elbow and deltoid collapse during parries and overhead Quinte (`Parry 5`).
- **v1 Runtime Fix:**
  - Upgraded GPU shaders to **Dual Quaternion Skinning (DQS)**.
  - Added **scapulohumeral clavicle follow** (`RightShoulder` / `LeftShoulder` elevate/protract ~28–30% toward the upper arm).
  - Injected 3 virtual roll bones at load time (`virtual:RightArmRoll`, `virtual:RightForeArmRoll`, `virtual:LeftArmRoll`) by splitting vertex weights along each limb axis (`smoothstep(0.15, 0.85, t)`). Proximal `RightArm` takes 35% humeral twist; distal `RightArmRoll` takes 100%. Proximal `RightForeArm` takes 0% pronation (pure 1-DOF elbow hinge); distal `RightForeArmRoll` takes 65%; `RightHand` takes 100%.
- **v2 Source Fix:** Author **native twist bones** (or keep compatible naming) and clean circular edge loops around the deltoid, elbow crease, and wrist in Blender.

### Lesson 2 — Ducking-Lunge Waist Pinch, Pelvis Bulge & Front-Thigh Gimbal Flip (`423a526`)
- **Problem:** In deep ducking lunges (~160° thigh abduction, front thigh horizontal or slightly angled upward):
  1. Passing `frontFootFwd` directly into `makeBasis(rThighLiveDir, frontFootFwd)` hit collinearity and **flipped 180°**, twisting the front thigh/knee and inverting the pelvis.
  2. Applying 100% torso forward lean rigidly at `Hips` kinked the waist/pelvis boundary.
  3. Mixamo's automatic skinning bled `RightUpLeg`/`LeftUpLeg` weights above the hip (`vy > hipY`) and across the pelvic centerline (`|vx| < 0.085`), crushing the waist inward and pulling the crotch ~10 cm downward into a hanging bulge.
- **v1 Runtime Fix:**
  - Derived front thigh/shin forward normal from the anatomical knee hinge axis: `rKneeAxis = cross(frontFootFwd, +Y)`, `rThighFwd = cross(rKneeAxis, rThighLiveDir)`.
  - Split torso lean progressively across `Hips (35%) → Spine (65%) → Spine1 (88%) → Spine2 (100%)`.
  - Added load-time weight cleanup (`model3dRenderer.ts:959-1010`) transferring thigh weights above `hipY` and on the crotch centerline back to `Hips`.
- **v2 Source Fix:** In Blender, paint strict pelvic/hip weights: **zero thigh weight above the hip joint/iliac crest**, and keep the pelvic floor/crotch centerline weighted firmly to `Hips` with clean groin/glute deformation loops. Test every v2 rig in a **deep ducking lunge** before shipping!

### Lesson 3 — Off-Hand (Back Hand) Wrist Twist Deformity (`65345a2` follow-up)
- **Problem:** Driving `LeftHand` from the forearm's elbow-hinge basis twisted the back wrist unnaturally in en-garde.
- **v1 Runtime Fix:** Oriented `LeftHand` parallel to the torso (`lHandRest = makeBasis([1,0,0], [0,-1,0])`, `lHandLive = makeBasis(lForeLiveDir, torsoFwd)`), so the palm faces the same direction as the chest with ~0° wrist twist.
- **v2 Source Fix:** Author a dedicated relaxed **off-hand finger pose** (slightly curved fingers, natural thumb) in the pose library rather than leaving flat T-pose fingers.

### Lesson 4 — Sword-Hand Grip Poses, Anatomical Wrist Clamps & Cuff/Collar Seams (`785176d`, `e64cb18`, `86571c6`)
- **Problem:**
  1. Currently `solveFencerJoints` assigns **all** `mixamorig:RightHand*` finger bones the exact same rigid transform as `RightHand` (except `RightHandThumb*` pointing forward on pistol grip). Fingers do not curl dynamically around Pistol vs. French vs. Sabre handles.
  2. Extreme Sabre/French-grip ulnar deviation (`-55°`) exposed open/unwelded seams at the male glove cuff and jacket collar (`e64cb18`, `86571c6`).
  3. Crossing ±180° roll in Sabre cuts caused instant 180° wrist flips until continuous roll unwrapping (`prevRoll + wrapPi(...)`) + elliptical ROM clamping (`[-83°, +77°]` pronation/supination, `[-55°, +25°]` deviation, `±60°` flex/extension) was added in `solveAnatomicalWrist`.
- **v2 Source Fix:**
  - Make sleeve-to-glove and neck-to-mask-bib transitions **watertight** (continuous or generously overlapping inner geometry).
  - Rig all **15 finger bones per hand** (`Thumb1–3`, `Index1–3`, `Middle1–3`, `Ring1–3`, `Pinky1–3`) cleanly in Blender and drive them from **data-driven per-grip hand pose profiles** (see Section 5.2).

### Lesson 5 — Height Scaling & Breathing / Between-Touches Shrink Bug (`693f387`, `895a2d3`)
- **Problem:**
  - Computing `bodyScale` from `pelvis → chest` made the whole fencer visibly breathe/inflate up and down.
  - Computing `bodyScale` from smoothed bones during between-touches pose lerping caused fencers to shrink mid-transition (linear interpolation of joint positions shortens bone chords).
- **v1 Runtime Fix:** `setBodyScaleFromRawBones()` locks `bodyScale` to the **unsmoothed raw physics thigh length** (`dist(frontHip, frontKnee) / 0.44`).
- **v2 Source Fix:** Export every v2 fencer mesh at **exact `1.80 m` standing height** with `RightUpLeg → RightLeg` length = **`0.44 m`** and shoe soles resting cleanly at `y = 0.0`.

### Lesson 6 — Weapon Blade Curvature & 16-Segment Elastic Deformation (`e3f49ec`, `model3dRenderer.ts:706`)
- **Problem:** AI-generated weapons had baked-in banana bends and sparse blade vertices that kinked under elastic bending.
- **v1 Runtime Fix:** `straightenWeaponBlade()` numerically recenters vertices with `x > rigidGuardEndX` onto `y = 0, z = 0`, and `ensureWeaponBladeWeights()` dynamically reskins blade vertices across `1..N` joints whenever `bladeSegments` changes (now `16` by default in live play!).
- **v2 Source Fix:** Model weapon blades in Blender **perfectly straight along `+X`** from `x = 0.0` (bell guard center) to `x = 0.88 m` (tip), with **at least 32–48 evenly spaced lengthwise loop cuts** along the blade so 16-segment S-curves and flicks bend like real maraging steel.

### Lesson 7 — Cel-Shading UV Seam Cracks (`a6da541`)
- **Problem:** Hard UV seam splits produced jagged cel-shader terminator lines and broken 1px internal crease outlines.
- **v1 Runtime Fix:** `computeSmoothedNormals()` welds vertices within `0.5 mm` and runs iterative Laplacian normal smoothing.
- **v2 Source Fix:** Keep continuous smooth normals across cloth folds, place UV seams along real tailoring seams (side torso, underarm, inseam), and avoid non-manifold/duplicate faces.

### Lesson 8 — Left-Handedness Z-Reflection (`b8ad91d`)
- Left-handed fencers are rendered by Z-reflecting the physics pose (`mirrorPoseZ`), running the exact same right-handed joint solver, and mirroring the rendered mesh across Z (with flipped winding/cull).
- **Important consequence for v2:** Asymmetry in the base model (right-hand glove, left-side jacket placket) automatically mirrors to the FIE-correct left-handed side! Keep any asymmetric text/numbers **off** the base mirrored texture (or handle them via a non-mirrored decal/overlay if ever added).

---

## 5. Recommended v2 Architecture

### 5.1 Multi-Texture & Skin Manifest (`web/public/models/v2/manifest.json`)
Replace hardcoded URL arrays in `model3dRenderer.ts:1538-1627` with a declarative manifest so one base mesh supports unlimited skins without code edits:

```json
{
  "models": {
    "fencer_female_v2": {
      "glb": "/models/v2/fencer_female_v2.glb",
      "heightM": 1.80,
      "thighLenM": 0.44,
      "palmRestOffset": [-0.073, -0.015, 0.0],
      "skins": {
        "epee_white": { "albedo": "/models/v2/skins/female_epee_white.jpg" },
        "foil_lame": { "albedo": "/models/v2/skins/female_foil_lame.jpg", "lameMask": "/models/v2/skins/female_foil_mask.png" },
        "sabre_lame": { "albedo": "/models/v2/skins/female_sabre_lame.jpg", "lameMask": "/models/v2/skins/female_sabre_mask.png" },
        "epee_usa": { "albedo": "/models/v2/skins/female_epee_usa.jpg" }
      }
    }
  }
}
```

- **Optional PBR upgrade:** Add a single packed `ormTex` (R = AO, G = Roughness, B = Metallic) or `lameMask` texture binding in `skinnedMesh.wgsl` so metallic lamé fabric, matte 800N cotton/kevlar, leather gloves, and dark wire-mesh masks each have distinct specular/metallic responses on the **same single-primitive mesh**.
- **Texture caching:** Lazy-load skins on demand via a `Map<string, GPUTexture>` cache and bind them to reusable `DrawSlot`s per fencer `(team 0 / team 1)`.

### 5.2 Data-Driven Hand & Grip Pose Library (`web/public/models/v2/hand_poses.json`)
Instead of hardcoding `RightHand*` finger transforms in `model3dRenderer.ts`:
- Define a JSON pose format storing **local joint rotations (unit quaternions `[x, y, z, w]`)** relative to the rest pose for each finger bone (`Thumb1–3`, `Index1–3`, `Middle1–3`, `Ring1–3`, `Pinky1–3`) plus the **weapon grip anchor** (`palmToGuardOffset: [fwdBx, upBy, latBz]` and `gripEulerDeg` / `gripQuat`):
  - `epee_pistol` (Visconti/Belgian pistol grip: index wrapped under trigger, thumb flat on top)
  - `epee_french` (pommel/posting grip: thumb & index pinching forward, remaining fingers curled around handle)
  - `foil_pistol` (pistol grip with tighter bell guard clearance)
  - `sabre_grip` (coffee-mug / thumb-on-backstrap grip aligned with knuckle-bow)
  - `off_hand_engarde` & `off_hand_lunge` (relaxed sculpted back hand)
- In `solveFencerJoints()`, compose `handLive` with the forward-kinematics chain of the active grip's local finger quaternions (still writing 1 `JointTransform` per finger bone into the existing 96-joint DQS buffer — zero shader changes needed!).

### 5.3 Standalone Rigging & Pose Studio Frontend (`?rigging` or `web/rigging.html`)
Build a dedicated, lightweight frontend inside `web/` that imports **`Model3DRenderer`**, **`loadGlb`**, and **`ArenaCamera`** directly (so lighting, DQS shaders, cel-shading, and weapon attachment match the real game 1:1):

**Core Features:**
1. **Pose & Footwork Presets (Stress-Test Suite):**
   - `T-Pose (Rest)` — verify proportions, `y = 0` floor contact, and `0.44 m` thigh calibration
   - `En-Garde` (Standard / High / Deep / Duck)
   - `Full Lunge` & `Ducking Lunge` (160° hip abduction stress test for waist/pelvis/front-knee)
   - `Flèche` & `Lateral Leap (Mid-Air / Takeoff)`
   - `Infighting Retractions`: `Prime (1)`, `Quinte (5)`, `Ducking Septime (7)`
   - `Parries 1–8` + `Wrist ROM Sweep` (auto-sweeps pronation/supination/ulnar/radial/flex/ext to expose cuff tears or pinches)
   - `Left-Handed Mirror Toggle`
2. **Hand & Grip Inspector:**
   - Dedicated **Sword-Hand Close-Up** and **Off-Hand Close-Up** orbit camera presets (locking orbit target onto `palmPos` or `lHandLivePos`).
   - Weapon switcher (`Épée Pistol`, `Épée French`, `Foil`, `Sabre`) + live sliders for `fwdBx`, `upBy`, `latBz`, grip pitch/yaw/roll, and per-finger curl/splay overrides.
   - **Export `hand_poses.json`** button (copies/downloads exact calibrated grip offsets & finger quaternions).
3. **Blender Live Loop:**
   - Drag-and-drop (or Vite dev-server watched folder `/models/v2/`) hot-reload for `.glb` meshes, `.jpg`/`.png` skin textures, and `hand_poses.json`.
   - Ship a companion Blender Python script (`scripts/blender_export_fencing_v2.py`) that:
     - Validates scale (`1.80 m`), `y = 0` feet, single-primitive/UV integrity, max 4 bone influences per vertex, and required bone names.
     - Exports the rigged `.glb` with clean glTF 2.0 settings (`+Y Up`, apply modifiers, normalized weights).
     - Exports the active Blender Pose Mode finger rotations + weapon-empty transform directly to `hand_poses.json`.
4. **Rigging Diagnostics Overlay:**
   - Toggleable **3D Skeleton & Joint Axis Overlay** (RGB local axes on selected bone).
   - **Shader / Skin Switcher** (`model3d`, `cel3d`, `pixelArt`, `1px outline`, plus instant swap across all textures in `manifest.json`).
   - **Weight Heatmap Shader Mode** (highlight influence of a selected bone like `RightUpLeg` or `RightForeArmRoll` directly on the mesh to spot weight bleed immediately).

---

## 6. Key Repo Files to Reference

| Area | Path |
|---|---|
| 3D Renderer, DQS, Joint Solver, Weapon Skinning | `web/src/renderer/model3dRenderer.ts` |
| glTF 2.0 Binary Loader | `web/src/renderer/glbLoader.ts` |
| WebGPU Skinning & Cel Shaders | `web/src/renderer/shaders/skinnedMesh.wgsl`, `skinnedCel.wgsl`, `celOutline.wgsl`, `shadowMap.wgsl` |
| Render Pipeline & Bone Array Bridge | `web/src/renderer/wireframePipeline.ts` |
| Physics Skeleton & Dimensions | `crates/sim-core/src/fencer.rs` |
| Current 3D Models & Textures | `web/public/models/` |
| v1 Asset Spec & Tripo3D Script | `docs/phase8_asset_spec.json`, `scripts/tripo_generate.py` |

---

## 7. Suggested Phased Execution Plan for the Specialist Agent

1. **Phase 1 — Rigging & Pose Studio Frontend (`?rigging`):** Build the standalone viewer with stress-test pose presets (including Ducking Lunge, Infighting 1/5/7, Wrist ROM sweep), Hand Close-Up camera, skin switcher, and `.glb`/JSON drag-and-drop hot-reload — initially running against existing v1 models to verify baseline.
2. **Phase 2 — Data-Driven Multi-Texture Manifest & Hand Pose Engine:** Upgrade `model3dRenderer.ts` to load `manifest.json` skins (with optional PBR/lamé mask) and apply `hand_poses.json` local finger quaternions + grip offsets.
3. **Phase 3 — Blender Export Toolkit (`scripts/blender_export_fencing_v2.py`):** Provide one-click Blender validation + `.glb` export + `hand_poses.json` pose capture so the user can sculpt exact grips and footwork weights in Blender and preview them live in `?rigging`.
4. **Phase 4 — v2 Models, Weapons & Multi-Skin Pack:** Produce calibrated `1.80 m` female & male v2 base models (clean pelvis/waist/shoulder/elbow topology, sealed cuffs/collars, 15-bone articulated hands), straight high-subdivision v2 weapons, and the shared-UV texture pack (Épée/Foil/Sabre + alternate skins), verified across every stress-test pose in `?rigging` and in live bouts/replays.
