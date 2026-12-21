@group(0) @binding(0) var celColorTex: texture_2d<f32>;
@group(0) @binding(1) var celNormDepthTex: texture_2d<f32>;

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
  // Fullscreen triangle covering clip space [-1, 1]
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  var out: VertexOut;
  out.clipPos = vec4<f32>(pos[vid], 0.0, 1.0);
  return out;
}

fn loadColorMask(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
  let c = clamp(p, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  return textureLoad(celColorTex, c, 0);
}

fn loadNormDepth(p: vec2<i32>, dims: vec2<i32>) -> vec4<f32> {
  let c = clamp(p, vec2<i32>(0, 0), dims - vec2<i32>(1, 1));
  return textureLoad(celNormDepthTex, c, 0);
}

fn decodeOct(e: vec2<f32>) -> vec3<f32> {
  var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  if (v.z < 0.0) {
    let sx = select(-1.0, 1.0, v.x >= 0.0);
    let sy = select(-1.0, 1.0, v.y >= 0.0);
    v = vec3<f32>((1.0 - abs(v.y)) * sx, (1.0 - abs(v.x)) * sy, v.z);
  }
  return normalize(v);
}

fn isSaberBlade(tag: f32) -> bool {
  return tag > 1.5;
}

fn isNoStrokeBlade(tag: f32) -> bool {
  return tag < -0.5;
}

fn saberTeamColor(tag: f32) -> vec3<f32> {
  return select(
    vec3<f32>(0.12, 0.96, 0.48), // P2 Right Green
    vec3<f32>(1.00, 0.14, 0.12), // P1 Left Red
    tag < 2.5,
  );
}

@fragment
fn fs_main(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(textureDimensions(celColorTex));
  let p = vec2<i32>(fragPos.xy);

  let centerCol = loadColorMask(p, dims);
  let centerMask = centerCol.a > 0.5;
  let inkColor = vec3<f32>(0.04, 0.05, 0.08);

  // --- 1. External silhouette edge: EXACT 3px stroke (2px outside + 1px inside) ---
  if (!centerMask) {
    // Check 2px outer ring (dx^2 + dy^2 <= 5 gives a crisp circular 2px outer border)
    var hitsBody = false;
    var minWeaponD2 = 99;
    var weaponTag = 0.0;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
      for (var dx = -2; dx <= 2; dx = dx + 1) {
        let d2 = dx * dx + dy * dy;
        if (d2 == 0 || d2 > 5) {
          continue;
        }
        let q = p + vec2<i32>(dx, dy);
        if (loadColorMask(q, dims).a > 0.5) {
          let qTag = loadNormDepth(q, dims).a;
          if (isSaberBlade(qTag)) {
            if (d2 < minWeaponD2) {
              minWeaponD2 = d2;
              weaponTag = qTag;
            }
          } else if (!isNoStrokeBlade(qTag)) {
            hitsBody = true;
          }
        }
      }
    }
    if (minWeaponD2 <= 5) {
      return vec4<f32>(saberTeamColor(weaponTag), 1.0);
    }
    if (hitsBody) {
      return vec4<f32>(inkColor, 1.0);
    }
    discard;
  }

  let ndC = loadNormDepth(p, dims);

  // Weapon blades in cel mode render cleanly without edge-detection strokes
  if (isNoStrokeBlade(ndC.a)) {
    return vec4<f32>(centerCol.rgb, 1.0);
  }

  // 1px inner border of silhouette (combined with 2px outer ring = 3px total external stroke)
  let mL = loadColorMask(p + vec2<i32>(-1,  0), dims).a > 0.5;
  let mR = loadColorMask(p + vec2<i32>( 1,  0), dims).a > 0.5;
  let mU = loadColorMask(p + vec2<i32>( 0, -1), dims).a > 0.5;
  let mD = loadColorMask(p + vec2<i32>( 0,  1), dims).a > 0.5;
  if (!mL || !mR || !mU || !mD) {
    if (isSaberBlade(ndC.a)) {
      return vec4<f32>(saberTeamColor(ndC.a), 1.0);
    }
    return vec4<f32>(inkColor, 1.0);
  }

  // --- 2. Internal crease, overlap & continuous Laplacian lighting edge: EXACT 1px stroke ---
  // normDepth stores: rg = octahedral world normal, b = linear distance (m), a = continuous lighting (2.0/3.0 = saber blade).
  if (isSaberBlade(ndC.a)) {
    return vec4<f32>(centerCol.rgb, 1.0);
  }
  let ndL = loadNormDepth(p + vec2<i32>(-1,  0), dims);
  let ndR = loadNormDepth(p + vec2<i32>( 1,  0), dims);
  let ndU = loadNormDepth(p + vec2<i32>( 0, -1), dims);
  let ndD = loadNormDepth(p + vec2<i32>( 0,  1), dims);
  let ndUL = loadNormDepth(p + vec2<i32>(-1, -1), dims);
  let ndUR = loadNormDepth(p + vec2<i32>( 1, -1), dims);
  let ndDL = loadNormDepth(p + vec2<i32>(-1,  1), dims);
  let ndDR = loadNormDepth(p + vec2<i32>( 1,  1), dims);

  // Continuous 8-neighbor isotropic Laplacian on the un-quantized lighting field (clamp weapon tags to [0, 1])
  let lapLight =
    0.5 * (clamp(ndL.a, 0.0, 1.0) + clamp(ndR.a, 0.0, 1.0) + clamp(ndU.a, 0.0, 1.0) + clamp(ndD.a, 0.0, 1.0)) +
    0.25 * (clamp(ndUL.a, 0.0, 1.0) + clamp(ndUR.a, 0.0, 1.0) + clamp(ndDL.a, 0.0, 1.0) + clamp(ndDR.a, 0.0, 1.0)) -
    3.0 * ndC.a;
  let lapEdge = smoothstep(0.032, 0.064, lapLight);

  // One-sided (+1, 0) and (0, +1) normal & depth differences preserve exact 1px structural crease weight
  // (ignore adjacent stroke-free weapon blade pixels so blades don't cast ink borders onto fencers behind them)
  let nC = decodeOct(ndC.rg);
  let nR = decodeOct(ndR.rg);
  let nD = decodeOct(ndD.rg);
  let checkR = !isNoStrokeBlade(ndR.a);
  let checkD = !isNoStrokeBlade(ndD.a);
  let nDotR = dot(nC, nR);
  let nDotD = dot(nC, nD);
  let depthDiffR = abs(ndC.b - ndR.b);
  let depthDiffD = abs(ndC.b - ndD.b);

  let isHardCrease =
    (checkR && (nDotR < 0.72 || depthDiffR > 0.075)) ||
    (checkD && (nDotD < 0.72 || depthDiffD > 0.075));

  let edgeAlpha = select(lapEdge, 1.0, isHardCrease);
  if (edgeAlpha > 0.01) {
    return vec4<f32>(mix(centerCol.rgb, inkColor, edgeAlpha), 1.0);
  }

  return vec4<f32>(centerCol.rgb, 1.0);
}

@fragment
fn fs_pixel(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(textureDimensions(celColorTex));
  let p = vec2<i32>(fragPos.xy);

  let centerCol = loadColorMask(p, dims);
  let centerMask = centerCol.a > 0.5;
  let inkColor = vec3<f32>(0.04, 0.05, 0.09);

  // --- 1. Outside foreground: 1px sprite ink outline for fencers & guard/hilt, glow halo for lightsaber blades ---
  if (!centerMask) {
    var minBladeD2 = 99;
    var bladeTag = 0.0;
    var hitsBody = false;

    for (var dy = -2; dy <= 2; dy = dy + 1) {
      for (var dx = -2; dx <= 2; dx = dx + 1) {
        let d2 = dx * dx + dy * dy;
        if (d2 == 0 || d2 > 5) {
          continue;
        }
        let q = p + vec2<i32>(dx, dy);
        let qCol = loadColorMask(q, dims);
        if (qCol.a > 0.5) {
          let qTag = loadNormDepth(q, dims).a;
          if (isSaberBlade(qTag)) {
            if (d2 < minBladeD2) {
              minBladeD2 = d2;
              bladeTag = qTag;
            }
          } else if (d2 == 1 && !isNoStrokeBlade(qTag)) {
            // Crisp 4-neighbor 1-pixel outer sprite outline for fencer body & metallic guard/handle
            hitsBody = true;
          }
        }
      }
    }

    if (minBladeD2 <= 5) {
      let glowCol = saberTeamColor(bladeTag);
      // Stepped 2D pixel-art plasma halo: 1px bright inner aura, diagonal mid-glow, 2px outer bloom
      let haloAlpha = select(select(0.28, 0.58, minBladeD2 <= 2), 0.92, minBladeD2 == 1);
      if (hitsBody) {
        return vec4<f32>(mix(inkColor, glowCol, haloAlpha), 1.0);
      }
      return vec4<f32>(glowCol, haloAlpha);
    }
    if (hitsBody) {
      return vec4<f32>(inkColor, 1.0);
    }
    discard;
  }

  // --- 2. Inside foreground: glowing lightsaber blade core / stroke-free weapon blade ---
  let ndC = loadNormDepth(p, dims);
  if (isNoStrokeBlade(ndC.a)) {
    return vec4<f32>(centerCol.rgb, 1.0);
  }
  if (isSaberBlade(ndC.a)) {
    let glowCol = saberTeamColor(ndC.a);
    let hotCore = mix(glowCol, vec3<f32>(1.0, 0.99, 0.98), 0.72);
    return vec4<f32>(hotCore, 1.0);
  }

  let ndL = loadNormDepth(p + vec2<i32>(-1,  0), dims);
  let ndR = loadNormDepth(p + vec2<i32>( 1,  0), dims);
  let ndU = loadNormDepth(p + vec2<i32>( 0, -1), dims);
  let ndD = loadNormDepth(p + vec2<i32>( 0,  1), dims);

  // If a lightsaber blade passes directly adjacent to a body pixel, wrap plasma glow onto it instead of dark ink
  var adjBladeTag = 0.0;
  if (isSaberBlade(ndL.a)) { adjBladeTag = ndL.a; }
  else if (isSaberBlade(ndR.a)) { adjBladeTag = ndR.a; }
  else if (isSaberBlade(ndU.a)) { adjBladeTag = ndU.a; }
  else if (isSaberBlade(ndD.a)) { adjBladeTag = ndD.a; }
  if (adjBladeTag > 1.5) {
    let glowCol = saberTeamColor(adjBladeTag);
    return vec4<f32>(mix(centerCol.rgb, glowCol, 0.62), 1.0);
  }

  // --- 3. Crisp 1-pixel internal creases with pixel-art selective outlining ("sel-out") ---
  let lapLight = 0.25 * (clamp(ndL.a, 0.0, 1.0) + clamp(ndR.a, 0.0, 1.0) + clamp(ndU.a, 0.0, 1.0) + clamp(ndD.a, 0.0, 1.0)) - ndC.a;

  let nC = decodeOct(ndC.rg);
  let nR = decodeOct(ndR.rg);
  let nD = decodeOct(ndD.rg);
  let checkR = !isNoStrokeBlade(ndR.a);
  let checkD = !isNoStrokeBlade(ndD.a);
  let nDotR = dot(nC, nR);
  let nDotD = dot(nC, nD);
  let depthDiffR = abs(ndC.b - ndR.b);
  let depthDiffD = abs(ndC.b - ndD.b);

  let isCrease =
    (checkR && (nDotR < 0.66 || depthDiffR > 0.085)) ||
    (checkD && (nDotD < 0.66 || depthDiffD > 0.085)) ||
    (lapLight > 0.055);

  if (isCrease) {
    // Tinted dark ink preserves sprite readability at low pixel resolution
    let selOut = mix(centerCol.rgb * 0.30, inkColor, 0.52);
    return vec4<f32>(selOut, 1.0);
  }

  return vec4<f32>(centerCol.rgb, 1.0);
}

@fragment
fn fs_pixel_3d(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(textureDimensions(celColorTex));
  let p = vec2<i32>(fragPos.xy);

  let centerCol = loadColorMask(p, dims);
  let centerMask = centerCol.a > 0.5;
  let blackInk = vec3<f32>(0.0, 0.0, 0.0);

  // --- 1. Outside foreground: 2px black outer outline stroke for 3D models & guard/hilt, glow halo for lightsaber blades ---
  if (!centerMask) {
    var minBladeD2 = 99;
    var bladeTag = 0.0;
    var hitsBody = false;

    for (var dy = -2; dy <= 2; dy = dy + 1) {
      for (var dx = -2; dx <= 2; dx = dx + 1) {
        let d2 = dx * dx + dy * dy;
        if (d2 == 0 || d2 > 5) {
          continue;
        }
        let q = p + vec2<i32>(dx, dy);
        let qCol = loadColorMask(q, dims);
        if (qCol.a > 0.5) {
          let qTag = loadNormDepth(q, dims).a;
          if (isSaberBlade(qTag)) {
            if (d2 < minBladeD2) {
              minBladeD2 = d2;
              bladeTag = qTag;
            }
          } else if (d2 <= 4) {
            // Exact 2px outer black silhouette stroke around 3D models & guard/handle
            hitsBody = true;
          }
        }
      }
    }

    if (minBladeD2 <= 5) {
      let glowCol = saberTeamColor(bladeTag);
      let haloAlpha = select(select(0.28, 0.58, minBladeD2 <= 2), 0.92, minBladeD2 == 1);
      if (hitsBody) {
        return vec4<f32>(mix(blackInk, glowCol, haloAlpha), 1.0);
      }
      return vec4<f32>(glowCol, haloAlpha);
    }
    if (hitsBody) {
      return vec4<f32>(blackInk, 1.0);
    }
    discard;
  }

  // --- 2. Inside foreground: preserve 3D shading untouched; keep lightsaber core + adjacent plasma wrap glowing ---
  let ndC = loadNormDepth(p, dims);
  if (isSaberBlade(ndC.a)) {
    let glowCol = saberTeamColor(ndC.a);
    let hotCore = mix(glowCol, vec3<f32>(1.0, 0.99, 0.98), 0.72);
    return vec4<f32>(hotCore, 1.0);
  }

  let ndL = loadNormDepth(p + vec2<i32>(-1,  0), dims);
  let ndR = loadNormDepth(p + vec2<i32>( 1,  0), dims);
  let ndU = loadNormDepth(p + vec2<i32>( 0, -1), dims);
  let ndD = loadNormDepth(p + vec2<i32>( 0,  1), dims);
  var adjBladeTag = 0.0;
  if (isSaberBlade(ndL.a)) { adjBladeTag = ndL.a; }
  else if (isSaberBlade(ndR.a)) { adjBladeTag = ndR.a; }
  else if (isSaberBlade(ndU.a)) { adjBladeTag = ndU.a; }
  else if (isSaberBlade(ndD.a)) { adjBladeTag = ndD.a; }
  if (adjBladeTag > 1.5) {
    let glowCol = saberTeamColor(adjBladeTag);
    return vec4<f32>(mix(centerCol.rgb, glowCol, 0.62), 1.0);
  }

  return vec4<f32>(centerCol.rgb, 1.0);
}

@fragment
fn fs_outline_3d_1px(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(textureDimensions(celColorTex));
  let p = vec2<i32>(fragPos.xy);

  let centerCol = loadColorMask(p, dims);
  let centerMask = centerCol.a > 0.5;
  let blackInk = vec3<f32>(0.0, 0.0, 0.0);

  // --- 1. Outside foreground: crisp 1px black outer silhouette stroke for 3D models (glow halo for lightsaber blades) ---
  if (!centerMask) {
    var minBladeD2 = 99;
    var bladeTag = 0.0;
    var hitsBody = false;

    for (var dy = -2; dy <= 2; dy = dy + 1) {
      for (var dx = -2; dx <= 2; dx = dx + 1) {
        let d2 = dx * dx + dy * dy;
        if (d2 == 0 || d2 > 5) {
          continue;
        }
        let q = p + vec2<i32>(dx, dy);
        let qCol = loadColorMask(q, dims);
        if (qCol.a > 0.5) {
          let qTag = loadNormDepth(q, dims).a;
          if (isSaberBlade(qTag)) {
            if (d2 < minBladeD2) {
              minBladeD2 = d2;
              bladeTag = qTag;
            }
          } else if (d2 == 1) {
            // Single-pixel (4-neighbor) black outer stroke around 3D models & guard/handle
            hitsBody = true;
          }
        }
      }
    }

    if (minBladeD2 <= 5) {
      let glowCol = saberTeamColor(bladeTag);
      let haloAlpha = select(select(0.28, 0.58, minBladeD2 <= 2), 0.92, minBladeD2 == 1);
      if (hitsBody) {
        return vec4<f32>(mix(blackInk, glowCol, haloAlpha), 1.0);
      }
      return vec4<f32>(glowCol, haloAlpha);
    }
    if (hitsBody) {
      return vec4<f32>(blackInk, 1.0);
    }
    discard;
  }

  // --- 2. Inside foreground: preserve 3D shading untouched; keep lightsaber core + adjacent plasma wrap glowing ---
  let ndC = loadNormDepth(p, dims);
  if (isSaberBlade(ndC.a)) {
    let glowCol = saberTeamColor(ndC.a);
    let hotCore = mix(glowCol, vec3<f32>(1.0, 0.99, 0.98), 0.72);
    return vec4<f32>(hotCore, 1.0);
  }

  let ndL = loadNormDepth(p + vec2<i32>(-1,  0), dims);
  let ndR = loadNormDepth(p + vec2<i32>( 1,  0), dims);
  let ndU = loadNormDepth(p + vec2<i32>( 0, -1), dims);
  let ndD = loadNormDepth(p + vec2<i32>( 0,  1), dims);
  var adjBladeTag = 0.0;
  if (isSaberBlade(ndL.a)) { adjBladeTag = ndL.a; }
  else if (isSaberBlade(ndR.a)) { adjBladeTag = ndR.a; }
  else if (isSaberBlade(ndU.a)) { adjBladeTag = ndU.a; }
  else if (isSaberBlade(ndD.a)) { adjBladeTag = ndD.a; }
  if (adjBladeTag > 1.5) {
    let glowCol = saberTeamColor(adjBladeTag);
    return vec4<f32>(mix(centerCol.rgb, glowCol, 0.45), 1.0);
  }

  return vec4<f32>(centerCol.rgb, 1.0);
}
