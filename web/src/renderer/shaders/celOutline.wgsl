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
    var hitsForeground = false;
    for (var dy = -2; dy <= 2; dy = dy + 1) {
      for (var dx = -2; dx <= 2; dx = dx + 1) {
        if (dx * dx + dy * dy <= 5) {
          if (loadColorMask(p + vec2<i32>(dx, dy), dims).a > 0.5) {
            hitsForeground = true;
          }
        }
      }
    }
    if (hitsForeground) {
      return vec4<f32>(inkColor, 1.0);
    }
    discard;
  }

  // 1px inner border of silhouette (combined with 2px outer ring = 3px total external stroke)
  let mL = loadColorMask(p + vec2<i32>(-1,  0), dims).a > 0.5;
  let mR = loadColorMask(p + vec2<i32>( 1,  0), dims).a > 0.5;
  let mU = loadColorMask(p + vec2<i32>( 0, -1), dims).a > 0.5;
  let mD = loadColorMask(p + vec2<i32>( 0,  1), dims).a > 0.5;
  if (!mL || !mR || !mU || !mD) {
    return vec4<f32>(inkColor, 1.0);
  }

  // --- 2. Internal crease, overlap & continuous Laplacian lighting edge: EXACT 1px stroke ---
  // normDepth stores: rg = octahedral world normal, b = linear distance (m), a = continuous lighting (2.0/3.0 = lightsaber).
  let ndC = loadNormDepth(p, dims);
  if (ndC.a > 1.5) {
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

  // Continuous 8-neighbor isotropic Laplacian on the un-quantized lighting field (positive lobe = crisp 1px ridge)
  let lapLight =
    0.5 * (ndL.a + ndR.a + ndU.a + ndD.a) +
    0.25 * (ndUL.a + ndUR.a + ndDL.a + ndDR.a) -
    3.0 * ndC.a;
  let lapEdge = smoothstep(0.032, 0.064, lapLight);

  // One-sided (+1, 0) and (0, +1) normal & depth differences preserve exact 1px structural crease weight
  let nC = decodeOct(ndC.rg);
  let nR = decodeOct(ndR.rg);
  let nD = decodeOct(ndD.rg);
  let nDotR = dot(nC, nR);
  let nDotD = dot(nC, nD);
  let depthDiffR = abs(ndC.b - ndR.b);
  let depthDiffD = abs(ndC.b - ndD.b);

  let isHardCrease =
    (nDotR < 0.72) || (nDotD < 0.72) ||
    (depthDiffR > 0.075) || (depthDiffD > 0.075);

  let edgeAlpha = select(lapEdge, 1.0, isHardCrease);
  if (edgeAlpha > 0.01) {
    return vec4<f32>(mix(centerCol.rgb, inkColor, edgeAlpha), 1.0);
  }

  return vec4<f32>(centerCol.rgb, 1.0);
}

fn saberTeamColor(tag: f32) -> vec3<f32> {
  return select(
    vec3<f32>(0.12, 0.96, 0.48), // P2 Right Green
    vec3<f32>(1.00, 0.14, 0.12), // P1 Left Red
    tag < 2.5,
  );
}

@fragment
fn fs_pixel(@builtin(position) fragPos: vec4<f32>) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(textureDimensions(celColorTex));
  let p = vec2<i32>(fragPos.xy);

  let centerCol = loadColorMask(p, dims);
  let centerMask = centerCol.a > 0.5;
  let inkColor = vec3<f32>(0.04, 0.05, 0.09);

  // --- 1. Outside foreground: 1px sprite ink outline for fencers, or stepped pixel-art plasma halo for lightsabers ---
  if (!centerMask) {
    var minSaberD2 = 99;
    var saberTag = 0.0;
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
          if (qTag > 1.5) {
            if (d2 < minSaberD2) {
              minSaberD2 = d2;
              saberTag = qTag;
            }
          } else if (d2 == 1) {
            // Crisp 4-neighbor 1-pixel outer sprite outline for non-emissive body/guard
            hitsBody = true;
          }
        }
      }
    }

    if (minSaberD2 <= 5) {
      let glowCol = saberTeamColor(saberTag);
      // Stepped 2D pixel-art plasma halo: 1px bright inner aura, diagonal mid-glow, 2px outer bloom
      let haloAlpha = select(select(0.28, 0.58, minSaberD2 <= 2), 0.90, minSaberD2 == 1);
      if (hitsBody) {
        // Blend plasma glow cleanly over adjacent guard/body silhouette edge
        return vec4<f32>(mix(inkColor, glowCol, haloAlpha), 1.0);
      }
      return vec4<f32>(glowCol, haloAlpha);
    }
    if (hitsBody) {
      return vec4<f32>(inkColor, 1.0);
    }
    discard;
  }

  // --- 2. Inside foreground: glowing lightsaber core stays incandescent without dark crease lines ---
  let ndC = loadNormDepth(p, dims);
  if (ndC.a > 1.5) {
    let glowCol = saberTeamColor(ndC.a);
    let hotCore = mix(glowCol, vec3<f32>(1.0, 0.99, 0.98), 0.72);
    return vec4<f32>(hotCore, 1.0);
  }

  let ndL = loadNormDepth(p + vec2<i32>(-1,  0), dims);
  let ndR = loadNormDepth(p + vec2<i32>( 1,  0), dims);
  let ndU = loadNormDepth(p + vec2<i32>( 0, -1), dims);
  let ndD = loadNormDepth(p + vec2<i32>( 0,  1), dims);

  // If a lightsaber blade passes directly adjacent to a body pixel, wrap plasma glow onto it instead of dark ink
  let maxAdjTag = max(max(ndL.a, ndR.a), max(ndU.a, ndD.a));
  if (maxAdjTag > 1.5) {
    let glowCol = saberTeamColor(maxAdjTag);
    return vec4<f32>(mix(centerCol.rgb, glowCol, 0.62), 1.0);
  }

  // --- 3. Crisp 1-pixel internal creases with pixel-art selective outlining ("sel-out") ---
  let lapLight = 0.25 * (ndL.a + ndR.a + ndU.a + ndD.a) - ndC.a;

  let nC = decodeOct(ndC.rg);
  let nR = decodeOct(ndR.rg);
  let nD = decodeOct(ndD.rg);
  let nDotR = dot(nC, nR);
  let nDotD = dot(nC, nD);
  let depthDiffR = abs(ndC.b - ndR.b);
  let depthDiffD = abs(ndC.b - ndD.b);

  let isCrease =
    (nDotR < 0.66) || (nDotD < 0.66) ||
    (depthDiffR > 0.085) || (depthDiffD > 0.085) ||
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

  // --- 1. Outside foreground: 2px black outer outline stroke for 3D models, or stepped plasma halo for lightsabers ---
  if (!centerMask) {
    var minSaberD2 = 99;
    var saberTag = 0.0;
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
          if (qTag > 1.5) {
            if (d2 < minSaberD2) {
              minSaberD2 = d2;
              saberTag = qTag;
            }
          } else if (d2 <= 4) {
            // Exact 2px outer black silhouette stroke around 3D models
            hitsBody = true;
          }
        }
      }
    }

    if (minSaberD2 <= 5) {
      let glowCol = saberTeamColor(saberTag);
      let haloAlpha = select(select(0.28, 0.58, minSaberD2 <= 2), 0.90, minSaberD2 == 1);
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
  if (ndC.a > 1.5) {
    let glowCol = saberTeamColor(ndC.a);
    let hotCore = mix(glowCol, vec3<f32>(1.0, 0.99, 0.98), 0.72);
    return vec4<f32>(hotCore, 1.0);
  }

  let ndL = loadNormDepth(p + vec2<i32>(-1,  0), dims);
  let ndR = loadNormDepth(p + vec2<i32>( 1,  0), dims);
  let ndU = loadNormDepth(p + vec2<i32>( 0, -1), dims);
  let ndD = loadNormDepth(p + vec2<i32>( 0,  1), dims);
  let maxAdjTag = max(max(ndL.a, ndR.a), max(ndU.a, ndD.a));
  if (maxAdjTag > 1.5) {
    let glowCol = saberTeamColor(maxAdjTag);
    return vec4<f32>(mix(centerCol.rgb, glowCol, 0.62), 1.0);
  }

  return vec4<f32>(centerCol.rgb, 1.0);
}
