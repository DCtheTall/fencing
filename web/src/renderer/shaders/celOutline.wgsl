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

  // --- 2. Internal crease & overlap edge: EXACT 1px stroke ---
  // One-sided (+1, 0) and (0, +1) finite differences guarantee single-pixel 1px internal lines.
  let ndC = loadNormDepth(p, dims);
  let ndR = loadNormDepth(p + vec2<i32>(1, 0), dims);
  let ndD = loadNormDepth(p + vec2<i32>(0, 1), dims);

  let nDotR = dot(ndC.xyz, ndR.xyz);
  let nDotD = dot(ndC.xyz, ndD.xyz);
  let depthDiffR = abs(ndC.w - ndR.w);
  let depthDiffD = abs(ndC.w - ndD.w);

  // Normal crease threshold (~44 deg) or depth overlap jump (> 7.5 cm)
  let isInternalEdge =
    (nDotR < 0.72) || (nDotD < 0.72) ||
    (depthDiffR > 0.075) || (depthDiffD > 0.075);

  if (isInternalEdge) {
    return vec4<f32>(inkColor, 1.0);
  }

  return vec4<f32>(centerCol.rgb, 1.0);
}
