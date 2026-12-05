struct CameraUniform {
  viewProj: mat4x4<f32>,
  lightViewProj: mat4x4<f32>,
  eyePos: vec4<f32>,
};

struct ObjectUniform {
  model: mat4x4<f32>,
  tint: vec4<f32>,      // rgb = subtle team tint, a = specular hint
  flags: vec4<f32>,     // x = useSkin, y = rimStrength, z = metallicHint, w = foilTapeTeam
  shoeTint: vec4<f32>,  // rgb = archetype shoe tint color, a = blend strength (0 = disabled)
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var shadowMap: texture_depth_2d;
@group(0) @binding(2) var shadowSampler: sampler_comparison;
@group(1) @binding(0) var<uniform> obj: ObjectUniform;
@group(1) @binding(1) var<storage, read> jointMatrices: array<mat4x4<f32>>;
@group(1) @binding(2) var baseColorTex: texture_2d<f32>;
@group(1) @binding(3) var baseColorSampler: sampler;

struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) joints: vec4<u32>,
  @location(4) weights: vec4<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) localX: f32,
};

struct GBufferOut {
  @location(0) colorMask: vec4<f32>,  // rgb = 3-tone cel color, a = 1.0 foreground mask
  @location(1) normDepth: vec4<f32>,  // rgb = world normal, a = linear distance from camera (meters)
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
  var skinnedPos = vec4<f32>(v.position, 1.0);
  var skinnedNorm = v.normal;

  if (obj.flags.x > 0.5) {
    let wSum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    if (wSum > 0.0001) {
      let invW = 1.0 / wSum;
      let m =
        jointMatrices[v.joints.x] * (v.weights.x * invW) +
        jointMatrices[v.joints.y] * (v.weights.y * invW) +
        jointMatrices[v.joints.z] * (v.weights.z * invW) +
        jointMatrices[v.joints.w] * (v.weights.w * invW);
      skinnedPos = m * vec4<f32>(v.position, 1.0);
      skinnedNorm = (m * vec4<f32>(v.normal, 0.0)).xyz;
    }
  }

  let worldPos4 = obj.model * skinnedPos;
  let worldNorm = normalize((obj.model * vec4<f32>(skinnedNorm, 0.0)).xyz);

  var out: VertexOut;
  out.clipPos = camera.viewProj * worldPos4;
  out.worldPos = worldPos4.xyz;
  out.worldNormal = worldNorm;
  out.uv = v.uv;
  out.localX = v.position.x;
  return out;
}

fn flattenAlbedo(raw: vec3<f32>, isSteel: f32) -> vec3<f32> {
  if (isSteel > 0.5) {
    // Flatten steel weapon texture into crisp uniform cel steel
    return vec3<f32>(0.76, 0.80, 0.86);
  }

  let luma = dot(raw, vec3<f32>(0.299, 0.587, 0.114));
  let maxC = max(raw.r, max(raw.g, raw.b));
  let minC = min(raw.r, min(raw.g, raw.b));
  let sat = (maxC - minC) / max(maxC, 0.001);

  // Detect warm skin tone (non-sword off-hand)
  let skinMask = smoothstep(0.14, 0.24, sat) * smoothstep(0.03, 0.08, raw.r - raw.b);

  // Original balanced flattened material buckets
  let flatCharcoal = vec3<f32>(0.17, 0.19, 0.23);
  let flatMidGrey = vec3<f32>(0.50, 0.53, 0.58);
  let flatWhite = vec3<f32>(0.95, 0.96, 0.98);
  let flatSkin = vec3<f32>(0.85, 0.64, 0.52);

  let midBlend = smoothstep(0.18, 0.26, luma);
  let whiteBlend = smoothstep(0.42, 0.52, luma);
  let neutral = mix(mix(flatCharcoal, flatMidGrey, midBlend), flatWhite, whiteBlend);

  return mix(neutral, flatSkin, skinMask);
}

fn sampleCelSelfShadow(worldPos: vec3<f32>, n: vec3<f32>) -> f32 {
  let lp = camera.lightViewProj * vec4<f32>(worldPos + n * 0.024, 1.0);
  let ndc = lp.xyz / lp.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let depth = ndc.z;
  let inBounds =
    step(0.01, uv.x) * step(uv.x, 0.99) *
    step(0.01, uv.y) * step(uv.y, 0.99) *
    step(0.0, depth) * step(depth, 0.999);
  let texel = 1.0 / 1024.0;
  var vis = 0.0;
  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let off = vec2<f32>(f32(dx), f32(dy)) * texel;
      vis += textureSampleCompare(shadowMap, shadowSampler, clamp(uv + off, vec2<f32>(0.0), vec2<f32>(1.0)), depth - 0.0024);
    }
  }
  return mix(1.0, vis / 9.0, inBounds);
}

@fragment
fn fs_main(in: VertexOut) -> GBufferOut {
  let rawTex = textureSample(baseColorTex, baseColorSampler, in.uv).rgb;
  var flatBase = flattenAlbedo(rawTex, obj.flags.z) * obj.tint.rgb;
  if (obj.shoeTint.a > 0.01) {
    // Subtle archetype color tint on fencer shoes (floor = 0.0 m, ankle collar ~0.12 m)
    let shoeMask = 1.0 - smoothstep(0.085, 0.135, in.worldPos.y);
    if (shoeMask > 0.001) {
      let shoeTarget = obj.shoeTint.rgb * 0.88 + vec3<f32>(0.10);
      flatBase = mix(flatBase, shoeTarget, shoeMask * obj.shoeTint.a);
    }
  }
  if (abs(obj.flags.w) > 0.5 && in.localX > 0.72) {
    // Color the Foil tip tape crisp cel blue (P1) or red (P2)
    flatBase = select(
      vec3<f32>(0.92, 0.24, 0.22), // P2 Red
      vec3<f32>(0.18, 0.58, 0.96), // P1 Blue
      obj.flags.w > 0.0,
    );
  }
  // Slightly soften contrast before applying 2-tone cel shading
  let softened = clamp((flatBase - vec3<f32>(0.5)) * 0.86 + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(1.0));
  let n = normalize(in.worldNormal);

  // Single crisp directional key light + cast self-shadow for clean 2-tone cel shading
  let keyDir = normalize(vec3<f32>(0.35, 0.78, 0.52));
  let ndl = dot(n, keyDir);
  let shadow = sampleCelSelfShadow(in.worldPos, n);

  // Strict 2-tone cel shading: only deepest shadows or cast self-shadows drop to a clean midtone
  let isLit = (ndl > -0.10) && (shadow > 0.45);
  let tone = select(
    vec3<f32>(0.76, 0.79, 0.85), // Midtone shadow (darkest band)
    vec3<f32>(1.00, 1.00, 0.99), // Clean lit tone
    isLit,
  );

  let celColor = clamp(softened * tone, vec3<f32>(0.0), vec3<f32>(1.0));
  let linearDist = distance(camera.eyePos.xyz, in.worldPos);

  var out: GBufferOut;
  out.colorMask = vec4<f32>(celColor, 1.0);
  out.normDepth = vec4<f32>(n, linearDist);
  return out;
}
