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
  @location(0) colorMask: vec4<f32>,  // rgb = cel color (lit + 2-tone shadows + 1-tone spec), a = 1.0 foreground mask
  @location(1) normDepth: vec4<f32>,  // rg = octahedral world normal, b = linear distance (m), a = continuous lighting
};

fn encodeOct(n: vec3<f32>) -> vec2<f32> {
  let invL1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-5);
  var p = n.xy * invL1;
  if (n.z < 0.0) {
    let sx = select(-1.0, 1.0, p.x >= 0.0);
    let sy = select(-1.0, 1.0, p.y >= 0.0);
    p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
  }
  return p;
}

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
  let albedo = select(rawTex, vec3<f32>(0.76, 0.80, 0.86), obj.flags.z > 0.5);
  var baseCol = albedo * obj.tint.rgb;
  if (obj.shoeTint.a > 0.01) {
    // Subtle archetype color tint on fencer shoes (floor = 0.0 m, ankle collar ~0.12 m)
    let shoeMask = 1.0 - smoothstep(0.085, 0.135, in.worldPos.y);
    if (shoeMask > 0.001) {
      let shoeTarget = obj.shoeTint.rgb * 0.88 + vec3<f32>(0.10);
      baseCol = mix(baseCol, shoeTarget, shoeMask * obj.shoeTint.a);
    }
  }
  if (abs(obj.flags.w) > 0.5 && in.localX > 0.72) {
    // Color the Foil tip tape crisp cel blue (P1) or red (P2)
    baseCol = select(
      vec3<f32>(0.92, 0.24, 0.22), // P2 Red
      vec3<f32>(0.18, 0.58, 0.96), // P1 Blue
      obj.flags.w > 0.0,
    );
  }
  let n = normalize(in.worldNormal);

  // Continuous lighting field (used by post-pass continuous Laplacian edge detection)
  let keyDir = normalize(vec3<f32>(0.35, 0.78, 0.52));
  let fillDir = normalize(vec3<f32>(-0.55, 0.42, -0.35));
  let viewDir = normalize(camera.eyePos.xyz - in.worldPos);
  let halfVec = normalize(keyDir + viewDir);
  let ndl = dot(n, keyDir);
  let ndh = max(dot(n, halfVec), 0.0);
  let shadow = sampleCelSelfShadow(in.worldPos, n);

  let contDiffuse = (ndl * 0.5 + 0.5) * mix(0.32, 1.0, shadow);
  let contFill = max(dot(n, fillDir), 0.0) * 0.16;
  let contSpec = pow(ndh, 28.0) * shadow * 0.35;
  let contLight = clamp(contDiffuse + contFill + contSpec, 0.0, 1.0);

  // Cel shading: Lit + Two-Tone Shadows (mid-shadow & deep core shadow)
  let shade = ndl * mix(0.28, 1.0, shadow) - (1.0 - shadow) * 0.32;
  let isLit = (shade > 0.10) && (shadow > 0.50);
  let isMidShadow = (shade > -0.24) && (shadow > 0.18);

  var tone = vec3<f32>(0.58, 0.63, 0.74); // Shadow tone 2: deep cool anime core shadow
  if (isLit) {
    tone = vec3<f32>(1.00, 1.00, 0.99);   // Clean lit base
  } else if (isMidShadow) {
    tone = vec3<f32>(0.79, 0.82, 0.89);   // Shadow tone 1: cool anime mid-shadow
  }

  // One-tone crisp specular highlight (quantized single band on lit surfaces)
  let specPow = select(32.0, 20.0, obj.flags.z > 0.5);
  let specVal = pow(ndh, specPow) * shadow;
  let specMask = select(0.0, smoothstep(0.46, 0.52, specVal), isLit);
  let specStrength = select(0.16, 0.32, obj.flags.z > 0.5);

  let celColor = clamp(
    baseCol * tone + vec3<f32>(1.0, 1.0, 0.98) * (specMask * specStrength),
    vec3<f32>(0.0),
    vec3<f32>(1.0),
  );
  let linearDist = distance(camera.eyePos.xyz, in.worldPos);

  var out: GBufferOut;
  out.colorMask = vec4<f32>(celColor, 1.0);
  out.normDepth = vec4<f32>(encodeOct(n), linearDist, contLight);
  return out;
}
