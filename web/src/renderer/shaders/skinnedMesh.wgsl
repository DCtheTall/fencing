struct CameraUniform {
  viewProj: mat4x4<f32>,
  lightViewProj: mat4x4<f32>,
  eyePos: vec4<f32>,
};

struct ObjectUniform {
  model: mat4x4<f32>,
  tint: vec4<f32>,      // rgb = subtle tint multiplier, a = specular strength
  flags: vec4<f32>,     // x = useSkin (1.0 or 0.0), y = rimStrength, z = metallicHint, w = foilTapeTeam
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

fn sampleSelfShadow(worldPos: vec3<f32>, n: vec3<f32>) -> f32 {
  let lp = camera.lightViewProj * vec4<f32>(worldPos + n * 0.022, 1.0);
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
      vis += textureSampleCompare(shadowMap, shadowSampler, clamp(uv + off, vec2<f32>(0.0), vec2<f32>(1.0)), depth - 0.0022);
    }
  }
  return mix(1.0, vis / 9.0, inBounds);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  var albedo = textureSample(baseColorTex, baseColorSampler, in.uv).rgb * obj.tint.rgb;
  if (obj.shoeTint.a > 0.01) {
    // Subtle archetype color tint on fencer shoes (floor = 0.0 m, ankle collar ~0.12 m)
    let shoeMask = 1.0 - smoothstep(0.085, 0.135, in.worldPos.y);
    if (shoeMask > 0.001) {
      let shoeLuma = max(dot(albedo, vec3<f32>(0.299, 0.587, 0.114)), 0.28);
      let tintedShoe = mix(obj.shoeTint.rgb * shoeLuma * 1.32, obj.shoeTint.rgb, 0.22);
      albedo = mix(albedo, tintedShoe, shoeMask * obj.shoeTint.a);
    }
  }
  if (abs(obj.flags.w) > 0.5 && in.localX > 0.72) {
    // Color the Foil white tip tape (last ~16 cm, FIE t.52) blue for P1 or red for P2
    let tapeCol = select(
      vec3<f32>(0.92, 0.22, 0.20), // P2 Red
      vec3<f32>(0.16, 0.54, 0.96), // P1 Blue
      obj.flags.w > 0.0,
    );
    let texLuma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
    albedo = tapeCol * (0.65 + 0.45 * texLuma);
  }
  let n = normalize(in.worldNormal);
  let v = normalize(camera.eyePos.xyz - in.worldPos);

  // Clean 3-point studio arena lighting (overhead key with cast self-shadowing, cool rim, warm floor bounce)
  let keyDir = normalize(vec3<f32>(0.35, 0.78, 0.52));
  let fillDir = normalize(vec3<f32>(-0.55, 0.40, -0.60));
  let rimDir = normalize(vec3<f32>(0.0, 0.55, -0.85));

  let shadow = sampleSelfShadow(in.worldPos, n);
  let ndlKey = max(dot(n, keyDir), 0.0) * mix(0.28, 1.0, shadow);
  let ndlFill = max(dot(n, fillDir), 0.0);
  let hemi = 0.5 + 0.5 * n.y;

  let diffuse = albedo * (0.26 + 0.16 * hemi + 0.68 * ndlKey + 0.24 * ndlFill);

  // Specular highlight (sharper for steel weapons & mask mesh)
  let hKey = normalize(keyDir + v);
  let shininess = mix(24.0, 72.0, obj.flags.z);
  let spec = pow(max(dot(n, hKey), 0.0), shininess) * obj.tint.a * shadow;

  // Subtle Fresnel rim for silhouette clarity against the dark background
  let fresnel = pow(1.0 - max(dot(n, v), 0.0), 3.0) * obj.flags.y;
  let rimCol = vec3<f32>(0.55, 0.78, 1.0) * fresnel * (0.35 + 0.65 * max(dot(n, rimDir), 0.0));

  let col = diffuse + vec3<f32>(1.0, 0.98, 0.95) * spec + rimCol;
  // Soft filmic tone clamp to keep white 800N uniforms crisp without blowing out
  let mapped = col / (col + vec3<f32>(0.45)) * 1.38;
  return vec4<f32>(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
