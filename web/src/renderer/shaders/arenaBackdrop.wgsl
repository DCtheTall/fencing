struct CameraUniform {
  viewProj: mat4x4<f32>,
  lightViewProj: mat4x4<f32>,
  eyePos: vec4<f32>,
  p1Light: vec4<f32>,
  p2Light: vec4<f32>,
  envParams: vec4<f32>,
  dynLightPos: array<vec4<f32>, 12>,
  dynLightCol: array<vec4<f32>, 12>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(1) @binding(0) var backdropTex: texture_2d<f32>;
@group(1) @binding(1) var backdropSampler: sampler;

struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) uv: vec2<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) worldPos: vec3<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
  var out: VertexOut;
  out.clipPos = camera.viewProj * vec4<f32>(v.position, 1.0);
  out.uv = v.uv;
  out.worldPos = v.position;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let baseCol = textureSample(backdropTex, backdropSampler, in.uv).rgb;
  let overhead = camera.envParams.x;

  // Lights ON: keep the crisp Beaux-Arts limestone colonnades, warm golden uplights & glass vault
  // gently dimmed to ~0.72 so the spotlighted piste and white fencers pop cleanly in front.
  let litCol = baseCol * 0.72;

  // Lights OFF (Nocturne Blacklight Mode): remap warm golden architectural lighting into
  // dim blacklight purple / UV-blue so the columns glow moodily in the dark without washing out trails.
  let luma = dot(baseCol, vec3<f32>(0.299, 0.587, 0.114));
  let warmth = clamp((baseCol.r - baseCol.b) * 2.2, 0.0, 1.0);
  let darkBase = baseCol * vec3<f32>(0.16, 0.14, 0.30);
  let uvUplight = vec3<f32>(0.34, 0.15, 0.84) * (luma * 0.52 + warmth * 0.36);
  let darkCol = darkBase + uvUplight;

  var col = mix(darkCol, litCol, overhead);

  // Subtle architectural column uplight reinforcement (warm gold ON -> dim UV-purple/blue OFF)
  let azim = atan2(in.worldPos.x, -in.worldPos.z);
  let colWave = 0.5 + 0.5 * cos(azim * 12.0);
  let pierBeam = pow(colWave, 4.5);
  let colonnadeBand = smoothstep(1.2, 2.4, in.worldPos.y) * exp(-max(0.0, in.worldPos.y - 2.6) * 0.35);
  let uplightTint = mix(vec3<f32>(0.30, 0.13, 0.80), vec3<f32>(1.00, 0.74, 0.32), overhead);
  col += uplightTint * pierBeam * colonnadeBand * mix(0.14, 0.12, overhead);

  // Subtle atmospheric bounce near the lower stands from active Left (Red) / Right (Green) touch lights
  let lowMask = 1.0 - smoothstep(0.0, 4.8, in.worldPos.y);
  let leftMask = smoothstep(3.5, -9.0, in.worldPos.x);
  let rightMask = smoothstep(-3.5, 9.0, in.worldPos.x);
  let p1Glow = camera.p1Light.rgb * camera.p1Light.a * leftMask * lowMask * 0.085;
  let p2Glow = camera.p2Light.rgb * camera.p2Light.a * rightMask * lowMask * 0.085;
  col += p1Glow + p2Glow;

  // Softly blend top dome edge into deep midnight indigo
  let topFade = smoothstep(8.6, 10.6, in.worldPos.y);
  col = mix(col, mix(vec3<f32>(0.015, 0.014, 0.048), vec3<f32>(0.022, 0.028, 0.068), overhead), topFade * 0.65);

  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
