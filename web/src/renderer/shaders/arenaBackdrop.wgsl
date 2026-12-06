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
  var col = textureSample(backdropTex, backdropSampler, in.uv).rgb;

  // Dim Grand Palais backdrop smoothly when overhead arena lights are OFF
  col *= mix(0.16, 0.88, camera.envParams.x);

  // Subtle atmospheric bounce near the lower stands from active Left (Red) / Right (Green) touch lights
  let lowMask = 1.0 - smoothstep(0.0, 5.8, in.worldPos.y);
  let leftMask = smoothstep(3.5, -9.0, in.worldPos.x);
  let rightMask = smoothstep(-3.5, 9.0, in.worldPos.x);
  let p1Glow = camera.p1Light.rgb * camera.p1Light.a * leftMask * lowMask * 0.06;
  let p2Glow = camera.p2Light.rgb * camera.p2Light.a * rightMask * lowMask * 0.06;
  col += p1Glow + p2Glow;

  // Softly blend top dome ceiling into deep midnight indigo
  let topFade = smoothstep(10.5, 13.8, in.worldPos.y);
  col = mix(col, vec3<f32>(0.025, 0.032, 0.075), topFade * 0.72);

  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
