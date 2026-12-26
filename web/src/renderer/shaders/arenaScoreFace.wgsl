// Emissive 3D Favero-style scoring machine faceplate shader (live 7-segment score, clock & touch lamps)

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
@group(1) @binding(0) var faceTex: texture_2d<f32>;
@group(1) @binding(1) var faceSampler: sampler;

struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) uv: vec2<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
  var out: VertexOut;
  out.clipPos = camera.viewProj * vec4<f32>(v.position, 1.0);
  out.uv = v.uv;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let texCol = textureSample(faceTex, faceSampler, in.uv).rgb;
  // Slightly boost emissive LEDs in dark / lights-off mode so the 7-segment clock & score pop crisply
  let boost = mix(1.18, 1.04, camera.envParams.x);
  return vec4<f32>(clamp(texCol * boost, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
