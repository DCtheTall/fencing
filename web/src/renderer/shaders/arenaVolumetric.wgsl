// Lightweight additive Fresnel-faded volumetric spotlight cones descending from the
// overhead championship lighting rig onto the 14m fencing piste.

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

struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) vFrac: f32, // 0.0 at top emitter, 1.0 at bottom near piste
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) vFrac: f32,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
  var out: VertexOut;
  out.clipPos = camera.viewProj * vec4<f32>(v.position, 1.0);
  out.worldPos = v.position;
  out.worldNormal = v.normal;
  out.vFrac = v.vFrac;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  // Skip during cel-mode guard reflection capture pass
  if (camera.eyePos.w > 1.5) {
    discard;
  }
  let overhead = camera.envParams.x;
  if (overhead < 0.01) {
    discard;
  }

  let n = normalize(in.worldNormal);
  let v = normalize(camera.eyePos.xyz - in.worldPos);
  // Soft center-weighted edge falloff so cone silhouettes stay velvety with zero hard edges
  let facing = abs(dot(n, v));
  let edgeSoft = pow(facing, 1.85);

  // Smooth fade-in right below fixture and soft dissipation as beam reaches the piste
  let topFade = smoothstep(0.0, 0.14, in.vFrac);
  let botFade = 1.0 - smoothstep(0.42, 1.0, in.vFrac);
  let axial = topFade * botFade;

  // Subtle 5000K broadcast white with a whisper of warm championship gold
  let beamCol = vec3<f32>(0.92, 0.95, 1.00);
  let intensity = edgeSoft * axial * overhead * 0.068;
  return vec4<f32>(beamCol * intensity, intensity);
}
