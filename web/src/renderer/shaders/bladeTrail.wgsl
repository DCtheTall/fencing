struct CameraUniform {
  viewProj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;

struct VertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) vCross: f32,
  @location(2) color: vec4<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) vCross: f32,
  @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
  var out: VertexOut;
  out.clipPos = camera.viewProj * vec4<f32>(v.pos, 1.0);
  out.vCross = v.vCross;
  out.color = v.color;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  // Deep saturated light-painting ribbon with soft edges and minimal white washout
  let radial = exp(-in.vCross * in.vCross * 2.6);
  let coreMix = radial * clamp(in.color.a * 0.18, 0.0, 0.16);
  let col = mix(in.color.rgb, vec3<f32>(1.0, 0.99, 0.98), coreMix);
  let alpha = clamp(in.color.a * radial * 1.10, 0.0, 0.94);
  if (alpha < 0.005) {
    discard;
  }
  return vec4<f32>(col * (1.05 + 0.35 * radial), alpha);
}
