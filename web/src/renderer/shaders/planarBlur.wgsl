struct PlanarBlurUniform {
  dirStep: vec4<f32>, // xy = (1/w, 0) for H-pass or (0, 1/h) for V-pass
};

@group(0) @binding(0) var srcTex: texture_2d<f32>;
@group(0) @binding(1) var srcSampler: sampler;
@group(0) @binding(2) var<uniform> params: PlanarBlurUniform;

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  let p = pos[vid];
  var out: VertexOut;
  out.clipPos = vec4<f32>(p, 0.0, 1.0);
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  // Exact 9px separable Gaussian blur kernel: [1, 8, 28, 56, 70, 56, 28, 8, 1] / 256
  let weights = array<f32, 9>(1.0, 8.0, 28.0, 56.0, 70.0, 56.0, 28.0, 8.0, 1.0);
  let stepUv = params.dirStep.xy;
  var acc = vec3<f32>(0.0);
  for (var i = -4; i <= 4; i = i + 1) {
    let uv = clamp(in.uv + stepUv * f32(i), vec2<f32>(0.0), vec2<f32>(1.0));
    acc += textureSampleLevel(srcTex, srcSampler, uv, 0.0).rgb * weights[i + 4];
  }
  return vec4<f32>(acc * (1.0 / 256.0), 1.0);
}
