struct BlurFaceUniform {
  fwd: vec4<f32>,
  right: vec4<f32>,
  up: vec4<f32>,
  params: vec4<f32>, // x = texelStep (2.0 / cubeSize)
};

@group(0) @binding(0) var rawCubeTex: texture_cube<f32>;
@group(0) @binding(1) var cubeSampler: sampler;
@group(0) @binding(2) var<uniform> face: BlurFaceUniform;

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
  // WebGPU texture UV: (0,0) top-left -> (1,1) bottom-right
  out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let sx = in.uv.x * 2.0 - 1.0;
  let sy = 1.0 - in.uv.y * 2.0;
  let stepSz = face.params.x;

  // 5x5 Gaussian blur convolution (5px kernel) sampled in seamless 3D cubemap direction space
  let w = array<f32, 5>(1.0, 4.0, 6.0, 4.0, 1.0);
  var acc = vec3<f32>(0.0);
  var wSum = 0.0;

  for (var dy = -2; dy <= 2; dy = dy + 1) {
    let wy = w[dy + 2];
    let py = sy + f32(dy) * stepSz;
    for (var dx = -2; dx <= 2; dx = dx + 1) {
      let wt = wy * w[dx + 2];
      let px = sx + f32(dx) * stepSz;
      let dir = normalize(face.fwd.xyz + face.right.xyz * px + face.up.xyz * py);
      acc += textureSampleLevel(rawCubeTex, cubeSampler, dir, 0.0).rgb * wt;
      wSum += wt;
    }
  }

  return vec4<f32>(acc / max(wSum, 1.0), 1.0);
}
