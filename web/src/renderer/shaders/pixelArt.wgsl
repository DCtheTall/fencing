@group(0) @binding(0) var sceneTex: texture_2d<f32>;

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
  // Fullscreen triangle covering clip space [-1, 1]
  var pos = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0),
  );
  // Clip (-1, -1) is bottom-left -> texture UV (0, 1); top-left (-1, 1) -> UV (0, 0)
  var uv = array<vec2<f32>, 3>(
    vec2<f32>(0.0, 1.0),
    vec2<f32>(2.0, 1.0),
    vec2<f32>(0.0, -1.0),
  );
  var out: VertexOut;
  out.clipPos = vec4<f32>(pos[vid], 0.0, 1.0);
  out.uv = uv[vid];
  return out;
}

fn bayer4x4(p: vec2<i32>) -> f32 {
  let x = u32(p.x) & 3u;
  let y = u32(p.y) & 3u;
  let idx = y * 4u + x;
  var m = array<f32, 16>(
     0.0,  8.0,  2.0, 10.0,
    12.0,  4.0, 14.0,  6.0,
     3.0, 11.0,  1.0,  9.0,
    15.0,  7.0, 13.0,  5.0,
  );
  return (m[idx] + 0.5) / 16.0 - 0.5;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let dims = vec2<i32>(textureDimensions(sceneTex));
  // Exact nearest-neighbor integer lookup locked to the virtual pixel-art grid
  let p = clamp(vec2<i32>(floor(in.uv * vec2<f32>(dims))), vec2<i32>(0), dims - vec2<i32>(1));
  var col = textureLoad(sceneTex, p, 0).rgb;

  // Subtle 32-bit arcade palette grading: gentle chroma boost + cool shadow / warm highlight hue shift
  let luma = dot(col, vec3<f32>(0.299, 0.587, 0.114));
  col = mix(vec3<f32>(luma), col, 1.12);
  let shadowTint = vec3<f32>(-0.012, -0.004, 0.020) * (1.0 - smoothstep(0.05, 0.45, luma));
  let hiTint = vec3<f32>(0.014, 0.008, -0.006) * smoothstep(0.60, 0.98, luma);
  col = clamp(col + shadowTint + hiTint, vec3<f32>(0.0), vec3<f32>(1.0));

  // Ordered 4x4 Bayer dithering + limited-palette quantization (locked to virtual pixel coords)
  let levels = 14.0;
  let dither = bayer4x4(p) * (0.42 / levels);
  let quantized = floor(clamp(col + vec3<f32>(dither), vec3<f32>(0.0), vec3<f32>(1.0)) * levels + 0.5) / levels;

  return vec4<f32>(quantized, 1.0);
}
