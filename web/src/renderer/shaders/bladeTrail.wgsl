struct CameraUniform {
  viewProj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;

struct VertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) uv: vec2<f32>,    // normal: (vCross, -1.0) | saber: (vBlade 0=tip..1=guard, uLife 0=tail..1=liveBlade)
  @location(2) color: vec4<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
  var out: VertexOut;
  out.clipPos = camera.viewProj * vec4<f32>(v.pos, 1.0);
  out.uv = v.uv;
  out.color = v.color;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  // Normal mode: soft Gaussian light-painting ribbon
  if (in.uv.y < 0.0) {
    let vCross = in.uv.x;
    let radial = exp(-vCross * vCross * 2.5);
    let coreMix = radial * clamp(in.color.a * 0.24, 0.0, 0.22);
    let col = mix(in.color.rgb, vec3<f32>(1.0, 0.99, 0.98), coreMix);
    let alpha = clamp(in.color.a * radial * 1.18, 0.0, 0.96);
    if (alpha < 0.005) {
      discard;
    }
    return vec4<f32>(col * (1.18 + 0.45 * radial), alpha);
  }

  // Lightsaber mode: crisp, non-blurry Star Wars rotoscope / anime cel-smear directional fan wedge
  let v = clamp(in.uv.x, 0.0, 1.0); // 0 = razor-sharp tip edge, 1 = inner guard-side edge
  let u = clamp(in.uv.y, 0.0, 1.0); // 0 = trailing tail, 1 = live blade edge

  // 1. Razor-sharp tip edge (minimal AA) + clean taper toward guard pivot
  let tipEdge = smoothstep(0.0, 0.035, v);
  let guardFade = 1.0 - smoothstep(0.42, 1.0, v);

  // 2. Crisp diagonal fan-wedge tail cutoff (no blurry foggy tail)
  let wedgeTail = smoothstep(0.0, 0.24, u - v * 0.24);

  // 3. Incandescent white plasma core fused to the live blade leading edge
  let hotCore = smoothstep(0.74, 0.98, u) * (1.0 - v * 0.45);

  // 4. Saturated Red/Green directional swing sheet
  let plasmaCol = in.color.rgb * 1.38;
  let col = mix(plasmaCol, vec3<f32>(1.0, 0.99, 0.97), hotCore * 0.88);
  let alpha = clamp(in.color.a * tipEdge * guardFade * wedgeTail * (0.76 + 0.24 * hotCore), 0.0, 0.94);

  if (alpha < 0.01) {
    discard;
  }
  return vec4<f32>(col, alpha);
}
