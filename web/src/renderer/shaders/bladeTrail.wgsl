struct CameraUniform {
  viewProj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;

struct VertexIn {
  @location(0) pos: vec3<f32>,
  @location(1) uv: vec2<f32>,    // normal: (vCross, -life) | saber: (vBlade 0=tip..1=guard, uLife 0=tail..1=liveBlade)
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
  // Normal mode: long-exposure photographic light-painting filament (white-hot tubular core + optical corona)
  if (in.uv.y < 0.0) {
    let d = abs(in.uv.x);
    let life = clamp(-in.uv.y, 0.0, 1.0);

    // 1. Razor-crisp incandescent white filament core (uniform LED/bulb tube in the center ~22% of ribbon)
    let tubeCore = (1.0 - smoothstep(0.08, 0.28, d)) * (0.75 + 0.25 * life);
    let hotCenter = exp(-d * d * 42.0);
    let coreMask = clamp(tubeCore * 0.88 + hotCenter * 0.35, 0.0, 1.0);

    // 2. Two-tier optical lens bloom tightly hugging the filament (saturated inner corona + soft outer scatter)
    let innerHalo = exp(-d * d * 7.5);
    let outerBloom = exp(-d * d * 2.2) * 0.34;
    let glowEnvelope = clamp(innerHalo * 0.82 + outerBloom, 0.0, 1.0);

    // Pure white-hot core transitioning smoothly into deeply saturated team neon halo
    let haloCol = in.color.rgb * (1.28 + 0.35 * innerHalo);
    let filamentWhite = vec3<f32>(1.0, 0.992, 0.975) * 1.15;
    let col = mix(haloCol, filamentWhite, coreMask * clamp(in.color.a * 1.15, 0.0, 1.0));

    let alpha = clamp(in.color.a * max(coreMask * 0.98, glowEnvelope * 0.85), 0.0, 0.98);
    if (alpha < 0.004) {
      discard;
    }
    return vec4<f32>(col, alpha);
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
