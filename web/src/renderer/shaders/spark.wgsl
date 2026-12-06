struct CameraUniform {
  viewProj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;

struct InstanceIn {
  @location(0) centerAndType: vec4<f32>, // xyz = world center, w = shapeType (0=streak, 1=glint/star, 2=ring, 3=halo)
  @location(1) axisUAndParam: vec4<f32>, // xyz = half-extent U, w = shape param
  @location(2) axisVAndCore: vec4<f32>,  // xyz = half-extent V, w = hotCore boost (0..1)
  @location(3) color: vec4<f32>,         // rgb = color, a = alpha/intensity
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) color: vec4<f32>,
  @location(2) shapeType: f32,
  @location(3) param: f32,
  @location(4) hotCore: f32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstanceIn) -> VertexOut {
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 1.0,  1.0),
    vec2<f32>(-1.0,  1.0),
  );
  let uv = corners[vid];
  let wp = inst.centerAndType.xyz + inst.axisUAndParam.xyz * uv.x + inst.axisVAndCore.xyz * uv.y;

  var out: VertexOut;
  out.clipPos = camera.viewProj * vec4<f32>(wp, 1.0);
  out.uv = uv;
  out.color = inst.color;
  out.shapeType = inst.centerAndType.w;
  out.param = inst.axisUAndParam.w;
  out.hotCore = inst.axisVAndCore.w;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let u = in.uv.x;
  let v = in.uv.y;
  let r = length(in.uv);

  var mask = 0.0;
  var coreMask = 0.0;

  if (in.shapeType < 0.5) {
    // 0: Velocity-aligned tapered steel ember / energy streak (u: -1 tail -> +1 head)
    let along = clamp(u * 0.5 + 0.5, 0.0, 1.0); // 0 at tail, 1 at head
    let headCap = 1.0 - smoothstep(0.76, 1.0, along);
    let tailFade = pow(along, 0.72);
    let widthProfile = mix(0.28, 1.0, pow(along, 0.55));
    let crossDist = abs(v) / max(widthProfile, 0.05);
    let radial = exp(-crossDist * crossDist * 5.2) * (1.0 - smoothstep(0.72, 1.05, crossDist));
    mask = radial * tailFade * headCap;
    coreMask = exp(-crossDist * crossDist * 16.0) * smoothstep(0.35, 0.92, along) * headCap;
  } else if (in.shapeType < 1.5) {
    // 1: Anamorphic lens glint (param ~ 0.20) or 4-point impact star (param ~ 0.85)
    let ax = abs(u);
    let ay = abs(v);
    let horizArm = exp(-ax * 3.4) * exp(-ay * 22.0);
    let vertArm = exp(-ay * (3.6 / max(in.param, 0.12))) * exp(-ax * 22.0) * in.param;
    let centerDot = exp(-r * r * 14.0);
    mask = clamp(horizArm + vertArm + centerDot * 0.9, 0.0, 1.4) * (1.0 - smoothstep(0.82, 1.0, r));
    coreMask = clamp(centerDot * 1.1 + (horizArm + vertArm) * 0.55, 0.0, 1.0);
  } else if (in.shapeType < 2.5) {
    // 2: Expanding hit-confirm SDF shockwave ring
    let thickness = max(in.param, 0.05);
    let ringPos = 0.86;
    let dOuter = r - ringPos;
    // Crisp leading edge outside, softer fading wake inside
    let outerFall = exp(-max(0.0, dOuter) * max(0.0, dOuter) / (thickness * thickness * 0.30));
    let innerFall = exp(-max(0.0, -dOuter) * max(0.0, -dOuter) / (thickness * thickness * 2.1));
    let ring = select(innerFall, outerFall, dOuter >= 0.0);
    let edgeCut = 1.0 - smoothstep(0.94, 1.0, r);
    mask = ring * edgeCut;
    coreMask = exp(-(dOuter * dOuter) / (thickness * thickness * 0.16)) * edgeCut * 0.85;
  } else {
    // 3: Soft volumetric radial halo
    mask = exp(-r * r * 4.4) * (1.0 - smoothstep(0.75, 1.0, r));
    coreMask = exp(-r * r * 10.0) * 0.5;
  }

  let alpha = mask * in.color.a;
  if (alpha < 0.004) {
    discard;
  }

  // Blend saturated team/blackbody color toward incandescent white-hot core
  let hotMix = clamp(coreMask * in.hotCore, 0.0, 0.92);
  let rgb = mix(in.color.rgb, vec3<f32>(1.0, 0.99, 0.96), hotMix);
  return vec4<f32>(rgb, clamp(alpha, 0.0, 1.0));
}
