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
  @location(2) color: vec3<f32>,
  @location(3) emissiveTag: f32,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) color: vec3<f32>,
  @location(3) emissiveTag: f32,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
  var out: VertexOut;
  out.clipPos = camera.viewProj * vec4<f32>(v.position, 1.0);
  out.worldPos = v.position;
  out.worldNormal = v.normal;
  out.color = v.color;
  out.emissiveTag = v.emissiveTag;
  return out;
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  // Emissive LED strips & referee repeater lamps
  if (in.emissiveTag > 0.5) {
    if (in.emissiveTag < 1.5) {
      // Left (P1) LED: idle cool Olympic cyan-blue -> Red (or White off-target) on touch
      let idleCol = vec3<f32>(0.16, 0.36, 0.58) * 0.38;
      let activeCol = camera.p1Light.rgb * (0.78 + 0.14 * camera.p1Light.a);
      let c = mix(idleCol, activeCol, clamp(camera.p1Light.a, 0.0, 1.0));
      return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    if (in.emissiveTag < 2.5) {
      // Right (P2) LED: idle cool Olympic cyan-blue -> Green (or White off-target) on touch
      let idleCol = vec3<f32>(0.16, 0.36, 0.58) * 0.38;
      let activeCol = camera.p2Light.rgb * (0.78 + 0.14 * camera.p2Light.a);
      let c = mix(idleCol, activeCol, clamp(camera.p2Light.a, 0.0, 1.0));
      return vec4<f32>(clamp(c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }
    // Subtle neutral center divider / clock accent
    return vec4<f32>(in.color * 0.85, 1.0);
  }

  // Matte shaded podium skirting & referee desk under Virtual Curtain overhead light
  let overhead = camera.envParams.x;
  // Cel-mode guard reflection capture pass (camera.eyePos.w > 1.5): flat unlit props (LEDs above stay emissive)
  if (camera.eyePos.w > 1.5) {
    return vec4<f32>(clamp(in.color * mix(0.22, 1.0, overhead), vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }
  let n = normalize(in.worldNormal);
  let keyDir = normalize(vec3<f32>(0.18, 0.92, 0.35));
  let ndl = max(dot(n, keyDir), 0.0);
  let ambient = vec3<f32>(0.22, 0.26, 0.38);
  var col = in.color * (ambient + vec3<f32>(0.95, 0.98, 1.0) * ndl * 0.92) * mix(0.13, 1.0, overhead);

  // Subtle rim highlight along podium edges
  let v = normalize(camera.eyePos.xyz - in.worldPos);
  let fres = pow(1.0 - max(dot(n, v), 0.0), 3.0);
  col += vec3<f32>(0.14, 0.24, 0.40) * fres * 0.25;

  // Real reactive light from the Left / Right LED bars onto adjacent skirting & desk
  let leftDist = length(vec2<f32>(max(0.0, in.worldPos.x + 0.05), max(0.0, abs(in.worldPos.z) - 1.45)));
  let rightDist = length(vec2<f32>(max(0.0, -in.worldPos.x + 0.05), max(0.0, abs(in.worldPos.z) - 1.45)));
  let p1Bounce = exp(-leftDist * 1.15) * camera.p1Light.a;
  let p2Bounce = exp(-rightDist * 1.15) * camera.p2Light.a;
  col += camera.p1Light.rgb * p1Bounce * 0.12 + camera.p2Light.rgb * p2Bounce * 0.12;

  // Dynamic light-painting trail & spark lights on podium & referee desk
  let dynGain = mix(0.28, 0.05, overhead);
  let numDyn = u32(camera.envParams.y);
  for (var i = 0u; i < 12u; i = i + 1u) {
    if (i >= numDyn) {
      break;
    }
    let lp = camera.dynLightPos[i];
    let lc = camera.dynLightCol[i];
    let toL = lp.xyz - in.worldPos;
    let d2 = dot(toL, toL);
    let atten = max(0.0, 1.0 - d2 * (lc.w * 0.75));
    if (atten > 0.001) {
      let lDir = toL * inverseSqrt(max(d2, 1e-4));
      let ndlDyn = max(dot(n, lDir), 0.0) * 0.75 + 0.25;
      col += lc.rgb * atten * atten * lp.w * ndlDyn * dynGain * 0.35;
    }
  }

  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
