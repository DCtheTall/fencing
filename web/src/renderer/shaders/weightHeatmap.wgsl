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

struct ObjectUniform {
  model: mat4x4<f32>,
  tint: vec4<f32>,
  flags: vec4<f32>,     // x = useSkin, y = rimStrength, z = metallicHint, w = targetJointIndex (>= 0)
  shoeTint: vec4<f32>,
  clothMotion: vec4<f32>,
  shoeSecondary: vec4<f32>,
};

struct JointTransform {
  qReal: vec4<f32>,
  qDual: vec4<f32>,
  restAxisDs: vec4<f32>,
  pivotScale: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var shadowMap: texture_depth_2d;
@group(0) @binding(2) var shadowSampler: sampler_comparison;
@group(1) @binding(0) var<uniform> obj: ObjectUniform;
@group(1) @binding(1) var<storage, read> jointTransforms: array<JointTransform>;
@group(1) @binding(2) var baseColorTex: texture_2d<f32>;
@group(1) @binding(3) var baseColorSampler: sampler;

struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) joints: vec4<u32>,
  @location(4) weights: vec4<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldNormal: vec3<f32>,
  @location(1) jointWeight: f32,
};

fn quatRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
  var skinnedPos = vec4<f32>(v.position, 1.0);
  var skinnedNorm = v.normal;
  var jWeight = 0.0;

  let targetJoint = u32(max(0.0, round(obj.flags.w)));
  let wSum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
  if (wSum > 0.0001) {
    let invW = 1.0 / wSum;
    let w0 = v.weights.x * invW;
    let w1 = v.weights.y * invW;
    let w2 = v.weights.z * invW;
    let w3 = v.weights.w * invW;

    if (obj.flags.w >= 0.0) {
      if (v.joints.x == targetJoint) { jWeight += w0; }
      if (v.joints.y == targetJoint) { jWeight += w1; }
      if (v.joints.z == targetJoint) { jWeight += w2; }
      if (v.joints.w == targetJoint) { jWeight += w3; }
    }

    if (obj.flags.x > 0.5) {
      let j0 = jointTransforms[v.joints.x];
      let j1 = jointTransforms[v.joints.y];
      let j2 = jointTransforms[v.joints.z];
      let j3 = jointTransforms[v.joints.w];

      var qRef = j0.qReal;
      var maxW = w0;
      if (w1 > maxW) { qRef = j1.qReal; maxW = w1; }
      if (w2 > maxW) { qRef = j2.qReal; maxW = w2; }
      if (w3 > maxW) { qRef = j3.qReal; }

      let s0 = select(1.0, -1.0, dot(qRef, j0.qReal) < 0.0);
      let s1 = select(1.0, -1.0, dot(qRef, j1.qReal) < 0.0);
      let s2 = select(1.0, -1.0, dot(qRef, j2.qReal) < 0.0);
      let s3 = select(1.0, -1.0, dot(qRef, j3.qReal) < 0.0);

      let qr = j0.qReal * (w0 * s0) + j1.qReal * (w1 * s1) + j2.qReal * (w2 * s2) + j3.qReal * (w3 * s3);
      let qd = j0.qDual * (w0 * s0) + j1.qDual * (w1 * s1) + j2.qDual * (w2 * s2) + j3.qDual * (w3 * s3);
      let invLen = inverseSqrt(max(dot(qr, qr), 1e-12));
      let r = qr * invLen;
      let d = qd * invLen;

      let uScale = j0.pivotScale.w * w0 + j1.pivotScale.w * w1 + j2.pivotScale.w * w2 + j3.pivotScale.w * w3;
      let pScaled = v.position * uScale;
      let trans = 2.0 * (r.w * d.xyz - d.w * r.xyz + cross(r.xyz, d.xyz));
      var pos = quatRotate(r, pScaled) + trans;

      if (w0 > 0.0 && abs(j0.restAxisDs.w) > 1e-4) {
        let proj = max(0.0, dot(pScaled - j0.pivotScale.xyz, j0.restAxisDs.xyz));
        pos += quatRotate(j0.qReal, j0.restAxisDs.xyz) * (proj * j0.restAxisDs.w * w0);
      }
      if (w1 > 0.0 && abs(j1.restAxisDs.w) > 1e-4) {
        let proj = max(0.0, dot(pScaled - j1.pivotScale.xyz, j1.restAxisDs.xyz));
        pos += quatRotate(j1.qReal, j1.restAxisDs.xyz) * (proj * j1.restAxisDs.w * w1);
      }
      if (w2 > 0.0 && abs(j2.restAxisDs.w) > 1e-4) {
        let proj = max(0.0, dot(pScaled - j2.pivotScale.xyz, j2.restAxisDs.xyz));
        pos += quatRotate(j2.qReal, j2.restAxisDs.xyz) * (proj * j2.restAxisDs.w * w2);
      }
      if (w3 > 0.0 && abs(j3.restAxisDs.w) > 1e-4) {
        let proj = max(0.0, dot(pScaled - j3.pivotScale.xyz, j3.restAxisDs.xyz));
        pos += quatRotate(j3.qReal, j3.restAxisDs.xyz) * (proj * j3.restAxisDs.w * w3);
      }

      skinnedPos = vec4<f32>(pos, 1.0);
      skinnedNorm = quatRotate(r, v.normal);
    }
  }

  let worldPos4 = obj.model * skinnedPos;
  let worldNorm = normalize((obj.model * vec4<f32>(skinnedNorm, 0.0)).xyz);

  var out: VertexOut;
  out.clipPos = camera.viewProj * worldPos4;
  out.worldNormal = worldNorm;
  out.jointWeight = clamp(jWeight, 0.0, 1.0);
  return out;
}

fn heatmapColor(w: f32) -> vec3<f32> {
  if (w < 0.002) {
    return vec3<f32>(0.10, 0.13, 0.22); // Zero weight: dark slate blue
  }
  let c0 = vec3<f32>(0.08, 0.30, 0.85); // Low: royal blue
  let c1 = vec3<f32>(0.06, 0.82, 0.78); // 0.25: cyan
  let c2 = vec3<f32>(0.24, 0.88, 0.28); // 0.50: green
  let c3 = vec3<f32>(0.98, 0.86, 0.12); // 0.75: yellow
  let c4 = vec3<f32>(0.98, 0.18, 0.14); // 1.00: bright red
  if (w < 0.25) { return mix(c0, c1, w / 0.25); }
  if (w < 0.50) { return mix(c1, c2, (w - 0.25) / 0.25); }
  if (w < 0.75) { return mix(c2, c3, (w - 0.50) / 0.25); }
  return mix(c3, c4, (w - 0.75) / 0.25);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let n = normalize(in.worldNormal);
  let keyDir = normalize(vec3<f32>(0.25, 0.88, 0.40));
  let ndl = 0.55 + 0.45 * max(dot(n, keyDir), 0.0);
  let base = heatmapColor(in.jointWeight);
  // Subtle contour band at 0.01 weight boundary so stray weight bleed pops immediately
  let bleedEdge = smoothstep(0.002, 0.015, in.jointWeight) * (1.0 - smoothstep(0.015, 0.04, in.jointWeight));
  let col = base * ndl + vec3<f32>(0.35, 0.65, 1.0) * bleedEdge * 0.45;
  return vec4<f32>(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
