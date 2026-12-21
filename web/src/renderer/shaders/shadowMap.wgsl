struct CameraUniform {
  viewProj: mat4x4<f32>,
  lightViewProj: mat4x4<f32>,
  eyePos: vec4<f32>,
};

struct ObjectUniform {
  model: mat4x4<f32>,
  tint: vec4<f32>,
  flags: vec4<f32>, // x = useSkin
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
@group(1) @binding(0) var<uniform> obj: ObjectUniform;
@group(1) @binding(1) var<storage, read> jointTransforms: array<JointTransform>;

struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) joints: vec4<u32>,
  @location(4) weights: vec4<f32>,
};

fn quatRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_main(v: VertexIn) -> @builtin(position) vec4<f32> {
  var skinnedPos = vec4<f32>(v.position, 1.0);
  if (obj.flags.x > 0.5) {
    let wSum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    if (wSum > 0.0001) {
      let invW = 1.0 / wSum;
      let w0 = v.weights.x * invW;
      let w1 = v.weights.y * invW;
      let w2 = v.weights.z * invW;
      let w3 = v.weights.w * invW;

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
    }
  }
  var worldPos4 = obj.model * skinnedPos;
  if (obj.flags.x > 0.5 && obj.flags.z < 0.5) {
    let clothMask = smoothstep(0.51, 0.62, v.position.y)
                  * (1.0 - smoothstep(1.36, 1.44, v.position.y))
                  * (1.0 - smoothstep(0.42, 0.51, abs(v.position.x)));
    let motionMag = length(obj.clothMotion.xyz);
    if (clothMask > 0.001 && motionMag > 1e-5) {
      let waveA = sin(v.position.y * 22.0 + v.position.x * 14.0 - obj.clothMotion.w);
      let waveB = cos(v.position.y * 34.0 - v.position.z * 18.0 + obj.clothMotion.w * 1.37);
      let foldRipple = waveA * 0.65 + waveB * 0.35;
      worldPos4 = vec4<f32>(worldPos4.xyz + obj.clothMotion.xyz * (0.50 + 0.50 * foldRipple) * clothMask, 1.0);
    }
  }
  return camera.lightViewProj * worldPos4;
}
