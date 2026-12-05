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
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(1) @binding(0) var<uniform> obj: ObjectUniform;
@group(1) @binding(1) var<storage, read> jointMatrices: array<mat4x4<f32>>;

struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) joints: vec4<u32>,
  @location(4) weights: vec4<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> @builtin(position) vec4<f32> {
  var skinnedPos = vec4<f32>(v.position, 1.0);
  if (obj.flags.x > 0.5) {
    let wSum = v.weights.x + v.weights.y + v.weights.z + v.weights.w;
    if (wSum > 0.0001) {
      let invW = 1.0 / wSum;
      let m =
        jointMatrices[v.joints.x] * (v.weights.x * invW) +
        jointMatrices[v.joints.y] * (v.weights.y * invW) +
        jointMatrices[v.joints.z] * (v.weights.z * invW) +
        jointMatrices[v.joints.w] * (v.weights.w * invW);
      skinnedPos = m * vec4<f32>(v.position, 1.0);
    }
  }
  let worldPos4 = obj.model * skinnedPos;
  return camera.lightViewProj * worldPos4;
}
