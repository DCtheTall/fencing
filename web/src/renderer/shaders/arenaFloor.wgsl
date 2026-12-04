struct CameraUniform {
  viewProj: mat4x4<f32>,
  lightViewProj: mat4x4<f32>,
  eyePos: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var shadowMap: texture_depth_2d;
@group(0) @binding(2) var shadowSampler: sampler_comparison;

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
  // Large arena floor quad spanning X in [-28, 28], Z in [-22, 22] at Y = 0
  var corners = array<vec2<f32>, 6>(
    vec2<f32>(-28.0, -22.0),
    vec2<f32>( 28.0, -22.0),
    vec2<f32>( 28.0,  22.0),
    vec2<f32>(-28.0, -22.0),
    vec2<f32>( 28.0,  22.0),
    vec2<f32>(-28.0,  22.0),
  );
  let xz = corners[vid];
  let wp = vec3<f32>(xz.x, 0.0, xz.y);
  var out: VertexOut;
  out.clipPos = camera.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  return out;
}

fn sampleShadowPCF(worldPos: vec3<f32>) -> f32 {
  let lp = camera.lightViewProj * vec4<f32>(worldPos + vec3<f32>(0.0, 0.008, 0.0), 1.0);
  let ndc = lp.xyz / lp.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let depth = ndc.z;

  // Smooth fade-out near shadow frustum borders so there is never a hard shadow-box edge
  let inBounds =
    step(0.01, uv.x) * step(uv.x, 0.99) *
    step(0.01, uv.y) * step(uv.y, 0.99) *
    step(0.0, depth) * step(depth, 0.999);

  let texel = 1.0 / 1024.0;
  var vis = 0.0;
  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let off = vec2<f32>(f32(dx), f32(dy)) * texel;
      vis += textureSampleCompare(shadowMap, shadowSampler, clamp(uv + off, vec2<f32>(0.0), vec2<f32>(1.0)), depth - 0.0012);
    }
  }
  let pcf = vis / 9.0;
  return mix(1.0, pcf, inBounds);
}

fn aaLine(dist: f32, halfWidth: f32, fw: f32) -> f32 {
  return 1.0 - smoothstep(halfWidth - fw, halfWidth + fw, dist);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let x = in.worldPos.x;
  let z = in.worldPos.z;
  let ax = abs(x);
  let az = abs(z);

  // Compute screen-space derivatives in uniform control flow
  let fwX = max(fwidth(ax), 0.002);
  let fwZ = max(fwidth(az), 0.002);

  let bgBlack = vec3<f32>(0.012, 0.016, 0.026);
  let shadow = sampleShadowPCF(in.worldPos);

  // Subtle arena overhead spotlight falloff (brightest around the piste, receding to pure black)
  let rFalloff = length(vec2<f32>(x * 0.085, z * 0.14));
  let arenaFade = exp(-rFalloff * rFalloff * 1.15);

  // Rich Olympic arena blue floor that gets progressively darker as it recedes into the black background
  let baseBlue = vec3<f32>(0.075, 0.21, 0.44);
  let deepBlue = vec3<f32>(0.022, 0.065, 0.155);
  let blueFloor = mix(deepBlue, baseBlue, arenaFade);
  var floorCol = mix(bgBlack, blueFloor, smoothstep(0.02, 0.35, arenaFade));
  floorCol *= mix(0.40, 1.0, shadow);

  // --- Solid Metallic Grey Regulation Piste (14.0m x 1.80m: X in [-7, 7], Z in [-0.90, 0.90]) ---
  let inPisteX = 1.0 - smoothstep(7.0 - fwX, 7.0 + fwX, ax);
  let inPisteZ = 1.0 - smoothstep(0.90 - fwZ, 0.90 + fwZ, az);
  let inPiste = inPisteX * inPisteZ;

  // Solid brushed metallic grey strip with subtle directional steel sheen
  let brush = sin(z * 140.0) * 0.012 + sin(x * 18.0) * 0.006;
  let viewDir = normalize(camera.eyePos.xyz - in.worldPos);
  let keyDir = normalize(vec3<f32>(0.35, 0.78, 0.52));
  let halfVec = normalize(viewDir + keyDir);
  let metalSpec = pow(max(halfVec.y, 0.0), 28.0) * 0.14 * shadow;

  var pisteCol = vec3<f32>(0.42, 0.45, 0.49) + vec3<f32>(brush);

  // Subtle crimson warning-zone tint in the last 2 meters (|x| in [5.0, 7.0])
  let inWarnZone = smoothstep(4.99, 5.01, ax);
  pisteCol = mix(pisteCol, vec3<f32>(0.50, 0.34, 0.36), inWarnZone * 0.42);

  // Colored regulation markings (anti-aliased via uniform fwX / fwZ):
  // 1. Center line (x = 0): crisp white
  let mCenter = aaLine(ax, 0.024, fwX);
  pisteCol = mix(pisteCol, vec3<f32>(0.94, 0.97, 1.00), mCenter);

  // 2. En-garde lines (x = +-2.0m): vivid cyan-blue
  let mEnGarde = aaLine(abs(ax - 2.0), 0.026, fwX);
  pisteCol = mix(pisteCol, vec3<f32>(0.22, 0.78, 0.98), mEnGarde);

  // 3. Warning lines (x = +-5.0m): vivid FIE amber-yellow
  let mWarn = aaLine(abs(ax - 5.0), 0.032, fwX);
  pisteCol = mix(pisteCol, vec3<f32>(0.98, 0.78, 0.16), mWarn);

  // 4. End boundary lines (x = +-7.0m): bold crimson red
  let mEnd = aaLine(abs(ax - 7.0), 0.048, fwX);
  pisteCol = mix(pisteCol, vec3<f32>(0.92, 0.20, 0.22), mEnd);

  // 5. Side boundary lines (z = +-0.90m): crisp bright metallic trim
  let mSide = aaLine(abs(az - 0.90), 0.028, fwZ);
  pisteCol = mix(pisteCol, vec3<f32>(0.85, 0.90, 0.96), mSide);

  // Apply cast shadow + subtle distance vignette + metallic specular
  let pisteShade = mix(0.44, 1.0, shadow) * (0.78 + 0.22 * arenaFade);
  pisteCol = pisteCol * pisteShade + vec3<f32>(0.92, 0.96, 1.0) * metalSpec;

  floorCol = mix(floorCol, pisteCol, inPiste);

  return vec4<f32>(clamp(floorCol, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
