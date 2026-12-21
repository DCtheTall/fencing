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
  tint: vec4<f32>,          // rgb = subtle tint multiplier, a = specular strength
  flags: vec4<f32>,         // x = useSkin (1.0 or 0.0), y = rimStrength, z = metallicHint, w = foilTapeTeam
  shoeTint: vec4<f32>,      // fencer: rgb = shoe primary color, a = primary metallic (0/1); weapon: lightsaber glow
  clothMotion: vec4<f32>,   // xyz = damped inertial cloth lag (m, <=4.5mm), w = fold ripple phase
  shoeSecondary: vec4<f32>, // fencer: rgb = shoe secondary detail color, a = secondary metallic (0/1)
};

struct JointTransform {
  qReal: vec4<f32>,      // unit quaternion (x, y, z, w) for rigid rotation R = L * R0^T
  qDual: vec4<f32>,      // dual quaternion encoding translation t = pLive - R * (pRest * uniformScale)
  restAxisDs: vec4<f32>, // xyz = rest primary bone axis (rx0), w = axialScale - 1.0
  pivotScale: vec4<f32>, // xyz = pRest * uniformScale, w = uniformScale
};

@group(0) @binding(0) var<uniform> camera: CameraUniform;
@group(0) @binding(1) var shadowMap: texture_depth_2d;
@group(0) @binding(2) var shadowSampler: sampler_comparison;
@group(0) @binding(3) var envCubeTex: texture_cube<f32>;
@group(0) @binding(4) var envCubeSampler: sampler;
@group(1) @binding(0) var<uniform> obj: ObjectUniform;
@group(1) @binding(1) var<storage, read> jointTransforms: array<JointTransform>;
@group(1) @binding(2) var baseColorTex: texture_2d<f32>;
@group(1) @binding(3) var baseColorSampler: sampler;
@group(1) @binding(4) var specularTex: texture_2d<f32>;
@group(1) @binding(5) var customMapTex: texture_2d<f32>;
@group(1) @binding(6) var maskFlagTex: texture_2d<f32>;

struct VertexIn {
  @location(0) position: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) joints: vec4<u32>,
  @location(4) weights: vec4<f32>,
};

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) uv: vec2<f32>,
  @location(3) localX: f32,
  @location(4) localR: f32,
  @location(5) guardFwd: vec3<f32>,
  @location(6) localY: f32,
};

fn quatRotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
  let t = 2.0 * cross(q.xyz, v);
  return v + q.w * t + cross(q.xyz, t);
}

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
  var skinnedPos = vec4<f32>(v.position, 1.0);
  var skinnedNorm = v.normal;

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

      // Hemisphere-align all bone quaternions against the dominant influence (shortest-path DQS)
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

      // Exact axial limb length preservation (active only for bones with axialScale != 1.0)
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

  var worldPos4 = obj.model * skinnedPos;
  let worldNorm = normalize((obj.model * vec4<f32>(skinnedNorm, 0.0)).xyz);

  // Subtle inertial cloth oscillation (<= ~4.5mm) strictly on jacket/lamé/knickers
  // (excludes shoes+socks y<=0.51, collar+neck+mask y>=1.44, glove+cuff & offhand |x|>=0.51)
  if (obj.flags.x > 0.5 && obj.flags.z < 0.5) {
    let clothMask = smoothstep(0.51, 0.62, v.position.y)
                  * (1.0 - smoothstep(1.36, 1.44, v.position.y))
                  * (1.0 - smoothstep(0.42, 0.51, abs(v.position.x)));
    let motionMag = length(obj.clothMotion.xyz);
    if (clothMask > 0.001 && motionMag > 1e-5) {
      let waveA = sin(v.position.y * 22.0 + v.position.x * 14.0 - obj.clothMotion.w);
      let waveB = cos(v.position.y * 34.0 - v.position.z * 18.0 + obj.clothMotion.w * 1.37);
      let foldRipple = waveA * 0.65 + waveB * 0.35;
      let lagDisp = obj.clothMotion.xyz * (0.50 + 0.50 * foldRipple);
      let flutterAmp = min(motionMag * 0.45, 0.0020);
      worldPos4 = vec4<f32>(worldPos4.xyz + (lagDisp + worldNorm * (foldRipple * flutterAmp)) * clothMask, 1.0);
    }
  }

  var out: VertexOut;
  out.clipPos = camera.viewProj * worldPos4;
  out.worldPos = worldPos4.xyz;
  out.worldNormal = worldNorm;
  out.uv = v.uv;
  out.localX = v.position.x;
  out.localR = length(v.position.yz);
  out.localY = v.position.y;
  let rawGuardFwd = select(
    vec3<f32>(1.0, 0.0, 0.0),
    quatRotate(jointTransforms[0].qReal, vec3<f32>(1.0, 0.0, 0.0)),
    obj.flags.x > 0.5,
  );
  out.guardFwd = normalize((obj.model * vec4<f32>(rawGuardFwd, 0.0)).xyz);
  return out;
}

fn sampleSelfShadow(worldPos: vec3<f32>, n: vec3<f32>) -> f32 {
  let lp = camera.lightViewProj * vec4<f32>(worldPos + n * 0.022, 1.0);
  let ndc = lp.xyz / lp.w;
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let depth = ndc.z;
  let inBounds =
    step(0.01, uv.x) * step(uv.x, 0.99) *
    step(0.01, uv.y) * step(uv.y, 0.99) *
    step(0.0, depth) * step(depth, 0.999);
  let texel = 1.0 / 1024.0;
  var vis = 0.0;
  for (var dy = -1; dy <= 1; dy = dy + 1) {
    for (var dx = -1; dx <= 1; dx = dx + 1) {
      let off = vec2<f32>(f32(dx), f32(dy)) * texel;
      vis += textureSampleCompare(shadowMap, shadowSampler, clamp(uv + off, vec2<f32>(0.0), vec2<f32>(1.0)), depth - 0.0022);
    }
  }
  return mix(1.0, vis / 9.0, inBounds);
}

struct PixelGBufferOut {
  @location(0) colorMask: vec4<f32>,
  @location(1) normDepth: vec4<f32>,
};

fn shade3d(in: VertexOut) -> vec4<f32> {
  let rawAlbedo = textureSample(baseColorTex, baseColorSampler, in.uv).rgb;
  var albedo = rawAlbedo * obj.tint.rgb;
  let customSample = textureSample(customMapTex, baseColorSampler, in.uv);
  // Counter-mirror flag U when left-handed Z-mirroring (obj.model[2][2] < 0) is active
  let flagU = select(customSample.r, 1.0 - customSample.r, obj.model[2][2] < 0.0);
  let flagCol = textureSampleLevel(maskFlagTex, baseColorSampler, vec2<f32>(flagU, 1.0 - customSample.g), 0.0).rgb;
  var shoeMetallic = -1.0; // <0 = not a shoe texel, 0 = matte shoe, 1 = metallic shoe
  if (obj.flags.z < 0.5 && customSample.b > 0.5) {
    // 2-material v2 custom shoe map: Cyan (0,1,1) = primary upper, Magenta (1,0,1) = secondary detail
    let isSec = smoothstep(0.35, 0.65, customSample.r - customSample.g + 0.5);
    let targetCol = mix(obj.shoeTint.rgb, obj.shoeSecondary.rgb, isSec);
    shoeMetallic = mix(obj.shoeTint.a, obj.shoeSecondary.a, isSec);
    let texLuma = dot(rawAlbedo, vec3<f32>(0.299, 0.587, 0.114));
    let shadeDetail = clamp(texLuma / 0.78, 0.30, 1.14);
    albedo = targetCol * shadeDetail;
  } else if (obj.flags.z < 0.5 && customSample.b < 0.1 && (customSample.r > 0.002 || customSample.g > 0.002)) {
    // Multiplicative country flag design on front wire-mesh mask (preserves 3D wire-mesh holes & shading!)
    // On Sabre (obj.flags.w == 1.0), lift dark metallic-silver front mesh to painted-white base while keeping rest of mask silver
    let isSabreFlag = (obj.flags.w > 0.5) && (obj.flags.w < 1.5);
    let maskBase = select(albedo, min(albedo * 1.85 + vec3<f32>(0.06), vec3<f32>(0.96)), isSabreFlag);
    albedo = maskBase * flagCol;
  } else if (obj.flags.z < 0.5 && obj.flags.w > 1.5 && customSample.b > 0.15 && customSample.b < 0.45) {
    // Full-shell painted white wire-mesh mask (e.g. Italy Azzurri blue on side/top white meshes; seals & bib untouched)
    albedo = albedo * flagCol;
  }
  if (obj.flags.z > 0.5 && abs(obj.flags.w) > 0.5 && in.localX > 0.72) {
    // Color the Foil white tip tape (last ~16 cm, FIE t.52) red for P1 (Left) or green for P2 (Right)
    let tapeCol = select(
      vec3<f32>(0.14, 0.84, 0.44), // P2 Right Green
      vec3<f32>(0.94, 0.22, 0.20), // P1 Left Red
      obj.flags.w > 0.0,
    );
    let texLuma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
    albedo = tapeCol * (0.65 + 0.45 * texLuma);
  }
  // Cel-mode guard reflection capture pass (camera.eyePos.w > 1.5):
  // Render reflected objects completely unlit (flat albedo only, no diffuse/shadow/specular lighting).
  if (camera.eyePos.w > 1.5) {
    return vec4<f32>(clamp(albedo * mix(0.28, 1.0, camera.envParams.x), vec3<f32>(0.0), vec3<f32>(1.0)), 0.0);
  }
  let n = normalize(in.worldNormal);
  let v = normalize(camera.eyePos.xyz - in.worldPos);

  // Virtual Curtain overhead 5000K arena lighting + cool Grand Palais rim + reactive LED touch bounce
  let keyDir = normalize(vec3<f32>(0.18, 0.92, 0.35));
  let fillDir = normalize(vec3<f32>(-0.55, 0.40, -0.60));
  let rimDir = normalize(vec3<f32>(0.0, 0.55, -0.85));

  let shadow = sampleSelfShadow(in.worldPos, n);
  let ndlKey = max(dot(n, keyDir), 0.0) * mix(0.28, 1.0, shadow);
  let ndlFill = max(dot(n, fillDir), 0.0);
  let hemi = 0.5 + 0.5 * n.y;

  let overhead = camera.envParams.x;
  let darkMode = 1.0 - overhead;
  let diffuse = albedo * (0.26 + 0.16 * hemi + 0.72 * ndlKey + 0.22 * ndlFill) * mix(0.06, 1.0, overhead);

  // Specular highlight kept ON even when overhead diffuse is OFF to preserve sleek fencer form!
  // When a linear grayscale specular map is bound (specSample.a > 0.5), it drives both specular
  // intensity and glossiness so matte 800N cloth stays velvety while metallic mask mesh & rivets glint.
  let specSample = textureSample(specularTex, baseColorSampler, in.uv);
  let hasSpecMap = specSample.a > 0.5;
  var specMap = specSample.r;
  if (shoeMetallic >= 0.0) {
    // Metallic shoe materials (gold detail, metallic grey upper) get bright glossy specular;
    // matte shoe materials (matte black, matte grey, classic leather) stay cleanly matte.
    let metalSpec = max(specMap, 0.88);
    let matteSpec = min(specMap, 0.16);
    specMap = mix(matteSpec, metalSpec, shoeMetallic);
  }
  let hKey = normalize(keyDir + v);
  var spec = 0.0;
  var specRimBoost = vec3<f32>(0.0);
  if (hasSpecMap) {
    let gloss = smoothstep(0.16, 0.88, specMap);
    // Isolate woven silver metallic lamé on 3D fencers (excludes weapons, shoes, dark mask wire, and matte white cotton)
    let fencerLuma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
    let isLameCloth =
      step(obj.flags.z, 0.5) *
      smoothstep(0.20, 0.30, in.worldPos.y) *
      smoothstep(0.22, 0.34, fencerLuma) *
      smoothstep(0.32, 0.55, specMap);
    let baseShininess = mix(14.0, 96.0, gloss);
    // Broader, more diffused metallic-weave highlight on lamé at 60% specular opacity
    let mappedShininess = mix(baseShininess, mix(10.0, 26.0, gloss), isLameCloth);
    let lameOpacity = mix(1.0, 0.60, isLameCloth);
    let specGain = (specMap * specMap * 1.55 + specMap * 0.18) * smoothstep(0.08, 0.22, specMap) * lameOpacity;
    let specKey = pow(max(dot(n, hKey), 0.0), mappedShininess) * shadow;
    let hFill = normalize(fillDir + v);
    let specFill = pow(max(dot(n, hFill), 0.0), mix(mix(22.0, 72.0, gloss), mix(10.0, 24.0, gloss), isLameCloth)) * 0.16 * gloss;
    let hRim = normalize(rimDir + v);
    let specRim = pow(max(dot(n, hRim), 0.0), mix(mix(32.0, 84.0, gloss), mix(12.0, 28.0, gloss), isLameCloth)) * 0.12 * gloss;
    spec = (specKey + specFill + specRim) * specGain * mix(0.40, 1.0, overhead);
    // Tight, subtle metallic Fresnel edge sheen on wire-mesh mask, rivets, and lamé
    let metalFresnel = pow(1.0 - max(dot(n, v), 0.0), 4.5) * gloss * 0.08 * lameOpacity * mix(0.45, 1.0, overhead);
    specRimBoost = vec3<f32>(0.78, 0.86, 1.0) * metalFresnel;
  } else {
    let shininess = mix(24.0, 72.0, obj.flags.z);
    spec = pow(max(dot(n, hKey), 0.0), shininess) * obj.tint.a * shadow * mix(0.36, 1.0, overhead);
  }

  // Subtle edge-only cool Fresnel rim for silhouette clarity without washing out dark masks
  let fresnel = pow(1.0 - max(dot(n, v), 0.0), 4.2) * obj.flags.y;
  let rimCol = vec3<f32>(0.50, 0.68, 1.0) * fresnel * (0.30 + 0.70 * max(dot(n, rimDir), 0.0)) * mix(0.35, 0.28, overhead);

  // Real reactive touch bounce light from the Left (Red) / Right (Green) podium & desk LEDs
  let bounceUp = clamp(0.45 - 0.55 * n.y, 0.0, 1.0) * (1.0 - smoothstep(0.0, 2.0, in.worldPos.y));
  let leftWeight = smoothstep(2.5, -2.5, in.worldPos.x);
  let rightWeight = smoothstep(-2.5, 2.5, in.worldPos.x);
  let touchBounce =
    camera.p1Light.rgb * camera.p1Light.a * (0.35 + 0.65 * leftWeight) * (0.06 + 0.10 * bounceUp) +
    camera.p2Light.rgb * camera.p2Light.a * (0.35 + 0.65 * rightWeight) * (0.06 + 0.10 * bounceUp);

  // Dim under-fencer uplights when overhead light is OFF
  let dUp1 = length(in.worldPos - vec3<f32>(camera.envParams.z, 0.02, 0.0));
  let dUp2 = length(in.worldPos - vec3<f32>(camera.envParams.w, 0.02, 0.0));
  let underFactor = (exp(-dUp1 * dUp1 * 0.55) + exp(-dUp2 * dUp2 * 0.55)) * clamp(0.55 - 0.65 * n.y, 0.12, 1.0);
  let underGlow = albedo * vec3<f32>(0.20, 0.32, 0.54) * underFactor * darkMode * 0.36;

  // Dim cool-blue ground backlights 10 m behind each end of the piste (X = +-17 m, Y = -0.25 m, Z = 0)
  let b1Pos = vec3<f32>(-17.0, -0.25, 0.0);
  let b2Pos = vec3<f32>( 17.0, -0.25, 0.0);
  let toB1 = b1Pos - in.worldPos;
  let toB2 = b2Pos - in.worldPos;
  let dB1 = dot(toB1, toB1);
  let dB2 = dot(toB2, toB2);
  let lB1 = toB1 * inverseSqrt(max(dB1, 1e-4));
  let lB2 = toB2 * inverseSqrt(max(dB2, 1e-4));
  let fresRim = pow(1.0 - max(dot(n, v), 0.0), 2.2);
  let back1 = exp(-dB1 * 0.0028) * (0.30 * max(dot(n, lB1), 0.0) + 0.70 * fresRim * clamp(0.35 + 0.65 * max(dot(n, lB1), 0.0), 0.0, 1.0));
  let back2 = exp(-dB2 * 0.0028) * (0.30 * max(dot(n, lB2), 0.0) + 0.70 * fresRim * clamp(0.35 + 0.65 * max(dot(n, lB2), 0.0), 0.0, 1.0));
  let backBlueGlow = vec3<f32>(0.18, 0.46, 1.00) * (back1 + back2) * 0.32 * mix(1.0, 0.25, overhead);

  // Sparse light-painting blade trails & spark bursts as subtle dynamic point lights
  var dynLightAcc = vec3<f32>(0.0);
  let dynGain = mix(0.34, 0.06, overhead);
  let numDyn = u32(camera.envParams.y);
  for (var i = 0u; i < 12u; i = i + 1u) {
    if (i >= numDyn) {
      break;
    }
    let lp = camera.dynLightPos[i];
    let lc = camera.dynLightCol[i];
    let toL = lp.xyz - in.worldPos;
    let d2 = dot(toL, toL);
    let atten = max(0.0, 1.0 - d2 * lc.w);
    if (atten > 0.001) {
      let lDir = toL * inverseSqrt(max(d2, 1e-4));
      let ndlDyn = max(dot(n, lDir), 0.0) * 0.80 + 0.20;
      let hDyn = normalize(lDir + v);
      let dynSpecScale = select(1.0, 0.15 + specMap * 2.4, hasSpecMap);
      let specDyn = pow(max(dot(n, hDyn), 0.0), 24.0) * 0.55 * dynSpecScale;
      let power = atten * atten * lp.w * dynGain;
      dynLightAcc += (albedo * ndlDyn + vec3<f32>(specDyn)) * lc.rgb * power;
    }
  }

  let col = diffuse + vec3<f32>(1.0, 0.98, 0.96) * spec + specRimBoost + rimCol + touchBounce + underGlow + backBlueGlow + dynLightAcc;

  // Very shiny polished-metal weapon guard reflections from the 5px-blurred low-res cube camera
  // (isolates silver metallic bell/sabre guards via localX guard zone + high specular map; excludes
  // matte rubber grips, matte blue interior pads, foil tape, and steel blades).
  let inGuardZone =
    smoothstep(-0.185, -0.155, in.localX) * (1.0 - smoothstep(0.058, 0.090, in.localX));
  let maxRgb = max(albedo.r, max(albedo.g, albedo.b));
  let minRgb = min(albedo.r, min(albedo.g, albedo.b));
  let albedoLuma = dot(albedo, vec3<f32>(0.299, 0.587, 0.114));
  let fallbackMetal = smoothstep(0.38, 0.54, albedoLuma) * (1.0 - smoothstep(0.08, 0.16, maxRgb - minRgb));
  let guardMetal = select(fallbackMetal, smoothstep(0.45, 0.72, specMap), hasSpecMap);
  let guardChrome = step(0.5, obj.flags.z) * inGuardZone * guardMetal;

  var finalCol = col;
  if (guardChrome > 0.001) {
    let rDir = reflect(-v, n);
    let gFwd = normalize(in.guardFwd);
    // Only reflect the forward hemisphere in front of the guard (mask out rays & back-faces behind it)
    let forwardHemisphere =
      smoothstep(-0.05, 0.35, dot(rDir, gFwd)) *
      smoothstep(-0.10, 0.25, dot(n, gFwd));
    let envRefl = textureSampleLevel(envCubeTex, envCubeSampler, rDir, 0.0).rgb * forwardHemisphere;
    let ndv = max(dot(n, v), 0.0);
    // Subtle brushed-steel Fresnel (~50% reflection opacity so the silver-grey guard shows through)
    let guardFresnel = mix(0.36, 0.62, pow(1.0 - ndv, 3.8));
    // Crisp high-gloss studio highlights from overhead key, fill, and arena rim lights
    let hFillG = normalize(fillDir + v);
    let hRimG = normalize(rimDir + v);
    let chromeSpec =
      pow(max(dot(n, hKey), 0.0), 180.0) * 2.0 * shadow +
      pow(max(dot(n, hKey), 0.0), 42.0) * 0.36 * shadow +
      pow(max(dot(n, hFillG), 0.0), 110.0) * 0.55 +
      pow(max(dot(n, hRimG), 0.0), 96.0) * 0.45;
    let metalTint = mix(vec3<f32>(0.90, 0.93, 0.98), clamp(albedo * 1.15, vec3<f32>(0.55), vec3<f32>(1.0)), 0.60);
    let envLifted = envRefl * 1.15 + vec3<f32>(0.04, 0.05, 0.07) * (0.45 + 0.55 * max(rDir.y, 0.0)) * forwardHemisphere;
    let shinyGuard =
      diffuse * mix(0.88, 0.62, forwardHemisphere) +
      envLifted * metalTint * guardFresnel * 0.72 * mix(0.75, 1.0, overhead) +
      vec3<f32>(1.0, 0.99, 0.97) * chromeSpec * mix(0.55, 1.0, overhead) +
      touchBounce * 1.4 +
      backBlueGlow * 1.2 +
      dynLightAcc * 1.5;
    finalCol = mix(col, shinyGuard, guardChrome);
  }

  // Soft filmic tone clamp to keep white 800N uniforms crisp without blowing out
  var mapped = finalCol / (finalCol + vec3<f32>(0.45)) * 1.38;
  var saberTag = 0.0;
  // Lightsaber Mode: self-luminous white-hot plasma core + saturated Red/Green blade aura
  // obj.shoeTint.a stores the per-weapon blade-start X cutoff past the bell guard; localR < 0.024 excludes guard rims
  if (obj.flags.z > 0.5 && obj.shoeTint.a > 0.01 && in.localX > obj.shoeTint.a && in.localR < 0.024) {
    let core = pow(max(abs(dot(n, v)), 0.0), 1.25);
    mapped = mix(obj.shoeTint.rgb, vec3<f32>(1.0, 0.99, 0.98), clamp(core * 0.88, 0.0, 0.95));
    saberTag = select(3.0, 2.0, obj.shoeTint.r > obj.shoeTint.g);
  }
  // Hide P1's full mask (wire-mesh + rubber seal + bib/head, strictly centered |localX| < 0.17 so T-pose arms are untouched)
  let isMaskMesh =
    (customSample.b < 0.1 && (customSample.r > 0.002 || customSample.g > 0.002)) ||
    (customSample.b > 0.15 && customSample.b < 0.45);
  let isHeadOrMask = isMaskMesh || (in.localY > 1.44 && abs(in.localX) < 0.17);
  if (obj.flags.x > 1.5 && obj.flags.z < 0.5 && isHeadOrMask) {
    discard;
  }
  return vec4<f32>(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), saberTag);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
  let res = shade3d(in);
  return vec4<f32>(res.rgb, 1.0);
}

@fragment
fn fs_pixel_gbuf(in: VertexOut) -> PixelGBufferOut {
  let res = shade3d(in);
  var out: PixelGBufferOut;
  out.colorMask = vec4<f32>(res.rgb, 1.0);
  out.normDepth = vec4<f32>(0.0, 0.0, 0.0, res.a);
  return out;
}
