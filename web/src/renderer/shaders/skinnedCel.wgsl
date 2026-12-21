struct CameraUniform {
  viewProj: mat4x4<f32>,
  lightViewProj: mat4x4<f32>,
  eyePos: vec4<f32>,
  p1Light: vec4<f32>,
  p2Light: vec4<f32>,
  envParams: vec4<f32>,             // x = overheadLight (0..1), y = numDynLights, z = p1X, w = p2X
  dynLightPos: array<vec4<f32>, 12>, // xyz = pos, w = intensity
  dynLightCol: array<vec4<f32>, 12>, // rgb = col, w = invRadiusSq
};

struct ObjectUniform {
  model: mat4x4<f32>,
  tint: vec4<f32>,          // rgb = subtle team tint, a = specular hint
  flags: vec4<f32>,         // x = useSkin, y = rimStrength, z = metallicHint, w = foilTapeTeam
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

struct GBufferOut {
  @location(0) colorMask: vec4<f32>,  // rgb = cel color (lit + 2-tone shadows + 1-tone spec), a = 1.0 foreground mask
  @location(1) normDepth: vec4<f32>,  // rg = octahedral world normal, b = linear distance (m), a = continuous lighting
};

fn encodeOct(n: vec3<f32>) -> vec2<f32> {
  let invL1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-5);
  var p = n.xy * invL1;
  if (n.z < 0.0) {
    let sx = select(-1.0, 1.0, p.x >= 0.0);
    let sy = select(-1.0, 1.0, p.y >= 0.0);
    p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
  }
  return p;
}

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

fn sampleCelSelfShadow(worldPos: vec3<f32>, n: vec3<f32>) -> f32 {
  let lp = camera.lightViewProj * vec4<f32>(worldPos + n * 0.024, 1.0);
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
      vis += textureSampleCompare(shadowMap, shadowSampler, clamp(uv + off, vec2<f32>(0.0), vec2<f32>(1.0)), depth - 0.0024);
    }
  }
  return mix(1.0, vis / 9.0, inBounds);
}

@fragment
fn fs_main(in: VertexOut) -> GBufferOut {
  let rawTex = textureSample(baseColorTex, baseColorSampler, in.uv).rgb;
  let albedo = select(rawTex, vec3<f32>(0.76, 0.80, 0.86), obj.flags.z > 0.5);
  var baseCol = albedo * obj.tint.rgb;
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
    let texLuma = dot(rawTex, vec3<f32>(0.299, 0.587, 0.114));
    let shadeDetail = mix(clamp(texLuma / 0.78, 0.34, 1.12), 1.0, 0.16);
    baseCol = targetCol * shadeDetail;
  } else if (obj.flags.z < 0.5 && customSample.b < 0.1 && (customSample.r > 0.002 || customSample.g > 0.002)) {
    // Multiplicative country flag design on front wire-mesh mask (preserves 3D wire-mesh holes & shading!)
    // On Sabre (obj.flags.w == 1.0), lift dark metallic-silver front mesh to painted-white base while keeping rest of mask silver
    let isSabreFlag = (obj.flags.w > 0.5) && (obj.flags.w < 1.5);
    let maskBase = select(baseCol, min(baseCol * 1.85 + vec3<f32>(0.06), vec3<f32>(0.96)), isSabreFlag);
    baseCol = maskBase * flagCol;
  } else if (obj.flags.z < 0.5 && obj.flags.w > 1.5 && customSample.b > 0.15 && customSample.b < 0.45) {
    // Full-shell painted white wire-mesh mask (e.g. Italy Azzurri blue on side/top white meshes; seals & bib untouched)
    baseCol = baseCol * flagCol;
  }
  if (obj.flags.z > 0.5 && abs(obj.flags.w) > 0.5 && in.localX > 0.72) {
    // Color the Foil tip tape crisp Olympic red (P1 Left) or green (P2 Right)
    baseCol = select(
      vec3<f32>(0.14, 0.84, 0.44), // P2 Right Green
      vec3<f32>(0.94, 0.22, 0.20), // P1 Left Red
      obj.flags.w > 0.0,
    );
  }
  let n = normalize(in.worldNormal);

  // Continuous lighting field (Virtual Curtain overhead 5000K spotlight)
  let keyDir = normalize(vec3<f32>(0.18, 0.92, 0.35));
  let fillDir = normalize(vec3<f32>(-0.55, 0.42, -0.35));
  let viewDir = normalize(camera.eyePos.xyz - in.worldPos);
  let halfVec = normalize(keyDir + viewDir);
  let ndl = dot(n, keyDir);
  let ndh = max(dot(n, halfVec), 0.0);
  let shadow = sampleCelSelfShadow(in.worldPos, n);

  // Keep continuous lighting field (for 1px Laplacian ink lines) free of shadow-map texel staircases
  let contDiffuse = ndl * 0.5 + 0.5;
  let contFill = max(dot(n, fillDir), 0.0) * 0.16;
  let contSpec = pow(ndh, 28.0) * 0.35;
  let contLight = clamp(contDiffuse + contFill + contSpec, 0.0, 1.0);

  // Cel shading: Lit + Two-Tone Shadows (mid-shadow & deep core shadow)
  let shade = ndl * mix(0.28, 1.0, shadow) - (1.0 - shadow) * 0.32;
  let isLit = (shade > 0.10) && (shadow > 0.50);
  let isMidShadow = (shade > -0.24) && (shadow > 0.18);

  var tone = vec3<f32>(0.56, 0.61, 0.75); // Shadow tone 2: cool indigo anime core shadow
  if (isLit) {
    tone = vec3<f32>(1.00, 1.00, 0.99);   // Clean 5000K lit base
  } else if (isMidShadow) {
    tone = vec3<f32>(0.78, 0.81, 0.90);   // Shadow tone 1: cool anime mid-shadow
  }

  // One-tone crisp specular highlight (kept ON even when overhead diffuse is OFF to preserve form!)
  let specSample = textureSample(specularTex, baseColorSampler, in.uv);
  let hasSpecMap = specSample.a > 0.5;
  var specMap = specSample.r;
  if (shoeMetallic >= 0.0) {
    let metalSpec = max(specMap, 0.88);
    let matteSpec = min(specMap, 0.16);
    specMap = mix(matteSpec, metalSpec, shoeMetallic);
  }
  let overhead = camera.envParams.x;
  let specPow = select(select(32.0, 20.0, obj.flags.z > 0.5), mix(40.0, 18.0, specMap), hasSpecMap);
  let specVal = pow(ndh, specPow) * shadow;
  let specMask = select(0.0, smoothstep(0.46, 0.52, specVal), isLit || (overhead < 0.5 && ndl > 0.05));
  let isWeapon = obj.flags.z > 0.5;
  let celFencerSpecOpacity = select(0.40, 1.0, isWeapon);
  let baseSpecStrength = select(0.16, 0.32, isWeapon);
  let specStrength = select(baseSpecStrength, smoothstep(0.22, 0.85, specMap) * 0.58, hasSpecMap) * celFencerSpecOpacity * mix(0.36, 1.0, overhead);

  // Reactive Red / Green / White bounce light from podium edge & referee touch indicators
  let bounceUp = clamp(0.45 - 0.55 * n.y, 0.0, 1.0) * (1.0 - smoothstep(0.0, 2.0, in.worldPos.y));
  let leftWeight = smoothstep(2.5, -2.5, in.worldPos.x);
  let rightWeight = smoothstep(-2.5, 2.5, in.worldPos.x);
  let touchBounce =
    camera.p1Light.rgb * camera.p1Light.a * (0.35 + 0.65 * leftWeight) * (0.06 + 0.10 * bounceUp) +
    camera.p2Light.rgb * camera.p2Light.a * (0.35 + 0.65 * rightWeight) * (0.06 + 0.10 * bounceUp);

  // Dim under-fencer uplights when overhead light is OFF so fencers keep readable silhouette & form
  let darkMode = 1.0 - overhead;
  let dUp1 = length(in.worldPos - vec3<f32>(camera.envParams.z, 0.02, 0.0));
  let dUp2 = length(in.worldPos - vec3<f32>(camera.envParams.w, 0.02, 0.0));
  let underFactor = (exp(-dUp1 * dUp1 * 0.55) + exp(-dUp2 * dUp2 * 0.55)) * clamp(0.55 - 0.65 * n.y, 0.12, 1.0);
  let underGlow = baseCol * vec3<f32>(0.20, 0.32, 0.54) * underFactor * darkMode * 0.34;

  // Dim cool-blue ground backlights 10 m behind each end of the piste (X = +-17 m, Y = -0.25 m, Z = 0)
  // Stays ON when overhead light is OFF for dramatic long-throw rim silhouettes.
  let b1Pos = vec3<f32>(-17.0, -0.25, 0.0);
  let b2Pos = vec3<f32>( 17.0, -0.25, 0.0);
  let toB1 = b1Pos - in.worldPos;
  let toB2 = b2Pos - in.worldPos;
  let dB1 = dot(toB1, toB1);
  let dB2 = dot(toB2, toB2);
  let lB1 = toB1 * inverseSqrt(max(dB1, 1e-4));
  let lB2 = toB2 * inverseSqrt(max(dB2, 1e-4));
  let fresRim = pow(1.0 - max(dot(n, viewDir), 0.0), 2.2);
  let back1 = exp(-dB1 * 0.0028) * (0.30 * max(dot(n, lB1), 0.0) + 0.70 * fresRim * clamp(0.35 + 0.65 * max(dot(n, lB1), 0.0), 0.0, 1.0));
  let back2 = exp(-dB2 * 0.0028) * (0.30 * max(dot(n, lB2), 0.0) + 0.70 * fresRim * clamp(0.35 + 0.65 * max(dot(n, lB2), 0.0), 0.0, 1.0));
  let backBlueGlow = vec3<f32>(0.18, 0.46, 1.00) * (back1 + back2) * 0.32 * mix(1.0, 0.25, overhead);

  // Sparse light-painting blade trails & spark bursts: 2-tone cel-banded + subtle smooth blend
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
      let ndlRaw = max(dot(n, lDir), 0.0);
      let rawIntensity = (ndlRaw * 0.85 + 0.15) * atten * atten * lp.w;
      // Crisp 2-tone anime cel bands (mid-band + bright band) with very subtle smooth shading (18%)
      let celBand =
        smoothstep(0.06, 0.09, rawIntensity) * 0.42 +
        smoothstep(0.24, 0.28, rawIntensity) * 0.58;
      let diffFactor = mix(celBand, rawIntensity, 0.18);

      let hDyn = normalize(lDir + viewDir);
      let specRaw = pow(max(dot(n, hDyn), 0.0), 18.0) * atten * atten * lp.w;
      let specCel = smoothstep(0.18, 0.22, specRaw) * 0.48;
      let specFactor = mix(specCel, specRaw * 0.45, 0.18);

      dynLightAcc += (baseCol * diffFactor + vec3<f32>(specFactor)) * lc.rgb * dynGain;
    }
  }

  let baseTone = tone * mix(0.06, 1.0, overhead);
  var celColor = clamp(
    baseCol * baseTone + vec3<f32>(1.0, 1.0, 0.98) * (specMask * specStrength) + touchBounce + underGlow + backBlueGlow + dynLightAcc,
    vec3<f32>(0.0),
    vec3<f32>(1.0),
  );

  // Low-res cel weapon guard reflection:
  // Reflected objects are captured unlit (flat colors in envCubeTex, forward hemisphere only),
  // while the metallic guard surface itself reflects studio & dynamic light sources crisply.
  let inGuardZone =
    smoothstep(-0.185, -0.155, in.localX) * (1.0 - smoothstep(0.058, 0.090, in.localX));
  let guardMetal = select(1.0, smoothstep(0.45, 0.72, specMap), hasSpecMap);
  let guardChrome = step(0.5, obj.flags.z) * inGuardZone * guardMetal;
  let rDir = reflect(-viewDir, n);
  let envCubeSample = textureSampleLevel(envCubeTex, envCubeSampler, rDir, 0.0).rgb;
  if (guardChrome > 0.001) {
    let gFwd = normalize(in.guardFwd);
    let forwardHemisphere =
      smoothstep(-0.05, 0.35, dot(rDir, gFwd)) *
      smoothstep(-0.10, 0.25, dot(n, gFwd));
    let envRefl = envCubeSample * forwardHemisphere;
    let ndv = max(dot(n, viewDir), 0.0);
    let guardFresnel = mix(0.32, 0.58, pow(1.0 - ndv, 3.4));
    // Crisp light-source reflections directly on the metallic guard surface (overhead key, fill, rim)
    let rimDir = normalize(vec3<f32>(0.0, 0.55, -0.85));
    let hFillG = normalize(fillDir + viewDir);
    let hRimG = normalize(rimDir + viewDir);
    let keyGlint = pow(ndh, 140.0) * 1.55 * shadow + smoothstep(0.44, 0.52, pow(ndh, 34.0) * shadow) * 0.38;
    let fillGlint = pow(max(dot(n, hFillG), 0.0), 96.0) * 0.52;
    let rimGlint = pow(max(dot(n, hRimG), 0.0), 84.0) * 0.44;
    let lightRefl = vec3<f32>(1.0, 0.99, 0.97) * (keyGlint + fillGlint + rimGlint) * mix(0.55, 1.0, overhead);
    let metalTint = vec3<f32>(0.86, 0.90, 0.96);
    let celGuard = clamp(
      baseCol * baseTone * mix(0.90, 0.64, forwardHemisphere) +
      envRefl * metalTint * guardFresnel * 0.74 * mix(0.75, 1.0, overhead) +
      lightRefl +
      touchBounce * 1.35 +
      backBlueGlow * 1.25 +
      dynLightAcc * 1.45,
      vec3<f32>(0.0),
      vec3<f32>(1.0),
    );
    celColor = mix(celColor, celGuard, guardChrome);
  }
  var finalContLight = contLight;
  // Lightsaber Mode: self-luminous white-hot plasma core + saturated Red/Green blade aura
  // obj.shoeTint.a stores the per-weapon blade-start X cutoff past the bell guard; localR < 0.024 excludes guard rims
  if (obj.flags.z > 0.5 && obj.shoeTint.a > 0.01 && in.localX > obj.shoeTint.a && in.localR < 0.024) {
    let core = pow(max(abs(dot(n, viewDir)), 0.0), 1.25);
    celColor = mix(obj.shoeTint.rgb, vec3<f32>(1.0, 0.99, 0.98), clamp(core * 0.88, 0.0, 0.95));
    // Tag saber blade in normDepth.a (rgba16float): 2.0 = P1 Red blade, 3.0 = P2 Green blade
    finalContLight = select(3.0, 2.0, obj.shoeTint.r > obj.shoeTint.g);
  } else if (obj.flags.z > 0.5 && obj.shoeTint.a < -0.01 && in.localX > -obj.shoeTint.a && in.localR < 0.026) {
    // Tag regular weapon blade in normDepth.a = -1.0 so celOutline skips edge detection strokes on blades
    finalContLight = -1.0;
  }
  let linearDist = distance(camera.eyePos.xyz, in.worldPos);

  // Hide P1's full mask (wire-mesh + rubber seal + bib/head, strictly centered |localX| < 0.17 so T-pose arms are untouched)
  let isMaskMesh =
    (customSample.b < 0.1 && (customSample.r > 0.002 || customSample.g > 0.002)) ||
    (customSample.b > 0.15 && customSample.b < 0.45);
  let isHeadOrMask = isMaskMesh || (in.localY > 1.44 && abs(in.localX) < 0.17);
  if (obj.flags.x > 1.5 && obj.flags.z < 0.5 && isHeadOrMask) {
    discard;
  }
  var out: GBufferOut;
  out.colorMask = vec4<f32>(celColor, 1.0);
  out.normDepth = vec4<f32>(encodeOct(n), linearDist, finalContLight);
  return out;
}
