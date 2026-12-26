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
@group(0) @binding(1) var shadowMap: texture_depth_2d;
@group(0) @binding(2) var shadowSampler: sampler_comparison;
@group(0) @binding(3) var envCubeTex: texture_cube<f32>;
@group(0) @binding(4) var envCubeSampler: sampler;
@group(0) @binding(5) var pisteReflTex: texture_2d<f32>;

struct VertexOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) isPodium: f32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VertexOut {
  // 0..5: Outer reflective navy competition floor at Y = -0.28 m
  // 6..11: Raised finals podium top deck (16.8m x 2.8m) at Y = 0.0 m
  var verts = array<vec3<f32>, 12>(
    vec3<f32>(-28.0, -0.28, -24.0),
    vec3<f32>( 28.0, -0.28, -24.0),
    vec3<f32>( 28.0, -0.28,  24.0),
    vec3<f32>(-28.0, -0.28, -24.0),
    vec3<f32>( 28.0, -0.28,  24.0),
    vec3<f32>(-28.0, -0.28,  24.0),

    vec3<f32>(-8.4, 0.0, -1.4),
    vec3<f32>( 8.4, 0.0, -1.4),
    vec3<f32>( 8.4, 0.0,  1.4),
    vec3<f32>(-8.4, 0.0, -1.4),
    vec3<f32>( 8.4, 0.0,  1.4),
    vec3<f32>(-8.4, 0.0,  1.4),
  );
  let wp = verts[vid];
  var out: VertexOut;
  out.clipPos = camera.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.isPodium = select(0.0, 1.0, vid >= 6u);
  return out;
}

fn sampleShadowPCF(worldPos: vec3<f32>) -> f32 {
  let lp = camera.lightViewProj * vec4<f32>(worldPos + vec3<f32>(0.0, 0.008, 0.0), 1.0);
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
  let shadow = sampleShadowPCF(in.worldPos);
  let viewDir = normalize(camera.eyePos.xyz - in.worldPos);

  // Rectangular "Virtual Curtain" overhead spotlight pool aligned to the 14m x 2.2m piste
  let rectDx = max(0.0, ax - 7.4);
  let rectDz = max(0.0, az - 1.35);
  let rectDist = length(vec2<f32>(rectDx * 0.28, rectDz * 0.42));
  let virtualCurtain = exp(-rectDist * rectDist * 1.45);

  // Reactive edge LED light colors (subtle Olympic blue idle -> vivid Red / Green / White on touch)
  let overhead = camera.envParams.x;
  let darkMode = 1.0 - overhead;
  let idleLed = vec3<f32>(0.12, 0.34, 0.62);
  let ledLCol = mix(idleLed, camera.p1Light.rgb, clamp(camera.p1Light.a, 0.0, 1.0));
  let ledRCol = mix(idleLed, camera.p2Light.rgb, clamp(camera.p2Light.a, 0.0, 1.0));
  let ledLInt = mix(0.09, 0.52, clamp(camera.p1Light.a, 0.0, 1.0));
  let ledRInt = mix(0.09, 0.52, clamp(camera.p2Light.a, 0.0, 1.0));

  // Sparse light-painting blade trails & sparks illuminating the piste & reflective floor
  // In cel3d mode (camera.eyePos.w > 0.5), quantize into 2-tone cel pools + subtle smooth falloff.
  let isCelMode = camera.eyePos.w > 0.5;
  var dynFloorLight = vec3<f32>(0.0);
  let dynGain = mix(0.32, 0.05, overhead);
  let numDyn = u32(camera.envParams.y);
  for (var i = 0u; i < 12u; i = i + 1u) {
    if (i >= numDyn) {
      break;
    }
    let lp = camera.dynLightPos[i];
    let lc = camera.dynLightCol[i];
    let toL = lp.xyz - in.worldPos;
    let d2 = dot(toL, toL);
    let atten = max(0.0, 1.0 - d2 * (lc.w * 0.65));
    if (atten > 0.001) {
      let lDir = toL * inverseSqrt(max(d2, 1e-4));
      let ndl = max(lDir.y, 0.08);
      let hDyn = normalize(lDir + viewDir);
      let specRaw = pow(max(hDyn.y, 0.0), 22.0) * 0.55;
      let smoothVal = (ndl * 0.42 + specRaw) * atten * atten * lp.w;
      if (isCelMode) {
        let celPool =
          smoothstep(0.045, 0.070, smoothVal) * 0.38 +
          smoothstep(0.16, 0.195, smoothVal) * 0.62;
        let celVal = mix(celPool * 0.55, smoothVal, 0.18);
        dynFloorLight += lc.rgb * celVal * dynGain;
      } else {
        dynFloorLight += lc.rgb * smoothVal * dynGain;
      }
    }
  }

  // --- A. Outer Reflective Deep-Navy Competition Floor (Y = -0.28 m) ---
  if (in.isPodium < 0.5) {
    let deepArena = vec3<f32>(0.014, 0.022, 0.052);
    let midNavy = vec3<f32>(0.038, 0.088, 0.195);
    let spotNavy = vec3<f32>(0.068, 0.145, 0.295);
    var floorCol = mix(deepArena, midNavy, smoothstep(0.02, 0.55, virtualCurtain));
    floorCol = mix(floorCol, spotNavy, virtualCurtain * 0.65) * mix(0.14, 1.0, overhead);

    // Glossy Fresnel reflection of the moody Grand Palais indigo/violet ceiling & overhead lights
    let fres = pow(1.0 - max(viewDir.y, 0.0), 3.2);
    let envRefl = mix(vec3<f32>(0.05, 0.07, 0.16), vec3<f32>(0.14, 0.11, 0.28), smoothstep(0.2, 0.9, fres));
    floorCol += envRefl * fres * (0.28 + 0.35 * virtualCurtain) * mix(0.22, 1.0, overhead);

    // Crisp specular reflection & real bounce light from Left & Right podium edge LED strips!
    let dFrontZ = max(0.0, az - 1.40);
    let leftSpanX = max(0.0, max(-7.6 - x, x + 0.03));
    let rightSpanX = max(0.0, max(0.03 - x, x - 7.6));

    // Tight bright reflection directly under the LED bar + wide soft color wash on the glossy floor
    let tightL = exp(-dFrontZ * 2.1) * exp(-leftSpanX * 1.4);
    let wideL  = exp(-dFrontZ * 0.42) * exp(-leftSpanX * 0.45);
    let tightR = exp(-dFrontZ * 2.1) * exp(-rightSpanX * 1.4);
    let wideR  = exp(-dFrontZ * 0.42) * exp(-rightSpanX * 0.45);

    let reflBoost = 0.65 + 0.75 * fres;
    floorCol += ledLCol * (tightL * 0.52 + wideL * 0.19) * ledLInt * reflBoost;
    floorCol += ledRCol * (tightR * 0.52 + wideR * 0.19) * ledRInt * reflBoost;
    floorCol += dynFloorLight * (0.45 + 0.55 * fres);

    // Dim cool-blue/UV ground floodlights behind each end of the piste + warm gold / blacklight purple Grand Palais floor bounce
    let backPool1 = exp(-(pow(x + 17.0, 2.0) * 0.012 + z * z * 0.045));
    let backPool2 = exp(-(pow(x - 17.0, 2.0) * 0.012 + z * z * 0.045));
    let endFloodCol = mix(vec3<f32>(0.24, 0.14, 0.78), vec3<f32>(0.92, 0.68, 0.30), overhead);
    floorCol += endFloodCol * (backPool1 + backPool2) * (0.12 + 0.14 * fres) * mix(0.75, 0.28, overhead);

    // Subtle soft podium ambient occlusion right against the skirting
    let skirtAo = smoothstep(0.0, 0.35, max(max(0.0, ax - 8.4), max(0.0, az - 1.4)));
    floorCol *= mix(0.58, 1.0, skirtAo);

    // Subtle distant Grand Palais column uplight reflection across the glossy arena floor (Z < -4m)
    let distantWash = smoothstep(-3.2, -13.0, z) * (0.45 + 0.55 * fres);
    let washCol = mix(vec3<f32>(0.24, 0.10, 0.62), vec3<f32>(0.68, 0.46, 0.18), overhead);
    floorCol += washCol * distantWash * mix(0.11, 0.09, overhead);

    return vec4<f32>(clamp(floorCol, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  // --- B. Raised Finals Podium Top Deck (Y = 0.0 m) ---
  // Dark matte stage apron surrounding the 14.0m x 1.80m brushed metallic piste
  var apronCol = vec3<f32>(0.055, 0.070, 0.105) * (0.72 + 0.40 * virtualCurtain);
  let apronRefl = pow(1.0 - max(viewDir.y, 0.0), 3.0) * 0.06;
  apronCol += vec3<f32>(0.22, 0.32, 0.48) * apronRefl;
  apronCol *= mix(0.45, 1.0, shadow);

  // Subtle grazing bounce from the podium's own edge LEDs onto the apron rim
  let edgeProx = smoothstep(0.95, 1.40, az);
  let leftApron = smoothstep(0.25, -0.35, x);
  let rightApron = smoothstep(-0.25, 0.35, x);
  apronCol += ledLCol * edgeProx * leftApron * ledLInt * 0.08;
  apronCol += ledRCol * edgeProx * rightApron * ledRInt * 0.08;

  // Solid Metallic Grey Regulation Piste (14.0m x 1.80m: X in [-7, 7], Z in [-0.90, 0.90])
  let inPisteX = 1.0 - smoothstep(7.0 - fwX, 7.0 + fwX, ax);
  let inPisteZ = 1.0 - smoothstep(0.90 - fwZ, 0.90 + fwZ, az);
  let inPiste = inPisteX * inPisteZ;

  // Brushed anodized aluminum with elongated overhead linear spotlight specular
  let brush = sin(z * 150.0) * 0.011 + sin(x * 16.0) * 0.005;
  let keyDir = normalize(vec3<f32>(0.18, 0.92, 0.35));
  let halfVec = normalize(viewDir + keyDir);
  // Elongated specular along X to evoke the overhead Virtual Curtain linear light bar
  let anisoSpec = pow(max(halfVec.y, 0.0), 22.0) * (0.14 + 0.08 * exp(-az * az * 1.8)) * shadow;

  var pisteCol = vec3<f32>(0.50, 0.53, 0.57) + vec3<f32>(brush);

  // Subtle crimson warning-zone tint in the last 2 meters (|x| in [5.0, 7.0])
  let inWarnZone = smoothstep(4.99, 5.01, ax);
  pisteCol = mix(pisteCol, vec3<f32>(0.58, 0.37, 0.39), inWarnZone * 0.44);

  // Regulation markings (anti-aliased via uniform fwX / fwZ):
  // 1. Center line (x = 0): crisp white
  let mCenter = aaLine(ax, 0.024, fwX);
  pisteCol = mix(pisteCol, vec3<f32>(0.96, 0.98, 1.00), mCenter);

  // 2. En-garde lines (x = +-2.0m): vivid cyan-blue
  let mEnGarde = aaLine(abs(ax - 2.0), 0.026, fwX);
  pisteCol = mix(pisteCol, vec3<f32>(0.22, 0.80, 0.98), mEnGarde);

  // 3. Warning lines (x = +-5.0m): vivid FIE amber-yellow
  let mWarn = aaLine(abs(ax - 5.0), 0.032, fwX);
  pisteCol = mix(pisteCol, vec3<f32>(0.98, 0.78, 0.16), mWarn);

  // 4. End boundary lines (x = +-7.0m): bold crimson red
  let mEnd = aaLine(abs(ax - 7.0), 0.048, fwX);
  pisteCol = mix(pisteCol, vec3<f32>(0.92, 0.22, 0.22), mEnd);

  // 5. Side boundary lines (z = +-0.90m): crisp bright metallic trim
  let mSide = aaLine(abs(az - 0.90), 0.028, fwZ);
  pisteCol = mix(pisteCol, vec3<f32>(0.88, 0.92, 0.98), mSide);

  // Cel-mode guard reflection capture pass (camera.eyePos.w > 1.5): flat unlit piste & apron
  if (camera.eyePos.w > 1.5) {
    let flatFloor = mix(apronCol, pisteCol, inPiste) * mix(0.25, 1.0, overhead);
    return vec4<f32>(clamp(flatFloor, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
  }

  // Bright 5000K Virtual Curtain spotlight + crisp cast shadow + reactive Red/Green touch wash
  // Overhead specular stays ON even when overhead diffuse is OFF, plus dim under-fencer pools & trail/spark light!
  let pisteShade = mix(0.42, 1.06, shadow) * (0.86 + 0.18 * virtualCurtain) * mix(0.09, 1.0, overhead);
  let f1Pool = exp(-(pow(x - camera.envParams.z, 2.0) + z * z * 2.2) * 1.4);
  let f2Pool = exp(-(pow(x - camera.envParams.w, 2.0) + z * z * 2.2) * 1.4);
  let underPisteGlow = vec3<f32>(0.14, 0.24, 0.42) * (f1Pool + f2Pool) * darkMode * 0.18;
  let backPiste1 = exp(-(pow(x + 17.0, 2.0) * 0.008 + z * z * 0.18));
  let backPiste2 = exp(-(pow(x - 17.0, 2.0) * 0.008 + z * z * 0.18));
  let backPisteGlow = vec3<f32>(0.12, 0.34, 0.86) * (backPiste1 + backPiste2) * 0.15 * mix(1.0, 0.25, overhead);
  pisteCol = pisteCol * pisteShade + vec3<f32>(0.96, 0.98, 1.0) * anisoSpec * mix(0.32, 1.0, overhead) + underPisteGlow + backPisteGlow + dynFloorLight * 0.70;
  pisteCol += camera.p1Light.rgb * camera.p1Light.a * leftApron * 0.07;
  pisteCol += camera.p2Light.rgb * camera.p2Light.a * rightApron * 0.07;

  // 25%-opacity 9px-blurred planar reflection of the fencers, weapons & arena on the brushed piste
  let clipP = camera.viewProj * vec4<f32>(in.worldPos, 1.0);
  let ndcP = clipP.xy / max(clipP.w, 1e-4);
  let reflUv = clamp(vec2<f32>(ndcP.x * 0.5 + 0.5, 0.5 - ndcP.y * 0.5), vec2<f32>(0.0), vec2<f32>(1.0));
  let pistePlanarRefl = textureSampleLevel(pisteReflTex, envCubeSampler, reflUv, 0.0).rgb;
  pisteCol = mix(pisteCol, pistePlanarRefl, 0.25);

  let finalCol = mix(apronCol * mix(0.25, 1.0, overhead) + dynFloorLight * 0.35, pisteCol, inPiste);
  return vec4<f32>(clamp(finalCol, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
