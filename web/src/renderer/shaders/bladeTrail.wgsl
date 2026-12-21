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
  @location(2) worldPos: vec3<f32>,
};

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
  var out: VertexOut;
  out.clipPos = camera.viewProj * vec4<f32>(v.pos, 1.0);
  out.uv = v.uv;
  out.color = v.color;
  out.worldPos = v.pos;
  return out;
}

fn fireHash2(p: vec2<f32>) -> f32 {
  let h = dot(p, vec2<f32>(127.1, 311.7));
  return fract(sin(h) * 43758.5453123);
}

fn fireNoise(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = fireHash2(i);
  let b = fireHash2(i + vec2<f32>(1.0, 0.0));
  let c = fireHash2(i + vec2<f32>(0.0, 1.0));
  let d = fireHash2(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fireFbm(p_in: vec2<f32>) -> f32 {
  var p = p_in;
  var sum = 0.0;
  var amp = 0.52;
  // Mild rotation matrix between octaves eliminates grid-aligned artifacts
  let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
  for (var i = 0; i < 4; i = i + 1) {
    sum += amp * fireNoise(p);
    p = rot * p * 2.08 + vec2<f32>(17.3, 9.7);
    amp *= 0.50;
  }
  return sum;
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

  // Fire Ribbon Mode:
  //   uv.y in [2.0, 3.0] -> 3D fluid fire ribbon
  //   uv.y in [4.0, 5.0] -> Cel-shaded Demon-Slayer-styled sumi-e inked anime flame/wind ribbon
  if (in.uv.y >= 1.5) {
    let isCelFire = in.uv.y >= 3.5;
    let vBlade = clamp(in.uv.x, 0.0, 1.0); // 0 = outer blade tip edge, 1 = inner guard-side edge
    let life = clamp(select(in.uv.y - 2.0, in.uv.y - 4.0, isCelFire), 0.0, 1.0);
    let isRedTeam = in.color.r > in.color.g;
    let tAnim = in.color.b * 40.0; // continuous scrolling animation clock

    // Anchor turbulent fluid coordinates to both world position (thermal rise) and swept blade UV
    let baseUv = vec2<f32>(
      in.worldPos.x * 3.4 + in.worldPos.z * 2.1 - life * 4.8,
      vBlade * 4.4 - in.worldPos.y * 2.8 - tAnim * 1.45,
    );
    // 2-stage domain warp creates curling licks of flame & fluid eddies
    let warpQ = vec2<f32>(
      fireFbm(baseUv + vec2<f32>(0.0, tAnim * 0.55)),
      fireFbm(baseUv + vec2<f32>(5.2, 1.3 - tAnim * 0.72)),
    );
    let flameNoise = fireFbm(baseUv * 1.15 + warpQ * 2.15 - vec2<f32>(tAnim * 0.65, tAnim * 1.25));
    let fineWisp = fireNoise(baseUv * 3.6 + warpQ * 3.0 - vec2<f32>(0.0, tAnim * 2.6));

    // Organic flame silhouette: ragged licking outer tip fringe, tapering inner edge, dissolving tail wisps
    let tipFringe = smoothstep(0.0, 0.14, vBlade + (flameNoise - 0.48) * 0.30);
    let innerFade = 1.0 - smoothstep(0.32, 0.98, vBlade + (0.52 - flameNoise) * 0.42);
    let tailDissolve = smoothstep(0.0, 0.45, life + (flameNoise - 0.52) * 0.55);

    // Core heat field: white-hot leading edge cools ~15% faster while colored flame persistence stays unchanged
    let leadHot = smoothstep(0.62, 0.98, life) * (1.0 - smoothstep(0.10, 0.75, vBlade));
    let whiteLifeGate = smoothstep(0.54, 0.92, life);
    let heat = clamp(
      (flameNoise * 0.85 + fineWisp * 0.28) * (0.42 + 0.78 * life) * tipFringe * innerFade + leadHot * 0.58,
      0.0,
      1.35,
    );

    if (isCelFire) {
      // --- Demon Slayer (Ufotable) stylized sumi-e inked cel-banded ribbon ---
      //   P1 (Red):   Hinokami / Flame Breathing — bold hand-drawn curling flame tongues & sumi-e linework
      //   P2 (Green): Wind Breathing (Sanemi)    — staggered, randomly spawning & tapering green wind strokes
      if (isRedTeam) {
        let inkCol = vec3<f32>(0.04, 0.015, 0.02);

        // Wider-radius rotational eddy curl warp so flame tongues form bold sweeping anime flame curls
        let eddyAngle = (warpQ.x - 0.5) * 3.4 + (warpQ.y - 0.5) * 2.2;
        let ca = cos(eddyAngle);
        let sa = sin(eddyAngle);
        let rawCurlUv = vec2<f32>(
          in.worldPos.x * 1.85 - life * 4.2,
          vBlade * 3.8 - in.worldPos.y * 1.45 - tAnim * 1.05,
        );
        let curlUv = vec2<f32>(
          ca * rawCurlUv.x - sa * rawCurlUv.y,
          sa * rawCurlUv.x + ca * rawCurlUv.y,
        ) + (warpQ - vec2<f32>(0.5)) * 1.8;
        let handCurve = fireNoise(curlUv);
        let swirlDetail = fireNoise(curlUv * 2.15 + vec2<f32>(4.7, -tAnim * 1.8));
        let celField = heat * tailDissolve + (handCurve - 0.5) * 0.22 * life + (swirlDetail - 0.5) * 0.11 * life;

        // Hand-drawn variable-weight sumi-e ink outline (slightly thicker on curling flame crests)
        let inkWidth = 0.078 + 0.038 * swirlDetail;
        let outerCut = smoothstep(0.18, 0.215, celField);
        let innerFill = smoothstep(0.18 + inkWidth, 0.215 + inkWidth, celField);
        let outerInk = outerCut * (1.0 - innerFill);

        // Hand-drawn curling flame spiral contours inside the red/orange zones
        let contourA = 1.0 - abs(handCurve * 2.0 - 1.0);
        let contourB = 1.0 - abs(swirlDetail * 2.0 - 1.0);
        let handLines = max(
          smoothstep(0.84, 0.92, contourA) * 0.85,
          smoothstep(0.87, 0.94, contourB) * 0.65,
        ) * innerFill * (1.0 - smoothstep(0.74, 0.98, heat) * whiteLifeGate);

        // Bold 2-tone Demon Slayer anime cel fire (vivid crimson-orange outer flame + flat bright sunlit yellow-cream core)
        let curlHeat = heat + (handCurve - 0.5) * 0.16 + (swirlDetail - 0.5) * 0.08;
        let innerCore = smoothstep(0.46, 0.495, curlHeat);
        let coreEdgeLip = smoothstep(0.43, 0.46, curlHeat) * (1.0 - innerCore);

        let outerRed = vec3<f32>(0.98, 0.20, 0.03); // vivid anime flame red-orange
        let innerYellow = vec3<f32>(1.00, 0.95, 0.48); // bright flat sunlit yellow-cream
        let hotCream = vec3<f32>(1.00, 0.99, 0.92);
        let coreCol = mix(innerYellow, hotCream, smoothstep(0.92, 1.05, heat) * whiteLifeGate * 0.45);
        let celCol = mix(outerRed, coreCol, innerCore);

        // Crisp inked floating ember flecks along the outer flame fringe
        let fleckCell = fireNoise(vec2<f32>(
          in.worldPos.x * 13.0 - tAnim * 1.9,
          in.worldPos.y * 13.0 - tAnim * 3.8 + vBlade * 10.0,
        ));
        let fleckOuter = smoothstep(0.81, 0.84, fleckCell) * (1.0 - smoothstep(0.04, 0.52, vBlade)) * smoothstep(0.06, 0.32, life);
        let fleckInner = smoothstep(0.85, 0.88, fleckCell) * fleckOuter;
        let fleckInk = fleckOuter * (1.0 - fleckInner);
        let fleckFillCol = vec3<f32>(1.00, 0.92, 0.38);

        let inkWeight = clamp(max(max(outerInk, max(handLines * 0.72, coreEdgeLip * 0.35)), fleckInk), 0.0, 1.0);
        let baseFill = mix(celCol, fleckFillCol, fleckInner * (1.0 - innerFill));
        let finalCel = mix(baseFill, inkCol, inkWeight);
        let celAlpha = clamp(in.color.a * max(outerCut, fleckOuter) * 0.98, 0.0, 0.98);
        if (celAlpha < 0.05) {
          discard;
        }
        return vec4<f32>(finalCel, celAlpha);
      } else {
        // --- P2 Wind Breathing (Sanemi-style): staggered green wind strokes that randomly end & respawn at new blade positions ---
        let inkCol = vec3<f32>(0.015, 0.04, 0.025);
        let flowBase = life * 4.8 - in.worldPos.x * 1.35 - tAnim * 1.15;
        let envelope = smoothstep(0.0, 0.08, vBlade) * (1.0 - smoothstep(0.68, 0.99, vBlade));

        var windField = 0.0;
        for (var k = 0; k < 9; k = k + 1) {
          let fk = f32(k);
          // Distinct segment frequency & phase per layer so streaks start/end asynchronously
          let segFreq = 0.72 + 0.23 * fract(fk * 0.618034);
          let segCoord = flowBase * segFreq + fk * 3.71;
          let segId = floor(segCoord);
          let segF = fract(segCoord);

          // Per-segment deterministic random properties (blade spawn pos, start/end span, diagonal drift, thickness)
          let hPos = fireHash2(vec2<f32>(segId, fk * 17.3 + 1.1));
          let hStart = fireHash2(vec2<f32>(segId + 11.0, fk * 23.1 + 3.7));
          let hLen = fireHash2(vec2<f32>(segId + 29.0, fk * 31.7 + 5.3));
          let hDrift = fireHash2(vec2<f32>(segId + 47.0, fk * 41.3 + 7.9));
          let hWave = fireHash2(vec2<f32>(segId + 71.0, fk * 53.9 + 2.3));

          let sStart = 0.03 + hStart * 0.20;
          let sEnd = min(0.97, sStart + 0.46 + hLen * 0.48);
          let segU = clamp((segF - sStart) / max(0.08, sEnd - sStart), 0.0, 1.0);
          let inSpan = select(0.0, 1.0, segF >= sStart && segF <= sEnd);

          // Needle-sharp taper at both ends so streaks whip in & snap out cleanly
          let endTaper = sin(segU * 3.14159265);
          // Random blade spawn position + subtle diagonal sweep & curved whip bend
          let vCenter = 0.08 + 0.74 * hPos
            + (hDrift - 0.5) * 0.28 * (segU - 0.5)
            + sin(segU * 5.2 + hWave * 6.28318) * 0.055;
          let dist = abs(vBlade - vCenter);
          let halfThick = (0.032 + 0.034 * hLen) * endTaper * (0.55 + 0.45 * life);
          let stroke = (halfThick - dist) * 4.2 * inSpan;
          windField = max(windField, stroke);
        }

        let lifeMask = smoothstep(0.04, 0.30, life + (flameNoise - 0.5) * 0.25);
        windField = windField * envelope * lifeMask;

        // Razor-sharp outer sumi-e ink edge around each individual wind stroke
        let outerCut = smoothstep(0.015, 0.042, windField);
        let innerFill = smoothstep(0.062, 0.090, windField);
        let strokeInk = outerCut * (1.0 - innerFill);

        // Crisp 3-tone emerald/lime/white-mint cel bands inside each wind strand
        let coreIntensity = clamp(windField * 3.4 + leadHot * 0.52, 0.0, 1.3);
        let band1 = smoothstep(0.36, 0.42, coreIntensity);
        let band2 = smoothstep(0.84, 0.90, coreIntensity) * whiteLifeGate;
        let g0 = vec3<f32>(0.08, 0.62, 0.22); // deep wind emerald
        let g1 = vec3<f32>(0.24, 0.95, 0.38); // vivid wind green
        let g2 = vec3<f32>(0.88, 1.00, 0.86); // white-mint razor highlight
        let windCol = mix(mix(g0, g1, band1), g2, band2);

        // Tiny jagged black-inked wind flecks / debris scattered along the slash
        let fleckCell = fireNoise(vec2<f32>(
          in.worldPos.x * 15.0 - tAnim * 2.4,
          in.worldPos.y * 15.0 - tAnim * 3.2 + vBlade * 12.0,
        ));
        let fleckOuter = smoothstep(0.85, 0.88, fleckCell) * envelope * smoothstep(0.08, 0.35, life);
        let fleckInner = smoothstep(0.88, 0.91, fleckCell) * fleckOuter;
        let fleckInk = fleckOuter * (1.0 - fleckInner);

        let inkWeight = clamp(max(strokeInk, fleckInk), 0.0, 1.0);
        let baseFill = mix(windCol, vec3<f32>(0.68, 1.00, 0.46), fleckInner * (1.0 - innerFill));
        let finalWind = mix(baseFill, inkCol, inkWeight);
        let windAlpha = clamp(in.color.a * max(outerCut, fleckOuter) * 0.96, 0.0, 0.96);
        if (windAlpha < 0.05) {
          discard;
        }
        return vec4<f32>(finalWind, windAlpha);
      }
    }

    // Thresholded alpha dissolves smoothly into isolated flame tendrils & wisps at tail/outer edge
    let flameMask = smoothstep(0.16, 0.52, heat * tailDissolve);

    // Scattered tiny incandescent embers along the outer fiery fringe
    let emberCell = fireNoise(vec2<f32>(
      in.worldPos.x * 16.0 - tAnim * 2.2,
      in.worldPos.y * 16.0 - tAnim * 4.8 + vBlade * 12.0,
    ));
    let emberMask = smoothstep(0.84, 0.94, emberCell) * (1.0 - smoothstep(0.05, 0.55, vBlade)) * smoothstep(0.05, 0.35, life);

    // Team blackbody-inspired fire ramps (P1 = crimson/orange/molten-gold, P2 = deep-emerald/wildfire-green/lime)
    var fireCol: vec3<f32>;
    if (isRedTeam) {
      let cCool = vec3<f32>(0.55, 0.04, 0.01);
      let cMid = vec3<f32>(1.00, 0.24, 0.02);
      let cHot = vec3<f32>(1.00, 0.76, 0.14);
      let cWhite = vec3<f32>(1.00, 0.98, 0.86);
      let t1 = smoothstep(0.15, 0.48, heat);
      let t2 = smoothstep(0.45, 0.82, heat);
      let t3 = smoothstep(0.82, 1.18, heat) * whiteLifeGate;
      fireCol = mix(mix(mix(cCool, cMid, t1), cHot, t2), cWhite, t3);
    } else {
      let cCool = vec3<f32>(0.01, 0.38, 0.10);
      let cMid = vec3<f32>(0.08, 0.95, 0.30);
      let cHot = vec3<f32>(0.58, 1.00, 0.36);
      let cWhite = vec3<f32>(0.94, 1.00, 0.92);
      let t1 = smoothstep(0.15, 0.48, heat);
      let t2 = smoothstep(0.45, 0.82, heat);
      let t3 = smoothstep(0.82, 1.18, heat) * whiteLifeGate;
      fireCol = mix(mix(mix(cCool, cMid, t1), cHot, t2), cWhite, t3);
    }
    let emberCol = select(vec3<f32>(0.78, 1.0, 0.62), vec3<f32>(1.0, 0.90, 0.45), isRedTeam);
    let finalCol = mix(fireCol * (1.12 + 0.38 * leadHot), emberCol * 1.45, emberMask);
    let alpha = clamp(in.color.a * max(flameMask * 0.94, emberMask * 0.92), 0.0, 0.96);
    if (alpha < 0.008) {
      discard;
    }
    return vec4<f32>(finalCol, alpha);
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
