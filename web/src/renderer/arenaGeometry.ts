/**
 * Procedural 3D geometry builders for the Olympic Finals Arena (Paris Grand Palais Nocturne):
 *  - Chamfered raised finals podium skirting + brushed-aluminum trim + split Left/Right edge LEDs
 *  - Centered Referee & Video-Replay (Révision Vidéo) Desk with dual monitors & Favero-style scoring box
 *  - Low-profile A-frame piste-end repeater light bars (NO floor reels or body cords)
 *  - Midground dark-navy broadcast perimeter barriers with subtle gold trim
 *  - High-elevation overhead black aluminum truss lighting frame (above Side camera; visible in 3/4, 1P, Orbit)
 *  - Volumetric spotlight cones descending onto the 14 m strip
 *  - UV-mapped live 7-segment score & clock faceplate quads for the scoring machine
 *  - Curved 360° backdrop cylinder for the Grand Palais architectural texture
 */

/**
 * Vertex layout for arena props: `[x, y, z, nx, ny, nz, r, g, b, emissiveTag]` (10 floats / 40 bytes).
 * `emissiveTag`:
 *   0.0 = matte/metallic shaded geometry (podium skirting, desk body, truss, barriers)
 *   1.0 = P1 (Left) reactive LED (idle Olympic blue -> touch Red / Off-Target White)
 *   2.0 = P2 (Right) reactive LED (idle Olympic blue -> touch Green / Off-Target White)
 *   3.0 = subtle neutral/gold/monitor emissive accent
 */
export function buildArenaPropsMesh(): { data: Float32Array; vertexCount: number } {
  const verts: number[] = [];

  const pushTri = (
    a: [number, number, number],
    b: [number, number, number],
    c: [number, number, number],
    n: [number, number, number],
    col: [number, number, number],
    tag: number,
  ) => {
    verts.push(a[0], a[1], a[2], n[0], n[1], n[2], col[0], col[1], col[2], tag);
    verts.push(b[0], b[1], b[2], n[0], n[1], n[2], col[0], col[1], col[2], tag);
    verts.push(c[0], c[1], c[2], n[0], n[1], n[2], col[0], col[1], col[2], tag);
  };

  const pushQuad = (
    a: [number, number, number],
    b: [number, number, number],
    c: [number, number, number],
    d: [number, number, number],
    n: [number, number, number],
    col: [number, number, number],
    tag: number,
  ) => {
    pushTri(a, b, c, n, col, tag);
    pushTri(a, c, d, n, col, tag);
  };

  const pushBox = (
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
    col: [number, number, number],
    tag: number = 0.0,
  ) => {
    // +Z front
    pushQuad([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1], col, tag);
    // -Z back
    pushQuad([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], [0, 0, -1], col, tag);
    // +Y top
    pushQuad([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [x0, y1, z0], [0, 1, 0], col, tag);
    // -Y bottom
    pushQuad([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1], [0, -1, 0], col, tag);
    // -X left
    pushQuad([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], [-1, 0, 0], col, tag);
    // +X right
    pushQuad([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [1, 0, 0], col, tag);
  };

  const floorY = -0.28;
  const podiumHalfX = 8.4;
  const podiumHalfZ = 1.4;
  const darkStage: [number, number, number] = [0.055, 0.072, 0.11];
  const brushedAlum: [number, number, number] = [0.22, 0.255, 0.31];
  const darkAnodized: [number, number, number] = [0.042, 0.050, 0.068];
  const goldTrim: [number, number, number] = [0.68, 0.52, 0.24];
  const ledPlaceholder: [number, number, number] = [1.0, 1.0, 1.0];

  // ─── 1. Upgraded Raised Finals Podium Fascia ───────────────────────────────
  // Main structural perimeter walls
  pushBox(-podiumHalfX, floorY, podiumHalfZ - 0.14, podiumHalfX, -0.004, podiumHalfZ, darkStage, 0.0);
  pushBox(-podiumHalfX, floorY, -podiumHalfZ, podiumHalfX, -0.004, -podiumHalfZ + 0.14, darkStage, 0.0);
  pushBox(-podiumHalfX, floorY, -podiumHalfZ, -podiumHalfX + 0.14, -0.004, podiumHalfZ, darkStage, 0.0);
  pushBox(podiumHalfX - 0.14, floorY, -podiumHalfZ, podiumHalfX, -0.004, podiumHalfZ, darkStage, 0.0);

  // Brushed aluminum upper bezel rim around all 4 sides
  pushBox(-podiumHalfX - 0.025, -0.036, podiumHalfZ - 0.01, podiumHalfX + 0.025, -0.002, podiumHalfZ + 0.024, brushedAlum, 0.0);
  pushBox(-podiumHalfX - 0.025, -0.036, -podiumHalfZ - 0.024, podiumHalfX + 0.025, -0.002, -podiumHalfZ + 0.01, brushedAlum, 0.0);
  pushBox(-podiumHalfX - 0.025, -0.036, -podiumHalfZ - 0.024, -podiumHalfX + 0.01, -0.002, podiumHalfZ + 0.024, brushedAlum, 0.0);
  pushBox(podiumHalfX - 0.01, -0.036, -podiumHalfZ - 0.024, podiumHalfX + 0.025, -0.002, podiumHalfZ + 0.024, brushedAlum, 0.0);

  // Subtle dark lower plinth kick-plate + thin gold architectural accent line
  pushBox(-podiumHalfX - 0.04, floorY, podiumHalfZ - 0.02, podiumHalfX + 0.04, floorY + 0.05, podiumHalfZ + 0.035, darkAnodized, 0.0);
  pushBox(-podiumHalfX - 0.04, floorY, -podiumHalfZ - 0.035, podiumHalfX + 0.04, floorY + 0.05, -podiumHalfZ + 0.02, darkAnodized, 0.0);
  pushBox(-podiumHalfX, -0.055, podiumHalfZ, podiumHalfX, -0.045, podiumHalfZ + 0.012, goldTrim, 0.0);
  pushBox(-podiumHalfX, -0.055, -podiumHalfZ - 0.012, podiumHalfX, -0.045, -podiumHalfZ, goldTrim, 0.0);

  // Recessed LED diffuser channel frame + Split Left/Right reactive LED strips
  const ledY0 = -0.172;
  const ledY1 = -0.122;
  pushBox(-7.68, ledY0 - 0.014, podiumHalfZ, 7.68, ledY1 + 0.014, podiumHalfZ + 0.014, darkAnodized, 0.0);
  pushBox(-7.68, ledY0 - 0.014, -podiumHalfZ - 0.014, 7.68, ledY1 + 0.014, -podiumHalfZ, darkAnodized, 0.0);

  pushBox(-7.62, ledY0, podiumHalfZ + 0.004, -0.035, ledY1, podiumHalfZ + 0.028, ledPlaceholder, 1.0);
  pushBox(0.035, ledY0, podiumHalfZ + 0.004, 7.62, ledY1, podiumHalfZ + 0.028, ledPlaceholder, 2.0);
  pushBox(-7.62, ledY0, -podiumHalfZ - 0.028, -0.035, ledY1, -podiumHalfZ - 0.004, ledPlaceholder, 1.0);
  pushBox(0.035, ledY0, -podiumHalfZ - 0.028, 7.62, ledY1, -podiumHalfZ - 0.004, ledPlaceholder, 2.0);
  // Center divider notch
  pushBox(-0.035, ledY0, podiumHalfZ, 0.035, ledY1, podiumHalfZ + 0.026, [0.42, 0.48, 0.58], 3.0);

  // End-of-podium subtle stepped access ledges
  for (const sx of [-1, 1]) {
    const xBase = sx * podiumHalfX;
    const x0 = sx < 0 ? xBase - 0.28 : xBase;
    const x1 = sx < 0 ? xBase : xBase + 0.28;
    pushBox(x0, floorY, -0.95, x1, floorY + 0.13, 0.95, darkStage, 0.0);
    pushBox(x0, floorY + 0.13, -0.95, x1, floorY + 0.145, 0.95, brushedAlum, 0.0);
  }

  // ─── 2. Centered Referee & Révision Vidéo Desk + Favero-Style Scoring Box ──
  const deskZ0 = -2.84;
  const deskZ1 = -2.10;
  const deskTopY = 0.56;
  const deskBody: [number, number, number] = [0.062, 0.080, 0.118];

  // Wider architectural technical desk pedestal + cantilevered aluminum top + gold fascia strip
  pushBox(-1.32, floorY, deskZ0, 1.32, deskTopY - 0.045, deskZ1, deskBody, 0.0);
  pushBox(-1.38, deskTopY - 0.045, deskZ0 - 0.03, 1.38, deskTopY, deskZ1 + 0.05, brushedAlum, 0.0);
  pushBox(-1.30, deskTopY - 0.13, deskZ1 - 0.005, 1.30, deskTopY - 0.112, deskZ1 + 0.015, goldTrim, 0.0);
  // Subtle under-desk modesty plinth
  pushBox(-1.24, floorY, deskZ1 - 0.02, 1.24, floorY + 0.06, deskZ1 + 0.03, darkAnodized, 0.0);

  // Main Favero-style Matte-Black Scoring Machine Housing (centered on desk)
  // Slightly wider & taller so the live 7-segment score + clock + Red/Green/White lamps read crisply
  const boxHalfX = 0.64;
  const boxY0 = deskTopY + 0.02;
  const boxY1 = deskTopY + 0.40;
  const boxZBack = -2.56;
  const boxZFront = -2.20;

  // Rubberized riser base under scoring machine
  pushBox(-0.52, deskTopY, boxZBack + 0.05, 0.52, boxY0, boxZFront - 0.04, darkAnodized, 0.0);
  // Main matte-black metal chassis
  pushBox(-boxHalfX, boxY0, boxZBack, boxHalfX, boxY1, boxZFront, darkAnodized, 0.0);
  // Brushed aluminum top & side bevel trim on the scoring machine
  pushBox(-boxHalfX - 0.012, boxY1 - 0.018, boxZBack - 0.006, boxHalfX + 0.012, boxY1 + 0.008, boxZFront + 0.012, brushedAlum, 0.0);
  pushBox(-boxHalfX - 0.012, boxY0, boxZBack - 0.006, -boxHalfX + 0.006, boxY1, boxZFront + 0.012, brushedAlum, 0.0);
  pushBox(boxHalfX - 0.006, boxY0, boxZBack - 0.006, boxHalfX + 0.012, boxY1, boxZFront + 0.012, brushedAlum, 0.0);
  pushBox(-boxHalfX - 0.012, boxY0 - 0.006, boxZBack - 0.006, boxHalfX + 0.012, boxY0 + 0.014, boxZFront + 0.012, brushedAlum, 0.0);

  // Dual Tilted Révision Vidéo Referee Review Monitors flanking the scoring machine
  for (const sx of [-1, 1]) {
    const mx = sx * 0.98;
    const mStandZ = -2.42;
    // Monitor base + stem
    pushBox(mx - 0.10, deskTopY, mStandZ - 0.08, mx + 0.10, deskTopY + 0.022, mStandZ + 0.08, darkAnodized, 0.0);
    pushBox(mx - 0.024, deskTopY + 0.02, mStandZ - 0.022, mx + 0.024, deskTopY + 0.14, mStandZ + 0.022, brushedAlum, 0.0);
    // Monitor bezel housing
    pushBox(mx - 0.21, deskTopY + 0.11, mStandZ - 0.015, mx + 0.21, deskTopY + 0.36, mStandZ + 0.032, darkAnodized, 0.0);
    // Subtle glowing dark-blue broadcast review screen (front & back glow accent)
    pushBox(mx - 0.19, deskTopY + 0.13, mStandZ + 0.030, mx + 0.19, deskTopY + 0.34, mStandZ + 0.038, [0.16, 0.32, 0.56], 3.0);
    // Tiny status LED on monitor chin
    pushBox(mx + 0.13, deskTopY + 0.115, mStandZ + 0.032, mx + 0.16, deskTopY + 0.123, mStandZ + 0.038, [0.85, 0.68, 0.28], 3.0);
  }

  // ─── 3. Low-Profile Piste-End A-Frame Floor Repeaters (No Reels/Cords!) ───
  for (const sx of [-1, 1]) {
    const rx = sx * 7.88;
    const rz = -1.04;
    const rw = 0.26;
    const rh = 0.22;
    // Matte-black angled repeater chassis sitting cleanly on the podium apron
    pushBox(rx - rw, 0.0, rz - 0.11, rx + rw, rh, rz + 0.11, darkAnodized, 0.0);
    pushBox(rx - rw - 0.008, rh - 0.016, rz - 0.115, rx + rw + 0.008, rh + 0.006, rz + 0.115, brushedAlum, 0.0);
    // Split Left (P1 Red) / Right (P2 Green) reactive repeater light bars on front (+Z) face
    pushBox(rx - rw + 0.03, 0.045, rz + 0.106, rx - 0.018, rh - 0.045, rz + 0.124, ledPlaceholder, 1.0);
    pushBox(rx + 0.018, 0.045, rz + 0.106, rx + rw - 0.03, rh - 0.045, rz + 0.124, ledPlaceholder, 2.0);
    // Center separator accent
    pushBox(rx - 0.014, 0.055, rz + 0.108, rx + 0.014, rh - 0.055, rz + 0.120, [0.40, 0.48, 0.60], 3.0);
  }

  // ─── 4. Midground Dark-Navy Broadcast Perimeter Barriers (Z = -4.65 m) ───
  const barZ0 = -4.82;
  const barZ1 = -4.62;
  const barTopY = 0.52;
  pushBox(-11.8, floorY, barZ0, 11.8, barTopY, barZ1, [0.048, 0.062, 0.098], 0.0);
  pushBox(-11.82, barTopY, barZ0 - 0.015, 11.82, barTopY + 0.032, barZ1 + 0.02, brushedAlum, 0.0);
  // Subtle Grand Palais gold accent rail along the broadcast barrier
  pushBox(-11.8, barTopY - 0.09, barZ1 - 0.005, 11.8, barTopY - 0.068, barZ1 + 0.010, goldTrim, 0.0);
  // Vertical panel seam stanchions every 3.0 m
  for (let bx = -10.5; bx <= 10.51; bx += 3.0) {
    pushBox(bx - 0.04, floorY, barZ0 - 0.02, bx + 0.04, barTopY + 0.04, barZ1 + 0.028, darkAnodized, 0.0);
  }

  // ─── 5. High-Elevation Overhead Black Box-Truss Frame (Y = 5.95 m) ───────
  // Positioned cleanly above the default Side broadcast camera so only the soft
  // volumetric spotlight cones enter the top of Side view (full truss visible in 3/4, 1P, Orbit).
  const trussY0 = 5.90;
  const trussY1 = 6.24;
  const trussX = 7.6;
  const trussZ = 1.25;
  const rail = 0.055;
  const trussCol: [number, number, number] = [0.038, 0.044, 0.056];

  // Longitudinal front & back top/bottom chords
  for (const tz of [-trussZ, trussZ]) {
    pushBox(-trussX, trussY0, tz - rail, trussX, trussY0 + rail, tz + rail, trussCol, 0.0);
    pushBox(-trussX, trussY1 - rail, tz - rail, trussX, trussY1, tz + rail, trussCol, 0.0);
  }
  // End cross-bars + intermediate lighting fixture cross-beams
  for (let fx = -7.5; fx <= 7.51; fx += 2.5) {
    pushBox(fx - rail, trussY0, -trussZ, fx + rail, trussY0 + rail, trussZ, trussCol, 0.0);
    pushBox(fx - rail, trussY1 - rail, -trussZ, fx + rail, trussY1, trussZ, trussCol, 0.0);
    // Vertical truss posts at each station
    for (const tz of [-trussZ, trussZ]) {
      pushBox(fx - rail * 0.8, trussY0, tz - rail * 0.8, fx + rail * 0.8, trussY1, tz + rail * 0.8, trussCol, 0.0);
    }
  }
  // Suspended LED spotlight lamp housings along centerline (X = -6, -4, -2, 0, +2, +4, +6)
  for (let lx = -6.0; lx <= 6.01; lx += 2.0) {
    pushBox(lx - 0.26, trussY0 - 0.14, -0.22, lx + 0.26, trussY0 + 0.02, 0.22, darkAnodized, 0.0);
    // Glowing lens face underneath each fixture (subtle warm-white emitter)
    pushBox(lx - 0.21, trussY0 - 0.155, -0.17, lx + 0.21, trussY0 - 0.138, 0.17, [0.95, 0.96, 1.0], 3.0);
  }

  return {
    data: new Float32Array(verts),
    vertexCount: verts.length / 10,
  };
}

/**
 * Soft downward volumetric spotlight cones descending from the overhead truss (Y = 5.75 m)
 * onto the 14 m fencing piste. Vertex layout: `[x, y, z, nx, ny, nz, vFrac]` (7 floats / 28 bytes).
 */
export function buildVolumetricConesMesh(): { data: Float32Array; vertexCount: number } {
  const verts: number[] = [];
  const lampXs = [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0];
  const yTop = 5.75;
  const yBot = 0.08;
  const rTop = 0.30;
  const rBot = 1.85;
  const segs = 20;

  const slopeH = yTop - yBot;
  const slopeR = rBot - rTop;
  const slopeLen = Math.hypot(slopeH, slopeR);
  const ny = slopeR / slopeLen;
  const nr = slopeH / slopeLen;

  for (const cx of lampXs) {
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2.0;
      const a1 = ((i + 1) / segs) * Math.PI * 2.0;
      const c0 = Math.cos(a0);
      const s0 = Math.sin(a0);
      const c1 = Math.cos(a1);
      const s1 = Math.sin(a1);

      const t0x = cx + c0 * rTop;
      const t0z = s0 * rTop;
      const t1x = cx + c1 * rTop;
      const t1z = s1 * rTop;
      const b0x = cx + c0 * rBot;
      const b0z = s0 * rBot;
      const b1x = cx + c1 * rBot;
      const b1z = s1 * rBot;

      const n0x = c0 * nr;
      const n0z = s0 * nr;
      const n1x = c1 * nr;
      const n1z = s1 * nr;

      // Tri 1
      verts.push(t0x, yTop, t0z, n0x, ny, n0z, 0.0);
      verts.push(b0x, yBot, b0z, n0x, ny, n0z, 1.0);
      verts.push(b1x, yBot, b1z, n1x, ny, n1z, 1.0);
      // Tri 2
      verts.push(t0x, yTop, t0z, n0x, ny, n0z, 0.0);
      verts.push(b1x, yBot, b1z, n1x, ny, n1z, 1.0);
      verts.push(t1x, yTop, t1z, n1x, ny, n1z, 0.0);
    }
  }

  return {
    data: new Float32Array(verts),
    vertexCount: verts.length / 7,
  };
}

/**
 * UV-mapped front (+Z) and back (-Z) display faceplates for the centered Favero-style 3D scoring machine.
 * Vertex layout: `[x, y, z, u, v]` (5 floats / 20 bytes).
 */
export function buildScoreMachineFaceMesh(): { data: Float32Array; vertexCount: number } {
  const x0 = -0.615;
  const x1 = 0.615;
  const y0 = 0.595;
  const y1 = 0.945;
  const zFront = -2.192;
  const zBack = -2.568;

  const verts = new Float32Array([
    // Front (+Z) faceplate (visible from broadcast Side, 3/4, Shoulder, 1st Person)
    x0, y0, zFront, 0.0, 1.0,
    x1, y0, zFront, 1.0, 1.0,
    x1, y1, zFront, 1.0, 0.0,
    x0, y0, zFront, 0.0, 1.0,
    x1, y1, zFront, 1.0, 0.0,
    x0, y1, zFront, 0.0, 0.0,

    // Back (-Z) mirrored repeater faceplate (visible in Free Orbit behind the referee desk)
    x1, y0, zBack, 0.0, 1.0,
    x0, y0, zBack, 1.0, 1.0,
    x0, y1, zBack, 1.0, 0.0,
    x1, y0, zBack, 0.0, 1.0,
    x0, y1, zBack, 1.0, 0.0,
    x1, y1, zBack, 0.0, 0.0,
  ]);

  return {
    data: verts,
    vertexCount: verts.length / 5,
  };
}

/**
 * Curved 360° arena backdrop cylinder (`[x, y, z, u, v]`, 5 floats / 20 bytes per vertex).
 * Uses a seamless mirrored-U wrap (2× around 360°) centered on the `-Z` broadcast wall so the
 * Grand Palais vaulted dome sits symmetrically behind the piste with zero harsh seams in Free Orbit.
 */
export function buildBackdropCylinderMesh(): { data: Float32Array; vertexCount: number } {
  const segs = 64;
  const radius = 24.5;
  const yBot = -0.35;
  const yTop = 10.6;
  const verts: number[] = [];

  for (let i = 0; i < segs; i++) {
    const t0 = i / segs;
    const t1 = (i + 1) / segs;
    const a0 = (t0 - 0.5) * Math.PI * 2.0;
    const a1 = (t1 - 0.5) * Math.PI * 2.0;

    const x0 = Math.sin(a0) * radius;
    const z0 = -Math.cos(a0) * radius;
    const x1 = Math.sin(a1) * radius;
    const z1 = -Math.cos(a1) * radius;

    const mapU = (t: number): number => {
      const rel = (t - 0.5) * 2.0;
      const raw = rel + 0.5;
      const m = ((raw % 2.0) + 2.0) % 2.0;
      return m <= 1.0 ? m : 2.0 - m;
    };

    const u0 = mapU(t0);
    const u1 = mapU(t1);

    verts.push(x0, yBot, z0, u0, 1.0);
    verts.push(x1, yBot, z1, u1, 1.0);
    verts.push(x1, yTop, z1, u1, 0.0);

    verts.push(x0, yBot, z0, u0, 1.0);
    verts.push(x1, yTop, z1, u1, 0.0);
    verts.push(x0, yTop, z0, u0, 0.0);
  }

  return {
    data: new Float32Array(verts),
    vertexCount: verts.length / 5,
  };
}
