/**
 * Procedural 3D geometry builders for the Olympic Finals Arena:
 *  - Raised finals podium skirting + reactive split Left/Right edge LED bars
 *  - Centered referee / scoring desk behind the piste with glowing Left/Right repeater lamps
 *  - Curved 360° backdrop cylinder for the Grand Palais architectural texture
 */

/**
 * Vertex layout for arena props: `[x, y, z, nx, ny, nz, r, g, b, emissiveTag]` (10 floats / 40 bytes).
 * `emissiveTag`:
 *   0.0 = matte shaded geometry (podium skirting, desk body)
 *   1.0 = P1 (Left) reactive LED (idle Olympic blue -> touch Red / Off-Target White)
 *   2.0 = P2 (Right) reactive LED (idle Olympic blue -> touch Green / Off-Target White)
 *   3.0 = subtle neutral center divider / repeater accent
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
    pushTri([x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [0, 0, 1], col, tag);
    pushTri([x0, y0, z1], [x1, y1, z1], [x0, y1, z1], [0, 0, 1], col, tag);
    // -Z back
    pushTri([x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [0, 0, -1], col, tag);
    pushTri([x1, y0, z0], [x0, y1, z0], [x1, y1, z0], [0, 0, -1], col, tag);
    // +Y top
    pushTri([x0, y1, z1], [x1, y1, z1], [x1, y1, z0], [0, 1, 0], col, tag);
    pushTri([x0, y1, z1], [x1, y1, z0], [x0, y1, z0], [0, 1, 0], col, tag);
    // -Y bottom
    pushTri([x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [0, -1, 0], col, tag);
    pushTri([x0, y0, z0], [x1, y0, z1], [x0, y0, z1], [0, -1, 0], col, tag);
    // -X left
    pushTri([x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [-1, 0, 0], col, tag);
    pushTri([x0, y0, z0], [x0, y1, z1], [x0, y1, z0], [-1, 0, 0], col, tag);
    // +X right
    pushTri([x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [1, 0, 0], col, tag);
    pushTri([x1, y0, z1], [x1, y1, z0], [x1, y1, z1], [1, 0, 0], col, tag);
  };

  const floorY = -0.28;
  const podiumHalfX = 8.4;
  const podiumHalfZ = 1.4;
  const darkStage: [number, number, number] = [0.065, 0.08, 0.115];
  const trimStage: [number, number, number] = [0.11, 0.135, 0.185];
  const ledPlaceholder: [number, number, number] = [1.0, 1.0, 1.0];

  // 1. Raised finals podium skirting (top surface at Y = 0 is rendered by arenaFloor.wgsl)
  // Front & back walls + end caps recessed slightly so top edge stays crisp
  pushBox(-podiumHalfX, floorY, podiumHalfZ - 0.12, podiumHalfX, -0.004, podiumHalfZ, darkStage, 0.0);
  pushBox(-podiumHalfX, floorY, -podiumHalfZ, podiumHalfX, -0.004, -podiumHalfZ + 0.12, darkStage, 0.0);
  pushBox(-podiumHalfX, floorY, -podiumHalfZ, -podiumHalfX + 0.12, -0.004, podiumHalfZ, darkStage, 0.0);
  pushBox(podiumHalfX - 0.12, floorY, -podiumHalfZ, podiumHalfX, -0.004, podiumHalfZ, darkStage, 0.0);

  // Crisp subtle top bevel rim around the podium perimeter
  pushBox(-podiumHalfX - 0.02, -0.032, podiumHalfZ - 0.01, podiumHalfX + 0.02, -0.002, podiumHalfZ + 0.02, trimStage, 0.0);
  pushBox(-podiumHalfX - 0.02, -0.032, -podiumHalfZ - 0.02, podiumHalfX + 0.02, -0.002, -podiumHalfZ + 0.01, trimStage, 0.0);

  // 2. Continuous reactive edge LED strips along front (+Z) and back (-Z) podium skirting
  // Left half (X in [-7.6, -0.04]) = P1 (tag 1.0); Right half (X in [0.04, 7.6]) = P2 (tag 2.0)
  const ledY0 = -0.175;
  const ledY1 = -0.125;
  pushBox(-7.6, ledY0, podiumHalfZ - 0.01, -0.03, ledY1, podiumHalfZ + 0.028, ledPlaceholder, 1.0);
  pushBox(0.03, ledY0, podiumHalfZ - 0.01, 7.6, ledY1, podiumHalfZ + 0.028, ledPlaceholder, 2.0);
  pushBox(-7.6, ledY0, -podiumHalfZ - 0.028, -0.03, ledY1, -podiumHalfZ + 0.01, ledPlaceholder, 1.0);
  pushBox(0.03, ledY0, -podiumHalfZ - 0.028, 7.6, ledY1, -podiumHalfZ + 0.01, ledPlaceholder, 2.0);

  // Subtle center divider notch on the front LED bar
  pushBox(-0.03, ledY0, podiumHalfZ - 0.01, 0.03, ledY1, podiumHalfZ + 0.026, [0.35, 0.42, 0.52], 3.0);

  // 3. Centered Referee / Scoring Desk behind the piste (X = 0, Z = -2.35 m)
  const deskZ0 = -2.68;
  const deskZ1 = -2.06;
  const deskTopY = 0.56;
  const deskBody: [number, number, number] = [0.075, 0.095, 0.135];
  const deskTopCol: [number, number, number] = [0.12, 0.145, 0.195];

  // Desk base / pedestal + slightly overhanging desktop
  pushBox(-0.82, floorY, deskZ0, 0.82, deskTopY - 0.04, deskZ1, deskBody, 0.0);
  pushBox(-0.88, deskTopY - 0.04, deskZ0 - 0.03, 0.88, deskTopY, deskZ1 + 0.04, deskTopCol, 0.0);

  // Raised repeater scoring apparatus box centered on top of the desk
  const boxY0 = deskTopY;
  const boxY1 = deskTopY + 0.25;
  const boxZ0 = -2.44;
  const boxZ1 = -2.14;
  pushBox(-0.56, boxY0, boxZ0, 0.56, boxY1, boxZ1, [0.055, 0.068, 0.098], 0.0);

  // Left (P1, Red) and Right (P2, Green) glowing repeater score indicator lamps on front (+Z) & back (-Z)
  const lampY0 = boxY0 + 0.055;
  const lampY1 = boxY1 - 0.055;
  // Front-facing repeater lamps (visible from broadcast Side camera)
  pushBox(-0.48, lampY0, boxZ1 - 0.01, -0.11, lampY1, boxZ1 + 0.018, ledPlaceholder, 1.0);
  pushBox(0.11, lampY0, boxZ1 - 0.01, 0.48, lampY1, boxZ1 + 0.018, ledPlaceholder, 2.0);
  // Subtle center neutral clock/accent bar between the two repeater lamps
  pushBox(-0.07, lampY0 + 0.02, boxZ1 - 0.01, 0.07, lampY1 - 0.02, boxZ1 + 0.014, [0.55, 0.72, 0.88], 3.0);

  // Back-facing repeater lamps (visible from orbit camera behind the desk)
  pushBox(-0.48, lampY0, boxZ0 - 0.018, -0.11, lampY1, boxZ0 + 0.01, ledPlaceholder, 1.0);
  pushBox(0.11, lampY0, boxZ0 - 0.018, 0.48, lampY1, boxZ0 + 0.01, ledPlaceholder, 2.0);

  return {
    data: new Float32Array(verts),
    vertexCount: verts.length / 10,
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
  const yTop = 13.8;
  const verts: number[] = [];

  for (let i = 0; i < segs; i++) {
    const t0 = i / segs;
    const t1 = (i + 1) / segs;
    // Angle 0 at -Z (directly behind the piste from default Side broadcast camera at +Z)
    const a0 = (t0 - 0.5) * Math.PI * 2.0;
    const a1 = (t1 - 0.5) * Math.PI * 2.0;

    const x0 = Math.sin(a0) * radius;
    const z0 = -Math.cos(a0) * radius;
    const x1 = Math.sin(a1) * radius;
    const z1 = -Math.cos(a1) * radius;

    // Map front 180° arc (centered at -Z, a in [-pi/2, pi/2]) across u in [0, 1] seamlessly
    // and mirror across the back 180° arc so Free Orbit sees continuous vaulted architecture.
    const mapU = (t: number): number => {
      // t = 0.5 is -Z (center of texture u = 0.5)
      const rel = (t - 0.5) * 2.0; // [-1, 1]
      const raw = rel + 0.5; // [-0.5, 1.5]
      // Triangle-wave mirror into [0, 1]
      const m = ((raw % 2.0) + 2.0) % 2.0;
      return m <= 1.0 ? m : 2.0 - m;
    };

    const u0 = mapU(t0);
    const u1 = mapU(t1);

    // Two triangles per cylinder quad (inward facing)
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
