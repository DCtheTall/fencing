/**
 * Builds interleaved `[x, y, z, r, g, b, a]` line-list vertices for the
 * regulation 14.0 m x 1.5 m fencing piste and arena reference grid.
 */
export function buildPisteLineVertices(): { data: Float32Array; vertexCount: number } {
  const verts: number[] = [];

  const pushLine = (
    x0: number,
    y0: number,
    z0: number,
    x1: number,
    y1: number,
    z1: number,
    r: number,
    g: number,
    b: number,
    a: number,
  ) => {
    verts.push(x0, y0, z0, r, g, b, a, x1, y1, z1, r, g, b, a);
  };

  const halfL = 7.0;
  const halfW = 0.75;

  // Outer arena subtle reference grid
  for (let x = -8; x <= 8; x += 1) {
    pushLine(x, -0.002, -3.0, x, -0.002, 3.0, 0.14, 0.18, 0.24, 1.0);
  }
  for (let z = -3; z <= 3; z += 1) {
    pushLine(-8.0, -0.002, z, 8.0, -0.002, z, 0.14, 0.18, 0.24, 1.0);
  }

  // Piste perimeter (14.0 m x 1.5 m)
  pushLine(-halfL, 0.002, -halfW, halfL, 0.002, -halfW, 0.36, 0.56, 0.72, 1.0);
  pushLine(-halfL, 0.002, halfW, halfL, 0.002, halfW, 0.36, 0.56, 0.72, 1.0);

  // Rear limit lines (x = +-7m, bright red-amber)
  for (const x of [-halfL, halfL]) {
    pushLine(x, 0.004, -halfW, x, 0.004, halfW, 0.92, 0.35, 0.32, 1.0);
  }

  // Warning lines (x = +-5m, amber)
  for (const x of [-5.0, 5.0]) {
    pushLine(x, 0.004, -halfW, x, 0.004, halfW, 0.88, 0.68, 0.24, 1.0);
  }

  // En-garde lines (x = +-2m, bright cyan)
  for (const x of [-2.0, 2.0]) {
    pushLine(x, 0.004, -halfW, x, 0.004, halfW, 0.28, 0.85, 0.92, 1.0);
  }

  // Center line (x = 0m, white)
  pushLine(0.0, 0.004, -halfW, 0.0, 0.004, halfW, 0.85, 0.9, 0.96, 1.0);

  // 1-meter tick marks along piste
  for (let x = -6; x <= 6; x += 1) {
    if (x === 0 || Math.abs(x) === 2 || Math.abs(x) === 5) continue;
    pushLine(x, 0.003, -halfW, x, 0.003, halfW, 0.22, 0.32, 0.42, 1.0);
  }

  // Center longitudinal guide line
  pushLine(-halfL, 0.001, 0.0, halfL, 0.001, 0.0, 0.20, 0.28, 0.36, 1.0);

  const data = new Float32Array(verts);
  return { data, vertexCount: verts.length / 7 };
}
