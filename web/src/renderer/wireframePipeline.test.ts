import { describe, expect, it } from "vitest";
import { createUnitCylinderMesh } from "./wireframePipeline";
import { buildPisteLineVertices } from "./pisteGeometry";

describe("WebGPU geometry builders", () => {
  it("builds a unit cylinder with line-list rings and struts (no diagonals)", () => {
    const mesh = createUnitCylinderMesh(12);
    expect(mesh.vertices.length).toBe(24 * 3);
    // 12 bottom ring + 12 top ring + 6 struts = 30 line segments = 60 indices
    expect(mesh.wireIndices.length).toBe(60);
    // 12 quads * 2 triangles * 3 indices = 72 indices
    expect(mesh.solidIndices.length).toBe(72);
  });

  it("builds regulation piste line geometry with finite coordinates", () => {
    const piste = buildPisteLineVertices();
    expect(piste.vertexCount).toBeGreaterThan(20);
    expect(piste.vertexCount % 2).toBe(0);
    for (const v of piste.data) {
      expect(Number.isFinite(v)).toBe(true);
    }
  });
});
