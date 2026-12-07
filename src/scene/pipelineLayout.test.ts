import { describe, expect, it } from 'vitest';
import { DynamicCadGrid, quantizeGridSpec } from './cadGrid';
import { computeLinearPipelineLayout } from './pipelineLayout';

describe('DynamicCadGrid & LinearPipelineLayout', () => {
  it('lays out pipeline slots strictly along X without overlap and widens berth when a slot expands', () => {
    const base = computeLinearPipelineLayout([
      { id: 'corpus', footprint: { widthX: 2, depthZ: 2, heightY: 4 } },
      { id: 'manifold', footprint: { widthX: 4, depthZ: 4, heightY: 4, expansion: 1 } },
      { id: 'hidden', footprint: { widthX: 2, depthZ: 3, heightY: 5 } },
    ]);

    expect(base.placements).toHaveLength(3);
    // Strict non-overlap: each slot's minX > previous slot's maxX
    expect(base.placements[1].minX).toBeGreaterThan(base.placements[0].maxX);
    expect(base.placements[2].minX).toBeGreaterThan(base.placements[1].maxX);

    // Expanding the middle slot (e.g. manifoldSpread = 2.5x) pushes neighbors outward
    const expanded = computeLinearPipelineLayout([
      { id: 'corpus', footprint: { widthX: 2, depthZ: 2, heightY: 4 } },
      { id: 'manifold', footprint: { widthX: 4, depthZ: 4, heightY: 4, expansion: 2.5 } },
      { id: 'hidden', footprint: { widthX: 2, depthZ: 3, heightY: 5 } },
    ]);

    expect(expanded.placements[1].effectiveWidthX).toBe(10);
    expect(expanded.placements[1].minX).toBeGreaterThan(expanded.placements[0].maxX);
    expect(expanded.placements[2].minX).toBeGreaterThan(expanded.placements[1].maxX);
    expect(expanded.placements[0].centerX).toBeLessThan(base.placements[0].centerX);
    expect(expanded.placements[2].centerX).toBeGreaterThan(base.placements[2].centerX);
    expect(expanded.bounds.maxX - expanded.bounds.minX).toBeGreaterThan(
      base.bounds.maxX - base.bounds.minX,
    );
  });

  it('expands DynamicCadGrid cleanly when bounds exceed default 20x20 and avoids redundant rebuilds', () => {
    const grid = new DynamicCadGrid(20, 8);
    expect(grid.getSpec()).toEqual({ minX: -10, maxX: 10, minZ: -10, maxZ: 10, height: 8 });

    // Small bounds stay within minimum 20x20x8 — no rebuild needed
    expect(grid.fitBounds({ minX: -6, maxX: 6, minZ: -5, maxZ: 5, maxY: 5 })).toBe(false);

    // Wide pipeline triggers expansion
    const rebuilt = grid.fitBounds({ minX: -18, maxX: 22, minZ: -7, maxZ: 7, maxY: 9 });
    expect(rebuilt).toBe(true);
    const spec = grid.getSpec();
    expect(spec.minX).toBeLessThanOrEqual(-20);
    expect(spec.maxX).toBeGreaterThanOrEqual(25);
    expect(spec.height).toBeGreaterThanOrEqual(10);

    // Same bounds again does not rebuild
    expect(grid.fitBounds({ minX: -18, maxX: 22, minZ: -7, maxZ: 7, maxY: 9 })).toBe(false);

    const q = quantizeGridSpec({ minX: -25, maxX: 25, minZ: -12, maxZ: 12, maxY: 6 });
    expect(q.minX).toBe(-30);
    expect(q.maxX).toBe(30);
    expect(q.minZ).toBe(-15);
    expect(q.maxZ).toBe(15);

    grid.dispose();
  });
});
