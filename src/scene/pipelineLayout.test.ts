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

  it('maintains a consistent 50x30x10 baseline DynamicCadGrid and expands cleanly beyond it', () => {
    const grid = new DynamicCadGrid();
    expect(grid.getSpec()).toEqual({ minX: -25, maxX: 25, minZ: -15, maxZ: 15, height: 10 });

    // Typical pipeline bounds stay within the spacious baseline — no jarring rebuild
    expect(grid.fitBounds({ minX: -18, maxX: 18, minZ: -8, maxZ: 8, maxY: 7 })).toBe(false);

    // Extra-wide pipeline triggers quantized expansion beyond baseline
    const rebuilt = grid.fitBounds({ minX: -28, maxX: 32, minZ: -16, maxZ: 16, maxY: 11 });
    expect(rebuilt).toBe(true);
    const spec = grid.getSpec();
    expect(spec.minX).toBeLessThanOrEqual(-30);
    expect(spec.maxX).toBeGreaterThanOrEqual(35);
    expect(spec.minZ).toBeLessThanOrEqual(-20);
    expect(spec.maxZ).toBeGreaterThanOrEqual(20);
    expect(spec.height).toBeGreaterThanOrEqual(12);

    // Same bounds again does not rebuild
    expect(grid.fitBounds({ minX: -28, maxX: 32, minZ: -16, maxZ: 16, maxY: 11 })).toBe(false);

    const q = quantizeGridSpec({ minX: -30, maxX: 30, minZ: -15, maxZ: 15, maxY: 6 });
    expect(q.minX).toBe(-35);
    expect(q.maxX).toBe(35);
    expect(q.minZ).toBe(-20);
    expect(q.maxZ).toBe(20);

    grid.dispose();
  });
});
