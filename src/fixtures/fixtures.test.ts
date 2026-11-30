import { describe, expect, it } from 'vitest';
import { InMemoryStorageRepository, parseExportedRunPayload } from '../storage';
import {
  createAttentionFixture,
  createExportedRunFixture,
  createGridWorldFixture,
  createLossSurfaceFixture,
  createMatrixHeatmapFixture,
  createNetworkFixture,
  createPointCloudFixture,
} from './index';

function assertAllFinite(arr: ArrayLike<number>, label: string): void {
  for (let i = 0; i < arr.length; i++) {
    expect(Number.isFinite(arr[i]), `${label}[${i}] should be finite`).toBe(true);
  }
}

describe('Deterministic synthetic fixtures', () => {
  it('generates bit-identical network fixtures with normalized softmax probabilities', () => {
    for (const preset of ['tiny', 'default', 'wide', 'deep'] as const) {
      const a = createNetworkFixture(preset, 42);
      const b = createNetworkFixture(preset, 42);
      const pA = a.getStep(7);
      const pB = b.getStep(7);
      expect(pA).toEqual(pB);

      const outLayer = pA.snapshot.layers[pA.snapshot.layers.length - 1];
      assertAllFinite(outLayer.activations, `${preset}.output`);
      const sum = outLayer.activations.reduce((acc, v) => acc + v, 0);
      expect(sum).toBeCloseTo(1, 5);
      for (const w of pA.snapshot.weights) {
        assertAllFinite(w.values, `${preset}.${w.id}`);
      }
    }
  });

  it('generates finite, repeatable loss surface fixtures for Wave 1 optimizers', () => {
    for (const preset of ['quadratic', 'saddle', 'rosenbrock'] as const) {
      const a = createLossSurfaceFixture(preset, 77);
      const b = createLossSurfaceFixture(preset, 77);
      const sA = a.getStep(15);
      const sB = b.getStep(15);
      expect(sA).toEqual(sB);
      expect(sA.heights.length).toBe(sA.gridWidth * sA.gridDepth);
      assertAllFinite(sA.heights, `${preset}.heights`);
      expect(sA.trajectories).toHaveLength(3);
      for (const traj of sA.trajectories) {
        expect(traj.points.length).toBe(16 * 3);
        assertAllFinite(traj.points, `${preset}.${traj.id}`);
      }
    }
  });

  it('generates finite, repeatable point cloud fixtures for Wave 1/2 algorithms', () => {
    for (const preset of ['blobs', 'moons', 'pca-3d', 'gmm-clusters'] as const) {
      const a = createPointCloudFixture(preset, 99);
      const b = createPointCloudFixture(preset, 99);
      const pA = a.getStep(10);
      const pB = b.getStep(10);
      expect(pA).toEqual(pB);
      expect(pA.positions.length).toBe(pA.labels.length * 3);
      assertAllFinite(pA.positions, `${preset}.positions`);
    }
  });

  it('generates normalized attention and finite heatmap/gridworld fixtures', () => {
    const att = createAttentionFixture(12);
    const attStep = att.getStep(5);
    expect(attStep).toEqual(createAttentionFixture(12).getStep(5));
    assertAllFinite(attStep.weights, 'attention.weights');
    const n = attStep.tokens.length;
    for (let row = 0; row < n; row++) {
      let rowSum = 0;
      for (let col = 0; col < n; col++) {
        rowSum += attStep.weights[(attStep.activeHead * n + row) * n + col];
      }
      expect(rowSum).toBeCloseTo(1, 5);
    }

    for (const preset of ['attention', 'confusion', 'conv-kernel'] as const) {
      const hm = createMatrixHeatmapFixture(preset, 55).getStep(3);
      expect(hm.values.length).toBe(hm.rows * hm.cols);
      assertAllFinite(hm.values, `heatmap.${preset}`);
    }

    const gw = createGridWorldFixture(88).getStep(12);
    expect(gw.values.length).toBe(gw.rows * gw.cols);
    assertAllFinite(gw.values, 'gridworld.values');
    expect(gw.agentPath.length).toBeGreaterThan(1);
    for (const cell of gw.agentPath) {
      expect(gw.walls[cell]).toBe(0);
    }
    const actionDeltas: readonly [number, number][] = [
      [-1, 0],
      [0, 1],
      [1, 0],
      [0, -1],
    ];
    for (let r = 0; r < gw.rows; r++) {
      for (let c = 0; c < gw.cols; c++) {
        const idx = r * gw.cols + c;
        const action = gw.policy[idx];
        if (gw.walls[idx] === 1 || idx === gw.goalIndex) {
          expect(action).toBe(-1);
          continue;
        }
        expect(action).toBeGreaterThanOrEqual(0);
        expect(action).toBeLessThan(4);
        const nr = r + actionDeltas[action][0];
        const nc = c + actionDeltas[action][1];
        expect(nr).toBeGreaterThanOrEqual(0);
        expect(nr).toBeLessThan(gw.rows);
        expect(nc).toBeGreaterThanOrEqual(0);
        expect(nc).toBeLessThan(gw.cols);
        expect(gw.walls[nr * gw.cols + nc]).toBe(0);
      }
    }
  });

  it('generates a valid ExportedRunPayload that round-trips through InMemoryStorageRepository', () => {
    const payloadA = createExportedRunFixture(1337);
    const payloadB = createExportedRunFixture(1337);
    expect(payloadA).toEqual(payloadB);

    const validated = parseExportedRunPayload(JSON.stringify(payloadA));
    const repo = new InMemoryStorageRepository();
    const imported = repo.importRunFromJson(validated);
    expect(imported.id).toBe(payloadA.run.id);
    expect(repo.listCheckpoints(imported.id).map((c) => c.step)).toEqual([0, 10]);
    expect(repo.listPredictions(imported.id)).toHaveLength(1);
  });
});
