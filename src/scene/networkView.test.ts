import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { createNetworkFixture, type NetworkFixturePreset } from '../fixtures';
import type { NetworkPayload, NetworkTopology } from '../telemetry/types';
import { NetworkView } from './networkView';
import { assertFiniteGeometry, assertSceneLifecycle, trackDisposals } from './testHelpers';

function findPulsePoints(root: THREE.Object3D): THREE.Points {
  let found: THREE.Points | null = null;
  root.traverse((obj) => {
    if (obj instanceof THREE.Points) found = obj;
  });
  if (!found) throw new Error('Expected THREE.Points for NetworkView pulses');
  return found;
}

describe('NetworkView (isolated)', () => {
  it('supports all fixture presets (3 to 5 layers) with clean GPU disposal', () => {
    const presets: readonly NetworkFixturePreset[] = ['tiny', 'default', 'wide', 'deep'];
    for (const preset of presets) {
      const fixture = createNetworkFixture(preset, 1337);
      const payloads: NetworkPayload[] = [
        fixture.getStep(0),
        fixture.getStep(8),
        fixture.getStep(20),
      ];
      assertSceneLifecycle<NetworkPayload>(
        () => new NetworkView(payloads[0].topology),
        payloads,
      );
    }
  });

  it('handles zero-size layers, zero activations, and extreme signed weights without NaNs', () => {
    const topology: NetworkTopology = {
      vocab: ['a', 'b'],
      layers: [
        { id: 'empty', label: 'EMPTY 0', size: 0, kind: 'input' },
        { id: 'hidden', label: 'HIDDEN 3', size: 3, kind: 'hidden' },
        { id: 'output', label: 'OUT 2', size: 2, kind: 'output' },
      ],
      connections: [
        { id: 'W1', fromLayer: 'hidden', toLayer: 'output', rows: 3, cols: 2 },
      ],
    };

    const view = new NetworkView(topology);
    const parent = new THREE.Group();
    parent.add(view.root);
    const tracker = trackDisposals(view.root);

    view.apply({
      kind: 'network',
      topology,
      snapshot: {
        step: 1,
        loss: 0,
        smoothedLoss: 0,
        learningRate: 0.1,
        batchSize: 1,
        layers: [
          { id: 'empty', activations: new Float32Array(0) },
          { id: 'hidden', activations: new Float32Array([0, 0, 0]) },
          { id: 'output', activations: new Float32Array([0, 0]) },
        ],
        weights: [
          {
            id: 'W1',
            values: new Float32Array([-1e6, 1e6, 0, -1e6, 1e6, 0]),
            meanAbs: 4e6 / 6,
            maxAbs: 1e6,
          },
        ],
        prediction: {
          context: 'a',
          target: 'b',
          targetProbability: 0,
          topK: [],
        },
        sample: '',
      },
    });
    view.update(0.25);
    assertFiniteGeometry(view.root);

    view.dispose();
    tracker.assertAllDisposed();
  });

  it('wraps the pulse ring-buffer cleanly across >40 spawn cycles and clears transient pulses', () => {
    const fixture = createNetworkFixture('default', 99);
    const p0 = fixture.getStep(0);
    const view = new NetworkView(p0.topology);
    const pulsePoints = findPulsePoints(view.root);

    for (let i = 0; i < 45; i++) {
      view.apply(fixture.getStep(i % fixture.stepCount));
      view.update(0.2);
      assertFiniteGeometry(view.root);
      expect(pulsePoints.geometry.drawRange.count).toBeLessThanOrEqual(768);
    }
    expect(pulsePoints.geometry.drawRange.count).toBeGreaterThan(0);

    view.clearTransient();
    expect(pulsePoints.geometry.drawRange.count).toBe(0);
    view.dispose();
  });

  it('respects setOption visibility toggles and rejects unknown layer references', () => {
    const fixture = createNetworkFixture('tiny', 7);
    const p0 = fixture.getStep(0);
    const view = new NetworkView(p0.topology);
    const pulsePoints = findPulsePoints(view.root);

    view.setOption('links', false);
    view.setOption('pulses', false);
    expect(pulsePoints.visible).toBe(false);
    view.setOption('links', true);
    view.setOption('pulses', true);
    expect(pulsePoints.visible).toBe(true);
    view.dispose();

    const invalidTopology: NetworkTopology = {
      vocab: ['a'],
      layers: [{ id: 'only', label: 'ONLY 1', size: 1, kind: 'output' }],
      connections: [{ id: 'bad', fromLayer: 'only', toLayer: 'missing', rows: 1, cols: 1 }],
    };
    expect(() => new NetworkView(invalidTopology)).toThrow(/references unknown layer/);
  });
});
