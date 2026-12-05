import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { createNetworkFixture, type NetworkFixturePreset } from '../fixtures';
import { Trainer } from '../model/trainer';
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

  it('renders Trainer EMBED 3x6 grid, staged lookup pipeline (including repeated tokens), and disposes without leaks', () => {
    const trainer = new Trainer({ seed: 42 });
    const topo = trainer.topology();
    const view = new NetworkView(topo);
    const parent = new THREE.Group();
    parent.add(view.root);

    view.setStepDuration(2.0);
    trainer.trainStep();
    const snap1 = trainer.snapshot();
    view.apply(snap1);

    const baselineRes = trackDisposals(view.root).resources;
    const baselineTexCount = baselineRes.textures.size;
    const baselineGeomCount = baselineRes.geometries.size;

    // Step across all 4 staged phases: latch, 3 row extractions, forward wave, backprop return & C update.
    for (const dt of [0.1, 0.35, 0.35, 0.45, 0.3, 0.25, 0.25]) {
      view.update(dt);
      assertFiniteGeometry(view.root);
    }

    // Verify EMBED 3x6 layer nodes form exactly 3 rows x 6 columns.
    const embedMesh = view.root.children.find(
      (obj): obj is THREE.InstancedMesh => obj instanceof THREE.InstancedMesh,
    );
    expect(embedMesh).toBeDefined();
    expect(embedMesh!.count).toBe(18);
    const ys = new Set<string>();
    const zs = new Set<string>();
    const mat = new THREE.Matrix4();
    const pos = new THREE.Vector3();
    for (let i = 0; i < embedMesh!.count; i++) {
      embedMesh!.getMatrixAt(i, mat);
      pos.setFromMatrixPosition(mat);
      ys.add(pos.y.toFixed(3));
      zs.add(pos.z.toFixed(3));
    }
    expect(ys.size).toBe(3);
    expect(zs.size).toBe(6);

    // Repeated characters in context (e.g. 'eee') and multiple apply() cycles must not leak GPU resources.
    const eIdx = topo.vocab.indexOf('e');
    const repeatedSnap = {
      ...snap1,
      embedding: {
        ...snap1.embedding!,
        contextIndices: [eIdx, eIdx, eIdx],
        snippet: '...eee...',
        snippetContextStart: 3,
        snippetContextLength: 3,
      },
    };
    for (let cycle = 0; cycle < 4; cycle++) {
      view.apply(repeatedSnap);
      view.update(0.65);
      view.update(0.65);
      view.update(0.45);
      view.update(0.45);
      assertFiniteGeometry(view.root);
    }

    const finalTracker = trackDisposals(view.root);
    expect(finalTracker.resources.textures.size).toBe(baselineTexCount);
    expect(finalTracker.resources.geometries.size).toBe(baselineGeomCount);

    view.dispose();
    finalTracker.assertAllDisposed();
  });

  it('completes staged activations and backpropagation within a 4/s snapshot interval', () => {
    const trainer = new Trainer({ seed: 42 });
    const view = new NetworkView(trainer.topology());
    const pulsePoints = findPulsePoints(view.root);

    view.setStepDuration(0.25);
    trainer.trainStep();
    view.apply(trainer.snapshot());
    view.update(0.25);

    const outputMesh = view.root.children
      .filter((obj): obj is THREE.InstancedMesh => obj instanceof THREE.InstancedMesh)
      .at(-1);
    expect(outputMesh).toBeDefined();
    const matrix = new THREE.Matrix4();
    const scale = new THREE.Vector3();
    let largestOutputScale = 0;
    for (let i = 0; i < outputMesh!.count; i++) {
      outputMesh!.getMatrixAt(i, matrix);
      matrix.decompose(new THREE.Vector3(), new THREE.Quaternion(), scale);
      largestOutputScale = Math.max(largestOutputScale, scale.x);
    }

    expect(largestOutputScale).toBeGreaterThan(0.1);
    expect(pulsePoints.geometry.drawRange.count).toBeGreaterThan(0);
    view.dispose();
  });

  it('picks TABLE C rows by raycast (including bottom vocab label strip) and preserves clean disposal', () => {
    const trainer = new Trainer({ seed: 42 });
    const topo = trainer.topology();
    const view = new NetworkView(topo);
    const parent = new THREE.Group();
    parent.add(view.root);

    trainer.trainStep();
    view.apply(trainer.snapshot());
    view.update(0.1);

    const V = topo.vocab.length;
    const down = new THREE.Vector3(0, -1, 0);
    const rowPitch = 5.0 / V;

    // Row 0 center
    expect(view.pickEmbeddingRow(new THREE.Ray(new THREE.Vector3(-8.1 + rowPitch * 0.5, 5, 0), down))).toBe(0);
    // Middle row hit on bottom vocab label strip (+Z)
    const midRow = Math.floor(V / 2);
    expect(
      view.pickEmbeddingRow(new THREE.Ray(new THREE.Vector3(-8.1 + rowPitch * (midRow + 0.5), 5, 1.85), down)),
    ).toBe(midRow);
    // Last row
    expect(view.pickEmbeddingRow(new THREE.Ray(new THREE.Vector3(-3.1 - rowPitch * 0.5, 5, 0), down))).toBe(V - 1);
    // Outside TABLE C bounds
    expect(view.pickEmbeddingRow(new THREE.Ray(new THREE.Vector3(0, 5, 0), down))).toBeNull();
    expect(view.pickEmbeddingRow(new THREE.Ray(new THREE.Vector3(-5.6, 5, 4), down))).toBeNull();

    view.setHoveredEmbeddingRow(midRow);
    view.setSelectedEmbeddingRow(midRow);
    view.setHoveredEmbeddingRow(0);
    view.setSelectedEmbeddingRow(null);
    view.update(0.1);
    assertFiniteGeometry(view.root);

    const tracker = trackDisposals(view.root);
    view.dispose();
    tracker.assertAllDisposed();
  });

  it('picks TABLE C, TANH 24, and SOFTMAX 27 targets by raycast and disposes selection brackets cleanly', () => {
    const trainer = new Trainer({ seed: 42 });
    const topo = trainer.topology();
    const view = new NetworkView(topo);
    const parent = new THREE.Group();
    parent.add(view.root);

    trainer.trainStep();
    view.apply(trainer.snapshot());
    view.update(0.1);

    const meshes = view.root.children.filter(
      (obj): obj is THREE.InstancedMesh => obj instanceof THREE.InstancedMesh,
    );
    // [0]=EMBED, [1]=TANH 24, [2]=SOFTMAX 27
    expect(meshes).toHaveLength(3);
    const mat = new THREE.Matrix4();
    const pos = new THREE.Vector3();

    // Raycast TANH node 7 from +X along -X
    meshes[1].getMatrixAt(7, mat);
    pos.setFromMatrixPosition(mat);
    const tanhHit = view.pickTarget(
      new THREE.Ray(new THREE.Vector3(pos.x + 2, pos.y, pos.z), new THREE.Vector3(-1, 0, 0)),
    );
    expect(tanhHit).toEqual({ kind: 'hidden', index: 7 });

    // Raycast SOFTMAX node 12 from +X along -X
    meshes[2].getMatrixAt(12, mat);
    pos.setFromMatrixPosition(mat);
    const softmaxHit = view.pickTarget(
      new THREE.Ray(new THREE.Vector3(pos.x + 2, pos.y, pos.z), new THREE.Vector3(-1, 0, 0)),
    );
    expect(softmaxHit).toEqual({ kind: 'output', index: 12 });

    // Raycast TABLE C row 0
    const rowPitch = 5.0 / topo.vocab.length;
    const embedHit = view.pickTarget(
      new THREE.Ray(
        new THREE.Vector3(-8.1 + rowPitch * 0.5, 5, 0),
        new THREE.Vector3(0, -1, 0),
      ),
    );
    expect(embedHit).toEqual({ kind: 'embedding', index: 0 });

    view.setHoveredTarget({ kind: 'hidden', index: 7 });
    view.setSelectedTarget({ kind: 'hidden', index: 7 });
    view.setHoveredTarget({ kind: 'output', index: 12 });
    view.setSelectedTarget({ kind: 'output', index: 12 });
    view.setHoveredTarget(null);
    view.setSelectedTarget(null);
    view.update(0.1);
    assertFiniteGeometry(view.root);

    const tracker = trackDisposals(view.root);
    view.dispose();
    tracker.assertAllDisposed();
  });

  it('renders 3D Cluster Manifold mode with backprop velocity, raycast picking, and zero GPU resource growth', () => {
    const trainer = new Trainer({ seed: 42 });
    const topo = trainer.topology();
    const view = new NetworkView(topo);
    const parent = new THREE.Group();
    parent.add(view.root);

    view.setOption('manifold', true);
    view.setStepDuration(2.0);
    trainer.trainStep();
    view.apply(trainer.snapshot());
    view.update(0.1);

    const baselineRes = trackDisposals(view.root).resources;
    const baselineTexCount = baselineRes.textures.size;
    const baselineGeomCount = baselineRes.geometries.size;

    // Run multiple staged steps across all phases (including Phase 4 backprop drift)
    for (let step = 0; step < 3; step++) {
      trainer.trainStep();
      view.apply(trainer.snapshot());
      for (const dt of [0.1, 0.35, 0.35, 0.45, 0.3, 0.25, 0.25]) {
        view.update(dt);
        assertFiniteGeometry(view.root);
      }
    }

    // Pick a token node directly in 3D manifold space via raycasting its InstancedMesh position
    const manifoldRoot = view.root.getObjectByName('embedding-manifold')!;
    expect(manifoldRoot).toBeDefined();
    expect(manifoldRoot.visible).toBe(true);
    const tokenMesh = manifoldRoot.children.find(
      (obj): obj is THREE.InstancedMesh => obj instanceof THREE.InstancedMesh,
    )!;
    expect(tokenMesh).toBeDefined();
    const mat = new THREE.Matrix4();
    const pos = new THREE.Vector3();
    tokenMesh.getMatrixAt(1, mat);
    pos.setFromMatrixPosition(mat);

    const hit = view.pickTarget(
      new THREE.Ray(new THREE.Vector3(pos.x, pos.y + 1.5, pos.z), new THREE.Vector3(0, -1, 0)),
    );
    expect(hit).toEqual({ kind: 'embedding', index: 1 });

    // Toggle manifold off & back on cleanly
    view.setSelectedTarget({ kind: 'embedding', index: 1 });
    view.setHoveredTarget({ kind: 'embedding', index: 2 });
    view.setOption('manifold', false);
    expect(manifoldRoot.visible).toBe(false);
    view.setOption('manifold', true);
    expect(manifoldRoot.visible).toBe(true);

    const finalTracker = trackDisposals(view.root);
    expect(finalTracker.resources.textures.size).toBe(baselineTexCount);
    expect(finalTracker.resources.geometries.size).toBe(baselineGeomCount);

    view.dispose();
    finalTracker.assertAllDisposed();
  });

  it('expands 3D Cluster Manifold spacing via manifoldSpread and renders dotted ghost trails + diamond checkpoints without leaks', () => {
    const trainer = new Trainer({ seed: 42 });
    const topo = trainer.topology();
    const view = new NetworkView(topo);
    const parent = new THREE.Group();
    parent.add(view.root);

    view.setOption('manifold', true);
    for (let step = 0; step < 8; step++) {
      trainer.trainStep();
      view.apply(trainer.snapshot());
      view.update(0.1);
    }

    const manifoldRoot = view.root.getObjectByName('embedding-manifold')!;
    const tokenMesh = manifoldRoot.children.find(
      (obj): obj is THREE.InstancedMesh => obj instanceof THREE.InstancedMesh,
    )!;
    const baselineRes = trackDisposals(view.root).resources;
    const baselineGeomCount = baselineRes.geometries.size;
    const baselineTexCount = baselineRes.textures.size;

    const measureSpan = (): { maxDist: number; maxX: number; minX: number } => {
      const mat = new THREE.Matrix4();
      const p0 = new THREE.Vector3();
      const p1 = new THREE.Vector3();
      let maxDist = 0;
      let maxX = -Infinity;
      let minX = Infinity;
      for (let i = 0; i < tokenMesh.count; i++) {
        tokenMesh.getMatrixAt(i, mat);
        p0.setFromMatrixPosition(mat);
        maxX = Math.max(maxX, p0.x);
        minX = Math.min(minX, p0.x);
        for (let j = i + 1; j < tokenMesh.count; j++) {
          tokenMesh.getMatrixAt(j, mat);
          p1.setFromMatrixPosition(mat);
          maxDist = Math.max(maxDist, p0.distanceTo(p1));
        }
      }
      return { maxDist, maxX, minX };
    };

    const span1x = measureSpan();
    view.setOption('manifoldSpread', 2.4);
    assertFiniteGeometry(view.root);
    const span24x = measureSpan();

    // Expanding spread increases absolute spacing and grows outward toward -X without crossing EMBED
    expect(span24x.maxDist).toBeGreaterThan(span1x.maxDist * 1.8);
    expect(span24x.minX).toBeLessThan(span1x.minX - 2.0);
    expect(span24x.maxX).toBeLessThan(-2.9);

    // Dotted ghost trail + diamond checkpoint LineSegments should have non-zero draw ranges
    const activeLineSegments = manifoldRoot.children.filter(
      (obj): obj is THREE.LineSegments =>
        obj instanceof THREE.LineSegments && obj.visible && obj.geometry.drawRange.count > 0,
    );
    expect(activeLineSegments.length).toBeGreaterThanOrEqual(4);

    // Picking still works accurately at expanded spread
    const mat = new THREE.Matrix4();
    const pos = new THREE.Vector3();
    tokenMesh.getMatrixAt(0, mat);
    pos.setFromMatrixPosition(mat);
    const hit = view.pickTarget(
      new THREE.Ray(new THREE.Vector3(pos.x, pos.y + 1.5, pos.z), new THREE.Vector3(0, -1, 0)),
    );
    expect(hit).toEqual({ kind: 'embedding', index: 0 });

    view.clearTransient();
    assertFiniteGeometry(view.root);

    const finalTracker = trackDisposals(view.root);
    expect(finalTracker.resources.geometries.size).toBe(baselineGeomCount);
    expect(finalTracker.resources.textures.size).toBe(baselineTexCount);

    view.dispose();
    finalTracker.assertAllDisposed();
  });

  it('renders continuous scrolling CorpusStreamColumn fixture with moving window projections and zero GPU leaks', () => {
    const trainer = new Trainer({ seed: 42 });
    const view = new NetworkView(trainer.topology());
    const parent = new THREE.Group();
    parent.add(view.root);

    const column = view.root.getObjectByName('corpus-stream-column');
    const panel = view.root.getObjectByName('corpus-stream-panel') as THREE.Mesh | undefined;
    const projections = view.root.getObjectByName('corpus-stream-projections') as
      | THREE.LineSegments
      | undefined;
    expect(column).toBeDefined();
    expect(panel).toBeDefined();
    expect(projections).toBeDefined();

    const baselineRes = trackDisposals(view.root).resources;
    const baselineGeomCount = baselineRes.geometries.size;
    const baselineTexCount = baselineRes.textures.size;

    // Advance across multiple 18-character rows so the column scrolls continuously
    for (let step = 0; step < 26; step++) {
      trainer.trainStep();
      view.apply(trainer.snapshot());
      view.update(0.12);
      assertFiniteGeometry(view.root);
    }

    // 3 projection rays (6 verts) + 4 moving-window border edges (8 verts) = 14 verts
    expect(projections!.visible).toBe(true);
    expect(projections!.geometry.drawRange.count).toBe(14);

    // Toggling links off hides projection rays while keeping the 3D window frame (8 verts)
    view.setOption('links', false);
    expect(projections!.geometry.drawRange.count).toBe(8);
    view.setOption('links', true);
    expect(projections!.geometry.drawRange.count).toBe(14);

    const finalTracker = trackDisposals(view.root);
    expect(finalTracker.resources.geometries.size).toBe(baselineGeomCount);
    expect(finalTracker.resources.textures.size).toBe(baselineTexCount);

    view.dispose();
    finalTracker.assertAllDisposed();
  });
});
