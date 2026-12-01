import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { createNetworkFixture } from '../fixtures';
import { createCadGrid } from './cadGrid';
import { disposeObject } from './dispose';
import { NetworkView } from './networkView';
import type { VisualizationScene } from './types';
import { assertFiniteGeometry, assertSceneLifecycle, trackDisposals } from './testHelpers';

describe('Headless Three.js scene-graph & disposal helpers', () => {
  it('verifies NetworkView lifecycle, finite buffers, and zero GPU leaks', () => {
    const fixture = createNetworkFixture('tiny', 1337);
    const payloads = [fixture.getStep(0), fixture.getStep(5), fixture.getStep(12)];
    assertSceneLifecycle(() => new NetworkView(payloads[0].topology), payloads);
  });

  it('verifies CadGrid finite geometry and full disposeObject cleanup', () => {
    const parent = new THREE.Group();
    const grid = createCadGrid();
    parent.add(grid);
    const tracker = trackDisposals(grid);

    expect(tracker.resources.geometries.size).toBeGreaterThan(0);
    expect(tracker.resources.materials.size).toBeGreaterThan(0);
    expect(tracker.resources.textures.size).toBe(3); // X, Y, Z sprites

    assertFiniteGeometry(grid);
    disposeObject(grid);
    tracker.assertAllDisposed();
    expect(grid.parent).toBeNull();
  });

  it('detects non-finite vertex buffers and rotations via assertFiniteGeometry', () => {
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute([0, Number.NaN, 1], 3));
    const mesh = new THREE.Mesh(geom, new THREE.MeshBasicMaterial());
    expect(() => assertFiniteGeometry(mesh)).toThrow(/Non-finite BufferAttribute/);
    disposeObject(mesh);

    const rotMesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshBasicMaterial());
    rotMesh.quaternion.set(0, Number.NaN, 0, 1);
    expect(() => assertFiniteGeometry(rotMesh)).toThrow(/Non-finite rotation/);
    disposeObject(rotMesh);
  });

  it('detects undisposed geometries and textures via trackDisposals', () => {
    const geom = new THREE.BoxGeometry(1, 1, 1);
    const tex = new THREE.DataTexture(new Uint8Array([255, 255, 255, 255]), 1, 1);
    const mat = new THREE.MeshBasicMaterial({ map: tex });
    const mesh = new THREE.Mesh(geom, mat);
    const tracker = trackDisposals(mesh);

    // Deliberately dispose only material, leaking geometry and texture.
    mat.dispose();
    expect(() => tracker.assertAllDisposed()).toThrow(/Undisposed GPU resources/);

    geom.dispose();
    tex.dispose();
    tracker.assertAllDisposed();
  });

  it('assertSceneLifecycle detects resources leaked between apply() calls', () => {
    const fixture = createNetworkFixture('tiny', 7);
    const leakedGeom = new THREE.BoxGeometry(1, 1, 1);

    const leakySceneFactory = (): VisualizationScene<ReturnType<typeof fixture.getStep>> => {
      const root = new THREE.Group();
      return {
        kind: 'network',
        root,
        apply() {
          root.clear();
          root.add(new THREE.Mesh(leakedGeom, new THREE.MeshBasicMaterial()));
        },
        update() {},
        dispose() {
          disposeObject(root);
        },
      };
    };

    expect(() =>
      assertSceneLifecycle(leakySceneFactory, [fixture.getStep(0), fixture.getStep(1)]),
    ).toThrow(/Undisposed GPU resources/);

    leakedGeom.dispose();
  });
});
