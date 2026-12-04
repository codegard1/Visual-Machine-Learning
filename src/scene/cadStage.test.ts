import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { createCadGrid } from './cadGrid';
import { CameraRig, type ViewPreset } from './cameraRig';
import { disposeObject } from './dispose';
import { PALETTE } from './palette';
import { assertFiniteGeometry, trackDisposals } from './testHelpers';
import { createTextSprite } from './textSprite';

describe('CameraRig', () => {
  it('initializes in isometric view and updates orthographic frustum safely', () => {
    const rig = new CameraRig(20);
    expect(rig.camera.top).toBe(10);
    expect(rig.camera.bottom).toBe(-10);
    expect(rig.camera.left).toBe(-10);
    expect(rig.camera.right).toBe(10);
    expect(rig.camera.position.y).toBeGreaterThan(20);

    rig.setAspect(16 / 9);
    expect(rig.camera.right).toBeCloseTo(10 * (16 / 9), 5);
    expect(rig.camera.left).toBeCloseTo(-10 * (16 / 9), 5);

    // Invalid aspects safely fall back to 1:1.
    rig.setAspect(0);
    expect(rig.camera.right).toBe(10);
    rig.setAspect(Number.NaN);
    expect(rig.camera.right).toBe(10);
  });

  it('transitions across presets via shortest azimuth arc and clamps rotation/zoom', () => {
    const rig = new CameraRig();
    const presets: readonly ViewPreset[] = ['top', 'front', 'side', 'embed', 'iso'];
    for (const preset of presets) {
      rig.setPreset(preset);
      rig.update(5);
      expect(Number.isFinite(rig.camera.position.x)).toBe(true);
      expect(Number.isFinite(rig.camera.position.y)).toBe(true);
      expect(Number.isFinite(rig.camera.position.z)).toBe(true);
    }

    // Embed preset zooms onto the upstream context/table stage and returns cleanly to iso.
    rig.setPreset('embed');
    rig.update(10);
    expect(rig.target.x).toBeCloseTo(-5.4, 2);
    expect(rig.camera.zoom).toBeCloseTo(1.55, 2);
    rig.setPreset('iso');
    rig.update(10);
    expect(rig.target.x).toBeCloseTo(0, 2);
    expect(rig.camera.zoom).toBeCloseTo(1, 2);

    // Top view places camera nearly straight above target.
    rig.setPreset('top');
    rig.update(10);
    expect(rig.camera.position.y).toBeGreaterThan(59);

    // Front view looks straight down +Z toward origin.
    rig.setPreset('front');
    rig.update(10);
    expect(Math.abs(rig.camera.position.x)).toBeLessThan(0.1);
    expect(rig.camera.position.z).toBeGreaterThan(59);

    // Elevation clamping [-10 deg, 89.5 deg] and zoom clamping [0.4, 4].
    rig.rotate(0, 100);
    rig.update(10);
    expect(rig.camera.position.y).toBeLessThanOrEqual(61);
    rig.rotate(0, -100);
    rig.update(10);
    expect(rig.camera.position.y).toBeGreaterThan(-12);

    rig.zoomBy(100);
    expect(rig.camera.zoom).toBe(4);
    rig.zoomBy(0.001);
    expect(rig.camera.zoom).toBe(0.4);

    // Orbit mode advances azimuth over time.
    rig.setPreset('front');
    rig.update(10);
    const xBefore = rig.camera.position.x;
    rig.orbit = true;
    rig.update(1);
    expect(rig.camera.position.x).not.toBeCloseTo(xBefore, 3);
  });

  it('pans camera target in screen space scaled by zoom, clamps bounds, and recenters on preset', () => {
    const rig = new CameraRig(20);
    rig.setAspect(1);
    rig.setPreset('front');
    rig.update(10);

    // Dragging right 100px on a 1000px viewport moves target -2 world units along X (worldWidth=20).
    rig.pan(100, 0, 1000, 1000);
    rig.update(10);
    expect(rig.target.x).toBeCloseTo(-2, 2);
    expect(rig.target.y).toBeCloseTo(1, 2);

    // Dragging down 100px moves target +2 world units along Y.
    rig.pan(0, 100, 1000, 1000);
    rig.update(10);
    expect(rig.target.y).toBeCloseTo(3, 2);

    // At 2x zoom, the same pixel drag moves half the world distance.
    rig.zoomBy(2);
    rig.pan(100, 0, 1000, 1000);
    rig.update(10);
    expect(rig.target.x).toBeCloseTo(-3, 2);

    // Invalid viewport dimensions are ignored safely.
    rig.pan(100, 100, 0, 1000);
    rig.pan(Number.NaN, 100, 1000, 1000);
    rig.update(10);
    expect(Number.isFinite(rig.target.x)).toBe(true);
    expect(Number.isFinite(rig.target.y)).toBe(true);

    // Clamping bounds and preset recentering.
    rig.pan(-100000, 100000, 1000, 1000);
    rig.update(10);
    expect(rig.target.x).toBeLessThanOrEqual(30);
    expect(rig.target.y).toBeLessThanOrEqual(25);

    rig.setPreset('iso');
    rig.update(10);
    expect(rig.target.x).toBeCloseTo(0, 2);
    expect(rig.target.y).toBeCloseTo(1, 2);
  });
});

describe('CadGrid, TextSprite & disposeObject', () => {
  it('constructs finite CAD grids of default and custom dimensions and disposes cleanly', () => {
    for (const [size, divisions, height] of [
      [20, 40, 8],
      [12, 20, 5],
    ] as const) {
      const parent = new THREE.Group();
      const grid = createCadGrid(size, divisions, height);
      parent.add(grid);
      const tracker = trackDisposals(grid);

      expect(grid.name).toBe('cad-grid');
      assertFiniteGeometry(grid);
      expect(tracker.resources.textures.size).toBe(3);

      disposeObject(grid);
      tracker.assertAllDisposed();
      expect(grid.parent).toBeNull();
    }
  });

  it('creates finite headless text sprites and disposes nested material arrays and InstancedMesh', () => {
    const group = new THREE.Group();
    const sprite = createTextSprite('AXIS-X', PALETTE.amber, 0.5);
    expect(sprite.scale.y).toBeCloseTo(0.5, 5);
    expect(sprite.scale.x).toBeGreaterThan(0);

    const multiMatMesh = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), [
      new THREE.MeshBasicMaterial({ color: PALETTE.phosphor }),
      new THREE.MeshBasicMaterial({ color: PALETTE.cyan }),
    ]);
    const instanced = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.5, 0.5, 0.5),
      new THREE.MeshBasicMaterial({ color: PALETTE.magenta }),
      4,
    );

    group.add(sprite, multiMatMesh, instanced);
    const parent = new THREE.Group();
    parent.add(group);
    const tracker = trackDisposals(group);

    assertFiniteGeometry(group);
    disposeObject(group);
    tracker.assertAllDisposed();
    expect(group.parent).toBeNull();
  });
});
