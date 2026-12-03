import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { createFloorLabelStrip } from './textSprite';

describe('createFloorLabelStrip', () => {
  it('lays dimension labels flat along world -Z', () => {
    const strip = createFloorLabelStrip(['d0', 'd1'], {
      worldWidth: 2,
      worldHeight: 0.5,
      color: new THREE.Color(0xffffff),
      alongX: false,
    });
    const alongStrip = new THREE.Vector3(1, 0, 0).applyQuaternion(strip.quaternion);
    const normal = new THREE.Vector3(0, 0, 1).applyQuaternion(strip.quaternion);

    expect(alongStrip.x).toBeCloseTo(0);
    expect(alongStrip.y).toBeCloseTo(0);
    expect(alongStrip.z).toBeCloseTo(-1);
    expect(normal.x).toBeCloseTo(0);
    expect(normal.y).toBeCloseTo(1);
    expect(normal.z).toBeCloseTo(0);
  });
});
