import * as THREE from 'three';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';

/**
 * CAD reference geometry: floor grid (minor/major), two back "drafting walls",
 * dashed negative axes, tick marks and axis labels.
 */
export function createCadGrid(size = 20, divisions = 40, height = 8): THREE.Group {
  const group = new THREE.Group();
  group.name = 'cad-grid';
  const half = size / 2;

  const minor = new THREE.GridHelper(size, divisions, PALETTE.gridMinor, PALETTE.gridMinor);
  const major = new THREE.GridHelper(size, divisions / 5, PALETTE.gridMajor, PALETTE.gridMajor);
  major.position.y = 0.002;
  group.add(minor, major);

  // Back walls (XY plane at -Z, YZ plane at -X) give the isometric "drafting box".
  const wallZ = new THREE.GridHelper(size, divisions / 2, PALETTE.wall, PALETTE.wall);
  wallZ.scale.set(1, 1, height / size);
  wallZ.rotation.x = Math.PI / 2;
  wallZ.position.set(0, height / 2, -half);
  const wallX = new THREE.GridHelper(size, divisions / 2, PALETTE.wall, PALETTE.wall);
  wallX.scale.set(height / size, 1, 1);
  wallX.rotation.z = Math.PI / 2;
  wallX.position.set(-half, height / 2, 0);
  group.add(wallZ, wallX);

  const axes: [THREE.Vector3, THREE.Color, string][] = [
    [new THREE.Vector3(1, 0, 0), PALETTE.amber, 'X'],
    [new THREE.Vector3(0, 1, 0), PALETTE.phosphor, 'Y'],
    [new THREE.Vector3(0, 0, 1), PALETTE.cyan, 'Z'],
  ];
  for (const [dir, color, name] of axes) {
    const len = name === 'Y' ? height : half;
    const solid = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), dir.clone().multiplyScalar(len)]),
      new THREE.LineBasicMaterial({ color }),
    );
    group.add(solid);
    if (name !== 'Y') {
      const dashed = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), dir.clone().multiplyScalar(-half)]),
        new THREE.LineDashedMaterial({ color, dashSize: 0.25, gapSize: 0.2, transparent: true, opacity: 0.6 }),
      );
      dashed.computeLineDistances();
      group.add(dashed);
    }
    const label = createTextSprite(name, color, 0.45);
    label.position.copy(dir.clone().multiplyScalar(len + 0.5));
    group.add(label);
  }

  // Tick marks every unit along X and Z.
  const ticks: number[] = [];
  const t = 0.12;
  for (let i = -half; i <= half; i++) {
    if (i === 0) continue;
    const s = i % 5 === 0 ? t * 2 : t;
    ticks.push(i, 0.01, -s, i, 0.01, s);
    ticks.push(-s, 0.01, i, s, 0.01, i);
  }
  const tickGeom = new THREE.BufferGeometry();
  tickGeom.setAttribute('position', new THREE.Float32BufferAttribute(ticks, 3));
  group.add(new THREE.LineSegments(tickGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })));

  return group;
}
