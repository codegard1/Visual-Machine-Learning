import * as THREE from 'three';
import type { PaletteColorKey, PointCloudPayload } from '../telemetry/types';
import { disposeObject } from './dispose';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';
import type { ViewOptions, VisualizationScene } from './types';

const LABEL_COLORS: readonly THREE.Color[] = [
  PALETTE.phosphor,
  PALETTE.amber,
  PALETTE.cyan,
  PALETTE.magenta,
];

const POINT_RADIUS = 0.11;
const PLANE_HALF_SIZE = 4.6;
const PLANE_GRID_STEPS = 8;
const RING_SEGMENTS = 32;

/**
 * 3D CAD visualization for classification, clustering, and dimensionality reduction:
 * instanced 3D point cloud, highlight brackets, decision hyperplane, centroid tethers,
 * PCA eigenvector basis arrows, and GMM covariance ellipsoids.
 */
export class PointCloudView implements VisualizationScene<PointCloudPayload> {
  readonly kind = 'point-cloud' as const;
  readonly root = new THREE.Group();

  private readonly pointsGroup = new THREE.Group();
  private readonly linksGroup = new THREE.Group();
  private readonly markersGroup = new THREE.Group();
  private readonly highlightBrackets: THREE.LineSegments[] = [];
  private elapsed = 0;

  constructor() {
    this.root.name = 'point-cloud';
    this.pointsGroup.name = 'point-cloud-points';
    this.linksGroup.name = 'point-cloud-links';
    this.markersGroup.name = 'point-cloud-markers';
    this.root.add(this.pointsGroup, this.linksGroup, this.markersGroup);
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') {
      this.linksGroup.visible = Boolean(value);
    } else if (key === 'pulses') {
      this.markersGroup.visible = Boolean(value);
    }
  }

  apply(payload: PointCloudPayload): void {
    clearGroupChildren(this.pointsGroup);
    clearGroupChildren(this.linksGroup);
    clearGroupChildren(this.markersGroup);
    this.highlightBrackets.length = 0;

    const count = Math.min(Math.floor(payload.positions.length / 3), payload.labels.length);
    if (count > 0) {
      const mesh = new THREE.InstancedMesh(
        new THREE.BoxGeometry(1, 1, 1),
        new THREE.MeshBasicMaterial({ color: 0xffffff }),
        count,
      );
      const matrix = new THREE.Matrix4();
      for (let i = 0; i < count; i++) {
        matrix.makeScale(POINT_RADIUS * 2, POINT_RADIUS * 2, POINT_RADIUS * 2);
        matrix.setPosition(
          payload.positions[i * 3],
          payload.positions[i * 3 + 1],
          payload.positions[i * 3 + 2],
        );
        mesh.setMatrixAt(i, matrix);
        mesh.setColorAt(i, colorForLabel(payload.labels[i]));
      }
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.frustumCulled = false;
      this.pointsGroup.add(mesh);
    }

    if (payload.highlighted && payload.highlighted.length > 0 && count > 0) {
      const box = new THREE.BoxGeometry(POINT_RADIUS * 3.4, POINT_RADIUS * 3.4, POINT_RADIUS * 3.4);
      const edges = new THREE.EdgesGeometry(box);
      box.dispose();
      const mat = new THREE.LineBasicMaterial({ color: PALETTE.cyan });
      for (const idx of payload.highlighted) {
        if (idx < 0 || idx >= count) continue;
        const bracket = new THREE.LineSegments(edges.clone(), mat.clone());
        bracket.position.set(
          payload.positions[idx * 3],
          payload.positions[idx * 3 + 1],
          payload.positions[idx * 3 + 2],
        );
        this.highlightBrackets.push(bracket);
        this.markersGroup.add(bracket);
      }
      edges.dispose();
      mat.dispose();
    }

    if (payload.centroids && payload.centroids.length >= 3) {
      this.buildCentroidsAndTethers(payload, count);
    }

    if (payload.planeNormal && payload.planeOffset !== undefined) {
      this.buildDecisionPlane(payload.planeNormal, payload.planeOffset);
    }

    if (payload.eigenvectors && payload.eigenvectors.length >= 3) {
      this.buildEigenvectors(payload, count);
    }

    if (payload.ellipsoids && payload.ellipsoids.length > 0) {
      this.buildEllipsoids(payload.ellipsoids);
    }
  }

  clearTransient(): void {
    clearGroupChildren(this.markersGroup);
    this.highlightBrackets.length = 0;
  }

  update(dt: number): void {
    this.elapsed += dt;
    const pulse = 1 + 0.14 * Math.sin(this.elapsed * 4.5);
    for (const bracket of this.highlightBrackets) {
      bracket.scale.setScalar(pulse);
    }
  }

  dispose(): void {
    this.highlightBrackets.length = 0;
    disposeObject(this.root);
  }

  private buildCentroidsAndTethers(payload: PointCloudPayload, pointCount: number): void {
    const centroids = payload.centroids;
    if (!centroids) return;
    const k = Math.floor(centroids.length / 3);
    if (k === 0) return;

    const cBox = new THREE.BoxGeometry(0.32, 0.32, 0.32);
    const cEdges = new THREE.EdgesGeometry(cBox);
    cBox.dispose();

    for (let c = 0; c < k; c++) {
      const color = colorForLabel(c);
      const cx = centroids[c * 3];
      const cy = centroids[c * 3 + 1];
      const cz = centroids[c * 3 + 2];

      const cube = new THREE.Mesh(
        new THREE.BoxGeometry(0.2, 0.2, 0.2),
        new THREE.MeshBasicMaterial({ color }),
      );
      cube.position.set(cx, cy, cz);
      this.markersGroup.add(cube);

      const frame = new THREE.LineSegments(cEdges.clone(), new THREE.LineBasicMaterial({ color }));
      frame.position.set(cx, cy, cz);
      this.markersGroup.add(frame);

      const label = createTextSprite(`C${c}`, color, 0.26);
      label.position.set(cx, cy + 0.36, cz);
      this.markersGroup.add(label);
    }
    cEdges.dispose();

    if (payload.assignments && payload.assignments.length >= pointCount && pointCount > 0) {
      const tetherPos: number[] = [];
      const tetherCol: number[] = [];
      for (let i = 0; i < pointCount; i++) {
        const c = payload.assignments[i];
        if (c < 0 || c >= k) continue;
        const color = colorForLabel(c);
        tetherPos.push(
          payload.positions[i * 3],
          payload.positions[i * 3 + 1],
          payload.positions[i * 3 + 2],
          centroids[c * 3],
          centroids[c * 3 + 1],
          centroids[c * 3 + 2],
        );
        tetherCol.push(color.r, color.g, color.b, color.r, color.g, color.b);
      }
      if (tetherPos.length > 0) {
        const geom = new THREE.BufferGeometry();
        geom.setAttribute('position', new THREE.Float32BufferAttribute(tetherPos, 3));
        geom.setAttribute('color', new THREE.Float32BufferAttribute(tetherCol, 3));
        this.linksGroup.add(
          new THREE.LineSegments(
            geom,
            new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.32 }),
          ),
        );
      }
    }
  }

  private buildDecisionPlane(normalTuple: readonly [number, number, number], offset: number): void {
    const n = new THREE.Vector3(normalTuple[0], normalTuple[1], normalTuple[2]);
    const lenSq = n.lengthSq();
    if (!Number.isFinite(lenSq) || lenSq < 1e-12) return;
    const len = Math.sqrt(lenSq);
    const unitN = n.clone().divideScalar(len);
    const center = unitN.clone().multiplyScalar(-offset / len);

    const ref = Math.abs(unitN.y) < 0.9 ? new THREE.Vector3(0, 1, 0) : new THREE.Vector3(1, 0, 0);
    const u = new THREE.Vector3().crossVectors(ref, unitN).normalize();
    const v = new THREE.Vector3().crossVectors(unitN, u).normalize();

    const corners = [
      center.clone().addScaledVector(u, -PLANE_HALF_SIZE).addScaledVector(v, -PLANE_HALF_SIZE),
      center.clone().addScaledVector(u, PLANE_HALF_SIZE).addScaledVector(v, -PLANE_HALF_SIZE),
      center.clone().addScaledVector(u, PLANE_HALF_SIZE).addScaledVector(v, PLANE_HALF_SIZE),
      center.clone().addScaledVector(u, -PLANE_HALF_SIZE).addScaledVector(v, PLANE_HALF_SIZE),
    ];

    const quadPos = new Float32Array([
      corners[0].x, corners[0].y, corners[0].z,
      corners[1].x, corners[1].y, corners[1].z,
      corners[2].x, corners[2].y, corners[2].z,
      corners[0].x, corners[0].y, corners[0].z,
      corners[2].x, corners[2].y, corners[2].z,
      corners[3].x, corners[3].y, corners[3].z,
    ]);
    const quadGeom = new THREE.BufferGeometry();
    quadGeom.setAttribute('position', new THREE.BufferAttribute(quadPos, 3));
    this.linksGroup.add(
      new THREE.Mesh(
        quadGeom,
        new THREE.MeshBasicMaterial({
          color: PALETTE.cyan,
          transparent: true,
          opacity: 0.1,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      ),
    );

    const gridPoints: number[] = [];
    for (let i = 0; i <= PLANE_GRID_STEPS; i++) {
      const s = -PLANE_HALF_SIZE + (2 * PLANE_HALF_SIZE * i) / PLANE_GRID_STEPS;
      const a = center.clone().addScaledVector(u, s).addScaledVector(v, -PLANE_HALF_SIZE);
      const b = center.clone().addScaledVector(u, s).addScaledVector(v, PLANE_HALF_SIZE);
      gridPoints.push(a.x, a.y, a.z, b.x, b.y, b.z);

      const c = center.clone().addScaledVector(u, -PLANE_HALF_SIZE).addScaledVector(v, s);
      const d = center.clone().addScaledVector(u, PLANE_HALF_SIZE).addScaledVector(v, s);
      gridPoints.push(c.x, c.y, c.z, d.x, d.y, d.z);
    }
    const wireGeom = new THREE.BufferGeometry();
    wireGeom.setAttribute('position', new THREE.Float32BufferAttribute(gridPoints, 3));
    this.linksGroup.add(
      new THREE.LineSegments(
        wireGeom,
        new THREE.LineBasicMaterial({ color: PALETTE.cyan, transparent: true, opacity: 0.45 }),
      ),
    );
  }

  private buildEigenvectors(payload: PointCloudPayload, pointCount: number): void {
    const eigen = payload.eigenvectors;
    if (!eigen) return;
    let ox = 0;
    let oy = 2.0;
    let oz = 0;
    if (pointCount > 0) {
      ox = 0;
      oy = 0;
      oz = 0;
      for (let i = 0; i < pointCount; i++) {
        ox += payload.positions[i * 3];
        oy += payload.positions[i * 3 + 1];
        oz += payload.positions[i * 3 + 2];
      }
      ox /= pointCount;
      oy /= pointCount;
      oz /= pointCount;
    }

    const vecCount = Math.floor(eigen.length / 3);
    const axisColors = [PALETTE.amber, PALETTE.cyan, PALETTE.magenta];
    for (let i = 0; i < vecCount; i++) {
      const vx = eigen[i * 3];
      const vy = eigen[i * 3 + 1];
      const vz = eigen[i * 3 + 2];
      const color = axisColors[i % axisColors.length];
      const end = new THREE.Vector3(ox + vx, oy + vy, oz + vz);

      const lineGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(ox, oy, oz),
        end,
      ]);
      this.markersGroup.add(new THREE.Line(lineGeom, new THREE.LineBasicMaterial({ color })));

      const tip = new THREE.Mesh(
        new THREE.BoxGeometry(0.16, 0.16, 0.16),
        new THREE.MeshBasicMaterial({ color }),
      );
      tip.position.copy(end);
      this.markersGroup.add(tip);

      const label = createTextSprite(`PC${i + 1}`, color, 0.26);
      label.position.set(end.x, end.y + 0.28, end.z);
      this.markersGroup.add(label);
    }
  }

  private buildEllipsoids(ellipsoids: NonNullable<PointCloudPayload['ellipsoids']>): void {
    for (const ell of ellipsoids) {
      const color = getPaletteColor(ell.colorKey);
      const [cx, cy, cz] = ell.center;
      const [rx, ry, rz] = ell.axes;
      const segments: number[] = [];

      for (let i = 0; i < RING_SEGMENTS; i++) {
        const a0 = (i / RING_SEGMENTS) * Math.PI * 2;
        const a1 = ((i + 1) / RING_SEGMENTS) * Math.PI * 2;
        const c0 = Math.cos(a0);
        const s0 = Math.sin(a0);
        const c1 = Math.cos(a1);
        const s1 = Math.sin(a1);

        // XY ring
        segments.push(cx + rx * c0, cy + ry * s0, cz, cx + rx * c1, cy + ry * s1, cz);
        // XZ ring
        segments.push(cx + rx * c0, cy, cz + rz * s0, cx + rx * c1, cy, cz + rz * s1);
        // YZ ring
        segments.push(cx, cy + ry * c0, cz + rz * s0, cx, cy + ry * c1, cz + rz * s1);
      }

      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(segments, 3));
      this.linksGroup.add(
        new THREE.LineSegments(
          geom,
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.65 }),
        ),
      );
    }
  }
}

export { PointCloudView as PointCloudAndBoundaryView };

function colorForLabel(label: number): THREE.Color {
  if (label < 0) return PALETTE.dim;
  return LABEL_COLORS[label % LABEL_COLORS.length];
}

function getPaletteColor(key: PaletteColorKey): THREE.Color {
  return PALETTE[key] ?? PALETTE.phosphor;
}

function clearGroupChildren(group: THREE.Group): void {
  for (const child of [...group.children]) {
    disposeObject(child);
  }
}
