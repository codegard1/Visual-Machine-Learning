import * as THREE from 'three';
import type {
  DecisionGridDescriptor,
  PaletteColorKey,
  PointCloudPayload,
} from '../telemetry/types';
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
const Z_AXIS = new THREE.Vector3(0, 0, 1);

interface CentroidAnimState {
  readonly curr: THREE.Vector3;
  readonly target: THREE.Vector3;
  readonly group: THREE.Group;
}

interface EllipsoidAnimState {
  readonly currCenter: THREE.Vector3;
  readonly targetCenter: THREE.Vector3;
  readonly currAxes: THREE.Vector3;
  readonly targetAxes: THREE.Vector3;
  currRotY: number;
  readonly targetRotY: number;
  readonly group: THREE.Group;
}

interface EigenAnimState {
  readonly origin: THREE.Vector3;
  readonly currTip: THREE.Vector3;
  readonly targetTip: THREE.Vector3;
  readonly line: THREE.Line;
  readonly lineCoords: Float32Array;
  readonly tip: THREE.Mesh;
  readonly label: THREE.Sprite;
}

interface PlaneAnimState {
  readonly currPos: THREE.Vector3;
  readonly targetPos: THREE.Vector3;
  readonly currQuat: THREE.Quaternion;
  readonly targetQuat: THREE.Quaternion;
  readonly group: THREE.Group;
}

/**
 * 3D CAD visualization for classification, clustering, and dimensionality reduction:
 * instanced 3D point cloud, highlight brackets, sweeping decision hyperplanes & floor grids,
 * centroid tethers & trails, variance-scaled PCA basis arrows & projection drop-lines,
 * and oriented GMM covariance ellipsoids with smooth 60 FPS interpolation.
 */
export class PointCloudView implements VisualizationScene<PointCloudPayload> {
  readonly kind = 'point-cloud' as const;
  readonly root = new THREE.Group();

  private readonly pointsGroup = new THREE.Group();
  private readonly linksGroup = new THREE.Group();
  private readonly markersGroup = new THREE.Group();
  private readonly highlightBrackets: THREE.LineSegments[] = [];
  private readonly highlightIndices: number[] = [];
  private readonly pointLabelSprites: { readonly sprite: THREE.Sprite; readonly index: number }[] = [];

  private pointsMesh: THREE.InstancedMesh | null = null;
  private currPositions: Float32Array | null = null;
  private targetPositions: Float32Array | null = null;
  private prevPositions: Float32Array | null = null;

  private tetherLine: THREE.LineSegments | null = null;
  private tetherCoords: Float32Array | null = null;
  private tetherPointIndices: Int32Array | null = null;
  private tetherClusterIndices: Int32Array | null = null;

  private projDropLine: THREE.LineSegments | null = null;
  private projDropCoords: Float32Array | null = null;
  private projTargets: Float32Array | null = null;

  private readonly centroidStates: CentroidAnimState[] = [];
  private prevCentroids: THREE.Vector3[] = [];

  private readonly ellipsoidStates: EllipsoidAnimState[] = [];
  private prevEllipsoids: { center: THREE.Vector3; axes: THREE.Vector3; rotY: number }[] = [];

  private readonly eigenStates: EigenAnimState[] = [];
  private prevEigenTips: THREE.Vector3[] = [];

  private readonly planeStates: PlaneAnimState[] = [];
  private prevPlanes: { pos: THREE.Vector3; quat: THREE.Quaternion }[] = [];

  private readonly tmpMatrix = new THREE.Matrix4();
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
    this.highlightIndices.length = 0;
    this.pointLabelSprites.length = 0;
    this.pointsMesh = null;
    this.tetherLine = null;
    this.tetherCoords = null;
    this.tetherPointIndices = null;
    this.tetherClusterIndices = null;
    this.projDropLine = null;
    this.projDropCoords = null;
    this.projTargets = null;
    this.centroidStates.length = 0;
    this.ellipsoidStates.length = 0;
    this.eigenStates.length = 0;
    this.planeStates.length = 0;

    if (payload.step === 0) {
      this.resetInterpolationCaches();
    }

    const count = Math.min(Math.floor(payload.positions.length / 3), payload.labels.length);
    if (count > 0) {
      const target = payload.positions.slice(0, count * 3);
      const canTweenPoints =
        payload.step > 0 && this.prevPositions !== null && this.prevPositions.length === count * 3;
      const curr = canTweenPoints ? this.prevPositions!.slice() : target.slice();
      this.targetPositions = target;
      this.currPositions = curr;
      if (!canTweenPoints) {
        this.prevPositions = curr.slice();
      }

      const mesh = new THREE.InstancedMesh(
        new THREE.BoxGeometry(1, 1, 1),
        new THREE.MeshBasicMaterial({ color: 0xffffff }),
        count,
      );
      for (let i = 0; i < count; i++) {
        this.tmpMatrix.makeScale(POINT_RADIUS * 2, POINT_RADIUS * 2, POINT_RADIUS * 2);
        this.tmpMatrix.setPosition(curr[i * 3], curr[i * 3 + 1], curr[i * 3 + 2]);
        mesh.setMatrixAt(i, this.tmpMatrix);
        mesh.setColorAt(i, colorForLabel(payload.labels[i]));
      }
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      mesh.frustumCulled = false;
      this.pointsMesh = mesh;
      this.pointsGroup.add(mesh);
    } else {
      this.targetPositions = null;
      this.currPositions = null;
      this.prevPositions = null;
    }

    if (payload.highlighted && payload.highlighted.length > 0 && count > 0 && this.currPositions) {
      const box = new THREE.BoxGeometry(POINT_RADIUS * 3.4, POINT_RADIUS * 3.4, POINT_RADIUS * 3.4);
      const edges = new THREE.EdgesGeometry(box);
      box.dispose();
      const mat = new THREE.LineBasicMaterial({ color: PALETTE.cyan });
      for (const idx of payload.highlighted) {
        if (idx < 0 || idx >= count) continue;
        const bracket = new THREE.LineSegments(edges.clone(), mat.clone());
        bracket.position.set(
          this.currPositions[idx * 3],
          this.currPositions[idx * 3 + 1],
          this.currPositions[idx * 3 + 2],
        );
        this.highlightBrackets.push(bracket);
        this.highlightIndices.push(idx);
        this.markersGroup.add(bracket);
      }
      edges.dispose();
      mat.dispose();
    }

    if (payload.pointLabels && payload.pointLabels.length > 0 && count > 0 && count <= 40 && this.currPositions) {
      for (let i = 0; i < Math.min(count, payload.pointLabels.length); i++) {
        const text = visibleTokenGlyph(payload.pointLabels[i]);
        const sprite = createTextSprite(text, colorForLabel(payload.labels[i]), 0.22);
        sprite.position.set(
          this.currPositions[i * 3],
          this.currPositions[i * 3 + 1] + 0.24,
          this.currPositions[i * 3 + 2],
        );
        this.pointLabelSprites.push({ sprite, index: i });
        this.markersGroup.add(sprite);
      }
    }

    if (payload.decisionGrid) {
      this.buildDecisionGrid(payload.decisionGrid);
    }

    if (payload.centroids && payload.centroids.length >= 3) {
      this.buildCentroidsAndTethers(payload, count);
    } else {
      this.prevCentroids = [];
    }

    if (payload.centroidTrails && payload.centroidTrails.length > 0) {
      this.buildCentroidTrails(payload.centroidTrails);
    }

    const planesToBuild: {
      readonly normal: readonly [number, number, number];
      readonly offset: number;
      readonly colorKey: PaletteColorKey;
    }[] = [];
    if (payload.planeNormal && payload.planeOffset !== undefined) {
      planesToBuild.push({
        normal: payload.planeNormal,
        offset: payload.planeOffset,
        colorKey: 'cyan',
      });
    }
    if (payload.decisionPlanes) {
      for (const p of payload.decisionPlanes) {
        planesToBuild.push({
          normal: p.normal,
          offset: p.offset,
          colorKey: p.colorKey ?? 'cyan',
        });
      }
    }
    this.buildDecisionPlanes(planesToBuild, payload.step);

    if (payload.eigenvectors && payload.eigenvectors.length >= 3) {
      this.buildEigenvectors(payload, count);
    } else {
      this.prevEigenTips = [];
    }

    if (payload.projectionTargets && payload.projectionTargets.length === count * 3 && count > 0) {
      this.buildProjectionDrops(payload.projectionTargets, count);
    }

    if (payload.ellipsoids && payload.ellipsoids.length > 0) {
      this.buildEllipsoids(payload.ellipsoids, payload.step);
    } else {
      this.prevEllipsoids = [];
    }
  }

  clearTransient(): void {
    clearGroupChildren(this.markersGroup);
    this.highlightBrackets.length = 0;
    this.highlightIndices.length = 0;
    this.pointLabelSprites.length = 0;
    this.centroidStates.length = 0;
    this.eigenStates.length = 0;
    this.resetInterpolationCaches();
  }

  update(dt: number): void {
    this.elapsed += dt;
    const pulse = 1 + 0.14 * Math.sin(this.elapsed * 4.5);
    for (const bracket of this.highlightBrackets) {
      bracket.scale.setScalar(pulse);
    }

    const snap = dt >= 0.2;
    const alpha = snap ? 1 : 1 - Math.exp(-16 * Math.max(0, dt));

    let pointsMoved = false;
    if (this.pointsMesh && this.currPositions && this.targetPositions) {
      const count = Math.floor(this.currPositions.length / 3);
      for (let i = 0; i < this.currPositions.length; i++) {
        const next = snap
          ? this.targetPositions[i]
          : this.currPositions[i] + (this.targetPositions[i] - this.currPositions[i]) * alpha;
        if (next !== this.currPositions[i]) pointsMoved = true;
        this.currPositions[i] = next;
      }
      if (pointsMoved || snap) {
        for (let i = 0; i < count; i++) {
          this.tmpMatrix.makeScale(POINT_RADIUS * 2, POINT_RADIUS * 2, POINT_RADIUS * 2);
          this.tmpMatrix.setPosition(
            this.currPositions[i * 3],
            this.currPositions[i * 3 + 1],
            this.currPositions[i * 3 + 2],
          );
          this.pointsMesh.setMatrixAt(i, this.tmpMatrix);
        }
        this.pointsMesh.instanceMatrix.needsUpdate = true;
        for (let h = 0; h < this.highlightBrackets.length; h++) {
          const idx = this.highlightIndices[h];
          this.highlightBrackets[h].position.set(
            this.currPositions[idx * 3],
            this.currPositions[idx * 3 + 1],
            this.currPositions[idx * 3 + 2],
          );
        }
        for (let s = 0; s < this.pointLabelSprites.length; s++) {
          const entry = this.pointLabelSprites[s];
          entry.sprite.position.set(
            this.currPositions[entry.index * 3],
            this.currPositions[entry.index * 3 + 1] + 0.24,
            this.currPositions[entry.index * 3 + 2],
          );
        }
      }
      if (!this.prevPositions || this.prevPositions.length !== this.currPositions.length) {
        this.prevPositions = this.currPositions.slice();
      } else {
        this.prevPositions.set(this.currPositions);
      }
    }

    for (let c = 0; c < this.centroidStates.length; c++) {
      const cs = this.centroidStates[c];
      if (snap) cs.curr.copy(cs.target);
      else cs.curr.lerp(cs.target, alpha);
      cs.group.position.copy(cs.curr);
      if (this.prevCentroids[c]) this.prevCentroids[c].copy(cs.curr);
    }

    if (
      this.tetherLine &&
      this.tetherCoords &&
      this.tetherPointIndices &&
      this.tetherClusterIndices &&
      this.currPositions
    ) {
      const segCount = this.tetherPointIndices.length;
      for (let s = 0; s < segCount; s++) {
        const pIdx = this.tetherPointIndices[s];
        const cIdx = this.tetherClusterIndices[s];
        const cPos = this.centroidStates[cIdx]?.curr;
        if (!cPos) continue;
        this.tetherCoords[s * 6] = this.currPositions[pIdx * 3];
        this.tetherCoords[s * 6 + 1] = this.currPositions[pIdx * 3 + 1];
        this.tetherCoords[s * 6 + 2] = this.currPositions[pIdx * 3 + 2];
        this.tetherCoords[s * 6 + 3] = cPos.x;
        this.tetherCoords[s * 6 + 4] = cPos.y;
        this.tetherCoords[s * 6 + 5] = cPos.z;
      }
      (this.tetherLine.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
    }

    if (this.projDropLine && this.projDropCoords && this.projTargets && this.currPositions) {
      const count = Math.floor(this.projTargets.length / 3);
      for (let i = 0; i < count; i++) {
        this.projDropCoords[i * 6] = this.currPositions[i * 3];
        this.projDropCoords[i * 6 + 1] = this.currPositions[i * 3 + 1];
        this.projDropCoords[i * 6 + 2] = this.currPositions[i * 3 + 2];
        this.projDropCoords[i * 6 + 3] = this.projTargets[i * 3];
        this.projDropCoords[i * 6 + 4] = this.projTargets[i * 3 + 1];
        this.projDropCoords[i * 6 + 5] = this.projTargets[i * 3 + 2];
      }
      (this.projDropLine.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate =
        true;
    }

    for (let i = 0; i < this.ellipsoidStates.length; i++) {
      const es = this.ellipsoidStates[i];
      if (snap) {
        es.currCenter.copy(es.targetCenter);
        es.currAxes.copy(es.targetAxes);
        es.currRotY = es.targetRotY;
      } else {
        es.currCenter.lerp(es.targetCenter, alpha);
        es.currAxes.lerp(es.targetAxes, alpha);
        let delta = es.targetRotY - es.currRotY;
        while (delta > Math.PI / 2) delta -= Math.PI;
        while (delta < -Math.PI / 2) delta += Math.PI;
        es.currRotY += delta * alpha;
      }
      es.group.position.copy(es.currCenter);
      es.group.scale.copy(es.currAxes);
      es.group.rotation.y = es.currRotY;
      if (this.prevEllipsoids[i]) {
        this.prevEllipsoids[i].center.copy(es.currCenter);
        this.prevEllipsoids[i].axes.copy(es.currAxes);
        this.prevEllipsoids[i].rotY = es.currRotY;
      }
    }

    for (let i = 0; i < this.eigenStates.length; i++) {
      const eg = this.eigenStates[i];
      if (snap) eg.currTip.copy(eg.targetTip);
      else eg.currTip.lerp(eg.targetTip, alpha);

      eg.lineCoords[0] = eg.origin.x;
      eg.lineCoords[1] = eg.origin.y;
      eg.lineCoords[2] = eg.origin.z;
      eg.lineCoords[3] = eg.currTip.x;
      eg.lineCoords[4] = eg.currTip.y;
      eg.lineCoords[5] = eg.currTip.z;
      (eg.line.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
      eg.tip.position.copy(eg.currTip);
      eg.label.position.set(eg.currTip.x, eg.currTip.y + 0.28, eg.currTip.z);
      if (this.prevEigenTips[i]) this.prevEigenTips[i].copy(eg.currTip);
    }

    for (let i = 0; i < this.planeStates.length; i++) {
      const ps = this.planeStates[i];
      if (snap) {
        ps.currPos.copy(ps.targetPos);
        ps.currQuat.copy(ps.targetQuat);
      } else {
        ps.currPos.lerp(ps.targetPos, alpha);
        ps.currQuat.slerp(ps.targetQuat, alpha);
      }
      ps.group.position.copy(ps.currPos);
      ps.group.quaternion.copy(ps.currQuat);
      if (this.prevPlanes[i]) {
        this.prevPlanes[i].pos.copy(ps.currPos);
        this.prevPlanes[i].quat.copy(ps.currQuat);
      }
    }
  }

  getFootprint() {
    return { widthX: 10.0, depthZ: 10.0, heightY: 5.5 };
  }

  getBounds() {
    return { minX: -5.0, maxX: 5.0, minZ: -5.0, maxZ: 5.0, maxY: 5.5 };
  }

  dispose(): void {
    this.highlightBrackets.length = 0;
    this.highlightIndices.length = 0;
    this.pointLabelSprites.length = 0;
    this.pointsMesh = null;
    this.tetherLine = null;
    this.projDropLine = null;
    this.centroidStates.length = 0;
    this.ellipsoidStates.length = 0;
    this.eigenStates.length = 0;
    this.planeStates.length = 0;
    this.resetInterpolationCaches();
    disposeObject(this.root);
  }

  private resetInterpolationCaches(): void {
    this.prevPositions = null;
    this.prevCentroids = [];
    this.prevEllipsoids = [];
    this.prevEigenTips = [];
    this.prevPlanes = [];
  }

  private buildCentroidsAndTethers(payload: PointCloudPayload, pointCount: number): void {
    const centroids = payload.centroids;
    if (!centroids) return;
    const k = Math.floor(centroids.length / 3);
    if (k === 0) return;

    const canTween = payload.step > 0 && this.prevCentroids.length === k;
    const nextPrev: THREE.Vector3[] = [];
    const cBox = new THREE.BoxGeometry(0.32, 0.32, 0.32);
    const cEdges = new THREE.EdgesGeometry(cBox);
    cBox.dispose();

    for (let c = 0; c < k; c++) {
      const color = colorForLabel(c);
      const target = new THREE.Vector3(centroids[c * 3], centroids[c * 3 + 1], centroids[c * 3 + 2]);
      const curr = canTween ? this.prevCentroids[c].clone() : target.clone();
      nextPrev.push(curr.clone());

      const group = new THREE.Group();
      group.position.copy(curr);

      const cube = new THREE.Mesh(
        new THREE.BoxGeometry(0.2, 0.2, 0.2),
        new THREE.MeshBasicMaterial({ color }),
      );
      group.add(cube);

      const frame = new THREE.LineSegments(cEdges.clone(), new THREE.LineBasicMaterial({ color }));
      group.add(frame);

      const label = createTextSprite(`C${c}`, color, 0.26);
      label.position.set(0, 0.36, 0);
      group.add(label);

      this.markersGroup.add(group);
      this.centroidStates.push({ curr, target, group });
    }
    cEdges.dispose();
    this.prevCentroids = nextPrev;

    if (payload.assignments && payload.assignments.length >= pointCount && pointCount > 0 && this.currPositions) {
      const confidences = payload.assignmentConfidences;
      const tetherPos: number[] = [];
      const tetherCol: number[] = [];
      const pIdxList: number[] = [];
      const cIdxList: number[] = [];
      const tmpColor = new THREE.Color();

      for (let i = 0; i < pointCount; i++) {
        const c = payload.assignments[i];
        if (c < 0 || c >= k) continue;
        const baseColor = colorForLabel(c);
        if (confidences && i < confidences.length && Number.isFinite(confidences[i])) {
          const conf = Math.max(0, Math.min(1, confidences[i]));
          tmpColor.copy(PALETTE.dim).lerp(baseColor, conf);
        } else {
          tmpColor.copy(baseColor);
        }
        const cPos = this.centroidStates[c].curr;
        tetherPos.push(
          this.currPositions[i * 3],
          this.currPositions[i * 3 + 1],
          this.currPositions[i * 3 + 2],
          cPos.x,
          cPos.y,
          cPos.z,
        );
        tetherCol.push(tmpColor.r, tmpColor.g, tmpColor.b, tmpColor.r, tmpColor.g, tmpColor.b);
        pIdxList.push(i);
        cIdxList.push(c);
      }
      if (tetherPos.length > 0) {
        const coords = new Float32Array(tetherPos);
        const geom = new THREE.BufferGeometry();
        geom.setAttribute('position', new THREE.BufferAttribute(coords, 3));
        geom.setAttribute('color', new THREE.Float32BufferAttribute(tetherCol, 3));
        const line = new THREE.LineSegments(
          geom,
          new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.36 }),
        );
        this.tetherLine = line;
        this.tetherCoords = coords;
        this.tetherPointIndices = new Int32Array(pIdxList);
        this.tetherClusterIndices = new Int32Array(cIdxList);
        this.linksGroup.add(line);
      }
    }
  }

  private buildCentroidTrails(trails: readonly Float32Array[]): void {
    for (let c = 0; c < trails.length; c++) {
      const trail = trails[c];
      if (!trail || trail.length < 6) continue;
      const color = colorForLabel(c);
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.BufferAttribute(trail.slice(), 3));
      this.linksGroup.add(
        new THREE.Line(
          geom,
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.7 }),
        ),
      );
    }
  }

  private buildDecisionPlanes(
    planes: readonly {
      readonly normal: readonly [number, number, number];
      readonly offset: number;
      readonly colorKey: PaletteColorKey;
    }[],
    step: number,
  ): void {
    const valid: {
      readonly targetPos: THREE.Vector3;
      readonly targetQuat: THREE.Quaternion;
      readonly color: THREE.Color;
    }[] = [];

    for (const plane of planes) {
      const n = new THREE.Vector3(plane.normal[0], plane.normal[1], plane.normal[2]);
      const lenSq = n.lengthSq();
      if (!Number.isFinite(lenSq) || lenSq < 1e-12 || !Number.isFinite(plane.offset)) continue;
      const len = Math.sqrt(lenSq);
      const unitN = n.divideScalar(len);
      const targetPos = unitN.clone().multiplyScalar(-plane.offset / len);
      const targetQuat = new THREE.Quaternion().setFromUnitVectors(Z_AXIS, unitN);
      valid.push({ targetPos, targetQuat, color: getPaletteColor(plane.colorKey) });
    }

    if (valid.length === 0) {
      this.prevPlanes = [];
      return;
    }

    const canTween = step > 0 && this.prevPlanes.length === valid.length;
    const nextPrev: { pos: THREE.Vector3; quat: THREE.Quaternion }[] = [];

    for (let i = 0; i < valid.length; i++) {
      const item = valid[i];
      const currPos = canTween ? this.prevPlanes[i].pos.clone() : item.targetPos.clone();
      const currQuat = canTween ? this.prevPlanes[i].quat.clone() : item.targetQuat.clone();
      nextPrev.push({ pos: currPos.clone(), quat: currQuat.clone() });

      const group = new THREE.Group();
      group.position.copy(currPos);
      group.quaternion.copy(currQuat);

      const quadPos = new Float32Array([
        -PLANE_HALF_SIZE, -PLANE_HALF_SIZE, 0,
        PLANE_HALF_SIZE, -PLANE_HALF_SIZE, 0,
        PLANE_HALF_SIZE, PLANE_HALF_SIZE, 0,
        -PLANE_HALF_SIZE, -PLANE_HALF_SIZE, 0,
        PLANE_HALF_SIZE, PLANE_HALF_SIZE, 0,
        -PLANE_HALF_SIZE, PLANE_HALF_SIZE, 0,
      ]);
      const quadGeom = new THREE.BufferGeometry();
      quadGeom.setAttribute('position', new THREE.BufferAttribute(quadPos, 3));
      group.add(
        new THREE.Mesh(
          quadGeom,
          new THREE.MeshBasicMaterial({
            color: item.color,
            transparent: true,
            opacity: 0.1,
            side: THREE.DoubleSide,
            depthWrite: false,
          }),
        ),
      );

      const gridPoints: number[] = [];
      for (let g = 0; g <= PLANE_GRID_STEPS; g++) {
        const s = -PLANE_HALF_SIZE + (2 * PLANE_HALF_SIZE * g) / PLANE_GRID_STEPS;
        gridPoints.push(s, -PLANE_HALF_SIZE, 0, s, PLANE_HALF_SIZE, 0);
        gridPoints.push(-PLANE_HALF_SIZE, s, 0, PLANE_HALF_SIZE, s, 0);
      }
      const wireGeom = new THREE.BufferGeometry();
      wireGeom.setAttribute('position', new THREE.Float32BufferAttribute(gridPoints, 3));
      group.add(
        new THREE.LineSegments(
          wireGeom,
          new THREE.LineBasicMaterial({ color: item.color, transparent: true, opacity: 0.45 }),
        ),
      );

      this.linksGroup.add(group);
      this.planeStates.push({
        currPos,
        targetPos: item.targetPos,
        currQuat,
        targetQuat: item.targetQuat,
        group,
      });
    }
    this.prevPlanes = nextPrev;
  }

  private buildDecisionGrid(grid: DecisionGridDescriptor): void {
    const { width, depth, xRange, zRange, classes, confidences } = grid;
    if (
      width < 2 ||
      depth < 2 ||
      classes.length < width * depth ||
      confidences.length < width * depth ||
      !Number.isFinite(xRange[0]) ||
      !Number.isFinite(xRange[1]) ||
      !Number.isFinite(zRange[0]) ||
      !Number.isFinite(zRange[1])
    ) {
      return;
    }

    const vertCount = width * depth;
    const positions = new Float32Array(vertCount * 3);
    const colors = new Float32Array(vertCount * 3);
    const tmpColor = new THREE.Color();
    const yFloor = 0.025;

    for (let r = 0; r < depth; r++) {
      const z = zRange[0] + ((zRange[1] - zRange[0]) * r) / (depth - 1);
      for (let c = 0; c < width; c++) {
        const x = xRange[0] + ((xRange[1] - xRange[0]) * c) / (width - 1);
        const idx = r * width + c;
        positions[idx * 3] = x;
        positions[idx * 3 + 1] = yFloor;
        positions[idx * 3 + 2] = z;

        const clsColor = colorForLabel(classes[idx]);
        const conf = Number.isFinite(confidences[idx])
          ? Math.max(0, Math.min(1, confidences[idx]))
          : 0.5;
        tmpColor.copy(PALETTE.dim).lerp(clsColor, 0.25 + 0.75 * conf);
        colors[idx * 3] = tmpColor.r;
        colors[idx * 3 + 1] = tmpColor.g;
        colors[idx * 3 + 2] = tmpColor.b;
      }
    }

    const triIndices: number[] = [];
    for (let r = 0; r < depth - 1; r++) {
      for (let c = 0; c < width - 1; c++) {
        const a = r * width + c;
        const b = a + 1;
        const d = (r + 1) * width + c;
        const e = d + 1;
        triIndices.push(a, d, b, b, d, e);
      }
    }
    const surfGeom = new THREE.BufferGeometry();
    surfGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    surfGeom.setAttribute('color', new THREE.BufferAttribute(colors, 3));
    surfGeom.setIndex(triIndices);
    this.linksGroup.add(
      new THREE.Mesh(
        surfGeom,
        new THREE.MeshBasicMaterial({
          vertexColors: true,
          transparent: true,
          opacity: 0.16,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      ),
    );

    const wirePos: number[] = [];
    const wireCol: number[] = [];
    const pushSeg = (i0: number, i1: number): void => {
      wirePos.push(
        positions[i0 * 3], positions[i0 * 3 + 1], positions[i0 * 3 + 2],
        positions[i1 * 3], positions[i1 * 3 + 1], positions[i1 * 3 + 2],
      );
      wireCol.push(
        colors[i0 * 3], colors[i0 * 3 + 1], colors[i0 * 3 + 2],
        colors[i1 * 3], colors[i1 * 3 + 1], colors[i1 * 3 + 2],
      );
    };
    for (let r = 0; r < depth; r++) {
      for (let c = 0; c < width; c++) {
        const idx = r * width + c;
        if (c + 1 < width) pushSeg(idx, idx + 1);
        if (r + 1 < depth) pushSeg(idx, idx + width);
      }
    }
    const wireGeom = new THREE.BufferGeometry();
    wireGeom.setAttribute('position', new THREE.Float32BufferAttribute(wirePos, 3));
    wireGeom.setAttribute('color', new THREE.Float32BufferAttribute(wireCol, 3));
    this.linksGroup.add(
      new THREE.LineSegments(
        wireGeom,
        new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.28 }),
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
    const origin = new THREE.Vector3(ox, oy, oz);

    const vecCount = Math.floor(eigen.length / 3);
    const axisColors = [PALETTE.amber, PALETTE.cyan, PALETTE.magenta];
    const canTween = payload.step > 0 && this.prevEigenTips.length === vecCount;
    const nextPrev: THREE.Vector3[] = [];
    const lengths = payload.eigenvectorLengths;

    for (let i = 0; i < vecCount; i++) {
      const lenScale =
        lengths && i < lengths.length && Number.isFinite(lengths[i]) ? lengths[i] : 1;
      const vx = eigen[i * 3] * lenScale;
      const vy = eigen[i * 3 + 1] * lenScale;
      const vz = eigen[i * 3 + 2] * lenScale;
      const color = axisColors[i % axisColors.length];
      const targetTip = new THREE.Vector3(ox + vx, oy + vy, oz + vz);
      const currTip = canTween ? this.prevEigenTips[i].clone() : targetTip.clone();
      nextPrev.push(currTip.clone());

      const lineCoords = new Float32Array([
        origin.x, origin.y, origin.z,
        currTip.x, currTip.y, currTip.z,
      ]);
      const lineGeom = new THREE.BufferGeometry();
      lineGeom.setAttribute('position', new THREE.BufferAttribute(lineCoords, 3));
      const line = new THREE.Line(lineGeom, new THREE.LineBasicMaterial({ color }));
      this.markersGroup.add(line);

      const tip = new THREE.Mesh(
        new THREE.BoxGeometry(0.16, 0.16, 0.16),
        new THREE.MeshBasicMaterial({ color }),
      );
      tip.position.copy(currTip);
      this.markersGroup.add(tip);

      const label = createTextSprite(`PC${i + 1}`, color, 0.26);
      label.position.set(currTip.x, currTip.y + 0.28, currTip.z);
      this.markersGroup.add(label);

      this.eigenStates.push({
        origin,
        currTip,
        targetTip,
        line,
        lineCoords,
        tip,
        label,
      });
    }
    this.prevEigenTips = nextPrev;
  }

  private buildProjectionDrops(targets: Float32Array, count: number): void {
    if (!this.currPositions) return;
    const dropCoords = new Float32Array(count * 6);
    for (let i = 0; i < count; i++) {
      dropCoords[i * 6] = this.currPositions[i * 3];
      dropCoords[i * 6 + 1] = this.currPositions[i * 3 + 1];
      dropCoords[i * 6 + 2] = this.currPositions[i * 3 + 2];
      dropCoords[i * 6 + 3] = targets[i * 3];
      dropCoords[i * 6 + 4] = targets[i * 3 + 1];
      dropCoords[i * 6 + 5] = targets[i * 3 + 2];
    }
    const lineGeom = new THREE.BufferGeometry();
    lineGeom.setAttribute('position', new THREE.BufferAttribute(dropCoords, 3));
    const line = new THREE.LineSegments(
      lineGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.cyan, transparent: true, opacity: 0.38 }),
    );
    this.projDropLine = line;
    this.projDropCoords = dropCoords;
    this.projTargets = targets.slice(0, count * 3);
    this.linksGroup.add(line);

    const shadowMesh = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color: PALETTE.cyan, transparent: true, opacity: 0.72 }),
      count,
    );
    const size = POINT_RADIUS * 0.9;
    for (let i = 0; i < count; i++) {
      this.tmpMatrix.makeScale(size, size, size);
      this.tmpMatrix.setPosition(targets[i * 3], targets[i * 3 + 1], targets[i * 3 + 2]);
      shadowMesh.setMatrixAt(i, this.tmpMatrix);
    }
    shadowMesh.instanceMatrix.needsUpdate = true;
    shadowMesh.frustumCulled = false;
    this.linksGroup.add(shadowMesh);
  }

  private buildEllipsoids(
    ellipsoids: NonNullable<PointCloudPayload['ellipsoids']>,
    step: number,
  ): void {
    const canTween = step > 0 && this.prevEllipsoids.length === ellipsoids.length;
    const nextPrev: { center: THREE.Vector3; axes: THREE.Vector3; rotY: number }[] = [];

    for (let eIdx = 0; eIdx < ellipsoids.length; eIdx++) {
      const ell = ellipsoids[eIdx];
      const color = getPaletteColor(ell.colorKey);
      const targetCenter = new THREE.Vector3(ell.center[0], ell.center[1], ell.center[2]);
      const targetAxes = new THREE.Vector3(
        Math.max(1e-4, ell.axes[0]),
        Math.max(1e-4, ell.axes[1]),
        Math.max(1e-4, ell.axes[2]),
      );
      const targetRotY = ell.rotationY !== undefined && Number.isFinite(ell.rotationY)
        ? -ell.rotationY
        : 0;

      const currCenter = canTween ? this.prevEllipsoids[eIdx].center.clone() : targetCenter.clone();
      const currAxes = canTween ? this.prevEllipsoids[eIdx].axes.clone() : targetAxes.clone();
      const currRotY = canTween ? this.prevEllipsoids[eIdx].rotY : targetRotY;
      nextPrev.push({
        center: currCenter.clone(),
        axes: currAxes.clone(),
        rotY: currRotY,
      });

      const segments: number[] = [];
      for (let i = 0; i < RING_SEGMENTS; i++) {
        const a0 = (i / RING_SEGMENTS) * Math.PI * 2;
        const a1 = ((i + 1) / RING_SEGMENTS) * Math.PI * 2;
        const c0 = Math.cos(a0);
        const s0 = Math.sin(a0);
        const c1 = Math.cos(a1);
        const s1 = Math.sin(a1);

        // Unit XY, XZ, YZ rings around local origin
        segments.push(c0, s0, 0, c1, s1, 0);
        segments.push(c0, 0, s0, c1, 0, s1);
        segments.push(0, c0, s0, 0, c1, s1);
      }

      if (ell.rotationY !== undefined) {
        segments.push(-1, 0, 0, 1, 0, 0);
        segments.push(0, 0, -1, 0, 0, 1);
      }

      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(segments, 3));
      const group = new THREE.Group();
      group.position.copy(currCenter);
      group.scale.copy(currAxes);
      group.rotation.y = currRotY;
      group.add(
        new THREE.LineSegments(
          geom,
          new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.65 }),
        ),
      );
      this.linksGroup.add(group);

      this.ellipsoidStates.push({
        currCenter,
        targetCenter,
        currAxes,
        targetAxes,
        currRotY,
        targetRotY,
        group,
      });
    }
    this.prevEllipsoids = nextPrev;
  }
}

export { PointCloudView as PointCloudAndBoundaryView };

function colorForLabel(label: number): THREE.Color {
  if (label < 0) return PALETTE.dim;
  return LABEL_COLORS[label % LABEL_COLORS.length];
}

function visibleTokenGlyph(s: string): string {
  return s.replace(/ /g, '␣').replace(/\n/g, '⏎');
}

function getPaletteColor(key: PaletteColorKey): THREE.Color {
  return PALETTE[key] ?? PALETTE.phosphor;
}

function clearGroupChildren(group: THREE.Group): void {
  for (const child of [...group.children]) {
    disposeObject(child);
  }
}
