import * as THREE from 'three';
import type { GridWorldPayload } from '../telemetry/types';
import { disposeObject } from './dispose';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';
import type { ViewOptions, VisualizationScene } from './types';

const CELL_GAP = 1.2;
const TILE_SIZE = 0.96;
const MIN_VALUE_HEIGHT = 0.08;
const MAX_VALUE_HEIGHT = 2.0;
const WALL_HEIGHT = 1.35;
const BASE_Y = 0.06;

// Matches GridWorldPayload.policy: 0=N (-Z), 1=E (+X), 2=S (+Z), 3=W (-X)
const DIR_XZ: readonly (readonly [number, number])[] = [
  [0, -1],
  [1, 0],
  [0, 1],
  [-1, 0],
];

/**
 * 3D isometric CAD GridWorld visualization: value-extruded tile bars, wall
 * monoliths, directional policy arrows, goal beacon, and glowing agent path trace.
 */
export class GridWorldView implements VisualizationScene<GridWorldPayload> {
  readonly kind = 'gridworld' as const;
  readonly root = new THREE.Group();

  private readonly boardGroup = new THREE.Group();
  private readonly policyGroup = new THREE.Group();
  private readonly traceGroup = new THREE.Group();
  private agentBeacon: THREE.LineSegments | null = null;
  private pathCoords: Float32Array = new Float32Array(0);
  private elapsed = 0;

  constructor() {
    this.root.name = 'gridworld';
    this.boardGroup.name = 'gridworld-board';
    this.policyGroup.name = 'gridworld-policy';
    this.traceGroup.name = 'gridworld-trace';
    this.root.add(this.boardGroup, this.policyGroup, this.traceGroup);
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') {
      this.policyGroup.visible = Boolean(value);
    } else if (key === 'pulses') {
      this.traceGroup.visible = Boolean(value);
    }
  }

  apply(payload: GridWorldPayload): void {
    clearGroupChildren(this.boardGroup);
    clearGroupChildren(this.policyGroup);
    clearGroupChildren(this.traceGroup);
    this.agentBeacon = null;
    this.pathCoords = new Float32Array(0);

    const rows = Math.max(0, Math.trunc(payload.rows));
    const cols = Math.max(0, Math.trunc(payload.cols));
    const total = rows * cols;
    if (total === 0) return;

    const cellCenterX = (c: number) => (c - (cols - 1) / 2) * CELL_GAP;
    const cellCenterZ = (r: number) => (r - (rows - 1) / 2) * CELL_GAP;

    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < Math.min(total, payload.values.length); i++) {
      if (payload.walls[i] === 1) continue;
      const v = payload.values[i];
      if (!Number.isFinite(v)) continue;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    if (!Number.isFinite(minV)) {
      minV = 0;
      maxV = 1;
    }
    const spanV = Math.max(maxV - minV, 1e-6);

    const openIndices: number[] = [];
    const wallIndices: number[] = [];
    for (let i = 0; i < total; i++) {
      if (payload.walls[i] === 1) wallIndices.push(i);
      else openIndices.push(i);
    }

    const tileHeights = new Float32Array(total);
    const matrix = new THREE.Matrix4();
    const tmpColor = new THREE.Color();

    if (openIndices.length > 0) {
      const openMesh = new THREE.InstancedMesh(
        new THREE.BoxGeometry(1, 1, 1),
        new THREE.MeshBasicMaterial({ color: 0xffffff }),
        openIndices.length,
      );
      openIndices.forEach((idx, instanceIdx) => {
        const r = Math.floor(idx / cols);
        const c = idx % cols;
        const raw = idx < payload.values.length && Number.isFinite(payload.values[idx]) ? payload.values[idx] : minV;
        const norm = Math.max(0, Math.min(1, (raw - minV) / spanV));
        const h = MIN_VALUE_HEIGHT + norm * (MAX_VALUE_HEIGHT - MIN_VALUE_HEIGHT);
        tileHeights[idx] = h;

        matrix.makeScale(TILE_SIZE, h, TILE_SIZE);
        matrix.setPosition(cellCenterX(c), BASE_Y + h / 2, cellCenterZ(r));
        openMesh.setMatrixAt(instanceIdx, matrix);

        if (idx === payload.goalIndex) {
          tmpColor.copy(PALETTE.amber);
        } else {
          tmpColor.copy(PALETTE.dim).lerp(PALETTE.phosphor, 0.2 + 0.8 * norm);
        }
        openMesh.setColorAt(instanceIdx, tmpColor);
      });
      openMesh.instanceMatrix.needsUpdate = true;
      if (openMesh.instanceColor) openMesh.instanceColor.needsUpdate = true;
      openMesh.frustumCulled = false;
      this.boardGroup.add(openMesh);
    }

    // Wall monoliths
    if (wallIndices.length > 0) {
      const wallBox = new THREE.BoxGeometry(TILE_SIZE * 0.92, WALL_HEIGHT, TILE_SIZE * 0.92);
      const wallEdges = new THREE.EdgesGeometry(wallBox);
      wallBox.dispose();
      const edgePos = wallEdges.getAttribute('position').array;
      const merged = new Float32Array(edgePos.length * wallIndices.length);
      wallIndices.forEach((idx, wIdx) => {
        const r = Math.floor(idx / cols);
        const c = idx % cols;
        const cx = cellCenterX(c);
        const cy = BASE_Y + WALL_HEIGHT / 2;
        const cz = cellCenterZ(r);
        for (let v = 0; v < edgePos.length; v += 3) {
          const out = wIdx * edgePos.length + v;
          merged[out] = edgePos[v] + cx;
          merged[out + 1] = edgePos[v + 1] + cy;
          merged[out + 2] = edgePos[v + 2] + cz;
        }
      });
      wallEdges.dispose();
      const wallGeom = new THREE.BufferGeometry();
      wallGeom.setAttribute('position', new THREE.BufferAttribute(merged, 3));
      this.boardGroup.add(
        new THREE.LineSegments(wallGeom, new THREE.LineBasicMaterial({ color: PALETTE.magenta })),
      );
    }

    // Board wireframe grid
    const halfW = (cols * CELL_GAP) / 2;
    const halfD = (rows * CELL_GAP) / 2;
    const gridLines: number[] = [];
    for (let r = 0; r <= rows; r++) {
      const z = -halfD + r * CELL_GAP;
      gridLines.push(-halfW, BASE_Y, z, halfW, BASE_Y, z);
    }
    for (let c = 0; c <= cols; c++) {
      const x = -halfW + c * CELL_GAP;
      gridLines.push(x, BASE_Y, -halfD, x, BASE_Y, halfD);
    }
    const gridGeom = new THREE.BufferGeometry();
    gridGeom.setAttribute('position', new THREE.Float32BufferAttribute(gridLines, 3));
    this.boardGroup.add(
      new THREE.LineSegments(gridGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })),
    );

    // Goal marker + label
    if (payload.goalIndex >= 0 && payload.goalIndex < total) {
      const gr = Math.floor(payload.goalIndex / cols);
      const gc = payload.goalIndex % cols;
      const gx = cellCenterX(gc);
      const gz = cellCenterZ(gr);
      const gy = BASE_Y + (tileHeights[payload.goalIndex] || MIN_VALUE_HEIGHT);

      const goalBox = new THREE.BoxGeometry(TILE_SIZE * 0.72, 0.35, TILE_SIZE * 0.72);
      const goalEdges = new THREE.EdgesGeometry(goalBox);
      goalBox.dispose();
      const goalFrame = new THREE.LineSegments(
        goalEdges,
        new THREE.LineBasicMaterial({ color: PALETTE.amber }),
      );
      goalFrame.position.set(gx, gy + 0.24, gz);
      this.boardGroup.add(goalFrame);

      const goalLabel = createTextSprite('GOAL', PALETTE.amber, 0.28);
      goalLabel.position.set(gx, gy + 0.68, gz);
      this.boardGroup.add(goalLabel);
    }

    // Policy arrows
    const arrowPos: number[] = [];
    for (let idx = 0; idx < total; idx++) {
      if (payload.walls[idx] === 1 || idx === payload.goalIndex) continue;
      const action = idx < payload.policy.length ? payload.policy[idx] : -1;
      if (action < 0 || action >= DIR_XZ.length) continue;

      const r = Math.floor(idx / cols);
      const c = idx % cols;
      const cx = cellCenterX(c);
      const cz = cellCenterZ(r);
      const y = BASE_Y + tileHeights[idx] + 0.14;
      const [dx, dz] = DIR_XZ[action];
      const len = 0.32;
      const tipX = cx + dx * len;
      const tipZ = cz + dz * len;
      const tailX = cx - dx * (len * 0.55);
      const tailZ = cz - dz * (len * 0.55);
      const px = -dz * 0.12;
      const pz = dx * 0.12;

      // Shaft + arrowhead wings
      arrowPos.push(tailX, y, tailZ, tipX, y, tipZ);
      arrowPos.push(tipX, y, tipZ, tipX - dx * 0.14 + px, y, tipZ - dz * 0.14 + pz);
      arrowPos.push(tipX, y, tipZ, tipX - dx * 0.14 - px, y, tipZ - dz * 0.14 - pz);
    }
    if (arrowPos.length > 0) {
      const arrowGeom = new THREE.BufferGeometry();
      arrowGeom.setAttribute('position', new THREE.Float32BufferAttribute(arrowPos, 3));
      this.policyGroup.add(
        new THREE.LineSegments(arrowGeom, new THREE.LineBasicMaterial({ color: PALETTE.phosphor })),
      );
    }

    // Agent trace path
    const validPath = payload.agentPath.filter((idx) => idx >= 0 && idx < total);
    if (validPath.length > 0) {
      const coords = new Float32Array(validPath.length * 3);
      validPath.forEach((idx, i) => {
        const r = Math.floor(idx / cols);
        const c = idx % cols;
        coords[i * 3] = cellCenterX(c);
        coords[i * 3 + 1] = BASE_Y + tileHeights[idx] + 0.28;
        coords[i * 3 + 2] = cellCenterZ(r);
      });
      this.pathCoords = coords;

      if (validPath.length >= 2) {
        const pathGeom = new THREE.BufferGeometry();
        pathGeom.setAttribute('position', new THREE.BufferAttribute(coords, 3));
        this.traceGroup.add(
          new THREE.Line(pathGeom, new THREE.LineBasicMaterial({ color: PALETTE.cyan })),
        );
      }

      const agentBox = new THREE.BoxGeometry(0.32, 0.32, 0.32);
      const agentEdges = new THREE.EdgesGeometry(agentBox);
      agentBox.dispose();
      const beacon = new THREE.LineSegments(
        agentEdges,
        new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
      );
      const last = (validPath.length - 1) * 3;
      beacon.position.set(coords[last], coords[last + 1], coords[last + 2]);
      this.agentBeacon = beacon;
      this.traceGroup.add(beacon);
    }
  }

  clearTransient(): void {
    clearGroupChildren(this.traceGroup);
    this.agentBeacon = null;
    this.pathCoords = new Float32Array(0);
  }

  update(dt: number): void {
    this.elapsed += dt;
    if (this.agentBeacon && this.pathCoords.length >= 3) {
      const s = 1 + 0.16 * Math.sin(this.elapsed * 5);
      this.agentBeacon.scale.setScalar(s);
    }
  }

  getFootprint() {
    return { widthX: 10.0, depthZ: 10.0, heightY: 5.0 };
  }

  getBounds() {
    return { minX: -5.0, maxX: 5.0, minZ: -5.0, maxZ: 5.0, maxY: 5.0 };
  }

  dispose(): void {
    this.agentBeacon = null;
    this.pathCoords = new Float32Array(0);
    disposeObject(this.root);
  }
}

function clearGroupChildren(group: THREE.Group): void {
  for (const child of [...group.children]) {
    disposeObject(child);
  }
}
