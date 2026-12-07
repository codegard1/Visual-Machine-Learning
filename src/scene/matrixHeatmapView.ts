import * as THREE from 'three';
import type { MatrixHeatmapPayload } from '../telemetry/types';
import { disposeObject } from './dispose';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';
import type { ViewOptions, VisualizationScene } from './types';

const CELL_GAP = 0.85;
const TILE_WIDTH = 0.68;
const MAX_HEIGHT = 2.6;
const MIN_HEIGHT = 0.08;
const BASE_Y = 0.15;

/**
 * 3D CAD instanced heatmap grid for attention maps, CNN filter banks, and
 * confusion matrices. Updates tile heights/colors in place when dimensions match,
 * and disposes/rebuilds cleanly when matrix dimensions or labels change.
 */
export class MatrixHeatmapView implements VisualizationScene<MatrixHeatmapPayload> {
  readonly kind = 'matrix-heatmap' as const;
  readonly root = new THREE.Group();

  private readonly tilesGroup = new THREE.Group();
  private readonly frameGroup = new THREE.Group();
  private mesh: THREE.InstancedMesh | null = null;
  private tilePositions = new Float32Array(0);
  private currentHeights = new Float32Array(0);
  private targetHeights = new Float32Array(0);
  private structureSignature = '';
  private rows = 0;
  private cols = 0;
  private hasValues = false;

  constructor() {
    this.root.name = 'matrix-heatmap';
    this.tilesGroup.name = 'matrix-heatmap-tiles';
    this.frameGroup.name = 'matrix-heatmap-frame';
    this.root.add(this.tilesGroup, this.frameGroup);
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') {
      this.frameGroup.visible = Boolean(value);
    }
  }

  apply(payload: MatrixHeatmapPayload): void {
    const sig = [
      payload.label,
      payload.rows,
      payload.cols,
      (payload.rowLabels ?? []).join('|'),
      (payload.colLabels ?? []).join('|'),
    ].join('::');

    if (sig !== this.structureSignature) {
      this.structureSignature = sig;
      this.rebuildStructure(payload);
    }

    const total = this.rows * this.cols;
    if (total === 0 || !this.mesh) return;

    this.hasValues = true;
    let maxAbs = 1e-6;
    for (let i = 0; i < Math.min(total, payload.values.length); i++) {
      const v = payload.values[i];
      if (Number.isFinite(v)) maxAbs = Math.max(maxAbs, Math.abs(v));
    }

    const tmpColor = new THREE.Color();
    for (let i = 0; i < total; i++) {
      const raw = i < payload.values.length && Number.isFinite(payload.values[i]) ? payload.values[i] : 0;
      const mag = Math.min(1, Math.abs(raw) / maxAbs);
      this.targetHeights[i] = MIN_HEIGHT + mag * MAX_HEIGHT;
      const base = raw >= 0 ? PALETTE.phosphor : PALETTE.magenta;
      tmpColor.copy(PALETTE.dim).lerp(base, 0.25 + 0.75 * mag);
      this.mesh.setColorAt(i, tmpColor);
    }
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
    this.syncMatrices(1);
  }

  clearTransient(): void {
    this.currentHeights.fill(MIN_HEIGHT);
    this.syncMatrices(1);
  }

  update(dt: number): void {
    const k = 1 - Math.exp(-dt * 10);
    this.syncMatrices(k);
  }

  getFootprint() {
    return { widthX: 10.5, depthZ: 9.0, heightY: 5.5 };
  }

  getBounds() {
    return { minX: -5.25, maxX: 5.25, minZ: -4.5, maxZ: 4.5, maxY: 5.5 };
  }

  dispose(): void {
    this.mesh = null;
    this.tilePositions = new Float32Array(0);
    this.currentHeights = new Float32Array(0);
    this.targetHeights = new Float32Array(0);
    this.hasValues = false;
    disposeObject(this.root);
  }

  private rebuildStructure(payload: MatrixHeatmapPayload): void {
    clearGroupChildren(this.tilesGroup);
    clearGroupChildren(this.frameGroup);
    this.mesh = null;

    this.rows = Math.max(0, Math.trunc(payload.rows));
    this.cols = Math.max(0, Math.trunc(payload.cols));
    const total = this.rows * this.cols;
    this.tilePositions = new Float32Array(total * 2);
    this.currentHeights = new Float32Array(total).fill(MIN_HEIGHT);
    this.targetHeights = new Float32Array(total).fill(MIN_HEIGHT);

    if (total === 0) return;

    for (let r = 0; r < this.rows; r++) {
      const z = (r - (this.rows - 1) / 2) * CELL_GAP;
      for (let c = 0; c < this.cols; c++) {
        const x = (c - (this.cols - 1) / 2) * CELL_GAP;
        const idx = r * this.cols + c;
        this.tilePositions[idx * 2] = x;
        this.tilePositions[idx * 2 + 1] = z;
      }
    }

    const mesh = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
      total,
    );
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    mesh.frustumCulled = false;
    this.mesh = mesh;
    this.tilesGroup.add(mesh);

    // Wireframe floor grid around cells
    const halfW = (this.cols * CELL_GAP) / 2;
    const halfD = (this.rows * CELL_GAP) / 2;
    const lines: number[] = [];
    for (let r = 0; r <= this.rows; r++) {
      const z = -halfD + r * CELL_GAP;
      lines.push(-halfW, BASE_Y, z, halfW, BASE_Y, z);
    }
    for (let c = 0; c <= this.cols; c++) {
      const x = -halfW + c * CELL_GAP;
      lines.push(x, BASE_Y, -halfD, x, BASE_Y, halfD);
    }
    const gridGeom = new THREE.BufferGeometry();
    gridGeom.setAttribute('position', new THREE.Float32BufferAttribute(lines, 3));
    this.frameGroup.add(
      new THREE.LineSegments(gridGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })),
    );

    const title = createTextSprite(payload.label, PALETTE.phosphor, 0.34);
    title.position.set(0, BASE_Y + MAX_HEIGHT + 0.75, -halfD);
    this.frameGroup.add(title);

    if (payload.colLabels) {
      for (let c = 0; c < Math.min(this.cols, payload.colLabels.length); c++) {
        const x = (c - (this.cols - 1) / 2) * CELL_GAP;
        const lbl = createTextSprite(payload.colLabels[c] || '?', PALETTE.cyan, 0.24);
        lbl.position.set(x, BASE_Y + 0.1, halfD + 0.45);
        this.frameGroup.add(lbl);
      }
    }
    if (payload.rowLabels) {
      for (let r = 0; r < Math.min(this.rows, payload.rowLabels.length); r++) {
        const z = (r - (this.rows - 1) / 2) * CELL_GAP;
        const lbl = createTextSprite(payload.rowLabels[r] || '?', PALETTE.amber, 0.24);
        lbl.position.set(-halfW - 0.5, BASE_Y + 0.1, z);
        this.frameGroup.add(lbl);
      }
    }
  }

  private syncMatrices(lerpFactor: number): void {
    if (!this.mesh || (!this.hasValues && this.targetHeights.length === 0)) return;
    const total = this.rows * this.cols;
    const matrix = new THREE.Matrix4();
    for (let i = 0; i < total; i++) {
      const h = (this.currentHeights[i] += (this.targetHeights[i] - this.currentHeights[i]) * lerpFactor);
      const x = this.tilePositions[i * 2];
      const z = this.tilePositions[i * 2 + 1];
      matrix.makeScale(TILE_WIDTH, h, TILE_WIDTH);
      matrix.setPosition(x, BASE_Y + h / 2, z);
      this.mesh.setMatrixAt(i, matrix);
    }
    this.mesh.instanceMatrix.needsUpdate = true;
  }
}

function clearGroupChildren(group: THREE.Group): void {
  for (const child of [...group.children]) {
    disposeObject(child);
  }
}
