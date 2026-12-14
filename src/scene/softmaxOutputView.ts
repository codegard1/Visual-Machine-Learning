import * as THREE from 'three';
import { disposeObject } from './dispose';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';
import type { FixtureFootprint, PipelineBounds, VisualizationSceneHandle } from './types';

export interface SoftmaxOutputPayload {
  readonly probabilities: Float32Array;
  readonly targetIndex?: number;
}

const NODE_GAP = 0.55;
const NODE_SIZE = 0.3;
const PANEL_BASE_Y = 0.9;
const SMOOTHING = 10;

/**
 * Reusable 3D CAD `SOFTMAX` output fixture for any language-model core architecture
 * (e.g., `Tiny Transformer`, `Char-MLP`). Renders the vocabulary grid with probability-scaled
 * amber nodes, token glyphs, and a cyan ground-truth target bracket.
 */
export class SoftmaxOutputView implements VisualizationSceneHandle {
  readonly kind = 'network' as const;
  readonly root = new THREE.Group();

  private readonly vocabSize: number;
  private readonly cols: number;
  private readonly rows: number;
  private readonly positions: Float32Array;
  private readonly display: Float32Array;
  private readonly target: Float32Array;
  private readonly mesh: THREE.InstancedMesh;
  private readonly targetMarker: THREE.LineSegments;
  private readonly halfW: number;
  private readonly topY: number;

  constructor(vocab: readonly string[], labelPrefix = 'SOFTMAX') {
    this.root.name = 'softmax-output-view';
    this.vocabSize = Math.max(1, vocab.length);
    this.cols = Math.max(1, Math.ceil(Math.sqrt(this.vocabSize)));
    this.rows = Math.max(1, Math.ceil(this.vocabSize / this.cols));

    this.positions = new Float32Array(this.vocabSize * 3);
    this.display = new Float32Array(this.vocabSize);
    this.target = new Float32Array(this.vocabSize);

    for (let i = 0; i < this.vocabSize; i++) {
      const c = i % this.cols;
      const r = Math.floor(i / this.cols);
      this.positions[i * 3] = 0;
      this.positions[i * 3 + 1] = PANEL_BASE_Y + (this.rows - 1 - r) * NODE_GAP;
      this.positions[i * 3 + 2] = (c - (this.cols - 1) / 2) * NODE_GAP;
    }

    this.mesh = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
      this.vocabSize,
    );
    this.mesh.count = this.vocabSize;
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    const black = new THREE.Color(0, 0, 0);
    for (let i = 0; i < this.vocabSize; i++) this.mesh.setColorAt(i, black);
    this.mesh.frustumCulled = false;
    this.root.add(this.mesh);

    // Wireframe cells
    const cellBox = new THREE.BoxGeometry(NODE_SIZE, NODE_SIZE, NODE_SIZE);
    const cellEdges = new THREE.EdgesGeometry(cellBox);
    cellBox.dispose();
    const edgePos = cellEdges.getAttribute('position').array;
    const merged = new Float32Array(edgePos.length * this.vocabSize);
    for (let i = 0; i < this.vocabSize; i++) {
      for (let v = 0; v < edgePos.length; v += 3) {
        const o = i * edgePos.length + v;
        merged[o] = edgePos[v] + this.positions[i * 3];
        merged[o + 1] = edgePos[v + 1] + this.positions[i * 3 + 1];
        merged[o + 2] = edgePos[v + 2] + this.positions[i * 3 + 2];
      }
    }
    cellEdges.dispose();
    const cellGeom = new THREE.BufferGeometry();
    cellGeom.setAttribute('position', new THREE.BufferAttribute(merged, 3));
    this.root.add(new THREE.LineSegments(cellGeom, new THREE.LineBasicMaterial({ color: PALETTE.dim })));

    // Panel frame and floor footprint
    this.halfW = (this.cols * NODE_GAP) / 2;
    this.topY = PANEL_BASE_Y + (this.rows - 0.5) * NODE_GAP;
    const bottom = PANEL_BASE_Y - NODE_GAP / 2;
    const frame = [
      [0, bottom, -this.halfW], [0, bottom, this.halfW],
      [0, bottom, this.halfW], [0, this.topY, this.halfW],
      [0, this.topY, this.halfW], [0, this.topY, -this.halfW],
      [0, this.topY, -this.halfW], [0, bottom, -this.halfW],
      [0, bottom, -this.halfW], [0, 0, -this.halfW],
      [0, bottom, this.halfW], [0, 0, this.halfW],
      [-0.3, 0, -this.halfW], [0.3, 0, -this.halfW],
      [-0.3, 0, this.halfW], [0.3, 0, this.halfW],
      [0, 0, -this.halfW], [0, 0, this.halfW],
    ].flat();
    const frameGeom = new THREE.BufferGeometry();
    frameGeom.setAttribute('position', new THREE.Float32BufferAttribute(frame, 3));
    this.root.add(new THREE.LineSegments(frameGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })));

    const title = createTextSprite(`${labelPrefix} ${this.vocabSize}`, PALETTE.phosphor, 0.32);
    title.position.set(0, this.topY + 0.5, 0);
    this.root.add(title);

    for (let i = 0; i < this.vocabSize; i++) {
      const tok = vocab[i] ?? '?';
      const glyph = createTextSprite(tok === ' ' ? '␣' : tok, PALETTE.amber, 0.22);
      glyph.position.set(0.35, this.positions[i * 3 + 1] + 0.12, this.positions[i * 3 + 2] + 0.12);
      this.root.add(glyph);
    }

    const markerBox = new THREE.BoxGeometry(NODE_GAP, NODE_GAP, NODE_GAP);
    const markerGeom = new THREE.EdgesGeometry(markerBox);
    markerBox.dispose();
    this.targetMarker = new THREE.LineSegments(
      markerGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
    );
    this.targetMarker.visible = false;
    this.root.add(this.targetMarker);
  }

  apply(payload: SoftmaxOutputPayload): void {
    const n = Math.min(this.vocabSize, payload.probabilities.length);
    for (let i = 0; i < n; i++) {
      this.target[i] = Math.max(0, Math.min(1, payload.probabilities[i]));
    }
    if (
      payload.targetIndex !== undefined &&
      payload.targetIndex >= 0 &&
      payload.targetIndex < this.vocabSize
    ) {
      this.targetMarker.position.fromArray(this.positions, payload.targetIndex * 3);
      this.targetMarker.visible = true;
    } else {
      this.targetMarker.visible = false;
    }
  }

  update(dt: number): void {
    const k = 1 - Math.exp(-Math.max(0.001, dt) * SMOOTHING);
    const color = new THREE.Color();
    const matrix = new THREE.Matrix4();
    for (let i = 0; i < this.vocabSize; i++) {
      const a = (this.display[i] += (this.target[i] - this.display[i]) * k);
      const mag = Math.min(1, Math.abs(a));
      const s = NODE_SIZE * (0.25 + 0.75 * mag);
      matrix.makeScale(s, s, s);
      matrix.setPosition(this.positions[i * 3], this.positions[i * 3 + 1], this.positions[i * 3 + 2]);
      this.mesh.setMatrixAt(i, matrix);
      color.copy(PALETTE.amber).multiplyScalar(0.25 + 0.75 * mag);
      this.mesh.setColorAt(i, color);
    }
    this.mesh.instanceMatrix.needsUpdate = true;
    if (this.mesh.instanceColor) this.mesh.instanceColor.needsUpdate = true;
  }

  /** Exposes local-space node positions (xyz triples) for upstream projection fan-out lines. */
  getLocalNodePositions(): Float32Array {
    return this.positions;
  }

  /** Exposes current target probabilities for weighting upstream LM-head projection lines. */
  getTargetProbabilities(): Float32Array {
    return this.target;
  }

  clearTransient(): void {
    this.display.fill(0);
    this.target.fill(0);
    this.targetMarker.visible = false;
  }

  getFootprint(): FixtureFootprint {
    return {
      widthX: 2.2,
      depthZ: Math.max(3.6, this.halfW * 2 + 1.0),
      heightY: this.topY + 1.2,
    };
  }

  getBounds(): PipelineBounds {
    const fp = this.getFootprint();
    return {
      minX: -fp.widthX / 2,
      maxX: fp.widthX / 2,
      minZ: -fp.depthZ / 2,
      maxZ: fp.depthZ / 2,
      maxY: fp.heightY,
    };
  }

  dispose(): void {
    disposeObject(this.root);
    this.root.clear();
  }
}
