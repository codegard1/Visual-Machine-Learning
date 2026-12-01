import * as THREE from 'three';
import type {
  ConnectionDescriptor,
  LayerDescriptor,
  NetworkPayload,
  NetworkTopology,
  TrainingSnapshot,
} from '../telemetry/types';
import { disposeObject } from './dispose';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';
import type { ViewOptions, VisualizationScene } from './types';

const LAYER_SPACING = 6;
const NODE_GAP = 0.55;
const NODE_SIZE = 0.3;
const PANEL_BASE_Y = 0.9;
const PULSE_POOL = 768;
const PULSES_PER_CONNECTION = 28;
const PULSE_DURATION = 0.8;
const PULSE_SPAWN_INTERVAL = 0.12;
const ACTIVATION_SMOOTHING = 10;

interface LayerView {
  readonly desc: LayerDescriptor;
  readonly mesh: THREE.InstancedMesh;
  /** World-space node centres (xyz triples). */
  readonly positions: Float32Array;
  /** Smoothed, normalised activations in [-1, 1] currently displayed. */
  readonly display: Float32Array;
  /** Latest normalised target activations. */
  readonly target: Float32Array;
  /** Raw activations of the latest snapshot (for pulse weighting). */
  raw: Float32Array;
}

interface ConnectionView {
  readonly desc: ConnectionDescriptor;
  readonly from: LayerView;
  readonly to: LayerView;
  readonly lines: THREE.LineSegments;
  readonly colors: THREE.BufferAttribute;
  /** Latest signed weights (rows x cols), used to pick pulse paths. */
  weights: Float32Array;
}

/**
 * 3D representation of a `NetworkTopology`: one vertical "panel" of nodes per
 * layer, line segments for every weight, and pooled point "pulses" that
 * travel along the strongest contributions of the current probe example.
 *
 * Build one per topology; call `dispose()` before replacing it.
 *
 * EXTENSION POINT (Antigravity): add new visual channels (gradients, attention
 * arcs) by adding fields to `TrainingSnapshot` and handling them in `apply()`.
 */
export class NetworkView implements VisualizationScene<NetworkPayload> {
  readonly kind = 'network' as const;
  readonly root = new THREE.Group();
  private readonly layers: LayerView[] = [];
  private readonly connections: ConnectionView[] = [];
  private readonly linksGroup = new THREE.Group();
  private readonly targetMarker: THREE.LineSegments;
  private readonly topology: NetworkTopology;

  // Pulse pool (struct-of-arrays).
  private readonly pulseFrom = new Float32Array(PULSE_POOL * 3);
  private readonly pulseTo = new Float32Array(PULSE_POOL * 3);
  private readonly pulseAge = new Float32Array(PULSE_POOL).fill(Infinity);
  private readonly pulseColor = new Float32Array(PULSE_POOL * 3);
  private readonly pulsePoints: THREE.Points;
  private readonly pulsePositionAttr: THREE.BufferAttribute;
  private readonly pulseColorAttr: THREE.BufferAttribute;
  private pulseCursor = 0;
  private sinceSpawn = Infinity;
  private pendingSpawn = false;

  constructor(topology: NetworkTopology) {
    this.topology = topology;
    this.root.name = 'network';
    const n = topology.layers.length;
    topology.layers.forEach((desc, i) => {
      this.layers.push(this.buildLayer(desc, (i - (n - 1) / 2) * LAYER_SPACING));
    });
    this.root.add(this.linksGroup);
    for (const desc of topology.connections) {
      const from = this.layers.find((l) => l.desc.id === desc.fromLayer);
      const to = this.layers.find((l) => l.desc.id === desc.toLayer);
      if (!from || !to) throw new Error(`Connection ${desc.id} references unknown layer`);
      this.connections.push(this.buildConnection(desc, from, to));
    }

    // Bracket highlighting the ground-truth next token on the output layer.
    const markerGeom = new THREE.EdgesGeometry(new THREE.BoxGeometry(NODE_GAP, NODE_GAP, NODE_GAP));
    this.targetMarker = new THREE.LineSegments(markerGeom, new THREE.LineBasicMaterial({ color: PALETTE.cyan }));
    this.targetMarker.visible = false;
    this.root.add(this.targetMarker);

    const pulseGeom = new THREE.BufferGeometry();
    this.pulsePositionAttr = new THREE.BufferAttribute(new Float32Array(PULSE_POOL * 3), 3);
    this.pulseColorAttr = new THREE.BufferAttribute(new Float32Array(PULSE_POOL * 3), 3);
    this.pulsePositionAttr.setUsage(THREE.DynamicDrawUsage);
    this.pulseColorAttr.setUsage(THREE.DynamicDrawUsage);
    pulseGeom.setAttribute('position', this.pulsePositionAttr);
    pulseGeom.setAttribute('color', this.pulseColorAttr);
    pulseGeom.setDrawRange(0, 0);
    this.pulsePoints = new THREE.Points(
      pulseGeom,
      new THREE.PointsMaterial({
        size: 5,
        sizeAttenuation: false,
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.pulsePoints.frustumCulled = false;
    this.pulsePoints.renderOrder = 5;
    this.root.add(this.pulsePoints);
  }

  setLinksVisible(visible: boolean): void {
    this.linksGroup.visible = visible;
  }

  setPulsesVisible(visible: boolean): void {
    this.pulsePoints.visible = visible;
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') this.setLinksVisible(Boolean(value));
    else if (key === 'pulses') this.setPulsesVisible(Boolean(value));
  }

  /** Feed a new telemetry snapshot or NetworkPayload. Cheap: only updates typed arrays/attributes. */
  apply(input: TrainingSnapshot | NetworkPayload): void {
    const snapshot = 'kind' in input ? input.snapshot : input;
    for (const layerTel of snapshot.layers) {
      const view = this.layers.find((l) => l.desc.id === layerTel.id);
      if (!view || layerTel.activations.length !== view.desc.size) continue;
      view.raw = layerTel.activations;
      const isProb = view.desc.kind === 'output';
      let maxAbs = 1e-6;
      for (const v of layerTel.activations) maxAbs = Math.max(maxAbs, Math.abs(v));
      // Probabilities are scaled against the peak; signed activations against max |a|.
      for (let i = 0; i < view.desc.size; i++) view.target[i] = layerTel.activations[i] / maxAbs;
      if (isProb) {
        const targetIdx = this.topology.vocab.indexOf(snapshot.prediction.target);
        if (targetIdx >= 0 && targetIdx < view.desc.size) {
          this.targetMarker.position.fromArray(view.positions, targetIdx * 3);
          this.targetMarker.visible = true;
        }
      }
    }

    for (const conn of this.connections) {
      const w = snapshot.weights.find((x) => x.id === conn.desc.id);
      if (!w || w.values.length !== conn.desc.rows * conn.desc.cols) continue;
      conn.weights = w.values;
      const colors = conn.colors.array as Float32Array;
      const inv = 1 / Math.max(w.maxAbs, 1e-6);
      for (let k = 0; k < w.values.length; k++) {
        const v = w.values[k];
        const mag = Math.abs(v) * inv;
        const intensity = 0.02 + 0.3 * mag * mag;
        const c = v >= 0 ? PALETTE.phosphor : PALETTE.magenta;
        colors[k * 6] = colors[k * 6 + 3] = c.r * intensity;
        colors[k * 6 + 1] = colors[k * 6 + 4] = c.g * intensity;
        colors[k * 6 + 2] = colors[k * 6 + 5] = c.b * intensity;
      }
      conn.colors.needsUpdate = true;
    }
    this.pendingSpawn = true;
  }

  /** Remove in-flight pulses (e.g. after a reset). */
  clearPulses(): void {
    this.pulseAge.fill(Infinity);
    this.pulsePoints.geometry.setDrawRange(0, 0);
  }

  clearTransient(): void {
    this.clearPulses();
  }

  /** Per-frame animation. */
  update(dt: number): void {
    const k = 1 - Math.exp(-dt * ACTIVATION_SMOOTHING);
    const color = new THREE.Color();
    const matrix = new THREE.Matrix4();
    for (const layer of this.layers) {
      const isProb = layer.desc.kind === 'output';
      for (let i = 0; i < layer.desc.size; i++) {
        const a = (layer.display[i] += (layer.target[i] - layer.display[i]) * k);
        const mag = Math.min(1, Math.abs(a));
        const s = NODE_SIZE * (0.25 + 0.75 * mag);
        matrix.makeScale(s, s, s);
        matrix.setPosition(layer.positions[i * 3], layer.positions[i * 3 + 1], layer.positions[i * 3 + 2]);
        layer.mesh.setMatrixAt(i, matrix);
        const base = isProb ? PALETTE.amber : a >= 0 ? PALETTE.phosphor : PALETTE.magenta;
        color.copy(base).multiplyScalar(0.25 + 0.75 * mag);
        layer.mesh.setColorAt(i, color);
      }
      layer.mesh.instanceMatrix.needsUpdate = true;
      if (layer.mesh.instanceColor) layer.mesh.instanceColor.needsUpdate = true;
    }

    this.sinceSpawn += dt;
    if (this.pendingSpawn && this.sinceSpawn >= PULSE_SPAWN_INTERVAL) {
      this.spawnPulses();
      this.pendingSpawn = false;
      this.sinceSpawn = 0;
    }
    this.advancePulses(dt);
  }

  dispose(): void {
    disposeObject(this.root);
  }

  private buildLayer(desc: LayerDescriptor, x: number): LayerView {
    const cols = Math.max(1, Math.ceil(Math.sqrt(desc.size)));
    const rows = Math.max(1, Math.ceil(desc.size / cols));
    const positions = new Float32Array(desc.size * 3);
    for (let i = 0; i < desc.size; i++) {
      const c = i % cols;
      const r = Math.floor(i / cols);
      positions[i * 3] = x;
      positions[i * 3 + 1] = PANEL_BASE_Y + (rows - 1 - r) * NODE_GAP;
      positions[i * 3 + 2] = (c - (cols - 1) / 2) * NODE_GAP;
    }

    const mesh = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
      Math.max(1, desc.size),
    );
    mesh.count = desc.size;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    const black = new THREE.Color(0, 0, 0);
    for (let i = 0; i < desc.size; i++) mesh.setColorAt(i, black);
    mesh.frustumCulled = false;
    this.root.add(mesh);

    // Static wireframe "cells" around each node: the crisp CAD look.
    const cellBox = new THREE.BoxGeometry(NODE_SIZE, NODE_SIZE, NODE_SIZE);
    const cellEdges = new THREE.EdgesGeometry(cellBox);
    cellBox.dispose();
    const edgePos = cellEdges.getAttribute('position').array;
    const merged = new Float32Array(edgePos.length * desc.size);
    for (let i = 0; i < desc.size; i++) {
      for (let v = 0; v < edgePos.length; v += 3) {
        const o = i * edgePos.length + v;
        merged[o] = edgePos[v] + positions[i * 3];
        merged[o + 1] = edgePos[v + 1] + positions[i * 3 + 1];
        merged[o + 2] = edgePos[v + 2] + positions[i * 3 + 2];
      }
    }
    cellEdges.dispose();
    const cellGeom = new THREE.BufferGeometry();
    cellGeom.setAttribute('position', new THREE.BufferAttribute(merged, 3));
    this.root.add(
      new THREE.LineSegments(cellGeom, new THREE.LineBasicMaterial({ color: PALETTE.dim })),
    );

    // Panel frame, floor footprint and leader lines.
    const halfW = (cols * NODE_GAP) / 2;
    const top = PANEL_BASE_Y + (rows - 0.5) * NODE_GAP;
    const bottom = PANEL_BASE_Y - NODE_GAP / 2;
    const frame = [
      [x, bottom, -halfW], [x, bottom, halfW],
      [x, bottom, halfW], [x, top, halfW],
      [x, top, halfW], [x, top, -halfW],
      [x, top, -halfW], [x, bottom, -halfW],
      [x, bottom, -halfW], [x, 0, -halfW],
      [x, bottom, halfW], [x, 0, halfW],
      [x - 0.3, 0, -halfW], [x + 0.3, 0, -halfW],
      [x - 0.3, 0, halfW], [x + 0.3, 0, halfW],
      [x, 0, -halfW], [x, 0, halfW],
    ].flat();
    const frameGeom = new THREE.BufferGeometry();
    frameGeom.setAttribute('position', new THREE.Float32BufferAttribute(frame, 3));
    this.root.add(new THREE.LineSegments(frameGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })));

    const label = createTextSprite(desc.label, PALETTE.phosphor, 0.32);
    label.position.set(x, top + 0.5, 0);
    this.root.add(label);

    if (desc.kind === 'output') {
      // Token glyphs next to each output node.
      for (let i = 0; i < desc.size; i++) {
        const tok = this.topology.vocab[i] ?? '?';
        const glyph = createTextSprite(tok === ' ' ? '␣' : tok, PALETTE.amber, 0.22);
        glyph.position.set(x + 0.35, positions[i * 3 + 1] + 0.12, positions[i * 3 + 2] + 0.12);
        this.root.add(glyph);
      }
    }

    return {
      desc,
      mesh,
      positions,
      display: new Float32Array(desc.size),
      target: new Float32Array(desc.size),
      raw: new Float32Array(desc.size),
    };
  }

  private buildConnection(desc: ConnectionDescriptor, from: LayerView, to: LayerView): ConnectionView {
    const count = desc.rows * desc.cols;
    const pos = new Float32Array(count * 6);
    for (let i = 0; i < desc.rows; i++) {
      for (let j = 0; j < desc.cols; j++) {
        const o = (i * desc.cols + j) * 6;
        pos.set(from.positions.subarray(i * 3, i * 3 + 3), o);
        pos.set(to.positions.subarray(j * 3, j * 3 + 3), o + 3);
      }
    }
    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    const colors = new THREE.BufferAttribute(new Float32Array(count * 6), 3);
    colors.setUsage(THREE.DynamicDrawUsage);
    geom.setAttribute('color', colors);
    const lines = new THREE.LineSegments(
      geom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.linksGroup.add(lines);
    return { desc, from, to, lines, colors, weights: new Float32Array(count) };
  }

  /** Launch pulses along the connections with the largest |activation × weight|. */
  private spawnPulses(): void {
    for (const conn of this.connections) {
      const { rows, cols } = conn.desc;
      const best: { score: number; i: number; j: number; sign: number }[] = [];
      for (let i = 0; i < rows; i++) {
        const a = conn.from.raw[i] ?? 0;
        if (a === 0) continue;
        for (let j = 0; j < cols; j++) {
          const contribution = a * conn.weights[i * cols + j];
          const score = Math.abs(contribution);
          if (best.length < PULSES_PER_CONNECTION || score > best[best.length - 1].score) {
            best.push({ score, i, j, sign: Math.sign(contribution) });
            best.sort((p, q) => q.score - p.score);
            if (best.length > PULSES_PER_CONNECTION) best.pop();
          }
        }
      }
      for (const b of best) {
        const slot = this.pulseCursor;
        this.pulseCursor = (this.pulseCursor + 1) % PULSE_POOL;
        this.pulseFrom.set(conn.from.positions.subarray(b.i * 3, b.i * 3 + 3), slot * 3);
        this.pulseTo.set(conn.to.positions.subarray(b.j * 3, b.j * 3 + 3), slot * 3);
        this.pulseAge[slot] = 0;
        const c = b.sign >= 0 ? PALETTE.cyan : PALETTE.magenta;
        this.pulseColor[slot * 3] = c.r;
        this.pulseColor[slot * 3 + 1] = c.g;
        this.pulseColor[slot * 3 + 2] = c.b;
      }
    }
  }

  private advancePulses(dt: number): void {
    const pos = this.pulsePositionAttr.array as Float32Array;
    const col = this.pulseColorAttr.array as Float32Array;
    let n = 0;
    for (let p = 0; p < PULSE_POOL; p++) {
      const age = (this.pulseAge[p] += dt);
      if (age >= PULSE_DURATION) continue;
      const t = age / PULSE_DURATION;
      const e = t * t * (3 - 2 * t);
      const fade = Math.sin(Math.PI * t);
      for (let d = 0; d < 3; d++) {
        pos[n * 3 + d] = this.pulseFrom[p * 3 + d] + (this.pulseTo[p * 3 + d] - this.pulseFrom[p * 3 + d]) * e;
        col[n * 3 + d] = this.pulseColor[p * 3 + d] * fade;
      }
      n++;
    }
    this.pulsePoints.geometry.setDrawRange(0, n);
    this.pulsePositionAttr.needsUpdate = true;
    this.pulseColorAttr.needsUpdate = true;
  }
}
