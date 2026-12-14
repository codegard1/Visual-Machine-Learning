import * as THREE from 'three';
import type {
  ConnectionDescriptor,
  LayerDescriptor,
  NetworkInspectionTarget,
  NetworkPayload,
  NetworkTopology,
  TrainingSnapshot,
} from '../telemetry/types';
import { disposeObject } from './dispose';
import { EmbeddingStage, type EmbeddingUpdateResult } from './embeddingStage';
import { SAMPLE_COLUMN_X, SampleOutputColumn } from './sampleOutputColumn';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';
import type { FixtureFootprint, PipelineBounds, ViewOptions, VisualizationScene } from './types';

const LAYER_SPACING = 6;
const EMBED_LAYOUT_START_X = -1.8;
const EMBED_LAYOUT_SPACING = 4.5;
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
  readonly group: THREE.Group;
  readonly mesh: THREE.InstancedMesh;
  readonly frameMaterial: THREE.LineBasicMaterial;
  readonly cols: number;
  readonly baseX: number;
  /** Local node centres relative to `group`. */
  readonly basePositions: Float32Array;
  /** World-space node centres (xyz triples, updated on reflow). */
  readonly positions: Float32Array;
  /** Current X offset applied to `group` during dynamic wider-berth reflow. */
  shiftX: number;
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
  readonly positions: THREE.BufferAttribute;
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
  private readonly targetMarkerMaterial: THREE.LineBasicMaterial;
  private readonly hoverNodeBracket: THREE.LineSegments;
  private readonly selectedNodeBracket: THREE.LineSegments;
  private readonly pickBox = new THREE.Box3();
  private readonly pickHit = new THREE.Vector3();
  private selectedTarget: NetworkInspectionTarget | null = null;
  private hoveredTarget: NetworkInspectionTarget | null = null;
  private readonly topology: NetworkTopology;
  private readonly embeddingStage: EmbeddingStage | null = null;
  /** Sampled-text panel beside the corpus column (language models only). */
  private readonly sampleColumn: SampleOutputColumn | null = null;
  private readonly embedLayerId: string | null;
  private manifoldSpread = 1;
  private targetBerthShift = 0;
  private currentBerthShift = 0;

  // Staged slow-mo sequencing state
  private stepIntervalSec = 0;
  private forceStagedDuration: number | null = null;
  private pendingDownstream = false;
  private pendingBackprop = false;
  private deferredLayers = new Map<string, { target: Float32Array; raw: Float32Array }>();
  private deferredTargetToken: string | null = null;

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
    this.embedLayerId = topology.embedding?.layerId ?? null;
    const n = topology.layers.length;
    topology.layers.forEach((desc, i) => {
      const x = topology.embedding
        ? EMBED_LAYOUT_START_X + i * EMBED_LAYOUT_SPACING
        : (i - (n - 1) / 2) * LAYER_SPACING;
      this.layers.push(this.buildLayer(desc, x));
    });
    if (topology.embedding) {
      const embedView = this.layers.find((l) => l.desc.id === topology.embedding?.layerId);
      if (embedView) {
        const embedX = embedView.positions.length >= 3 ? embedView.positions[0] : EMBED_LAYOUT_START_X;
        this.embeddingStage = new EmbeddingStage(
          topology.embedding,
          topology.vocab,
          embedView.positions,
          embedX,
          NODE_GAP,
          NODE_SIZE,
        );
        this.root.add(this.embeddingStage.root);
        this.sampleColumn = new SampleOutputColumn({
          railSourceX: this.layers[this.layers.length - 1]?.baseX ?? 0,
        });
        this.root.add(this.sampleColumn.root);
      }
    }
    this.root.add(this.linksGroup);
    for (const desc of topology.connections) {
      const from = this.layers.find((l) => l.desc.id === desc.fromLayer);
      const to = this.layers.find((l) => l.desc.id === desc.toLayer);
      if (!from || !to) throw new Error(`Connection ${desc.id} references unknown layer`);
      this.connections.push(this.buildConnection(desc, from, to));
    }

    // Bracket highlighting the ground-truth next token on the output layer.
    const markerBox = new THREE.BoxGeometry(NODE_GAP, NODE_GAP, NODE_GAP);
    const markerGeom = new THREE.EdgesGeometry(markerBox);
    markerBox.dispose();
    this.targetMarkerMaterial = new THREE.LineBasicMaterial({ color: PALETTE.cyan });
    this.targetMarker = new THREE.LineSegments(markerGeom, this.targetMarkerMaterial);
    this.targetMarker.visible = false;
    this.root.add(this.targetMarker);

    // Interactive hover and selection brackets for TANH and SOFTMAX nodes.
    const hoverBox = new THREE.BoxGeometry(NODE_GAP * 0.82, NODE_GAP * 0.82, NODE_GAP * 0.82);
    const hoverGeom = new THREE.EdgesGeometry(hoverBox);
    hoverBox.dispose();
    this.hoverNodeBracket = new THREE.LineSegments(
      hoverGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.amber }),
    );
    this.hoverNodeBracket.visible = false;
    this.root.add(this.hoverNodeBracket);

    const selectedBox = new THREE.BoxGeometry(NODE_GAP * 1.08, NODE_GAP * 1.08, NODE_GAP * 1.08);
    const selectedGeom = new THREE.EdgesGeometry(selectedBox);
    selectedBox.dispose();
    this.selectedNodeBracket = new THREE.LineSegments(
      selectedGeom,
      new THREE.LineBasicMaterial({ color: 0xffffff }),
    );
    this.selectedNodeBracket.visible = false;
    this.root.add(this.selectedNodeBracket);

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
    this.embeddingStage?.setLinksVisible(visible);
    this.sampleColumn?.setLinksVisible(visible);
  }

  setPulsesVisible(visible: boolean): void {
    this.pulsePoints.visible = visible;
    this.embeddingStage?.setPulsesVisible(visible);
  }

  setStepDuration(intervalSec: number): void {
    this.stepIntervalSec = Number.isFinite(intervalSec) && intervalSec > 0 ? intervalSec : 0;
  }

  requestStagedStep(durationSec = 3.0): void {
    this.forceStagedDuration = Math.max(0.45, durationSec);
  }

  pickTarget(ray: THREE.Ray): NetworkInspectionTarget | null {
    let bestTarget: NetworkInspectionTarget | null = null;
    let bestDist = Infinity;

    const embedHit = this.embeddingStage?.pickRowWithDistance(ray) ?? null;
    if (embedHit && embedHit.distance < bestDist) {
      bestDist = embedHit.distance;
      bestTarget = { kind: 'embedding', index: embedHit.row };
    }

    const half = NODE_GAP * 0.48;
    for (const layer of this.layers) {
      if (layer.desc.kind !== 'hidden' && layer.desc.kind !== 'output') continue;
      for (let i = 0; i < layer.desc.size; i++) {
        const cx = layer.positions[i * 3];
        const cy = layer.positions[i * 3 + 1];
        const cz = layer.positions[i * 3 + 2];
        this.pickBox.min.set(cx - half, cy - half, cz - half);
        this.pickBox.max.set(cx + half, cy + half, cz + half);
        if (ray.intersectBox(this.pickBox, this.pickHit)) {
          const dist = ray.origin.distanceTo(this.pickHit);
          if (dist < bestDist) {
            bestDist = dist;
            bestTarget = { kind: layer.desc.kind, index: i };
          }
        }
      }
    }

    return bestTarget;
  }

  setSelectedTarget(target: NetworkInspectionTarget | null): void {
    this.selectedTarget = this.normalizeTarget(target);
    this.embeddingStage?.setSelectedRow(
      this.selectedTarget?.kind === 'embedding' ? this.selectedTarget.index : null,
    );
    this.syncNodeBracket(this.selectedNodeBracket, this.selectedTarget);
    this.syncHoverNodeBracket();
  }

  setHoveredTarget(target: NetworkInspectionTarget | null): void {
    const next = this.normalizeTarget(target);
    if (targetsEqual(next, this.hoveredTarget)) return;
    this.hoveredTarget = next;
    this.embeddingStage?.setHoveredRow(next?.kind === 'embedding' ? next.index : null);
    this.syncHoverNodeBracket();
  }

  pickEmbeddingRow(ray: THREE.Ray): number | null {
    return this.embeddingStage?.pickRow(ray) ?? null;
  }

  setSelectedEmbeddingRow(row: number | null): void {
    if (row === null) {
      if (this.selectedTarget?.kind === 'embedding') this.setSelectedTarget(null);
      return;
    }
    this.setSelectedTarget({ kind: 'embedding', index: row });
  }

  setHoveredEmbeddingRow(row: number | null): void {
    if (row === null) {
      if (this.hoveredTarget?.kind === 'embedding') this.setHoveredTarget(null);
      return;
    }
    this.setHoveredTarget({ kind: 'embedding', index: row });
  }

  private normalizeTarget(target: NetworkInspectionTarget | null): NetworkInspectionTarget | null {
    if (!target || !Number.isInteger(target.index) || target.index < 0) return null;
    if (target.kind === 'embedding') {
      const vocabSize = this.topology.embedding?.vocabSize ?? 0;
      return this.embeddingStage && target.index < vocabSize ? target : null;
    }
    const layer = this.layers.find((l) => l.desc.kind === target.kind);
    return layer && target.index < layer.desc.size ? target : null;
  }

  private syncHoverNodeBracket(): void {
    if (targetsEqual(this.hoveredTarget, this.selectedTarget)) {
      this.hoverNodeBracket.visible = false;
      return;
    }
    this.syncNodeBracket(this.hoverNodeBracket, this.hoveredTarget);
  }

  private syncNodeBracket(
    bracket: THREE.LineSegments,
    target: NetworkInspectionTarget | null,
  ): void {
    if (!target || target.kind === 'embedding') {
      bracket.visible = false;
      return;
    }
    const layer = this.layers.find((l) => l.desc.kind === target.kind);
    if (!layer || target.index < 0 || target.index >= layer.desc.size) {
      bracket.visible = false;
      return;
    }
    bracket.position.fromArray(layer.positions, target.index * 3);
    bracket.visible = true;
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') this.setLinksVisible(Boolean(value));
    else if (key === 'pulses') this.setPulsesVisible(Boolean(value));
    else if (key === 'manifold') this.embeddingStage?.setManifoldMode(Boolean(value));
    else if (key === 'manifoldSpread') {
      const spread = Math.max(1, Math.min(3, Number(value) || 1));
      this.manifoldSpread = spread;
      this.targetBerthShift = (spread - 1) * 2.4;
      this.embeddingStage?.setManifoldSpread(spread);
    }
  }

  /** Reports dynamic world-space bounds including all hidden layers and expanded manifold berth. */
  getBounds(): PipelineBounds {
    let minX = this.embeddingStage
      ? (this.sampleColumn ? SAMPLE_COLUMN_X - 1.3 : -9.5) - this.currentBerthShift * 0.45
      : Infinity;
    let maxX = -Infinity;
    let maxHalfZ = this.embeddingStage ? 3.5 + (this.manifoldSpread - 1) * 2.0 : 2.5;
    let maxY = 5.5;

    for (const layer of this.layers) {
      const x = layer.baseX + layer.shiftX;
      if (x - 1.2 < minX) minX = x - 1.2;
      if (x + 1.4 > maxX) maxX = x + 1.4;
      const layerHalfZ = (layer.cols * NODE_GAP) / 2 + 0.6;
      if (layerHalfZ > maxHalfZ) maxHalfZ = layerHalfZ;
      const rows = Math.ceil(layer.desc.size / Math.max(1, layer.cols));
      const topY = PANEL_BASE_Y + rows * NODE_GAP + 1.2;
      if (topY > maxY) maxY = topY;
    }

    if (!Number.isFinite(minX)) minX = -5;
    if (!Number.isFinite(maxX)) maxX = 5;
    return {
      minX,
      maxX,
      minZ: -maxHalfZ,
      maxZ: maxHalfZ,
      maxY,
    };
  }

  getFootprint(): FixtureFootprint {
    const b = this.getBounds();
    return {
      widthX: Math.max(4, b.maxX - b.minX),
      depthZ: Math.max(4, b.maxZ - b.minZ),
      heightY: b.maxY,
    };
  }

  private applyLinearReflow(berthShift: number): void {
    this.currentBerthShift = berthShift;
    if (this.embeddingStage) {
      this.embeddingStage.root.position.x = -berthShift * 0.45;
    }
    const layerShift = berthShift * 0.7;
    if (this.sampleColumn) {
      // The panel travels with the corpus column; its rail still starts at the output layer.
      const columnShift = -berthShift * 0.45;
      this.sampleColumn.root.position.x = columnShift;
      const out = this.layers[this.layers.length - 1];
      if (out) this.sampleColumn.setSourceX(out.baseX + layerShift - columnShift);
    }
    for (const layer of this.layers) {
      layer.shiftX = layerShift;
      layer.group.position.x = layerShift;
      for (let i = 0; i < layer.desc.size; i++) {
        layer.positions[i * 3] = layer.basePositions[i * 3] + layerShift;
      }
    }
    for (const conn of this.connections) {
      const { rows, cols } = conn.desc;
      const arr = conn.positions.array as Float32Array;
      for (let i = 0; i < rows; i++) {
        const fx = conn.from.positions[i * 3];
        for (let j = 0; j < cols; j++) {
          const o = (i * cols + j) * 6;
          arr[o] = fx;
          arr[o + 3] = conn.to.positions[j * 3];
        }
      }
      conn.positions.needsUpdate = true;
    }
    if (this.selectedTarget && this.selectedTarget.kind !== 'embedding') {
      this.syncNodeBracket(this.selectedNodeBracket, this.selectedTarget);
    }
    if (this.hoveredTarget && this.hoveredTarget.kind !== 'embedding') {
      this.syncHoverNodeBracket();
    }
  }

  /** Feed a new telemetry snapshot or NetworkPayload. Cheap: only updates typed arrays/attributes. */
  apply(input: TrainingSnapshot | NetworkPayload): void {
    const snapshot = 'kind' in input ? input.snapshot : input;
    const shouldStage = Boolean(
      this.embeddingStage &&
        snapshot.embedding &&
        (this.forceStagedDuration !== null || this.stepIntervalSec >= 0.2),
    );
    const durationSec = this.forceStagedDuration ?? Math.min(3.8, this.stepIntervalSec * 0.9);
    this.forceStagedDuration = null;

    if (this.embeddingStage && snapshot.embedding) {
      this.embeddingStage.apply(snapshot.embedding, this.topology.vocab, shouldStage, durationSec);
      this.sampleColumn?.apply(
        snapshot.sample,
        snapshot.step,
        snapshot.embedding.corpusText ?? snapshot.embedding.snippet,
      );
    }

    this.deferredLayers.clear();
    this.deferredTargetToken = null;
    this.pendingDownstream = shouldStage;
    this.pendingBackprop = Boolean(
      shouldStage &&
        snapshot.embedding?.tableDelta &&
        (snapshot.embedding.maxDeltaAbs ?? 0) > 1e-9,
    );

    for (const layerTel of snapshot.layers) {
      const view = this.layers.find((l) => l.desc.id === layerTel.id);
      if (!view || layerTel.activations.length !== view.desc.size) continue;

      let maxAbs = 1e-6;
      for (const v of layerTel.activations) maxAbs = Math.max(maxAbs, Math.abs(v));
      const normalized = new Float32Array(view.desc.size);
      for (let i = 0; i < view.desc.size; i++) normalized[i] = layerTel.activations[i] / maxAbs;

      if (shouldStage && layerTel.id !== this.embedLayerId) {
        this.deferredLayers.set(layerTel.id, { target: normalized, raw: layerTel.activations });
      } else {
        view.raw = layerTel.activations;
        view.target.set(normalized);
        if (view.desc.kind === 'output') {
          this.updateTargetMarker(view, snapshot.prediction.target);
        }
      }
    }

    if (shouldStage) {
      this.deferredTargetToken = snapshot.prediction.target;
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
    this.pendingSpawn = !shouldStage;
  }

  /** Remove in-flight pulses (e.g. after a reset). */
  clearPulses(): void {
    this.pulseAge.fill(Infinity);
    this.pulsePoints.geometry.setDrawRange(0, 0);
  }

  clearTransient(): void {
    this.clearPulses();
    this.pendingDownstream = false;
    this.pendingBackprop = false;
    this.deferredLayers.clear();
    this.deferredTargetToken = null;
    this.targetMarker.scale.set(1, 1, 1);
    this.targetMarkerMaterial.color.copy(PALETTE.cyan);
    this.embeddingStage?.clearTransient();
  }

  /** Per-frame animation. */
  update(dt: number): void {
    const embedState: EmbeddingUpdateResult | null = this.embeddingStage
      ? this.embeddingStage.update(dt)
      : null;

    if (embedState?.forwardReady && this.pendingDownstream) {
      this.commitDeferredDownstream();
    }
    if (embedState?.backpropReady && this.pendingBackprop) {
      this.spawnReversePulses();
      this.pendingBackprop = false;
    }

    if (embedState) {
      this.targetMarkerMaterial.color
        .copy(PALETTE.cyan)
        .lerp(PALETTE.amber, embedState.targetMarkerFlash);
      const ms = 1 + 0.28 * embedState.targetMarkerFlash;
      this.targetMarker.scale.set(ms, ms, ms);
    }

    const k = 1 - Math.exp(-dt * ACTIVATION_SMOOTHING);
    if (Math.abs(this.targetBerthShift - this.currentBerthShift) > 1e-4) {
      const nextShift =
        this.currentBerthShift + (this.targetBerthShift - this.currentBerthShift) * Math.min(1, k * 1.4);
      this.applyLinearReflow(Math.abs(this.targetBerthShift - nextShift) < 1e-3 ? this.targetBerthShift : nextShift);
    }

    const color = new THREE.Color();
    const matrix = new THREE.Matrix4();
    for (const layer of this.layers) {
      const isProb = layer.desc.kind === 'output';
      const isEmbed = layer.desc.id === this.embedLayerId && embedState !== null;
      if (isEmbed && embedState) {
        layer.frameMaterial.color
          .copy(PALETTE.frame)
          .lerp(PALETTE.cyan, embedState.embedFrameBoost)
          .lerp(PALETTE.amber, embedState.embedFrameBackprop);
      }

      for (let i = 0; i < layer.desc.size; i++) {
        const row = Math.floor(i / layer.cols);
        const docked = !isEmbed || (embedState?.dockedRows[row] ?? true);
        const goal = docked ? layer.target[i] : 0;
        const a = (layer.display[i] += (goal - layer.display[i]) * k);
        const mag = docked ? Math.min(1, Math.abs(a)) : 0;
        const s = docked ? NODE_SIZE * (0.25 + 0.75 * mag) : NODE_SIZE * 0.14;
        matrix.makeScale(s, s, s);
        matrix.setPosition(
          layer.positions[i * 3],
          layer.positions[i * 3 + 1],
          layer.positions[i * 3 + 2],
        );
        layer.mesh.setMatrixAt(i, matrix);
        if (!docked) {
          color.copy(PALETTE.dim).multiplyScalar(0.45);
        } else {
          const base = isProb ? PALETTE.amber : a >= 0 ? PALETTE.phosphor : PALETTE.magenta;
          color.copy(base).multiplyScalar(0.25 + 0.75 * mag);
        }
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

  private commitDeferredDownstream(): void {
    for (const [id, data] of this.deferredLayers) {
      const view = this.layers.find((l) => l.desc.id === id);
      if (!view) continue;
      view.raw = data.raw;
      view.target.set(data.target);
      if (view.desc.kind === 'output' && this.deferredTargetToken !== null) {
        this.updateTargetMarker(view, this.deferredTargetToken);
      }
    }
    this.deferredLayers.clear();
    this.deferredTargetToken = null;
    this.pendingDownstream = false;
    this.pendingSpawn = true;
    this.sinceSpawn = PULSE_SPAWN_INTERVAL;
  }

  private updateTargetMarker(view: LayerView, targetToken: string): void {
    const targetIdx = this.topology.vocab.indexOf(targetToken);
    if (targetIdx >= 0 && targetIdx < view.desc.size) {
      this.targetMarker.position.fromArray(view.positions, targetIdx * 3);
      this.targetMarker.visible = true;
    }
  }

  private buildLayer(desc: LayerDescriptor, x: number): LayerView {
    const group = new THREE.Group();
    group.name = `layer-${desc.id}`;
    this.root.add(group);

    const hasExplicitGrid =
      desc.rows !== undefined &&
      desc.cols !== undefined &&
      desc.rows > 0 &&
      desc.cols > 0 &&
      desc.rows * desc.cols === desc.size;
    const cols = hasExplicitGrid ? desc.cols! : Math.max(1, Math.ceil(Math.sqrt(desc.size)));
    const rows = hasExplicitGrid ? desc.rows! : Math.max(1, Math.ceil(desc.size / cols));
    const basePositions = new Float32Array(desc.size * 3);
    for (let i = 0; i < desc.size; i++) {
      const c = i % cols;
      const r = Math.floor(i / cols);
      basePositions[i * 3] = x;
      basePositions[i * 3 + 1] = PANEL_BASE_Y + (rows - 1 - r) * NODE_GAP;
      basePositions[i * 3 + 2] = hasExplicitGrid
        ? ((cols - 1) / 2 - c) * NODE_GAP
        : (c - (cols - 1) / 2) * NODE_GAP;
    }
    const positions = basePositions.slice();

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
        merged[o] = edgePos[v] + basePositions[i * 3];
        merged[o + 1] = edgePos[v + 1] + basePositions[i * 3 + 1];
        merged[o + 2] = edgePos[v + 2] + basePositions[i * 3 + 2];
      }
    }
    cellEdges.dispose();
    const cellGeom = new THREE.BufferGeometry();
    cellGeom.setAttribute('position', new THREE.BufferAttribute(merged, 3));
    group.add(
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
    const frameMaterial = new THREE.LineBasicMaterial({ color: PALETTE.frame });
    group.add(new THREE.LineSegments(frameGeom, frameMaterial));

    const labelOffset = desc.id === this.embedLayerId ? 0.78 : 0.5;
    const label = createTextSprite(desc.label, PALETTE.phosphor, 0.32);
    label.position.set(x, top + labelOffset, 0);
    group.add(label);

    if (desc.kind === 'output') {
      // Token glyphs next to each output node.
      for (let i = 0; i < desc.size; i++) {
        const tok = this.topology.vocab[i] ?? '?';
        const glyph = createTextSprite(tok === ' ' ? '␣' : tok, PALETTE.amber, 0.22);
        glyph.position.set(x + 0.35, basePositions[i * 3 + 1] + 0.12, basePositions[i * 3 + 2] + 0.12);
        group.add(glyph);
      }
    }

    return {
      desc,
      group,
      mesh,
      frameMaterial,
      cols,
      baseX: x,
      basePositions,
      positions,
      shiftX: 0,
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
    const posAttr = new THREE.BufferAttribute(pos, 3);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    geom.setAttribute('position', posAttr);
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
    return { desc, from, to, lines, positions: posAttr, colors, weights: new Float32Array(count) };
  }

  /** Launch forward pulses along the connections with the largest |activation × weight|. */
  private spawnPulses(): void {
    this.emitConnectionPulses('forward', 0);
  }

  /** Launch reverse backprop pulses right-to-left across W2 and W1. */
  private spawnReversePulses(): void {
    this.emitConnectionPulses('reverse', PULSE_DURATION * 0.22);
  }

  private emitConnectionPulses(direction: 'forward' | 'reverse', initialAge: number): void {
    const isReverse = direction === 'reverse';
    for (const conn of this.connections) {
      const { rows, cols } = conn.desc;
      const best: { score: number; i: number; j: number; sign: number }[] = [];
      for (let i = 0; i < rows; i++) {
        const aFrom = conn.from.raw[i] ?? 0;
        if (!isReverse && aFrom === 0) continue;
        for (let j = 0; j < cols; j++) {
          const act = isReverse ? (conn.to.raw[j] ?? 0) : aFrom;
          if (act === 0) continue;
          const contribution = act * conn.weights[i * cols + j];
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
        const fromPos = isReverse ? conn.to.positions : conn.from.positions;
        const fromIdx = isReverse ? b.j : b.i;
        const toPos = isReverse ? conn.from.positions : conn.to.positions;
        const toIdx = isReverse ? b.i : b.j;
        this.pulseFrom.set(fromPos.subarray(fromIdx * 3, fromIdx * 3 + 3), slot * 3);
        this.pulseTo.set(toPos.subarray(toIdx * 3, toIdx * 3 + 3), slot * 3);
        this.pulseAge[slot] = initialAge;
        const positiveColor = isReverse ? PALETTE.amber : PALETTE.cyan;
        const c = b.sign >= 0 ? positiveColor : PALETTE.magenta;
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

function targetsEqual(
  a: NetworkInspectionTarget | null,
  b: NetworkInspectionTarget | null,
): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return a.kind === b.kind && a.index === b.index;
}
