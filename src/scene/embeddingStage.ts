import * as THREE from 'three';
import type { EmbeddingDescriptor, EmbeddingTelemetry } from '../telemetry/types';
import { CorpusStreamColumn } from './corpusStreamColumn';
import { EmbeddingManifold } from './embeddingManifold';
import { PALETTE } from './palette';
import {
  createDynamicTextSprite,
  createFloorLabelStrip,
  createTextSprite,
  type DynamicTextSprite,
} from './textSprite';

const TABLE_MIN_X = -8.1;
const TABLE_MAX_X = -3.1;
const TABLE_LENGTH = TABLE_MAX_X - TABLE_MIN_X;
const CONTEXT_X = -7.2;
const CONTEXT_Z = 3.9;
const CONTEXT_BASE_Y = 0.9;
const CONTEXT_PITCH = 0.6;
const CONTEXT_SLOT_SIZE = 0.46;
const RAIL_SEGMENTS = 20;
const DOTS_PER_RAIL = 3;

export interface EmbeddingUpdateResult {
  readonly dockedRows: readonly boolean[];
  readonly forwardReady: boolean;
  readonly backpropReady: boolean;
  readonly embedFrameBoost: number;
  readonly embedFrameBackprop: number;
  readonly targetMarkerFlash: number;
}

/**
 * Self-contained 3D "Floor Drafting Plate" (Layout A) visualization of how
 * context characters index into the embedding table `C` and assemble the
 * concatenated input vector `EMBED NxE`.
 *
 * All GPU resources live under `this.root` and are released by `disposeObject`.
 */
export class EmbeddingStage {
  readonly root = new THREE.Group();

  private readonly desc: EmbeddingDescriptor;
  private vocab: readonly string[];
  private readonly embedX: number;
  private readonly nodeGap: number;
  private readonly nodeSize: number;
  private readonly embedRowY: Float32Array;
  private readonly colZ: Float32Array;
  private readonly halfW: number;
  private readonly cellMaxX: number;
  private readonly cellMaxY = 0.11;
  private readonly cellMaxZ: number;

  // Context rail + corpus ticker + continuous scrolling corpus column
  private readonly contextSlots: DynamicTextSprite[] = [];
  private readonly embedRowGlyphs: DynamicTextSprite[] = [];
  private readonly snippetSprite: DynamicTextSprite;
  private readonly corpusColumn: CorpusStreamColumn;
  private readonly contextHighlight: THREE.LineSegments;

  // Table C floor plate & 3D Cluster Manifold
  private readonly plateGroup = new THREE.Group();
  private readonly manifold: EmbeddingManifold;
  private manifoldMode = false;
  private readonly tableMesh: THREE.InstancedMesh;
  private readonly tableBrackets: THREE.LineSegments[] = [];
  private readonly selectedBracket: THREE.LineSegments;
  private readonly hoverBracket: THREE.LineSegments;
  private readonly embedRowBracket: THREE.LineSegments;

  // Lasers, guide rails & mid-flight ghost slice
  private readonly laserLines: THREE.LineSegments;
  private readonly laserPosAttr: THREE.BufferAttribute;
  private readonly laserColAttr: THREE.BufferAttribute;
  private readonly railLines: THREE.LineSegments;
  private readonly railPosAttr: THREE.BufferAttribute;
  private readonly railColAttr: THREE.BufferAttribute;
  private readonly railDots: THREE.Points;
  private readonly railDotPosAttr: THREE.BufferAttribute;
  private readonly railDotColAttr: THREE.BufferAttribute;
  private readonly ghostMesh: THREE.InstancedMesh;
  private readonly ghostCages: THREE.LineSegments;
  private readonly ghostCagePosAttr: THREE.BufferAttribute;

  // Backprop return rails, reverse pulse dots & TABLE C delta spikes
  private readonly backpropRailLines: THREE.LineSegments;
  private readonly backpropRailPosAttr: THREE.BufferAttribute;
  private readonly backpropRailColAttr: THREE.BufferAttribute;
  private readonly backpropDotPoints: THREE.Points;
  private readonly backpropDotPosAttr: THREE.BufferAttribute;
  private readonly backpropDotColAttr: THREE.BufferAttribute;
  private readonly deltaSpikeLines: THREE.LineSegments;
  private readonly deltaSpikePosAttr: THREE.BufferAttribute;
  private readonly deltaSpikeColAttr: THREE.BufferAttribute;

  // Dynamic state
  private contextIndices: number[] = [];
  private tableValues: Float32Array = new Float32Array(0);
  private tableBefore: Float32Array | null = null;
  private tableDelta: Float32Array | null = null;
  private tableMaxAbs = 1;
  private tableMaxDeltaAbs = 0;
  private hasBackprop = false;
  private staged = false;
  private stageDuration = 2.0;
  private stageElapsed = 0;
  private linksVisible = true;
  private pulsesVisible = true;
  private readonly dockedRows: boolean[];
  private hasData = false;
  private selectedRow: number | null = null;
  private hoveredRow: number | null = null;
  private currentMorph = 1;
  private currentSpikeEnv = 0;

  // Scratch objects to avoid per-frame allocations
  private readonly tmpMat = new THREE.Matrix4();
  private readonly tmpColor = new THREE.Color();
  private readonly tmpPos = new THREE.Vector3();
  private readonly pickPlane = new THREE.Plane(new THREE.Vector3(0, 1, 0), -0.06);
  private readonly pickHit = new THREE.Vector3();

  constructor(
    desc: EmbeddingDescriptor,
    vocab: readonly string[],
    embedPositions: Float32Array,
    embedX: number,
    nodeGap: number,
    nodeSize: number,
  ) {
    this.desc = desc;
    this.vocab = vocab;
    this.embedX = embedX;
    this.nodeGap = nodeGap;
    this.nodeSize = nodeSize;
    this.root.name = 'embedding-stage';

    const { contextSize: N, embedDim: E, vocabSize: V } = desc;
    this.dockedRows = new Array<boolean>(N).fill(true);

    this.embedRowY = new Float32Array(N);
    for (let n = 0; n < N; n++) {
      const idx = n * E;
      this.embedRowY[n] = idx * 3 + 1 < embedPositions.length ? embedPositions[idx * 3 + 1] : 0.9;
    }
    this.colZ = new Float32Array(E);
    for (let c = 0; c < E; c++) {
      this.colZ[c] = c * 3 + 2 < embedPositions.length ? embedPositions[c * 3 + 2] : 0;
    }
    this.halfW = (E * nodeGap) / 2;
    const rowPitch = TABLE_LENGTH / Math.max(1, V);
    this.cellMaxX = Math.min(0.14, rowPitch * 0.78);
    this.cellMaxZ = Math.min(0.26, nodeGap * 0.52);

    // 1. Context rail stand + corpus snippet + continuous scrolling corpus column
    this.snippetSprite = this.buildContextStand(N);
    const contextSlotYs = Array.from({ length: N }, (_, n) => this.contextSlotY(n));
    this.corpusColumn = new CorpusStreamColumn({
      contextSize: N,
      contextTarget: { x: CONTEXT_X, z: CONTEXT_Z, slotYs: contextSlotYs },
    });
    this.root.add(this.corpusColumn.root);

    // 2. Table C floor drafting plate + user selection/hover brackets + 3D Cluster Manifold
    this.plateGroup.name = 'embedding-plate';
    this.root.add(this.plateGroup);

    this.tableMesh = this.buildTablePlate(V, E, rowPitch);
    const selBox = new THREE.BoxGeometry(Math.max(0.18, rowPitch * 0.96), 0.22, E * nodeGap + 0.14);
    const selGeom = new THREE.EdgesGeometry(selBox);
    selBox.dispose();
    this.selectedBracket = new THREE.LineSegments(
      selGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.amber }),
    );
    this.selectedBracket.visible = false;
    this.selectedBracket.renderOrder = 5;
    this.plateGroup.add(this.selectedBracket);

    const hoverBox = new THREE.BoxGeometry(Math.max(0.17, rowPitch * 0.94), 0.17, E * nodeGap + 0.11);
    const hoverGeom = new THREE.EdgesGeometry(hoverBox);
    hoverBox.dispose();
    this.hoverBracket = new THREE.LineSegments(
      hoverGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.phosphor, transparent: true, opacity: 0.6 }),
    );
    this.hoverBracket.visible = false;
    this.hoverBracket.renderOrder = 4;
    this.plateGroup.add(this.hoverBracket);

    this.manifold = new EmbeddingManifold(desc, vocab);
    this.manifold.root.visible = false;
    this.root.add(this.manifold.root);

    // 3. EMBED 3x6 row dividers, d0..d{E-1} column ticks, row glyphs & target bracket
    this.embedRowBracket = this.buildEmbedAnnotations(N, E, embedPositions);

    // 4. Lookup lasers (Context -> Table C)
    this.laserPosAttr = new THREE.BufferAttribute(new Float32Array(Math.max(1, N) * 6), 3);
    this.laserColAttr = new THREE.BufferAttribute(new Float32Array(Math.max(1, N) * 6), 3);
    this.laserPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.laserColAttr.setUsage(THREE.DynamicDrawUsage);
    const laserGeom = new THREE.BufferGeometry();
    laserGeom.setAttribute('position', this.laserPosAttr);
    laserGeom.setAttribute('color', this.laserColAttr);
    laserGeom.setDrawRange(0, 0);
    this.laserLines = new THREE.LineSegments(
      laserGeom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.laserLines.frustumCulled = false;
    this.laserLines.renderOrder = 4;
    this.root.add(this.laserLines);

    // 5. Parallel Bezier guide rails (Table C -> EMBED)
    const railVertexCount = Math.max(1, E) * RAIL_SEGMENTS * 2;
    this.railPosAttr = new THREE.BufferAttribute(new Float32Array(railVertexCount * 3), 3);
    this.railColAttr = new THREE.BufferAttribute(new Float32Array(railVertexCount * 3), 3);
    this.railPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.railColAttr.setUsage(THREE.DynamicDrawUsage);
    const railGeom = new THREE.BufferGeometry();
    railGeom.setAttribute('position', this.railPosAttr);
    railGeom.setAttribute('color', this.railColAttr);
    railGeom.setDrawRange(0, 0);
    this.railLines = new THREE.LineSegments(
      railGeom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.railLines.frustumCulled = false;
    this.railLines.renderOrder = 4;
    this.root.add(this.railLines);

    // Directional pulse dots along guide rails
    const dotCount = Math.max(1, E) * DOTS_PER_RAIL;
    this.railDotPosAttr = new THREE.BufferAttribute(new Float32Array(dotCount * 3), 3);
    this.railDotColAttr = new THREE.BufferAttribute(new Float32Array(dotCount * 3), 3);
    this.railDotPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.railDotColAttr.setUsage(THREE.DynamicDrawUsage);
    const dotGeom = new THREE.BufferGeometry();
    dotGeom.setAttribute('position', this.railDotPosAttr);
    dotGeom.setAttribute('color', this.railDotColAttr);
    dotGeom.setDrawRange(0, 0);
    this.railDots = new THREE.Points(
      dotGeom,
      new THREE.PointsMaterial({
        size: 5,
        sizeAttenuation: false,
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.railDots.frustumCulled = false;
    this.railDots.renderOrder = 6;
    this.root.add(this.railDots);

    // 6. Mid-flight ghost vector slice (E solid cubes + E wireframe cages)
    this.ghostMesh = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
      Math.max(1, E),
    );
    this.ghostMesh.count = E;
    this.ghostMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    const zeroColor = new THREE.Color(0, 0, 0);
    for (let c = 0; c < E; c++) this.ghostMesh.setColorAt(c, zeroColor);
    this.ghostMesh.visible = false;
    this.ghostMesh.frustumCulled = false;
    this.root.add(this.ghostMesh);

    this.ghostCagePosAttr = new THREE.BufferAttribute(new Float32Array(Math.max(1, E) * 24 * 3), 3);
    this.ghostCagePosAttr.setUsage(THREE.DynamicDrawUsage);
    const cageGeom = new THREE.BufferGeometry();
    cageGeom.setAttribute('position', this.ghostCagePosAttr);
    cageGeom.setDrawRange(0, 0);
    this.ghostCages = new THREE.LineSegments(
      cageGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
    );
    this.ghostCages.visible = false;
    this.ghostCages.frustumCulled = false;
    this.ghostCages.renderOrder = 5;
    this.root.add(this.ghostCages);

    // Context slot highlight bracket
    const slotBracketGeom = new THREE.EdgesGeometry(
      new THREE.BoxGeometry(CONTEXT_SLOT_SIZE + 0.1, CONTEXT_SLOT_SIZE + 0.1, CONTEXT_SLOT_SIZE + 0.1),
    );
    this.contextHighlight = new THREE.LineSegments(
      slotBracketGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
    );
    this.contextHighlight.visible = false;
    this.root.add(this.contextHighlight);

    // 7. Backprop return rails (EMBED -> TABLE C)
    const bpRailVerts = Math.max(1, N * E) * RAIL_SEGMENTS * 2;
    this.backpropRailPosAttr = new THREE.BufferAttribute(new Float32Array(bpRailVerts * 3), 3);
    this.backpropRailColAttr = new THREE.BufferAttribute(new Float32Array(bpRailVerts * 3), 3);
    this.backpropRailPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.backpropRailColAttr.setUsage(THREE.DynamicDrawUsage);
    const bpRailGeom = new THREE.BufferGeometry();
    bpRailGeom.setAttribute('position', this.backpropRailPosAttr);
    bpRailGeom.setAttribute('color', this.backpropRailColAttr);
    bpRailGeom.setDrawRange(0, 0);
    this.backpropRailLines = new THREE.LineSegments(
      bpRailGeom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.backpropRailLines.visible = false;
    this.backpropRailLines.frustumCulled = false;
    this.backpropRailLines.renderOrder = 4;
    this.root.add(this.backpropRailLines);

    // Reverse pulse dots along backprop rails
    const bpDotCount = Math.max(1, N * E) * DOTS_PER_RAIL;
    this.backpropDotPosAttr = new THREE.BufferAttribute(new Float32Array(bpDotCount * 3), 3);
    this.backpropDotColAttr = new THREE.BufferAttribute(new Float32Array(bpDotCount * 3), 3);
    this.backpropDotPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.backpropDotColAttr.setUsage(THREE.DynamicDrawUsage);
    const bpDotGeom = new THREE.BufferGeometry();
    bpDotGeom.setAttribute('position', this.backpropDotPosAttr);
    bpDotGeom.setAttribute('color', this.backpropDotColAttr);
    bpDotGeom.setDrawRange(0, 0);
    this.backpropDotPoints = new THREE.Points(
      bpDotGeom,
      new THREE.PointsMaterial({
        size: 5,
        sizeAttenuation: false,
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.backpropDotPoints.visible = false;
    this.backpropDotPoints.frustumCulled = false;
    this.backpropDotPoints.renderOrder = 6;
    this.root.add(this.backpropDotPoints);

    // Vertical gradient delta spikes on TABLE C cells
    const spikeVerts = Math.max(1, V * E) * 2;
    this.deltaSpikePosAttr = new THREE.BufferAttribute(new Float32Array(spikeVerts * 3), 3);
    this.deltaSpikeColAttr = new THREE.BufferAttribute(new Float32Array(spikeVerts * 3), 3);
    this.deltaSpikePosAttr.setUsage(THREE.DynamicDrawUsage);
    this.deltaSpikeColAttr.setUsage(THREE.DynamicDrawUsage);
    const spikeGeom = new THREE.BufferGeometry();
    spikeGeom.setAttribute('position', this.deltaSpikePosAttr);
    spikeGeom.setAttribute('color', this.deltaSpikeColAttr);
    spikeGeom.setDrawRange(0, 0);
    this.deltaSpikeLines = new THREE.LineSegments(
      spikeGeom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.deltaSpikeLines.visible = false;
    this.deltaSpikeLines.frustumCulled = false;
    this.deltaSpikeLines.renderOrder = 5;
    this.plateGroup.add(this.deltaSpikeLines);
  }

  setManifoldMode(enabled: boolean): void {
    if (this.manifoldMode === enabled) return;
    this.manifoldMode = enabled;
    this.plateGroup.visible = !enabled;
    this.manifold.root.visible = enabled;
    if (enabled) {
      this.deltaSpikeLines.visible = false;
    }
    if (this.hasData) {
      this.updateTableVisuals(this.currentMorph, this.currentSpikeEnv);
      this.updateLasers(this.staged ? 0.35 : 0.45, -1);
    }
  }

  setManifoldSpread(spread: number): void {
    this.manifold.setSpread(spread);
    if (this.hasData && this.manifoldMode) {
      this.updateLasers(this.staged ? 0.35 : 0.45, -1);
    }
  }

  setLinksVisible(visible: boolean): void {
    this.linksVisible = visible;
    this.laserLines.visible = visible && this.hasData;
    this.manifold.setLinksVisible(visible);
    this.corpusColumn.setLinksVisible(visible);
    if (!visible) {
      this.railLines.visible = false;
      this.backpropRailLines.visible = false;
      this.deltaSpikeLines.visible = false;
    }
  }

  setPulsesVisible(visible: boolean): void {
    this.pulsesVisible = visible;
    if (!visible) {
      this.railDots.visible = false;
      this.backpropDotPoints.visible = false;
    }
  }

  pickRowWithDistance(ray: THREE.Ray): { row: number; distance: number } | null {
    if (this.manifoldMode) {
      return this.manifold.pickTokenWithDistance(ray);
    }
    if (this.desc.vocabSize <= 0) return null;
    if (!ray.intersectPlane(this.pickPlane, this.pickHit)) return null;
    const { x: hx, z: hz } = this.pickHit;
    if (
      hx < TABLE_MIN_X ||
      hx > TABLE_MAX_X ||
      hz < -this.halfW - 0.08 ||
      hz > this.halfW + 0.44
    ) {
      return null;
    }
    const row = Math.floor(((hx - TABLE_MIN_X) / TABLE_LENGTH) * this.desc.vocabSize);
    return {
      row: Math.max(0, Math.min(this.desc.vocabSize - 1, row)),
      distance: ray.origin.distanceTo(this.pickHit),
    };
  }

  pickRow(ray: THREE.Ray): number | null {
    return this.pickRowWithDistance(ray)?.row ?? null;
  }

  setSelectedRow(row: number | null): void {
    const valid = row !== null && Number.isInteger(row) && row >= 0 && row < this.desc.vocabSize;
    this.selectedRow = valid ? row : null;
    if (this.selectedRow === null) {
      this.selectedBracket.visible = false;
    } else {
      this.selectedBracket.position.set(this.rowX(this.selectedRow), 0.12, 0);
      this.selectedBracket.visible = true;
    }
    this.syncHoverBracket();
    this.manifold.setSelectedRow(this.selectedRow);
    if (this.hasData) this.updateTableVisuals(this.currentMorph, this.currentSpikeEnv);
  }

  setHoveredRow(row: number | null): void {
    const valid = row !== null && Number.isInteger(row) && row >= 0 && row < this.desc.vocabSize;
    const next = valid ? row : null;
    if (next === this.hoveredRow) return;
    this.hoveredRow = next;
    this.syncHoverBracket();
    this.manifold.setHoveredRow(next);
  }

  private syncHoverBracket(): void {
    if (this.hoveredRow === null || this.hoveredRow === this.selectedRow) {
      this.hoverBracket.visible = false;
      return;
    }
    this.hoverBracket.position.set(this.rowX(this.hoveredRow), 0.095, 0);
    this.hoverBracket.visible = true;
  }

  clearTransient(): void {
    this.staged = false;
    this.stageElapsed = 0;
    this.dockedRows.fill(true);
    this.hideFlightElements();
    this.hideBackpropElements();
    this.manifold.clearTransient();
    this.corpusColumn.clearTransient();
    if (this.hasData) this.updateTableVisuals(1, 0);
  }

  apply(
    embedding: EmbeddingTelemetry,
    vocab: readonly string[],
    staged: boolean,
    durationSec: number,
  ): void {
    this.vocab = vocab;
    this.hasData = true;
    this.contextIndices = embedding.contextIndices.slice(0, this.desc.contextSize);
    this.tableValues = embedding.table;
    this.tableMaxAbs = Math.max(embedding.maxAbs, 1e-6);
    this.tableBefore = embedding.tableBefore ?? null;
    this.tableDelta = embedding.tableDelta ?? null;
    this.tableMaxDeltaAbs = embedding.maxDeltaAbs ?? 0;
    this.hasBackprop = Boolean(
      this.tableBefore &&
        this.tableDelta &&
        this.tableMaxDeltaAbs > 1e-9 &&
        this.tableBefore.length === this.tableValues.length &&
        this.tableDelta.length === this.tableValues.length,
    );

    this.staged = staged;
    this.stageDuration = Math.max(0.01, durationSec);
    this.stageElapsed = 0;

    // Update context slot letters, embed row glyphs, and floating corpus snippet
    for (let n = 0; n < this.desc.contextSize; n++) {
      const tokIdx = this.contextIndices[n] ?? 0;
      const ch = this.vocab[tokIdx] ?? '?';
      this.contextSlots[n]?.setText(ch, PALETTE.amber);
      this.embedRowGlyphs[n]?.setText(ch, PALETTE.amber);
    }
    this.snippetSprite.setSnippet(
      embedding.snippet,
      embedding.snippetContextStart,
      embedding.snippetContextLength,
    );
    this.corpusColumn.apply(
      embedding.corpusText ?? embedding.snippet,
      embedding.corpusPosition ??
        embedding.snippetContextStart + embedding.snippetContextLength,
      embedding.corpusLabel,
    );

    this.manifold.apply(embedding, vocab, staged);
    this.updateTableVisuals(staged && this.hasBackprop ? 0 : 1, 0);
    this.updateLasers(staged ? 0.35 : 0.45, -1);
    this.hideBackpropElements();

    if (!staged) {
      this.dockedRows.fill(true);
      this.hideFlightElements();
    } else {
      this.dockedRows.fill(false);
    }
  }

  update(dt: number): EmbeddingUpdateResult {
    if (!this.hasData) {
      return {
        dockedRows: this.dockedRows,
        forwardReady: true,
        backpropReady: false,
        embedFrameBoost: 0,
        embedFrameBackprop: 0,
        targetMarkerFlash: 0,
      };
    }

    if (!this.staged) {
      this.dockedRows.fill(true);
      this.hideFlightElements();
      this.hideBackpropElements();
      this.updateLasers(0.45, -1);
      this.corpusColumn.update(dt, -1, 0.55);
      return {
        dockedRows: this.dockedRows,
        forwardReady: true,
        backpropReady: false,
        embedFrameBoost: 0,
        embedFrameBackprop: 0,
        targetMarkerFlash: 0,
      };
    }

    this.stageElapsed += Math.max(0, dt);
    const p = Math.min(1, this.stageElapsed / this.stageDuration);
    const N = Math.max(1, this.desc.contextSize);

    if (!this.hasBackprop) {
      this.hideBackpropElements();
      // 3-phase forward-only timeline (e.g. step 0 / restored checkpoint)
      if (p < 0.12) {
        this.dockedRows.fill(false);
        this.contextHighlight.visible = false;
        this.embedRowBracket.visible = false;
        this.hideFlightElements();
        this.updateLasers(0.25 + 0.35 * (p / 0.12), -1);
        this.corpusColumn.update(dt, -1, 0.78);
        return {
          dockedRows: this.dockedRows,
          forwardReady: false,
          backpropReady: false,
          embedFrameBoost: 0,
          embedFrameBackprop: 0,
          targetMarkerFlash: 0,
        };
      }
      if (p < 0.78) {
        const activeSlot = this.runExtractionPhase((p - 0.12) / 0.66, N, this.tableValues);
        this.corpusColumn.update(dt, activeSlot, 0.85);
        return {
          dockedRows: this.dockedRows,
          forwardReady: false,
          backpropReady: false,
          embedFrameBoost: 0,
          embedFrameBackprop: 0,
          targetMarkerFlash: 0,
        };
      }
      this.dockedRows.fill(true);
      this.contextHighlight.visible = false;
      this.embedRowBracket.visible = false;
      this.hideFlightElements();
      this.updateLasers(0.35, -1);
      this.corpusColumn.update(dt, -1, 0.42);
      const waveP = (p - 0.78) / 0.22;
      return {
        dockedRows: this.dockedRows,
        forwardReady: true,
        backpropReady: false,
        embedFrameBoost: Math.max(0, Math.sin(Math.PI * Math.min(1, waveP * 1.4))),
        embedFrameBackprop: 0,
        targetMarkerFlash: 0,
      };
    }

    // 4-phase timeline with explicit backpropagation return & TABLE C update
    const sourceTable = this.tableBefore ?? this.tableValues;

    // Phase 1 [0.00, 0.08]: Context latch
    if (p < 0.08) {
      this.dockedRows.fill(false);
      this.contextHighlight.visible = false;
      this.embedRowBracket.visible = false;
      this.hideFlightElements();
      this.hideBackpropElements();
      this.updateTableVisuals(0, 0);
      this.updateLasers(0.25 + 0.35 * (p / 0.08), -1);
      this.corpusColumn.update(dt, -1, 0.8);
      return {
        dockedRows: this.dockedRows,
        forwardReady: false,
        backpropReady: false,
        embedFrameBoost: 0,
        embedFrameBackprop: 0,
        targetMarkerFlash: 0,
      };
    }

    // Phase 2 [0.08, 0.54]: Staggered lookup & row docking using pre-update C
    if (p < 0.54) {
      this.hideBackpropElements();
      const activeSlot = this.runExtractionPhase((p - 0.08) / 0.46, N, sourceTable);
      this.corpusColumn.update(dt, activeSlot, 0.85);
      return {
        dockedRows: this.dockedRows,
        forwardReady: false,
        backpropReady: false,
        embedFrameBoost: 0,
        embedFrameBackprop: 0,
        targetMarkerFlash: 0,
      };
    }

    // Phase 3 [0.54, 0.70]: Concatenation lock & forward wave
    if (p < 0.70) {
      this.dockedRows.fill(true);
      this.contextHighlight.visible = false;
      this.embedRowBracket.visible = false;
      this.hideFlightElements();
      this.hideBackpropElements();
      this.updateLasers(0.35, -1);
      this.corpusColumn.update(dt, -1, 0.45);
      const waveP = (p - 0.54) / 0.16;
      return {
        dockedRows: this.dockedRows,
        forwardReady: true,
        backpropReady: false,
        embedFrameBoost: Math.max(0, Math.sin(Math.PI * Math.min(1, waveP * 1.35))),
        embedFrameBackprop: 0,
        targetMarkerFlash: 0,
      };
    }

    // Phase 4 [0.70, 1.00]: Loss flash, reverse network wave, Bezier return & C update
    this.dockedRows.fill(true);
    this.contextHighlight.visible = false;
    this.embedRowBracket.visible = false;
    this.hideFlightElements();
    this.updateLasers(0.22, -1);
    this.corpusColumn.update(dt, -1, 0.38);

    const bpGlobal = (p - 0.70) / 0.30;
    const targetMarkerFlash = Math.max(0, Math.sin(Math.PI * Math.min(1, bpGlobal * 2.2)));
    const embedFrameBackprop = Math.max(
      0,
      Math.sin(Math.PI * clamp01((bpGlobal - 0.15) / 0.55)),
    );
    const bpRail = clamp01((bpGlobal - 0.18) / 0.82);
    const morphRaw = clamp01((bpGlobal - 0.42) / 0.50);
    const morph = morphRaw * morphRaw * (3 - 2 * morphRaw);
    const spikeEnv = Math.max(0, Math.sin(Math.PI * clamp01((bpGlobal - 0.32) / 0.68)));

    this.updateTableVisuals(morph, spikeEnv);
    if (p >= 1) {
      this.hideBackpropElements();
    } else {
      this.updateBackpropVisuals(bpRail, spikeEnv);
    }

    return {
      dockedRows: this.dockedRows,
      forwardReady: true,
      backpropReady: true,
      embedFrameBoost: 0,
      embedFrameBackprop,
      targetMarkerFlash,
    };
  }

  private runExtractionPhase(normProgress: number, N: number, sourceTable: Float32Array): number {
    const rel = clamp01(normProgress) * N;
    const activeSlot = Math.min(N - 1, Math.floor(rel));
    const local = Math.min(1, Math.max(0, rel - activeSlot));

    for (let i = 0; i < N; i++) {
      this.dockedRows[i] = i < activeSlot;
    }

    const slotY = this.contextSlotY(activeSlot);
    this.contextHighlight.position.set(CONTEXT_X, slotY, CONTEXT_Z);
    this.contextHighlight.visible = true;

    this.embedRowBracket.position.set(this.embedX, this.embedRowY[activeSlot] ?? 0.9, 0);
    this.embedRowBracket.visible = true;

    this.updateLasers(0.25, activeSlot);

    const tok = this.contextIndices[activeSlot] ?? 0;
    if (local < 0.18) {
      this.hideFlightElements();
    } else {
      const flightU = (local - 0.18) / 0.82;
      this.updateFlight(activeSlot, tok, flightU, sourceTable);
    }
    return activeSlot;
  }

  private contextSlotY(slot: number): number {
    return CONTEXT_BASE_Y + (this.desc.contextSize - 1 - slot) * CONTEXT_PITCH;
  }

  private rowX(row: number): number {
    const pitch = TABLE_LENGTH / Math.max(1, this.desc.vocabSize);
    return TABLE_MIN_X + (row + 0.5) * pitch;
  }

  private buildContextStand(N: number): DynamicTextSprite {
    const halfBox = CONTEXT_SLOT_SIZE / 2;
    const boxEdges = new THREE.EdgesGeometry(
      new THREE.BoxGeometry(CONTEXT_SLOT_SIZE, CONTEXT_SLOT_SIZE, CONTEXT_SLOT_SIZE),
    );
    const edgeArr = boxEdges.getAttribute('position').array;
    const merged = new Float32Array(edgeArr.length * N);

    for (let n = 0; n < N; n++) {
      const y = this.contextSlotY(n);
      for (let v = 0; v < edgeArr.length; v += 3) {
        const o = n * edgeArr.length + v;
        merged[o] = edgeArr[v] + CONTEXT_X;
        merged[o + 1] = edgeArr[v + 1] + y;
        merged[o + 2] = edgeArr[v + 2] + CONTEXT_Z;
      }

      const glyph = createDynamicTextSprite({
        widthPx: 96,
        heightPx: 96,
        worldHeight: 0.38,
        fontPx: 62,
      });
      glyph.sprite.position.set(CONTEXT_X, y, CONTEXT_Z);
      glyph.setText(' ', PALETTE.amber);
      this.root.add(glyph.sprite);
      this.contextSlots.push(glyph);

      const lagLabel = createTextSprite(`t-${N - n}`, PALETTE.frame, 0.24);
      lagLabel.position.set(CONTEXT_X, y, CONTEXT_Z + 0.72);
      this.root.add(lagLabel);
    }
    boxEdges.dispose();

    const slotsGeom = new THREE.BufferGeometry();
    slotsGeom.setAttribute('position', new THREE.BufferAttribute(merged, 3));
    this.root.add(new THREE.LineSegments(slotsGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })));

    // Outer CAD stand frame + floor legs
    const topY = this.contextSlotY(0) + halfBox + 0.14;
    const botY = this.contextSlotY(N - 1) - halfBox - 0.14;
    const halfStandZ = 0.34;
    const zMin = CONTEXT_Z - halfStandZ;
    const zMax = CONTEXT_Z + halfStandZ;
    const framePts = [
      [CONTEXT_X, botY, zMin], [CONTEXT_X, botY, zMax],
      [CONTEXT_X, botY, zMax], [CONTEXT_X, topY, zMax],
      [CONTEXT_X, topY, zMax], [CONTEXT_X, topY, zMin],
      [CONTEXT_X, topY, zMin], [CONTEXT_X, botY, zMin],
      [CONTEXT_X, botY, zMin], [CONTEXT_X, 0, zMin],
      [CONTEXT_X, botY, zMax], [CONTEXT_X, 0, zMax],
      [CONTEXT_X - 0.26, 0, zMin], [CONTEXT_X + 0.26, 0, zMin],
      [CONTEXT_X - 0.26, 0, zMax], [CONTEXT_X + 0.26, 0, zMax],
      [CONTEXT_X, 0, zMin], [CONTEXT_X, 0, zMax],
    ].flat();
    const frameGeom = new THREE.BufferGeometry();
    frameGeom.setAttribute('position', new THREE.Float32BufferAttribute(framePts, 3));
    this.root.add(new THREE.LineSegments(frameGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })));

    const title = createTextSprite('CONTEXT', PALETTE.phosphor, 0.32);
    title.position.set(CONTEXT_X, topY + 0.34, CONTEXT_Z);
    this.root.add(title);

    const snippetSprite = createDynamicTextSprite({
      widthPx: 580,
      heightPx: 136,
      worldHeight: 0.92,
      fontPx: 44,
    });
    snippetSprite.sprite.position.set(CONTEXT_X + 0.55, topY + 1.18, CONTEXT_Z - 0.35);
    snippetSprite.setSnippet('...', 0, 0);
    this.root.add(snippetSprite.sprite);

    return snippetSprite;
  }

  private buildTablePlate(V: number, E: number, rowPitch: number): THREE.InstancedMesh {
    const zMin = -this.halfW;
    const zMax = this.halfW;

    // Outer border
    const borderPts = [
      [TABLE_MIN_X, 0.02, zMin], [TABLE_MAX_X, 0.02, zMin],
      [TABLE_MAX_X, 0.02, zMin], [TABLE_MAX_X, 0.02, zMax],
      [TABLE_MAX_X, 0.02, zMax], [TABLE_MIN_X, 0.02, zMax],
      [TABLE_MIN_X, 0.02, zMax], [TABLE_MIN_X, 0.02, zMin],
    ].flat();
    const borderGeom = new THREE.BufferGeometry();
    borderGeom.setAttribute('position', new THREE.Float32BufferAttribute(borderPts, 3));
    this.plateGroup.add(new THREE.LineSegments(borderGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })));

    // Internal row & column divider grid
    const gridPts: number[] = [];
    for (let r = 1; r < V; r++) {
      const gx = TABLE_MIN_X + r * rowPitch;
      gridPts.push(gx, 0.018, zMin, gx, 0.018, zMax);
    }
    for (let c = 1; c < E; c++) {
      const gz = ((E / 2) - c) * this.nodeGap;
      gridPts.push(TABLE_MIN_X, 0.018, gz, TABLE_MAX_X, 0.018, gz);
    }
    if (gridPts.length > 0) {
      const gridGeom = new THREE.BufferGeometry();
      gridGeom.setAttribute('position', new THREE.Float32BufferAttribute(gridPts, 3));
      this.plateGroup.add(new THREE.LineSegments(gridGeom, new THREE.LineBasicMaterial({ color: PALETTE.dim })));
    }

    // Instanced cubes for all V x E table cells
    const count = Math.max(1, V * E);
    const mesh = new THREE.InstancedMesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
      count,
    );
    mesh.count = V * E;
    mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    const dimColor = PALETTE.dim.clone();
    for (let i = 0; i < V * E; i++) mesh.setColorAt(i, dimColor);
    mesh.frustumCulled = false;
    this.plateGroup.add(mesh);

    // Floor label strips (1 texture for all vocab rows, 1 texture for d0..d{E-1})
    const vocabStrip = createFloorLabelStrip(this.vocab, {
      worldWidth: TABLE_LENGTH,
      worldHeight: 0.28,
      color: PALETTE.frame,
      alongX: true,
      fontPx: 26,
    });
    vocabStrip.position.set((TABLE_MIN_X + TABLE_MAX_X) / 2, 0.025, zMax + 0.22);
    this.plateGroup.add(vocabStrip);

    const dimLabels = Array.from({ length: E }, (_, c) => `d${c}`);
    const dimStrip = createFloorLabelStrip(dimLabels, {
      worldWidth: E * this.nodeGap,
      worldHeight: 0.26,
      color: PALETTE.amber,
      alongX: false,
      fontPx: 26,
    });
    dimStrip.position.set(TABLE_MAX_X + 0.22, 0.025, 0);
    this.plateGroup.add(dimStrip);

    const title = createTextSprite(`TABLE C ${V}x${E}`, PALETTE.phosphor, 0.28);
    title.position.set((TABLE_MIN_X + TABLE_MAX_X) / 2, 0.10, zMax + 0.62);
    this.plateGroup.add(title);

    // Cyan wireframe row selection brackets (one per context slot)
    const bracketBox = new THREE.BoxGeometry(Math.max(0.16, rowPitch * 0.92), 0.16, E * this.nodeGap + 0.08);
    const bracketGeom = new THREE.EdgesGeometry(bracketBox);
    bracketBox.dispose();
    for (let n = 0; n < this.desc.contextSize; n++) {
      const bracket = new THREE.LineSegments(
        bracketGeom.clone(),
        new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
      );
      bracket.visible = false;
      this.plateGroup.add(bracket);
      this.tableBrackets.push(bracket);
    }
    bracketGeom.dispose();

    return mesh;
  }

  private buildEmbedAnnotations(N: number, E: number, embedPositions: Float32Array): THREE.LineSegments {
    // Horizontal divider lines between rows on EMBED NxE
    if (N > 1) {
      const divPts: number[] = [];
      for (let r = 1; r < N; r++) {
        const y = (this.embedRowY[r - 1] + this.embedRowY[r]) / 2;
        divPts.push(this.embedX, y, -this.halfW, this.embedX, y, this.halfW);
      }
      const divGeom = new THREE.BufferGeometry();
      divGeom.setAttribute('position', new THREE.Float32BufferAttribute(divPts, 3));
      this.root.add(new THREE.LineSegments(divGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })));
    }

    // Top column labels d0..d{E-1}
    const topY = (this.embedRowY[0] ?? 0.9) + this.nodeGap * 0.5;
    for (let c = 0; c < E; c++) {
      const z = c * 3 + 2 < embedPositions.length ? embedPositions[c * 3 + 2] : this.colZ[c];
      const lbl = createTextSprite(`d${c}`, PALETTE.amber, 0.22);
      lbl.position.set(this.embedX, topY + 0.22, z);
      this.root.add(lbl);
    }

    // Dynamic row character labels along +Z edge of EMBED NxE
    for (let n = 0; n < N; n++) {
      const glyph = createDynamicTextSprite({
        widthPx: 96,
        heightPx: 96,
        worldHeight: 0.34,
        fontPx: 58,
      });
      glyph.sprite.position.set(this.embedX, this.embedRowY[n] ?? 0.9, this.halfW + 0.44);
      glyph.setText(' ', PALETTE.amber);
      this.root.add(glyph.sprite);
      this.embedRowGlyphs.push(glyph);
    }

    // Target row highlight bracket on EMBED NxE
    const rowBracketGeom = new THREE.EdgesGeometry(
      new THREE.BoxGeometry(this.nodeSize + 0.12, this.nodeGap * 0.92, E * this.nodeGap + 0.08),
    );
    const bracket = new THREE.LineSegments(
      rowBracketGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
    );
    bracket.visible = false;
    this.root.add(bracket);
    return bracket;
  }

  private updateTableVisuals(morph = 1, spikeEnv = 0): void {
    this.currentMorph = morph;
    this.currentSpikeEnv = spikeEnv;
    this.manifold.updateVisuals(morph, spikeEnv);
    if (this.manifoldMode) return;
    const { vocabSize: V, embedDim: E } = this.desc;
    const selected = new Set(this.contextIndices);
    const inv = 1 / this.tableMaxAbs;
    const invDelta = this.tableMaxDeltaAbs > 1e-9 ? 1 / this.tableMaxDeltaAbs : 0;

    for (let r = 0; r < V; r++) {
      const rx = this.rowX(r);
      const isSelected = selected.has(r);
      const rowBoost = isSelected || r === this.selectedRow ? 1.0 : 0.32;

      for (let c = 0; c < E; c++) {
        const idx = r * E + c;
        const afterVal = idx < this.tableValues.length ? this.tableValues[idx] : 0;
        const beforeVal =
          this.tableBefore && idx < this.tableBefore.length ? this.tableBefore[idx] : afterVal;
        const val = THREE.MathUtils.lerp(beforeVal, afterVal, morph);
        const mag = Math.min(1, Math.abs(val) * inv);
        const f = 0.25 + 0.75 * mag;
        const sx = this.cellMaxX * f;
        const sy = this.cellMaxY * f;
        const sz = this.cellMaxZ * f;

        this.tmpMat.makeScale(sx, sy, sz);
        this.tmpMat.setPosition(rx, 0.02 + sy / 2, this.colZ[c] ?? 0);
        this.tableMesh.setMatrixAt(idx, this.tmpMat);

        const base = val >= 0 ? PALETTE.phosphor : PALETTE.magenta;
        let scalar = rowBoost * (0.35 + 0.65 * mag);
        this.tmpColor.copy(base);
        if (spikeEnv > 0 && this.tableDelta && invDelta > 0 && idx < this.tableDelta.length) {
          const delta = this.tableDelta[idx];
          const normDelta = Math.min(1, Math.abs(delta) * invDelta);
          if (normDelta > 0.01) {
            const nudgeColor = delta >= 0 ? PALETTE.amber : PALETTE.magenta;
            this.tmpColor.lerp(nudgeColor, Math.min(1, normDelta * spikeEnv * 0.85));
            scalar = Math.min(1.2, scalar + normDelta * spikeEnv * (isSelected ? 0.65 : 0.35));
          }
        }
        this.tmpColor.multiplyScalar(scalar);
        this.tableMesh.setColorAt(idx, this.tmpColor);
      }
    }
    this.tableMesh.instanceMatrix.needsUpdate = true;
    if (this.tableMesh.instanceColor) this.tableMesh.instanceColor.needsUpdate = true;

    for (let n = 0; n < this.tableBrackets.length; n++) {
      const bracket = this.tableBrackets[n];
      const tok = this.contextIndices[n];
      if (tok === undefined || tok < 0 || tok >= V) {
        bracket.visible = false;
        continue;
      }
      bracket.position.set(this.rowX(tok), 0.09 + 0.012 * n, 0);
      bracket.visible = true;
    }
  }

  private updateLasers(baseIntensity: number, activeSlot: number): void {
    const N = this.desc.contextSize;
    const pos = this.laserPosAttr.array as Float32Array;
    const col = this.laserColAttr.array as Float32Array;
    let segCount = 0;

    for (let n = 0; n < N; n++) {
      const tok = this.contextIndices[n];
      if (tok === undefined || tok < 0 || tok >= this.desc.vocabSize) continue;
      const o = segCount * 6;
      pos[o] = CONTEXT_X;
      pos[o + 1] = this.contextSlotY(n);
      pos[o + 2] = CONTEXT_Z - CONTEXT_SLOT_SIZE * 0.5;
      if (this.manifoldMode) {
        this.manifold.getTokenWorldPosition(tok, this.tmpPos);
        pos[o + 3] = this.tmpPos.x;
        pos[o + 4] = this.tmpPos.y;
        pos[o + 5] = this.tmpPos.z;
      } else {
        pos[o + 3] = this.rowX(tok);
        pos[o + 4] = 0.09;
        pos[o + 5] = this.halfW + 0.04;
      }

      const intensity = n === activeSlot ? 1.0 : baseIntensity;
      col[o] = col[o + 3] = PALETTE.cyan.r * intensity;
      col[o + 1] = col[o + 4] = PALETTE.cyan.g * intensity;
      col[o + 2] = col[o + 5] = PALETTE.cyan.b * intensity;
      segCount++;
    }

    this.laserLines.geometry.setDrawRange(0, segCount * 2);
    this.laserPosAttr.needsUpdate = true;
    this.laserColAttr.needsUpdate = true;
    this.laserLines.visible = this.linksVisible && segCount > 0;
  }

  private railControlPoints(slot: number, tok: number, colIdx: number) {
    const z = this.colZ[colIdx] ?? 0;
    const targetY = this.embedRowY[slot] ?? 0.9;
    if (this.manifoldMode) {
      this.manifold.getTokenWorldPosition(tok, this.tmpPos);
      const p0x = this.tmpPos.x;
      const p0y = this.tmpPos.y;
      const p0z = this.tmpPos.z;
      return {
        p0x,
        p0y,
        p0z,
        p1x: THREE.MathUtils.lerp(p0x, this.embedX, 0.35),
        p1y: Math.max(p0y + 0.25, targetY * 0.85),
        p1z: THREE.MathUtils.lerp(p0z, z, 0.35),
        p2x: this.embedX - 1.1,
        p2y: targetY,
        p2z: THREE.MathUtils.lerp(p0z, z, 0.85),
        p3x: this.embedX,
        p3y: targetY,
        p3z: z,
      };
    }
    const rx = this.rowX(tok);
    return {
      p0x: rx,
      p0y: 0.08,
      p0z: z,
      p1x: rx + 0.85,
      p1y: Math.max(0.95, targetY * 0.72),
      p1z: z,
      p2x: this.embedX - 1.1,
      p2y: targetY,
      p2z: z,
      p3x: this.embedX,
      p3y: targetY,
      p3z: z,
    };
  }

  private updateFlight(
    slot: number,
    tok: number,
    uRaw: number,
    sourceTable: Float32Array,
  ): void {
    const E = this.desc.embedDim;
    const u = Math.min(1, Math.max(0, uRaw));
    const eased = u * u * (3 - 2 * u);

    const railPos = this.railPosAttr.array as Float32Array;
    const railCol = this.railColAttr.array as Float32Array;
    const dotPos = this.railDotPosAttr.array as Float32Array;
    const dotCol = this.railDotColAttr.array as Float32Array;
    const cagePos = this.ghostCagePosAttr.array as Float32Array;

    const inv = 1 / this.tableMaxAbs;
    const railIntensity = 0.85;

    for (let c = 0; c < E; c++) {
      const { p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z, p3x, p3y, p3z } =
        this.railControlPoints(slot, tok, c);

      // Guide rail polyline segments
      for (let s = 0; s < RAIL_SEGMENTS; s++) {
        const t0 = s / RAIL_SEGMENTS;
        const t1 = (s + 1) / RAIL_SEGMENTS;
        const x0 = cubicBezier1D(p0x, p1x, p2x, p3x, t0);
        const y0 = cubicBezier1D(p0y, p1y, p2y, p3y, t0);
        const z0 = cubicBezier1D(p0z, p1z, p2z, p3z, t0);
        const x1 = cubicBezier1D(p0x, p1x, p2x, p3x, t1);
        const y1 = cubicBezier1D(p0y, p1y, p2y, p3y, t1);
        const z1 = cubicBezier1D(p0z, p1z, p2z, p3z, t1);
        const o = (c * RAIL_SEGMENTS + s) * 6;
        railPos[o] = x0;
        railPos[o + 1] = y0;
        railPos[o + 2] = z0;
        railPos[o + 3] = x1;
        railPos[o + 4] = y1;
        railPos[o + 5] = z1;

        const fade0 = 0.35 + 0.65 * Math.sin(Math.PI * t0);
        const fade1 = 0.35 + 0.65 * Math.sin(Math.PI * t1);
        railCol[o] = PALETTE.cyan.r * railIntensity * fade0;
        railCol[o + 1] = PALETTE.cyan.g * railIntensity * fade0;
        railCol[o + 2] = PALETTE.cyan.b * railIntensity * fade0;
        railCol[o + 3] = PALETTE.cyan.r * railIntensity * fade1;
        railCol[o + 4] = PALETTE.cyan.g * railIntensity * fade1;
        railCol[o + 5] = PALETTE.cyan.b * railIntensity * fade1;
      }

      // Directional pulse dots along each rail
      for (let d = 0; d < DOTS_PER_RAIL; d++) {
        const tDot = (u * 1.3 + d / DOTS_PER_RAIL) % 1;
        const idx = (c * DOTS_PER_RAIL + d) * 3;
        dotPos[idx] = cubicBezier1D(p0x, p1x, p2x, p3x, tDot);
        dotPos[idx + 1] = cubicBezier1D(p0y, p1y, p2y, p3y, tDot);
        dotPos[idx + 2] = cubicBezier1D(p0z, p1z, p2z, p3z, tDot);
        const fade = Math.sin(Math.PI * tDot);
        dotCol[idx] = PALETTE.cyan.r * fade;
        dotCol[idx + 1] = PALETTE.cyan.g * fade;
        dotCol[idx + 2] = PALETTE.cyan.b * fade;
      }

      // Ghost cube + cyan wireframe cage interpolated along the curve
      const gx = cubicBezier1D(p0x, p1x, p2x, p3x, eased);
      const gy = cubicBezier1D(p0y, p1y, p2y, p3y, eased);
      const gz = cubicBezier1D(p0z, p1z, p2z, p3z, eased);
      const valIdx = tok * E + c;
      const val = valIdx < sourceTable.length ? sourceTable[valIdx] : 0;
      const mag = Math.min(1, Math.abs(val) * inv);
      const f = 0.25 + 0.75 * mag;

      const sx = THREE.MathUtils.lerp(this.cellMaxX, this.nodeSize, eased) * f;
      const sy = THREE.MathUtils.lerp(this.cellMaxY, this.nodeSize, eased) * f;
      const sz = THREE.MathUtils.lerp(this.cellMaxZ, this.nodeSize, eased) * f;
      this.tmpMat.makeScale(sx, sy, sz);
      this.tmpMat.setPosition(gx, gy, gz);
      this.ghostMesh.setMatrixAt(c, this.tmpMat);

      const base = val >= 0 ? PALETTE.phosphor : PALETTE.magenta;
      this.tmpColor.copy(base).multiplyScalar(0.75 + 0.25 * mag);
      this.ghostMesh.setColorAt(c, this.tmpColor);

      const cx = THREE.MathUtils.lerp(this.cellMaxX * 1.15, this.nodeSize, eased) * 0.5;
      const cy = THREE.MathUtils.lerp(this.cellMaxY * 1.15, this.nodeSize, eased) * 0.5;
      const cz = THREE.MathUtils.lerp(this.cellMaxZ * 1.15, this.nodeSize, eased) * 0.5;
      writeBoxEdges(cagePos, c * 72, gx, gy, gz, cx, cy, cz);
    }

    this.railLines.geometry.setDrawRange(0, E * RAIL_SEGMENTS * 2);
    this.railPosAttr.needsUpdate = true;
    this.railColAttr.needsUpdate = true;
    this.railLines.visible = this.linksVisible;

    this.railDots.geometry.setDrawRange(0, E * DOTS_PER_RAIL);
    this.railDotPosAttr.needsUpdate = true;
    this.railDotColAttr.needsUpdate = true;
    this.railDots.visible = this.pulsesVisible;

    this.ghostMesh.instanceMatrix.needsUpdate = true;
    if (this.ghostMesh.instanceColor) this.ghostMesh.instanceColor.needsUpdate = true;
    this.ghostMesh.visible = true;

    this.ghostCages.geometry.setDrawRange(0, E * 24);
    this.ghostCagePosAttr.needsUpdate = true;
    this.ghostCages.visible = true;
  }

  private updateBackpropVisuals(bpRail: number, spikeEnv: number): void {
    const { contextSize: N, embedDim: E, vocabSize: V } = this.desc;
    const delta = this.tableDelta;
    if (!delta || this.tableMaxDeltaAbs <= 1e-9) {
      this.hideBackpropElements();
      return;
    }

    const invDelta = 1 / this.tableMaxDeltaAbs;
    const invVal = 1 / this.tableMaxAbs;
    const railPos = this.backpropRailPosAttr.array as Float32Array;
    const railCol = this.backpropRailColAttr.array as Float32Array;
    const dotPos = this.backpropDotPosAttr.array as Float32Array;
    const dotCol = this.backpropDotColAttr.array as Float32Array;

    let railSegCount = 0;
    let dotCount = 0;

    if (bpRail > 0) {
      const railEnv = Math.sin(Math.PI * Math.min(1, bpRail));
      for (let n = 0; n < N; n++) {
        const tok = this.contextIndices[n];
        if (tok === undefined || tok < 0 || tok >= V) continue;

        for (let c = 0; c < E; c++) {
          const { p0x, p0y, p0z, p1x, p1y, p1z, p2x, p2y, p2z, p3x, p3y, p3z } =
            this.railControlPoints(n, tok, c);
          const dVal = delta[tok * E + c] ?? 0;
          const normDelta = Math.min(1, Math.abs(dVal) * invDelta);
          const col = dVal >= 0 ? PALETTE.amber : PALETTE.magenta;
          const intensity = (0.25 + 0.75 * normDelta) * (0.35 + 0.65 * railEnv);

          for (let s = 0; s < RAIL_SEGMENTS; s++) {
            const t0 = s / RAIL_SEGMENTS;
            const t1 = (s + 1) / RAIL_SEGMENTS;
            const o = railSegCount * 6;
            railPos[o] = cubicBezier1D(p0x, p1x, p2x, p3x, t0);
            railPos[o + 1] = cubicBezier1D(p0y, p1y, p2y, p3y, t0);
            railPos[o + 2] = cubicBezier1D(p0z, p1z, p2z, p3z, t0);
            railPos[o + 3] = cubicBezier1D(p0x, p1x, p2x, p3x, t1);
            railPos[o + 4] = cubicBezier1D(p0y, p1y, p2y, p3y, t1);
            railPos[o + 5] = cubicBezier1D(p0z, p1z, p2z, p3z, t1);

            const fade0 = 0.35 + 0.65 * Math.sin(Math.PI * t0);
            const fade1 = 0.35 + 0.65 * Math.sin(Math.PI * t1);
            railCol[o] = col.r * intensity * fade0;
            railCol[o + 1] = col.g * intensity * fade0;
            railCol[o + 2] = col.b * intensity * fade0;
            railCol[o + 3] = col.r * intensity * fade1;
            railCol[o + 4] = col.g * intensity * fade1;
            railCol[o + 5] = col.b * intensity * fade1;
            railSegCount++;
          }

          for (let d = 0; d < DOTS_PER_RAIL; d++) {
            const phase = (bpRail * 1.4 + d / DOTS_PER_RAIL) % 1;
            // Reverse direction: travel from t=1 (EMBED) back down to t=0 (TABLE C).
            const tDot = 1 - phase;
            const idx = dotCount * 3;
            dotPos[idx] = cubicBezier1D(p0x, p1x, p2x, p3x, tDot);
            dotPos[idx + 1] = cubicBezier1D(p0y, p1y, p2y, p3y, tDot);
            dotPos[idx + 2] = cubicBezier1D(p0z, p1z, p2z, p3z, tDot);
            const fade = Math.sin(Math.PI * tDot) * (0.45 + 0.55 * normDelta);
            dotCol[idx] = col.r * fade;
            dotCol[idx + 1] = col.g * fade;
            dotCol[idx + 2] = col.b * fade;
            dotCount++;
          }
        }
      }
    }

    this.backpropRailLines.geometry.setDrawRange(0, railSegCount * 2);
    this.backpropRailPosAttr.needsUpdate = true;
    this.backpropRailColAttr.needsUpdate = true;
    this.backpropRailLines.visible = this.linksVisible && railSegCount > 0;

    this.backpropDotPoints.geometry.setDrawRange(0, dotCount);
    this.backpropDotPosAttr.needsUpdate = true;
    this.backpropDotColAttr.needsUpdate = true;
    this.backpropDotPoints.visible = this.pulsesVisible && dotCount > 0;

    // Vertical gradient delta spikes rising from updated TABLE C cells
    const spikePos = this.deltaSpikePosAttr.array as Float32Array;
    const spikeCol = this.deltaSpikeColAttr.array as Float32Array;
    let spikeCount = 0;

    if (spikeEnv > 0 && !this.manifoldMode) {
      const selected = new Set(this.contextIndices);
      for (let r = 0; r < V; r++) {
        const rx = this.rowX(r);
        const isProbe = selected.has(r);
        const maxH = isProbe ? 0.44 : 0.22;
        for (let c = 0; c < E; c++) {
          const idx = r * E + c;
          const dVal = idx < delta.length ? delta[idx] : 0;
          if (Math.abs(dVal) <= 1e-7) continue;
          const normDelta = Math.min(1, Math.abs(dVal) * invDelta);
          const spikeH = maxH * normDelta * spikeEnv;
          if (spikeH <= 0.004) continue;

          const val = idx < this.tableValues.length ? this.tableValues[idx] : 0;
          const sy = this.cellMaxY * (0.25 + 0.75 * Math.min(1, Math.abs(val) * invVal));
          const yBase = 0.02 + sy;
          const cz = this.colZ[c] ?? 0;

          const o = spikeCount * 6;
          spikePos[o] = rx;
          spikePos[o + 1] = yBase;
          spikePos[o + 2] = cz;
          spikePos[o + 3] = rx;
          spikePos[o + 4] = yBase + spikeH;
          spikePos[o + 5] = cz;

          const col = dVal >= 0 ? PALETTE.amber : PALETTE.magenta;
          const intensity = (isProbe ? 1.0 : 0.6) * (0.35 + 0.65 * spikeEnv);
          spikeCol[o] = col.r * intensity;
          spikeCol[o + 1] = col.g * intensity;
          spikeCol[o + 2] = col.b * intensity;
          spikeCol[o + 3] = col.r * intensity;
          spikeCol[o + 4] = col.g * intensity;
          spikeCol[o + 5] = col.b * intensity;
          spikeCount++;
        }
      }
    }

    this.deltaSpikeLines.geometry.setDrawRange(0, spikeCount * 2);
    this.deltaSpikePosAttr.needsUpdate = true;
    this.deltaSpikeColAttr.needsUpdate = true;
    this.deltaSpikeLines.visible = !this.manifoldMode && this.linksVisible && spikeCount > 0;
  }

  private hideFlightElements(): void {
    this.contextHighlight.visible = false;
    this.embedRowBracket.visible = false;
    this.railLines.visible = false;
    this.railLines.geometry.setDrawRange(0, 0);
    this.railDots.visible = false;
    this.railDots.geometry.setDrawRange(0, 0);
    this.ghostMesh.visible = false;
    this.ghostCages.visible = false;
    this.ghostCages.geometry.setDrawRange(0, 0);
  }

  private hideBackpropElements(): void {
    this.backpropRailLines.visible = false;
    this.backpropRailLines.geometry.setDrawRange(0, 0);
    this.backpropDotPoints.visible = false;
    this.backpropDotPoints.geometry.setDrawRange(0, 0);
    this.deltaSpikeLines.visible = false;
    this.deltaSpikeLines.geometry.setDrawRange(0, 0);
  }
}

function clamp01(v: number): number {
  return Math.min(1, Math.max(0, v));
}

function cubicBezier1D(p0: number, p1: number, p2: number, p3: number, t: number): number {
  const u = 1 - t;
  return u * u * u * p0 + 3 * u * u * t * p1 + 3 * u * t * t * p2 + t * t * t * p3;
}

function writeBoxEdges(
  out: Float32Array,
  offset: number,
  x: number,
  y: number,
  z: number,
  hx: number,
  hy: number,
  hz: number,
): void {
  const x0 = x - hx;
  const x1 = x + hx;
  const y0 = y - hy;
  const y1 = y + hy;
  const z0 = z - hz;
  const z1 = z + hz;
  const pts = [
    x0, y0, z0, x1, y0, z0,
    x1, y0, z0, x1, y0, z1,
    x1, y0, z1, x0, y0, z1,
    x0, y0, z1, x0, y0, z0,
    x0, y1, z0, x1, y1, z0,
    x1, y1, z0, x1, y1, z1,
    x1, y1, z1, x0, y1, z1,
    x0, y1, z1, x0, y1, z0,
    x0, y0, z0, x0, y1, z0,
    x1, y0, z0, x1, y1, z0,
    x1, y0, z1, x1, y1, z1,
    x0, y0, z1, x0, y1, z1,
  ];
  out.set(pts, offset);
}
