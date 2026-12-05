import * as THREE from 'three';
import {
  EmbeddingManifoldProjector,
  type ManifoldProjection,
  type TokenClusterKind,
} from '../model/embeddingProjection';
import type { EmbeddingDescriptor, EmbeddingTelemetry } from '../telemetry/types';
import { PALETTE } from './palette';
import { createDynamicTextSprite, createTextSprite, type DynamicTextSprite } from './textSprite';

const BASE_CENTER_X = -5.6;
const BASE_CENTER_Y = 1.85;
const BASE_CENTER_Z = 0.0;
const BASE_HALF_X = 2.65;
const BASE_HALF_Y = 1.55;
const BASE_HALF_Z = 2.25;
const MARGIN_X = 0.26;
const MARGIN_Y = 0.24;
const MARGIN_Z = 0.26;
const FLOOR_Y = 0.04;
const FLOOR_CLEARANCE = BASE_CENTER_Y - FLOOR_Y - BASE_HALF_Y;
const MIN_SPREAD = 1.0;
const MAX_SPREAD = 3.0;

const STAGE_GRID_X_DIVS = 10;
const STAGE_GRID_Z_DIVS = 8;
const STAGE_GRID_VERTICES = (STAGE_GRID_X_DIVS - 1 + (STAGE_GRID_Z_DIVS - 1)) * 2;
const STAGE_FRAME_VERTICES = 18;

const ELLIPSOID_RINGS = 5;
const ELLIPSOID_SEGMENTS = 32;
const ELLIPSOID_DASH_COUNT = ELLIPSOID_SEGMENTS / 2;
const ELLIPSOID_VERTICES = ELLIPSOID_RINGS * ELLIPSOID_DASH_COUNT * 2;
const KNN_EDGES_PER_TOKEN = 2;
const TRAIL_LEN = 24;
const DIAMOND_STRIDE = 5;
const MAX_DIAMONDS_PER_TOKEN = 4;
const VERTS_PER_DIAMOND = 16;
const RETICLE_SEGMENTS = 24;

const CLUSTER_KINDS: readonly TokenClusterKind[] = ['vowels', 'consonants', 'delim'];
const CLUSTER_LABELS: Record<TokenClusterKind, string> = {
  vowels: 'VOWELS',
  consonants: 'CONSONANTS',
  delim: 'DELIM',
};
const CLUSTER_COLORS: Record<TokenClusterKind, THREE.Color> = {
  vowels: PALETTE.cyan,
  consonants: PALETTE.phosphor,
  delim: PALETTE.amber,
};

/**
 * Semantic 3D Cluster Manifold visualization of `TABLE C`:
 * live 6D->3D PCA projection, wireframe cluster ellipsoids (`VOWELS`,
 * `CONSONANTS`, `DELIM`), nearest-neighbor constellation edges, plumb lines,
 * active context target reticles, `−η∇C` backprop velocity arrows, and
 * fading historical drift trails.
 *
 * All GPU resources are pre-allocated in the constructor and updated in-place.
 */
export class EmbeddingManifold {
  readonly root = new THREE.Group();

  private readonly desc: EmbeddingDescriptor;
  private readonly projector = new EmbeddingManifoldProjector();

  // Dynamic spread & stage box dimensions
  private spread = 1;
  private halfX = BASE_HALF_X;
  private halfY = BASE_HALF_Y;
  private halfZ = BASE_HALF_Z;
  private innerX = BASE_HALF_X - MARGIN_X;
  private innerY = BASE_HALF_Y - MARGIN_Y;
  private innerZ = BASE_HALF_Z - MARGIN_Z;
  private centerX = BASE_CENTER_X;
  private centerY = BASE_CENTER_Y;
  private centerZ = BASE_CENTER_Z;

  private readonly stageGridPosAttr: THREE.BufferAttribute;
  private readonly stageFramePosAttr: THREE.BufferAttribute;
  private readonly titleSprite: THREE.Sprite;
  private readonly pc1Label: THREE.Sprite;
  private readonly pc2Label: THREE.Sprite;
  private readonly pc3Label: THREE.Sprite;
  private readonly varianceSprite: DynamicTextSprite;
  private readonly clusterEllipsoids = new Map<
    TokenClusterKind,
    {
      lines: THREE.LineSegments;
      material: THREE.LineBasicMaterial;
      posAttr: THREE.BufferAttribute;
      label: THREE.Sprite;
    }
  >();

  private readonly tokenMesh: THREE.InstancedMesh;
  private readonly tokenLabels: THREE.Sprite[] = [];
  private readonly plumbLines: THREE.LineSegments;
  private readonly plumbPosAttr: THREE.BufferAttribute;
  private readonly plumbColAttr: THREE.BufferAttribute;
  private readonly knnLines: THREE.LineSegments;
  private readonly knnPosAttr: THREE.BufferAttribute;
  private readonly knnColAttr: THREE.BufferAttribute;

  private readonly contextReticles: THREE.LineSegments[] = [];
  private readonly selectedReticle: THREE.LineSegments;
  private readonly hoverReticle: THREE.LineSegments;

  private readonly velocityLines: THREE.LineSegments;
  private readonly velocityPosAttr: THREE.BufferAttribute;
  private readonly velocityColAttr: THREE.BufferAttribute;

  private readonly trailLines: THREE.LineSegments;
  private readonly trailPosAttr: THREE.BufferAttribute;
  private readonly trailColAttr: THREE.BufferAttribute;
  private readonly ghostDiamonds: THREE.LineSegments;
  private readonly ghostDiamondPosAttr: THREE.BufferAttribute;
  private readonly ghostDiamondColAttr: THREE.BufferAttribute;
  /** Ring buffer of normalized PCA coordinates [-1, 1]^3 so trails scale live with `spread`. */
  private readonly trailHistory: Float32Array;
  private trailLen = 0;
  private trailHead = 0;

  // Per-token world coordinates & state
  private readonly beforeWorld: Float32Array;
  private readonly afterWorld: Float32Array;
  private readonly currentWorld: Float32Array;
  private projection: ManifoldProjection | null = null;
  private contextIndices: number[] = [];
  private selectedRow: number | null = null;
  private hoveredRow: number | null = null;
  private linksVisible = true;
  private hasData = false;
  private currentMorph = 1;
  private currentSpikeEnv = 0;

  // Scratch math
  private readonly tmpMat = new THREE.Matrix4();
  private readonly tmpQuat = new THREE.Quaternion();
  private readonly tmpScale = new THREE.Vector3();
  private readonly tmpPos = new THREE.Vector3();
  private readonly tmpColor = new THREE.Color();
  private readonly pickBox = new THREE.Box3();
  private readonly pickHit = new THREE.Vector3();
  private readonly tmpDir = new THREE.Vector3();
  private readonly tmpRef = new THREE.Vector3();
  private readonly tmpPerpA = new THREE.Vector3();
  private readonly tmpPerpB = new THREE.Vector3();

  constructor(desc: EmbeddingDescriptor, vocab: readonly string[]) {
    this.desc = desc;
    this.root.name = 'embedding-manifold';

    const V = Math.max(1, desc.vocabSize);
    const N = Math.max(1, desc.contextSize);

    this.beforeWorld = new Float32Array(V * 3);
    this.afterWorld = new Float32Array(V * 3);
    this.currentWorld = new Float32Array(V * 3);
    this.trailHistory = new Float32Array(V * TRAIL_LEN * 3);

    // 1. CAD wireframe stage box, floor grid, and variance readout (pre-allocated for live spread scaling)
    this.stageGridPosAttr = new THREE.BufferAttribute(new Float32Array(STAGE_GRID_VERTICES * 3), 3);
    this.stageGridPosAttr.setUsage(THREE.DynamicDrawUsage);
    const gridGeom = new THREE.BufferGeometry();
    gridGeom.setAttribute('position', this.stageGridPosAttr);
    const stageGridLines = new THREE.LineSegments(
      gridGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.dim }),
    );
    stageGridLines.frustumCulled = false;
    this.root.add(stageGridLines);

    this.stageFramePosAttr = new THREE.BufferAttribute(new Float32Array(STAGE_FRAME_VERTICES * 3), 3);
    this.stageFramePosAttr.setUsage(THREE.DynamicDrawUsage);
    const frameGeom = new THREE.BufferGeometry();
    frameGeom.setAttribute('position', this.stageFramePosAttr);
    const stageFrameLines = new THREE.LineSegments(
      frameGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.frame }),
    );
    stageFrameLines.frustumCulled = false;
    this.root.add(stageFrameLines);

    this.titleSprite = createTextSprite('TABLE C // 3D MANIFOLD · PCA 6D→3D', PALETTE.phosphor, 0.27);
    this.root.add(this.titleSprite);

    this.pc1Label = createTextSprite('PC1', PALETTE.frame, 0.22);
    this.root.add(this.pc1Label);

    this.pc2Label = createTextSprite('PC2', PALETTE.frame, 0.22);
    this.root.add(this.pc2Label);

    this.pc3Label = createTextSprite('PC3', PALETTE.frame, 0.22);
    this.root.add(this.pc3Label);

    this.varianceSprite = createDynamicTextSprite({
      widthPx: 640,
      heightPx: 64,
      worldHeight: 0.24,
      fontPx: 28,
    });
    this.varianceSprite.setText('PC1 --% · PC2 --% · PC3 --%', PALETTE.cyan);
    this.root.add(this.varianceSprite.sprite);

    this.syncStageBoxGeometry();

    // 2. Semantic cluster wireframe ellipsoids (subtle dashed vector cages)
    for (const kind of CLUSTER_KINDS) {
      const posAttr = new THREE.BufferAttribute(new Float32Array(ELLIPSOID_VERTICES * 3), 3);
      posAttr.setUsage(THREE.DynamicDrawUsage);
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', posAttr);
      geom.setDrawRange(0, 0);
      const material = new THREE.LineBasicMaterial({
        color: CLUSTER_COLORS[kind],
        transparent: true,
        opacity: 0.22,
        depthWrite: false,
      });
      const lines = new THREE.LineSegments(geom, material);
      lines.frustumCulled = false;
      lines.renderOrder = 2;
      lines.visible = false;
      this.root.add(lines);

      const label = createTextSprite(CLUSTER_LABELS[kind], CLUSTER_COLORS[kind], 0.22);
      label.visible = false;
      this.root.add(label);

      this.clusterEllipsoids.set(kind, { lines, material, posAttr, label });
    }

    // 3. Token octahedron nodes (InstancedMesh) + character sprites
    const octGeom = new THREE.OctahedronGeometry(0.11, 0);
    this.tokenMesh = new THREE.InstancedMesh(
      octGeom,
      new THREE.MeshBasicMaterial({ color: 0xffffff }),
      V,
    );
    this.tokenMesh.count = desc.vocabSize;
    this.tokenMesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    for (let r = 0; r < desc.vocabSize; r++) {
      this.tokenMesh.setColorAt(r, PALETTE.dim);
      const tok = vocab[r] ?? '?';
      const glyph = createTextSprite(tok === ' ' ? '␣' : tok, PALETTE.phosphor, 0.21);
      glyph.visible = false;
      this.root.add(glyph);
      this.tokenLabels.push(glyph);
    }
    this.tokenMesh.frustumCulled = false;
    this.tokenMesh.renderOrder = 4;
    this.root.add(this.tokenMesh);

    // 4. Vertical plumb lines + floor cross ticks (3 segments = 6 vertices per token)
    const plumbVerts = V * 6;
    this.plumbPosAttr = new THREE.BufferAttribute(new Float32Array(plumbVerts * 3), 3);
    this.plumbColAttr = new THREE.BufferAttribute(new Float32Array(plumbVerts * 3), 3);
    this.plumbPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.plumbColAttr.setUsage(THREE.DynamicDrawUsage);
    const plumbGeom = new THREE.BufferGeometry();
    plumbGeom.setAttribute('position', this.plumbPosAttr);
    plumbGeom.setAttribute('color', this.plumbColAttr);
    plumbGeom.setDrawRange(0, 0);
    this.plumbLines = new THREE.LineSegments(
      plumbGeom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.75,
        depthWrite: false,
      }),
    );
    this.plumbLines.frustumCulled = false;
    this.plumbLines.renderOrder = 2;
    this.root.add(this.plumbLines);

    // 5. Nearest-neighbor constellation edges
    const knnVerts = V * KNN_EDGES_PER_TOKEN * 2;
    this.knnPosAttr = new THREE.BufferAttribute(new Float32Array(knnVerts * 3), 3);
    this.knnColAttr = new THREE.BufferAttribute(new Float32Array(knnVerts * 3), 3);
    this.knnPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.knnColAttr.setUsage(THREE.DynamicDrawUsage);
    const knnGeom = new THREE.BufferGeometry();
    knnGeom.setAttribute('position', this.knnPosAttr);
    knnGeom.setAttribute('color', this.knnColAttr);
    knnGeom.setDrawRange(0, 0);
    this.knnLines = new THREE.LineSegments(
      knnGeom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.knnLines.frustumCulled = false;
    this.knnLines.renderOrder = 3;
    this.root.add(this.knnLines);

    // 6. Target reticles (context slots, selected, hovered)
    const reticleGeom = buildReticleGeometry(0.22);
    for (let n = 0; n < N; n++) {
      const reticle = new THREE.LineSegments(
        reticleGeom.clone(),
        new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
      );
      reticle.visible = false;
      reticle.renderOrder = 6;
      this.root.add(reticle);
      this.contextReticles.push(reticle);
    }
    reticleGeom.dispose();

    const selReticleGeom = buildReticleGeometry(0.28);
    this.selectedReticle = new THREE.LineSegments(
      selReticleGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.amber }),
    );
    this.selectedReticle.visible = false;
    this.selectedReticle.renderOrder = 7;
    this.root.add(this.selectedReticle);

    const hoverReticleGeom = buildReticleGeometry(0.25);
    this.hoverReticle = new THREE.LineSegments(
      hoverReticleGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.phosphor, transparent: true, opacity: 0.75 }),
    );
    this.hoverReticle.visible = false;
    this.hoverReticle.renderOrder = 6;
    this.root.add(this.hoverReticle);

    // 7. Live backprop velocity arrows (-eta * grad C): shaft + 2 arrowhead barbs = 6 verts/token
    const velVerts = V * 6;
    this.velocityPosAttr = new THREE.BufferAttribute(new Float32Array(velVerts * 3), 3);
    this.velocityColAttr = new THREE.BufferAttribute(new Float32Array(velVerts * 3), 3);
    this.velocityPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.velocityColAttr.setUsage(THREE.DynamicDrawUsage);
    const velGeom = new THREE.BufferGeometry();
    velGeom.setAttribute('position', this.velocityPosAttr);
    velGeom.setAttribute('color', this.velocityColAttr);
    velGeom.setDrawRange(0, 0);
    this.velocityLines = new THREE.LineSegments(
      velGeom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.velocityLines.frustumCulled = false;
    this.velocityLines.renderOrder = 6;
    this.root.add(this.velocityLines);

    // 8. Fading dotted 3D ghost trails + hollow wireframe diamond checkpoint markers
    const trailVerts = V * (TRAIL_LEN - 1) * 2;
    this.trailPosAttr = new THREE.BufferAttribute(new Float32Array(trailVerts * 3), 3);
    this.trailColAttr = new THREE.BufferAttribute(new Float32Array(trailVerts * 3), 3);
    this.trailPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.trailColAttr.setUsage(THREE.DynamicDrawUsage);
    const trailGeom = new THREE.BufferGeometry();
    trailGeom.setAttribute('position', this.trailPosAttr);
    trailGeom.setAttribute('color', this.trailColAttr);
    trailGeom.setDrawRange(0, 0);
    this.trailLines = new THREE.LineSegments(
      trailGeom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.trailLines.frustumCulled = false;
    this.trailLines.renderOrder = 3;
    this.root.add(this.trailLines);

    const diamondVerts = V * MAX_DIAMONDS_PER_TOKEN * VERTS_PER_DIAMOND;
    this.ghostDiamondPosAttr = new THREE.BufferAttribute(new Float32Array(diamondVerts * 3), 3);
    this.ghostDiamondColAttr = new THREE.BufferAttribute(new Float32Array(diamondVerts * 3), 3);
    this.ghostDiamondPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.ghostDiamondColAttr.setUsage(THREE.DynamicDrawUsage);
    const diamondGeom = new THREE.BufferGeometry();
    diamondGeom.setAttribute('position', this.ghostDiamondPosAttr);
    diamondGeom.setAttribute('color', this.ghostDiamondColAttr);
    diamondGeom.setDrawRange(0, 0);
    this.ghostDiamonds = new THREE.LineSegments(
      diamondGeom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.ghostDiamonds.frustumCulled = false;
    this.ghostDiamonds.renderOrder = 3;
    this.ghostDiamonds.visible = false;
    this.root.add(this.ghostDiamonds);
  }

  setSpread(spread: number): void {
    const next = Math.max(MIN_SPREAD, Math.min(MAX_SPREAD, Number.isFinite(spread) ? spread : 1));
    if (Math.abs(next - this.spread) < 1e-6) return;
    this.spread = next;
    this.syncStageBoxGeometry();
    if (this.hasData && this.projection) {
      this.syncProjectedWorldPositions(this.projection);
      this.updateVisuals(this.currentMorph, this.currentSpikeEnv);
    }
  }

  apply(embedding: EmbeddingTelemetry, vocab: readonly string[], staged: boolean): void {
    this.hasData = true;
    this.contextIndices = embedding.contextIndices.slice(0, this.desc.contextSize);
    const proj = this.projector.project(
      embedding.table,
      vocab,
      this.desc.embedDim,
      embedding.tableBefore,
    );
    this.projection = proj;
    this.syncProjectedWorldPositions(proj);

    const startMorph = staged && proj.maxVelocitySpeed > 1e-9 ? 0 : 1;
    this.pushTrailSample(proj);

    const [v1, v2, v3] = proj.varianceRatio;
    this.varianceSprite.setText(
      `PC1 ${(v1 * 100).toFixed(0)}% · PC2 ${(v2 * 100).toFixed(0)}% · PC3 ${(v3 * 100).toFixed(0)}%`,
      PALETTE.cyan,
    );

    this.updateVisuals(startMorph, 0);
  }

  private syncProjectedWorldPositions(proj: ManifoldProjection): void {
    const V = proj.vocabSize;
    for (let r = 0; r < V; r++) {
      this.normToWorldInto(
        proj.beforePositions[r * 3],
        proj.beforePositions[r * 3 + 1],
        proj.beforePositions[r * 3 + 2],
        this.beforeWorld,
        r * 3,
      );
      this.normToWorldInto(
        proj.positions[r * 3],
        proj.positions[r * 3 + 1],
        proj.positions[r * 3 + 2],
        this.afterWorld,
        r * 3,
      );
    }
  }

  updateVisuals(morph = 1, spikeEnv = 0): void {
    this.currentMorph = morph;
    this.currentSpikeEnv = spikeEnv;
    const proj = this.projection;
    if (!this.hasData || !proj) return;

    const V = proj.vocabSize;
    const activeSet = new Set(this.contextIndices);

    // 1. Interpolate token world coordinates & update InstancedMesh + labels + plumb lines
    const plumbPos = this.plumbPosAttr.array as Float32Array;
    const plumbCol = this.plumbColAttr.array as Float32Array;
    let plumbVert = 0;

    for (let r = 0; r < V; r++) {
      const i3 = r * 3;
      const wx = THREE.MathUtils.lerp(this.beforeWorld[i3], this.afterWorld[i3], morph);
      const wy = THREE.MathUtils.lerp(this.beforeWorld[i3 + 1], this.afterWorld[i3 + 1], morph);
      const wz = THREE.MathUtils.lerp(this.beforeWorld[i3 + 2], this.afterWorld[i3 + 2], morph);
      this.currentWorld[i3] = wx;
      this.currentWorld[i3 + 1] = wy;
      this.currentWorld[i3 + 2] = wz;

      const isActive = activeSet.has(r);
      const isSelected = r === this.selectedRow;
      const isHovered = r === this.hoveredRow;
      const clusterColor = CLUSTER_COLORS[proj.clusterOfToken[r] ?? 'delim'];

      const scale = isSelected ? 1.45 : isActive ? 1.28 : isHovered ? 1.2 : 0.85;
      this.tmpScale.setScalar(scale);
      this.tmpPos.set(wx, wy, wz);
      this.tmpQuat.identity();
      this.tmpMat.compose(this.tmpPos, this.tmpQuat, this.tmpScale);
      this.tokenMesh.setMatrixAt(r, this.tmpMat);

      const brightness = isSelected ? 1.0 : isActive ? 0.95 : isHovered ? 0.85 : 0.58;
      this.tmpColor.copy(clusterColor).multiplyScalar(brightness);
      if (isSelected) this.tmpColor.lerp(PALETTE.amber, 0.4);
      this.tokenMesh.setColorAt(r, this.tmpColor);

      const lbl = this.tokenLabels[r];
      if (lbl) {
        lbl.visible = true;
        lbl.position.set(wx, wy + 0.21, wz);
      }

      // Vertical plumb stem + floor cross tick
      const pIntensity = isSelected || isActive ? 0.65 : 0.24;
      const pCol = isSelected ? PALETTE.amber : isActive ? PALETTE.cyan : PALETTE.frame;
      plumbVert = writeLineSeg(
        plumbPos,
        plumbCol,
        plumbVert,
        wx,
        wy,
        wz,
        wx,
        FLOOR_Y,
        wz,
        pCol,
        pIntensity,
        pIntensity * 0.45,
      );
      const tick = 0.06;
      plumbVert = writeLineSeg(
        plumbPos,
        plumbCol,
        plumbVert,
        wx - tick,
        FLOOR_Y + 0.005,
        wz - tick,
        wx + tick,
        FLOOR_Y + 0.005,
        wz + tick,
        pCol,
        pIntensity * 0.7,
      );
      plumbVert = writeLineSeg(
        plumbPos,
        plumbCol,
        plumbVert,
        wx - tick,
        FLOOR_Y + 0.005,
        wz + tick,
        wx + tick,
        FLOOR_Y + 0.005,
        wz - tick,
        pCol,
        pIntensity * 0.7,
      );
    }
    this.tokenMesh.instanceMatrix.needsUpdate = true;
    if (this.tokenMesh.instanceColor) this.tokenMesh.instanceColor.needsUpdate = true;
    this.plumbLines.geometry.setDrawRange(0, plumbVert);
    this.plumbPosAttr.needsUpdate = true;
    this.plumbColAttr.needsUpdate = true;

    // 2. Semantic cluster wireframe ellipsoids (subtle dashed vector cages)
    const selectedCluster =
      this.selectedRow !== null && this.selectedRow >= 0 && this.selectedRow < V
        ? proj.clusterOfToken[this.selectedRow] ?? null
        : null;
    for (const kind of CLUSTER_KINDS) {
      const entry = this.clusterEllipsoids.get(kind);
      if (!entry) continue;
      const cluster = proj.clusters.find((c) => c.kind === kind);
      if (!cluster) {
        entry.lines.visible = false;
        entry.label.visible = false;
        continue;
      }
      entry.lines.visible = true;
      entry.label.visible = true;
      entry.material.opacity =
        selectedCluster === null ? 0.22 : selectedCluster === kind ? 0.34 : 0.11;

      const arr = entry.posAttr.array as Float32Array;
      writeEllipsoidWireframe(
        arr,
        cluster.center,
        cluster.axes,
        cluster.radii,
        this.centerX,
        this.centerY,
        this.centerZ,
        this.innerX,
        this.innerY,
        this.innerZ,
      );
      entry.lines.geometry.setDrawRange(0, ELLIPSOID_VERTICES);
      entry.posAttr.needsUpdate = true;

      const topWorldY =
        this.centerY + (cluster.center[1] + Math.max(...cluster.radii) * 0.85) * this.innerY + 0.14;
      entry.label.position.set(
        this.centerX + cluster.center[0] * this.innerX,
        Math.min(this.centerY + this.halfY - 0.12, topWorldY),
        this.centerZ + cluster.center[2] * this.innerZ,
      );
    }

    // 3. Nearest-neighbor constellation edges
    const knnPos = this.knnPosAttr.array as Float32Array;
    const knnCol = this.knnColAttr.array as Float32Array;
    let knnVert = 0;
    if (this.linksVisible) {
      for (let r = 0; r < V; r++) {
        const nbrs = proj.neighbors[r] ?? [];
        const ax = this.currentWorld[r * 3];
        const ay = this.currentWorld[r * 3 + 1];
        const az = this.currentWorld[r * 3 + 2];
        const edgeLimit = Math.min(KNN_EDGES_PER_TOKEN, nbrs.length);
        for (let k = 0; k < edgeLimit; k++) {
          const nb = nbrs[k].index;
          const highlight =
            r === this.selectedRow || nb === this.selectedRow || activeSet.has(r) || activeSet.has(nb);
          const col = highlight ? PALETTE.cyan : PALETTE.phosphor;
          const intensity = highlight ? 0.55 : 0.16;
          knnVert = writeLineSeg(
            knnPos,
            knnCol,
            knnVert,
            ax,
            ay,
            az,
            this.currentWorld[nb * 3],
            this.currentWorld[nb * 3 + 1],
            this.currentWorld[nb * 3 + 2],
            col,
            intensity,
          );
        }
      }
    }
    this.knnLines.geometry.setDrawRange(0, knnVert);
    this.knnPosAttr.needsUpdate = true;
    this.knnColAttr.needsUpdate = true;
    this.knnLines.visible = this.linksVisible && knnVert > 0;

    // 4. Reticles
    for (let n = 0; n < this.contextReticles.length; n++) {
      const tok = this.contextIndices[n];
      const ret = this.contextReticles[n];
      if (tok === undefined || tok < 0 || tok >= V) {
        ret.visible = false;
        continue;
      }
      ret.position.set(
        this.currentWorld[tok * 3],
        this.currentWorld[tok * 3 + 1],
        this.currentWorld[tok * 3 + 2],
      );
      ret.visible = true;
    }
    this.syncSelectionReticles();

    // 5. Live backprop velocity arrows (-eta * grad C)
    const velPos = this.velocityPosAttr.array as Float32Array;
    const velCol = this.velocityColAttr.array as Float32Array;
    let velVert = 0;
    const maxV3 = Math.max(proj.maxVelocity3D, 1e-6);

    if (proj.maxVelocitySpeed > 1e-9) {
      for (let r = 0; r < V; r++) {
        if (proj.velocitySpeeds[r] <= 1e-9) continue;
        const i3 = r * 3;
        const dwx = this.afterWorld[i3] - this.beforeWorld[i3];
        const dwy = this.afterWorld[i3 + 1] - this.beforeWorld[i3 + 1];
        const dwz = this.afterWorld[i3 + 2] - this.beforeWorld[i3 + 2];
        const worldDeltaLen = Math.hypot(dwx, dwy, dwz);
        if (worldDeltaLen <= 1e-6) continue;

        const v3 = Math.hypot(
          proj.velocities3D[i3],
          proj.velocities3D[i3 + 1],
          proj.velocities3D[i3 + 2],
        );
        const rel = Math.min(1, v3 / maxV3);
        const arrowLen = (0.28 + 1.32 * rel) * (1 + 0.25 * spikeEnv);

        this.tmpDir.set(dwx / worldDeltaLen, dwy / worldDeltaLen, dwz / worldDeltaLen);
        const ox = this.currentWorld[i3];
        const oy = this.currentWorld[i3 + 1];
        const oz = this.currentWorld[i3 + 2];
        const tx = ox + this.tmpDir.x * arrowLen;
        const ty = oy + this.tmpDir.y * arrowLen;
        const tz = oz + this.tmpDir.z * arrowLen;

        const isCtxOrSel = activeSet.has(r) || r === this.selectedRow;
        const arrowColor = isCtxOrSel ? PALETTE.amber : PALETTE.magenta;
        const intensity = (isCtxOrSel ? 0.95 : 0.45 + 0.4 * rel) * (0.85 + 0.15 * spikeEnv);

        velVert = writeLineSeg(velPos, velCol, velVert, ox, oy, oz, tx, ty, tz, arrowColor, intensity);

        this.tmpRef.set(0, Math.abs(this.tmpDir.y) < 0.9 ? 1 : 0, Math.abs(this.tmpDir.y) < 0.9 ? 0 : 1);
        if (Math.abs(this.tmpDir.y) >= 0.9) this.tmpRef.set(1, 0, 0);
        this.tmpPerpA.crossVectors(this.tmpDir, this.tmpRef).normalize();
        this.tmpPerpB.copy(this.tmpDir).multiplyScalar(-0.14);
        const barbW = 0.075;

        velVert = writeLineSeg(
          velPos,
          velCol,
          velVert,
          tx,
          ty,
          tz,
          tx + this.tmpPerpB.x + this.tmpPerpA.x * barbW,
          ty + this.tmpPerpB.y + this.tmpPerpA.y * barbW,
          tz + this.tmpPerpB.z + this.tmpPerpA.z * barbW,
          arrowColor,
          intensity,
        );
        velVert = writeLineSeg(
          velPos,
          velCol,
          velVert,
          tx,
          ty,
          tz,
          tx + this.tmpPerpB.x - this.tmpPerpA.x * barbW,
          ty + this.tmpPerpB.y - this.tmpPerpA.y * barbW,
          tz + this.tmpPerpB.z - this.tmpPerpA.z * barbW,
          arrowColor,
          intensity,
        );
      }
    }
    this.velocityLines.geometry.setDrawRange(0, velVert);
    this.velocityPosAttr.needsUpdate = true;
    this.velocityColAttr.needsUpdate = true;
    this.velocityLines.visible = velVert > 0;

    // 6. Subtle dotted 3D ghost trails + hollow wireframe diamond checkpoint markers
    const trailPos = this.trailPosAttr.array as Float32Array;
    const trailCol = this.trailColAttr.array as Float32Array;
    const diamondPos = this.ghostDiamondPosAttr.array as Float32Array;
    const diamondCol = this.ghostDiamondColAttr.array as Float32Array;
    let trailVert = 0;
    let diamondVert = 0;

    if (this.trailLen >= 2) {
      const featuredTokens = new Set<number>(this.contextIndices);
      if (this.selectedRow !== null && this.selectedRow >= 0 && this.selectedRow < V) {
        featuredTokens.add(this.selectedRow);
      }
      const speedRank = Array.from({ length: V }, (_, i) => i)
        .filter((i) => proj.velocitySpeeds[i] > 1e-9)
        .sort((a, b) => proj.velocitySpeeds[b] - proj.velocitySpeeds[a]);
      for (let i = 0; i < Math.min(4, speedRank.length); i++) featuredTokens.add(speedRank[i]);

      for (let r = 0; r < V; r++) {
        const isSelected = r === this.selectedRow;
        const isActive = activeSet.has(r);
        const isFeatured = featuredTokens.has(r);
        const baseColor = isSelected
          ? PALETTE.amber
          : isActive || isFeatured
            ? PALETTE.cyan
            : PALETTE.frame;
        const maxAlpha = isSelected ? 0.58 : isActive ? 0.48 : isFeatured ? 0.34 : 0.18;
        const minAlpha = isSelected || isActive ? 0.06 : 0.03;

        let totalDistSq = 0;
        let oldestX = 0;
        let oldestY = 0;
        let oldestZ = 0;
        let diamondsPlaced = 0;

        for (let s = 0; s < this.trailLen - 1; s++) {
          const slot0 = (this.trailHead - this.trailLen + s + TRAIL_LEN) % TRAIL_LEN;
          const slot1 = (slot0 + 1) % TRAIL_LEN;
          const off0 = (r * TRAIL_LEN + slot0) * 3;
          const off1 = (r * TRAIL_LEN + slot1) * 3;

          const x0 = this.centerX + this.trailHistory[off0] * this.innerX;
          const y0 = this.centerY + this.trailHistory[off0 + 1] * this.innerY;
          const z0 = this.centerZ + this.trailHistory[off0 + 2] * this.innerZ;
          const x1 = this.centerX + this.trailHistory[off1] * this.innerX;
          const y1 = this.centerY + this.trailHistory[off1 + 1] * this.innerY;
          const z1 = this.centerZ + this.trailHistory[off1 + 2] * this.innerZ;

          if (s === 0) {
            oldestX = x0;
            oldestY = y0;
            oldestZ = z0;
          }

          const dx = x1 - x0;
          const dy = y1 - y0;
          const dz = z1 - z0;
          const segDistSq = dx * dx + dy * dy + dz * dz;
          totalDistSq += segDistSq;
          if (segDistSq < 1e-7) continue;

          // Centered vector dash (0.20..0.80) produces a crisp dotted/segmented CAD trail
          const u0 = 0.2;
          const u1 = 0.8;
          const t0 = s / (this.trailLen - 1);
          const t1 = (s + 1) / (this.trailLen - 1);
          const f0 = minAlpha + (maxAlpha - minAlpha) * t0 * t0;
          const f1 = minAlpha + (maxAlpha - minAlpha) * t1 * t1;

          trailVert = writeLineSeg(
            trailPos,
            trailCol,
            trailVert,
            x0 + dx * u0,
            y0 + dy * u0,
            z0 + dz * u0,
            x0 + dx * u1,
            y0 + dy * u1,
            z0 + dz * u1,
            baseColor,
            f0,
            f1,
          );

          // Hollow wireframe diamond checkpoint echoes along featured trails
          const stepsFromHead = this.trailLen - 1 - s;
          if (
            isFeatured &&
            diamondsPlaced < MAX_DIAMONDS_PER_TOKEN &&
            stepsFromHead >= 2 &&
            stepsFromHead % DIAMOND_STRIDE === 0
          ) {
            const ageFactor = 0.35 + 0.65 * t0;
            const radius = 0.036 + 0.026 * t0;
            diamondVert = writeGhostDiamond(
              diamondPos,
              diamondCol,
              diamondVert,
              x0,
              y0,
              z0,
              radius,
              baseColor,
              maxAlpha * ageFactor,
            );
            diamondsPlaced++;
          }
        }

        // Subtle origin diamond for non-featured tokens that have visibly drifted
        if (!isFeatured && totalDistSq > 0.004 && diamondsPlaced < MAX_DIAMONDS_PER_TOKEN) {
          diamondVert = writeGhostDiamond(
            diamondPos,
            diamondCol,
            diamondVert,
            oldestX,
            oldestY,
            oldestZ,
            0.036,
            PALETTE.frame,
            0.22,
          );
        }
      }
    }
    this.trailLines.geometry.setDrawRange(0, trailVert);
    this.trailPosAttr.needsUpdate = true;
    this.trailColAttr.needsUpdate = true;
    this.trailLines.visible = trailVert > 0;

    this.ghostDiamonds.geometry.setDrawRange(0, diamondVert);
    this.ghostDiamondPosAttr.needsUpdate = true;
    this.ghostDiamondColAttr.needsUpdate = true;
    this.ghostDiamonds.visible = diamondVert > 0;
  }

  getTokenWorldPosition(row: number, out: THREE.Vector3): THREE.Vector3 {
    const V = this.desc.vocabSize;
    if (!this.hasData || row < 0 || row >= V) {
      return out.set(this.centerX, this.centerY, this.centerZ);
    }
    const i3 = row * 3;
    return out.set(this.currentWorld[i3], this.currentWorld[i3 + 1], this.currentWorld[i3 + 2]);
  }

  pickTokenWithDistance(ray: THREE.Ray): { row: number; distance: number } | null {
    const V = this.projection?.vocabSize ?? this.desc.vocabSize;
    if (!this.hasData || V <= 0) return null;

    let bestRow = -1;
    let bestDist = Infinity;
    const half = 0.24;

    for (let r = 0; r < V; r++) {
      const i3 = r * 3;
      const x = this.currentWorld[i3];
      const y = this.currentWorld[i3 + 1];
      const z = this.currentWorld[i3 + 2];
      this.pickBox.min.set(x - half, y - half, z - half);
      this.pickBox.max.set(x + half, y + half, z + half);
      if (ray.intersectBox(this.pickBox, this.pickHit)) {
        const dist = ray.origin.distanceTo(this.pickHit);
        if (dist < bestDist) {
          bestDist = dist;
          bestRow = r;
        }
      }
    }
    return bestRow >= 0 ? { row: bestRow, distance: bestDist } : null;
  }

  setSelectedRow(row: number | null): void {
    const valid = row !== null && Number.isInteger(row) && row >= 0 && row < this.desc.vocabSize;
    this.selectedRow = valid ? row : null;
    if (this.hasData) this.updateVisuals(this.currentMorph, this.currentSpikeEnv);
  }

  setHoveredRow(row: number | null): void {
    const valid = row !== null && Number.isInteger(row) && row >= 0 && row < this.desc.vocabSize;
    const next = valid ? row : null;
    if (next === this.hoveredRow) return;
    this.hoveredRow = next;
    this.syncSelectionReticles();
  }

  setLinksVisible(visible: boolean): void {
    this.linksVisible = visible;
    if (this.hasData) this.updateVisuals(this.currentMorph, this.currentSpikeEnv);
  }

  clearTransient(): void {
    this.trailLen = 0;
    this.trailHead = 0;
    this.projector.reset();
    this.trailLines.geometry.setDrawRange(0, 0);
    this.trailLines.visible = false;
    this.ghostDiamonds.geometry.setDrawRange(0, 0);
    this.ghostDiamonds.visible = false;
    this.velocityLines.geometry.setDrawRange(0, 0);
    if (this.hasData) {
      this.beforeWorld.set(this.afterWorld);
      this.currentWorld.set(this.afterWorld);
      this.updateVisuals(1, 0);
    }
  }

  private pushTrailSample(proj: ManifoldProjection): void {
    const V = proj.vocabSize;
    for (let r = 0; r < V; r++) {
      const dst = (r * TRAIL_LEN + this.trailHead) * 3;
      const src = r * 3;
      this.trailHistory[dst] = proj.positions[src];
      this.trailHistory[dst + 1] = proj.positions[src + 1];
      this.trailHistory[dst + 2] = proj.positions[src + 2];
    }
    this.trailHead = (this.trailHead + 1) % TRAIL_LEN;
    if (this.trailLen < TRAIL_LEN) this.trailLen++;
  }

  private syncSelectionReticles(): void {
    const V = this.projection?.vocabSize ?? this.desc.vocabSize;
    if (this.selectedRow !== null && this.selectedRow >= 0 && this.selectedRow < V && this.hasData) {
      const i3 = this.selectedRow * 3;
      this.selectedReticle.position.set(
        this.currentWorld[i3],
        this.currentWorld[i3 + 1],
        this.currentWorld[i3 + 2],
      );
      this.selectedReticle.visible = true;
    } else {
      this.selectedReticle.visible = false;
    }

    if (
      this.hoveredRow !== null &&
      this.hoveredRow !== this.selectedRow &&
      this.hoveredRow >= 0 &&
      this.hoveredRow < V &&
      this.hasData
    ) {
      const i3 = this.hoveredRow * 3;
      this.hoverReticle.position.set(
        this.currentWorld[i3],
        this.currentWorld[i3 + 1],
        this.currentWorld[i3 + 2],
      );
      this.hoverReticle.visible = true;
    } else {
      this.hoverReticle.visible = false;
    }
  }

  private normToWorldInto(
    nx: number,
    ny: number,
    nz: number,
    out: Float32Array,
    offset: number,
  ): void {
    out[offset] = this.centerX + nx * this.innerX;
    out[offset + 1] = this.centerY + ny * this.innerY;
    out[offset + 2] = this.centerZ + nz * this.innerZ;
  }

  private syncStageBoxGeometry(): void {
    this.halfX = BASE_HALF_X * this.spread;
    this.halfY = BASE_HALF_Y * this.spread;
    this.halfZ = BASE_HALF_Z * this.spread;
    this.innerX = this.halfX - MARGIN_X;
    this.innerY = this.halfY - MARGIN_Y;
    this.innerZ = this.halfZ - MARGIN_Z;
    // Anchor right edge near EMBED 3x6 and floor on FLOOR_Y so expanding grows outward cleanly
    this.centerX = BASE_CENTER_X - (this.halfX - BASE_HALF_X);
    this.centerY = FLOOR_Y + this.halfY + FLOOR_CLEARANCE;
    this.centerZ = BASE_CENTER_Z;

    const x0 = this.centerX - this.halfX;
    const x1 = this.centerX + this.halfX;
    const y0 = FLOOR_Y;
    const y1 = this.centerY + this.halfY;
    const z0 = this.centerZ - this.halfZ;
    const z1 = this.centerZ + this.halfZ;

    // Floor grid (10 x 8)
    const gridArr = this.stageGridPosAttr.array as Float32Array;
    let g = 0;
    for (let i = 1; i < STAGE_GRID_X_DIVS; i++) {
      const x = x0 + ((x1 - x0) * i) / STAGE_GRID_X_DIVS;
      gridArr[g++] = x;
      gridArr[g++] = y0;
      gridArr[g++] = z0;
      gridArr[g++] = x;
      gridArr[g++] = y0;
      gridArr[g++] = z1;
    }
    for (let i = 1; i < STAGE_GRID_Z_DIVS; i++) {
      const z = z0 + ((z1 - z0) * i) / STAGE_GRID_Z_DIVS;
      gridArr[g++] = x0;
      gridArr[g++] = y0;
      gridArr[g++] = z;
      gridArr[g++] = x1;
      gridArr[g++] = y0;
      gridArr[g++] = z;
    }
    this.stageGridPosAttr.needsUpdate = true;

    // Perimeter floor + vertical corner rails + top back frame
    const frameArr = this.stageFramePosAttr.array as Float32Array;
    const framePts = [
      // Floor rectangle
      x0, y0, z0, x1, y0, z0,
      x1, y0, z0, x1, y0, z1,
      x1, y0, z1, x0, y0, z1,
      x0, y0, z1, x0, y0, z0,
      // Vertical posts
      x0, y0, z0, x0, y1, z0,
      x1, y0, z0, x1, y1, z0,
      x0, y0, z1, x0, y1, z1,
      // Top back & left rails
      x0, y1, z0, x1, y1, z0,
      x0, y1, z0, x0, y1, z1,
    ];
    frameArr.set(framePts);
    this.stageFramePosAttr.needsUpdate = true;

    this.titleSprite.position.set(this.centerX, y1 + 0.42, z0);
    this.varianceSprite.sprite.position.set(this.centerX, y1 + 0.14, z0);
    this.pc1Label.position.set(this.centerX, y0 + 0.08, z1 + 0.34);
    this.pc2Label.position.set(x0 - 0.34, y0 + 0.08, this.centerZ);
    this.pc3Label.position.set(x0 - 0.26, this.centerY, z0);
  }
}

function buildReticleGeometry(radius: number): THREE.BufferGeometry {
  const pts: number[] = [];
  for (let i = 0; i < RETICLE_SEGMENTS; i++) {
    const a0 = (i / RETICLE_SEGMENTS) * Math.PI * 2;
    const a1 = ((i + 1) / RETICLE_SEGMENTS) * Math.PI * 2;
    const c0 = Math.cos(a0) * radius;
    const s0 = Math.sin(a0) * radius;
    const c1 = Math.cos(a1) * radius;
    const s1 = Math.sin(a1) * radius;
    pts.push(c0, s0, 0, c1, s1, 0);
    pts.push(c0, 0, s0, c1, 0, s1);
  }
  const tick = radius * 1.32;
  const inner = radius * 0.65;
  pts.push(-tick, 0, 0, -inner, 0, 0, inner, 0, 0, tick, 0, 0);
  pts.push(0, -tick, 0, 0, -inner, 0, 0, inner, 0, 0, tick, 0);

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
  return geom;
}

function writeEllipsoidWireframe(
  arr: Float32Array,
  center: readonly [number, number, number],
  axes: readonly [
    readonly [number, number, number],
    readonly [number, number, number],
    readonly [number, number, number],
  ],
  radii: readonly [number, number, number],
  centerX: number,
  centerY: number,
  centerZ: number,
  innerX: number,
  innerY: number,
  innerZ: number,
): void {
  let cursor = 0;

  const pushPoint = (lx: number, ly: number, lz: number) => {
    const nx =
      center[0] + lx * radii[0] * axes[0][0] + ly * radii[1] * axes[1][0] + lz * radii[2] * axes[2][0];
    const ny =
      center[1] + lx * radii[0] * axes[0][1] + ly * radii[1] * axes[1][1] + lz * radii[2] * axes[2][1];
    const nz =
      center[2] + lx * radii[0] * axes[0][2] + ly * radii[1] * axes[1][2] + lz * radii[2] * axes[2][2];
    arr[cursor++] = centerX + nx * innerX;
    arr[cursor++] = centerY + ny * innerY;
    arr[cursor++] = centerZ + nz * innerZ;
  };

  // Emit dashed arcs (every even segment) so cluster cages stay airy and legible
  const lat = Math.sqrt(0.75);
  for (let i = 0; i < ELLIPSOID_SEGMENTS; i += 2) {
    const a0 = (i / ELLIPSOID_SEGMENTS) * Math.PI * 2;
    const a1 = ((i + 1.15) / ELLIPSOID_SEGMENTS) * Math.PI * 2;
    const c0 = Math.cos(a0);
    const s0 = Math.sin(a0);
    const c1 = Math.cos(a1);
    const s1 = Math.sin(a1);

    // 1. Principal XY ring
    pushPoint(c0, s0, 0);
    pushPoint(c1, s1, 0);
    // 2. Principal XZ ring
    pushPoint(c0, 0, s0);
    pushPoint(c1, 0, s1);
    // 3. Principal YZ ring
    pushPoint(0, c0, s0);
    pushPoint(0, c1, s1);
    // 4 & 5. Intermediate latitude rings (z = +/- 0.5)
    pushPoint(c0 * lat, s0 * lat, 0.5);
    pushPoint(c1 * lat, s1 * lat, 0.5);
    pushPoint(c0 * lat, s0 * lat, -0.5);
    pushPoint(c1 * lat, s1 * lat, -0.5);
  }
}

/** Draw a hollow 3D wireframe diamond (two orthogonal diamond loops = 8 segments / 16 verts). */
function writeGhostDiamond(
  pos: Float32Array,
  col: Float32Array,
  vertCursor: number,
  cx: number,
  cy: number,
  cz: number,
  r: number,
  color: THREE.Color,
  intensity: number,
): number {
  let v = vertCursor;
  // XY diamond loop
  v = writeLineSeg(pos, col, v, cx, cy + r, cz, cx + r, cy, cz, color, intensity);
  v = writeLineSeg(pos, col, v, cx + r, cy, cz, cx, cy - r, cz, color, intensity);
  v = writeLineSeg(pos, col, v, cx, cy - r, cz, cx - r, cy, cz, color, intensity);
  v = writeLineSeg(pos, col, v, cx - r, cy, cz, cx, cy + r, cz, color, intensity);
  // YZ diamond loop
  v = writeLineSeg(pos, col, v, cx, cy + r, cz, cx, cy, cz + r, color, intensity);
  v = writeLineSeg(pos, col, v, cx, cy, cz + r, cx, cy - r, cz, color, intensity);
  v = writeLineSeg(pos, col, v, cx, cy - r, cz, cx, cy, cz - r, color, intensity);
  v = writeLineSeg(pos, col, v, cx, cy, cz - r, cx, cy + r, cz, color, intensity);
  return v;
}

function writeLineSeg(
  pos: Float32Array,
  col: Float32Array,
  vertCursor: number,
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
  color: THREE.Color,
  i0: number,
  i1 = i0,
): number {
  const o = vertCursor * 3;
  pos[o] = x0;
  pos[o + 1] = y0;
  pos[o + 2] = z0;
  pos[o + 3] = x1;
  pos[o + 4] = y1;
  pos[o + 5] = z1;

  col[o] = color.r * i0;
  col[o + 1] = color.g * i0;
  col[o + 2] = color.b * i0;
  col[o + 3] = color.r * i1;
  col[o + 4] = color.g * i1;
  col[o + 5] = color.b * i1;
  return vertCursor + 2;
}
