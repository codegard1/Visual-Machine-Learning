import * as THREE from 'three';
import type { DecisionGridDescriptor } from '../../telemetry/types';
import { disposeObject } from '../../scene/dispose';
import { PALETTE } from '../../scene/palette';
import {
  createDynamicTextSprite,
  createTextSprite,
  type DynamicTextSprite,
} from '../../scene/textSprite';
import type { PipelineBounds, ViewOptions, VisualizationScene } from '../../scene/types';
import {
  featureToFloorXZ,
  FLOOR_WORLD_SCALE,
  floorXZToFeature,
  type SpaceFoldPayload,
} from './perceptronFoldEngine';

const POINT_RADIUS = 0.135;
const FOOTPRINT_HALF = 0.1;
const HANDLE_Y = 0.075;
const PLANE_HALF_SIZE = 3.95;
const PLANE_GRID_DIVS = 8;
const Z_AXIS = new THREE.Vector3(0, 0, 1);

export type LinearWeightsDragCallback = (w1: number, w2: number, bias: number) => void;

export interface SpaceFoldViewOptions {
  readonly onLinearWeightsDrag?: LinearWeightsDragCallback;
}

/**
 * 3D CAD blueprint visualization for Chapter 01 (Perceptron -> XOR Wall -> Space-Folding MLP):
 * - Tactile ray-draggable 2D floor handles (`weight-tip` diamond & `bias-anchor` crosshair)
 * - Diegetic equation & classification verdict banners on the CAD floor
 * - Continuous 60 FPS `foldMorph` (`0 = flat 2D input space` <-> `1 = 3D hidden representation`)
 *   with zero GPU allocations inside `update(dt)`
 * - Marching-squares 2D pre-image decision contour + hidden-unit origami hinge lines on the floor
 * - Exact 3D output decision hyperplane slicing through the folded sheet
 */
export class SpaceFoldView implements VisualizationScene<SpaceFoldPayload> {
  readonly kind = 'point-cloud' as const;
  readonly root = new THREE.Group();

  private readonly chromeGroup = new THREE.Group();
  private readonly floorGroup = new THREE.Group();
  private readonly sheetGroup = new THREE.Group();
  private readonly pointsGroup = new THREE.Group();
  private readonly handlesGroup = new THREE.Group();
  private readonly markersGroup = new THREE.Group();
  private readonly plane3DGroup = new THREE.Group();

  private readonly equationBanner: DynamicTextSprite;
  private readonly verdictBanner: DynamicTextSprite;
  private readonly onLinearWeightsDrag: LinearWeightsDragCallback | null;

  // Fold morph state (0 = 2D floor, 1 = 3D hidden space)
  private targetFoldMorph = 0;
  private currFoldMorph = 0;
  private showHinges = true;

  // Pre-allocated / count-matched morphing sheet buffers
  private sheetResolution = 0;
  private sheetFillMesh: THREE.Mesh | null = null;
  private sheetFillPosAttr: THREE.BufferAttribute | null = null;
  private sheetFillColAttr: THREE.BufferAttribute | null = null;
  private sheetWireLines: THREE.LineSegments | null = null;
  private sheetWirePosAttr: THREE.BufferAttribute | null = null;
  private sheetWireColAttr: THREE.BufferAttribute | null = null;
  private sheetWirePairs: Int32Array | null = null;
  private currGrid2D: Float32Array | null = null;
  private targetGrid2D: Float32Array | null = null;
  private currGrid3D: Float32Array | null = null;
  private targetGrid3D: Float32Array | null = null;

  // Data points, floor footprints, drop-lines, brackets & labels
  private pointCount = 0;
  private pointsMesh: THREE.InstancedMesh | null = null;
  private footprintsMesh: THREE.InstancedMesh | null = null;
  private dropLines: THREE.LineSegments | null = null;
  private dropPosAttr: THREE.BufferAttribute | null = null;
  private currPos2D: Float32Array | null = null;
  private targetPos2D: Float32Array | null = null;
  private currPos3D: Float32Array | null = null;
  private targetPos3D: Float32Array | null = null;
  private readonly highlightBrackets: THREE.LineSegments[] = [];
  private readonly highlightIndices: number[] = [];
  private readonly pointLabelSprites: { readonly sprite: THREE.Sprite; readonly index: number }[] = [];

  // 3D decision plane smooth state
  private planeMeshMat: THREE.MeshBasicMaterial | null = null;
  private planeWireMat: THREE.LineBasicMaterial | null = null;
  private planeBorderMat: THREE.LineBasicMaterial | null = null;
  private planeActive = false;
  private readonly currPlanePos = new THREE.Vector3(0, 2.15, 0);
  private readonly targetPlanePos = new THREE.Vector3(0, 2.15, 0);
  private readonly currPlaneQuat = new THREE.Quaternion();
  private readonly targetPlaneQuat = new THREE.Quaternion();
  private hasPrevPlane = false;

  // Interactive linear handle state
  private linearInteractive = false;
  private linW1 = -0.75;
  private linW2 = -0.55;
  private anchorXZ: readonly [number, number] = [0, 0];
  private tipXZ: readonly [number, number] = [1, 0];
  private hoveredHandle: string | null = null;
  private activeHandle: string | null = null;
  private anchorHandleGroup: THREE.Group | null = null;
  private tipHandleGroup: THREE.Group | null = null;
  private xorDiag0Mat: THREE.LineDashedMaterial | null = null;
  private xorDiag1Mat: THREE.LineDashedMaterial | null = null;
  private emphasisKey: string | null = null;

  private readonly tmpMatrix = new THREE.Matrix4();
  private readonly tmpColor = new THREE.Color();
  private elapsed = 0;

  constructor(options: SpaceFoldViewOptions = {}) {
    this.onLinearWeightsDrag = options.onLinearWeightsDrag ?? null;
    this.root.name = 'space-fold-view';
    this.chromeGroup.name = 'space-fold-chrome';
    this.floorGroup.name = 'space-fold-floor';
    this.sheetGroup.name = 'space-fold-sheet';
    this.pointsGroup.name = 'space-fold-points';
    this.handlesGroup.name = 'space-fold-handles';
    this.markersGroup.name = 'space-fold-markers';
    this.plane3DGroup.name = 'space-fold-plane3d';

    this.equationBanner = createDynamicTextSprite({
      widthPx: 960,
      heightPx: 68,
      worldHeight: 0.34,
      fontPx: 34,
    });
    this.equationBanner.sprite.position.set(0, 0.14, -4.32);

    this.verdictBanner = createDynamicTextSprite({
      widthPx: 960,
      heightPx: 68,
      worldHeight: 0.34,
      fontPx: 34,
    });
    this.verdictBanner.sprite.position.set(0, 0.14, 4.35);

    this.buildStaticDraftingChrome();
    this.buildReusable3DPlane();

    this.root.add(
      this.chromeGroup,
      this.floorGroup,
      this.sheetGroup,
      this.pointsGroup,
      this.handlesGroup,
      this.markersGroup,
      this.plane3DGroup,
    );
  }

  /** Sets the continuous 2D<->3D fold factor (`0 = flat input floor`, `1 = 3D hidden space`). */
  setFoldMorph(value: number, immediate = false): void {
    const clamped = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
    this.targetFoldMorph = clamped;
    if (immediate) {
      this.currFoldMorph = clamped;
      this.syncMorphedGeometry();
    }
  }

  getFoldMorph(): number {
    return this.targetFoldMorph;
  }

  setShowHinges(visible: boolean): void {
    this.showHinges = visible;
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') {
      const vis = Boolean(value);
      this.floorGroup.visible = vis;
      this.sheetGroup.visible = vis;
      this.plane3DGroup.visible = vis && this.planeActive;
    } else if (key === 'pulses') {
      const vis = Boolean(value);
      this.markersGroup.visible = vis;
      this.handlesGroup.visible = vis;
    }
  }

  getBounds(): PipelineBounds {
    return { minX: -5.2, maxX: 5.2, minZ: -5.2, maxZ: 5.2, maxY: 5.4 };
  }

  getFootprint() {
    return { widthX: 10.4, depthZ: 10.4, heightY: 5.4 };
  }

  pickHandle(ray: THREE.Ray): string | null {
    if (!this.linearInteractive || this.currFoldMorph > 0.15) return null;
    const hit = intersectHorizontalPlane(ray, HANDLE_Y);
    if (!hit) return null;
    const [hx, hz] = hit;
    const dTip = Math.hypot(hx - this.tipXZ[0], hz - this.tipXZ[1]);
    const dAnchor = Math.hypot(hx - this.anchorXZ[0], hz - this.anchorXZ[1]);
    const hitTip = dTip <= 0.52;
    const hitAnchor = dAnchor <= 0.46;
    if (hitTip && hitAnchor) {
      return dTip <= dAnchor ? 'weight-tip' : 'bias-anchor';
    }
    if (hitTip) return 'weight-tip';
    if (hitAnchor) return 'bias-anchor';
    return null;
  }

  setHoveredHandle(handleId: string | null): void {
    if (this.hoveredHandle === handleId) return;
    this.hoveredHandle = handleId;
    this.syncHandleScales();
  }

  /** Highlights a specific stage element (e.g. `xor-diag-0`, `xor-diag-1`) while inspected in the card. */
  setEmphasis(key: string | null): void {
    if (this.emphasisKey === key) return;
    this.emphasisKey = key;
    this.syncEmphasisMaterials();
  }

  private syncEmphasisMaterials(): void {
    if (this.xorDiag0Mat) {
      this.xorDiag0Mat.opacity =
        this.emphasisKey === 'xor-diag-0' ? 1.0 : this.emphasisKey === 'xor-diag-1' ? 0.18 : 0.45;
    }
    if (this.xorDiag1Mat) {
      this.xorDiag1Mat.opacity =
        this.emphasisKey === 'xor-diag-1' ? 1.0 : this.emphasisKey === 'xor-diag-0' ? 0.18 : 0.45;
    }
    this.syncHandleScales();
  }

  dragHandle(handleId: string, ray: THREE.Ray): void {
    if (!this.linearInteractive) return;
    this.activeHandle = handleId;
    const hit = intersectHorizontalPlane(ray, HANDLE_Y);
    if (!hit) return;
    const lim = 1.48 * FLOOR_WORLD_SCALE;
    const clampedX = Math.max(-lim, Math.min(lim, hit[0]));
    const clampedZ = Math.max(-lim, Math.min(lim, hit[1]));
    const [fx, fy] = floorXZToFeature(clampedX, clampedZ);

    if (handleId === 'weight-tip') {
      const [ax, ay] = floorXZToFeature(this.anchorXZ[0], this.anchorXZ[1]);
      let nw1 = (fx - ax) / 0.72;
      let nw2 = (fy - ay) / 0.72;
      const norm = Math.hypot(nw1, nw2);
      if (norm < 0.18) {
        const s = 0.18 / Math.max(norm, 1e-5);
        nw1 *= s;
        nw2 *= s;
      }
      const nBias = -(nw1 * ax + nw2 * ay);
      this.onLinearWeightsDrag?.(nw1, nw2, nBias);
    } else if (handleId === 'bias-anchor') {
      const nBias = -(this.linW1 * fx + this.linW2 * fy);
      this.onLinearWeightsDrag?.(this.linW1, this.linW2, nBias);
    }
    this.syncHandleScales();
  }

  endDragHandle(): void {
    this.activeHandle = null;
    this.syncHandleScales();
  }

  apply(payload: SpaceFoldPayload): void {
    const snapImmediate = payload.step === 0;
    if (snapImmediate) {
      this.hasPrevPlane = false;
    }

    // 1. Update diegetic floor banners
    this.updateBanners(payload);

    // 2. Rebuild floor decision surface, zero-crossing contour & hinge lines
    clearGroupChildren(this.floorGroup);
    this.buildDecisionFloor(payload.decisionGrid);
    if (payload.mode === 'mlp-fold' && this.showHinges && payload.hingeSegments.length > 0) {
      this.buildFloorHingeCreases(payload.hingeSegments, payload.hiddenUnits);
    }

    // 3. Ensure pre-allocated morphing drafting sheet matches gridResolution
    this.syncMorphingSheetBuffers(payload, snapImmediate);

    // 4. Ensure point cloud, footprints, drop-lines, error brackets & labels match point count
    this.syncPointBuffers(payload, snapImmediate);

    // 5. Linear Perceptron floor handles, Rosenblatt vector triangle & XOR diagonals
    clearGroupChildren(this.handlesGroup);
    this.anchorHandleGroup = null;
    this.tipHandleGroup = null;
    this.xorDiag0Mat = null;
    this.xorDiag1Mat = null;
    if (payload.mode === 'perceptron' && payload.linearModel) {
      this.linearInteractive = true;
      this.linW1 = payload.linearModel.w1;
      this.linW2 = payload.linearModel.w2;
      this.anchorXZ = payload.linearModel.anchorWorldXZ;
      this.tipXZ = payload.linearModel.weightTipWorldXZ;
      this.buildLinearHandles(payload);
    } else {
      this.linearInteractive = false;
    }

    // 6. 3D output decision hyperplane
    if (payload.mode === 'mlp-fold' && payload.plane3D) {
      this.planeActive = true;
      const [nx, ny, nz] = payload.plane3D.normal;
      const nVec = new THREE.Vector3(nx, ny, nz);
      const len = nVec.length();
      if (len > 1e-6) {
        nVec.divideScalar(len);
        this.targetPlanePos.copy(nVec).multiplyScalar(-payload.plane3D.offset / len);
        this.targetPlaneQuat.setFromUnitVectors(Z_AXIS, nVec);
        if (!this.hasPrevPlane) {
          this.currPlanePos.copy(this.targetPlanePos);
          this.currPlaneQuat.copy(this.targetPlaneQuat);
          this.hasPrevPlane = true;
        }
      }
    } else {
      this.planeActive = false;
      this.hasPrevPlane = false;
    }

    this.syncMorphedGeometry();
  }

  clearTransient(): void {
    clearGroupChildren(this.markersGroup);
    this.highlightBrackets.length = 0;
    this.highlightIndices.length = 0;
    this.pointLabelSprites.length = 0;
    this.hasPrevPlane = false;
    this.hoveredHandle = null;
    this.activeHandle = null;
  }

  update(dt: number): void {
    this.elapsed += dt;
    const snap = dt >= 0.2;
    const alpha = snap ? 1 : 1 - Math.exp(-14 * Math.max(0, dt));
    const morphAlpha = snap ? 1 : 1 - Math.exp(-9 * Math.max(0, dt));

    const pulse = 1 + 0.15 * Math.sin(this.elapsed * 5.0);
    for (const bracket of this.highlightBrackets) {
      bracket.scale.setScalar(pulse);
    }

    if (snap) {
      this.currFoldMorph = this.targetFoldMorph;
    } else if (Math.abs(this.targetFoldMorph - this.currFoldMorph) > 1e-4) {
      this.currFoldMorph += (this.targetFoldMorph - this.currFoldMorph) * morphAlpha;
      if (Math.abs(this.targetFoldMorph - this.currFoldMorph) <= 1e-4) {
        this.currFoldMorph = this.targetFoldMorph;
      }
    }

    if (this.currGrid2D && this.targetGrid2D && this.currGrid3D && this.targetGrid3D) {
      lerpFloat32(this.currGrid2D, this.targetGrid2D, alpha, snap);
      lerpFloat32(this.currGrid3D, this.targetGrid3D, alpha, snap);
    }

    if (this.currPos2D && this.targetPos2D && this.currPos3D && this.targetPos3D) {
      lerpFloat32(this.currPos2D, this.targetPos2D, alpha, snap);
      lerpFloat32(this.currPos3D, this.targetPos3D, alpha, snap);
    }

    if (this.planeActive) {
      if (snap) {
        this.currPlanePos.copy(this.targetPlanePos);
        this.currPlaneQuat.copy(this.targetPlaneQuat);
      } else {
        this.currPlanePos.lerp(this.targetPlanePos, alpha);
        this.currPlaneQuat.slerp(this.targetPlaneQuat, alpha);
      }
    }

    this.syncMorphedGeometry();
  }

  dispose(): void {
    this.highlightBrackets.length = 0;
    this.highlightIndices.length = 0;
    this.pointLabelSprites.length = 0;
    this.pointsMesh = null;
    this.footprintsMesh = null;
    this.dropLines = null;
    this.dropPosAttr = null;
    this.sheetFillMesh = null;
    this.sheetFillPosAttr = null;
    this.sheetFillColAttr = null;
    this.sheetWireLines = null;
    this.sheetWirePosAttr = null;
    this.sheetWireColAttr = null;
    this.sheetWirePairs = null;
    this.planeMeshMat = null;
    this.planeWireMat = null;
    this.planeBorderMat = null;
    this.anchorHandleGroup = null;
    this.tipHandleGroup = null;
    disposeObject(this.root);
  }

  private buildStaticDraftingChrome(): void {
    const s = 1.5 * FLOOR_WORLD_SCALE;
    const y = 0.022;
    const borderPts = new Float32Array([
      -s, y, -s, s, y, -s,
      s, y, -s, s, y, s,
      s, y, s, -s, y, s,
      -s, y, s, -s, y, -s,
    ]);
    const borderGeom = new THREE.BufferGeometry();
    borderGeom.setAttribute('position', new THREE.BufferAttribute(borderPts, 3));
    const border = new THREE.LineSegments(
      borderGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.frame, transparent: true, opacity: 0.72 }),
    );

    const xLabel = createTextSprite('x₁ →', PALETTE.amber, 0.25);
    xLabel.position.set(s + 0.45, 0.1, 0);
    const yLabel = createTextSprite('↑ x₂', PALETTE.cyan, 0.25);
    yLabel.position.set(0, 0.1, -s - 0.34);

    this.chromeGroup.add(border, xLabel, yLabel, this.equationBanner.sprite, this.verdictBanner.sprite);
  }

  private buildReusable3DPlane(): void {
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
    this.planeMeshMat = new THREE.MeshBasicMaterial({
      color: PALETTE.cyan,
      transparent: true,
      opacity: 0.11,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const quadMesh = new THREE.Mesh(quadGeom, this.planeMeshMat);

    const gridPts: number[] = [];
    for (let g = 1; g < PLANE_GRID_DIVS; g++) {
      const u = -PLANE_HALF_SIZE + (2 * PLANE_HALF_SIZE * g) / PLANE_GRID_DIVS;
      gridPts.push(u, -PLANE_HALF_SIZE, 0, u, PLANE_HALF_SIZE, 0);
      gridPts.push(-PLANE_HALF_SIZE, u, 0, PLANE_HALF_SIZE, u, 0);
    }
    const wireGeom = new THREE.BufferGeometry();
    wireGeom.setAttribute('position', new THREE.Float32BufferAttribute(gridPts, 3));
    this.planeWireMat = new THREE.LineBasicMaterial({
      color: PALETTE.cyan,
      transparent: true,
      opacity: 0.35,
    });
    const wireLines = new THREE.LineSegments(wireGeom, this.planeWireMat);

    const rimPts = new Float32Array([
      -PLANE_HALF_SIZE, -PLANE_HALF_SIZE, 0, PLANE_HALF_SIZE, -PLANE_HALF_SIZE, 0,
      PLANE_HALF_SIZE, -PLANE_HALF_SIZE, 0, PLANE_HALF_SIZE, PLANE_HALF_SIZE, 0,
      PLANE_HALF_SIZE, PLANE_HALF_SIZE, 0, -PLANE_HALF_SIZE, PLANE_HALF_SIZE, 0,
      -PLANE_HALF_SIZE, PLANE_HALF_SIZE, 0, -PLANE_HALF_SIZE, -PLANE_HALF_SIZE, 0,
    ]);
    const rimGeom = new THREE.BufferGeometry();
    rimGeom.setAttribute('position', new THREE.BufferAttribute(rimPts, 3));
    this.planeBorderMat = new THREE.LineBasicMaterial({
      color: PALETTE.cyan,
      transparent: true,
      opacity: 0.78,
    });
    const rimLines = new THREE.LineSegments(rimGeom, this.planeBorderMat);

    this.plane3DGroup.add(quadMesh, wireLines, rimLines);
    this.plane3DGroup.visible = false;
  }

  private updateBanners(payload: SpaceFoldPayload): void {
    if (payload.mode === 'perceptron' && payload.linearModel) {
      const { w1, w2, bias } = payload.linearModel;
      this.equationBanner.setText(
        `CUT: ${fmtSigned(w1)}·x₁ ${fmtSignedWithOp(w2)}·x₂ ${fmtSignedWithOp(bias)} = 0`,
        PALETTE.cyan,
      );
    } else if (payload.literalAxes) {
      this.equationBanner.setText(
        `3-UNIT HIDDEN SPACE [${payload.activation.toUpperCase()}] · AXES: X=H₁  Y=H₂  Z=H₃`,
        PALETTE.cyan,
      );
    } else {
      this.equationBanner.setText(
        `${payload.hiddenUnits}-UNIT ${payload.activation.toUpperCase()} MANIFOLD · ${payload.hiddenUnits} CREASES → 3D OUTPUT SLICE`,
        PALETTE.cyan,
      );
    }

    const pct = Math.round(payload.accuracy * 100);
    const correct = payload.totalCount - payload.errorCount;
    if (payload.errorCount === 0) {
      this.verdictBanner.setText(
        `SEPARATED · ${correct}/${payload.totalCount} (100%) · 0 ERRORS`,
        PALETTE.phosphor,
      );
    } else if (payload.linearModel?.showXorDiagonals) {
      this.verdictBanner.setText(
        `XOR WALL · ${correct}/${payload.totalCount} (${pct}%) · ${payload.errorCount} UNSOLVABLE LINEAR ERROR${payload.errorCount === 1 ? '' : 'S'}`,
        PALETTE.amber,
      );
    } else {
      this.verdictBanner.setText(
        `STEP ${String(payload.step).padStart(3, '0')} · ACCURACY ${pct}% · ${payload.errorCount} ERROR${payload.errorCount === 1 ? '' : 'S'}`,
        PALETTE.amber,
      );
    }
  }

  private syncMorphingSheetBuffers(payload: SpaceFoldPayload, snapImmediate: boolean): void {
    const res = payload.gridResolution;
    const vertCount = res * res;
    if (res < 2 || payload.grid2D.length < vertCount * 3 || payload.grid3D.length < vertCount * 3) {
      return;
    }

    if (this.sheetResolution !== res || !this.sheetFillPosAttr || !this.sheetWirePosAttr) {
      clearGroupChildren(this.sheetGroup);
      this.sheetResolution = res;

      const fillPos = new Float32Array(vertCount * 3);
      const fillCol = new Float32Array(vertCount * 3);
      const indices: number[] = [];
      for (let r = 0; r < res - 1; r++) {
        for (let c = 0; c < res - 1; c++) {
          const a = r * res + c;
          const b = a + 1;
          const d = (r + 1) * res + c;
          const e = d + 1;
          indices.push(a, d, b, b, d, e);
        }
      }
      const fillGeom = new THREE.BufferGeometry();
      this.sheetFillPosAttr = new THREE.BufferAttribute(fillPos, 3);
      this.sheetFillColAttr = new THREE.BufferAttribute(fillCol, 3);
      this.sheetFillPosAttr.setUsage(THREE.DynamicDrawUsage);
      this.sheetFillColAttr.setUsage(THREE.DynamicDrawUsage);
      fillGeom.setAttribute('position', this.sheetFillPosAttr);
      fillGeom.setAttribute('color', this.sheetFillColAttr);
      fillGeom.setIndex(indices);

      this.sheetFillMesh = new THREE.Mesh(
        fillGeom,
        new THREE.MeshBasicMaterial({
          vertexColors: true,
          transparent: true,
          opacity: 0.13,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      );

      const pairs: number[] = [];
      for (let r = 0; r < res; r++) {
        for (let c = 0; c < res; c++) {
          const idx = r * res + c;
          if (c + 1 < res) pairs.push(idx, idx + 1);
          if (r + 1 < res) pairs.push(idx, idx + res);
        }
      }
      this.sheetWirePairs = new Int32Array(pairs);
      const segVertCount = pairs.length;
      const wirePos = new Float32Array(segVertCount * 3);
      const wireCol = new Float32Array(segVertCount * 3);
      const wireGeom = new THREE.BufferGeometry();
      this.sheetWirePosAttr = new THREE.BufferAttribute(wirePos, 3);
      this.sheetWireColAttr = new THREE.BufferAttribute(wireCol, 3);
      this.sheetWirePosAttr.setUsage(THREE.DynamicDrawUsage);
      this.sheetWireColAttr.setUsage(THREE.DynamicDrawUsage);
      wireGeom.setAttribute('position', this.sheetWirePosAttr);
      wireGeom.setAttribute('color', this.sheetWireColAttr);

      this.sheetWireLines = new THREE.LineSegments(
        wireGeom,
        new THREE.LineBasicMaterial({
          vertexColors: true,
          transparent: true,
          opacity: 0.52,
        }),
      );

      this.sheetGroup.add(this.sheetFillMesh, this.sheetWireLines);
      this.currGrid2D = payload.grid2D.slice();
      this.currGrid3D = payload.grid3D.slice();
    }

    this.targetGrid2D = payload.grid2D.slice();
    this.targetGrid3D = payload.grid3D.slice();
    if (snapImmediate || !this.currGrid2D || !this.currGrid3D) {
      this.currGrid2D = payload.grid2D.slice();
      this.currGrid3D = payload.grid3D.slice();
    }
  }

  private syncPointBuffers(payload: SpaceFoldPayload, snapImmediate: boolean): void {
    const N = Math.min(
      payload.labels.length,
      Math.floor(payload.positions2D.length / 3),
      Math.floor(payload.positions3D.length / 3),
    );

    if (N !== this.pointCount || !this.pointsMesh || !this.footprintsMesh || !this.dropPosAttr) {
      clearGroupChildren(this.pointsGroup);
      this.pointCount = N;

      if (N > 0) {
        const ptMesh = new THREE.InstancedMesh(
          new THREE.BoxGeometry(1, 1, 1),
          new THREE.MeshBasicMaterial({ color: 0xffffff }),
          N,
        );
        ptMesh.frustumCulled = false;
        this.pointsMesh = ptMesh;

        const fpMesh = new THREE.InstancedMesh(
          new THREE.BoxGeometry(1, 1, 1),
          new THREE.MeshBasicMaterial({
            color: 0xffffff,
            transparent: true,
            opacity: 0.35,
            depthWrite: false,
          }),
          N,
        );
        fpMesh.frustumCulled = false;
        this.footprintsMesh = fpMesh;

        const dropCoords = new Float32Array(N * 6);
        const dropGeom = new THREE.BufferGeometry();
        this.dropPosAttr = new THREE.BufferAttribute(dropCoords, 3);
        this.dropPosAttr.setUsage(THREE.DynamicDrawUsage);
        dropGeom.setAttribute('position', this.dropPosAttr);
        this.dropLines = new THREE.LineSegments(
          dropGeom,
          new THREE.LineBasicMaterial({ color: PALETTE.frame, transparent: true, opacity: 0.38 }),
        );

        this.pointsGroup.add(fpMesh, this.dropLines, ptMesh);
      } else {
        this.pointsMesh = null;
        this.footprintsMesh = null;
        this.dropLines = null;
        this.dropPosAttr = null;
      }
      this.currPos2D = payload.positions2D.slice(0, N * 3);
      this.currPos3D = payload.positions3D.slice(0, N * 3);
    }

    this.targetPos2D = payload.positions2D.slice(0, N * 3);
    this.targetPos3D = payload.positions3D.slice(0, N * 3);
    if (snapImmediate || !this.currPos2D || !this.currPos3D) {
      this.currPos2D = payload.positions2D.slice(0, N * 3);
      this.currPos3D = payload.positions3D.slice(0, N * 3);
    }

    if (this.pointsMesh && this.footprintsMesh) {
      for (let i = 0; i < N; i++) {
        const col = payload.labels[i] === 1 ? PALETTE.amber : PALETTE.phosphor;
        this.pointsMesh.setColorAt(i, col);
        this.footprintsMesh.setColorAt(i, col);
      }
      if (this.pointsMesh.instanceColor) this.pointsMesh.instanceColor.needsUpdate = true;
      if (this.footprintsMesh.instanceColor) this.footprintsMesh.instanceColor.needsUpdate = true;
    }

    // Rebuild transient highlight brackets & corner logic labels
    clearGroupChildren(this.markersGroup);
    this.highlightBrackets.length = 0;
    this.highlightIndices.length = 0;
    this.pointLabelSprites.length = 0;

    if (payload.highlighted.length > 0 && N > 0) {
      const box = new THREE.BoxGeometry(POINT_RADIUS * 3.3, POINT_RADIUS * 3.3, POINT_RADIUS * 3.3);
      const edges = new THREE.EdgesGeometry(box);
      box.dispose();
      for (const idx of payload.highlighted) {
        if (idx < 0 || idx >= N) continue;
        const bracket = new THREE.LineSegments(
          edges.clone(),
          new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
        );
        this.highlightBrackets.push(bracket);
        this.highlightIndices.push(idx);
        this.markersGroup.add(bracket);
      }
      edges.dispose();
    }

    if (payload.pointLabels && payload.pointLabels.length > 0 && N <= 16) {
      for (let i = 0; i < Math.min(N, payload.pointLabels.length); i++) {
        const col = payload.labels[i] === 1 ? PALETTE.amber : PALETTE.phosphor;
        const sprite = createTextSprite(payload.pointLabels[i], col, 0.27);
        this.pointLabelSprites.push({ sprite, index: i });
        this.markersGroup.add(sprite);
      }
    }
  }

  private syncMorphedGeometry(): void {
    const tau = this.currFoldMorph;
    const oneMinusTau = 1 - tau;

    // 1. Update morphing drafting sheet vertices & height/decision tinting
    if (
      this.currGrid2D &&
      this.currGrid3D &&
      this.sheetFillPosAttr &&
      this.sheetFillColAttr &&
      this.sheetWirePosAttr &&
      this.sheetWireColAttr &&
      this.sheetWirePairs &&
      this.sheetFillMesh &&
      this.sheetWireLines
    ) {
      // Hide sheet completely when flat in Perceptron mode so floor grid stays razor crisp;
      // fade in smoothly as fold lifts or when in MLP mode
      const showSheet = this.planeActive || tau > 0.01;
      this.sheetFillMesh.visible = showSheet && tau > 0.02;
      this.sheetWireLines.visible = showSheet;

      const fillPos = this.sheetFillPosAttr.array as Float32Array;
      const fillCol = this.sheetFillColAttr.array as Float32Array;
      const vertCount = Math.floor(fillPos.length / 3);
      const nx = this.currPlaneQuat.x;
      void nx;
      const planeNormal = new THREE.Vector3(0, 0, 1).applyQuaternion(this.currPlaneQuat);

      for (let g = 0; g < vertCount; g++) {
        const i3 = g * 3;
        const px = oneMinusTau * this.currGrid2D[i3] + tau * this.currGrid3D[i3];
        const py = oneMinusTau * this.currGrid2D[i3 + 1] + tau * this.currGrid3D[i3 + 1];
        const pz = oneMinusTau * this.currGrid2D[i3 + 2] + tau * this.currGrid3D[i3 + 2];
        fillPos[i3] = px;
        fillPos[i3 + 1] = py;
        fillPos[i3 + 2] = pz;

        if (this.planeActive && tau > 0.05) {
          const signedDist =
            (px - this.currPlanePos.x) * planeNormal.x +
            (py - this.currPlanePos.y) * planeNormal.y +
            (pz - this.currPlanePos.z) * planeNormal.z;
          const clsColor = signedDist >= 0 ? PALETTE.amber : PALETTE.phosphor;
          const strength = Math.min(1, Math.abs(signedDist) * 0.65) * tau;
          this.tmpColor.copy(PALETTE.frame).lerp(clsColor, 0.25 + 0.65 * strength);
        } else {
          this.tmpColor.copy(PALETTE.frame);
        }
        fillCol[i3] = this.tmpColor.r;
        fillCol[i3 + 1] = this.tmpColor.g;
        fillCol[i3 + 2] = this.tmpColor.b;
      }
      this.sheetFillPosAttr.needsUpdate = true;
      this.sheetFillColAttr.needsUpdate = true;

      const wirePos = this.sheetWirePosAttr.array as Float32Array;
      const wireCol = this.sheetWireColAttr.array as Float32Array;
      const pairs = this.sheetWirePairs;
      for (let p = 0; p < pairs.length; p++) {
        const vIdx = pairs[p] * 3;
        const oIdx = p * 3;
        wirePos[oIdx] = fillPos[vIdx];
        wirePos[oIdx + 1] = fillPos[vIdx + 1];
        wirePos[oIdx + 2] = fillPos[vIdx + 2];
        wireCol[oIdx] = fillCol[vIdx];
        wireCol[oIdx + 1] = fillCol[vIdx + 1];
        wireCol[oIdx + 2] = fillCol[vIdx + 2];
      }
      this.sheetWirePosAttr.needsUpdate = true;
      this.sheetWireColAttr.needsUpdate = true;
    }

    // 2. Update morphed points, floor ghost footprints, drop-lines, brackets & labels
    if (
      this.pointsMesh &&
      this.footprintsMesh &&
      this.dropLines &&
      this.dropPosAttr &&
      this.currPos2D &&
      this.currPos3D
    ) {
      const showDrops = tau > 0.03;
      this.footprintsMesh.visible = showDrops;
      this.dropLines.visible = showDrops;
      const dropArr = this.dropPosAttr.array as Float32Array;

      for (let i = 0; i < this.pointCount; i++) {
        const i3 = i * 3;
        const x2 = this.currPos2D[i3];
        const y2 = this.currPos2D[i3 + 1];
        const z2 = this.currPos2D[i3 + 2];
        const px = oneMinusTau * x2 + tau * this.currPos3D[i3];
        const py = oneMinusTau * y2 + tau * this.currPos3D[i3 + 1];
        const pz = oneMinusTau * z2 + tau * this.currPos3D[i3 + 2];

        this.tmpMatrix.makeScale(POINT_RADIUS * 2, POINT_RADIUS * 2, POINT_RADIUS * 2);
        this.tmpMatrix.setPosition(px, py, pz);
        this.pointsMesh.setMatrixAt(i, this.tmpMatrix);

        if (showDrops) {
          this.tmpMatrix.makeScale(FOOTPRINT_HALF * 2, 0.02, FOOTPRINT_HALF * 2);
          this.tmpMatrix.setPosition(x2, 0.03, z2);
          this.footprintsMesh.setMatrixAt(i, this.tmpMatrix);

          const d6 = i * 6;
          dropArr[d6] = x2;
          dropArr[d6 + 1] = 0.03;
          dropArr[d6 + 2] = z2;
          dropArr[d6 + 3] = px;
          dropArr[d6 + 4] = py;
          dropArr[d6 + 5] = pz;
        }
      }
      this.pointsMesh.instanceMatrix.needsUpdate = true;
      if (showDrops) {
        this.footprintsMesh.instanceMatrix.needsUpdate = true;
        this.dropPosAttr.needsUpdate = true;
      }

      for (let h = 0; h < this.highlightBrackets.length; h++) {
        const i3 = this.highlightIndices[h] * 3;
        const px = oneMinusTau * this.currPos2D[i3] + tau * this.currPos3D[i3];
        const py = oneMinusTau * this.currPos2D[i3 + 1] + tau * this.currPos3D[i3 + 1];
        const pz = oneMinusTau * this.currPos2D[i3 + 2] + tau * this.currPos3D[i3 + 2];
        this.highlightBrackets[h].position.set(px, py, pz);
      }

      for (const entry of this.pointLabelSprites) {
        const i3 = entry.index * 3;
        const px = oneMinusTau * this.currPos2D[i3] + tau * this.currPos3D[i3];
        const py = oneMinusTau * this.currPos2D[i3 + 1] + tau * this.currPos3D[i3 + 1];
        const pz = oneMinusTau * this.currPos2D[i3 + 2] + tau * this.currPos3D[i3 + 2];
        entry.sprite.position.set(px, py + 0.34, pz);
      }
    }

    // 3. Fade & position the 3D output decision plane as foldMorph lifts off the floor
    const planeFade = this.planeActive ? Math.max(0, Math.min(1, (tau - 0.18) / 0.65)) : 0;
    this.plane3DGroup.visible = planeFade > 0.01 && this.floorGroup.visible;
    if (this.plane3DGroup.visible) {
      this.plane3DGroup.position.copy(this.currPlanePos);
      this.plane3DGroup.quaternion.copy(this.currPlaneQuat);
      if (this.planeMeshMat) this.planeMeshMat.opacity = 0.11 * planeFade;
      if (this.planeWireMat) this.planeWireMat.opacity = 0.36 * planeFade;
      if (this.planeBorderMat) this.planeBorderMat.opacity = 0.8 * planeFade;
    }
  }

  private buildDecisionFloor(grid: DecisionGridDescriptor): void {
    const { width, depth, xRange, zRange, classes, confidences } = grid;
    if (width < 2 || depth < 2 || classes.length < width * depth) return;

    const vertCount = width * depth;
    const positions = new Float32Array(vertCount * 3);
    const colors = new Float32Array(vertCount * 3);
    const signedField = new Float32Array(vertCount);
    const yFloor = 0.024;

    for (let r = 0; r < depth; r++) {
      const z = zRange[0] + ((zRange[1] - zRange[0]) * r) / (depth - 1);
      for (let c = 0; c < width; c++) {
        const x = xRange[0] + ((xRange[1] - xRange[0]) * c) / (width - 1);
        const idx = r * width + c;
        positions[idx * 3] = x;
        positions[idx * 3 + 1] = yFloor;
        positions[idx * 3 + 2] = z;

        const cls = classes[idx];
        const conf = Math.max(0, Math.min(1, confidences[idx] ?? 0.5));
        signedField[idx] = (cls === 1 ? 1 : -1) * Math.max(0.02, conf);

        const baseCol = cls === 1 ? PALETTE.amber : PALETTE.phosphor;
        this.tmpColor.copy(PALETTE.dim).lerp(baseCol, 0.22 + 0.72 * conf);
        colors[idx * 3] = this.tmpColor.r;
        colors[idx * 3 + 1] = this.tmpColor.g;
        colors[idx * 3 + 2] = this.tmpColor.b;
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
    this.floorGroup.add(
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

    // Marching-squares zero-crossing contour on the floor (`y = 0.045`)
    const contourPts = extractZeroContourSegments(positions, signedField, width, depth, 0.045);
    if (contourPts.length >= 6) {
      const contourGeom = new THREE.BufferGeometry();
      contourGeom.setAttribute('position', new THREE.Float32BufferAttribute(contourPts, 3));
      this.floorGroup.add(
        new THREE.LineSegments(
          contourGeom,
          new THREE.LineBasicMaterial({
            color: PALETTE.cyan,
            transparent: true,
            opacity: 0.88,
          }),
        ),
      );
    }
  }

  private buildFloorHingeCreases(
    segments: SpaceFoldPayload['hingeSegments'],
    hiddenUnits: number,
  ): void {
    const pts: number[] = [];
    const y = 0.038;
    for (const seg of segments) {
      pts.push(seg.x1, y, seg.z1, seg.x2, y, seg.z2);
    }
    if (pts.length === 0) return;

    const geom = new THREE.BufferGeometry();
    geom.setAttribute('position', new THREE.Float32BufferAttribute(pts, 3));
    const opacity = hiddenUnits >= 81 ? 0.18 : hiddenUnits >= 9 ? 0.42 : 0.62;
    const line = new THREE.LineSegments(
      geom,
      new THREE.LineDashedMaterial({
        color: PALETTE.amber,
        transparent: true,
        opacity,
        dashSize: 0.22,
        gapSize: 0.16,
      }),
    );
    line.computeLineDistances();
    this.floorGroup.add(line);
  }

  private buildLinearHandles(payload: SpaceFoldPayload): void {
    const lin = payload.linearModel;
    if (!lin) return;

    // 1. Optional XOR contradiction cross-diagonals
    if (lin.showXorDiagonals) {
      const [x00, z00] = featureToFloorXZ(-1, -1);
      const [x11, z11] = featureToFloorXZ(1, 1);
      const [x01, z01] = featureToFloorXZ(-1, 1);
      const [x10, z10] = featureToFloorXZ(1, -1);
      const yDiag = 0.036;

      const diag0Geom = new THREE.BufferGeometry();
      diag0Geom.setAttribute(
        'position',
        new THREE.Float32BufferAttribute([x00, yDiag, z00, x11, yDiag, z11], 3),
      );
      this.xorDiag0Mat = new THREE.LineDashedMaterial({
        color: PALETTE.phosphor,
        transparent: true,
        opacity: 0.45,
        dashSize: 0.24,
        gapSize: 0.18,
      });
      const diag0 = new THREE.Line(diag0Geom, this.xorDiag0Mat);
      diag0.computeLineDistances();

      const diag1Geom = new THREE.BufferGeometry();
      diag1Geom.setAttribute(
        'position',
        new THREE.Float32BufferAttribute([x01, yDiag, z01, x10, yDiag, z10], 3),
      );
      this.xorDiag1Mat = new THREE.LineDashedMaterial({
        color: PALETTE.amber,
        transparent: true,
        opacity: 0.45,
        dashSize: 0.24,
        gapSize: 0.18,
      });
      const diag1 = new THREE.Line(diag1Geom, this.xorDiag1Mat);
      diag1.computeLineDistances();

      this.handlesGroup.add(diag0, diag1);
      this.syncEmphasisMaterials();
    }

    // 2. Crisp cyan decision line segment
    if (lin.boundarySegment) {
      const { x1, z1, x2, z2 } = lin.boundarySegment;
      const lineGeom = new THREE.BufferGeometry();
      lineGeom.setAttribute(
        'position',
        new THREE.Float32BufferAttribute([x1, 0.055, z1, x2, 0.055, z2], 3),
      );
      this.handlesGroup.add(
        new THREE.Line(
          lineGeom,
          new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
        ),
      );
    }

    // 3. Rosenblatt vector-addition triangle when stepping through a mistake
    if (lin.lastMistake) {
      const m = lin.lastMistake;
      const yVec = 0.068;
      const triGeom = new THREE.BufferGeometry();
      triGeom.setAttribute(
        'position',
        new THREE.Float32BufferAttribute(
          [
            m.anchorWorldXZ[0], yVec, m.anchorWorldXZ[1],
            m.prevTipWorldXZ[0], yVec, m.prevTipWorldXZ[1],
            m.prevTipWorldXZ[0], yVec, m.prevTipWorldXZ[1],
            m.nextTipWorldXZ[0], yVec, m.nextTipWorldXZ[1],
            m.pointWorldXZ[0], yVec, m.pointWorldXZ[1],
            m.nextTipWorldXZ[0], yVec, m.nextTipWorldXZ[1],
          ],
          3,
        ),
      );
      const triLine = new THREE.LineSegments(
        triGeom,
        new THREE.LineDashedMaterial({
          color: m.targetClass === 1 ? PALETTE.amber : PALETTE.phosphor,
          dashSize: 0.18,
          gapSize: 0.12,
        }),
      );
      triLine.computeLineDistances();

      const stepSprite = createTextSprite('w ← w + η·(y−ŷ)x', PALETTE.amber, 0.22);
      stepSprite.position.set(
        0.5 * (m.prevTipWorldXZ[0] + m.nextTipWorldXZ[0]),
        0.26,
        0.5 * (m.prevTipWorldXZ[1] + m.nextTipWorldXZ[1]),
      );
      this.handlesGroup.add(triLine, stepSprite);
    }

    // 4. Weight normal shaft (`anchorXZ -> tipXZ`)
    const [ax, az] = lin.anchorWorldXZ;
    const [tx, tz] = lin.weightTipWorldXZ;
    const shaftGeom = new THREE.BufferGeometry();
    shaftGeom.setAttribute(
      'position',
      new THREE.Float32BufferAttribute([ax, HANDLE_Y, az, tx, HANDLE_Y, tz], 3),
    );
    this.handlesGroup.add(
      new THREE.Line(
        shaftGeom,
        new THREE.LineBasicMaterial({ color: PALETTE.magenta }),
      ),
    );

    // 5. Draggable bias-anchor handle (`● SLIDE b`)
    const anchorGroup = new THREE.Group();
    anchorGroup.position.set(ax, HANDLE_Y, az);
    const anchorMesh = new THREE.Mesh(
      new THREE.BoxGeometry(0.24, 0.08, 0.24),
      new THREE.MeshBasicMaterial({ color: PALETTE.cyan }),
    );
    const anchorRingBox = new THREE.BoxGeometry(0.38, 0.1, 0.38);
    const anchorRingEdges = new THREE.EdgesGeometry(anchorRingBox);
    anchorRingBox.dispose();
    const anchorFrame = new THREE.LineSegments(
      anchorRingEdges,
      new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
    );
    const anchorLabel = createTextSprite('SLIDE b', PALETTE.cyan, 0.19);
    anchorLabel.position.set(0, 0.22, 0.28);
    anchorGroup.add(anchorMesh, anchorFrame, anchorLabel);
    this.anchorHandleGroup = anchorGroup;

    // 6. Draggable weight-tip diamond handle (`◆ DRAG w`)
    const tipGroup = new THREE.Group();
    tipGroup.position.set(tx, HANDLE_Y, tz);
    const tipDiamond = new THREE.Mesh(
      new THREE.BoxGeometry(0.26, 0.1, 0.26),
      new THREE.MeshBasicMaterial({ color: PALETTE.magenta }),
    );
    tipDiamond.rotation.y = Math.PI / 4;
    const tipRingBox = new THREE.BoxGeometry(0.42, 0.12, 0.42);
    const tipRingEdges = new THREE.EdgesGeometry(tipRingBox);
    tipRingBox.dispose();
    const tipFrame = new THREE.LineSegments(
      tipRingEdges,
      new THREE.LineBasicMaterial({ color: PALETTE.magenta }),
    );
    tipFrame.rotation.y = Math.PI / 4;
    const tipLabel = createTextSprite('DRAG w', PALETTE.magenta, 0.21);
    tipLabel.position.set(0, 0.24, -0.32);
    tipGroup.add(tipDiamond, tipFrame, tipLabel);
    this.tipHandleGroup = tipGroup;

    this.handlesGroup.add(anchorGroup, tipGroup);
    this.syncHandleScales();
  }

  private syncHandleScales(): void {
    if (this.anchorHandleGroup) {
      const active =
        this.activeHandle === 'bias-anchor' ||
        this.hoveredHandle === 'bias-anchor' ||
        this.emphasisKey === 'bias-anchor';
      this.anchorHandleGroup.scale.setScalar(active ? 1.32 : 1.0);
    }
    if (this.tipHandleGroup) {
      const active =
        this.activeHandle === 'weight-tip' ||
        this.hoveredHandle === 'weight-tip' ||
        this.emphasisKey === 'weight-tip';
      this.tipHandleGroup.scale.setScalar(active ? 1.32 : 1.0);
    }
  }
}

function clearGroupChildren(group: THREE.Group): void {
  while (group.children.length > 0) {
    disposeObject(group.children[0]);
  }
}

function lerpFloat32(curr: Float32Array, target: Float32Array, alpha: number, snap: boolean): void {
  const len = Math.min(curr.length, target.length);
  if (snap) {
    for (let i = 0; i < len; i++) curr[i] = target[i];
    return;
  }
  for (let i = 0; i < len; i++) {
    curr[i] += (target[i] - curr[i]) * alpha;
  }
}

function intersectHorizontalPlane(
  ray: THREE.Ray,
  planeY: number,
): readonly [number, number] | null {
  if (Math.abs(ray.direction.y) < 1e-6) return null;
  const t = (planeY - ray.origin.y) / ray.direction.y;
  if (!Number.isFinite(t) || t < 0) return null;
  return [ray.origin.x + t * ray.direction.x, ray.origin.z + t * ray.direction.z];
}

function fmtSigned(n: number): string {
  return `${n >= 0 ? '+' : '−'}${Math.abs(n).toFixed(2)}`;
}

function fmtSignedWithOp(n: number): string {
  return `${n >= 0 ? '+' : '−'} ${Math.abs(n).toFixed(2)}`;
}

/**
 * Extracts marching-squares zero-crossing contour line segments (`field == 0`)
 * across a `width x depth` floor grid.
 */
function extractZeroContourSegments(
  positions: Float32Array,
  field: Float32Array,
  width: number,
  depth: number,
  y: number,
): number[] {
  const out: number[] = [];

  const interpEdge = (idxA: number, idxB: number): readonly [number, number] => {
    const va = field[idxA];
    const vb = field[idxB];
    const denom = Math.abs(va - vb);
    const t = denom > 1e-6 ? Math.max(0, Math.min(1, va / (va - vb))) : 0.5;
    const x = positions[idxA * 3] + t * (positions[idxB * 3] - positions[idxA * 3]);
    const z = positions[idxA * 3 + 2] + t * (positions[idxB * 3 + 2] - positions[idxA * 3 + 2]);
    return [x, z];
  };

  for (let r = 0; r < depth - 1; r++) {
    for (let c = 0; c < width - 1; c++) {
      const i00 = r * width + c;
      const i10 = i00 + 1;
      const i01 = (r + 1) * width + c;
      const i11 = i01 + 1;

      const b00 = field[i00] >= 0 ? 1 : 0;
      const b10 = field[i10] >= 0 ? 1 : 0;
      const b11 = field[i11] >= 0 ? 1 : 0;
      const b01 = field[i01] >= 0 ? 1 : 0;
      const mask = b00 | (b10 << 1) | (b11 << 2) | (b01 << 3);
      if (mask === 0 || mask === 15) continue;

      const crossings: (readonly [number, number])[] = [];
      if (b00 !== b10) crossings.push(interpEdge(i00, i10)); // top
      if (b10 !== b11) crossings.push(interpEdge(i10, i11)); // right
      if (b11 !== b01) crossings.push(interpEdge(i11, i01)); // bottom
      if (b01 !== b00) crossings.push(interpEdge(i01, i00)); // left

      if (crossings.length === 2) {
        out.push(crossings[0][0], y, crossings[0][1], crossings[1][0], y, crossings[1][1]);
      } else if (crossings.length === 4) {
        out.push(
          crossings[0][0], y, crossings[0][1], crossings[1][0], y, crossings[1][1],
          crossings[2][0], y, crossings[2][1], crossings[3][0], y, crossings[3][1],
        );
      }
    }
  }

  return out;
}
