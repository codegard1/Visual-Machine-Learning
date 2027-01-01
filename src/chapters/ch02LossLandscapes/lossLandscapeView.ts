import * as THREE from 'three';
import type { PaletteColorKey } from '../../telemetry/types';
import { disposeObject } from '../../scene/dispose';
import { PALETTE } from '../../scene/palette';
import {
  createDynamicTextSprite,
  createTextSprite,
  type DynamicTextSprite,
  stageText,
} from '../../scene/textSprite';
import type { PipelineBounds, ViewOptions, VisualizationScene } from '../../scene/types';
import { landscapeBanner } from './landscapeHints';
import {
  type CoupledDataSample,
  curvatureAt,
  type LossLandscapePayload,
  SURFACE_BASE_Y,
  SURFACE_MAX_WORLD_Y,
  SURFACE_WORLD_HALF,
  weightToWorldXZ,
  worldXZToWeight,
} from './lossLandscapeEngine';

/** Shifts Weight-Space terrain slightly left so the Coupled Data-Space plate sits cleanly beside it. */
export const TERRAIN_CENTER_X = -1.35;
const DATA_PLATE_CENTER_X = 4.65;
const DATA_PLATE_HALF_W = 1.85;
const DATA_PLATE_HALF_Z = 1.95;

export type StartWeightDragCallback = (w1: number, w2: number) => void;

export interface LossLandscapeViewOptions {
  readonly onStartWeightDrag?: StartWeightDragCallback;
}

/**
 * 3D CAD blueprint visualization for Chapter 02 (`DWG-002 // LOSS LANDSCAPES & GRADIENT DESCENT`):
 * - Pre-allocated morphing 3D weight-space terrain (`reliefMorph`: 0 = flat 2D contour map, 1 = 3D mountain)
 *   that also smoothly morphs heightfields when switching from discrete 0-1 step staircases to smooth bowls
 * - Marching-squares topographic iso-loss contours projected on the CAD floor
 * - 3D terrain-following ray-draggable `◆ DRAG (w₁, w₂)` start handle
 * - Simultaneous 3D & floor-shadow trajectory ribbons + live `-∇L` downhill tangent arrow
 * - Side-by-side Coupled Data-Space Blueprint Plate (`ŷ = w₁·x + w₂`) showing live data points,
 *   fitted model line, and amber residual error bars updating as you drag weights across the 3D mountain
 */
export class LossLandscapeView implements VisualizationScene<LossLandscapePayload> {
  readonly kind = 'loss-surface' as const;
  readonly root = new THREE.Group();

  private readonly chromeGroup = new THREE.Group();
  private readonly terrainGroup = new THREE.Group();
  private readonly contourGroup = new THREE.Group();
  private readonly trailsGroup = new THREE.Group();
  private readonly handlesGroup = new THREE.Group();
  private readonly dataPlateGroup = new THREE.Group();
  private readonly dataLiveGroup = new THREE.Group();

  private readonly topBanner: DynamicTextSprite;
  private readonly bottomBanner: DynamicTextSprite;
  private readonly dataBanner: DynamicTextSprite;
  private readonly onStartWeightDrag: StartWeightDragCallback | null;

  private targetReliefMorph = 1;
  private currReliefMorph = 1;

  // Pre-allocated terrain buffers (zero allocations in update(dt))
  private gridRes = 0;
  private terrainMesh: THREE.Mesh | null = null;
  private terrainPosAttr: THREE.BufferAttribute | null = null;
  private terrainColAttr: THREE.BufferAttribute | null = null;
  private terrainWire: THREE.LineSegments | null = null;
  private terrainWirePosAttr: THREE.BufferAttribute | null = null;
  private terrainWireColAttr: THREE.BufferAttribute | null = null;
  private terrainWirePairs: Int32Array | null = null;
  private baseGridXZ: Float32Array | null = null;
  private currHeights: Float32Array | null = null;
  private targetHeights: Float32Array | null = null;

  // Interactive start-weight handle state
  private readonly startHandlePos = new THREE.Vector3(TERRAIN_CENTER_X, 1, 0);
  private startW1 = -1.35;
  private startW2 = 1.25;
  private dragFallbackY = 1.2;
  private hoveredHandle: string | null = null;
  private activeHandle: string | null = null;
  private startHandleGroup: THREE.Group | null = null;

  // Cached latest payload trails for smooth reliefMorph updates
  private latestPayload: LossLandscapePayload | null = null;

  private readonly tmpColor = new THREE.Color();
  private elapsed = 0;

  constructor(options: LossLandscapeViewOptions = {}) {
    this.onStartWeightDrag = options.onStartWeightDrag ?? null;
    this.root.name = 'loss-landscape-view';
    this.chromeGroup.name = 'loss-chrome';
    this.terrainGroup.name = 'loss-terrain';
    this.contourGroup.name = 'loss-contours';
    this.trailsGroup.name = 'loss-trails';
    this.handlesGroup.name = 'loss-handles';
    this.dataPlateGroup.name = 'coupled-data-plate';
    this.dataLiveGroup.name = 'coupled-data-live';

    this.topBanner = createDynamicTextSprite({
      widthPx: 980,
      heightPx: 68,
      worldHeight: 0.33,
      fontPx: 33,
    });
    this.topBanner.sprite.position.set(TERRAIN_CENTER_X, 0.14, -SURFACE_WORLD_HALF - 0.65);

    this.bottomBanner = createDynamicTextSprite({
      widthPx: 980,
      heightPx: 68,
      worldHeight: 0.33,
      fontPx: 33,
    });
    this.bottomBanner.sprite.position.set(TERRAIN_CENTER_X, 0.14, SURFACE_WORLD_HALF + 0.68);

    this.dataBanner = createDynamicTextSprite({
      widthPx: 680,
      heightPx: 64,
      worldHeight: 0.28,
      fontPx: 30,
    });
    this.dataBanner.sprite.position.set(DATA_PLATE_CENTER_X, 0.12, DATA_PLATE_HALF_Z + 0.46);

    this.buildStaticDraftingFrames();
    this.dataPlateGroup.add(this.dataLiveGroup);

    this.root.add(
      this.chromeGroup,
      this.contourGroup,
      this.terrainGroup,
      this.trailsGroup,
      this.handlesGroup,
      this.dataPlateGroup,
    );
  }

  /** Sets 2D<->3D terrain relief (`0 = flat 2D contour map`, `1 = full 3D loss mountain`). */
  setReliefMorph(value: number, immediate = false): void {
    const clamped = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 1));
    this.targetReliefMorph = clamped;
    if (immediate) {
      this.currReliefMorph = clamped;
      this.syncTerrainGeometry();
      if (this.latestPayload) {
        this.rebuildTrailsAndHandles(this.latestPayload);
      }
    }
  }

  getReliefMorph(): number {
    return this.targetReliefMorph;
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') {
      const vis = Boolean(value);
      this.terrainGroup.visible = vis;
      this.contourGroup.visible = vis;
    } else if (key === 'pulses') {
      const vis = Boolean(value);
      this.trailsGroup.visible = vis;
      this.handlesGroup.visible = vis;
    }
  }

  getBounds(): PipelineBounds {
    return {
      minX: TERRAIN_CENTER_X - SURFACE_WORLD_HALF - 0.9,
      maxX: DATA_PLATE_CENTER_X + DATA_PLATE_HALF_W + 0.7,
      minZ: -SURFACE_WORLD_HALF - 0.9,
      maxZ: SURFACE_WORLD_HALF + 0.9,
      maxY: SURFACE_MAX_WORLD_Y + 0.9,
    };
  }

  getFootprint() {
    return { widthX: 12.6, depthZ: 8.6, heightY: 4.9 };
  }

  pickHandle(ray: THREE.Ray): string | null {
    // Check 3D distance to floating surface start handle OR its 2D floor projection
    const dist3D = ray.distanceToPoint(this.startHandlePos);
    if (dist3D <= 0.62) {
      this.dragFallbackY = this.startHandlePos.y;
      return 'start-weight';
    }
    const floorHit = intersectHorizontalPlane(ray, SURFACE_BASE_Y + 0.04);
    if (floorHit) {
      const dFloor = Math.hypot(
        floorHit[0] - this.startHandlePos.x,
        floorHit[1] - this.startHandlePos.z,
      );
      if (dFloor <= 0.5) {
        this.dragFallbackY = SURFACE_BASE_Y + 0.04;
        return 'start-weight';
      }
    }
    return null;
  }

  setHoveredHandle(handleId: string | null): void {
    if (this.hoveredHandle === handleId) return;
    this.hoveredHandle = handleId;
    this.syncHandleScale();
  }

  dragHandle(handleId: string, ray: THREE.Ray): void {
    if (handleId !== 'start-weight') return;
    this.activeHandle = handleId;
    const hitXZ = this.intersectRayWithTerrain(ray);
    if (!hitXZ) return;

    const localX = Math.max(
      -SURFACE_WORLD_HALF * 0.96,
      Math.min(SURFACE_WORLD_HALF * 0.96, hitXZ[0] - TERRAIN_CENTER_X),
    );
    const localZ = Math.max(
      -SURFACE_WORLD_HALF * 0.96,
      Math.min(SURFACE_WORLD_HALF * 0.96, hitXZ[1]),
    );
    const [nw1, nw2] = worldXZToWeight(localX, localZ);
    this.onStartWeightDrag?.(nw1, nw2);
    this.syncHandleScale();
  }

  endDragHandle(): void {
    this.activeHandle = null;
    this.syncHandleScale();
  }

  apply(payload: LossLandscapePayload): void {
    this.latestPayload = payload;
    this.startW1 = payload.startW1;
    this.startW2 = payload.startW2;

    this.updateBanners(payload);
    this.syncTerrainBuffers(payload);
    this.rebuildFloorContours(payload);
    this.rebuildTrailsAndHandles(payload);
    this.rebuildCoupledDataPlate(payload);
  }

  clearTransient(): void {
    clearGroupChildren(this.trailsGroup);
    clearGroupChildren(this.handlesGroup);
    this.startHandleGroup = null;
    this.hoveredHandle = null;
    this.activeHandle = null;
  }

  update(dt: number): void {
    this.elapsed += dt;
    const snap = dt >= 0.2;
    const heightAlpha = snap ? 1 : 1 - Math.exp(-11 * Math.max(0, dt));
    const reliefAlpha = snap ? 1 : 1 - Math.exp(-9 * Math.max(0, dt));

    let changed = false;
    if (snap) {
      if (this.currReliefMorph !== this.targetReliefMorph) {
        this.currReliefMorph = this.targetReliefMorph;
        changed = true;
      }
    } else if (Math.abs(this.targetReliefMorph - this.currReliefMorph) > 1e-4) {
      this.currReliefMorph += (this.targetReliefMorph - this.currReliefMorph) * reliefAlpha;
      if (Math.abs(this.targetReliefMorph - this.currReliefMorph) <= 1e-4) {
        this.currReliefMorph = this.targetReliefMorph;
      }
      changed = true;
    }

    if (this.currHeights && this.targetHeights) {
      for (let i = 0; i < this.currHeights.length; i++) {
        const diff = this.targetHeights[i] - this.currHeights[i];
        if (Math.abs(diff) > 1e-4) {
          this.currHeights[i] = snap
            ? this.targetHeights[i]
            : this.currHeights[i] + diff * heightAlpha;
          changed = true;
        }
      }
    }

    if (changed) {
      this.syncTerrainGeometry();
      if (this.latestPayload) {
        this.rebuildTrailsAndHandles(this.latestPayload);
      }
    }

    // Gentle pulse on start handle when idle at step 0
    if (this.startHandleGroup && !this.activeHandle && !this.hoveredHandle) {
      const pulse = 1 + 0.08 * Math.sin(this.elapsed * 4.2);
      this.startHandleGroup.scale.setScalar(pulse);
    }
  }

  dispose(): void {
    this.terrainMesh = null;
    this.terrainPosAttr = null;
    this.terrainColAttr = null;
    this.terrainWire = null;
    this.terrainWirePosAttr = null;
    this.terrainWireColAttr = null;
    this.terrainWirePairs = null;
    this.baseGridXZ = null;
    this.currHeights = null;
    this.targetHeights = null;
    this.startHandleGroup = null;
    this.latestPayload = null;
    disposeObject(this.root);
  }

  private buildStaticDraftingFrames(): void {
    // 1. Weight-Space square border
    const h = SURFACE_WORLD_HALF;
    const cx = TERRAIN_CENTER_X;
    const y = 0.022;
    const wBorderPts = new Float32Array([
      cx - h, y, -h, cx + h, y, -h,
      cx + h, y, -h, cx + h, y, h,
      cx + h, y, h, cx - h, y, h,
      cx - h, y, h, cx - h, y, -h,
    ]);
    const wBorderGeom = new THREE.BufferGeometry();
    wBorderGeom.setAttribute('position', new THREE.BufferAttribute(wBorderPts, 3));
    const wBorder = new THREE.LineSegments(
      wBorderGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.frame, transparent: true, opacity: 0.72 }),
    );

    const w1Label = createTextSprite('w₁ (SLOPE) →', PALETTE.amber, 0.23);
    w1Label.position.set(cx, 0.1, h + 0.32);
    const w2Label = createTextSprite('↑ w₂ (BIAS)', PALETTE.cyan, 0.23);
    w2Label.position.set(cx - h - 0.58, 0.1, 0);

    this.chromeGroup.add(wBorder, w1Label, w2Label, this.topBanner.sprite, this.bottomBanner.sprite);

    // 2. Coupled Data-Space blueprint plate frame (right side of drafting table)
    const dx = DATA_PLATE_CENTER_X;
    const dw = DATA_PLATE_HALF_W;
    const dz = DATA_PLATE_HALF_Z;
    const dBorderPts = new Float32Array([
      dx - dw, y, -dz, dx + dw, y, -dz,
      dx + dw, y, -dz, dx + dw, y, dz,
      dx + dw, y, dz, dx - dw, y, dz,
      dx - dw, y, dz, dx - dw, y, -dz,
      // Inner origin axes
      dx - dw * 0.88, y, 0, dx + dw * 0.88, y, 0,
      dx, y, -dz * 0.88, dx, y, dz * 0.88,
    ]);
    const dBorderGeom = new THREE.BufferGeometry();
    dBorderGeom.setAttribute('position', new THREE.BufferAttribute(dBorderPts, 3));
    const dBorder = new THREE.LineSegments(
      dBorderGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.frame, transparent: true, opacity: 0.68 }),
    );

    const dataTitle = createTextSprite('COUPLED DATA FIT // ŷ = w₁·x + w₂', PALETTE.cyan, 0.23);
    dataTitle.position.set(dx, 0.12, -dz - 0.34);

    // Dashed coupling leader line linking Weight Space to Data Space
    const bridgeGeom = new THREE.BufferGeometry();
    bridgeGeom.setAttribute(
      'position',
      new THREE.Float32BufferAttribute([cx + h, 0.03, 0, dx - dw, 0.03, 0], 3),
    );
    const bridgeLine = new THREE.Line(
      bridgeGeom,
      new THREE.LineDashedMaterial({
        color: PALETTE.cyan,
        transparent: true,
        opacity: 0.45,
        dashSize: 0.2,
        gapSize: 0.15,
      }),
    );
    bridgeLine.computeLineDistances();

    this.dataPlateGroup.add(dBorder, dataTitle, bridgeLine, this.dataBanner.sprite);
  }

  private updateBanners(payload: LossLandscapePayload): void {
    const titleByKind: Record<LossLandscapePayload['landscape'], string> = {
      'step-staircase': 'MISTAKE COUNT · FLAT TERRACES, SLOPE 0',
      'smooth-bowl': 'MEAN SQUARED ERROR · ONE SMOOTH BOWL',
      ravine: `RAVINE · ${ravineSteepness()}× STEEPER ACROSS THAN ALONG`,
      saddle: 'SADDLE · DOWN ALONG w₁, UP ALONG w₂',
      banana: 'ROSENBROCK · A CURVED VALLEY',
      'dual-minima': 'TWO BASINS · ONE DEEPER THAN THE OTHER',
    };
    this.topBanner.setText(stageText(titleByKind[payload.landscape]), PALETTE.cyan);

    const banner = landscapeBanner(payload);
    const bannerColor =
      banner.tone === 'good' ? PALETTE.phosphor : banner.tone === 'warn' ? PALETTE.magenta : PALETTE.amber;
    this.bottomBanner.setText(stageText(banner.text), bannerColor);

    this.dataBanner.setText(
      stageText(`w₁=${fmtSigned(payload.primaryW1)}  w₂=${fmtSigned(payload.primaryW2)}`),
      PALETTE.phosphor,
    );
  }

  private syncTerrainBuffers(payload: LossLandscapePayload): void {
    const res = payload.gridWidth;
    const vertCount = res * res;
    if (res < 2 || payload.worldHeights.length < vertCount) return;

    if (this.gridRes !== res || !this.terrainPosAttr || !this.terrainWirePosAttr) {
      clearGroupChildren(this.terrainGroup);
      this.gridRes = res;

      this.baseGridXZ = new Float32Array(vertCount * 2);
      for (let rz = 0; rz < res; rz++) {
        const wz = -SURFACE_WORLD_HALF + (2 * SURFACE_WORLD_HALF * rz) / (res - 1);
        for (let cx = 0; cx < res; cx++) {
          const wx =
            TERRAIN_CENTER_X - SURFACE_WORLD_HALF + (2 * SURFACE_WORLD_HALF * cx) / (res - 1);
          const idx = rz * res + cx;
          this.baseGridXZ[idx * 2] = wx;
          this.baseGridXZ[idx * 2 + 1] = wz;
        }
      }

      const posArr = new Float32Array(vertCount * 3);
      const colArr = new Float32Array(vertCount * 3);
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
      const surfGeom = new THREE.BufferGeometry();
      this.terrainPosAttr = new THREE.BufferAttribute(posArr, 3);
      this.terrainColAttr = new THREE.BufferAttribute(colArr, 3);
      this.terrainPosAttr.setUsage(THREE.DynamicDrawUsage);
      this.terrainColAttr.setUsage(THREE.DynamicDrawUsage);
      surfGeom.setAttribute('position', this.terrainPosAttr);
      surfGeom.setAttribute('color', this.terrainColAttr);
      surfGeom.setIndex(indices);

      this.terrainMesh = new THREE.Mesh(
        surfGeom,
        new THREE.MeshBasicMaterial({
          vertexColors: true,
          transparent: true,
          opacity: 0.15,
          side: THREE.DoubleSide,
          depthWrite: false,
        }),
      );

      // Subsample wireframe lines every 2 cells so 41x41 terrain stays crisp 20x20 vector drafting mesh
      const pairs: number[] = [];
      const stride = 2;
      for (let r = 0; r < res; r += stride) {
        for (let c = 0; c < res - 1; c++) {
          pairs.push(r * res + c, r * res + c + 1);
        }
      }
      for (let c = 0; c < res; c += stride) {
        for (let r = 0; r < res - 1; r++) {
          pairs.push(r * res + c, (r + 1) * res + c);
        }
      }
      this.terrainWirePairs = new Int32Array(pairs);
      const wireGeom = new THREE.BufferGeometry();
      this.terrainWirePosAttr = new THREE.BufferAttribute(new Float32Array(pairs.length * 3), 3);
      this.terrainWireColAttr = new THREE.BufferAttribute(new Float32Array(pairs.length * 3), 3);
      this.terrainWirePosAttr.setUsage(THREE.DynamicDrawUsage);
      this.terrainWireColAttr.setUsage(THREE.DynamicDrawUsage);
      wireGeom.setAttribute('position', this.terrainWirePosAttr);
      wireGeom.setAttribute('color', this.terrainWireColAttr);

      this.terrainWire = new THREE.LineSegments(
        wireGeom,
        new THREE.LineBasicMaterial({
          vertexColors: true,
          transparent: true,
          opacity: 0.48,
        }),
      );

      this.terrainGroup.add(this.terrainMesh, this.terrainWire);
      this.currHeights = payload.worldHeights.slice();
    }

    this.targetHeights = payload.worldHeights.slice();
    if (!this.currHeights) {
      this.currHeights = payload.worldHeights.slice();
    }
    this.syncTerrainGeometry();
  }

  private syncTerrainGeometry(): void {
    if (
      !this.baseGridXZ ||
      !this.currHeights ||
      !this.terrainPosAttr ||
      !this.terrainColAttr ||
      !this.terrainWirePosAttr ||
      !this.terrainWireColAttr ||
      !this.terrainWirePairs
    ) {
      return;
    }

    const tau = this.currReliefMorph;
    const posArr = this.terrainPosAttr.array as Float32Array;
    const colArr = this.terrainColAttr.array as Float32Array;
    const count = this.currHeights.length;
    const span = Math.max(0.1, SURFACE_MAX_WORLD_Y - SURFACE_BASE_Y);

    for (let i = 0; i < count; i++) {
      const wx = this.baseGridXZ[i * 2];
      const wz = this.baseGridXZ[i * 2 + 1];
      const fullY = this.currHeights[i];
      const wy = (1 - tau) * SURFACE_BASE_Y + tau * fullY;
      posArr[i * 3] = wx;
      posArr[i * 3 + 1] = wy;
      posArr[i * 3 + 2] = wz;

      const t = Math.max(0, Math.min(1, (fullY - SURFACE_BASE_Y) / span));
      if (t < 0.45) {
        this.tmpColor.copy(PALETTE.phosphor).lerp(PALETTE.frame, t / 0.45);
      } else {
        this.tmpColor.copy(PALETTE.frame).lerp(PALETTE.amber, (t - 0.45) / 0.55);
      }
      colArr[i * 3] = this.tmpColor.r;
      colArr[i * 3 + 1] = this.tmpColor.g;
      colArr[i * 3 + 2] = this.tmpColor.b;
    }
    this.terrainPosAttr.needsUpdate = true;
    this.terrainColAttr.needsUpdate = true;

    const wirePos = this.terrainWirePosAttr.array as Float32Array;
    const wireCol = this.terrainWireColAttr.array as Float32Array;
    const pairs = this.terrainWirePairs;
    for (let p = 0; p < pairs.length; p++) {
      const v3 = pairs[p] * 3;
      const o3 = p * 3;
      wirePos[o3] = posArr[v3];
      wirePos[o3 + 1] = posArr[v3 + 1];
      wirePos[o3 + 2] = posArr[v3 + 2];
      wireCol[o3] = colArr[v3];
      wireCol[o3 + 1] = colArr[v3 + 1];
      wireCol[o3 + 2] = colArr[v3 + 2];
    }
    this.terrainWirePosAttr.needsUpdate = true;
    this.terrainWireColAttr.needsUpdate = true;
  }

  private rebuildFloorContours(payload: LossLandscapePayload): void {
    clearGroupChildren(this.contourGroup);
    if (!this.baseGridXZ) return;

    const res = payload.gridWidth;
    const levels = 7;
    const segPts: number[] = [];
    const lo = SURFACE_BASE_Y + 0.14;
    const hi = SURFACE_MAX_WORLD_Y - 0.25;

    for (let lv = 0; lv < levels; lv++) {
      const thresh = lo + ((hi - lo) * lv) / Math.max(1, levels - 1);
      extractIsoLevelSegments(this.baseGridXZ, payload.worldHeights, res, res, thresh, 0.032, segPts);
    }

    if (segPts.length >= 6) {
      const geom = new THREE.BufferGeometry();
      geom.setAttribute('position', new THREE.Float32BufferAttribute(segPts, 3));
      this.contourGroup.add(
        new THREE.LineSegments(
          geom,
          new THREE.LineBasicMaterial({
            color: PALETTE.frame,
            transparent: true,
            opacity: 0.42,
          }),
        ),
      );
    }
  }

  private rebuildTrailsAndHandles(payload: LossLandscapePayload): void {
    clearGroupChildren(this.trailsGroup);
    clearGroupChildren(this.handlesGroup);
    this.startHandleGroup = null;

    const tau = this.currReliefMorph;

    // 1. A marker on every minimum the surface has. The staircase has no point minimum, so it
    //    gets one marker on its terrace with no mistakes.
    const marks =
      payload.minima.length > 0
        ? payload.minima.map((m) => ({ w1: m.w1, w2: m.w2, label: m.lowest ? '⊕ MIN' : '⊕ LOCAL MIN' }))
        : [{ w1: payload.minW1, w2: payload.minW2, label: '⊕ MIN' }];
    for (const mark of marks) {
      const [minLocX, minLocZ] = weightToWorldXZ(mark.w1, mark.w2);
      const minWX = TERRAIN_CENTER_X + minLocX;
      const minWY =
        (1 - tau) * SURFACE_BASE_Y + tau * this.sampleCurrHeightAtLocal(minLocX, minLocZ) + 0.05;
      const minBox = new THREE.BoxGeometry(0.32, 0.08, 0.32);
      const minEdges = new THREE.EdgesGeometry(minBox);
      minBox.dispose();
      const minMarker = new THREE.LineSegments(
        minEdges,
        new THREE.LineBasicMaterial({ color: PALETTE.phosphor }),
      );
      minMarker.name = 'loss-minimum-marker';
      minMarker.position.set(minWX, minWY, minLocZ);
      const minLabel = createTextSprite(mark.label, PALETTE.phosphor, 0.2);
      minLabel.position.set(minWX, minWY + 0.26, minLocZ);
      this.handlesGroup.add(minMarker, minLabel);
    }

    // 2. Draggable start-weight diamond handle (`◆ DRAG w`)
    const [stLocX, stLocZ] = weightToWorldXZ(this.startW1, this.startW2);
    const stWX = TERRAIN_CENTER_X + stLocX;
    const stSurfaceY = this.sampleCurrHeightAtLocal(stLocX, stLocZ);
    const stWY = (1 - tau) * SURFACE_BASE_Y + tau * stSurfaceY + 0.09;
    this.startHandlePos.set(stWX, stWY, stLocZ);

    if (tau > 0.05) {
      const dropGeom = new THREE.BufferGeometry();
      dropGeom.setAttribute(
        'position',
        new THREE.Float32BufferAttribute([stWX, 0.03, stLocZ, stWX, stWY, stLocZ], 3),
      );
      const dropLine = new THREE.Line(
        dropGeom,
        new THREE.LineDashedMaterial({
          color: PALETTE.magenta,
          transparent: true,
          opacity: 0.55,
          dashSize: 0.16,
          gapSize: 0.12,
        }),
      );
      dropLine.computeLineDistances();
      this.handlesGroup.add(dropLine);
    }

    const startGroup = new THREE.Group();
    startGroup.position.copy(this.startHandlePos);
    const diamond = new THREE.Mesh(
      new THREE.BoxGeometry(0.24, 0.24, 0.24),
      new THREE.MeshBasicMaterial({ color: PALETTE.magenta }),
    );
    diamond.rotation.set(Math.PI / 5, Math.PI / 4, 0);
    const cageBox = new THREE.BoxGeometry(0.4, 0.4, 0.4);
    const cageEdges = new THREE.EdgesGeometry(cageBox);
    cageBox.dispose();
    const cage = new THREE.LineSegments(
      cageEdges,
      new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
    );
    const dragLabel = createTextSprite(
      payload.racers.length > 1 ? '◆ DROP START' : '◆ DRAG (w₁,w₂)',
      PALETTE.cyan,
      0.21,
    );
    dragLabel.position.set(0, 0.42, 0);
    startGroup.add(diamond, cage, dragLabel);
    this.startHandleGroup = startGroup;
    this.handlesGroup.add(startGroup);
    this.syncHandleScale();

    // 3. Racer trajectories, current balls & downhill gradient arrow
    for (let rIdx = 0; rIdx < payload.racers.length; rIdx++) {
      const r = payload.racers[rIdx];
      const col = colorForKey(r.colorKey);
      const ptCount = Math.floor(r.trail3D.length / 3);

      if (ptCount >= 2) {
        const morphedPts = new Float32Array(ptCount * 3);
        const floorPts = new Float32Array(ptCount * 3);
        for (let i = 0; i < ptCount; i++) {
          const wx = TERRAIN_CENTER_X + r.trail3D[i * 3];
          const wz = r.trail3D[i * 3 + 2];
          const wy = (1 - tau) * r.trail2D[i * 3 + 1] + tau * r.trail3D[i * 3 + 1];
          morphedPts[i * 3] = wx;
          morphedPts[i * 3 + 1] = wy;
          morphedPts[i * 3 + 2] = wz;

          floorPts[i * 3] = wx;
          floorPts[i * 3 + 1] = 0.04;
          floorPts[i * 3 + 2] = wz;
        }

        const ribbonGeom = new THREE.BufferGeometry();
        ribbonGeom.setAttribute('position', new THREE.BufferAttribute(morphedPts, 3));
        this.trailsGroup.add(
          new THREE.Line(ribbonGeom, new THREE.LineBasicMaterial({ color: col })),
        );

        if (tau > 0.12) {
          const shadowGeom = new THREE.BufferGeometry();
          shadowGeom.setAttribute('position', new THREE.BufferAttribute(floorPts, 3));
          this.trailsGroup.add(
            new THREE.Line(
              shadowGeom,
              new THREE.LineBasicMaterial({ color: col, transparent: true, opacity: 0.32 }),
            ),
          );
        }
      }

      // Current racer head marker
      const [curLocX, curLocZ] = weightToWorldXZ(r.w1, r.w2);
      const curWX = TERRAIN_CENTER_X + curLocX;
      const curWY =
        (1 - tau) * SURFACE_BASE_Y + tau * this.sampleCurrHeightAtLocal(curLocX, curLocZ) + 0.11;

      const head = new THREE.Mesh(
        new THREE.BoxGeometry(0.2, 0.2, 0.2),
        new THREE.MeshBasicMaterial({ color: col }),
      );
      head.position.set(curWX, curWY, curLocZ);
      this.trailsGroup.add(head);

      if (payload.racers.length > 1 || payload.step > 0) {
        const tag = createTextSprite(r.label, col, 0.19);
        tag.position.set(curWX, curWY + 0.28 + (rIdx % 2) * 0.18, curLocZ);
        this.trailsGroup.add(tag);
      }

      // Downhill tangent gradient vector `-∇L` on primary racer (`rIdx === 0`)
      if (rIdx === 0 && r.gradNorm > 1e-3 && !r.diverged) {
        const arrowLen = Math.min(1.15, 0.32 + r.gradNorm * 0.18);
        const dirW1 = -r.gradW1 / r.gradNorm;
        const dirW2 = -r.gradW2 / r.gradNorm;
        const [tipLocX, tipLocZ] = weightToWorldXZ(
          r.w1 + dirW1 * arrowLen * 0.55,
          r.w2 + dirW2 * arrowLen * 0.55,
        );
        const tipWX = TERRAIN_CENTER_X + tipLocX;
        const tipWY =
          (1 - tau) * SURFACE_BASE_Y + tau * this.sampleCurrHeightAtLocal(tipLocX, tipLocZ) + 0.11;

        const gGeom = new THREE.BufferGeometry();
        gGeom.setAttribute(
          'position',
          new THREE.Float32BufferAttribute([curWX, curWY, curLocZ, tipWX, tipWY, tipLocZ], 3),
        );
        this.trailsGroup.add(
          new THREE.Line(gGeom, new THREE.LineBasicMaterial({ color: PALETTE.phosphor })),
        );
      }
    }
  }

  private rebuildCoupledDataPlate(payload: LossLandscapePayload): void {
    clearGroupChildren(this.dataLiveGroup);
    const samples: readonly CoupledDataSample[] = payload.coupledSamples;
    if (samples.length === 0) return;

    const toPlateXZ = (x: number, yVal: number): readonly [number, number] => {
      const clampedY = Math.max(-2.2, Math.min(2.2, yVal));
      const px = DATA_PLATE_CENTER_X + (x / 1.75) * (DATA_PLATE_HALF_W * 0.86);
      const pz = -(clampedY / 2.2) * (DATA_PLATE_HALF_Z * 0.84);
      return [px, pz];
    };

    // 1. Live predicted model line across x in [-1.6, 1.6]
    const linePts: number[] = [];
    const segs = payload.landscape === 'step-staircase' ? 28 : 2;
    for (let s = 0; s <= segs; s++) {
      const x = -1.6 + (3.2 * s) / segs;
      const rawY = payload.primaryW1 * x + payload.primaryW2;
      const predY =
        payload.landscape === 'step-staircase' ? Math.round(rawY * 2) / 2 : rawY;
      const [px, pz] = toPlateXZ(x, predY);
      linePts.push(px, 0.06, pz);
    }
    const fitGeom = new THREE.BufferGeometry();
    fitGeom.setAttribute('position', new THREE.Float32BufferAttribute(linePts, 3));
    this.dataLiveGroup.add(
      new THREE.Line(fitGeom, new THREE.LineBasicMaterial({ color: PALETTE.cyan })),
    );

    // 2. Ground-truth data cubes + amber residual error bars
    const resBarPts: number[] = [];
    const ptMesh = new THREE.InstancedMesh(
      new THREE.BoxGeometry(0.15, 0.12, 0.15),
      new THREE.MeshBasicMaterial({ color: PALETTE.phosphor }),
      samples.length,
    );
    const mat4 = new THREE.Matrix4();

    for (let i = 0; i < samples.length; i++) {
      const s = samples[i];
      const [tx, tz] = toPlateXZ(s.x, s.targetY);
      const [px, pz] = toPlateXZ(s.x, s.predictedY);
      mat4.makeTranslation(tx, 0.08, tz);
      ptMesh.setMatrixAt(i, mat4);
      resBarPts.push(tx, 0.055, tz, px, 0.055, pz);
    }
    ptMesh.instanceMatrix.needsUpdate = true;
    this.dataLiveGroup.add(ptMesh);

    if (resBarPts.length >= 6) {
      const resGeom = new THREE.BufferGeometry();
      resGeom.setAttribute('position', new THREE.Float32BufferAttribute(resBarPts, 3));
      this.dataLiveGroup.add(
        new THREE.LineSegments(
          resGeom,
          new THREE.LineBasicMaterial({ color: PALETTE.amber, transparent: true, opacity: 0.85 }),
        ),
      );
    }
  }

  private sampleCurrHeightAtLocal(localX: number, localZ: number): number {
    if (!this.currHeights || this.gridRes < 2) return SURFACE_BASE_Y;
    const res = this.gridRes;
    const u = Math.max(
      0,
      Math.min(res - 1.001, ((localX + SURFACE_WORLD_HALF) / (2 * SURFACE_WORLD_HALF)) * (res - 1)),
    );
    const v = Math.max(
      0,
      Math.min(res - 1.001, ((localZ + SURFACE_WORLD_HALF) / (2 * SURFACE_WORLD_HALF)) * (res - 1)),
    );
    const c0 = Math.floor(u);
    const r0 = Math.floor(v);
    const fu = u - c0;
    const fv = v - r0;
    const h00 = this.currHeights[r0 * res + c0];
    const h10 = this.currHeights[r0 * res + c0 + 1];
    const h01 = this.currHeights[(r0 + 1) * res + c0];
    const h11 = this.currHeights[(r0 + 1) * res + c0 + 1];
    const top = h00 + (h10 - h00) * fu;
    const bot = h01 + (h11 - h01) * fu;
    return top + (bot - top) * fv;
  }

  /**
   * Intersects a pointer ray directly against the live morphed 3D terrain heightfield
   * via 28-step ray march + 4-step bisection, falling back to `dragFallbackY`.
   */
  private intersectRayWithTerrain(ray: THREE.Ray): readonly [number, number] | null {
    const tau = this.currReliefMorph;
    if (tau > 0.08 && ray.direction.y < -0.06 && this.currHeights) {
      const tTop = Math.max(0, (SURFACE_MAX_WORLD_Y + 0.6 - ray.origin.y) / ray.direction.y);
      const tBot = (SURFACE_BASE_Y - 0.1 - ray.origin.y) / ray.direction.y;
      if (tBot > tTop) {
        const steps = 28;
        let prevT = tTop;
        for (let s = 1; s <= steps; s++) {
          const t = tTop + ((tBot - tTop) * s) / steps;
          const rx = ray.origin.x + t * ray.direction.x;
          const ry = ray.origin.y + t * ray.direction.y;
          const rz = ray.origin.z + t * ray.direction.z;
          const locX = rx - TERRAIN_CENTER_X;
          if (
            Math.abs(locX) <= SURFACE_WORLD_HALF * 1.08 &&
            Math.abs(rz) <= SURFACE_WORLD_HALF * 1.08
          ) {
            const surfY =
              (1 - tau) * SURFACE_BASE_Y + tau * this.sampleCurrHeightAtLocal(locX, rz);
            if (ry <= surfY) {
              let lo = prevT;
              let hi = t;
              for (let b = 0; b < 4; b++) {
                const mid = 0.5 * (lo + hi);
                const mx = ray.origin.x + mid * ray.direction.x;
                const my = ray.origin.y + mid * ray.direction.y;
                const mz = ray.origin.z + mid * ray.direction.z;
                const msY =
                  (1 - tau) * SURFACE_BASE_Y +
                  tau * this.sampleCurrHeightAtLocal(mx - TERRAIN_CENTER_X, mz);
                if (my <= msY) hi = mid;
                else lo = mid;
              }
              const hitT = 0.5 * (lo + hi);
              return [
                ray.origin.x + hitT * ray.direction.x,
                ray.origin.z + hitT * ray.direction.z,
              ];
            }
          }
          prevT = t;
        }
      }
    }
    return intersectHorizontalPlane(ray, this.dragFallbackY);
  }

  private syncHandleScale(): void {
    if (!this.startHandleGroup) return;
    const active = this.activeHandle === 'start-weight' || this.hoveredHandle === 'start-weight';
    this.startHandleGroup.scale.setScalar(active ? 1.3 : 1.0);
  }
}

function clearGroupChildren(group: THREE.Group): void {
  while (group.children.length > 0) {
    disposeObject(group.children[0]);
  }
}

function colorForKey(key: PaletteColorKey): THREE.Color {
  return PALETTE[key] ?? PALETTE.amber;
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

function extractIsoLevelSegments(
  gridXZ: Float32Array,
  heights: Float32Array,
  width: number,
  depth: number,
  level: number,
  y: number,
  out: number[],
): void {
  const interp = (iA: number, iB: number): readonly [number, number] => {
    const va = heights[iA] - level;
    const vb = heights[iB] - level;
    const denom = Math.abs(va - vb);
    const t = denom > 1e-6 ? Math.max(0, Math.min(1, va / (va - vb))) : 0.5;
    return [
      gridXZ[iA * 2] + t * (gridXZ[iB * 2] - gridXZ[iA * 2]),
      gridXZ[iA * 2 + 1] + t * (gridXZ[iB * 2 + 1] - gridXZ[iA * 2 + 1]),
    ];
  };

  for (let r = 0; r < depth - 1; r++) {
    for (let c = 0; c < width - 1; c++) {
      const i00 = r * width + c;
      const i10 = i00 + 1;
      const i01 = (r + 1) * width + c;
      const i11 = i01 + 1;

      const b00 = heights[i00] >= level ? 1 : 0;
      const b10 = heights[i10] >= level ? 1 : 0;
      const b11 = heights[i11] >= level ? 1 : 0;
      const b01 = heights[i01] >= level ? 1 : 0;
      const mask = b00 | (b10 << 1) | (b11 << 2) | (b01 << 3);
      if (mask === 0 || mask === 15) continue;

      const pts: (readonly [number, number])[] = [];
      if (b00 !== b10) pts.push(interp(i00, i10));
      if (b10 !== b11) pts.push(interp(i10, i11));
      if (b11 !== b01) pts.push(interp(i11, i01));
      if (b01 !== b00) pts.push(interp(i01, i00));

      if (pts.length === 2) {
        out.push(pts[0][0], y, pts[0][1], pts[1][0], y, pts[1][1]);
      } else if (pts.length === 4) {
        out.push(
          pts[0][0], y, pts[0][1], pts[1][0], y, pts[1][1],
          pts[2][0], y, pts[2][1], pts[3][0], y, pts[3][1],
        );
      }
    }
  }
}

/** How many times steeper the ravine is across its floor than along it (the same everywhere on it). */
function ravineSteepness(): number {
  const [low, high] = curvatureAt('ravine', 0, 0);
  return Math.round(high / low);
}
