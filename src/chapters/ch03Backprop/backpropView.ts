import * as THREE from 'three';
import { disposeObject } from '../../scene/dispose';
import { PALETTE } from '../../scene/palette';
import {
  createDynamicTextSprite,
  createTextSprite,
  type DynamicTextSprite,
} from '../../scene/textSprite';
import type { PipelineBounds, ViewOptions, VisualizationSceneHandle } from '../../scene/types';
import {
  DEEP_LAYER_COUNT,
  XOR_GRID_MAX,
  XOR_GRID_MIN,
  XOR_GRID_RES,
  XOR_SAMPLES,
  type BackpropEdgeId,
  type BackpropNodeId,
  type BackpropPayload,
} from './backpropEngine';
import { deepBanner } from './backpropHints';

export type ShallowHandleMode = 'weights' | 'drive' | 'none';

export interface BackpropViewOptions {
  readonly onGraphHover?: (id: string | null, clientX: number, clientY: number) => void;
  readonly onGraphClick?: (id: string | null, clientX: number, clientY: number) => void;
  readonly onWeightHandleDrag?: (edgeId: 'w11' | 'v1', value: number) => void;
  readonly onDriveHandleDrag?: (drive: number) => void;
}

const NODE_Y = 1.48;
const FWD_RAIL_Y = 1.32;
const BWD_RAIL_Y = 1.66;
const LOSS_BASE_Y = 0.08;
const LOSS_MAX_H = 3.2;

export const SHALLOW_NODE_POS: Readonly<Record<BackpropNodeId, THREE.Vector3>> = {
  x1: new THREE.Vector3(-4.65, NODE_Y, -1.55),
  x2: new THREE.Vector3(-4.65, NODE_Y, 1.55),
  h1: new THREE.Vector3(-2.05, NODE_Y, -1.55),
  h2: new THREE.Vector3(-2.05, NODE_Y, 1.55),
  yhat: new THREE.Vector3(0.45, NODE_Y, 0),
  loss: new THREE.Vector3(2.45, NODE_Y, 0),
};

export const XOR_PLATE_CENTER_X = 4.85;
export const XOR_PLATE_CENTER_Z = 0.0;
export const XOR_PLATE_HALF = 1.32;

export const DEEP_STATION_X: readonly number[] = [-4.6, -3.0, -1.4, 0.2, 1.8, 3.4];
const DEEP_LOSS_X = 4.95;
/** Half the length of a floor pad (1.95 wide), and how far off its long axis a click still lands on it. */
const CORNER_PAD_HALF_LENGTH = 0.85;
const CORNER_PAD_PICK_RADIUS = 0.3;
const DEEP_NODE_Z = -0.55;
const DEEP_BAR_Z = 0.78;
const DEEP_NODE_Y = 1.15;
const DEEP_SKIP_APEX_Y = 2.48;

export const SCOPE_CENTER = new THREE.Vector3(-2.05, 2.95, -2.55);
const SCOPE_W = 2.3;
const SCOPE_H = 1.25;
const SCOPE_SAMPLES = 41;

export const VERNIER_SPECS = {
  'weight:w11': { x: -3.35, z: -2.05, minY: 0.45, maxY: 2.35, minVal: -1.5, maxVal: 1.5, label: 'DRAG w₁₁', color: PALETTE.magenta },
  'weight:v1': { x: -0.8, z: -1.55, minY: 0.45, maxY: 2.35, minVal: -1.5, maxVal: 1.5, label: 'DRAG v₁', color: PALETTE.magenta },
  'drive:z1': { x: -2.05, z: -2.38, minY: 0.45, maxY: 2.45, minVal: -2.0, maxVal: 3.5, label: 'DRIVE z₁', color: PALETTE.cyan },
} as const;
type VernierId = keyof typeof VERNIER_SPECS;

interface VernierVisual {
  readonly id: VernierId;
  readonly group: THREE.Group;
  readonly thumbGroup: THREE.Group;
  readonly hitPos: THREE.Vector3;
  readonly spec: (typeof VERNIER_SPECS)[VernierId];
}

export function xorToPlateXZ(x1: number, x2: number): readonly [number, number] {
  const span = XOR_GRID_MAX - XOR_GRID_MIN;
  const u = (x1 - XOR_GRID_MIN) / span;
  const v = (x2 - XOR_GRID_MIN) / span;
  return [
    XOR_PLATE_CENTER_X + (u - 0.5) * 2 * XOR_PLATE_HALF,
    XOR_PLATE_CENTER_Z - (v - 0.5) * 2 * XOR_PLATE_HALF,
  ];
}

const EDGE_DEFS: readonly {
  readonly id: BackpropEdgeId;
  readonly from: BackpropNodeId;
  readonly to: BackpropNodeId;
  readonly labelOffsetY: number;
  readonly labelT: number;
}[] = [
  { id: 'w11', from: 'x1', to: 'h1', labelOffsetY: 0.44, labelT: 0.5 },
  { id: 'w12', from: 'x2', to: 'h1', labelOffsetY: 0.44, labelT: 0.34 },
  { id: 'w21', from: 'x1', to: 'h2', labelOffsetY: -0.34, labelT: 0.34 },
  { id: 'w22', from: 'x2', to: 'h2', labelOffsetY: -0.34, labelT: 0.5 },
  { id: 'v1', from: 'h1', to: 'yhat', labelOffsetY: 0.46, labelT: 0.52 },
  { id: 'v2', from: 'h2', to: 'yhat', labelOffsetY: -0.36, labelT: 0.52 },
];

const ALL_NODE_IDS: readonly BackpropNodeId[] = ['x1', 'x2', 'h1', 'h2', 'yhat', 'loss'];
const ALL_EDGE_IDS: readonly BackpropEdgeId[] = ['w11', 'w12', 'w21', 'w22', 'v1', 'v2'];

interface NodeVisual {
  readonly id: BackpropNodeId;
  readonly group: THREE.Group;
  readonly fillMat: THREE.MeshBasicMaterial;
  readonly wireMat: THREE.LineBasicMaterial;
  readonly coreMesh: THREE.Mesh | null;
  readonly labelSprite: DynamicTextSprite;
  readonly slopeSprite: DynamicTextSprite;
  readonly hitCenter: THREE.Vector3;
  readonly hitRadius: number;
  lastTopText: string;
  lastBotText: string;
  targetCoreScale: number;
  currCoreScale: number;
}

interface EdgeVisual {
  readonly id: BackpropEdgeId;
  readonly from: BackpropNodeId;
  readonly to: BackpropNodeId;
  readonly fwdStart: THREE.Vector3;
  readonly fwdEnd: THREE.Vector3;
  readonly bwdStart: THREE.Vector3;
  readonly bwdEnd: THREE.Vector3;
  readonly fwdLineMat: THREE.LineBasicMaterial;
  readonly bwdLineMat: THREE.LineBasicMaterial;
  readonly fwdPulse: THREE.Mesh;
  readonly fwdPulseMat: THREE.MeshBasicMaterial;
  readonly bwdPulse: THREE.Mesh;
  readonly bwdPulseMat: THREE.MeshBasicMaterial;
  readonly badge: DynamicTextSprite;
  lastBadgeText: string;
  fwdPhase: number;
  bwdPhase: number;
  targetFwdMag: number;
  currFwdMag: number;
  targetBwdMag: number;
  currBwdMag: number;
  fwdPositive: boolean;
}

interface CornerPadVisual {
  readonly frameMat: THREE.LineBasicMaterial;
  readonly fillMat: THREE.MeshBasicMaterial;
  readonly label: DynamicTextSprite;
  /** The pad's long axis, for picking. */
  readonly hitStart: THREE.Vector3;
  readonly hitEnd: THREE.Vector3;
  lastText: string;
}

interface PlateCornerVisual {
  readonly fillMat: THREE.MeshBasicMaterial;
  readonly frameMat: THREE.LineBasicMaterial;
  readonly hitCenter: THREE.Vector3;
}

interface DeepStationVisual {
  readonly index: number;
  readonly x: number;
  readonly actMesh: THREE.Mesh;
  readonly actFillMat: THREE.MeshBasicMaterial;
  readonly actWire: THREE.LineSegments;
  readonly actWireMat: THREE.LineBasicMaterial;
  readonly normCollar: THREE.LineSegments;
  readonly barMesh: THREE.Mesh;
  readonly barFillMat: THREE.MeshBasicMaterial;
  readonly barWire: THREE.LineSegments;
  readonly barWireMat: THREE.LineBasicMaterial;
  readonly topLabel: DynamicTextSprite;
  readonly gradLabel: DynamicTextSprite;
  readonly nodeHitCenter: THREE.Vector3;
  readonly barHitCenter: THREE.Vector3;
  readonly skipArchGroup: THREE.Group;
  readonly skipCurvePoints: THREE.Vector3[];
  readonly skipPulse: THREE.Mesh;
  readonly skipApexCenter: THREE.Vector3;
  lastTopText: string;
  lastGradText: string;
  targetActH: number;
  currActH: number;
  targetBarH: number;
  currBarH: number;
  skipPhase: number;
  targetBwdMag: number;
  currBwdMag: number;
  status: 'frozen' | 'healthy' | 'exploding';
}

interface DeepLinkVisual {
  readonly fwdStart: THREE.Vector3;
  readonly fwdEnd: THREE.Vector3;
  readonly bwdStart: THREE.Vector3;
  readonly bwdEnd: THREE.Vector3;
  readonly fwdMat: THREE.LineBasicMaterial;
  readonly bwdMat: THREE.LineBasicMaterial;
  readonly fwdPulse: THREE.Mesh;
  readonly bwdPulse: THREE.Mesh;
  readonly bwdPulseMat: THREE.MeshBasicMaterial;
  fwdPhase: number;
  bwdPhase: number;
  targetBwdMag: number;
  currBwdMag: number;
}

function clamp01(v: number): number {
  return Math.max(0, Math.min(1, v));
}

function samplePolyline(points: readonly THREE.Vector3[], t: number, out: THREE.Vector3): void {
  const n = points.length - 1;
  if (n <= 0) {
    out.copy(points[0]);
    return;
  }
  const f = clamp01(t) * n;
  const idx = Math.min(n - 1, Math.floor(f));
  const local = f - idx;
  out.lerpVectors(points[idx], points[idx + 1], local);
}

/**
 * 3D CAD computational-graph visualization for Chapter 03 (`DWG-003 // BACKPROPAGATION`):
 * - Shallow mode (Beats 01–04): 2-2-1 graph + coupled 2D XOR Decision Plate + 2-phase wave choreography
 * - Deep mode (Beats 05–06): 6-layer chain + 3D Gradient Skyline + overhead +x residual skip highways
 * - Unlit CAD primitives only; zero GPU allocations in `update(dt)`.
 */
export class BackpropView implements VisualizationSceneHandle {
  readonly kind = 'network' as const;
  readonly root = new THREE.Group();

  private readonly chromeGroup = new THREE.Group();
  private readonly shallowGroup = new THREE.Group();
  private readonly deepGroup = new THREE.Group();

  private readonly nodesGroup = new THREE.Group();
  private readonly edgesGroup = new THREE.Group();
  private readonly pulsesGroup = new THREE.Group();
  private readonly badgesGroup = new THREE.Group();
  private readonly cornersGroup = new THREE.Group();
  private readonly plateGroup = new THREE.Group();
  private readonly scopeGroup = new THREE.Group();
  private readonly handlesGroup = new THREE.Group();

  private readonly deepEdgesGroup = new THREE.Group();
  private readonly deepPulsesGroup = new THREE.Group();
  private readonly deepBadgesGroup = new THREE.Group();

  private readonly topBanner: DynamicTextSprite;
  private readonly bottomBanner: DynamicTextSprite;
  private readonly onGraphHover: BackpropViewOptions['onGraphHover'] | null;
  private readonly onGraphClick: BackpropViewOptions['onGraphClick'] | null;
  private readonly onWeightHandleDrag: BackpropViewOptions['onWeightHandleDrag'] | null;
  private readonly onDriveHandleDrag: BackpropViewOptions['onDriveHandleDrag'] | null;

  private readonly nodeVisuals = new Map<BackpropNodeId, NodeVisual>();
  private readonly edgeVisuals = new Map<BackpropEdgeId, EdgeVisual>();
  private readonly cornerPads: CornerPadVisual[] = [];
  private readonly plateCorners: PlateCornerVisual[] = [];
  private readonly verniers = new Map<VernierId, VernierVisual>();
  private readonly deepStations: DeepStationVisual[] = [];
  private readonly deepLinks: DeepLinkVisual[] = [];

  private handleMode: ShallowHandleMode = 'weights';
  private hoveredHandle: string | null = null;
  private activeHandle: string | null = null;

  // Activation-tangent scope dynamic buffers
  private scopeCurvePos: THREE.BufferAttribute | null = null;
  private scopeLastAct: string | null = null;
  private scopePointMesh: THREE.Mesh | null = null;
  private scopeTangentPos: THREE.BufferAttribute | null = null;
  private scopeTangentMat: THREE.LineBasicMaterial | null = null;

  // Shallow plate dynamic buffers
  private plateColAttr: THREE.BufferAttribute | null = null;
  private hingeLine1: THREE.Line | null = null;
  private hingePos1: THREE.BufferAttribute | null = null;
  private hingeLine2: THREE.Line | null = null;
  private hingePos2: THREE.BufferAttribute | null = null;
  private plateBracket: THREE.LineSegments | null = null;

  // Shallow loss rail & tower
  private lossRailFwdMat: THREE.LineBasicMaterial | null = null;
  private lossRailBwdMat: THREE.LineBasicMaterial | null = null;
  private lossFwdPulse: THREE.Mesh | null = null;
  private lossBwdPulse: THREE.Mesh | null = null;
  private lossBwdPulseMat: THREE.MeshBasicMaterial | null = null;
  private lossTowerMesh: THREE.Mesh | null = null;
  private lossTowerWire: THREE.LineSegments | null = null;
  private lossFwdPhase = 0;
  private lossBwdPhase = 0;
  private targetLossH = 0.6;
  private currLossH = 0.6;
  private targetLossBwdMag = 0.5;
  private currLossBwdMag = 0.5;

  // Deep loss tower
  private deepLossMesh: THREE.Mesh | null = null;
  private deepLossWire: THREE.LineSegments | null = null;
  private deepLossLabel: DynamicTextSprite | null = null;
  private lastDeepLossText = '';
  private targetDeepLossH = 0.4;
  private currDeepLossH = 0.4;

  // 2-phase wave choreography
  private waveElapsed = -1;
  private waveDuration = 2.0;

  private latestPayload: BackpropPayload | null = null;
  private hoveredId: string | null = null;
  private emphasisKey: string | null = null;
  private showLinks = true;
  private showPulses = true;
  private elapsed = 0;

  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly tmpColor = new THREE.Color();
  private readonly tmpPlane = new THREE.Plane();
  private readonly tmpPlaneNormal = new THREE.Vector3();
  private readonly tmpPlaneAnchor = new THREE.Vector3();
  private readonly tmpHitPoint = new THREE.Vector3();
  private readonly lossFwdStart = new THREE.Vector3(SHALLOW_NODE_POS.yhat.x + 0.5, FWD_RAIL_Y, 0);
  private readonly lossFwdEnd = new THREE.Vector3(SHALLOW_NODE_POS.loss.x - 0.42, FWD_RAIL_Y, 0);
  private readonly lossBwdStart = new THREE.Vector3(SHALLOW_NODE_POS.loss.x - 0.42, BWD_RAIL_Y, 0);
  private readonly lossBwdEnd = new THREE.Vector3(SHALLOW_NODE_POS.yhat.x + 0.5, BWD_RAIL_Y, 0);

  constructor(options: BackpropViewOptions = {}) {
    this.onGraphHover = options.onGraphHover ?? null;
    this.onGraphClick = options.onGraphClick ?? null;
    this.onWeightHandleDrag = options.onWeightHandleDrag ?? null;
    this.onDriveHandleDrag = options.onDriveHandleDrag ?? null;

    this.root.name = 'backprop-view';
    this.chromeGroup.name = 'backprop-chrome';
    this.shallowGroup.name = 'backprop-shallow';
    this.deepGroup.name = 'backprop-deep';
    this.nodesGroup.name = 'backprop-nodes';
    this.edgesGroup.name = 'backprop-edges';
    this.pulsesGroup.name = 'backprop-pulses';
    this.badgesGroup.name = 'backprop-badges';
    this.cornersGroup.name = 'backprop-corners';
    this.plateGroup.name = 'backprop-xor-plate';
    this.scopeGroup.name = 'backprop-scope';
    this.handlesGroup.name = 'backprop-handles';

    this.topBanner = createDynamicTextSprite({
      widthPx: 1024,
      heightPx: 68,
      worldHeight: 0.34,
      fontPx: 32,
    });
    this.topBanner.sprite.position.set(0.35, 0.14, -3.28);

    this.bottomBanner = createDynamicTextSprite({
      widthPx: 1024,
      heightPx: 64,
      worldHeight: 0.29,
      fontPx: 29,
    });
    this.bottomBanner.sprite.position.set(0.35, 0.14, 3.62);

    this.chromeGroup.add(this.topBanner.sprite, this.bottomBanner.sprite);

    this.buildShallowChrome();
    this.buildNodes();
    this.buildEdges();
    this.buildCornerPads();
    this.buildXorDecisionPlate();
    this.buildActivationScope();
    this.buildVernierHandles();
    this.shallowGroup.add(
      this.edgesGroup,
      this.nodesGroup,
      this.pulsesGroup,
      this.badgesGroup,
      this.cornersGroup,
      this.plateGroup,
      this.scopeGroup,
      this.handlesGroup,
    );

    this.buildDeepChain();
    this.deepGroup.visible = false;

    this.root.add(this.chromeGroup, this.shallowGroup, this.deepGroup);
  }

  getBounds(): PipelineBounds {
    return { minX: -5.5, maxX: 6.45, minZ: -3.8, maxZ: 3.9, maxY: 4.5 };
  }

  getFootprint() {
    return { widthX: 11.95, depthZ: 7.7, heightY: 4.5 };
  }

  setHandleMode(mode: ShallowHandleMode): void {
    this.handleMode = mode;
    this.syncVernierVisibility();
  }

  pickHandle(ray: THREE.Ray): string | null {
    if (this.latestPayload?.mode === 'deep-chain' || this.handleMode === 'none') return null;
    const ids: VernierId[] =
      this.handleMode === 'weights' ? ['weight:w11', 'weight:v1'] : ['drive:z1'];
    let bestId: string | null = null;
    let bestDistSq = 0.42 * 0.42;
    for (const id of ids) {
      const v = this.verniers.get(id);
      if (!v) continue;
      const dSq = ray.distanceSqToPoint(v.hitPos);
      if (dSq <= bestDistSq) {
        bestDistSq = dSq;
        bestId = id;
      }
    }
    return bestId;
  }

  setHoveredHandle(handleId: string | null): void {
    if (this.hoveredHandle === handleId) return;
    this.hoveredHandle = handleId;
    this.syncVernierScales();
  }

  dragHandle(handleId: string, ray: THREE.Ray): void {
    const v = this.verniers.get(handleId as VernierId);
    if (!v) return;
    this.activeHandle = handleId;
    const nx = ray.origin.x - v.spec.x;
    const nz = ray.origin.z - v.spec.z;
    const len = Math.hypot(nx, nz);
    if (len < 1e-4) {
      this.tmpPlaneNormal.set(0, 0, 1);
    } else {
      this.tmpPlaneNormal.set(nx / len, 0, nz / len);
    }
    this.tmpPlaneAnchor.set(v.spec.x, 0, v.spec.z);
    this.tmpPlane.setFromNormalAndCoplanarPoint(this.tmpPlaneNormal, this.tmpPlaneAnchor);
    if (!ray.intersectPlane(this.tmpPlane, this.tmpHitPoint)) return;

    const t = clamp01((this.tmpHitPoint.y - v.spec.minY) / (v.spec.maxY - v.spec.minY));
    const val = v.spec.minVal + t * (v.spec.maxVal - v.spec.minVal);
    if (handleId === 'weight:w11') {
      this.onWeightHandleDrag?.('w11', val);
    } else if (handleId === 'weight:v1') {
      this.onWeightHandleDrag?.('v1', val);
    } else if (handleId === 'drive:z1') {
      this.onDriveHandleDrag?.(val);
    }
    this.syncVernierScales();
  }

  endDragHandle(): void {
    this.activeHandle = null;
    this.syncVernierScales();
  }

  triggerWave(durationSec = 2.0): void {
    this.waveDuration = Math.max(0.25, durationSec);
    this.waveElapsed = 0;
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') {
      this.showLinks = Boolean(value);
      this.edgesGroup.visible = this.showLinks;
      this.deepEdgesGroup.visible = this.showLinks;
    } else if (key === 'pulses') {
      this.showPulses = Boolean(value);
      this.pulsesGroup.visible = this.showPulses;
      this.badgesGroup.visible = this.showPulses;
      this.deepPulsesGroup.visible = this.showPulses;
      this.deepBadgesGroup.visible = this.showPulses;
    }
  }

  setEmphasis(sceneKey: string | null): void {
    if (this.emphasisKey === sceneKey) return;
    this.emphasisKey = sceneKey;
    this.syncVisualStates();
  }

  pickInspectable(ray: THREE.Ray): string | null {
    if (this.latestPayload?.mode === 'deep-chain') {
      let bestId: string | null = null;
      let bestDistSq = Infinity;

      if (this.latestPayload.skipConnections) {
        for (const st of this.deepStations) {
          const dSq = ray.distanceSqToPoint(st.skipApexCenter);
          if (dSq <= 0.55 * 0.55 && dSq < bestDistSq) {
            bestDistSq = dSq;
            bestId = `deep:skip${st.index}`;
          }
        }
        if (bestId !== null) return bestId;
      }

      for (const st of this.deepStations) {
        const dNode = ray.distanceSqToPoint(st.nodeHitCenter);
        const dBar = ray.distanceSqToPoint(st.barHitCenter);
        const d = Math.min(dNode, dBar);
        if (d <= 0.78 * 0.78 && d < bestDistSq) {
          bestDistSq = d;
          bestId = `deep:L${st.index}`;
        }
      }
      return bestId;
    }

    let bestId: string | null = null;
    let bestDistSq = Infinity;

    for (const nv of this.nodeVisuals.values()) {
      const distSq = ray.distanceSqToPoint(nv.hitCenter);
      if (distSq <= nv.hitRadius * nv.hitRadius && distSq < bestDistSq) {
        bestDistSq = distSq;
        bestId = `node:${nv.id}`;
      }
    }
    if (bestId !== null) return bestId;

    for (let i = 0; i < this.plateCorners.length; i++) {
      const distSq = ray.distanceSqToPoint(this.plateCorners[i].hitCenter);
      if (distSq <= 0.36 * 0.36 && distSq < bestDistSq) {
        bestDistSq = distSq;
        bestId = `corner:${i}`;
      }
    }
    if (bestId !== null) return bestId;

    // The floor pads name the same four corners as the plate, and pick the same way.
    for (let i = 0; i < this.cornerPads.length; i++) {
      const pad = this.cornerPads[i];
      const distSq = ray.distanceSqToSegment(pad.hitStart, pad.hitEnd, this.tmpVecA, this.tmpVecB);
      if (distSq <= CORNER_PAD_PICK_RADIUS * CORNER_PAD_PICK_RADIUS && distSq < bestDistSq) {
        bestDistSq = distSq;
        bestId = `corner:${i}`;
      }
    }
    if (bestId !== null) return bestId;

    if (ray.distanceSqToPoint(SCOPE_CENTER) <= 0.85 * 0.85) {
      return 'scope:f1';
    }

    const edgeTolSq = 0.34 * 0.34;
    for (const ev of this.edgeVisuals.values()) {
      const dFwd = ray.distanceSqToSegment(ev.fwdStart, ev.fwdEnd, this.tmpVecA, this.tmpVecB);
      const dBwd = ray.distanceSqToSegment(ev.bwdStart, ev.bwdEnd, this.tmpVecA, this.tmpVecB);
      const d = Math.min(dFwd, dBwd);
      if (d <= edgeTolSq && d < bestDistSq) {
        bestDistSq = d;
        bestId = `edge:${ev.id}`;
      }
    }
    return bestId;
  }

  onInspectableHover(id: string | null, clientX: number, clientY: number): void {
    if (this.hoveredId !== id) {
      this.hoveredId = id;
      this.syncVisualStates();
    }
    this.onGraphHover?.(id, clientX, clientY);
  }

  onInspectableClick(id: string | null, clientX: number, clientY: number): void {
    this.onGraphClick?.(id, clientX, clientY);
  }

  apply(payload: BackpropPayload): void {
    const snapImmediate = payload.step === 0;
    this.latestPayload = payload;

    const isDeep = payload.mode === 'deep-chain';
    this.shallowGroup.visible = !isDeep;
    this.deepGroup.visible = isDeep;

    if (isDeep) {
      this.applyDeepPayload(payload, snapImmediate);
    } else {
      this.applyShallowPayload(payload, snapImmediate);
    }

    this.syncVisualStates();
    this.syncDynamicGeometry();
  }

  clearTransient(): void {
    this.hoveredId = null;
    this.emphasisKey = null;
    this.waveElapsed = -1;
    this.syncVisualStates();
  }

  update(dt: number): void {
    this.elapsed += dt;
    const snap = dt >= 0.2;
    const alpha = snap ? 1 : 1 - Math.exp(-12 * Math.max(0, dt));
    const stepDt = Math.max(0, Math.min(dt, 0.1));

    if (this.latestPayload?.mode === 'deep-chain') {
      this.updateDeep(alpha, stepDt);
    } else {
      this.updateShallow(alpha, stepDt, snap);
    }

    this.syncDynamicGeometry();
  }

  dispose(): void {
    disposeObject(this.root);
    this.nodeVisuals.clear();
    this.edgeVisuals.clear();
    this.verniers.clear();
    this.cornerPads.length = 0;
    this.plateCorners.length = 0;
    this.deepStations.length = 0;
    this.deepLinks.length = 0;
    this.scopeCurvePos = null;
    this.scopeLastAct = null;
    this.scopePointMesh = null;
    this.scopeTangentPos = null;
    this.scopeTangentMat = null;
    this.plateColAttr = null;
    this.hingeLine1 = null;
    this.hingePos1 = null;
    this.hingeLine2 = null;
    this.hingePos2 = null;
    this.plateBracket = null;
    this.lossRailFwdMat = null;
    this.lossRailBwdMat = null;
    this.lossFwdPulse = null;
    this.lossBwdPulse = null;
    this.lossBwdPulseMat = null;
    this.lossTowerMesh = null;
    this.lossTowerWire = null;
    this.deepLossMesh = null;
    this.deepLossWire = null;
    this.deepLossLabel = null;
    this.latestPayload = null;
  }

  private applyShallowPayload(payload: BackpropPayload, snapImmediate: boolean): void {
    const modeTag = payload.mode === 'xor-batch' ? 'XOR BATCH' : 'SINGLE CORNER';
    const actTag = payload.activation === 'tanh' ? 'TANH' : 'RELU';
    this.topBanner.setText(
      `DWG-003 // ${modeTag} · ${actTag} · FORWARD (PHOSPHOR) vs BACKWARD (MAGENTA)`,
      payload.h1Saturated ? PALETTE.amber : PALETTE.cyan,
    );

    if (payload.h1Saturated) {
      const why =
        payload.activation === 'tanh'
          ? 'h₁ SATURATED (tanh′ ≈ 0) — BACKWARD BLAME CHOKED!'
          : 'h₁ DEAD RELU (z₁ ≤ 0) — BACKWARD BLAME = 0!';
      this.bottomBanner.setText(why, PALETTE.amber);
    } else if (payload.mode === 'xor-batch') {
      const pct = Math.round(payload.batchAccuracy * 100);
      this.bottomBanner.setText(
        `XOR ACCURACY ${pct}% · MEAN LOSS ${payload.batchLoss.toFixed(4)} · CLICK ANY NODE, EDGE, OR CORNER`,
        payload.converged ? PALETTE.phosphor : PALETTE.cyan,
      );
    } else {
      this.bottomBanner.setText(
        `CORNER LOSS ${payload.loss.toFixed(4)} · HOVER/CLICK GRAPH OR 2D XOR PLATE`,
        PALETTE.frame,
      );
    }

    for (const id of ALL_NODE_IDS) {
      const nv = this.nodeVisuals.get(id)!;
      const node = payload.nodes[id];
      const topText =
        id === 'loss'
          ? `L = ${node.value.toFixed(3)}`
          : `${node.label} = ${node.value >= 0 ? '+' : ''}${node.value.toFixed(2)}`;
      if (topText !== nv.lastTopText) {
        nv.lastTopText = topText;
        nv.labelSprite.setText(
          topText,
          node.saturated ? PALETTE.amber : id === 'loss' ? PALETTE.amber : PALETTE.phosphor,
        );
      }

      let botText = '';
      let botColor = PALETTE.cyan;
      if (id === 'x1' || id === 'x2') {
        botText = 'INPUT';
        botColor = PALETTE.frame;
      } else if (id === 'loss') {
        botText = `∂L/∂ŷ ${node.downstreamGrad >= 0 ? '+' : ''}${node.downstreamGrad.toFixed(2)}`;
        botColor = PALETTE.magenta;
      } else if (node.saturated) {
        botText = payload.activation === 'tanh' ? `SAT ′=${node.localSlope.toFixed(2)}` : 'DEAD ′=0';
        botColor = PALETTE.amber;
      } else {
        botText = `′=${node.localSlope.toFixed(2)}  δ=${node.downstreamGrad >= 0 ? '+' : ''}${node.downstreamGrad.toFixed(2)}`;
        botColor = PALETTE.magenta;
      }
      if (botText !== nv.lastBotText) {
        nv.lastBotText = botText;
        nv.slopeSprite.setText(botText, botColor);
      }

      const normVal =
        id === 'loss' ? Math.min(1, node.value * 2.2) : Math.min(1, Math.abs(node.value));
      nv.targetCoreScale = Math.max(0.08, normVal);
      if (snapImmediate) nv.currCoreScale = nv.targetCoreScale;
    }

    this.targetLossH = Math.max(0.18, Math.min(LOSS_MAX_H, payload.loss * 5.2 + 0.16));
    this.targetLossBwdMag = Math.min(1, Math.abs(payload.nodes.loss.downstreamGrad) * 1.4);
    if (snapImmediate) {
      this.currLossH = this.targetLossH;
      this.currLossBwdMag = this.targetLossBwdMag;
    }

    for (const id of ALL_EDGE_IDS) {
      const ev = this.edgeVisuals.get(id)!;
      const edge = payload.edges[id];
      const badgeText = `${edge.label}=${edge.weight >= 0 ? '+' : ''}${edge.weight.toFixed(2)}  ∇=${edge.grad >= 0 ? '+' : ''}${edge.grad.toFixed(2)}`;
      if (badgeText !== ev.lastBadgeText) {
        ev.lastBadgeText = badgeText;
        const magNorm = Math.abs(edge.grad) / Math.max(0.05, payload.maxAbsGrad);
        ev.badge.setText(
          badgeText,
          magNorm < 0.08 ? PALETTE.frame : edge.grad >= 0 ? PALETTE.magenta : PALETTE.cyan,
        );
      }
      ev.fwdPositive = edge.forwardSignal >= 0;
      ev.targetFwdMag = Math.min(1, Math.abs(edge.forwardSignal) * 1.15);
      ev.targetBwdMag =
        Math.abs(edge.grad) < 0.002
          ? 0
          : Math.min(1, Math.abs(edge.grad) / Math.max(0.08, payload.maxAbsGrad));
      if (snapImmediate) {
        ev.currFwdMag = ev.targetFwdMag;
        ev.currBwdMag = ev.targetBwdMag;
      }
    }

    for (let i = 0; i < payload.corners.length && i < this.cornerPads.length; i++) {
      const c = payload.corners[i];
      const pad = this.cornerPads[i];
      const selected = i === payload.selectedSample;
      const col = c.correct ? PALETTE.phosphor : PALETTE.amber;
      pad.frameMat.color.copy(selected ? PALETTE.cyan : col);
      pad.frameMat.opacity = selected ? 1.0 : 0.6;
      pad.fillMat.color.copy(col);
      pad.fillMat.opacity = selected ? 0.28 : 0.1;
      const txt = `${c.label}  ŷ=${c.predictedY.toFixed(2)}${c.correct ? ' ✓' : ' ✗'}`;
      if (txt !== pad.lastText) {
        pad.lastText = txt;
        pad.label.setText(txt, selected ? PALETTE.cyan : col);
      }
    }

    if (this.plateColAttr) {
      const probs = payload.xorGridProbs;
      const arr = this.plateColAttr.array as Float32Array;
      for (let i = 0; i < probs.length; i++) {
        const pr = probs[i];
        if (Math.abs(pr - 0.5) < 0.09) {
          this.tmpColor.copy(PALETTE.cyan);
        } else if (pr >= 0.5) {
          this.tmpColor.copy(PALETTE.dim).lerp(PALETTE.amber, 0.25 + (pr - 0.5) * 1.4);
        } else {
          this.tmpColor.copy(PALETTE.dim).lerp(PALETTE.phosphor, 0.25 + (0.5 - pr) * 1.4);
        }
        arr[i * 3] = this.tmpColor.r;
        arr[i * 3 + 1] = this.tmpColor.g;
        arr[i * 3 + 2] = this.tmpColor.b;
      }
      this.plateColAttr.needsUpdate = true;
    }

    const h1 = payload.xorHingeLines.find((h) => h.id === 'h1');
    if (this.hingeLine1 && this.hingePos1) {
      if (h1) {
        const [ax, az] = xorToPlateXZ(h1.x1, h1.y1);
        const [bx, bz] = xorToPlateXZ(h1.x2, h1.y2);
        this.hingePos1.setXYZ(0, ax, 0.075, az);
        this.hingePos1.setXYZ(1, bx, 0.075, bz);
        this.hingePos1.needsUpdate = true;
        this.hingeLine1.computeLineDistances();
        this.hingeLine1.visible = true;
      } else {
        this.hingeLine1.visible = false;
      }
    }

    const h2 = payload.xorHingeLines.find((h) => h.id === 'h2');
    if (this.hingeLine2 && this.hingePos2) {
      if (h2) {
        const [ax, az] = xorToPlateXZ(h2.x1, h2.y1);
        const [bx, bz] = xorToPlateXZ(h2.x2, h2.y2);
        this.hingePos2.setXYZ(0, ax, 0.08, az);
        this.hingePos2.setXYZ(1, bx, 0.08, bz);
        this.hingePos2.needsUpdate = true;
        this.hingeLine2.computeLineDistances();
        this.hingeLine2.visible = true;
      } else {
        this.hingeLine2.visible = false;
      }
    }

    for (let i = 0; i < payload.corners.length && i < this.plateCorners.length; i++) {
      const c = payload.corners[i];
      const pc = this.plateCorners[i];
      const col = c.correct ? PALETTE.phosphor : PALETTE.amber;
      pc.fillMat.color.copy(col);
      pc.frameMat.color.copy(i === payload.selectedSample ? PALETTE.cyan : col);
      if (i === payload.selectedSample && this.plateBracket) {
        this.plateBracket.position.set(pc.hitCenter.x, 0.14, pc.hitCenter.z);
      }
    }

    // Update 3D Vernier thumb positions
    this.positionVernier('weight:w11', payload.edges.w11.weight);
    this.positionVernier('weight:v1', payload.edges.v1.weight);
    this.positionVernier('drive:z1', payload.saturationDrive);
    this.syncVernierVisibility();

    // Update Activation & Tangent-Slope Scope for h1
    this.updateActivationScope(payload);
  }

  private applyDeepPayload(payload: BackpropPayload, snapImmediate: boolean): void {
    const skipTag = payload.skipConnections ? 'RESIDUAL +x SKIP ON' : 'PLAIN CHAIN (NO SKIPS)';
    const normTag = payload.layerNorm ? ' · PRE-NORM ON' : '';
    const clipTag = payload.clipGradients ? ' · CLIP ∇≤1.0' : '';
    this.topBanner.setText(
      `DWG-003 // 6-LAYER ${payload.deepActivation.toUpperCase()} (${payload.deepWeightScale.toFixed(2)}×) · ${skipTag}${normTag}${clipTag}`,
      payload.skipConnections ? PALETTE.phosphor : PALETTE.cyan,
    );

    const banner = deepBanner(payload);
    this.bottomBanner.setText(
      banner.text,
      banner.tone === 'alarm' ? PALETTE.amber : banner.tone === 'trained' ? PALETTE.phosphor : PALETTE.magenta,
    );

    for (let l = 0; l < this.deepStations.length && l < payload.deepLayers.length; l++) {
      const st = this.deepStations[l];
      const layer = payload.deepLayers[l];
      st.status = layer.status;
      st.skipArchGroup.visible = payload.skipConnections;
      st.normCollar.visible = payload.layerNorm;
      st.targetActH = Math.max(
        0.14,
        Math.min(3.5, Math.log10(1 + layer.actNorm * 3.5) * 1.9),
      );
      st.targetBarH = Math.max(
        0.1,
        Math.min(3.5, Math.log10(1 + layer.effectiveWeightGradNorm * 18) * 2.1),
      );
      st.targetBwdMag = Math.min(1, Math.log10(1 + layer.upstreamGradNorm * 10) * 0.85);
      if (snapImmediate) {
        st.currActH = st.targetActH;
        st.currBarH = st.targetBarH;
        st.currBwdMag = st.targetBwdMag;
      }

      const actCol = layer.actBlowup ? PALETTE.amber : PALETTE.phosphor;
      st.actFillMat.color.copy(actCol);
      st.actFillMat.opacity = layer.actBlowup ? 0.34 : 0.18;
      st.actWireMat.color.copy(actCol);
      const tText =
        layer.actNorm >= 100
          ? `L${l + 1} ‖a‖${Math.round(layer.actNorm)}`
          : `L${l + 1} ‖a‖${layer.actNorm.toFixed(1)}`;
      if (tText !== st.lastTopText) {
        st.lastTopText = tText;
        st.topLabel.setText(tText, actCol);
      }

      const barCol =
        layer.status === 'frozen'
          ? PALETTE.cyan
          : layer.status === 'exploding'
            ? PALETTE.amber
            : PALETTE.magenta;
      st.barFillMat.color.copy(barCol);
      st.barFillMat.opacity = layer.status === 'frozen' ? 0.14 : 0.34;
      st.barWireMat.color.copy(barCol);

      const gText =
        layer.status === 'frozen'
          ? 'FROZEN'
          : layer.status === 'exploding'
            ? `EXPL ${layer.effectiveWeightGradNorm.toFixed(1)}`
            : `∇ ${layer.effectiveWeightGradNorm.toFixed(3)}`;
      if (gText !== st.lastGradText) {
        st.lastGradText = gText;
        st.gradLabel.setText(gText, barCol);
      }
    }

    for (let l = 0; l < this.deepLinks.length; l++) {
      const link = this.deepLinks[l];
      // Link l runs from layer l + 1 back to layer l: it carries the blame arriving at layer l's output.
      const layer = payload.deepLayers[l];
      if (!layer) continue;
      link.targetBwdMag = Math.min(1, Math.log10(1 + layer.upstreamGradNorm * 10) * 0.85);
      if (snapImmediate) link.currBwdMag = link.targetBwdMag;
    }

    this.targetDeepLossH = Math.max(0.18, Math.min(LOSS_MAX_H, payload.deepLoss * 2.8 + 0.18));
    if (snapImmediate) this.currDeepLossH = this.targetDeepLossH;
    const lossText = `L=${payload.deepLoss.toFixed(3)}`;
    if (lossText !== this.lastDeepLossText && this.deepLossLabel) {
      this.lastDeepLossText = lossText;
      this.deepLossLabel.setText(lossText, payload.deepRanAway ? PALETTE.amber : PALETTE.cyan);
    }
  }

  private updateShallow(alpha: number, stepDt: number, snap: boolean): void {
    this.currLossH += (this.targetLossH - this.currLossH) * alpha;
    this.currLossBwdMag += (this.targetLossBwdMag - this.currLossBwdMag) * alpha;

    for (const nv of this.nodeVisuals.values()) {
      nv.currCoreScale += (nv.targetCoreScale - nv.currCoreScale) * alpha;
    }

    const pass = this.latestPayload?.passMode ?? 'both';
    const fwdActive = pass === 'both' || pass === 'forward';
    const bwdActive = pass === 'both' || pass === 'backward';

    let waveU = -1;
    if (this.waveElapsed >= 0) {
      if (snap) {
        this.waveElapsed = -1;
      } else {
        this.waveElapsed += stepDt;
        waveU = this.waveElapsed / this.waveDuration;
        if (waveU >= 1) {
          this.waveElapsed = -1;
          waveU = -1;
        }
      }
    }

    for (const ev of this.edgeVisuals.values()) {
      ev.currFwdMag += (ev.targetFwdMag - ev.currFwdMag) * alpha;
      ev.currBwdMag += (ev.targetBwdMag - ev.currBwdMag) * alpha;

      const isInputEdge = ev.from === 'x1' || ev.from === 'x2';

      if (waveU >= 0) {
        const fwdWin = isInputEdge ? [0, 0.22] : [0.2, 0.42];
        const bwdWin = isInputEdge ? [0.8, 1.0] : [0.66, 0.82];
        const fT = (waveU - fwdWin[0]) / (fwdWin[1] - fwdWin[0]);
        const bT = (waveU - bwdWin[0]) / (bwdWin[1] - bwdWin[0]);
        const showF = fT >= 0 && fT <= 1;
        const showB = bT >= 0 && bT <= 1 && ev.currBwdMag > 0.025;
        ev.fwdPulse.position.lerpVectors(ev.fwdStart, ev.fwdEnd, clamp01(fT));
        ev.fwdPulse.visible = this.showPulses && showF;
        ev.fwdPulse.scale.setScalar(1.55);
        ev.bwdPulse.position.lerpVectors(ev.bwdEnd, ev.bwdStart, clamp01(bT));
        ev.bwdPulse.visible = this.showPulses && showB;
        ev.bwdPulse.scale.setScalar(1.6 * Math.max(0.45, ev.currBwdMag));
        ev.bwdPulseMat.opacity = Math.min(1, 0.4 + ev.currBwdMag * 0.6);
      } else {
        ev.fwdPhase = (ev.fwdPhase + stepDt * (0.42 + ev.currFwdMag * 0.55)) % 1;
        ev.bwdPhase = (ev.bwdPhase + stepDt * (0.35 + ev.currBwdMag * 0.72)) % 1;
        ev.fwdPulse.position.lerpVectors(ev.fwdStart, ev.fwdEnd, ev.fwdPhase);
        ev.fwdPulse.visible = this.showPulses && fwdActive && ev.currFwdMag > 0.04;
        ev.fwdPulse.scale.setScalar(0.65 + ev.currFwdMag * 0.75);
        ev.bwdPulse.position.lerpVectors(ev.bwdEnd, ev.bwdStart, ev.bwdPhase);
        ev.bwdPulse.visible = this.showPulses && bwdActive && ev.currBwdMag > 0.025;
        ev.bwdPulse.scale.setScalar(0.5 + ev.currBwdMag * 1.15);
        ev.bwdPulseMat.opacity = Math.min(1, 0.2 + ev.currBwdMag * 0.8);
      }
    }

    if (this.lossFwdPulse && this.lossBwdPulse && this.lossBwdPulseMat) {
      if (waveU >= 0) {
        const lfT = (waveU - 0.36) / 0.1;
        const lbT = (waveU - 0.56) / 0.12;
        this.lossFwdPulse.position.lerpVectors(this.lossFwdStart, this.lossFwdEnd, clamp01(lfT));
        this.lossFwdPulse.visible = this.showPulses && lfT >= 0 && lfT <= 1;
        this.lossBwdPulse.position.lerpVectors(this.lossBwdStart, this.lossBwdEnd, clamp01(lbT));
        this.lossBwdPulse.visible = this.showPulses && lbT >= 0 && lbT <= 1;
        this.lossBwdPulseMat.opacity = 1.0;
        if (this.lossTowerWire) {
          const mat = this.lossTowerWire.material as THREE.LineBasicMaterial;
          mat.color.copy(waveU >= 0.46 && waveU <= 0.56 ? PALETTE.magenta : PALETTE.amber);
        }
      } else {
        this.lossFwdPhase = (this.lossFwdPhase + stepDt * 0.65) % 1;
        this.lossBwdPhase = (this.lossBwdPhase + stepDt * (0.4 + this.currLossBwdMag * 0.75)) % 1;
        this.lossFwdPulse.position.lerpVectors(this.lossFwdStart, this.lossFwdEnd, this.lossFwdPhase);
        this.lossFwdPulse.visible = this.showPulses && fwdActive;
        this.lossBwdPulse.position.lerpVectors(this.lossBwdStart, this.lossBwdEnd, this.lossBwdPhase);
        this.lossBwdPulse.visible = this.showPulses && bwdActive && this.currLossBwdMag > 0.02;
        this.lossBwdPulseMat.opacity = Math.min(1, 0.25 + this.currLossBwdMag * 0.75);
        if (this.lossTowerWire) {
          const mat = this.lossTowerWire.material as THREE.LineBasicMaterial;
          mat.color.copy(PALETTE.amber);
        }
      }
    }
  }

  private updateDeep(alpha: number, stepDt: number): void {
    this.currDeepLossH += (this.targetDeepLossH - this.currDeepLossH) * alpha;
    const skipOn = Boolean(this.latestPayload?.skipConnections);

    for (const st of this.deepStations) {
      st.currActH += (st.targetActH - st.currActH) * alpha;
      st.currBarH += (st.targetBarH - st.currBarH) * alpha;
      st.currBwdMag += (st.targetBwdMag - st.currBwdMag) * alpha;
      st.skipPhase = (st.skipPhase + stepDt * 0.55) % 1;
      samplePolyline(st.skipCurvePoints, 1 - st.skipPhase, st.skipPulse.position);
      st.skipPulse.visible = this.showPulses && skipOn;
    }

    for (const link of this.deepLinks) {
      link.currBwdMag += (link.targetBwdMag - link.currBwdMag) * alpha;
      link.fwdPhase = (link.fwdPhase + stepDt * 0.55) % 1;
      link.bwdPhase = (link.bwdPhase + stepDt * (0.3 + link.currBwdMag * 0.72)) % 1;
      link.fwdPulse.position.lerpVectors(link.fwdStart, link.fwdEnd, link.fwdPhase);
      link.fwdPulse.visible = this.showPulses;
      link.bwdPulse.position.lerpVectors(link.bwdEnd, link.bwdStart, link.bwdPhase);
      link.bwdPulse.visible = this.showPulses && link.currBwdMag > 0.04;
      link.bwdPulseMat.opacity = Math.min(1, 0.2 + link.currBwdMag * 0.8);
    }
  }

  private syncDynamicGeometry(): void {
    for (const nv of this.nodeVisuals.values()) {
      if (nv.coreMesh) {
        nv.coreMesh.scale.set(1, Math.max(0.06, nv.currCoreScale), 1);
      }
    }
    if (this.lossTowerMesh && this.lossTowerWire) {
      const h = Math.max(0.12, this.currLossH);
      this.lossTowerMesh.scale.set(1, h, 1);
      this.lossTowerMesh.position.y = LOSS_BASE_Y + h * 0.5;
      this.lossTowerWire.scale.set(1, h, 1);
      this.lossTowerWire.position.y = LOSS_BASE_Y + h * 0.5;
    }
    for (const st of this.deepStations) {
      const ah = Math.max(0.14, st.currActH);
      st.actMesh.scale.set(1, ah, 1);
      st.actMesh.position.y = LOSS_BASE_Y + ah * 0.5;
      st.actWire.scale.set(1, ah, 1);
      st.actWire.position.y = LOSS_BASE_Y + ah * 0.5;
      st.topLabel.sprite.position.set(st.x, LOSS_BASE_Y + ah + 0.28, DEEP_NODE_Z);
      const bh = Math.max(0.1, st.currBarH);
      st.barMesh.scale.set(1, bh, 1);
      st.barMesh.position.y = LOSS_BASE_Y + bh * 0.5;
      st.barWire.scale.set(1, bh, 1);
      st.barWire.position.y = LOSS_BASE_Y + bh * 0.5;
      st.gradLabel.sprite.position.set(st.x, LOSS_BASE_Y + bh + 0.26, DEEP_BAR_Z);
    }
    if (this.deepLossMesh && this.deepLossWire) {
      const h = Math.max(0.14, this.currDeepLossH);
      this.deepLossMesh.scale.set(1, h, 1);
      this.deepLossMesh.position.y = LOSS_BASE_Y + h * 0.5;
      this.deepLossWire.scale.set(1, h, 1);
      this.deepLossWire.position.y = LOSS_BASE_Y + h * 0.5;
    }
  }

  private syncVisualStates(): void {
    const pass = this.latestPayload?.passMode ?? 'both';
    const fwdMode = pass === 'both' || pass === 'forward';
    const bwdMode = pass === 'both' || pass === 'backward';
    const activeKey = this.hoveredId ?? this.emphasisKey;

    for (const nv of this.nodeVisuals.values()) {
      const node = this.latestPayload?.nodes[nv.id];
      const selfId = `node:${nv.id}`;
      const match =
        activeKey === null ||
        activeKey === selfId ||
        (activeKey === 'loss-node' && nv.id === 'loss') ||
        (activeKey === 'output-slope' && nv.id === 'yhat') ||
        (activeKey === 'hidden-slope' && (nv.id === 'h1' || nv.id === 'h2'));
      const satColor = node?.saturated
        ? PALETTE.amber
        : nv.id === 'loss'
          ? PALETTE.amber
          : nv.id === 'yhat'
            ? PALETTE.cyan
            : PALETTE.phosphor;
      nv.wireMat.color.copy(activeKey === selfId ? PALETTE.cyan : satColor);
      nv.wireMat.opacity = match ? (activeKey === selfId ? 1.0 : 0.85) : 0.28;
      nv.fillMat.opacity = match ? (activeKey === selfId ? 0.28 : 0.12) : 0.04;
    }

    for (const ev of this.edgeVisuals.values()) {
      const selfId = `edge:${ev.id}`;
      const isHiddenEdge = ev.from === 'x1' || ev.from === 'x2';
      const match =
        activeKey === null ||
        activeKey === selfId ||
        activeKey === 'fwd-pass' ||
        activeKey === 'bwd-pass' ||
        (activeKey === 'hidden-weights' && isHiddenEdge) ||
        (activeKey === 'hidden-slope' &&
          (ev.to === 'h1' || ev.to === 'h2' || ev.from === 'h1' || ev.from === 'h2')) ||
        (activeKey === 'output-slope' && ev.to === 'yhat');

      const fwdEmph =
        activeKey === 'fwd-pass' || activeKey === selfId || activeKey === 'hidden-weights';
      const bwdEmph =
        activeKey === 'bwd-pass' ||
        activeKey === selfId ||
        activeKey === 'hidden-slope' ||
        activeKey === 'output-slope';

      ev.fwdLineMat.color.copy(ev.fwdPositive ? PALETTE.phosphor : PALETTE.amber);
      ev.fwdLineMat.opacity = !fwdMode ? 0.12 : fwdEmph ? 0.92 : match ? 0.5 : 0.16;
      ev.fwdPulseMat.color.copy(ev.fwdPositive ? PALETTE.phosphor : PALETTE.amber);

      ev.bwdLineMat.color.copy(activeKey === selfId ? PALETTE.cyan : PALETTE.magenta);
      const gradAlive = ev.targetBwdMag > 0.025;
      ev.bwdLineMat.opacity = !bwdMode
        ? 0.1
        : !gradAlive
          ? 0.14
          : bwdEmph
            ? 0.95
            : match
              ? 0.42 + ev.targetBwdMag * 0.45
              : 0.12;
    }

    if (this.lossRailFwdMat) {
      this.lossRailFwdMat.opacity = fwdMode
        ? activeKey === 'fwd-pass' || activeKey === 'loss-node'
          ? 0.95
          : 0.55
        : 0.14;
    }
    if (this.lossRailBwdMat) {
      this.lossRailBwdMat.opacity = bwdMode
        ? activeKey === 'bwd-pass' || activeKey === 'loss-node'
          ? 0.95
          : 0.72
        : 0.14;
    }

    for (const st of this.deepStations) {
      const isActive = activeKey === `deep:L${st.index}` || activeKey === `deep:skip${st.index}`;
      const match =
        activeKey === null ||
        isActive ||
        (activeKey === 'deep-skip' && this.latestPayload?.skipConnections) ||
        activeKey === 'deep-skyline';
      const blowup = this.latestPayload?.deepLayers[st.index - 1]?.actBlowup;
      st.actWireMat.color.copy(isActive ? PALETTE.cyan : blowup ? PALETTE.amber : PALETTE.phosphor);
      st.actWireMat.opacity = match ? 0.92 : 0.25;
      st.barWireMat.opacity = match ? 0.95 : 0.3;
    }
  }

  private buildShallowChrome(): void {
    const plateGeom = new THREE.BoxGeometry(8.6, 0.04, 5.2);
    const plateEdges = new THREE.EdgesGeometry(plateGeom);
    plateGeom.dispose();
    const plate = new THREE.LineSegments(
      plateEdges,
      new THREE.LineBasicMaterial({ color: PALETTE.frame, transparent: true, opacity: 0.45 }),
    );
    plate.position.set(-1.1, 0.02, 0.0);
    this.shallowGroup.add(plate);

    const colHeaders: readonly { x: number; text: string; color: THREE.Color }[] = [
      { x: -4.65, text: 'INPUT x', color: PALETTE.frame },
      { x: -2.05, text: 'HIDDEN h', color: PALETTE.phosphor },
      { x: 0.45, text: 'OUTPUT ŷ', color: PALETTE.cyan },
      { x: 2.45, text: 'LOSS L', color: PALETTE.amber },
    ];
    for (const col of colHeaders) {
      const sprite = createTextSprite(col.text, col.color, 0.22);
      sprite.position.set(col.x, 0.09, -2.35);
      this.shallowGroup.add(sprite);
    }
  }

  private buildNodes(): void {
    for (const id of ALL_NODE_IDS) {
      const pos = SHALLOW_NODE_POS[id];
      const group = new THREE.Group();
      group.position.copy(pos);

      const isLoss = id === 'loss';
      const fillMat = new THREE.MeshBasicMaterial({
        color: isLoss ? PALETTE.amber : id === 'yhat' ? PALETTE.cyan : PALETTE.phosphor,
        transparent: true,
        opacity: 0.12,
        depthWrite: false,
      });
      const wireMat = new THREE.LineBasicMaterial({
        color: isLoss ? PALETTE.amber : id === 'yhat' ? PALETTE.cyan : PALETTE.phosphor,
        transparent: true,
        opacity: 0.85,
      });

      let coreMesh: THREE.Mesh | null = null;
      if (!isLoss) {
        const boxGeom = new THREE.BoxGeometry(0.88, 0.66, 0.88);
        const mesh = new THREE.Mesh(boxGeom, fillMat);
        const frame = new THREE.LineSegments(new THREE.EdgesGeometry(boxGeom), wireMat);
        group.add(mesh, frame);

        coreMesh = new THREE.Mesh(
          new THREE.BoxGeometry(0.38, 0.54, 0.38),
          new THREE.MeshBasicMaterial({
            color: id === 'yhat' ? PALETTE.cyan : PALETTE.phosphor,
            transparent: true,
            opacity: 0.45,
            depthWrite: false,
          }),
        );
        group.add(coreMesh);
      } else {
        const towerGeom = new THREE.BoxGeometry(0.62, 1, 0.62);
        this.lossTowerMesh = new THREE.Mesh(towerGeom, fillMat);
        this.lossTowerWire = new THREE.LineSegments(new THREE.EdgesGeometry(towerGeom), wireMat);
        this.lossTowerMesh.position.set(pos.x, LOSS_BASE_Y + 0.5, pos.z);
        this.lossTowerWire.position.set(pos.x, LOSS_BASE_Y + 0.5, pos.z);
        this.nodesGroup.add(this.lossTowerMesh, this.lossTowerWire);
      }

      const dropGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(pos.x, 0.03, pos.z),
        new THREE.Vector3(pos.x, isLoss ? 0.08 : pos.y - 0.33, pos.z),
      ]);
      this.nodesGroup.add(
        new THREE.Line(
          dropGeom,
          new THREE.LineBasicMaterial({ color: PALETTE.dim, transparent: true, opacity: 0.8 }),
        ),
      );

      const labelSprite = createDynamicTextSprite({
        widthPx: 300,
        heightPx: 60,
        worldHeight: 0.24,
        fontPx: 33,
      });
      labelSprite.sprite.position.set(0, isLoss ? 1.85 : 0.72, 0);

      const slopeSprite = createDynamicTextSprite({
        widthPx: 360,
        heightPx: 52,
        worldHeight: 0.19,
        fontPx: 25,
      });
      slopeSprite.sprite.position.set(0, isLoss ? 1.52 : -0.62, 0);

      group.add(labelSprite.sprite, slopeSprite.sprite);
      this.nodesGroup.add(group);

      this.nodeVisuals.set(id, {
        id,
        group,
        fillMat,
        wireMat,
        coreMesh,
        labelSprite,
        slopeSprite,
        hitCenter: isLoss ? new THREE.Vector3(pos.x, 1.1, pos.z) : pos.clone(),
        hitRadius: 0.76,
        lastTopText: '',
        lastBotText: '',
        targetCoreScale: 0.2,
        currCoreScale: 0.2,
      });
    }
  }

  private buildEdges(): void {
    for (let i = 0; i < EDGE_DEFS.length; i++) {
      const def = EDGE_DEFS[i];
      const pFrom = SHALLOW_NODE_POS[def.from];
      const pTo = SHALLOW_NODE_POS[def.to];

      const fwdStart = new THREE.Vector3(pFrom.x + 0.45, FWD_RAIL_Y, pFrom.z);
      const fwdEnd = new THREE.Vector3(pTo.x - 0.45, FWD_RAIL_Y, pTo.z);
      const bwdStart = new THREE.Vector3(pFrom.x + 0.45, BWD_RAIL_Y, pFrom.z);
      const bwdEnd = new THREE.Vector3(pTo.x - 0.45, BWD_RAIL_Y, pTo.z);

      const fwdLineMat = new THREE.LineBasicMaterial({
        color: PALETTE.phosphor,
        transparent: true,
        opacity: 0.55,
      });
      this.edgesGroup.add(
        new THREE.Line(new THREE.BufferGeometry().setFromPoints([fwdStart, fwdEnd]), fwdLineMat),
      );

      const bwdLineMat = new THREE.LineBasicMaterial({
        color: PALETTE.magenta,
        transparent: true,
        opacity: 0.65,
      });
      this.edgesGroup.add(
        new THREE.Line(new THREE.BufferGeometry().setFromPoints([bwdStart, bwdEnd]), bwdLineMat),
      );

      const fwdPulseMat = new THREE.MeshBasicMaterial({ color: PALETTE.phosphor });
      const fwdPulse = new THREE.Mesh(new THREE.OctahedronGeometry(0.11, 0), fwdPulseMat);
      const bwdPulseMat = new THREE.MeshBasicMaterial({
        color: PALETTE.magenta,
        transparent: true,
        opacity: 0.85,
      });
      const bwdPulse = new THREE.Mesh(new THREE.OctahedronGeometry(0.11, 0), bwdPulseMat);
      this.pulsesGroup.add(fwdPulse, bwdPulse);

      const badge = createDynamicTextSprite({
        widthPx: 380,
        heightPx: 48,
        worldHeight: 0.18,
        fontPx: 24,
      });
      badge.sprite.position
        .lerpVectors(bwdStart, bwdEnd, def.labelT)
        .add(new THREE.Vector3(0, def.labelOffsetY, 0));
      this.badgesGroup.add(badge.sprite);

      this.edgeVisuals.set(def.id, {
        id: def.id,
        from: def.from,
        to: def.to,
        fwdStart,
        fwdEnd,
        bwdStart,
        bwdEnd,
        fwdLineMat,
        bwdLineMat,
        fwdPulse,
        fwdPulseMat,
        bwdPulse,
        bwdPulseMat,
        badge,
        lastBadgeText: '',
        fwdPhase: (i * 0.17) % 1,
        bwdPhase: (i * 0.23) % 1,
        targetFwdMag: 0.3,
        currFwdMag: 0.3,
        targetBwdMag: 0.3,
        currBwdMag: 0.3,
        fwdPositive: true,
      });
    }

    this.lossRailFwdMat = new THREE.LineBasicMaterial({
      color: PALETTE.cyan,
      transparent: true,
      opacity: 0.6,
    });
    this.edgesGroup.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([this.lossFwdStart, this.lossFwdEnd]),
        this.lossRailFwdMat,
      ),
    );

    this.lossRailBwdMat = new THREE.LineBasicMaterial({
      color: PALETTE.magenta,
      transparent: true,
      opacity: 0.85,
    });
    this.edgesGroup.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([this.lossBwdStart, this.lossBwdEnd]),
        this.lossRailBwdMat,
      ),
    );

    this.lossFwdPulse = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.11, 0),
      new THREE.MeshBasicMaterial({ color: PALETTE.cyan }),
    );
    this.lossBwdPulseMat = new THREE.MeshBasicMaterial({
      color: PALETTE.magenta,
      transparent: true,
      opacity: 0.9,
    });
    this.lossBwdPulse = new THREE.Mesh(new THREE.OctahedronGeometry(0.11, 0), this.lossBwdPulseMat);
    this.pulsesGroup.add(this.lossFwdPulse, this.lossBwdPulse);
  }

  private buildCornerPads(): void {
    const startX = -3.45;
    const stepX = 2.3;
    const z = 3.05;
    for (let i = 0; i < 4; i++) {
      const fillMat = new THREE.MeshBasicMaterial({
        color: PALETTE.phosphor,
        transparent: true,
        opacity: 0.1,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const fill = new THREE.Mesh(new THREE.PlaneGeometry(1.95, 0.54), fillMat);
      fill.rotation.x = -Math.PI / 2;
      fill.position.set(startX + i * stepX, 0.04, z);

      const frameGeom = new THREE.EdgesGeometry(new THREE.BoxGeometry(1.95, 0.03, 0.54));
      const frameMat = new THREE.LineBasicMaterial({
        color: PALETTE.phosphor,
        transparent: true,
        opacity: 0.6,
      });
      const frame = new THREE.LineSegments(frameGeom, frameMat);
      frame.position.set(startX + i * stepX, 0.045, z);

      const label = createDynamicTextSprite({
        widthPx: 360,
        heightPx: 54,
        worldHeight: 0.2,
        fontPx: 26,
      });
      label.sprite.position.set(startX + i * stepX, 0.16, z);

      this.cornersGroup.add(fill, frame, label.sprite);
      const padX = startX + i * stepX;
      this.cornerPads.push({
        frameMat,
        fillMat,
        label,
        hitStart: new THREE.Vector3(padX - CORNER_PAD_HALF_LENGTH, 0.04, z),
        hitEnd: new THREE.Vector3(padX + CORNER_PAD_HALF_LENGTH, 0.04, z),
        lastText: '',
      });
    }
  }

  private buildXorDecisionPlate(): void {
    const res = XOR_GRID_RES;
    const vertCount = res * res;
    const positions = new Float32Array(vertCount * 3);
    const colors = new Float32Array(vertCount * 3);
    const span = XOR_GRID_MAX - XOR_GRID_MIN;

    for (let r = 0; r < res; r++) {
      const y = XOR_GRID_MIN + (r / (res - 1)) * span;
      for (let c = 0; c < res; c++) {
        const x = XOR_GRID_MIN + (c / (res - 1)) * span;
        const [wx, wz] = xorToPlateXZ(x, y);
        const i3 = (r * res + c) * 3;
        positions[i3] = wx;
        positions[i3 + 1] = 0.05;
        positions[i3 + 2] = wz;
      }
    }

    const indices: number[] = [];
    for (let r = 0; r < res - 1; r++) {
      for (let c = 0; c < res - 1; c++) {
        const a = r * res + c;
        const b = a + 1;
        const d = a + res;
        const e = d + 1;
        indices.push(a, b, d, b, e, d);
      }
    }

    const gridGeom = new THREE.BufferGeometry();
    gridGeom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    this.plateColAttr = new THREE.BufferAttribute(colors, 3);
    gridGeom.setAttribute('color', this.plateColAttr);
    gridGeom.setIndex(indices);
    const gridMesh = new THREE.Mesh(
      gridGeom,
      new THREE.MeshBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.58,
        depthWrite: false,
        side: THREE.DoubleSide,
      }),
    );
    this.plateGroup.add(gridMesh);

    const outerGeom = new THREE.EdgesGeometry(
      new THREE.BoxGeometry(XOR_PLATE_HALF * 2, 0.05, XOR_PLATE_HALF * 2),
    );
    const outer = new THREE.LineSegments(
      outerGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.cyan, transparent: true, opacity: 0.72 }),
    );
    outer.position.set(XOR_PLATE_CENTER_X, 0.055, XOR_PLATE_CENTER_Z);
    this.plateGroup.add(outer);

    const plateTitle = createTextSprite('XOR 2D FOLD', PALETTE.cyan, 0.21);
    plateTitle.position.set(XOR_PLATE_CENTER_X, 0.14, XOR_PLATE_CENTER_Z - XOR_PLATE_HALF - 0.34);
    this.plateGroup.add(plateTitle);

    const h1Geom = new THREE.BufferGeometry();
    this.hingePos1 = new THREE.BufferAttribute(new Float32Array(6), 3);
    h1Geom.setAttribute('position', this.hingePos1);
    this.hingeLine1 = new THREE.Line(
      h1Geom,
      new THREE.LineDashedMaterial({ color: PALETTE.cyan, dashSize: 0.16, gapSize: 0.1 }),
    );
    const h2Geom = new THREE.BufferGeometry();
    this.hingePos2 = new THREE.BufferAttribute(new Float32Array(6), 3);
    h2Geom.setAttribute('position', this.hingePos2);
    this.hingeLine2 = new THREE.Line(
      h2Geom,
      new THREE.LineDashedMaterial({ color: PALETTE.magenta, dashSize: 0.16, gapSize: 0.1 }),
    );
    this.plateGroup.add(this.hingeLine1, this.hingeLine2);

    for (let i = 0; i < XOR_SAMPLES.length; i++) {
      const s = XOR_SAMPLES[i];
      const [px, pz] = xorToPlateXZ(s.x1, s.x2);
      const fillMat = new THREE.MeshBasicMaterial({
        color: s.y === 1 ? PALETTE.amber : PALETTE.phosphor,
        transparent: true,
        opacity: 0.85,
      });
      const frameMat = new THREE.LineBasicMaterial({ color: PALETTE.phosphor });
      const markerGeom = new THREE.BoxGeometry(0.24, 0.18, 0.24);
      const marker = new THREE.Mesh(markerGeom, fillMat);
      marker.position.set(px, 0.14, pz);
      const frame = new THREE.LineSegments(new THREE.EdgesGeometry(markerGeom), frameMat);
      frame.position.set(px, 0.14, pz);
      this.plateGroup.add(marker, frame);
      this.plateCorners.push({
        fillMat,
        frameMat,
        hitCenter: new THREE.Vector3(px, 0.14, pz),
      });
    }

    this.plateBracket = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(0.38, 0.28, 0.38)),
      new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
    );
    this.plateGroup.add(this.plateBracket);
  }

  private buildDeepChain(): void {
    const baseGeom = new THREE.EdgesGeometry(new THREE.BoxGeometry(11.4, 0.04, 4.2));
    const base = new THREE.LineSegments(
      baseGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.frame, transparent: true, opacity: 0.45 }),
    );
    base.position.set(0.2, 0.02, 0.1);
    this.deepGroup.add(base);

    const skylineLabel = createTextSprite(
      'FORWARD ‖aℓ‖ (REAR) · BACKWARD ‖∂L/∂Wℓ‖ (FRONT)',
      PALETTE.magenta,
      0.21,
    );
    skylineLabel.position.set(-0.6, 0.1, 2.35);
    this.deepGroup.add(skylineLabel);

    for (let l = 0; l < DEEP_LAYER_COUNT; l++) {
      const x = DEEP_STATION_X[l];

      const actGeom = new THREE.BoxGeometry(0.62, 1, 0.62);
      const actFillMat = new THREE.MeshBasicMaterial({
        color: PALETTE.phosphor,
        transparent: true,
        opacity: 0.18,
        depthWrite: false,
      });
      const actWireMat = new THREE.LineBasicMaterial({
        color: PALETTE.phosphor,
        transparent: true,
        opacity: 0.92,
      });
      const actMesh = new THREE.Mesh(actGeom, actFillMat);
      actMesh.position.set(x, LOSS_BASE_Y + 0.5, DEEP_NODE_Z);
      const actWire = new THREE.LineSegments(new THREE.EdgesGeometry(actGeom), actWireMat);
      actWire.position.set(x, LOSS_BASE_Y + 0.5, DEEP_NODE_Z);

      const normCollar = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(0.92, 0.14, 0.92)),
        new THREE.LineBasicMaterial({ color: PALETTE.cyan, transparent: true, opacity: 0.95 }),
      );
      normCollar.position.set(x, 0.22, DEEP_NODE_Z);
      normCollar.visible = false;

      const barGeom = new THREE.BoxGeometry(0.56, 1, 0.56);
      const barFillMat = new THREE.MeshBasicMaterial({
        color: PALETTE.magenta,
        transparent: true,
        opacity: 0.32,
        depthWrite: false,
      });
      const barWireMat = new THREE.LineBasicMaterial({
        color: PALETTE.magenta,
        transparent: true,
        opacity: 0.9,
      });
      const barMesh = new THREE.Mesh(barGeom, barFillMat);
      barMesh.position.set(x, LOSS_BASE_Y + 0.5, DEEP_BAR_Z);
      const barWire = new THREE.LineSegments(new THREE.EdgesGeometry(barGeom), barWireMat);
      barWire.position.set(x, LOSS_BASE_Y + 0.5, DEEP_BAR_Z);

      const topLabel = createDynamicTextSprite({
        widthPx: 280,
        heightPx: 48,
        worldHeight: 0.19,
        fontPx: 26,
      });
      topLabel.setText(`L${l + 1}`, PALETTE.phosphor);
      topLabel.sprite.position.set(x, 1.4, DEEP_NODE_Z);

      const gradLabel = createDynamicTextSprite({
        widthPx: 280,
        heightPx: 48,
        worldHeight: 0.19,
        fontPx: 26,
      });
      gradLabel.sprite.position.set(x, LOSS_BASE_Y + 1.2, DEEP_BAR_Z);

      const skipArchGroup = new THREE.Group();
      const prevX = l === 0 ? x - 0.85 : DEEP_STATION_X[l - 1];
      const skipCurvePoints: THREE.Vector3[] = [];
      for (let k = 0; k <= 8; k++) {
        const t = k / 8;
        const ax = prevX + (x - prevX) * t;
        const ay = 1.38 + Math.sin(t * Math.PI) * (DEEP_SKIP_APEX_Y - 1.38);
        skipCurvePoints.push(new THREE.Vector3(ax, ay, DEEP_NODE_Z));
      }
      skipArchGroup.add(
        new THREE.Line(
          new THREE.BufferGeometry().setFromPoints(skipCurvePoints),
          new THREE.LineBasicMaterial({ color: PALETTE.cyan, transparent: true, opacity: 0.85 }),
        ),
      );
      const skipPulse = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.1, 0),
        new THREE.MeshBasicMaterial({ color: PALETTE.magenta }),
      );
      skipArchGroup.add(skipPulse);
      skipArchGroup.visible = false;

      this.deepGroup.add(actMesh, actWire, normCollar, barMesh, barWire, skipArchGroup);
      this.deepBadgesGroup.add(topLabel.sprite, gradLabel.sprite);

      this.deepStations.push({
        index: l + 1,
        x,
        actMesh,
        actFillMat,
        actWire,
        actWireMat,
        normCollar,
        barMesh,
        barFillMat,
        barWire,
        barWireMat,
        topLabel,
        gradLabel,
        nodeHitCenter: new THREE.Vector3(x, DEEP_NODE_Y, DEEP_NODE_Z),
        barHitCenter: new THREE.Vector3(x, 1.0, DEEP_BAR_Z),
        skipArchGroup,
        skipCurvePoints,
        skipPulse,
        skipApexCenter: new THREE.Vector3(0.5 * (prevX + x), DEEP_SKIP_APEX_Y, DEEP_NODE_Z),
        lastTopText: '',
        lastGradText: '',
        targetActH: 0.5,
        currActH: 0.5,
        targetBarH: 0.4,
        currBarH: 0.4,
        skipPhase: (l * 0.17) % 1,
        targetBwdMag: 0.3,
        currBwdMag: 0.3,
        status: 'healthy',
      });

      if (l < DEEP_LAYER_COUNT - 1) {
        const nextX = DEEP_STATION_X[l + 1];
        const fwdStart = new THREE.Vector3(x + 0.4, 1.02, DEEP_NODE_Z);
        const fwdEnd = new THREE.Vector3(nextX - 0.4, 1.02, DEEP_NODE_Z);
        const bwdStart = new THREE.Vector3(x + 0.4, 1.28, DEEP_NODE_Z);
        const bwdEnd = new THREE.Vector3(nextX - 0.4, 1.28, DEEP_NODE_Z);

        const fwdMat = new THREE.LineBasicMaterial({
          color: PALETTE.phosphor,
          transparent: true,
          opacity: 0.65,
        });
        const bwdMat = new THREE.LineBasicMaterial({
          color: PALETTE.magenta,
          transparent: true,
          opacity: 0.72,
        });
        this.deepEdgesGroup.add(
          new THREE.Line(new THREE.BufferGeometry().setFromPoints([fwdStart, fwdEnd]), fwdMat),
          new THREE.Line(new THREE.BufferGeometry().setFromPoints([bwdStart, bwdEnd]), bwdMat),
        );

        const fwdPulse = new THREE.Mesh(
          new THREE.OctahedronGeometry(0.09, 0),
          new THREE.MeshBasicMaterial({ color: PALETTE.phosphor }),
        );
        const bwdPulseMat = new THREE.MeshBasicMaterial({
          color: PALETTE.magenta,
          transparent: true,
          opacity: 0.85,
        });
        const bwdPulse = new THREE.Mesh(new THREE.OctahedronGeometry(0.09, 0), bwdPulseMat);
        this.deepPulsesGroup.add(fwdPulse, bwdPulse);

        this.deepLinks.push({
          fwdStart,
          fwdEnd,
          bwdStart,
          bwdEnd,
          fwdMat,
          bwdMat,
          fwdPulse,
          bwdPulse,
          bwdPulseMat,
          fwdPhase: (l * 0.2) % 1,
          bwdPhase: (l * 0.25) % 1,
          targetBwdMag: 0.3,
          currBwdMag: 0.3,
        });
      }
    }

    const lossGeom = new THREE.BoxGeometry(0.68, 1, 0.68);
    this.deepLossMesh = new THREE.Mesh(
      lossGeom,
      new THREE.MeshBasicMaterial({
        color: PALETTE.amber,
        transparent: true,
        opacity: 0.24,
        depthWrite: false,
      }),
    );
    this.deepLossWire = new THREE.LineSegments(
      new THREE.EdgesGeometry(lossGeom),
      new THREE.LineBasicMaterial({ color: PALETTE.amber, transparent: true, opacity: 0.9 }),
    );
    this.deepLossMesh.position.set(DEEP_LOSS_X, LOSS_BASE_Y + 0.5, DEEP_NODE_Z);
    this.deepLossWire.position.set(DEEP_LOSS_X, LOSS_BASE_Y + 0.5, DEEP_NODE_Z);
    this.deepLossLabel = createDynamicTextSprite({
      widthPx: 260,
      heightPx: 50,
      worldHeight: 0.22,
      fontPx: 28,
    });
    this.deepLossLabel.sprite.position.set(DEEP_LOSS_X, 2.25, DEEP_NODE_Z);

    this.deepGroup.add(
      this.deepLossMesh,
      this.deepLossWire,
      this.deepEdgesGroup,
      this.deepPulsesGroup,
      this.deepBadgesGroup,
    );
    this.deepBadgesGroup.add(this.deepLossLabel.sprite);
  }

  private buildVernierHandles(): void {
    const ids: VernierId[] = ['weight:w11', 'weight:v1', 'drive:z1'];
    for (const id of ids) {
      const spec = VERNIER_SPECS[id];
      const group = new THREE.Group();

      // Vertical rail + zero tick
      const rail = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(spec.x, spec.minY, spec.z),
          new THREE.Vector3(spec.x, spec.maxY, spec.z),
        ]),
        new THREE.LineBasicMaterial({ color: spec.color, transparent: true, opacity: 0.55 }),
      );
      const zeroT = (0 - spec.minVal) / (spec.maxVal - spec.minVal);
      const zeroY = spec.minY + clamp01(zeroT) * (spec.maxY - spec.minY);
      const tick = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(spec.x - 0.14, zeroY, spec.z),
          new THREE.Vector3(spec.x + 0.14, zeroY, spec.z),
        ]),
        new THREE.LineBasicMaterial({ color: PALETTE.frame, transparent: true, opacity: 0.65 }),
      );
      const label = createTextSprite(spec.label, spec.color, 0.17);
      label.position.set(spec.x, spec.maxY + 0.24, spec.z);

      const thumbGroup = new THREE.Group();
      const thumbMesh = new THREE.Mesh(
        new THREE.OctahedronGeometry(0.14, 0),
        new THREE.MeshBasicMaterial({ color: spec.color }),
      );
      const ringBox = new THREE.BoxGeometry(0.32, 0.18, 0.32);
      const ring = new THREE.LineSegments(
        new THREE.EdgesGeometry(ringBox),
        new THREE.LineBasicMaterial({ color: spec.color }),
      );
      ringBox.dispose();
      thumbGroup.add(thumbMesh, ring);
      thumbGroup.position.set(spec.x, zeroY, spec.z);

      group.add(rail, tick, label, thumbGroup);
      this.handlesGroup.add(group);
      this.verniers.set(id, {
        id,
        group,
        thumbGroup,
        hitPos: new THREE.Vector3(spec.x, zeroY, spec.z),
        spec,
      });
    }
    this.syncVernierVisibility();
  }

  private positionVernier(id: VernierId, value: number): void {
    const v = this.verniers.get(id);
    if (!v) return;
    const t = clamp01((value - v.spec.minVal) / (v.spec.maxVal - v.spec.minVal));
    const y = v.spec.minY + t * (v.spec.maxY - v.spec.minY);
    v.thumbGroup.position.set(v.spec.x, y, v.spec.z);
    v.hitPos.set(v.spec.x, y, v.spec.z);
  }

  private syncVernierVisibility(): void {
    const wVis = this.handleMode === 'weights';
    const dVis = this.handleMode === 'drive';
    const w11 = this.verniers.get('weight:w11');
    const v1 = this.verniers.get('weight:v1');
    const dz = this.verniers.get('drive:z1');
    if (w11) w11.group.visible = wVis;
    if (v1) v1.group.visible = wVis;
    if (dz) dz.group.visible = dVis;
  }

  private syncVernierScales(): void {
    for (const [id, v] of this.verniers.entries()) {
      const active = this.hoveredHandle === id || this.activeHandle === id;
      v.thumbGroup.scale.setScalar(active ? 1.32 : 1.0);
    }
  }

  private buildActivationScope(): void {
    this.scopeGroup.position.copy(SCOPE_CENTER);

    const frame = new THREE.LineSegments(
      new THREE.EdgesGeometry(new THREE.BoxGeometry(SCOPE_W, SCOPE_H, 0.04)),
      new THREE.LineBasicMaterial({ color: PALETTE.cyan, transparent: true, opacity: 0.65 }),
    );
    const bg = new THREE.Mesh(
      new THREE.PlaneGeometry(SCOPE_W, SCOPE_H),
      new THREE.MeshBasicMaterial({
        color: PALETTE.background,
        transparent: true,
        opacity: 0.72,
        depthWrite: false,
        side: THREE.DoubleSide,
      }),
    );

    const xAxis = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(-SCOPE_W * 0.46, 0, 0.03),
        new THREE.Vector3(SCOPE_W * 0.46, 0, 0.03),
      ]),
      new THREE.LineDashedMaterial({ color: PALETTE.dim, dashSize: 0.12, gapSize: 0.08 }),
    );
    xAxis.computeLineDistances();
    const yAxis = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(0, -SCOPE_H * 0.42, 0.03),
        new THREE.Vector3(0, SCOPE_H * 0.42, 0.03),
      ]),
      new THREE.LineDashedMaterial({ color: PALETTE.dim, dashSize: 0.12, gapSize: 0.08 }),
    );
    yAxis.computeLineDistances();

    const curveGeom = new THREE.BufferGeometry();
    this.scopeCurvePos = new THREE.BufferAttribute(new Float32Array(SCOPE_SAMPLES * 3), 3);
    curveGeom.setAttribute('position', this.scopeCurvePos);
    const curveLine = new THREE.Line(
      curveGeom,
      new THREE.LineBasicMaterial({ color: PALETTE.phosphor, transparent: true, opacity: 0.9 }),
    );

    const tanGeom = new THREE.BufferGeometry();
    this.scopeTangentPos = new THREE.BufferAttribute(new Float32Array(6), 3);
    tanGeom.setAttribute('position', this.scopeTangentPos);
    this.scopeTangentMat = new THREE.LineBasicMaterial({ color: PALETTE.magenta });
    const tanLine = new THREE.Line(tanGeom, this.scopeTangentMat);

    this.scopePointMesh = new THREE.Mesh(
      new THREE.OctahedronGeometry(0.08, 0),
      new THREE.MeshBasicMaterial({ color: PALETTE.cyan }),
    );

    const title = createTextSprite('f(z₁) & TANGENT f′', PALETTE.cyan, 0.17);
    title.position.set(0, SCOPE_H * 0.5 + 0.18, 0.04);

    this.scopeGroup.add(bg, frame, xAxis, yAxis, curveLine, tanLine, this.scopePointMesh, title);
  }

  private mapScopeY(val: number, act: 'tanh' | 'relu'): number {
    if (act === 'tanh') {
      return val * 0.48;
    }
    const clamped = Math.max(0, Math.min(3.5, val));
    return -0.38 + (clamped / 3.5) * 0.9;
  }

  private updateActivationScope(payload: BackpropPayload): void {
    const act = payload.activation;
    const zMin = -3.5;
    const zMax = 3.5;
    const mapX = (z: number) => ((z - zMin) / (zMax - zMin) - 0.5) * SCOPE_W * 0.88;

    if (this.scopeCurvePos && this.scopeLastAct !== act) {
      this.scopeLastAct = act;
      for (let i = 0; i < SCOPE_SAMPLES; i++) {
        const z = zMin + (i / (SCOPE_SAMPLES - 1)) * (zMax - zMin);
        const y = act === 'tanh' ? Math.tanh(z) : z > 0 ? z : 0;
        this.scopeCurvePos.setXYZ(i, mapX(z), this.mapScopeY(y, act), 0.04);
      }
      this.scopeCurvePos.needsUpdate = true;
    }

    const h1 = payload.nodes.h1;
    const zc = Math.max(zMin, Math.min(zMax, h1.preAct));
    const fc = act === 'tanh' ? Math.tanh(zc) : zc > 0 ? zc : 0;
    const px = mapX(zc);
    const py = this.mapScopeY(fc, act);
    if (this.scopePointMesh) {
      this.scopePointMesh.position.set(px, py, 0.06);
    }

    if (this.scopeTangentPos && this.scopeTangentMat) {
      const dz = 0.65;
      const z0 = Math.max(zMin, zc - dz);
      const z1 = Math.min(zMax, zc + dz);
      const f0 = fc + h1.localSlope * (z0 - zc);
      const f1 = fc + h1.localSlope * (z1 - zc);
      const clampY = (y: number) => Math.max(-SCOPE_H * 0.45, Math.min(SCOPE_H * 0.45, y));
      this.scopeTangentPos.setXYZ(0, mapX(z0), clampY(this.mapScopeY(f0, act)), 0.05);
      this.scopeTangentPos.setXYZ(1, mapX(z1), clampY(this.mapScopeY(f1, act)), 0.05);
      this.scopeTangentPos.needsUpdate = true;
      this.scopeTangentMat.color.copy(h1.saturated ? PALETTE.amber : PALETTE.magenta);
    }
  }
}
