import * as THREE from 'three';
import { disposeObject } from '../../scene/dispose';
import { PALETTE } from '../../scene/palette';
import {
  createDynamicTextSprite,
  createTextSprite,
  type DynamicTextSprite,
} from '../../scene/textSprite';
import type { PipelineBounds, ViewOptions, VisualizationSceneHandle } from '../../scene/types';
import type {
  BackpropEdgeId,
  BackpropNodeId,
  BackpropPayload,
} from './backpropEngine';

export interface BackpropViewOptions {
  readonly onGraphHover?: (id: string | null, clientX: number, clientY: number) => void;
  readonly onGraphClick?: (id: string | null, clientX: number, clientY: number) => void;
}

const NODE_Y = 1.48;
const FWD_RAIL_Y = 1.32;
const BWD_RAIL_Y = 1.66;
const LOSS_BASE_Y = 0.08;
const LOSS_MAX_H = 3.2;

const NODE_POS: Readonly<Record<BackpropNodeId, THREE.Vector3>> = {
  x1: new THREE.Vector3(-4.1, NODE_Y, -1.55),
  x2: new THREE.Vector3(-4.1, NODE_Y, 1.55),
  h1: new THREE.Vector3(-1.15, NODE_Y, -1.55),
  h2: new THREE.Vector3(-1.15, NODE_Y, 1.55),
  yhat: new THREE.Vector3(1.85, NODE_Y, 0),
  loss: new THREE.Vector3(4.25, NODE_Y, 0),
};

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
  readonly coreMat: THREE.MeshBasicMaterial | null;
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
  lastText: string;
}

/**
 * 3D CAD computational-graph visualization for Chapter 03 (`DWG-003 // BACKPROPAGATION`):
 * - Forward rails (phosphor/amber) carry signals left-to-right (`x → h → ŷ → L`)
 * - Backward rails (magenta) carry chain-rule blame pulses right-to-left scaled by `|∂L/∂w|`
 * - Unlit CAD primitives only; zero GPU allocations in `update(dt)`.
 */
export class BackpropView implements VisualizationSceneHandle {
  readonly kind = 'network' as const;
  readonly root = new THREE.Group();

  private readonly chromeGroup = new THREE.Group();
  private readonly nodesGroup = new THREE.Group();
  private readonly edgesGroup = new THREE.Group();
  private readonly pulsesGroup = new THREE.Group();
  private readonly badgesGroup = new THREE.Group();
  private readonly cornersGroup = new THREE.Group();

  private readonly topBanner: DynamicTextSprite;
  private readonly bottomBanner: DynamicTextSprite;
  private readonly onGraphHover: BackpropViewOptions['onGraphHover'] | null;
  private readonly onGraphClick: BackpropViewOptions['onGraphClick'] | null;

  private readonly nodeVisuals = new Map<BackpropNodeId, NodeVisual>();
  private readonly edgeVisuals = new Map<BackpropEdgeId, EdgeVisual>();
  private readonly cornerPads: CornerPadVisual[] = [];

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

  private latestPayload: BackpropPayload | null = null;
  private hoveredId: string | null = null;
  private emphasisKey: string | null = null;
  private showLinks = true;
  private showPulses = true;
  private elapsed = 0;

  private readonly tmpVecA = new THREE.Vector3();
  private readonly tmpVecB = new THREE.Vector3();
  private readonly lossFwdStart = new THREE.Vector3(NODE_POS.yhat.x + 0.52, FWD_RAIL_Y, 0);
  private readonly lossFwdEnd = new THREE.Vector3(NODE_POS.loss.x - 0.45, FWD_RAIL_Y, 0);
  private readonly lossBwdStart = new THREE.Vector3(NODE_POS.loss.x - 0.45, BWD_RAIL_Y, 0);
  private readonly lossBwdEnd = new THREE.Vector3(NODE_POS.yhat.x + 0.52, BWD_RAIL_Y, 0);

  constructor(options: BackpropViewOptions = {}) {
    this.onGraphHover = options.onGraphHover ?? null;
    this.onGraphClick = options.onGraphClick ?? null;

    this.root.name = 'backprop-view';
    this.chromeGroup.name = 'backprop-chrome';
    this.nodesGroup.name = 'backprop-nodes';
    this.edgesGroup.name = 'backprop-edges';
    this.pulsesGroup.name = 'backprop-pulses';
    this.badgesGroup.name = 'backprop-badges';
    this.cornersGroup.name = 'backprop-corners';

    this.topBanner = createDynamicTextSprite({
      widthPx: 980,
      heightPx: 68,
      worldHeight: 0.34,
      fontPx: 33,
    });
    this.topBanner.sprite.position.set(0.1, 0.14, -3.28);

    this.bottomBanner = createDynamicTextSprite({
      widthPx: 980,
      heightPx: 64,
      worldHeight: 0.3,
      fontPx: 30,
    });
    this.bottomBanner.sprite.position.set(0.1, 0.14, 3.62);

    this.buildStaticChrome();
    this.buildNodes();
    this.buildEdges();
    this.buildCornerPads();

    this.root.add(
      this.chromeGroup,
      this.edgesGroup,
      this.nodesGroup,
      this.pulsesGroup,
      this.badgesGroup,
      this.cornersGroup,
    );
  }

  getBounds(): PipelineBounds {
    return { minX: -5.4, maxX: 5.4, minZ: -3.8, maxZ: 3.9, maxY: 4.4 };
  }

  getFootprint() {
    return { widthX: 10.8, depthZ: 7.7, heightY: 4.4 };
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') {
      this.showLinks = Boolean(value);
      this.edgesGroup.visible = this.showLinks;
    } else if (key === 'pulses') {
      this.showPulses = Boolean(value);
      this.pulsesGroup.visible = this.showPulses;
      this.badgesGroup.visible = this.showPulses;
    }
  }

  setEmphasis(sceneKey: string | null): void {
    if (this.emphasisKey === sceneKey) return;
    this.emphasisKey = sceneKey;
    this.syncVisualStates();
  }

  pickInspectable(ray: THREE.Ray): string | null {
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
        `XOR ACCURACY ${pct}% · MEAN LOSS ${payload.batchLoss.toFixed(4)} · CLICK ANY NODE OR EDGE TO INSPECT`,
        payload.converged ? PALETTE.phosphor : PALETTE.cyan,
      );
    } else {
      this.bottomBanner.setText(
        `CORNER LOSS ${payload.loss.toFixed(4)} · HOVER OR CLICK ANY NODE / EDGE FOR CHAIN-RULE POPUP`,
        PALETTE.frame,
      );
    }

    // Update node sprites and target bars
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
        botText = `INPUT`;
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

      const normVal = id === 'loss' ? Math.min(1, node.value * 2.2) : Math.min(1, Math.abs(node.value));
      nv.targetCoreScale = Math.max(0.08, normVal);
      if (snapImmediate) nv.currCoreScale = nv.targetCoreScale;
    }

    // Loss tower elevation
    this.targetLossH = Math.max(0.18, Math.min(LOSS_MAX_H, payload.loss * 5.2 + 0.16));
    this.targetLossBwdMag = Math.min(1, Math.abs(payload.nodes.loss.downstreamGrad) * 1.4);
    if (snapImmediate) {
      this.currLossH = this.targetLossH;
      this.currLossBwdMag = this.targetLossBwdMag;
    }

    // Update edge weights, gradients, and pulse magnitudes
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
        Math.abs(edge.grad) < 0.002 ? 0 : Math.min(1, Math.abs(edge.grad) / Math.max(0.08, payload.maxAbsGrad));
      if (snapImmediate) {
        ev.currFwdMag = ev.targetFwdMag;
        ev.currBwdMag = ev.targetBwdMag;
      }
    }

    // Update 4-corner XOR pads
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

    this.syncVisualStates();
    this.syncDynamicGeometry();
  }

  clearTransient(): void {
    this.hoveredId = null;
    this.emphasisKey = null;
    this.syncVisualStates();
  }

  update(dt: number): void {
    this.elapsed += dt;
    const snap = dt >= 0.2;
    const alpha = snap ? 1 : 1 - Math.exp(-12 * Math.max(0, dt));
    const stepDt = Math.max(0, Math.min(dt, 0.1));

    this.currLossH += (this.targetLossH - this.currLossH) * alpha;
    this.currLossBwdMag += (this.targetLossBwdMag - this.currLossBwdMag) * alpha;

    for (const nv of this.nodeVisuals.values()) {
      nv.currCoreScale += (nv.targetCoreScale - nv.currCoreScale) * alpha;
    }

    const pass = this.latestPayload?.passMode ?? 'both';
    const fwdActive = pass === 'both' || pass === 'forward';
    const bwdActive = pass === 'both' || pass === 'backward';

    for (const ev of this.edgeVisuals.values()) {
      ev.currFwdMag += (ev.targetFwdMag - ev.currFwdMag) * alpha;
      ev.currBwdMag += (ev.targetBwdMag - ev.currBwdMag) * alpha;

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

    this.lossFwdPhase = (this.lossFwdPhase + stepDt * 0.65) % 1;
    this.lossBwdPhase = (this.lossBwdPhase + stepDt * (0.4 + this.currLossBwdMag * 0.75)) % 1;
    if (this.lossFwdPulse) {
      this.lossFwdPulse.position.lerpVectors(this.lossFwdStart, this.lossFwdEnd, this.lossFwdPhase);
      this.lossFwdPulse.visible = this.showPulses && fwdActive;
    }
    if (this.lossBwdPulse && this.lossBwdPulseMat) {
      this.lossBwdPulse.position.lerpVectors(this.lossBwdStart, this.lossBwdEnd, this.lossBwdPhase);
      this.lossBwdPulse.visible = this.showPulses && bwdActive && this.currLossBwdMag > 0.02;
      this.lossBwdPulseMat.opacity = Math.min(1, 0.25 + this.currLossBwdMag * 0.75);
    }

    this.syncDynamicGeometry();
  }

  dispose(): void {
    disposeObject(this.root);
    this.nodeVisuals.clear();
    this.edgeVisuals.clear();
    this.cornerPads.length = 0;
    this.lossRailFwdMat = null;
    this.lossRailBwdMat = null;
    this.lossFwdPulse = null;
    this.lossBwdPulse = null;
    this.lossBwdPulseMat = null;
    this.lossTowerMesh = null;
    this.lossTowerWire = null;
    this.latestPayload = null;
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
      const satColor = node?.saturated ? PALETTE.amber : nv.id === 'loss' ? PALETTE.amber : nv.id === 'yhat' ? PALETTE.cyan : PALETTE.phosphor;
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
        (activeKey === 'hidden-slope' && (ev.to === 'h1' || ev.to === 'h2' || ev.from === 'h1' || ev.from === 'h2')) ||
        (activeKey === 'output-slope' && ev.to === 'yhat');

      const fwdEmph = activeKey === 'fwd-pass' || activeKey === selfId || activeKey === 'hidden-weights';
      const bwdEmph = activeKey === 'bwd-pass' || activeKey === selfId || activeKey === 'hidden-slope' || activeKey === 'output-slope';

      ev.fwdLineMat.color.copy(ev.fwdPositive ? PALETTE.phosphor : PALETTE.amber);
      ev.fwdLineMat.opacity =
        !fwdMode ? 0.12 : fwdEmph ? 0.92 : match ? 0.5 : 0.16;
      ev.fwdPulseMat.color.copy(ev.fwdPositive ? PALETTE.phosphor : PALETTE.amber);

      ev.bwdLineMat.color.copy(activeKey === selfId ? PALETTE.cyan : PALETTE.magenta);
      const gradAlive = ev.targetBwdMag > 0.025;
      ev.bwdLineMat.opacity =
        !bwdMode ? 0.1 : !gradAlive ? 0.14 : bwdEmph ? 0.95 : match ? 0.42 + ev.targetBwdMag * 0.45 : 0.12;
    }

    if (this.lossRailFwdMat) {
      this.lossRailFwdMat.opacity = fwdMode ? (activeKey === 'fwd-pass' || activeKey === 'loss-node' ? 0.95 : 0.55) : 0.14;
    }
    if (this.lossRailBwdMat) {
      this.lossRailBwdMat.opacity = bwdMode ? (activeKey === 'bwd-pass' || activeKey === 'loss-node' ? 0.95 : 0.72) : 0.14;
    }
  }

  private buildStaticChrome(): void {
    const plateGeom = new THREE.BoxGeometry(10.4, 0.04, 6.2);
    const plateEdges = new THREE.EdgesGeometry(plateGeom);
    plateGeom.dispose();
    const plate = new THREE.LineSegments(
      plateEdges,
      new THREE.LineBasicMaterial({ color: PALETTE.frame, transparent: true, opacity: 0.48 }),
    );
    plate.position.set(0.1, 0.02, 0.05);
    this.chromeGroup.add(plate);

    const colHeaders: readonly { x: number; text: string; color: THREE.Color }[] = [
      { x: -4.1, text: 'INPUT x', color: PALETTE.frame },
      { x: -1.15, text: 'HIDDEN h', color: PALETTE.phosphor },
      { x: 1.85, text: 'OUTPUT ŷ', color: PALETTE.cyan },
      { x: 4.25, text: 'LOSS L', color: PALETTE.amber },
    ];
    for (const col of colHeaders) {
      const sprite = createTextSprite(col.text, col.color, 0.24);
      sprite.position.set(col.x, 0.09, -2.55);
      this.chromeGroup.add(sprite);
    }

    this.chromeGroup.add(this.topBanner.sprite, this.bottomBanner.sprite);
  }

  private buildNodes(): void {
    for (const id of ALL_NODE_IDS) {
      const pos = NODE_POS[id];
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

      const boxW = isLoss ? 0.72 : 0.94;
      const boxH = isLoss ? 0.22 : 0.68;
      const boxD = isLoss ? 0.72 : 0.94;
      let coreMesh: THREE.Mesh | null = null;
      let coreMat: THREE.MeshBasicMaterial | null = null;

      if (!isLoss) {
        const boxGeom = new THREE.BoxGeometry(boxW, boxH, boxD);
        const mesh = new THREE.Mesh(boxGeom, fillMat);
        const edges = new THREE.EdgesGeometry(boxGeom);
        const frame = new THREE.LineSegments(edges, wireMat);
        group.add(mesh, frame);

        coreMat = new THREE.MeshBasicMaterial({
          color: id === 'yhat' ? PALETTE.cyan : PALETTE.phosphor,
          transparent: true,
          opacity: 0.45,
          depthWrite: false,
        });
        coreMesh = new THREE.Mesh(new THREE.BoxGeometry(0.42, 0.56, 0.42), coreMat);
        group.add(coreMesh);
      } else {
        // Vertical loss tower rising from floor
        const towerGeom = new THREE.BoxGeometry(0.68, 1, 0.68);
        this.lossTowerMesh = new THREE.Mesh(towerGeom, fillMat);
        const towerEdges = new THREE.EdgesGeometry(towerGeom);
        this.lossTowerWire = new THREE.LineSegments(towerEdges, wireMat);
        this.lossTowerMesh.position.set(pos.x, LOSS_BASE_Y + 0.5, pos.z);
        this.lossTowerWire.position.set(pos.x, LOSS_BASE_Y + 0.5, pos.z);
        this.nodesGroup.add(this.lossTowerMesh, this.lossTowerWire);
      }

      // Grounding pedestal drop-line to floor y=0.03
      const dropGeom = new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(pos.x, 0.03, pos.z),
        new THREE.Vector3(pos.x, isLoss ? 0.08 : pos.y - boxH * 0.5, pos.z),
      ]);
      const dropLine = new THREE.Line(
        dropGeom,
        new THREE.LineBasicMaterial({ color: PALETTE.dim, transparent: true, opacity: 0.8 }),
      );
      this.nodesGroup.add(dropLine);

      const labelSprite = createDynamicTextSprite({
        widthPx: 300,
        heightPx: 60,
        worldHeight: 0.25,
        fontPx: 34,
      });
      labelSprite.sprite.position.set(0, isLoss ? 1.85 : 0.72, 0);

      const slopeSprite = createDynamicTextSprite({
        widthPx: 360,
        heightPx: 52,
        worldHeight: 0.2,
        fontPx: 26,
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
        coreMat,
        labelSprite,
        slopeSprite,
        hitCenter: isLoss ? new THREE.Vector3(pos.x, 1.1, pos.z) : pos.clone(),
        hitRadius: 0.78,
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
      const pFrom = NODE_POS[def.from];
      const pTo = NODE_POS[def.to];

      const fwdStart = new THREE.Vector3(pFrom.x + 0.5, FWD_RAIL_Y, pFrom.z);
      const fwdEnd = new THREE.Vector3(pTo.x - 0.5, FWD_RAIL_Y, pTo.z);
      const bwdStart = new THREE.Vector3(pFrom.x + 0.5, BWD_RAIL_Y, pFrom.z);
      const bwdEnd = new THREE.Vector3(pTo.x - 0.5, BWD_RAIL_Y, pTo.z);

      const fwdGeom = new THREE.BufferGeometry().setFromPoints([fwdStart, fwdEnd]);
      const fwdLineMat = new THREE.LineBasicMaterial({
        color: PALETTE.phosphor,
        transparent: true,
        opacity: 0.55,
      });
      this.edgesGroup.add(new THREE.Line(fwdGeom, fwdLineMat));

      const bwdGeom = new THREE.BufferGeometry().setFromPoints([bwdStart, bwdEnd]);
      const bwdLineMat = new THREE.LineBasicMaterial({
        color: PALETTE.magenta,
        transparent: true,
        opacity: 0.65,
      });
      this.edgesGroup.add(new THREE.Line(bwdGeom, bwdLineMat));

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
        worldHeight: 0.19,
        fontPx: 25,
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

    // yhat -> loss connecting rails
    const lfStart = new THREE.Vector3(NODE_POS.yhat.x + 0.52, FWD_RAIL_Y, 0);
    const lfEnd = new THREE.Vector3(NODE_POS.loss.x - 0.45, FWD_RAIL_Y, 0);
    this.lossRailFwdMat = new THREE.LineBasicMaterial({
      color: PALETTE.cyan,
      transparent: true,
      opacity: 0.6,
    });
    this.edgesGroup.add(
      new THREE.Line(new THREE.BufferGeometry().setFromPoints([lfStart, lfEnd]), this.lossRailFwdMat),
    );

    const lbStart = new THREE.Vector3(NODE_POS.yhat.x + 0.52, BWD_RAIL_Y, 0);
    const lbEnd = new THREE.Vector3(NODE_POS.loss.x - 0.45, BWD_RAIL_Y, 0);
    this.lossRailBwdMat = new THREE.LineBasicMaterial({
      color: PALETTE.magenta,
      transparent: true,
      opacity: 0.85,
    });
    this.edgesGroup.add(
      new THREE.Line(new THREE.BufferGeometry().setFromPoints([lbStart, lbEnd]), this.lossRailBwdMat),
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
      const padGeom = new THREE.PlaneGeometry(1.95, 0.54);
      const fillMat = new THREE.MeshBasicMaterial({
        color: PALETTE.phosphor,
        transparent: true,
        opacity: 0.1,
        depthWrite: false,
        side: THREE.DoubleSide,
      });
      const fill = new THREE.Mesh(padGeom, fillMat);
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
        worldHeight: 0.21,
        fontPx: 27,
      });
      label.sprite.position.set(startX + i * stepX, 0.16, z);

      this.cornersGroup.add(fill, frame, label.sprite);
      this.cornerPads.push({ frameMat, fillMat, label, lastText: '' });
    }
  }
}
