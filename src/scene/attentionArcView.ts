import * as THREE from 'three';
import type { AttentionArcPayload } from '../telemetry/types';
import { disposeObject } from './dispose';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';
import type { ViewOptions, VisualizationScene } from './types';

const TOKEN_SPACING = 1.25;
const LANE_Z_SPACING = 2.8;
const COLUMN_HEIGHT = 0.7;
const ARC_SEGMENTS = 16;
const WEIGHT_THRESHOLD = 0.02;
const MAX_PULSES = 128;
const COLLECTOR_OFFSET_X = 1.65;
const COLLECTOR_Y = 1.45;
/** Each lane's label floats this high, this far left of the lane's first column. */
const LANE_LABEL_Y = 1.35;
const LANE_LABEL_INSET_X = 0.9;
const TITLE_MIN_Y = 4.9;
/** Gap kept between the title and the highest lane label in the ISO view, centre to centre. */
const TITLE_CLEARANCE = 0.55;
/**
 * In the ISO view (azimuth 45°, elevation atan(1/√2)) a point appears as much higher on screen for
 * each unit it sits left of or behind the origin as it would for half a unit of extra height.
 */
const ISO_RISE_PER_UNIT = 0.5;

const HEAD_COLORS: readonly THREE.Color[] = [PALETTE.cyan, PALETTE.magenta, PALETTE.phosphor, PALETTE.amber];

interface ActiveArc {
  readonly fromX: number;
  readonly toX: number;
  readonly laneZ: number;
  readonly apexY: number;
  readonly weight: number;
  readonly color: THREE.Color;
}

/**
 * 3D CAD visualization for multi-head causal self-attention: renders all attention
 * heads simultaneously on parallel Z-lanes over the shared token sequence, with
 * height-scaled quadratic Bezier arcs, additive pulses, and a converging
 * `CONCAT + FFN` collector block at the final token (`T-1`) feeding downstream `SOFTMAX`.
 */
export class AttentionArcView implements VisualizationScene<AttentionArcPayload> {
  readonly kind = 'attention-arc' as const;
  readonly root = new THREE.Group();

  private readonly columnsGroup = new THREE.Group();
  private readonly arcsGroup = new THREE.Group();
  private readonly pulseGroup = new THREE.Group();
  private activeArcs: ActiveArc[] = [];
  private pulsePoints: THREE.Points | null = null;
  private pulsePosAttr: THREE.BufferAttribute | null = null;
  private pulseColAttr: THREE.BufferAttribute | null = null;
  private collectorLocalPos = new THREE.Vector3(5.6, COLLECTOR_Y, 0);
  private elapsed = 0;
  private linksVisible = true;
  private pulsesVisible = true;

  constructor() {
    this.root.name = 'attention-arc';
    this.columnsGroup.name = 'attention-columns';
    this.arcsGroup.name = 'attention-arcs';
    this.pulseGroup.name = 'attention-pulses';
    this.root.add(this.columnsGroup, this.arcsGroup, this.pulseGroup);
  }

  /** Local-space anchor point on the right face of the `CONCAT + FFN` collector block. */
  getCollectorAnchorLocal(): THREE.Vector3 {
    return this.collectorLocalPos.clone();
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') {
      this.linksVisible = Boolean(value);
      this.arcsGroup.visible = this.linksVisible;
    } else if (key === 'pulses') {
      this.pulsesVisible = Boolean(value);
      this.pulseGroup.visible = this.pulsesVisible;
    }
  }

  apply(payload: AttentionArcPayload): void {
    clearGroupChildren(this.columnsGroup);
    clearGroupChildren(this.arcsGroup);
    clearGroupChildren(this.pulseGroup);
    this.activeArcs = [];
    this.pulsePoints = null;
    this.pulsePosAttr = null;
    this.pulseColAttr = null;

    const n = payload.tokens.length;
    if (n === 0) return;

    const headCount = Math.max(1, payload.headCount);
    const activeHead = Math.max(0, Math.min(headCount - 1, payload.activeHead));

    const xs: number[] = [];
    for (let i = 0; i < n; i++) {
      xs.push((i - (n - 1) / 2) * TOKEN_SPACING - 0.65);
    }

    const laneZs: number[] = [];
    for (let h = 0; h < headCount; h++) {
      laneZs.push((h - (headCount - 1) / 2) * LANE_Z_SPACING);
    }

    const header = createTextSprite(
      headCount > 1
        ? `MULTI-HEAD ATTENTION (${headCount} PARALLEL · FOCUS H${activeHead + 1})`
        : `HEAD 1/1`,
      PALETTE.cyan,
      0.3,
    );
    header.name = 'attention-title';
    // The lane labels sit left of the first column, so in the ISO view the back lane's label
    // climbs towards the title: the more tokens and lanes, the higher. Lift the title clear of it.
    const backLabelRise = ISO_RISE_PER_UNIT * (Math.abs(xs[0] - LANE_LABEL_INSET_X) + Math.abs(laneZs[0]));
    header.position.set(0, Math.max(TITLE_MIN_Y, LANE_LABEL_Y + backLabelRise + TITLE_CLEARANCE), 0);
    this.columnsGroup.add(header);

    const plinthBox = new THREE.BoxGeometry(0.42, COLUMN_HEIGHT, 0.42);
    const plinthEdges = new THREE.EdgesGeometry(plinthBox);
    plinthBox.dispose();

    const arcPositions: number[] = [];
    const arcColors: number[] = [];
    const tmpColor = new THREE.Color();

    // Render all attention heads simultaneously on parallel Z-lanes
    for (let h = 0; h < headCount; h++) {
      const z = laneZs[h];
      const headColor = HEAD_COLORS[h % HEAD_COLORS.length];
      const isActive = h === activeHead;
      const headBoost = isActive ? 1.0 : 0.62;

      // Lane header & floor track
      const laneLabel = createTextSprite(
        isActive ? `HEAD ${h + 1} [ACTIVE]` : `HEAD ${h + 1}`,
        headColor,
        0.24,
      );
      laneLabel.name = 'attention-lane-label';
      laneLabel.position.set(xs[0] - LANE_LABEL_INSET_X, LANE_LABEL_Y, z);
      this.columnsGroup.add(laneLabel);

      for (let i = 0; i < n; i++) {
        const x = xs[i];
        const isLastToken = i === n - 1;

        const frame = new THREE.LineSegments(
          plinthEdges.clone(),
          new THREE.LineBasicMaterial({ color: isLastToken ? PALETTE.amber : PALETTE.frame }),
        );
        frame.position.set(x, COLUMN_HEIGHT / 2, z);
        this.columnsGroup.add(frame);

        const core = new THREE.Mesh(
          new THREE.BoxGeometry(0.22, COLUMN_HEIGHT * 0.85, 0.22),
          new THREE.MeshBasicMaterial({
            color: isLastToken ? PALETTE.amber : headColor,
            transparent: true,
            opacity: (isLastToken ? 0.8 : 0.45) * headBoost,
          }),
        );
        core.position.set(x, COLUMN_HEIGHT / 2, z);
        this.columnsGroup.add(core);
      }

      const headOffset = h * n * n;
      for (let row = 0; row < n; row++) {
        for (let col = 0; col <= row; col++) {
          const idx = headOffset + row * n + col;
          if (idx >= payload.weights.length) continue;
          const w = payload.weights[idx];
          if (!Number.isFinite(w) || w < WEIGHT_THRESHOLD) continue;

          const fromX = xs[col];
          const toX = xs[row];
          const span = Math.abs(row - col);
          const apexY = COLUMN_HEIGHT + 0.6 + span * 0.48;
          const midX = (fromX + toX) * 0.5;
          const zCurve = row === col ? z + 0.42 : z;

          this.activeArcs.push({
            fromX,
            toX,
            laneZ: z,
            apexY,
            weight: w * headBoost,
            color: headColor,
          });

          tmpColor.copy(PALETTE.dim).lerp(col === row ? PALETTE.amber : headColor, Math.min(1, w * 1.4));
          const intensity = (0.25 + 0.75 * Math.min(1, w * 1.6)) * headBoost;

          for (let s = 0; s < ARC_SEGMENTS; s++) {
            const t0 = s / ARC_SEGMENTS;
            const t1 = (s + 1) / ARC_SEGMENTS;
            const p0 = evalBezier(fromX, COLUMN_HEIGHT, z, midX, apexY, zCurve, toX, COLUMN_HEIGHT, z, t0);
            const p1 = evalBezier(fromX, COLUMN_HEIGHT, z, midX, apexY, zCurve, toX, COLUMN_HEIGHT, z, t1);
            arcPositions.push(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]);
            arcColors.push(
              tmpColor.r * intensity,
              tmpColor.g * intensity,
              tmpColor.b * intensity,
              tmpColor.r * intensity,
              tmpColor.g * intensity,
              tmpColor.b * intensity,
            );
          }
        }
      }
    }
    plinthEdges.dispose();

    // Shared token labels along front edge & subtle cross-lane alignment rails
    const frontZ = laneZs[laneZs.length - 1] + 0.72;
    const crossRailPts: number[] = [];
    for (let i = 0; i < n; i++) {
      const x = xs[i];
      const tok = payload.tokens[i] === ' ' ? '␣' : payload.tokens[i] || '?';
      const tokLabel = createTextSprite(tok, i === n - 1 ? PALETTE.cyan : PALETTE.amber, 0.28);
      tokLabel.position.set(x, 0.2, frontZ);
      this.columnsGroup.add(tokLabel);

      if (headCount > 1) {
        crossRailPts.push(x, 0.03, laneZs[0], x, 0.03, laneZs[headCount - 1]);
      }
    }
    if (crossRailPts.length > 0) {
      const railGeom = new THREE.BufferGeometry();
      railGeom.setAttribute('position', new THREE.Float32BufferAttribute(crossRailPts, 3));
      this.columnsGroup.add(
        new THREE.LineSegments(
          railGeom,
          new THREE.LineBasicMaterial({ color: PALETTE.dim, transparent: true, opacity: 0.45 }),
        ),
      );
    }

    // Converging CONCAT + FFN collector block fed by the final token (T-1) of EVERY head
    const lastX = xs[n - 1];
    const collectorX = lastX + COLLECTOR_OFFSET_X;
    this.collectorLocalPos.set(collectorX + 0.35, COLLECTOR_Y, 0);

    const collBox = new THREE.BoxGeometry(0.62, 1.15, 0.9);
    const collEdges = new THREE.EdgesGeometry(collBox);
    collBox.dispose();
    const collFrame = new THREE.LineSegments(
      collEdges,
      new THREE.LineBasicMaterial({ color: PALETTE.phosphor }),
    );
    collFrame.position.set(collectorX, COLLECTOR_Y, 0);
    this.columnsGroup.add(collFrame);

    const collCore = new THREE.Mesh(
      new THREE.BoxGeometry(0.36, 0.85, 0.56),
      new THREE.MeshBasicMaterial({ color: PALETTE.phosphor, transparent: true, opacity: 0.55 }),
    );
    collCore.position.set(collectorX, COLLECTOR_Y, 0);
    this.columnsGroup.add(collCore);

    const collStand = new THREE.BufferGeometry();
    collStand.setAttribute(
      'position',
      new THREE.Float32BufferAttribute([collectorX, 0, 0, collectorX, COLLECTOR_Y - 0.575, 0], 3),
    );
    this.columnsGroup.add(new THREE.LineSegments(collStand, new THREE.LineBasicMaterial({ color: PALETTE.frame })));

    const collLabel = createTextSprite('CONCAT + FFN', PALETTE.phosphor, 0.24);
    collLabel.position.set(collectorX, COLLECTOR_Y + 0.95, 0);
    this.columnsGroup.add(collLabel);

    // Converging bus lines from each head's final token (T-1) into CONCAT + FFN
    for (let h = 0; h < headCount; h++) {
      const z = laneZs[h];
      const headColor = HEAD_COLORS[h % HEAD_COLORS.length];
      const midX = (lastX + collectorX) * 0.5;
      const midY = (COLUMN_HEIGHT + COLLECTOR_Y) * 0.5 + 0.25;
      for (let s = 0; s < 10; s++) {
        const t0 = s / 10;
        const t1 = (s + 1) / 10;
        const p0 = evalBezier(lastX, COLUMN_HEIGHT, z, midX, midY, z * 0.5, collectorX - 0.31, COLLECTOR_Y, 0, t0);
        const p1 = evalBezier(lastX, COLUMN_HEIGHT, z, midX, midY, z * 0.5, collectorX - 0.31, COLLECTOR_Y, 0, t1);
        arcPositions.push(p0[0], p0[1], p0[2], p1[0], p1[1], p1[2]);
        arcColors.push(
          headColor.r * 0.9,
          headColor.g * 0.9,
          headColor.b * 0.9,
          PALETTE.phosphor.r * 0.9,
          PALETTE.phosphor.g * 0.9,
          PALETTE.phosphor.b * 0.9,
        );
      }
    }

    if (arcPositions.length > 0) {
      const arcGeom = new THREE.BufferGeometry();
      arcGeom.setAttribute('position', new THREE.Float32BufferAttribute(arcPositions, 3));
      arcGeom.setAttribute('color', new THREE.Float32BufferAttribute(arcColors, 3));
      this.arcsGroup.add(
        new THREE.LineSegments(
          arcGeom,
          new THREE.LineBasicMaterial({
            vertexColors: true,
            transparent: true,
            blending: THREE.AdditiveBlending,
            depthWrite: false,
          }),
        ),
      );
    }

    this.activeArcs.sort((a, b) => b.weight - a.weight);
    if (this.activeArcs.length > MAX_PULSES) {
      this.activeArcs.length = MAX_PULSES;
    }

    if (this.activeArcs.length > 0) {
      const pulseGeom = new THREE.BufferGeometry();
      this.pulsePosAttr = new THREE.BufferAttribute(new Float32Array(this.activeArcs.length * 3), 3);
      this.pulseColAttr = new THREE.BufferAttribute(new Float32Array(this.activeArcs.length * 3), 3);
      this.pulsePosAttr.setUsage(THREE.DynamicDrawUsage);
      this.pulseColAttr.setUsage(THREE.DynamicDrawUsage);
      pulseGeom.setAttribute('position', this.pulsePosAttr);
      pulseGeom.setAttribute('color', this.pulseColAttr);
      pulseGeom.setDrawRange(0, this.activeArcs.length);
      this.pulsePoints = new THREE.Points(
        pulseGeom,
        new THREE.PointsMaterial({
          size: 6,
          sizeAttenuation: false,
          vertexColors: true,
          transparent: true,
          blending: THREE.AdditiveBlending,
          depthWrite: false,
        }),
      );
      this.pulsePoints.frustumCulled = false;
      this.pulseGroup.add(this.pulsePoints);
      this.updatePulseBuffers();
    }

    this.arcsGroup.visible = this.linksVisible;
    this.pulseGroup.visible = this.pulsesVisible;
  }

  clearTransient(): void {
    this.elapsed = 0;
    this.activeArcs = [];
    this.pulsePoints?.geometry.setDrawRange(0, 0);
  }

  update(dt: number): void {
    this.elapsed += dt;
    this.updatePulseBuffers();
  }

  getFootprint() {
    return { widthX: 13.0, depthZ: 7.5, heightY: 6.0 };
  }

  getBounds() {
    return { minX: -6.5, maxX: 6.5, minZ: -3.75, maxZ: 3.75, maxY: 6.0 };
  }

  dispose(): void {
    this.activeArcs = [];
    this.pulsePoints = null;
    this.pulsePosAttr = null;
    this.pulseColAttr = null;
    disposeObject(this.root);
  }

  private updatePulseBuffers(): void {
    if (!this.pulsePosAttr || !this.pulseColAttr || this.activeArcs.length === 0) return;
    const pos = this.pulsePosAttr.array as Float32Array;
    const col = this.pulseColAttr.array as Float32Array;

    for (let i = 0; i < this.activeArcs.length; i++) {
      const arc = this.activeArcs[i];
      const t = (this.elapsed * 0.75 + i * 0.13) % 1;
      const midX = (arc.fromX + arc.toX) * 0.5;
      const zCurve = arc.fromX === arc.toX ? arc.laneZ + 0.42 : arc.laneZ;
      const pt = evalBezier(
        arc.fromX,
        COLUMN_HEIGHT,
        arc.laneZ,
        midX,
        arc.apexY,
        zCurve,
        arc.toX,
        COLUMN_HEIGHT,
        arc.laneZ,
        t,
      );
      const fade = Math.sin(Math.PI * t) * Math.min(1, 0.4 + arc.weight);
      pos[i * 3] = pt[0];
      pos[i * 3 + 1] = pt[1];
      pos[i * 3 + 2] = pt[2];
      col[i * 3] = arc.color.r * fade;
      col[i * 3 + 1] = arc.color.g * fade;
      col[i * 3 + 2] = arc.color.b * fade;
    }

    this.pulsePosAttr.needsUpdate = true;
    this.pulseColAttr.needsUpdate = true;
  }
}

function evalBezier(
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
  x2: number,
  y2: number,
  z2: number,
  t: number,
): readonly [number, number, number] {
  const u = 1 - t;
  return [
    u * u * x0 + 2 * u * t * x1 + t * t * x2,
    u * u * y0 + 2 * u * t * y1 + t * t * y2,
    u * u * z0 + 2 * u * t * z1 + t * t * z2,
  ];
}

function clearGroupChildren(group: THREE.Group): void {
  for (const child of [...group.children]) {
    disposeObject(child);
  }
}
