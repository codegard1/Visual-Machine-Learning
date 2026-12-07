import * as THREE from 'three';
import type { AttentionArcPayload } from '../telemetry/types';
import { disposeObject } from './dispose';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';
import type { ViewOptions, VisualizationScene } from './types';

const TOKEN_SPACING = 1.35;
const COLUMN_HEIGHT = 0.7;
const ARC_SEGMENTS = 16;
const WEIGHT_THRESHOLD = 0.02;
const MAX_PULSES = 96;

interface ActiveArc {
  readonly fromX: number;
  readonly toX: number;
  readonly apexY: number;
  readonly weight: number;
}

/**
 * 3D CAD visualization for causal self-attention: a row of token columns
 * connected by height-scaled quadratic Bezier arcs and traveling additive pulses.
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

    const header = createTextSprite(
      `HEAD ${payload.activeHead + 1}/${Math.max(1, payload.headCount)}`,
      PALETTE.cyan,
      0.34,
    );
    header.position.set(0, 4.6, 0);
    this.columnsGroup.add(header);

    const xs: number[] = [];
    const plinthBox = new THREE.BoxGeometry(0.45, COLUMN_HEIGHT, 0.45);
    const plinthEdges = new THREE.EdgesGeometry(plinthBox);
    plinthBox.dispose();

    for (let i = 0; i < n; i++) {
      const x = (i - (n - 1) / 2) * TOKEN_SPACING;
      xs.push(x);

      const frame = new THREE.LineSegments(
        plinthEdges.clone(),
        new THREE.LineBasicMaterial({ color: PALETTE.frame }),
      );
      frame.position.set(x, COLUMN_HEIGHT / 2, 0);
      this.columnsGroup.add(frame);

      const core = new THREE.Mesh(
        new THREE.BoxGeometry(0.24, COLUMN_HEIGHT * 0.85, 0.24),
        new THREE.MeshBasicMaterial({ color: PALETTE.phosphor, transparent: true, opacity: 0.45 }),
      );
      core.position.set(x, COLUMN_HEIGHT / 2, 0);
      this.columnsGroup.add(core);

      const tokLabel = createTextSprite(payload.tokens[i] || '?', PALETTE.amber, 0.3);
      tokLabel.position.set(x, 0.2, 0.65);
      this.columnsGroup.add(tokLabel);
    }
    plinthEdges.dispose();

    const head = Math.max(0, Math.min(payload.headCount - 1, payload.activeHead));
    const headOffset = head * n * n;
    const arcPositions: number[] = [];
    const arcColors: number[] = [];
    const tmpColor = new THREE.Color();

    for (let row = 0; row < n; row++) {
      for (let col = 0; col <= row; col++) {
        const idx = headOffset + row * n + col;
        if (idx >= payload.weights.length) continue;
        const w = payload.weights[idx];
        if (!Number.isFinite(w) || w < WEIGHT_THRESHOLD) continue;

        const fromX = xs[col];
        const toX = xs[row];
        const span = Math.abs(row - col);
        const apexY = COLUMN_HEIGHT + 0.65 + span * 0.52;
        const midX = (fromX + toX) * 0.5;
        const zOffset = row === col ? 0.55 : 0;

        this.activeArcs.push({ fromX, toX, apexY, weight: w });

        tmpColor.copy(PALETTE.dim).lerp(col === row ? PALETTE.amber : PALETTE.cyan, Math.min(1, w * 1.4));
        const intensity = 0.25 + 0.75 * Math.min(1, w * 1.6);

        for (let s = 0; s < ARC_SEGMENTS; s++) {
          const t0 = s / ARC_SEGMENTS;
          const t1 = (s + 1) / ARC_SEGMENTS;
          const p0 = evalBezier(fromX, COLUMN_HEIGHT, 0, midX, apexY, zOffset, toX, COLUMN_HEIGHT, 0, t0);
          const p1 = evalBezier(fromX, COLUMN_HEIGHT, 0, midX, apexY, zOffset, toX, COLUMN_HEIGHT, 0, t1);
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
    return { widthX: 11.0, depthZ: 8.5, heightY: 6.0 };
  }

  getBounds() {
    return { minX: -5.5, maxX: 5.5, minZ: -4.25, maxZ: 4.25, maxY: 6.0 };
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
      const zOffset = arc.fromX === arc.toX ? 0.55 : 0;
      const pt = evalBezier(
        arc.fromX,
        COLUMN_HEIGHT,
        0,
        midX,
        arc.apexY,
        zOffset,
        arc.toX,
        COLUMN_HEIGHT,
        0,
        t,
      );
      const fade = Math.sin(Math.PI * t) * Math.min(1, 0.4 + arc.weight);
      pos[i * 3] = pt[0];
      pos[i * 3 + 1] = pt[1];
      pos[i * 3 + 2] = pt[2];
      col[i * 3] = PALETTE.cyan.r * fade;
      col[i * 3 + 1] = PALETTE.cyan.g * fade;
      col[i * 3 + 2] = PALETTE.cyan.b * fade;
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
