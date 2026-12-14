import * as THREE from 'three';
import { disposeObject } from './dispose';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';
import type { PipelineBounds } from './types';

const GRID_STEP = 0.5;
const MAJOR_STEP = 2.5;
const QUANTIZE_UNIT = 5;
const MIN_SPAN_X = 50;
const MIN_SPAN_Z = 30;
const MIN_HEIGHT_Y = 10;
const MARGIN_XZ = 2.5;
const MARGIN_Y = 1.5;

export interface CadGridSpec {
  readonly minX: number;
  readonly maxX: number;
  readonly minZ: number;
  readonly maxZ: number;
  readonly height: number;
}

/**
 * Builds a rectangular CAD floor grid (minor + major lines), two back drafting walls
 * (`-Z` and `-X`), solid/dashed X/Y/Z axes, unit tick marks, and axis labels.
 */
export function buildCadGridGroup(spec: CadGridSpec): THREE.Group {
  const group = new THREE.Group();
  group.name = 'cad-grid';

  const { minX, maxX, minZ, maxZ, height } = spec;
  const minorPts: number[] = [];
  const majorPts: number[] = [];

  for (let x = minX; x <= maxX + 1e-6; x += GRID_STEP) {
    const isMajor = Math.abs(Math.round(x / MAJOR_STEP) * MAJOR_STEP - x) < 1e-4;
    const dst = isMajor ? majorPts : minorPts;
    dst.push(x, 0, minZ, x, 0, maxZ);
  }
  for (let z = minZ; z <= maxZ + 1e-6; z += GRID_STEP) {
    const isMajor = Math.abs(Math.round(z / MAJOR_STEP) * MAJOR_STEP - z) < 1e-4;
    const dst = isMajor ? majorPts : minorPts;
    dst.push(minX, 0, z, maxX, 0, z);
  }

  const minorGeom = new THREE.BufferGeometry();
  minorGeom.setAttribute('position', new THREE.Float32BufferAttribute(minorPts, 3));
  group.add(new THREE.LineSegments(minorGeom, new THREE.LineBasicMaterial({ color: PALETTE.gridMinor })));

  const majorGeom = new THREE.BufferGeometry();
  majorGeom.setAttribute('position', new THREE.Float32BufferAttribute(majorPts, 3));
  const majorLines = new THREE.LineSegments(
    majorGeom,
    new THREE.LineBasicMaterial({ color: PALETTE.gridMajor }),
  );
  majorLines.position.y = 0.002;
  group.add(majorLines);

  // Back drafting walls at minZ (XY plane) and minX (YZ plane)
  const wallPts: number[] = [];
  const wallStep = 1.0;
  for (let x = minX; x <= maxX + 1e-6; x += wallStep) {
    wallPts.push(x, 0, minZ, x, height, minZ);
  }
  for (let y = 0; y <= height + 1e-6; y += wallStep) {
    wallPts.push(minX, y, minZ, maxX, y, minZ);
    wallPts.push(minX, y, minZ, minX, y, maxZ);
  }
  for (let z = minZ; z <= maxZ + 1e-6; z += wallStep) {
    wallPts.push(minX, 0, z, minX, height, z);
  }
  const wallGeom = new THREE.BufferGeometry();
  wallGeom.setAttribute('position', new THREE.Float32BufferAttribute(wallPts, 3));
  group.add(new THREE.LineSegments(wallGeom, new THREE.LineBasicMaterial({ color: PALETTE.wall })));

  // Axes: positive solid, negative dashed for X and Z
  const axisSpecs: readonly {
    readonly dir: THREE.Vector3;
    readonly color: THREE.Color;
    readonly name: string;
    readonly posLen: number;
    readonly negLen: number;
  }[] = [
    { dir: new THREE.Vector3(1, 0, 0), color: PALETTE.amber, name: 'X', posLen: Math.max(1, maxX), negLen: Math.max(0, -minX) },
    { dir: new THREE.Vector3(0, 1, 0), color: PALETTE.phosphor, name: 'Y', posLen: height, negLen: 0 },
    { dir: new THREE.Vector3(0, 0, 1), color: PALETTE.cyan, name: 'Z', posLen: Math.max(1, maxZ), negLen: Math.max(0, -minZ) },
  ];

  for (const axis of axisSpecs) {
    const solid = new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(),
        axis.dir.clone().multiplyScalar(axis.posLen),
      ]),
      new THREE.LineBasicMaterial({ color: axis.color }),
    );
    group.add(solid);

    if (axis.negLen > 0) {
      const dashed = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints([
          new THREE.Vector3(),
          axis.dir.clone().multiplyScalar(-axis.negLen),
        ]),
        new THREE.LineDashedMaterial({
          color: axis.color,
          dashSize: 0.25,
          gapSize: 0.2,
          transparent: true,
          opacity: 0.6,
        }),
      );
      dashed.computeLineDistances();
      group.add(dashed);
    }

    const label = createTextSprite(axis.name, axis.color, 0.45);
    label.position.copy(axis.dir.clone().multiplyScalar(axis.posLen + 0.5));
    group.add(label);
  }

  // Unit tick marks along X and Z axes
  const ticks: number[] = [];
  const t = 0.12;
  for (let i = Math.ceil(minX); i <= Math.floor(maxX); i++) {
    if (i === 0) continue;
    const s = i % 5 === 0 ? t * 2 : t;
    ticks.push(i, 0.01, -s, i, 0.01, s);
  }
  for (let i = Math.ceil(minZ); i <= Math.floor(maxZ); i++) {
    if (i === 0) continue;
    const s = i % 5 === 0 ? t * 2 : t;
    ticks.push(-s, 0.01, i, s, 0.01, i);
  }
  const tickGeom = new THREE.BufferGeometry();
  tickGeom.setAttribute('position', new THREE.Float32BufferAttribute(ticks, 3));
  group.add(new THREE.LineSegments(tickGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })));

  return group;
}

/** Backward-compatible static square CAD grid factory. */
export function createCadGrid(size = 20, _divisions = 40, height = 8): THREE.Group {
  const half = size / 2;
  return buildCadGridGroup({ minX: -half, maxX: half, minZ: -half, maxZ: half, height });
}

/** Quantizes a `PipelineBounds` box into clean CAD grid extents enclosing all components. */
export function quantizeGridSpec(bounds: PipelineBounds): CadGridSpec {
  const rawMinX = Math.min(-MIN_SPAN_X / 2, bounds.minX - MARGIN_XZ);
  const rawMaxX = Math.max(MIN_SPAN_X / 2, bounds.maxX + MARGIN_XZ);
  const rawMinZ = Math.min(-MIN_SPAN_Z / 2, bounds.minZ - MARGIN_XZ);
  const rawMaxZ = Math.max(MIN_SPAN_Z / 2, bounds.maxZ + MARGIN_XZ);
  const rawHeight = Math.max(MIN_HEIGHT_Y, bounds.maxY + MARGIN_Y);

  const minX = Math.floor(rawMinX / QUANTIZE_UNIT) * QUANTIZE_UNIT;
  const maxX = Math.ceil(rawMaxX / QUANTIZE_UNIT) * QUANTIZE_UNIT;
  const minZ = Math.floor(rawMinZ / QUANTIZE_UNIT) * QUANTIZE_UNIT;
  const maxZ = Math.ceil(rawMaxZ / QUANTIZE_UNIT) * QUANTIZE_UNIT;
  const height = Math.ceil(rawHeight / 2) * 2;

  return { minX, maxX, minZ, maxZ, height };
}

/**
 * Dynamic CAD reference grid that automatically expands and contracts to enclose
 * all active pipeline components and expanded fixtures, with leak-free disposal.
 */
export class DynamicCadGrid {
  readonly root = new THREE.Group();
  private currentSpec: CadGridSpec;
  private gridGroup: THREE.Group;

  constructor(initialSpanX = MIN_SPAN_X, initialHeight = MIN_HEIGHT_Y, initialSpanZ = MIN_SPAN_Z) {
    this.root.name = 'dynamic-cad-grid';
    const halfX = initialSpanX / 2;
    const halfZ = initialSpanZ / 2;
    this.currentSpec = { minX: -halfX, maxX: halfX, minZ: -halfZ, maxZ: halfZ, height: initialHeight };
    this.gridGroup = buildCadGridGroup(this.currentSpec);
    this.root.add(this.gridGroup);
  }

  getSpec(): CadGridSpec {
    return this.currentSpec;
  }

  /** Rebuilds the grid only when the quantized bounds change. Returns true if rebuilt. */
  fitBounds(bounds: PipelineBounds): boolean {
    const next = quantizeGridSpec(bounds);
    if (
      next.minX === this.currentSpec.minX &&
      next.maxX === this.currentSpec.maxX &&
      next.minZ === this.currentSpec.minZ &&
      next.maxZ === this.currentSpec.maxZ &&
      next.height === this.currentSpec.height
    ) {
      return false;
    }
    this.currentSpec = next;
    disposeObject(this.gridGroup);
    this.root.remove(this.gridGroup);
    this.gridGroup = buildCadGridGroup(next);
    this.root.add(this.gridGroup);
    return true;
  }

  reset(): boolean {
    return this.fitBounds({
      minX: -MIN_SPAN_X / 2 + MARGIN_XZ,
      maxX: MIN_SPAN_X / 2 - MARGIN_XZ,
      minZ: -MIN_SPAN_Z / 2 + MARGIN_XZ,
      maxZ: MIN_SPAN_Z / 2 - MARGIN_XZ,
      maxY: MIN_HEIGHT_Y - MARGIN_Y,
    });
  }

  dispose(): void {
    disposeObject(this.root);
    this.root.clear();
  }
}
