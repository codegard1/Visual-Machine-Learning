import * as THREE from 'three';
import type { LossSurfacePayload, PaletteColorKey } from '../telemetry/types';
import { disposeObject } from './dispose';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';
import type { ViewOptions, VisualizationScene } from './types';

const WORLD_HALF_EXTENT = 6;
const HEIGHT_MIN_Y = 0.2;
const HEIGHT_SPAN_Y = 4.4;
const FLOOR_Y = 0.03;
const CONTOUR_LEVELS = [0.12, 0.25, 0.4, 0.58, 0.76, 0.9] as const;

interface SurfaceScale {
  readonly xMin: number;
  readonly xSpan: number;
  readonly zMin: number;
  readonly zSpan: number;
  readonly hMin: number;
  readonly hSpan: number;
  readonly flat: boolean;
  readonly heightScale: 'linear' | 'log';
}

interface SurfaceCache {
  readonly gridWidth: number;
  readonly gridDepth: number;
  readonly xMin: number;
  readonly xMax: number;
  readonly zMin: number;
  readonly zMax: number;
  readonly heightScale: 'linear' | 'log';
  readonly heights: Float32Array;
}

interface HeadAnimationState {
  readonly id: string;
  readonly curr: THREE.Vector3;
  readonly target: THREE.Vector3;
  readonly group: THREE.Group;
  readonly dropLine: THREE.Line;
  readonly dropCoords: Float32Array;
}

/**
 * 3D CAD visualization for optimization loss landscapes: wireframe heightfield
 * grid, subtle translucent surface, floor contour isolines, and multi-optimizer
 * descent trails with head markers and floor drop-lines.
 */
export class LossSurfaceView implements VisualizationScene<LossSurfacePayload> {
  readonly kind = 'loss-surface' as const;
  readonly root = new THREE.Group();

  private readonly surfaceGroup = new THREE.Group();
  private readonly trajectoriesGroup = new THREE.Group();
  private readonly headGroup = new THREE.Group();
  private readonly headBrackets: THREE.LineSegments[] = [];
  private readonly headStates: HeadAnimationState[] = [];
  private readonly prevPositions = new Map<string, THREE.Vector3>();
  private surfaceCache: SurfaceCache | null = null;
  private scale: SurfaceScale = {
    xMin: -4,
    xSpan: 8,
    zMin: -4,
    zSpan: 8,
    hMin: 0,
    hSpan: 1,
    flat: true,
    heightScale: 'linear',
  };
  private elapsed = 0;

  constructor() {
    this.root.name = 'loss-surface';
    this.surfaceGroup.name = 'loss-surface-mesh';
    this.trajectoriesGroup.name = 'loss-surface-trajectories';
    this.headGroup.name = 'loss-surface-heads';
    this.root.add(this.surfaceGroup, this.trajectoriesGroup, this.headGroup);
  }

  setOption<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void {
    if (key === 'links') {
      this.surfaceGroup.visible = Boolean(value);
    } else if (key === 'pulses') {
      this.headGroup.visible = Boolean(value);
    }
  }

  apply(payload: LossSurfacePayload): void {
    const surfaceChanged = !matchesSurfaceCache(this.surfaceCache, payload);
    const nextScale = computeScale(payload);
    const scaleChanged =
      surfaceChanged ||
      Math.abs(nextScale.hMin - this.scale.hMin) > 1e-4 ||
      Math.abs(nextScale.hSpan - this.scale.hSpan) > 1e-4;
    if (payload.step === 0 || surfaceChanged) {
      this.prevPositions.clear();
    }
    if (scaleChanged) {
      this.surfaceCache = snapshotSurfaceCache(payload);
      this.scale = nextScale;
      this.rebuildSurface(payload, this.scale);
    }
    this.rebuildTrajectories(payload, this.scale);
  }

  clearTransient(): void {
    clearGroupChildren(this.trajectoriesGroup);
    clearGroupChildren(this.headGroup);
    this.headBrackets.length = 0;
    this.headStates.length = 0;
    this.prevPositions.clear();
  }

  update(dt: number): void {
    this.elapsed += dt;
    const pulse = 1 + 0.12 * Math.sin(this.elapsed * 5);
    for (const bracket of this.headBrackets) {
      bracket.scale.setScalar(pulse);
    }

    const alpha = dt >= 0.2 ? 1 : 1 - Math.exp(-18 * Math.max(0, dt));
    for (const hs of this.headStates) {
      if (alpha >= 1) {
        hs.curr.copy(hs.target);
      } else {
        hs.curr.lerp(hs.target, alpha);
      }
      hs.group.position.copy(hs.curr);
      hs.dropCoords[0] = hs.curr.x;
      hs.dropCoords[1] = hs.curr.y;
      hs.dropCoords[2] = hs.curr.z;
      hs.dropCoords[3] = hs.curr.x;
      hs.dropCoords[4] = FLOOR_Y;
      hs.dropCoords[5] = hs.curr.z;
      const attr = hs.dropLine.geometry.getAttribute('position') as THREE.BufferAttribute;
      attr.needsUpdate = true;

      let cached = this.prevPositions.get(hs.id);
      if (!cached) {
        cached = new THREE.Vector3();
        this.prevPositions.set(hs.id, cached);
      }
      cached.copy(hs.curr);
    }
  }

  getFootprint() {
    return { widthX: 10.5, depthZ: 10.5, heightY: 5.5 };
  }

  getBounds() {
    return { minX: -5.25, maxX: 5.25, minZ: -5.25, maxZ: 5.25, maxY: 5.5 };
  }

  dispose(): void {
    this.surfaceCache = null;
    this.headBrackets.length = 0;
    this.headStates.length = 0;
    this.prevPositions.clear();
    disposeObject(this.root);
  }

  private mapX(rawX: number, scale: SurfaceScale): number {
    return ((rawX - scale.xMin) / scale.xSpan - 0.5) * 2 * WORLD_HALF_EXTENT;
  }

  private mapZ(rawZ: number, scale: SurfaceScale): number {
    return ((rawZ - scale.zMin) / scale.zSpan - 0.5) * 2 * WORLD_HALF_EXTENT;
  }

  private mapY(rawH: number, scale: SurfaceScale): number {
    if (scale.flat) return HEIGHT_MIN_Y + HEIGHT_SPAN_Y * 0.4;
    const rawNorm = Math.max(0, Math.min(1, (rawH - scale.hMin) / scale.hSpan));
    const norm = applyHeightScale(rawNorm, scale.heightScale);
    return HEIGHT_MIN_Y + norm * HEIGHT_SPAN_Y;
  }

  private rebuildSurface(payload: LossSurfacePayload, scale: SurfaceScale): void {
    clearGroupChildren(this.surfaceGroup);
    const { gridWidth: cols, gridDepth: rows, heights } = payload;
    if (cols < 2 || rows < 2 || heights.length < rows * cols) return;

    const vertexPositions = new Float32Array(rows * cols * 3);
    const vertexColors = new Float32Array(rows * cols * 3);
    const normHeights = new Float32Array(rows * cols);
    const tmpColor = new THREE.Color();

    for (let r = 0; r < rows; r++) {
      const zWorld = ((r / (rows - 1)) - 0.5) * 2 * WORLD_HALF_EXTENT;
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        const xWorld = ((c / (cols - 1)) - 0.5) * 2 * WORLD_HALF_EXTENT;
        const rawH = heights[idx];
        const rawNorm = scale.flat ? 0.4 : Math.max(0, Math.min(1, (rawH - scale.hMin) / scale.hSpan));
        const norm = scale.flat ? 0.4 : applyHeightScale(rawNorm, scale.heightScale);
        normHeights[idx] = norm;

        vertexPositions[idx * 3] = xWorld;
        vertexPositions[idx * 3 + 1] = this.mapY(rawH, scale);
        vertexPositions[idx * 3 + 2] = zWorld;

        sampleHeightColor(norm, tmpColor);
        vertexColors[idx * 3] = tmpColor.r;
        vertexColors[idx * 3 + 1] = tmpColor.g;
        vertexColors[idx * 3 + 2] = tmpColor.b;
      }
    }

    // Translucent shaded surface mesh
    const triIndices: number[] = [];
    for (let r = 0; r < rows - 1; r++) {
      for (let c = 0; c < cols - 1; c++) {
        const a = r * cols + c;
        const b = a + 1;
        const d = (r + 1) * cols + c;
        const e = d + 1;
        triIndices.push(a, d, b, b, d, e);
      }
    }
    const surfGeom = new THREE.BufferGeometry();
    surfGeom.setAttribute('position', new THREE.BufferAttribute(vertexPositions, 3));
    surfGeom.setAttribute('color', new THREE.BufferAttribute(vertexColors, 3));
    surfGeom.setIndex(triIndices);
    const surfMesh = new THREE.Mesh(
      surfGeom,
      new THREE.MeshBasicMaterial({
        vertexColors: true,
        transparent: true,
        opacity: 0.12,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    this.surfaceGroup.add(surfMesh);

    // Wireframe grid segments
    const wirePos: number[] = [];
    const wireCol: number[] = [];
    const pushSeg = (i0: number, i1: number): void => {
      wirePos.push(
        vertexPositions[i0 * 3],
        vertexPositions[i0 * 3 + 1],
        vertexPositions[i0 * 3 + 2],
        vertexPositions[i1 * 3],
        vertexPositions[i1 * 3 + 1],
        vertexPositions[i1 * 3 + 2],
      );
      wireCol.push(
        vertexColors[i0 * 3],
        vertexColors[i0 * 3 + 1],
        vertexColors[i0 * 3 + 2],
        vertexColors[i1 * 3],
        vertexColors[i1 * 3 + 1],
        vertexColors[i1 * 3 + 2],
      );
    };
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const idx = r * cols + c;
        if (c + 1 < cols) pushSeg(idx, idx + 1);
        if (r + 1 < rows) pushSeg(idx, idx + cols);
      }
    }
    const wireGeom = new THREE.BufferGeometry();
    wireGeom.setAttribute('position', new THREE.Float32BufferAttribute(wirePos, 3));
    wireGeom.setAttribute('color', new THREE.Float32BufferAttribute(wireCol, 3));
    this.surfaceGroup.add(
      new THREE.LineSegments(
        wireGeom,
        new THREE.LineBasicMaterial({
          vertexColors: true,
          transparent: true,
          opacity: 0.72,
        }),
      ),
    );

    // Floor contour isolines via marching squares
    const contourPos: number[] = [];
    const contourCol: number[] = [];
    for (const level of CONTOUR_LEVELS) {
      sampleHeightColor(level, tmpColor);
      for (let r = 0; r < rows - 1; r++) {
        const z0 = ((r / (rows - 1)) - 0.5) * 2 * WORLD_HALF_EXTENT;
        const z1 = (((r + 1) / (rows - 1)) - 0.5) * 2 * WORLD_HALF_EXTENT;
        for (let c = 0; c < cols - 1; c++) {
          const x0 = ((c / (cols - 1)) - 0.5) * 2 * WORLD_HALF_EXTENT;
          const x1 = (((c + 1) / (cols - 1)) - 0.5) * 2 * WORLD_HALF_EXTENT;
          const v00 = normHeights[r * cols + c];
          const v10 = normHeights[r * cols + c + 1];
          const v01 = normHeights[(r + 1) * cols + c];
          const v11 = normHeights[(r + 1) * cols + c + 1];
          const crossings = cellIsoCrossings(x0, z0, x1, z1, v00, v10, v11, v01, level);
          for (let i = 0; i + 1 < crossings.length; i += 2) {
            const p0 = crossings[i];
            const p1 = crossings[i + 1];
            contourPos.push(p0[0], FLOOR_Y, p0[1], p1[0], FLOOR_Y, p1[1]);
            contourCol.push(tmpColor.r, tmpColor.g, tmpColor.b, tmpColor.r, tmpColor.g, tmpColor.b);
          }
        }
      }
    }
    if (contourPos.length > 0) {
      const contourGeom = new THREE.BufferGeometry();
      contourGeom.setAttribute('position', new THREE.Float32BufferAttribute(contourPos, 3));
      contourGeom.setAttribute('color', new THREE.Float32BufferAttribute(contourCol, 3));
      this.surfaceGroup.add(
        new THREE.LineSegments(
          contourGeom,
          new THREE.LineBasicMaterial({
            vertexColors: true,
            transparent: true,
            opacity: 0.45,
          }),
        ),
      );
    }
  }

  private rebuildTrajectories(payload: LossSurfacePayload, scale: SurfaceScale): void {
    clearGroupChildren(this.trajectoriesGroup);
    clearGroupChildren(this.headGroup);
    this.headBrackets.length = 0;
    this.headStates.length = 0;

    for (const traj of payload.trajectories) {
      const pointCount = Math.floor(traj.points.length / 3);
      if (pointCount === 0) continue;

      const color = getPaletteColor(traj.colorKey);
      const lineCoords = new Float32Array(pointCount * 3);
      for (let i = 0; i < pointCount; i++) {
        lineCoords[i * 3] = this.mapX(traj.points[i * 3], scale);
        lineCoords[i * 3 + 1] = this.mapY(traj.points[i * 3 + 1], scale) + 0.04;
        lineCoords[i * 3 + 2] = this.mapZ(traj.points[i * 3 + 2], scale);
      }

      const lineGeom = new THREE.BufferGeometry();
      lineGeom.setAttribute('position', new THREE.BufferAttribute(lineCoords, 3));
      this.trajectoriesGroup.add(
        new THREE.Line(lineGeom, new THREE.LineBasicMaterial({ color })),
      );

      const lastOffset = (pointCount - 1) * 3;
      const hx = lineCoords[lastOffset];
      const hy = lineCoords[lastOffset + 1];
      const hz = lineCoords[lastOffset + 2];
      const target = new THREE.Vector3(hx, hy, hz);
      const prev = this.prevPositions.get(traj.id);
      const curr = prev ? prev.clone() : target.clone();
      if (!prev) {
        this.prevPositions.set(traj.id, curr.clone());
      }

      const itemGroup = new THREE.Group();
      itemGroup.position.copy(curr);

      const headCube = new THREE.Mesh(
        new THREE.BoxGeometry(0.22, 0.22, 0.22),
        new THREE.MeshBasicMaterial({ color }),
      );
      itemGroup.add(headCube);

      const bracketBox = new THREE.BoxGeometry(0.36, 0.36, 0.36);
      const bracketEdges = new THREE.EdgesGeometry(bracketBox);
      bracketBox.dispose();
      const bracket = new THREE.LineSegments(
        bracketEdges,
        new THREE.LineBasicMaterial({ color }),
      );
      this.headBrackets.push(bracket);
      itemGroup.add(bracket);

      if (traj.velocity && Number.isFinite(traj.velocity[0]) && Number.isFinite(traj.velocity[1])) {
        const vx = (traj.velocity[0] / scale.xSpan) * 2 * WORLD_HALF_EXTENT;
        const vz = (traj.velocity[1] / scale.zSpan) * 2 * WORLD_HALF_EXTENT;
        const vLen = Math.hypot(vx, vz);
        if (Number.isFinite(vLen) && vLen > 1e-4) {
          const ux = vx / vLen;
          const uz = vz / vLen;
          const arrowLen = Math.max(0.35, Math.min(1.15, vLen * 1.4));
          const tipX = ux * arrowLen;
          const tipZ = uz * arrowLen;
          const wingBack = 0.16;
          const wingSide = 0.1;
          const px = -uz;
          const pz = ux;
          const arrowVerts = new Float32Array([
            0, 0.02, 0, tipX, 0.02, tipZ,
            tipX, 0.02, tipZ, tipX - ux * wingBack + px * wingSide, 0.02, tipZ - uz * wingBack + pz * wingSide,
            tipX, 0.02, tipZ, tipX - ux * wingBack - px * wingSide, 0.02, tipZ - uz * wingBack - pz * wingSide,
          ]);
          const arrowGeom = new THREE.BufferGeometry();
          arrowGeom.setAttribute('position', new THREE.BufferAttribute(arrowVerts, 3));
          itemGroup.add(
            new THREE.LineSegments(arrowGeom, new THREE.LineBasicMaterial({ color })),
          );
        }
      }

      const label = createTextSprite(`${traj.label} ${traj.currentLoss.toFixed(2)}`, color, 0.28);
      label.position.set(0, 0.42, 0);
      itemGroup.add(label);
      this.headGroup.add(itemGroup);

      const dropCoords = new Float32Array([
        curr.x, curr.y, curr.z,
        curr.x, FLOOR_Y, curr.z,
      ]);
      const dropGeom = new THREE.BufferGeometry();
      dropGeom.setAttribute('position', new THREE.BufferAttribute(dropCoords, 3));
      const dropLine = new THREE.Line(
        dropGeom,
        new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.55 }),
      );
      this.headGroup.add(dropLine);

      this.headStates.push({
        id: traj.id,
        curr,
        target,
        group: itemGroup,
        dropLine,
        dropCoords,
      });
    }
  }
}

function applyHeightScale(norm: number, mode: 'linear' | 'log'): number {
  if (mode !== 'log') return norm;
  return Math.log1p(norm * 18) / Math.log1p(18);
}

function computeScale(payload: LossSurfacePayload): SurfaceScale {
  const xMin = payload.xRange[0];
  const xSpan = Math.max(Math.abs(payload.xRange[1] - payload.xRange[0]), 1e-6);
  const zMin = payload.zRange[0];
  const zSpan = Math.max(Math.abs(payload.zRange[1] - payload.zRange[0]), 1e-6);
  const heightScale = payload.heightScale ?? 'linear';

  let hMin = Infinity;
  let hMax = -Infinity;
  for (let i = 0; i < payload.heights.length; i++) {
    const h = payload.heights[i];
    if (!Number.isFinite(h)) continue;
    if (h < hMin) hMin = h;
    if (h > hMax) hMax = h;
  }
  // Include trajectory losses so optimizers descending below a 2D slice never clamp to the floor.
  for (const traj of payload.trajectories) {
    for (let i = 1; i < traj.points.length; i += 3) {
      const h = traj.points[i];
      if (!Number.isFinite(h)) continue;
      if (h < hMin) hMin = h;
      if (h > hMax) hMax = h;
    }
  }
  if (!Number.isFinite(hMin)) {
    return { xMin, xSpan, zMin, zSpan, hMin: 0, hSpan: 1, flat: true, heightScale };
  }
  const diff = hMax - hMin;
  return {
    xMin,
    xSpan,
    zMin,
    zSpan,
    hMin,
    hSpan: Math.max(diff, 1e-6),
    flat: diff < 1e-9,
    heightScale,
  };
}

function matchesSurfaceCache(cache: SurfaceCache | null, payload: LossSurfacePayload): boolean {
  const heightScale = payload.heightScale ?? 'linear';
  if (
    !cache ||
    cache.gridWidth !== payload.gridWidth ||
    cache.gridDepth !== payload.gridDepth ||
    cache.heightScale !== heightScale ||
    !Object.is(cache.xMin, payload.xRange[0]) ||
    !Object.is(cache.xMax, payload.xRange[1]) ||
    !Object.is(cache.zMin, payload.zRange[0]) ||
    !Object.is(cache.zMax, payload.zRange[1]) ||
    cache.heights.length !== payload.heights.length
  ) {
    return false;
  }
  for (let i = 0; i < payload.heights.length; i++) {
    if (!Object.is(cache.heights[i], payload.heights[i])) return false;
  }
  return true;
}

function snapshotSurfaceCache(payload: LossSurfacePayload): SurfaceCache {
  return {
    gridWidth: payload.gridWidth,
    gridDepth: payload.gridDepth,
    xMin: payload.xRange[0],
    xMax: payload.xRange[1],
    zMin: payload.zRange[0],
    zMax: payload.zRange[1],
    heightScale: payload.heightScale ?? 'linear',
    heights: payload.heights.slice(),
  };
}

function sampleHeightColor(norm: number, out: THREE.Color): void {
  const t = Math.max(0, Math.min(1, norm));
  if (t < 0.5) {
    out.copy(PALETTE.frame).lerp(PALETTE.cyan, t * 2);
  } else {
    out.copy(PALETTE.cyan).lerp(PALETTE.amber, (t - 0.5) * 2);
  }
}

function cellIsoCrossings(
  x0: number,
  z0: number,
  x1: number,
  z1: number,
  v00: number,
  v10: number,
  v11: number,
  v01: number,
  level: number,
): [number, number][] {
  const edges: [number, number][] = [];
  const interp = (a: number, b: number): number => {
    const d = b - a;
    return Math.abs(d) < 1e-9 ? 0.5 : Math.max(0, Math.min(1, (level - a) / d));
  };
  if ((v00 < level) !== (v10 < level)) edges.push([x0 + interp(v00, v10) * (x1 - x0), z0]);
  if ((v10 < level) !== (v11 < level)) edges.push([x1, z0 + interp(v10, v11) * (z1 - z0)]);
  if ((v11 < level) !== (v01 < level)) edges.push([x1 - interp(v11, v01) * (x1 - x0), z1]);
  if ((v01 < level) !== (v00 < level)) edges.push([x0, z1 - interp(v01, v00) * (z1 - z0)]);
  return edges;
}

function getPaletteColor(key: PaletteColorKey): THREE.Color {
  return PALETTE[key] ?? PALETTE.phosphor;
}

function clearGroupChildren(group: THREE.Group): void {
  for (const child of [...group.children]) {
    disposeObject(child);
  }
}
