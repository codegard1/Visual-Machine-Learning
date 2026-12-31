import * as THREE from 'three';
import { disposeObject } from '../../scene/dispose';
import { PALETTE } from '../../scene/palette';
import {
  createDynamicTextSprite,
  createTextSprite,
  type DynamicTextSprite,
} from '../../scene/textSprite';
import type { PipelineBounds, VisualizationSceneHandle } from '../../scene/types';
import { BAARLE_PARCELS, baarleParcelProbes } from './baarleMap';
import { BORDER_LATTICE_RES, type BorderNetPayload } from './borderNetEngine';

/** World units per map unit: the map's -1..1 square becomes a plate this many units each way. */
export const MAP_WORLD_SCALE = 3.6;

/** Heights of the flat layers above the floor, low to high, so they never fight for depth. */
const FRAME_Y = 0.02;
const SURFACE_Y = 0.03;
const FOLD_Y = 0.045;
const CUT_Y = 0.06;
const OUTLINE_Y = 0.075;
const LABEL_Y = 0.2;
/** Parcels lower than this (in map units) get their name above them instead of on top. */
const SMALL_PARCEL_HEIGHT = 0.14;

/** At full relief a network output of this size (either sign) stands this far off the floor. */
const RELIEF_FULL_LOGIT = 6;
const RELIEF_WORLD_HEIGHT = 1.35;

const BELGIUM_COLOR = PALETTE.amber;
const NETHERLANDS_COLOR = PALETTE.phosphor;
const SURVEY_LINE_COLOR = new THREE.Color('#dff7ec');
/**
 * Fold-line colour per hidden layer: green for the first, then blue, violet and magenta. Cyan
 * is left to the network's border and amber to Belgium.
 */
const FOLD_LAYER_COLORS: readonly THREE.Color[] = [
  new THREE.Color('#2f8f6a'),
  new THREE.Color('#4f8cff'),
  new THREE.Color('#a070ff'),
  new THREE.Color('#ff4fd8'),
  new THREE.Color('#ff8fa8'),
  new THREE.Color('#ffd9e6'),
];

/** Stage objects a card tooltip can point at (see `ChapterBeatSpec.equationParts`). */
export type BorderMapEmphasis = 'survey' | 'cut' | 'folds' | 'wash';

const BASE_OPACITY: Readonly<Record<BorderMapEmphasis, number>> = {
  survey: 0.95,
  cut: 0.95,
  folds: 0.3,
  wash: 0.46,
};

/**
 * Stage for Chapter 04: the Baarle border as surveyed linework on the floor, and over it what
 * the network currently believes.
 * - colour wash: the network's answer at every point (amber Belgium, green Netherlands), which
 *   `setReliefMorph` lifts into a folded sheet whose height is the network's raw output
 * - cyan line: where that output crosses zero, the border the network has drawn
 * - thin lines: one fold per hidden neuron, coloured by layer (see `FOLD_LAYER_COLORS`)
 * - survey outlines: the true parcels; one the network has found turns bright and shows its name
 *
 * Every buffer is allocated once and updated in place, so training steps allocate nothing here.
 */
export class BorderMapView implements VisualizationSceneHandle {
  readonly kind = 'point-cloud' as const;
  readonly root = new THREE.Group();

  private readonly res = BORDER_LATTICE_RES;
  private readonly logits = new Float32Array(BORDER_LATTICE_RES * BORDER_LATTICE_RES);
  private hasPayload = false;

  private readonly washPositions: THREE.BufferAttribute;
  private readonly washColors: THREE.BufferAttribute;
  private readonly washMaterial: THREE.MeshBasicMaterial;

  private readonly cutGeometry = new THREE.BufferGeometry();
  private readonly cutPositions: THREE.BufferAttribute;
  private readonly cutMaterial: THREE.LineBasicMaterial;

  private readonly foldLines: THREE.LineSegments;
  private readonly foldMaterial: THREE.LineBasicMaterial;
  private foldPositions: THREE.BufferAttribute;
  private foldColors: THREE.BufferAttribute;
  /** Fold segments of the latest payload in map units, kept so relief can re-drape them. */
  private foldMapXY = new Float32Array(0);
  private foldCount = 0;

  private readonly surveyColors: THREE.BufferAttribute;
  private readonly surveyMaterial: THREE.LineBasicMaterial;
  /** First vertex and vertex count of each parcel's outline in the survey buffers. */
  private readonly surveyRanges: readonly (readonly [start: number, count: number])[];
  /** One name tag per parcel, shown while the network has that parcel outlined. */
  private readonly parcelLabels: readonly THREE.Sprite[];

  private readonly networkBanner: DynamicTextSprite;
  private readonly scoreBanner: DynamicTextSprite;

  private targetRelief = 0;
  private currRelief = 0;
  private emphasis: BorderMapEmphasis | null = null;
  private readonly tmpColor = new THREE.Color();

  constructor() {
    this.root.name = 'border-map-view';
    const res = this.res;
    const nodeCount = res * res;

    // Colour wash / folded sheet: one vertex per lattice node.
    const washGeometry = new THREE.BufferGeometry();
    this.washPositions = new THREE.BufferAttribute(new Float32Array(nodeCount * 3), 3);
    this.washColors = new THREE.BufferAttribute(new Float32Array(nodeCount * 3), 3);
    for (let row = 0, node = 0; row < res; row++) {
      for (let col = 0; col < res; col++, node++) {
        this.washPositions.setXYZ(node, this.worldX(col), SURFACE_Y, this.worldZ(row));
      }
    }
    const indices = new Uint16Array((res - 1) * (res - 1) * 6);
    for (let row = 0, at = 0; row < res - 1; row++) {
      for (let col = 0; col < res - 1; col++) {
        const sw = row * res + col;
        const nw = sw + res;
        indices.set([sw, sw + 1, nw, sw + 1, nw + 1, nw], at);
        at += 6;
      }
    }
    washGeometry.setAttribute('position', this.washPositions);
    washGeometry.setAttribute('color', this.washColors);
    washGeometry.setIndex(new THREE.BufferAttribute(indices, 1));
    this.washMaterial = new THREE.MeshBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: BASE_OPACITY.wash,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const wash = new THREE.Mesh(washGeometry, this.washMaterial);
    wash.name = 'border-map-wash';
    // Heights change with relief, so the bounding sphere would go stale.
    wash.frustumCulled = false;

    // The network's border: at most two segments per lattice square.
    this.cutPositions = new THREE.BufferAttribute(
      new Float32Array((res - 1) * (res - 1) * 2 * 2 * 3),
      3,
    );
    this.cutGeometry.setAttribute('position', this.cutPositions);
    this.cutGeometry.setDrawRange(0, 0);
    this.cutMaterial = new THREE.LineBasicMaterial({
      color: PALETTE.cyan,
      transparent: true,
      opacity: BASE_OPACITY.cut,
    });
    const cut = new THREE.LineSegments(this.cutGeometry, this.cutMaterial);
    cut.name = 'border-map-cut';
    cut.frustumCulled = false;

    // Fold lines: buffers grow with the engine's, which is rare.
    this.foldPositions = new THREE.BufferAttribute(new Float32Array(0), 3);
    this.foldColors = new THREE.BufferAttribute(new Float32Array(0), 3);
    this.foldMaterial = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: BASE_OPACITY.folds,
      depthWrite: false,
    });
    this.foldLines = new THREE.LineSegments(new THREE.BufferGeometry(), this.foldMaterial);
    this.foldLines.name = 'border-map-folds';
    this.foldLines.frustumCulled = false;

    // Surveyed outlines of the 23 parcels, built once.
    const surveyPoints: number[] = [];
    const ranges: (readonly [number, number])[] = [];
    for (const parcel of BAARLE_PARCELS) {
      const start = surveyPoints.length / 3;
      const ring = parcel.ring;
      for (let i = 0; i < ring.length; i += 2) {
        const j = (i + 2) % ring.length;
        surveyPoints.push(
          ring[i] * MAP_WORLD_SCALE,
          OUTLINE_Y,
          -ring[i + 1] * MAP_WORLD_SCALE,
          ring[j] * MAP_WORLD_SCALE,
          OUTLINE_Y,
          -ring[j + 1] * MAP_WORLD_SCALE,
        );
      }
      ranges.push([start, surveyPoints.length / 3 - start]);
    }
    this.surveyRanges = ranges;
    const surveyGeometry = new THREE.BufferGeometry();
    surveyGeometry.setAttribute('position', new THREE.Float32BufferAttribute(surveyPoints, 3));
    this.surveyColors = new THREE.BufferAttribute(new Float32Array(surveyPoints.length), 3);
    surveyGeometry.setAttribute('color', this.surveyColors);
    this.surveyMaterial = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: BASE_OPACITY.survey,
    });
    const survey = new THREE.LineSegments(surveyGeometry, this.surveyMaterial);
    survey.name = 'border-map-survey';
    const labels = new THREE.Group();
    labels.name = 'border-map-labels';
    this.parcelLabels = BAARLE_PARCELS.map((parcel, index) => {
      const label = createTextSprite(parcel.name, SURVEY_LINE_COLOR, 0.27);
      const [x, y] = labelAnchor(index);
      label.position.set(x * MAP_WORLD_SCALE, LABEL_Y, -y * MAP_WORLD_SCALE);
      label.visible = false;
      labels.add(label);
      return label;
    });
    this.paintSurvey(null);

    // Plate frame and the two floor banners.
    const s = MAP_WORLD_SCALE;
    const frameGeometry = new THREE.BufferGeometry();
    frameGeometry.setAttribute(
      'position',
      new THREE.Float32BufferAttribute(
        [-s, FRAME_Y, -s, s, FRAME_Y, -s, s, FRAME_Y, -s, s, FRAME_Y, s, s, FRAME_Y, s, -s, FRAME_Y, s, -s, FRAME_Y, s, -s, FRAME_Y, -s],
        3,
      ),
    );
    const frame = new THREE.LineSegments(
      frameGeometry,
      new THREE.LineBasicMaterial({ color: PALETTE.frame, transparent: true, opacity: 0.72 }),
    );
    frame.name = 'border-map-frame';

    const banner = { widthPx: 1100, heightPx: 68, worldHeight: 0.4, fontPx: 34 };
    this.networkBanner = createDynamicTextSprite(banner);
    this.networkBanner.sprite.position.set(0, 0.14, -s - 0.45);
    this.scoreBanner = createDynamicTextSprite(banner);
    this.scoreBanner.sprite.position.set(0, 0.14, s + 0.48);

    this.root.add(
      frame,
      wash,
      this.foldLines,
      cut,
      survey,
      labels,
      this.networkBanner.sprite,
      this.scoreBanner.sprite,
    );
  }

  /** Flat map (0) to folded sheet (1): how far the wash is lifted by the network's output. */
  setReliefMorph(value: number, immediate = false): void {
    this.targetRelief = Math.max(0, Math.min(1, Number.isFinite(value) ? value : 0));
    if (immediate) {
      this.currRelief = this.targetRelief;
      this.syncHeights();
    }
  }

  getReliefMorph(): number {
    return this.targetRelief;
  }

  /** Brings one layer of the stage forward and quietens the rest; `null` restores them. */
  setEmphasis(key: string | null): void {
    this.emphasis = key && key in BASE_OPACITY ? (key as BorderMapEmphasis) : null;
    const level = (layer: BorderMapEmphasis): number => {
      if (this.emphasis === null) return BASE_OPACITY[layer];
      return this.emphasis === layer ? Math.min(1, BASE_OPACITY[layer] + 0.4) : BASE_OPACITY[layer] * 0.35;
    };
    this.surveyMaterial.opacity = level('survey');
    this.cutMaterial.opacity = level('cut');
    this.foldMaterial.opacity = level('folds');
    this.washMaterial.opacity = level('wash');
  }

  getBounds(): PipelineBounds {
    const half = MAP_WORLD_SCALE + 1.1;
    return { minX: -half, maxX: half, minZ: -half, maxZ: half, maxY: RELIEF_WORLD_HEIGHT + 0.6 };
  }

  getFootprint() {
    const side = (MAP_WORLD_SCALE + 1.1) * 2;
    return { widthX: side, depthZ: side, heightY: RELIEF_WORLD_HEIGHT + 0.6 };
  }

  apply(payload: BorderNetPayload): void {
    if (payload.resolution !== this.res) {
      throw new Error(`BorderMapView expects a ${this.res}-node lattice, got ${payload.resolution}`);
    }
    this.logits.set(payload.logits);
    this.hasPayload = true;

    this.paintWash();
    this.traceCut();
    this.loadFolds(payload);
    this.syncHeights();
    this.paintSurvey(payload.parcelFound);

    const layers = payload.hiddenLayers;
    const uniform = layers.every((width) => width === layers[0]);
    const shape = uniform ? `${layers.length} × ${layers[0]}` : layers.join(' → ');
    this.networkBanner.setText(
      bannerText(`NETWORK ${shape} · ${payload.neuronCount} NEURONS · ${payload.weightCount} WEIGHTS`),
      PALETTE.cyan,
    );
    this.scoreBanner.setText(
      bannerText(
        `PARCELS OUTLINED ${payload.parcelsFound} / ${payload.parcelCount} · ${(payload.accuracy * 100).toFixed(1)}% OF THE MAP RIGHT`,
      ),
      payload.parcelsFound > 0 ? PALETTE.amber : PALETTE.phosphor,
    );
  }

  update(dt: number): void {
    if (this.currRelief === this.targetRelief) return;
    const snap = dt >= 0.2;
    const alpha = snap ? 1 : 1 - Math.exp(-9 * Math.max(0, dt));
    this.currRelief += (this.targetRelief - this.currRelief) * alpha;
    if (Math.abs(this.targetRelief - this.currRelief) <= 1e-3) this.currRelief = this.targetRelief;
    this.syncHeights();
  }

  dispose(): void {
    disposeObject(this.root);
  }

  private worldX(col: number): number {
    return ((col / (this.res - 1)) * 2 - 1) * MAP_WORLD_SCALE;
  }

  private worldZ(row: number): number {
    return -((row / (this.res - 1)) * 2 - 1) * MAP_WORLD_SCALE;
  }

  /** World height the relief gives a network output. Linear, so flat facets stay flat. */
  private lift(logit: number): number {
    const clamped = Math.max(-RELIEF_FULL_LOGIT, Math.min(RELIEF_FULL_LOGIT, logit));
    return this.currRelief * (clamped / RELIEF_FULL_LOGIT) * RELIEF_WORLD_HEIGHT;
  }

  /** The network's output at a map point, interpolated between the four lattice nodes around it. */
  private sampleLogit(x: number, y: number): number {
    const res = this.res;
    const u = Math.max(0, Math.min(res - 1.0001, ((x + 1) / 2) * (res - 1)));
    const v = Math.max(0, Math.min(res - 1.0001, ((y + 1) / 2) * (res - 1)));
    const col = Math.floor(u);
    const row = Math.floor(v);
    const fu = u - col;
    const fv = v - row;
    const at = row * res + col;
    const south = this.logits[at] * (1 - fu) + this.logits[at + 1] * fu;
    const north = this.logits[at + res] * (1 - fu) + this.logits[at + res + 1] * fu;
    return south * (1 - fv) + north * fv;
  }

  private paintWash(): void {
    const colors = this.washColors.array as Float32Array;
    const dim = PALETTE.dim;
    for (let node = 0; node < this.logits.length; node++) {
      const logit = this.logits[node];
      const country = logit > 0 ? BELGIUM_COLOR : NETHERLANDS_COLOR;
      // Sure answers are saturated; near the network's border the wash fades to a dark seam.
      const sureness = Math.tanh(Math.abs(logit) * 0.6);
      const mix = 0.12 + 0.88 * sureness;
      colors[node * 3] = dim.r + (country.r - dim.r) * mix;
      colors[node * 3 + 1] = dim.g + (country.g - dim.g) * mix;
      colors[node * 3 + 2] = dim.b + (country.b - dim.b) * mix;
    }
    this.washColors.needsUpdate = true;
  }

  /** Marching squares on the lattice: the line where the network's output crosses zero. */
  private traceCut(): void {
    const res = this.res;
    const out = this.cutPositions.array as Float32Array;
    const step = (2 / (res - 1)) * MAP_WORLD_SCALE;
    let at = 0;
    const push = (x0: number, z0: number, x1: number, z1: number): void => {
      out[at++] = x0;
      out[at++] = CUT_Y;
      out[at++] = z0;
      out[at++] = x1;
      out[at++] = CUT_Y;
      out[at++] = z1;
    };
    for (let row = 0; row < res - 1; row++) {
      const zs = this.worldZ(row);
      const zn = zs - step;
      for (let col = 0; col < res - 1; col++) {
        const sw = row * res + col;
        const a = this.logits[sw];
        const b = this.logits[sw + 1];
        const c = this.logits[sw + res + 1];
        const d = this.logits[sw + res];
        const mask = (a > 0 ? 1 : 0) | (b > 0 ? 2 : 0) | (c > 0 ? 4 : 0) | (d > 0 ? 8 : 0);
        if (mask === 0 || mask === 15) continue;
        const xw = this.worldX(col);
        const xe = xw + step;
        // Zero crossings on the south, east, north and west sides of the square.
        const sx = xw + (a / (a - b)) * step;
        const ez = zs - (b / (b - c)) * step;
        const nx = xw + (d / (d - c)) * step;
        const wz = zs - (a / (a - d)) * step;
        switch (mask) {
          case 1:
          case 14:
            push(sx, zs, xw, wz);
            break;
          case 2:
          case 13:
            push(sx, zs, xe, ez);
            break;
          case 4:
          case 11:
            push(xe, ez, nx, zn);
            break;
          case 8:
          case 7:
            push(nx, zn, xw, wz);
            break;
          case 3:
          case 12:
            push(xw, wz, xe, ez);
            break;
          case 6:
          case 9:
            push(sx, zs, nx, zn);
            break;
          case 5:
            push(sx, zs, xe, ez);
            push(nx, zn, xw, wz);
            break;
          case 10:
            push(sx, zs, xw, wz);
            push(xe, ez, nx, zn);
            break;
        }
      }
    }
    this.cutPositions.needsUpdate = true;
    this.cutGeometry.setDrawRange(0, at / 3);
  }

  private loadFolds(payload: BorderNetPayload): void {
    const capacity = payload.foldSegments.length / 4;
    if (this.foldMapXY.length !== capacity * 4) {
      this.foldMapXY = new Float32Array(capacity * 4);
      this.foldPositions = new THREE.BufferAttribute(new Float32Array(capacity * 6), 3);
      this.foldColors = new THREE.BufferAttribute(new Float32Array(capacity * 6), 3);
      this.foldLines.geometry.dispose();
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', this.foldPositions);
      geometry.setAttribute('color', this.foldColors);
      this.foldLines.geometry = geometry;
    }
    const count = payload.foldSegmentCount;
    this.foldCount = count;
    this.foldMapXY.set(payload.foldSegments.subarray(0, count * 4));
    const colors = this.foldColors.array as Float32Array;
    for (let i = 0; i < count; i++) {
      const color = FOLD_LAYER_COLORS[Math.min(payload.foldLayers[i], FOLD_LAYER_COLORS.length - 1)];
      colors[i * 6] = colors[i * 6 + 3] = color.r;
      colors[i * 6 + 1] = colors[i * 6 + 4] = color.g;
      colors[i * 6 + 2] = colors[i * 6 + 5] = color.b;
    }
    this.foldColors.needsUpdate = true;
    this.foldLines.geometry.setDrawRange(0, count * 2);
  }

  /** Sets the height of the sheet and of the folds lying on it for the current relief. */
  private syncHeights(): void {
    if (!this.hasPayload) return;
    const positions = this.washPositions.array as Float32Array;
    for (let node = 0; node < this.logits.length; node++) {
      positions[node * 3 + 1] = SURFACE_Y + this.lift(this.logits[node]);
    }
    this.washPositions.needsUpdate = true;

    const folds = this.foldPositions.array as Float32Array;
    const xy = this.foldMapXY;
    const flat = this.currRelief === 0;
    for (let i = 0; i < this.foldCount * 2; i++) {
      const x = xy[i * 2];
      const y = xy[i * 2 + 1];
      folds[i * 3] = x * MAP_WORLD_SCALE;
      folds[i * 3 + 1] = FOLD_Y + (flat ? 0 : this.lift(this.sampleLogit(x, y)));
      folds[i * 3 + 2] = -y * MAP_WORLD_SCALE;
    }
    this.foldPositions.needsUpdate = true;
  }

  /** Outlines are faint survey ink until the network finds a parcel: then bright, with its name. */
  private paintSurvey(found: Uint8Array | null): void {
    const colors = this.surveyColors.array as Float32Array;
    for (let i = 0; i < BAARLE_PARCELS.length; i++) {
      const isFound = found !== null && found[i] === 1;
      const [start, count] = this.surveyRanges[i];
      this.tmpColor.copy(SURVEY_LINE_COLOR).multiplyScalar(isFound ? 1 : 0.62);
      for (let v = start; v < start + count; v++) {
        colors[v * 3] = this.tmpColor.r;
        colors[v * 3 + 1] = this.tmpColor.g;
        colors[v * 3 + 2] = this.tmpColor.b;
      }
      this.parcelLabels[i].visible = isFound;
    }
    this.surveyColors.needsUpdate = true;
  }
}

/**
 * The shared sprite draws an ordinary space as a visible `␣` mark (it was made for showing
 * tokens), so banner sentences use no-break spaces, which it leaves alone.
 */
function bannerText(text: string): string {
  return text.replace(/ /g, '\u00a0');
}

/** Where a parcel's name tag goes, in map units: on a large parcel, just above a small one. */
function labelAnchor(index: number): readonly [x: number, y: number] {
  const { ring } = BAARLE_PARCELS[index];
  let minX = 1;
  let maxX = -1;
  let minY = 1;
  let maxY = -1;
  for (let i = 0; i < ring.length; i += 2) {
    minX = Math.min(minX, ring[i]);
    maxX = Math.max(maxX, ring[i]);
    minY = Math.min(minY, ring[i + 1]);
    maxY = Math.max(maxY, ring[i + 1]);
  }
  const midX = (minX + maxX) / 2;
  const midY = (minY + maxY) / 2;
  if (maxY - minY < SMALL_PARCEL_HEIGHT) return [midX, maxY + 0.045];
  // The middle of the bounding box can fall outside a crooked parcel: use the nearest point inside.
  const { inside } = baarleParcelProbes()[index];
  let best = 0;
  let bestDistance = Infinity;
  for (let i = 0; i < inside.length; i += 2) {
    const distance = (inside[i] - midX) ** 2 + (inside[i + 1] - midY) ** 2;
    if (distance < bestDistance) {
      bestDistance = distance;
      best = i;
    }
  }
  return [inside[best], inside[best + 1]];
}
