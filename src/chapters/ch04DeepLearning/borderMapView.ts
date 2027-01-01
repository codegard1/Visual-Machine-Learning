import * as THREE from 'three';
import { disposeObject } from '../../scene/dispose';
import { PALETTE } from '../../scene/palette';
import {
  createDynamicTextSprite,
  createTextSprite,
  type DynamicTextSprite,
} from '../../scene/textSprite';
import type { PipelineBounds, VisualizationSceneHandle } from '../../scene/types';
import { BAARLE_PARCELS, baarleParcelAt, baarleParcelProbes, rasterizeBaarle } from './baarleMap';
import { BORDER_LATTICE_RES, type BorderNetPayload, type SurveyPool } from './borderNetEngine';

/** World units per map unit: the map's -1..1 square becomes a plate this many units each way. */
export const MAP_WORLD_SCALE = 3.6;

/** Heights of the flat layers above the floor, low to high, so they never fight for depth. */
const FRAME_Y = 0.02;
const SURFACE_Y = 0.03;
const FOLD_Y = 0.045;
const CUT_Y = 0.06;
const OUTLINE_Y = 0.075;
const POINT_Y = 0.09;
const LABEL_Y = 0.2;
/** A pointer this close to a small parcel's middle (in map units) still counts as on it. */
const SMALL_PARCEL_REACH = 0.045;
/** Parcels lower than this (in map units) get their name above them instead of on top. */
const SMALL_PARCEL_HEIGHT = 0.14;

/** At full relief a network output of this size (either sign) stands this far off the floor. */
const RELIEF_FULL_LOGIT = 6;
const RELIEF_WORLD_HEIGHT = 1.35;

const BELGIUM_COLOR = PALETTE.amber;
const NETHERLANDS_COLOR = PALETTE.phosphor;
const SURVEY_LINE_COLOR = new THREE.Color('#dff7ec');
/** Lattice nodes the network gets wrong, when misses are shown. */
const MISS_COLOR = new THREE.Color('#ff3d5a');
/** The fold of the one neuron being looked at. */
const FOCUS_FOLD_COLOR = new THREE.Color('#ffffff');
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
/** Sheet colour when one neuron is looked at by itself, by its layer: the fold colours, brighter. */
const NEURON_SHEET_COLORS: readonly THREE.Color[] = [
  PALETTE.phosphor,
  new THREE.Color('#5f9bff'),
  new THREE.Color('#b08cff'),
  PALETTE.magenta,
  new THREE.Color('#ff9fb4'),
  new THREE.Color('#ffe1ea'),
];

/** Stage objects a card tooltip can point at (see `ChapterBeatSpec.equationParts`). */
export type BorderMapEmphasis = 'survey' | 'cut' | 'folds' | 'wash';

export interface BorderMapViewOptions {
  /** The pointer moved onto a parcel (its index in `BAARLE_PARCELS`) or off all of them (`null`). */
  readonly onParcelHover?: (parcel: number | null, clientX: number, clientY: number) => void;
  /** A parcel, or the map outside every parcel (`null`), was clicked. */
  readonly onParcelClick?: (parcel: number | null, clientX: number, clientY: number) => void;
}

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
 * When the payload singles out one neuron (`payload.watched`) the sheet shows that neuron's own
 * output instead, with its fold in white over the folds of the layers below it.
 *
 * Every buffer is allocated once and updated in place, so training steps allocate nothing here.
 */
export class BorderMapView implements VisualizationSceneHandle {
  readonly kind = 'point-cloud' as const;
  readonly root = new THREE.Group();

  private readonly res = BORDER_LATTICE_RES;
  private readonly logits = new Float32Array(BORDER_LATTICE_RES * BORDER_LATTICE_RES);
  /** Height of the sheet at each lattice node at full relief, from -1 to 1. */
  private readonly heights = new Float32Array(BORDER_LATTICE_RES * BORDER_LATTICE_RES);
  private hasPayload = false;
  private readonly options: BorderMapViewOptions;

  private readonly washPositions: THREE.BufferAttribute;
  private readonly washColors: THREE.BufferAttribute;
  private readonly washMaterial: THREE.MeshBasicMaterial;

  private readonly cutGeometry = new THREE.BufferGeometry();
  private readonly cutPositions: THREE.BufferAttribute;
  private readonly cutMaterial: THREE.LineBasicMaterial;

  private readonly foldLines: THREE.LineSegments;
  private readonly foldMaterial: THREE.LineBasicMaterial;
  /** Draws the fold of the neuron being looked at, at full strength. */
  private readonly focusFoldMaterial: THREE.LineBasicMaterial;
  private foldPositions: THREE.BufferAttribute;
  private foldColors: THREE.BufferAttribute;
  /** Fold segments on show in map units, kept so relief can re-drape them. */
  private foldMapXY = new Float32Array(0);
  private foldCount = 0;
  /** Whether the latest payload singled out one neuron. */
  private watching = false;

  private showMisses = false;
  private surveyPoints: THREE.Points | null = null;
  private readonly found = new Uint8Array(BAARLE_PARCELS.length);
  private hoveredParcel = -1;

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

  constructor(options: BorderMapViewOptions = {}) {
    this.options = options;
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
    this.focusFoldMaterial = new THREE.LineBasicMaterial({
      color: FOCUS_FOLD_COLOR,
      transparent: true,
      opacity: 1,
      depthWrite: false,
      depthTest: false,
    });
    this.foldLines = new THREE.LineSegments(new THREE.BufferGeometry(), [
      this.foldMaterial,
      this.focusFoldMaterial,
    ]);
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
    this.paintSurvey();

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
    // Beside a single neuron's sheet the survey and the network's own border are only there for
    // reference, and the pale survey ink must not be mistaken for the neuron's white fold.
    this.surveyMaterial.opacity = level('survey') * (this.watching ? 0.4 : 1);
    this.cutMaterial.opacity = level('cut') * (this.watching ? 0.45 : 1);
    this.foldMaterial.opacity = level('folds') * (this.showMisses && !this.watching ? 0.4 : 1);
    this.washMaterial.opacity = level('wash') + (this.watching ? 0.16 : 0);
  }

  /** Marks in red every point of the map the network gets wrong. */
  setMisses(show: boolean): void {
    if (this.showMisses === show) return;
    this.showMisses = show;
    if (this.hasPayload && !this.watching) this.paintWash();
    this.setEmphasis(this.emphasis);
  }

  /**
   * Shows the points the network learns from as dots in their country's colour, or hides them
   * (`null`). The dots are built on first use.
   */
  showSurveyPoints(pool: SurveyPool | null): void {
    if (pool === null) {
      if (this.surveyPoints) this.surveyPoints.visible = false;
      return;
    }
    if (!this.surveyPoints) {
      const count = pool.belgian.length;
      const positions = new Float32Array(count * 3);
      const colors = new Float32Array(count * 3);
      for (let i = 0; i < count; i++) {
        positions[i * 3] = pool.xy[i * 2] * MAP_WORLD_SCALE;
        positions[i * 3 + 1] = POINT_Y;
        positions[i * 3 + 2] = -pool.xy[i * 2 + 1] * MAP_WORLD_SCALE;
        const color = pool.belgian[i] === 1 ? BELGIUM_COLOR : NETHERLANDS_COLOR;
        colors[i * 3] = color.r;
        colors[i * 3 + 1] = color.g;
        colors[i * 3 + 2] = color.b;
      }
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
      geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
      this.surveyPoints = new THREE.Points(
        geometry,
        new THREE.PointsMaterial({
          size: 2,
          sizeAttenuation: false,
          vertexColors: true,
          transparent: true,
          opacity: 0.85,
          depthWrite: false,
          depthTest: false,
        }),
      );
      this.surveyPoints.name = 'border-map-survey-points';
      this.surveyPoints.renderOrder = 6;
      this.root.add(this.surveyPoints);
    }
    this.surveyPoints.visible = true;
  }

  /** The parcel under a pointer ray, as `parcel:<index>`; small parcels get a little extra reach. */
  pickInspectable(ray: THREE.Ray): string | null {
    if (Math.abs(ray.direction.y) < 1e-6) return null;
    const t = -ray.origin.y / ray.direction.y;
    if (t < 0) return null;
    const x = (ray.origin.x + t * ray.direction.x) / MAP_WORLD_SCALE;
    const y = -(ray.origin.z + t * ray.direction.z) / MAP_WORLD_SCALE;
    if (Math.abs(x) > 1 || Math.abs(y) > 1) return null;
    let parcel = baarleParcelAt(x, y);
    let reach = SMALL_PARCEL_REACH;
    for (let i = 0; i < BAARLE_PARCELS.length; i++) {
      const box = parcelBox(i);
      if (Math.max(box.maxX - box.minX, box.maxY - box.minY) >= SMALL_PARCEL_HEIGHT) continue;
      const distance = Math.hypot(x - (box.minX + box.maxX) / 2, y - (box.minY + box.maxY) / 2);
      if (distance < reach) {
        reach = distance;
        parcel = i;
      }
    }
    return parcel >= 0 ? `parcel:${parcel}` : null;
  }

  onInspectableHover(id: string | null, clientX: number, clientY: number): void {
    const parcel = parcelFromId(id);
    if (parcel !== this.hoveredParcel) {
      this.hoveredParcel = parcel;
      this.paintSurvey();
    }
    this.options.onParcelHover?.(parcel >= 0 ? parcel : null, clientX, clientY);
  }

  onInspectableClick(id: string | null, clientX: number, clientY: number): void {
    const parcel = parcelFromId(id);
    this.options.onParcelClick?.(parcel >= 0 ? parcel : null, clientX, clientY);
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
    const watched = payload.watched;
    const wasWatching = this.watching;
    this.watching = watched !== null;

    const heights = this.heights;
    if (watched) {
      const scale = watched.peak > 0 ? 1 / watched.peak : 0;
      for (let node = 0; node < heights.length; node++) heights[node] = watched.field[node] * scale;
      this.paintNeuronSheet(watched.layer);
    } else {
      for (let node = 0; node < heights.length; node++) {
        heights[node] = Math.max(-1, Math.min(1, this.logits[node] / RELIEF_FULL_LOGIT));
      }
      this.paintWash();
    }
    this.traceCut();
    this.loadFolds(payload);
    this.syncHeights();
    this.found.set(payload.parcelFound);
    this.paintSurvey();
    if (wasWatching !== this.watching) this.setEmphasis(this.emphasis);

    const layers = payload.hiddenLayers;
    const uniform = layers.every((width) => width === layers[0]);
    const shape = uniform ? `${layers.length} × ${layers[0]}` : layers.join(' → ');
    this.networkBanner.setText(
      bannerText(
        watched
          ? `LAYER ${watched.layer + 1} · NEURON ${watched.index + 1} OF ${layers[watched.layer]} · ON OVER ${Math.round(watched.activeShare * 100)}% OF THE MAP`
          : `NETWORK ${shape} · ${payload.neuronCount} NEURONS · ${payload.weightCount} WEIGHTS`,
      ),
      watched ? NEURON_SHEET_COLORS[Math.min(watched.layer, NEURON_SHEET_COLORS.length - 1)] : PALETTE.cyan,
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

  /** World height of the sheet where `heights` says `height`. Linear, so flat facets stay flat. */
  private lift(height: number): number {
    return this.currRelief * height * RELIEF_WORLD_HEIGHT;
  }

  /** The sheet's height at a map point, interpolated between the four lattice nodes around it. */
  private sampleHeight(x: number, y: number): number {
    const res = this.res;
    const u = Math.max(0, Math.min(res - 1.0001, ((x + 1) / 2) * (res - 1)));
    const v = Math.max(0, Math.min(res - 1.0001, ((y + 1) / 2) * (res - 1)));
    const col = Math.floor(u);
    const row = Math.floor(v);
    const fu = u - col;
    const fv = v - row;
    const at = row * res + col;
    const south = this.heights[at] * (1 - fu) + this.heights[at + 1] * fu;
    const north = this.heights[at + res] * (1 - fu) + this.heights[at + res + 1] * fu;
    return south * (1 - fv) + north * fv;
  }

  private paintWash(): void {
    const colors = this.washColors.array as Float32Array;
    const dim = PALETTE.dim;
    const truth = this.showMisses ? rasterizeBaarle(this.res).belgian : null;
    for (let node = 0; node < this.logits.length; node++) {
      const logit = this.logits[node];
      if (truth !== null && logit > 0 !== (truth[node] === 1)) {
        colors[node * 3] = MISS_COLOR.r;
        colors[node * 3 + 1] = MISS_COLOR.g;
        colors[node * 3 + 2] = MISS_COLOR.b;
        continue;
      }
      const country = logit > 0 ? BELGIUM_COLOR : NETHERLANDS_COLOR;
      // Sure answers are saturated; near the network's border the wash fades to a dark seam.
      const sureness = Math.tanh(Math.abs(logit) * 0.6);
      // With the misses marked, everything the network gets right steps back.
      const mix = (0.12 + 0.88 * sureness) * (truth !== null ? 0.5 : 1);
      colors[node * 3] = dim.r + (country.r - dim.r) * mix;
      colors[node * 3 + 1] = dim.g + (country.g - dim.g) * mix;
      colors[node * 3 + 2] = dim.b + (country.b - dim.b) * mix;
    }
    this.washColors.needsUpdate = true;
  }

  /** One neuron's sheet: dark where it is switched off, its layer's colour where it is on. */
  private paintNeuronSheet(layer: number): void {
    const colors = this.washColors.array as Float32Array;
    const dim = PALETTE.dim;
    const on = NEURON_SHEET_COLORS[Math.min(layer, NEURON_SHEET_COLORS.length - 1)];
    for (let node = 0; node < this.heights.length; node++) {
      const height = this.heights[node];
      // Kept well below full strength so the folds drawn over the sheet stay readable.
      const mix = height > 0 ? 0.2 + 0.45 * height : 0.05;
      colors[node * 3] = dim.r + (on.r - dim.r) * mix;
      colors[node * 3 + 1] = dim.g + (on.g - dim.g) * mix;
      colors[node * 3 + 2] = dim.b + (on.b - dim.b) * mix;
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
    const colors = this.foldColors.array as Float32Array;
    const xy = this.foldMapXY;
    const segments = payload.foldSegments;
    const watched = payload.watched;
    let kept = 0;
    const keep = (i: number, color: THREE.Color): void => {
      xy[kept * 4] = segments[i * 4];
      xy[kept * 4 + 1] = segments[i * 4 + 1];
      xy[kept * 4 + 2] = segments[i * 4 + 2];
      xy[kept * 4 + 3] = segments[i * 4 + 3];
      colors[kept * 6] = colors[kept * 6 + 3] = color.r;
      colors[kept * 6 + 1] = colors[kept * 6 + 4] = color.g;
      colors[kept * 6 + 2] = colors[kept * 6 + 5] = color.b;
      kept++;
    };
    // Everything on show first: all folds, or with one neuron singled out only the folds of
    // the layers below it, which are the creases it inherits.
    for (let i = 0; i < payload.foldSegmentCount; i++) {
      const layer = payload.foldLayers[i];
      if (watched && layer >= watched.layer) continue;
      keep(i, FOLD_LAYER_COLORS[Math.min(layer, FOLD_LAYER_COLORS.length - 1)]);
    }
    const ordinary = kept;
    // Then the singled-out neuron's own fold, drawn by the second material at full strength.
    if (watched) {
      for (let i = 0; i < payload.foldSegmentCount; i++) {
        if (payload.foldLayers[i] === watched.layer && payload.foldNeurons[i] === watched.index) {
          keep(i, FOCUS_FOLD_COLOR);
        }
      }
    }
    this.foldCount = kept;
    this.foldColors.needsUpdate = true;
    const geometry = this.foldLines.geometry;
    geometry.clearGroups();
    geometry.addGroup(0, ordinary * 2, 0);
    geometry.addGroup(ordinary * 2, (kept - ordinary) * 2, 1);
    geometry.setDrawRange(0, kept * 2);
  }

  /** Sets the height of the sheet and of the folds lying on it for the current relief. */
  private syncHeights(): void {
    if (!this.hasPayload) return;
    const positions = this.washPositions.array as Float32Array;
    for (let node = 0; node < this.heights.length; node++) {
      positions[node * 3 + 1] = SURFACE_Y + this.lift(this.heights[node]);
    }
    this.washPositions.needsUpdate = true;

    const folds = this.foldPositions.array as Float32Array;
    const xy = this.foldMapXY;
    const flat = this.currRelief === 0;
    for (let i = 0; i < this.foldCount * 2; i++) {
      const x = xy[i * 2];
      const y = xy[i * 2 + 1];
      folds[i * 3] = x * MAP_WORLD_SCALE;
      folds[i * 3 + 1] = FOLD_Y + (flat ? 0 : this.lift(this.sampleHeight(x, y)));
      folds[i * 3 + 2] = -y * MAP_WORLD_SCALE;
    }
    this.foldPositions.needsUpdate = true;
  }

  /**
   * Outlines are faint survey ink until the network finds a parcel: then bright, with its name.
   * The parcel under the pointer is picked out in cyan and named whether found or not.
   */
  private paintSurvey(): void {
    const colors = this.surveyColors.array as Float32Array;
    for (let i = 0; i < BAARLE_PARCELS.length; i++) {
      const isFound = this.found[i] === 1;
      const isHovered = i === this.hoveredParcel;
      const [start, count] = this.surveyRanges[i];
      if (isHovered) this.tmpColor.copy(PALETTE.cyan);
      else this.tmpColor.copy(SURVEY_LINE_COLOR).multiplyScalar(isFound ? 1 : 0.62);
      for (let v = start; v < start + count; v++) {
        colors[v * 3] = this.tmpColor.r;
        colors[v * 3 + 1] = this.tmpColor.g;
        colors[v * 3 + 2] = this.tmpColor.b;
      }
      this.parcelLabels[i].visible = isFound || isHovered;
    }
    this.surveyColors.needsUpdate = true;
  }
}

function parcelFromId(id: string | null): number {
  return id !== null && id.startsWith('parcel:') ? Number(id.slice(7)) : -1;
}

interface ParcelBox {
  readonly minX: number;
  readonly maxX: number;
  readonly minY: number;
  readonly maxY: number;
}

const parcelBoxes: ParcelBox[] = [];

/** A parcel's bounding box in map units. */
function parcelBox(index: number): ParcelBox {
  if (parcelBoxes.length === 0) {
    for (const { ring } of BAARLE_PARCELS) {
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
      parcelBoxes.push({ minX, maxX, minY, maxY });
    }
  }
  return parcelBoxes[index];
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
  const { minX, maxX, minY, maxY } = parcelBox(index);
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
