import * as THREE from 'three';
import { disposeObject } from '../../scene/dispose';
import { PALETTE } from '../../scene/palette';
import { createDynamicTextSprite, createTextSprite, type DynamicTextSprite } from '../../scene/textSprite';
import type { VisualizationSceneHandle } from '../../scene/types';
import { ALEXNET_LAYERS, describeLayer } from './alexNetLayers';
import {
  CONV_STEP_BUDGET,
  DENSE_HIDDEN_UNITS,
  KERNEL_COUNT,
  NEIGHBOUR_COUNT,
  SHOWN_UNITS,
  type ConvNetPayload,
  type PictureRef,
  type WindowSweep,
} from './convNetEngine';
import {
  IMAGE_PIXELS,
  IMAGE_SIZE,
  KERNEL_SIZE,
  KERNEL_WEIGHTS,
  MAP_CELLS,
  MAP_SIZE,
  STROKE_GLYPHS,
  STROKE_KINDS,
  STROKE_NAMES,
  type StrokeSet,
} from './strokes';

/** Which of the chapter's four drawings is on the stage. */
export type ConvStageLayout = 'wall' | 'window' | 'neighbours' | 'alexnet';

export interface ConvStageSets {
  readonly left: StrokeSet;
  readonly right: StrokeSet;
  readonly gallery: StrokeSet;
}

export interface ConvStageViewOptions {
  /** The pointer moved onto a picture of the wall or the gallery, or off them (`null`). */
  readonly onPictureHover?: (picture: PictureRef | null, clientX: number, clientY: number) => void;
}

const FLOOR_Y = 0.02;
const LABEL_Y = 0.2;
const TOP_Z = -2.2;

// The wall: every test picture, left-half strokes in one block and right-half strokes in the other.
const TILE = 0.26;
const BLOCK_COLUMNS = 12;
const BLOCK_WIDTH = BLOCK_COLUMNS * TILE;
const BLOCK_LEFT: readonly [number, number] = [-3.27, 0.15];
const WALL_RIGHT = BLOCK_LEFT[1] + BLOCK_WIDTH;
// Under the wall: one tile per kernel (or per dense neuron), and under each kernel its map.
const ROW_TILE = 0.8;
const ROW_PITCH = (WALL_RIGHT - BLOCK_LEFT[0] - ROW_TILE) / (KERNEL_COUNT - 1);
const ROW_Z = 0.95;
const MAP_Z = 2.1;
// Right of the wall: one picture enlarged, the network's four answers, and the score curve.
const PANEL_X = 3.75;
const PANEL_TILE = 1.15;
const PANEL_RIGHT = 6.4;
const CURVE_TOP_Z = -0.1;
const CURVE_BOTTOM_Z = 1.4;

// The window drawing: picture, kernel, what lies under the window, and the map being filled in.
const PIXEL = 0.2;
const FIGURE_X = -3.2;
const FIGURE_Z = -2.0;
const KERNEL_X = 0.7;
const KERNEL_TILE = 1.25;
const SWEEP_MAP_X = 2.9;
const SWEEP_MAP_Z = -1.6;

// The neighbour drawing.
const GALLERY_COLUMNS = 12;
const GALLERY_TILE = 0.42;
const NEIGHBOUR_TILE = 0.8;
const NEIGHBOUR_PITCH = 0.92;
const NEIGHBOUR_ROWS_Z: readonly [number, number] = [0.5, 1.9];

// AlexNet, every layer to one scale.
const SPATIAL_SCALE = 0.0095;
const CHANNEL_SCALE = 0.004;
const DENSE_SCALE = 0.0005;
const LAYER_GAP = 0.38;
const DENSE_GAP = 0.62;
const LAYERS_MID_Z = -0.9;
const BARS_BASE_Z = 2.9;
const BARS_REACH = 1.9;

const RIGHT_TINT = new THREE.Color(0.86, 0.9, 0.88);
const WRONG_TINT = PALETTE.alert;
const WHITE = new THREE.Color(1, 1, 1);
const SERIES_COLORS: readonly THREE.Color[] = [PALETTE.amber, PALETTE.phosphor, PALETTE.cyan];

/** A sheet of small pictures in one texture, each painted a pixel at a time. */
class PixelTexture {
  readonly texture: THREE.DataTexture;
  readonly width: number;
  readonly height: number;
  readonly columns: number;
  readonly rows: number;
  private readonly data: Uint8Array;

  constructor(cells: number, width: number, height: number, columns: number = cells) {
    this.width = width;
    this.height = height;
    this.columns = columns;
    this.rows = Math.ceil(cells / columns);
    this.data = new Uint8Array(columns * width * this.rows * height * 4);
    for (let i = 3; i < this.data.length; i += 4) this.data[i] = 255;
    this.texture = new THREE.DataTexture(this.data, columns * width, this.rows * height, THREE.RGBAFormat);
    this.texture.magFilter = THREE.NearestFilter;
    this.texture.minFilter = THREE.LinearFilter;
    this.texture.colorSpace = THREE.SRGBColorSpace;
    this.texture.needsUpdate = true;
  }

  /** Colours one pixel of one picture; `r`, `g` and `b` run from 0 to 1. */
  set(cell: number, pixel: number, r: number, g: number, b: number): void {
    const x = (cell % this.columns) * this.width + (pixel % this.width);
    const y = Math.floor(cell / this.columns) * this.height + Math.floor(pixel / this.width);
    const at = (y * this.columns * this.width + x) * 4;
    this.data[at] = Math.round(Math.min(1, Math.max(0, r)) * 255);
    this.data[at + 1] = Math.round(Math.min(1, Math.max(0, g)) * 255);
    this.data[at + 2] = Math.round(Math.min(1, Math.max(0, b)) * 255);
  }

  /** Texture coordinates of one picture: left, right, top and bottom edge. */
  uv(cell: number): readonly [number, number, number, number] {
    const col = cell % this.columns;
    const row = Math.floor(cell / this.columns);
    return [col / this.columns, (col + 1) / this.columns, row / this.rows, (row + 1) / this.rows];
  }

  flush(): void {
    this.texture.needsUpdate = true;
  }
}

/** Brightness as grey. The floor is lifted a little so that a tinted tile shows its tint. */
function paintGrey(sheet: PixelTexture, cell: number, values: ArrayLike<number>, base: number): void {
  const count = sheet.width * sheet.height;
  for (let i = 0; i < count; i++) {
    const grey = 0.1 + 0.9 * values[base + i];
    sheet.set(cell, i, grey, grey, grey);
  }
}

/** Cyan for positive numbers, magenta for negative, black for zero, scaled to the largest of them. */
function paintSigned(sheet: PixelTexture, cell: number, values: ArrayLike<number>, base: number): void {
  const count = sheet.width * sheet.height;
  let reach = 0;
  for (let i = 0; i < count; i++) reach = Math.max(reach, Math.abs(values[base + i]));
  const scale = reach > 0 ? 1 / reach : 0;
  for (let i = 0; i < count; i++) {
    const value = values[base + i];
    const strength = Math.abs(value) * scale;
    const color = value >= 0 ? PALETTE.cyan : PALETTE.magenta;
    sheet.set(cell, i, color.r * strength, color.g * strength, color.b * strength);
  }
}

/** Zero is black and `peak` is the full colour. */
function paintHeat(
  sheet: PixelTexture,
  cell: number,
  values: ArrayLike<number>,
  base: number,
  peak: number,
  color: THREE.Color,
): void {
  const count = sheet.width * sheet.height;
  const scale = peak > 0 ? 1 / peak : 0;
  for (let i = 0; i < count; i++) {
    const strength = Math.min(1, Math.max(0, values[base + i] * scale));
    sheet.set(cell, i, color.r * strength, color.g * strength, color.b * strength);
  }
}

/** Flat rectangles on the floor in one draw call: picture tiles when given a sheet, bars when not. */
class Quads {
  readonly mesh: THREE.Mesh;
  private readonly positions: THREE.BufferAttribute;
  private readonly colors: THREE.BufferAttribute;
  private readonly uvs: THREE.BufferAttribute | null;
  private readonly sheet: PixelTexture | null;

  constructor(name: string, count: number, sheet: PixelTexture | null = null) {
    this.sheet = sheet;
    const geometry = new THREE.BufferGeometry();
    this.positions = new THREE.BufferAttribute(new Float32Array(count * 12), 3);
    this.colors = new THREE.BufferAttribute(new Float32Array(count * 12).fill(1), 3);
    geometry.setAttribute('position', this.positions);
    geometry.setAttribute('color', this.colors);
    this.uvs = sheet ? new THREE.BufferAttribute(new Float32Array(count * 8), 2) : null;
    if (this.uvs) geometry.setAttribute('uv', this.uvs);
    const indices = new Uint16Array(count * 6);
    for (let i = 0; i < count; i++) {
      indices.set([0, 3, 2, 0, 2, 1].map((corner) => i * 4 + corner), i * 6);
    }
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    this.mesh = new THREE.Mesh(
      geometry,
      new THREE.MeshBasicMaterial({ map: sheet?.texture ?? null, vertexColors: true, side: THREE.DoubleSide }),
    );
    this.mesh.name = name;
    this.mesh.frustumCulled = false;
  }

  /** Places rectangle `i`; when `cell` is given it shows that picture of the sheet. */
  rect(i: number, x0: number, z0: number, x1: number, z1: number, cell?: number): void {
    this.positions.set([x0, FLOOR_Y, z0, x1, FLOOR_Y, z0, x1, FLOOR_Y, z1, x0, FLOOR_Y, z1], i * 12);
    this.positions.needsUpdate = true;
    if (cell !== undefined) this.show(i, cell);
  }

  show(i: number, cell: number): void {
    if (!this.sheet || !this.uvs) return;
    const [u0, u1, vTop, vBottom] = this.sheet.uv(cell);
    this.uvs.set([u0, vTop, u1, vTop, u1, vBottom, u0, vBottom], i * 8);
    this.uvs.needsUpdate = true;
  }

  tint(i: number, color: THREE.Color, scale = 1): void {
    for (let corner = 0; corner < 4; corner++) {
      this.colors.setXYZ(i * 4 + corner, color.r * scale, color.g * scale, color.b * scale);
    }
    this.colors.needsUpdate = true;
  }
}

/** A rectangle drawn as an outline just above the floor. */
class Outline {
  readonly line: THREE.LineLoop;

  constructor(name: string, color: THREE.Color) {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(12), 3));
    this.line = new THREE.LineLoop(geometry, new THREE.LineBasicMaterial({ color, depthTest: false }));
    this.line.name = name;
    this.line.renderOrder = 5;
    this.line.frustumCulled = false;
  }

  set(x0: number, z0: number, x1: number, z1: number): void {
    const positions = this.line.geometry.getAttribute('position') as THREE.BufferAttribute;
    const y = FLOOR_Y + 0.01;
    positions.set([x0, y, z0, x1, y, z0, x1, y, z1, x0, y, z1]);
    positions.needsUpdate = true;
  }
}

function segments(name: string, points: readonly number[], color: THREE.Color, opacity = 0.8): THREE.LineSegments {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(points), 3));
  const lines = new THREE.LineSegments(
    geometry,
    new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity }),
  );
  lines.name = name;
  lines.frustumCulled = false;
  return lines;
}

/**
 * The shared sprite draws an ordinary space as a visible `␣` mark (it was made for showing
 * tokens), so stage sentences use no-break spaces, which it leaves alone.
 */
function stageText(text: string): string {
  return text.replace(/ /g, '\u00a0');
}

function label(text: string, x: number, z: number, color: THREE.Color, height = 0.2): THREE.Sprite {
  const sprite = createTextSprite(stageText(text), color, height);
  sprite.position.set(x, LABEL_Y, z);
  return sprite;
}

function banner(x: number, z: number, widthPx = 1100, worldHeight = 0.24): DynamicTextSprite {
  const heightPx = 48;
  const sprite = createDynamicTextSprite({ widthPx, heightPx, worldHeight, fontPx: 30 });
  sprite.sprite.position.set(x, LABEL_Y, z);
  return sprite;
}

const formatCount = (value: number): string => value.toLocaleString('en-US');

/**
 * Chapter 05's stage.
 *
 * WALL: 240 pictures the network was never trained on, red where it names the stroke wrongly.
 * The left block holds strokes in the left half of the field and the right block strokes in the
 * right half, so a network that only learned one half shows as one pale block and one red one.
 * Under the wall are the weights themselves; beside it one picture, the network's four answers
 * for it, and the three scores over the run.
 *
 * WINDOW: one kernel slid by hand over one picture, and the map of totals it leaves behind.
 * NEIGHBOURS: the pictures most like one picture, judged by pixels and judged by the network.
 * ALEXNET: the 2012 network's layers, all to one scale, over the number of weights in each.
 */
export class ConvStageView implements VisualizationSceneHandle {
  readonly kind = 'point-cloud' as const;
  readonly root = new THREE.Group();

  private readonly options: ConvStageViewOptions;
  private readonly sets: ConvStageSets;
  private readonly groups: Record<ConvStageLayout, THREE.Group> = {
    wall: new THREE.Group(),
    window: new THREE.Group(),
    neighbours: new THREE.Group(),
    alexnet: new THREE.Group(),
  };
  private layout: ConvStageLayout = 'wall';
  private latest: ConvNetPayload | null = null;
  private hovered = '';

  /** Every picture of the three sets: left, then right, then gallery. */
  private readonly pictures: PixelTexture;
  private readonly pictureHighlight = new Outline('conv-picture-highlight', PALETTE.cyan);

  // Wall.
  private readonly wallTiles: Quads;
  private readonly wallCentres: Float32Array;
  private readonly wallBanner = banner(-0.06, TOP_Z - 0.62, 1600);
  private readonly blockHeads: readonly DynamicTextSprite[];
  private readonly blockNotes: readonly DynamicTextSprite[];
  private readonly rowTitle = banner(-0.06, ROW_Z - 0.2, 1500, 0.2);
  private readonly unitSheet = new PixelTexture(SHOWN_UNITS, IMAGE_SIZE, IMAGE_SIZE);
  private readonly kernelSheet = new PixelTexture(KERNEL_COUNT, KERNEL_SIZE, KERNEL_SIZE);
  private readonly mapSheet = new PixelTexture(KERNEL_COUNT, MAP_SIZE, MAP_SIZE);
  private readonly unitTiles: Quads;
  private readonly kernelTiles: Quads;
  private readonly mapTiles: Quads;
  private readonly kernelLabels: DynamicTextSprite[] = [];
  private readonly mapNote: THREE.Sprite;
  private readonly peakMarks: Outline[] = [];
  private readonly selectedTile: Quads;
  private readonly answerBars = new Quads('conv-answer-bars', STROKE_KINDS);
  private readonly pictureBanner = banner((PANEL_X + PANEL_RIGHT) / 2, TOP_Z + PANEL_TILE + 0.3, 900, 0.2);
  private readonly curves: THREE.Line[] = [];

  // Window.
  private readonly figureSheet = new PixelTexture(1, IMAGE_SIZE, IMAGE_SIZE);
  private readonly handKernelSheet = new PixelTexture(1, KERNEL_SIZE, KERNEL_SIZE);
  private readonly patchSheet = new PixelTexture(1, KERNEL_SIZE, KERNEL_SIZE);
  private readonly sweepMapSheet = new PixelTexture(1, MAP_SIZE, MAP_SIZE);
  private readonly windowFrame = new Outline('conv-window-frame', PALETTE.amber);
  private readonly cellFrame = new Outline('conv-window-cell', PALETTE.amber);
  private readonly sumBanner = banner(KERNEL_X + KERNEL_TILE / 2, 1.62, 700, 0.24);
  private readonly sweepBanner = banner(SWEEP_MAP_X + (MAP_SIZE * PIXEL) / 2, SWEEP_MAP_Z + MAP_SIZE * PIXEL + 0.3, 1100, 0.2);

  // Neighbours.
  private readonly galleryTiles: Quads;
  private readonly galleryCentres: Float32Array;
  private readonly queryTile: Quads;
  private readonly queryFrame = new Outline('conv-query-frame', PALETTE.cyan);
  private readonly queryBanner = banner(4.4, -0.72, 900, 0.2);
  private readonly featureBars = new Quads('conv-feature-bars', KERNEL_COUNT);
  private readonly neighbourTiles: Quads;
  private readonly neighbourScores: readonly DynamicTextSprite[];

  // AlexNet.
  private readonly layerX: number[] = [];
  private readonly layerWidth: number[] = [];
  private readonly layerBars = new Quads('conv-alexnet-bars', ALEXNET_LAYERS.length);
  private readonly layerHighlight: THREE.Mesh;
  private readonly layerBanners: readonly DynamicTextSprite[];
  private shownLayer = -1;

  constructor(sets: ConvStageSets, options: ConvStageViewOptions = {}) {
    this.sets = sets;
    this.options = options;
    this.root.name = 'conv-stage-view';

    const { left, right, gallery } = sets;
    const total = left.count + right.count + gallery.count;
    this.pictures = new PixelTexture(total, IMAGE_SIZE, IMAGE_SIZE, 20);
    [left, right, gallery].reduce((offset, set) => {
      for (let i = 0; i < set.count; i++) paintGrey(this.pictures, offset + i, set.pixels, i * IMAGE_PIXELS);
      return offset + set.count;
    }, 0);
    this.pictures.flush();

    // ---- Wall ----
    const wall = this.groups.wall;
    wall.name = 'conv-wall';
    const wallCount = left.count + right.count;
    this.wallTiles = new Quads('conv-wall-tiles', wallCount, this.pictures);
    this.wallCentres = new Float32Array(wallCount * 2);
    const half = TILE / 2 - 0.008;
    for (let tile = 0; tile < wallCount; tile++) {
      const block = tile < left.count ? 0 : 1;
      const slot = block === 0 ? tile : tile - left.count;
      const cx = BLOCK_LEFT[block] + ((slot % BLOCK_COLUMNS) + 0.5) * TILE;
      const cz = TOP_Z + (Math.floor(slot / BLOCK_COLUMNS) + 0.5) * TILE;
      this.wallCentres[tile * 2] = cx;
      this.wallCentres[tile * 2 + 1] = cz;
      this.wallTiles.rect(tile, cx - half, cz - half, cx + half, cz + half, tile);
      this.wallTiles.tint(tile, RIGHT_TINT);
    }
    const wallBottom = TOP_Z + Math.ceil(left.count / BLOCK_COLUMNS) * TILE;
    this.blockHeads = [0, 1].map((block) => banner(BLOCK_LEFT[block] + BLOCK_WIDTH / 2, TOP_Z - 0.2, 900, 0.2));
    this.blockNotes = [0, 1].map((block) => banner(BLOCK_LEFT[block] + BLOCK_WIDTH / 2, wallBottom + 0.17, 900, 0.17));

    this.unitTiles = new Quads('conv-unit-tiles', SHOWN_UNITS, this.unitSheet);
    this.kernelTiles = new Quads('conv-kernel-tiles', KERNEL_COUNT, this.kernelSheet);
    this.mapTiles = new Quads('conv-map-tiles', KERNEL_COUNT, this.mapSheet);
    for (let k = 0; k < KERNEL_COUNT; k++) {
      const x = BLOCK_LEFT[0] + k * ROW_PITCH;
      this.unitTiles.rect(k, x, ROW_Z, x + ROW_TILE, ROW_Z + ROW_TILE, k);
      this.kernelTiles.rect(k, x, ROW_Z, x + ROW_TILE, ROW_Z + ROW_TILE, k);
      this.mapTiles.rect(k, x, MAP_Z, x + ROW_TILE, MAP_Z + ROW_TILE, k);
      const kernelLabel = banner(x + ROW_TILE / 2, ROW_Z + ROW_TILE + 0.16, 420, 0.17);
      this.kernelLabels.push(kernelLabel);
      const mark = new Outline(`conv-peak-${k}`, WHITE);
      this.peakMarks.push(mark);
      wall.add(kernelLabel.sprite, mark.line);
    }
    this.mapNote = label(
      'WHERE EACH KERNEL RESPONDS TO THE PICTURE AT THE RIGHT · THE BOX MARKS ITS STRONGEST RESPONSE',
      -0.06,
      MAP_Z + ROW_TILE + 0.18,
      PALETTE.frame,
      0.16,
    );

    this.selectedTile = new Quads('conv-selected-picture', 1, this.pictures);
    this.selectedTile.rect(0, PANEL_X, TOP_Z, PANEL_X + PANEL_TILE, TOP_Z + PANEL_TILE, 0);
    const answersX = PANEL_X + PANEL_TILE + 0.55;
    for (let kind = 0; kind < STROKE_KINDS; kind++) {
      wall.add(label(STROKE_GLYPHS[kind], answersX - 0.2, TOP_Z + 0.13 + kind * 0.3, PALETTE.cyan, 0.24));
    }
    const curveFrame = segments(
      'conv-curve-frame',
      [
        PANEL_X, FLOOR_Y, CURVE_TOP_Z, PANEL_X, FLOOR_Y, CURVE_BOTTOM_Z,
        PANEL_X, FLOOR_Y, CURVE_BOTTOM_Z, PANEL_RIGHT, FLOOR_Y, CURVE_BOTTOM_Z,
        PANEL_X, FLOOR_Y, CURVE_TOP_Z, PANEL_RIGHT, FLOOR_Y, CURVE_TOP_Z,
        PANEL_X, FLOOR_Y, this.curveZ(0.25), PANEL_RIGHT, FLOOR_Y, this.curveZ(0.25),
      ],
      PALETTE.frame,
    );
    SERIES_COLORS.forEach((color, series) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array((CONV_STEP_BUDGET + 1) * 3), 3));
      geometry.setDrawRange(0, 0);
      const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color }));
      line.name = `conv-curve-${series}`;
      line.frustumCulled = false;
      this.curves.push(line);
      wall.add(line);
    });
    const legendZ = CURVE_BOTTOM_Z + 0.22;
    wall.add(
      this.wallTiles.mesh,
      this.wallBanner.sprite,
      ...this.blockHeads.map((head) => head.sprite),
      ...this.blockNotes.map((note) => note.sprite),
      this.rowTitle.sprite,
      this.unitTiles.mesh,
      this.kernelTiles.mesh,
      this.mapTiles.mesh,
      this.mapNote,
      this.selectedTile.mesh,
      this.answerBars.mesh,
      this.pictureBanner.sprite,
      curveFrame,
      label('ONE PICTURE', PANEL_X + PANEL_TILE / 2, TOP_Z - 0.2, PALETTE.cyan),
      label('ITS FOUR ANSWERS', answersX + 0.42, TOP_Z - 0.2, PALETTE.cyan),
      label('SHARE NAMED CORRECTLY, STEP BY STEP', (PANEL_X + PANEL_RIGHT) / 2, CURVE_TOP_Z - 0.2, PALETTE.frame, 0.18),
      label('ALL', PANEL_RIGHT + 0.28, CURVE_TOP_Z, PALETTE.frame, 0.16),
      label('CHANCE', PANEL_RIGHT + 0.42, this.curveZ(0.25), PALETTE.frame, 0.16),
      label('TRAINING', PANEL_X + 0.42, legendZ, SERIES_COLORS[0], 0.17),
      label('NEW, LEFT', PANEL_X + 1.38, legendZ, SERIES_COLORS[1], 0.17),
      label('NEW, RIGHT', PANEL_X + 2.32, legendZ, SERIES_COLORS[2], 0.17),
    );

    // ---- Window ----
    const window = this.groups.window;
    window.name = 'conv-window';
    const figureSize = IMAGE_SIZE * PIXEL;
    const mapSize = MAP_SIZE * PIXEL;
    const figure = new Quads('conv-window-figure', 1, this.figureSheet);
    figure.rect(0, FIGURE_X, FIGURE_Z, FIGURE_X + figureSize, FIGURE_Z + figureSize, 0);
    const handKernel = new Quads('conv-window-kernel', 1, this.handKernelSheet);
    handKernel.rect(0, KERNEL_X, FIGURE_Z, KERNEL_X + KERNEL_TILE, FIGURE_Z + KERNEL_TILE, 0);
    const patch = new Quads('conv-window-patch', 1, this.patchSheet);
    patch.rect(0, KERNEL_X, 0, KERNEL_X + KERNEL_TILE, KERNEL_TILE, 0);
    const sweepMap = new Quads('conv-window-map', 1, this.sweepMapSheet);
    sweepMap.rect(0, SWEEP_MAP_X, SWEEP_MAP_Z, SWEEP_MAP_X + mapSize, SWEEP_MAP_Z + mapSize, 0);
    const mapFrame = new Outline('conv-window-map-frame', PALETTE.frame);
    mapFrame.set(SWEEP_MAP_X, SWEEP_MAP_Z, SWEEP_MAP_X + mapSize, SWEEP_MAP_Z + mapSize);
    window.add(
      figure.mesh,
      handKernel.mesh,
      patch.mesh,
      sweepMap.mesh,
      mapFrame.line,
      this.windowFrame.line,
      this.cellFrame.line,
      this.sumBanner.sprite,
      this.sweepBanner.sprite,
      label('THE PICTURE · 16 × 16 PIXELS', FIGURE_X + figureSize / 2, FIGURE_Z - 0.22, PALETTE.cyan),
      label('THE KERNEL · 25 WEIGHTS', KERNEL_X + KERNEL_TILE / 2, FIGURE_Z - 0.22, PALETTE.cyan),
      label('CYAN +1 · MAGENTA −¼', KERNEL_X + KERNEL_TILE / 2, FIGURE_Z + KERNEL_TILE + 0.18, PALETTE.frame, 0.16),
      label('UNDER THE WINDOW', KERNEL_X + KERNEL_TILE / 2, -0.2, PALETTE.amber),
      label('THE MAP · ONE TOTAL PER POSITION', SWEEP_MAP_X + mapSize / 2, SWEEP_MAP_Z - 0.22, PALETTE.cyan),
    );

    // ---- Neighbours ----
    const neighbours = this.groups.neighbours;
    neighbours.name = 'conv-neighbours';
    const galleryBase = left.count + right.count;
    this.galleryTiles = new Quads('conv-gallery-tiles', gallery.count, this.pictures);
    this.galleryCentres = new Float32Array(gallery.count * 2);
    const galleryHalf = GALLERY_TILE / 2 - 0.012;
    for (let i = 0; i < gallery.count; i++) {
      const cx = BLOCK_LEFT[0] + ((i % GALLERY_COLUMNS) + 0.5) * GALLERY_TILE;
      const cz = TOP_Z + (Math.floor(i / GALLERY_COLUMNS) + 0.5) * GALLERY_TILE;
      this.galleryCentres[i * 2] = cx;
      this.galleryCentres[i * 2 + 1] = cz;
      this.galleryTiles.rect(i, cx - galleryHalf, cz - galleryHalf, cx + galleryHalf, cz + galleryHalf, galleryBase + i);
      this.galleryTiles.tint(i, RIGHT_TINT);
    }
    this.queryTile = new Quads('conv-query-picture', 1, this.pictures);
    this.queryTile.rect(0, 2.4, TOP_Z, 2.4 + PANEL_TILE, TOP_Z + PANEL_TILE, galleryBase);
    this.neighbourTiles = new Quads('conv-neighbour-tiles', NEIGHBOUR_COUNT * 2, this.pictures);
    for (let row = 0; row < 2; row++) {
      for (let rank = 0; rank < NEIGHBOUR_COUNT; rank++) {
        const x = BLOCK_LEFT[0] + rank * NEIGHBOUR_PITCH;
        const z = NEIGHBOUR_ROWS_Z[row];
        this.neighbourTiles.rect(row * NEIGHBOUR_COUNT + rank, x, z, x + NEIGHBOUR_TILE, z + NEIGHBOUR_TILE, galleryBase);
      }
    }
    this.neighbourScores = NEIGHBOUR_ROWS_Z.map((z) => banner(4.0, z + NEIGHBOUR_TILE / 2, 1500, 0.18));
    const rowsMidX = BLOCK_LEFT[0] + (NEIGHBOUR_PITCH * (NEIGHBOUR_COUNT - 1) + NEIGHBOUR_TILE) / 2;
    const galleryWidth = GALLERY_COLUMNS * GALLERY_TILE;
    neighbours.add(
      this.galleryTiles.mesh,
      this.queryTile.mesh,
      this.featureBars.mesh,
      this.neighbourTiles.mesh,
      this.queryFrame.line,
      this.queryBanner.sprite,
      ...this.neighbourScores.map((score) => score.sprite),
      segments('conv-feature-base', [4.45, FLOOR_Y, TOP_Z + PANEL_TILE, 6.45, FLOOR_Y, TOP_Z + PANEL_TILE], PALETTE.frame),
      label(`${gallery.count} NEW PICTURES, STROKES ANYWHERE · POINT AT ONE`, BLOCK_LEFT[0] + galleryWidth / 2, TOP_Z - 0.2, PALETTE.cyan),
      label('THE PICTURE', 2.4 + PANEL_TILE / 2, TOP_Z - 0.2, PALETTE.cyan),
      label('ITS SIX NUMBERS', 5.45, TOP_Z - 0.2, PALETTE.cyan),
      label('ITS FIVE CLOSEST, COMPARING PIXEL WITH PIXEL', rowsMidX, NEIGHBOUR_ROWS_Z[0] - 0.2, PALETTE.amber, 0.18),
      label('ITS FIVE CLOSEST, COMPARING THE SIX NUMBERS', rowsMidX, NEIGHBOUR_ROWS_Z[1] - 0.2, PALETTE.phosphor, 0.18),
      label('RED = A DIFFERENT KIND OF STROKE', rowsMidX, NEIGHBOUR_ROWS_Z[1] + NEIGHBOUR_TILE + 0.2, PALETTE.frame, 0.16),
    );

    // ---- AlexNet ----
    const alexnet = this.groups.alexnet;
    alexnet.name = 'conv-alexnet';
    let x = -3.3;
    let mostWeights = 0;
    for (const layer of ALEXNET_LAYERS) mostWeights = Math.max(mostWeights, layer.weights);
    ALEXNET_LAYERS.forEach((layer, index) => {
      const dense = layer.side === 1;
      const width = dense ? 0.04 : Math.max(0.04, layer.channels * CHANNEL_SCALE);
      const depth = dense ? layer.channels * DENSE_SCALE : layer.side * SPATIAL_SCALE;
      const height = dense ? 0.04 : depth;
      if (index > 0) x += dense || ALEXNET_LAYERS[index - 1].side === 1 ? DENSE_GAP : LAYER_GAP;
      this.layerX.push(x);
      this.layerWidth.push(width);
      const box = new THREE.LineSegments(
        new THREE.EdgesGeometry(new THREE.BoxGeometry(width, height, depth)),
        new THREE.LineBasicMaterial({ color: dense ? PALETTE.amber : PALETTE.phosphor }),
      );
      box.name = `conv-alexnet-layer-${index}`;
      box.position.set(x + width / 2, height / 2, LAYERS_MID_Z);
      box.userData.size = [width, height, depth];
      const mid = x + width / 2;
      const barHalf = 0.16;
      const reach = (layer.weights / mostWeights) * BARS_REACH;
      this.layerBars.rect(index, mid - barHalf, BARS_BASE_Z - reach, mid + barHalf, BARS_BASE_Z);
      alexnet.add(box, label(layer.name, mid, 0.5, dense ? PALETTE.amber : PALETTE.phosphor, 0.17));
      x += width;
    });
    this.layerHighlight = new THREE.Mesh(
      new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshBasicMaterial({ color: PALETTE.cyan, transparent: true, opacity: 0.28, depthWrite: false }),
    );
    this.layerHighlight.name = 'conv-alexnet-highlight';
    const layersMidX = (this.layerX[0] + x) / 2;
    this.layerBanners = [banner(layersMidX, -2.72, 1600, 0.24), banner(layersMidX, -2.4, 1600, 0.2)];
    alexnet.add(
      this.layerBars.mesh,
      this.layerHighlight,
      ...this.layerBanners.map((line) => line.sprite),
      segments('conv-alexnet-base', [this.layerX[0] - 0.2, FLOOR_Y, BARS_BASE_Z, x + 0.2, FLOOR_Y, BARS_BASE_Z], PALETTE.frame),
      label('WEIGHTS IN EACH LAYER, ALL TO ONE SCALE', layersMidX, 0.95, PALETTE.cyan, 0.18),
    );

    this.root.add(wall, window, neighbours, alexnet, this.pictureHighlight.line);
    this.pictureHighlight.line.visible = false;
    this.setLayout('wall');
    this.showLayer(0);
  }

  get currentLayout(): ConvStageLayout {
    return this.layout;
  }

  setLayout(layout: ConvStageLayout): void {
    this.layout = layout;
    for (const [name, group] of Object.entries(this.groups)) group.visible = name === layout;
    this.hovered = '';
    this.pictureHighlight.line.visible = false;
    if (this.latest) this.apply(this.latest);
  }

  /** Redraws whichever of the wall and the neighbour drawing is on the stage. */
  apply(payload: ConvNetPayload): void {
    this.latest = payload;
    if (this.layout === 'wall') this.applyWall(payload);
    else if (this.layout === 'neighbours') this.applyNeighbours(payload);
  }

  /** Redraws the window drawing from the state of the hand sweep. */
  applySweep(sweep: WindowSweep): void {
    paintGrey(this.figureSheet, 0, sweep.figure, 0);
    this.figureSheet.flush();
    paintSigned(this.handKernelSheet, 0, sweep.kernel, 0);
    this.handKernelSheet.flush();
    const ox = sweep.cell % MAP_SIZE;
    const oy = Math.floor(sweep.cell / MAP_SIZE);
    for (let i = 0; i < KERNEL_WEIGHTS; i++) {
      const px = ox + (i % KERNEL_SIZE);
      const py = oy + Math.floor(i / KERNEL_SIZE);
      const grey = 0.1 + 0.9 * sweep.figure[py * IMAGE_SIZE + px];
      this.patchSheet.set(0, i, grey, grey, grey);
    }
    this.patchSheet.flush();
    paintHeat(this.sweepMapSheet, 0, sweep.map, 0, KERNEL_SIZE, PALETTE.amber);
    this.sweepMapSheet.flush();

    const wx = FIGURE_X + ox * PIXEL;
    const wz = FIGURE_Z + oy * PIXEL;
    this.windowFrame.set(wx, wz, wx + KERNEL_SIZE * PIXEL, wz + KERNEL_SIZE * PIXEL);
    const cx = SWEEP_MAP_X + ox * PIXEL;
    const cz = SWEEP_MAP_Z + oy * PIXEL;
    this.cellFrame.set(cx, cz, cx + PIXEL, cz + PIXEL);
    const sum = sweep.lastSum;
    this.sumBanner.setText(
      stageText(`TOTAL ${sum >= 0 ? '+' : '−'}${Math.abs(sum).toFixed(2)}`),
      sum > 0 ? PALETTE.amber : PALETTE.frame,
    );
    this.sweepBanner.setText(
      stageText(`POSITION ${Math.max(1, sweep.done)} OF ${MAP_CELLS} · LARGEST TOTAL SO FAR ${sweep.peak.toFixed(2)}`),
      PALETTE.cyan,
    );
  }

  /** Marks one layer of AlexNet and writes its numbers above the drawing. */
  showLayer(index: number): void {
    const layers = ALEXNET_LAYERS;
    const at = Math.min(layers.length - 1, Math.max(0, index));
    this.shownLayer = at;
    const box = this.groups.alexnet.getObjectByName(`conv-alexnet-layer-${at}`);
    if (box) {
      const [width, height, depth] = box.userData.size as [number, number, number];
      this.layerHighlight.position.copy(box.position);
      this.layerHighlight.scale.set(Math.max(width, 0.1), Math.max(height, 0.1), depth);
    }
    layers.forEach((layer, i) => {
      const base = layer.side === 1 ? PALETTE.amber : PALETTE.phosphor;
      this.layerBars.tint(i, i === at ? PALETTE.cyan : base, i === at ? 1 : 0.75);
    });
    const [headline, detail] = describeLayer(at);
    this.layerBanners[0].setText(stageText(headline), PALETTE.cyan);
    this.layerBanners[1].setText(stageText(detail), PALETTE.phosphor);
  }

  get layer(): number {
    return this.shownLayer;
  }

  update(): void {
    // Nothing here animates between steps.
  }

  /** The picture under a pointer ray, as `picture:<set>:<index>`. */
  pickInspectable(ray: THREE.Ray): string | null {
    if (this.layout !== 'wall' && this.layout !== 'neighbours') return null;
    if (Math.abs(ray.direction.y) < 1e-6) return null;
    const t = (FLOOR_Y - ray.origin.y) / ray.direction.y;
    if (t < 0) return null;
    const x = ray.origin.x + t * ray.direction.x;
    const z = ray.origin.z + t * ray.direction.z;
    const wall = this.layout === 'wall';
    const centres = wall ? this.wallCentres : this.galleryCentres;
    const half = (wall ? TILE : GALLERY_TILE) / 2;
    for (let i = 0; i < centres.length / 2; i++) {
      if (Math.abs(x - centres[i * 2]) <= half && Math.abs(z - centres[i * 2 + 1]) <= half) {
        if (!wall) return `picture:gallery:${i}`;
        return i < this.sets.left.count ? `picture:left:${i}` : `picture:right:${i - this.sets.left.count}`;
      }
    }
    return null;
  }

  onInspectableHover(id: string | null, clientX: number, clientY: number): void {
    const picture = parsePictureId(id);
    const key = picture ? `${picture.set}:${picture.index}` : '';
    if (key !== this.hovered) {
      this.hovered = key;
      this.pictureHighlight.line.visible = picture !== null;
      if (picture) {
        const wall = picture.set !== 'gallery';
        const centres = wall ? this.wallCentres : this.galleryCentres;
        const tile = picture.set === 'right' ? this.sets.left.count + picture.index : picture.index;
        const half = (wall ? TILE : GALLERY_TILE) / 2;
        const cx = centres[tile * 2];
        const cz = centres[tile * 2 + 1];
        this.pictureHighlight.set(cx - half, cz - half, cx + half, cz + half);
      }
    }
    this.options.onPictureHover?.(picture, clientX, clientY);
  }

  /** Every sheet is some material's map, so this releases the textures too. */
  dispose(): void {
    disposeObject(this.root);
  }

  private curveZ(share: number): number {
    return CURVE_BOTTOM_Z - share * (CURVE_BOTTOM_Z - CURVE_TOP_Z);
  }

  /** Where a picture sits in the sheet of all pictures. */
  private pictureCell(picture: PictureRef): number {
    const { left, right } = this.sets;
    if (picture.set === 'left') return picture.index;
    if (picture.set === 'right') return left.count + picture.index;
    return left.count + right.count + picture.index;
  }

  private applyWall(payload: ConvNetPayload): void {
    const { left, right } = this.sets;
    const conv = payload.model === 'conv';
    for (let i = 0; i < left.count; i++) {
      this.wallTiles.tint(i, payload.left.predicted[i] === left.kinds[i] ? RIGHT_TINT : WRONG_TINT);
    }
    for (let i = 0; i < right.count; i++) {
      this.wallTiles.tint(left.count + i, payload.right.predicted[i] === right.kinds[i] ? RIGHT_TINT : WRONG_TINT);
    }
    const name = conv ? 'SLIDING KERNELS' : 'DENSE NETWORK';
    this.wallBanner.setText(
      stageText(
        `${name} · ${formatCount(payload.weightCount)} WEIGHTS · ${payload.trainRight} OF ${payload.trainCount} TRAINING PICTURES CORRECT`,
      ),
      PALETTE.amber,
    );
    const heads: readonly [string, number, number][] = [
      ['NEW · LEFT HALF', payload.left.right, payload.left.count],
      ['NEW · RIGHT HALF', payload.right.right, payload.right.count],
    ];
    heads.forEach(([text, rightCount, count], block) => {
      this.blockHeads[block].setText(stageText(`${text} · ${rightCount} OF ${count} CORRECT`), SERIES_COLORS[block + 1]);
    });
    const everywhere = payload.trainRegion === 'anywhere';
    this.blockNotes[0].setText(stageText('TRAINING STROKES LAY IN THIS HALF'), PALETTE.frame);
    this.blockNotes[1].setText(
      stageText(everywhere ? 'TRAINING STROKES LAY IN THIS HALF TOO' : 'NO TRAINING STROKE LAY IN THIS HALF'),
      everywhere ? PALETTE.frame : PALETTE.amber,
    );

    this.unitTiles.mesh.visible = !conv;
    this.kernelTiles.mesh.visible = conv;
    this.mapTiles.mesh.visible = conv;
    this.mapNote.visible = conv;
    this.rowTitle.setText(
      stageText(
        conv
          ? `ITS ${KERNEL_COUNT} KERNELS · 25 WEIGHTS EACH, USED AT EVERY POSITION`
          : `${SHOWN_UNITS} OF ITS ${DENSE_HIDDEN_UNITS} HIDDEN NEURONS · 256 WEIGHTS EACH, ONE PER PIXEL`,
      ),
      PALETTE.cyan,
    );
    if (conv) {
      let peak = 0;
      for (let k = 0; k < KERNEL_COUNT; k++) peak = Math.max(peak, payload.pooled[k]);
      for (let k = 0; k < KERNEL_COUNT; k++) {
        paintSigned(this.kernelSheet, k, payload.kernels, k * KERNEL_WEIGHTS);
        paintHeat(this.mapSheet, k, payload.maps, k * MAP_CELLS, peak, PALETTE.amber);
        const favourite = payload.kernelFavourite[k];
        this.kernelLabels[k].setText(
          stageText(favourite < 0 ? 'SILENT' : `LIKES ${STROKE_GLYPHS[favourite]} ${STROKE_NAMES[favourite]}`),
          favourite < 0 ? PALETTE.frame : PALETTE.phosphor,
        );
        this.kernelLabels[k].sprite.visible = true;
        const at = payload.peaks[k];
        this.peakMarks[k].line.visible = at >= 0;
        if (at >= 0) {
          const cell = ROW_TILE / MAP_SIZE;
          const x = BLOCK_LEFT[0] + k * ROW_PITCH + (at % MAP_SIZE) * cell;
          const z = MAP_Z + Math.floor(at / MAP_SIZE) * cell;
          this.peakMarks[k].set(x, z, x + cell, z + cell);
        }
      }
      this.kernelSheet.flush();
      this.mapSheet.flush();
    } else {
      for (let unit = 0; unit < SHOWN_UNITS; unit++) {
        paintSigned(this.unitSheet, unit, payload.denseUnits, unit * IMAGE_PIXELS);
        this.kernelLabels[unit].sprite.visible = false;
        this.peakMarks[unit].line.visible = false;
      }
      this.unitSheet.flush();
    }

    this.selectedTile.show(0, this.pictureCell(payload.selected));
    const answersX = PANEL_X + PANEL_TILE + 0.55;
    for (let kind = 0; kind < STROKE_KINDS; kind++) {
      const z = TOP_Z + 0.03 + kind * 0.3;
      const reach = Math.max(0.01, payload.probabilities[kind] * (PANEL_RIGHT - answersX));
      this.answerBars.rect(kind, answersX, z, answersX + reach, z + 0.2);
      this.answerBars.tint(kind, kind === payload.selectedKind ? PALETTE.phosphor : WRONG_TINT, kind === payload.selectedPredicted ? 1 : 0.55);
    }
    const correct = payload.selectedPredicted === payload.selectedKind;
    this.pictureBanner.setText(
      stageText(
        `${STROKE_NAMES[payload.selectedKind]} STROKE · IT SAYS ${STROKE_NAMES[payload.selectedPredicted]} · ${correct ? 'CORRECT' : 'WRONG'}`,
      ),
      correct ? PALETTE.phosphor : WRONG_TINT,
    );

    this.curves.forEach((line, series) => {
      const positions = line.geometry.getAttribute('position') as THREE.BufferAttribute;
      let count = 0;
      for (let step = 0; step <= payload.step; step++) {
        const share = payload.history[step * 3 + series];
        if (Number.isNaN(share)) continue;
        const x = PANEL_X + (step / payload.stepBudget) * (PANEL_RIGHT - PANEL_X);
        positions.setXYZ(count++, x, FLOOR_Y + 0.002 * (series + 1), this.curveZ(share));
      }
      positions.needsUpdate = true;
      line.geometry.setDrawRange(0, count);
    });
  }

  private applyNeighbours(payload: ConvNetPayload): void {
    const report = payload.neighbours;
    const { gallery, left, right } = this.sets;
    if (!report) return;
    const base = left.count + right.count;
    const queryKind = gallery.kinds[report.query];
    this.queryTile.show(0, base + report.query);
    this.queryBanner.setText(stageText(`${STROKE_NAMES[queryKind]} STROKE`), PALETTE.cyan);
    for (let i = 0; i < gallery.count; i++) {
      this.galleryTiles.tint(i, i === report.query ? WHITE : RIGHT_TINT, i === report.query ? 1 : 0.62);
    }
    const queryX = this.galleryCentres[report.query * 2];
    const queryZ = this.galleryCentres[report.query * 2 + 1];
    const queryHalf = GALLERY_TILE / 2;
    this.queryFrame.set(queryX - queryHalf, queryZ - queryHalf, queryX + queryHalf, queryZ + queryHalf);

    let reach = 0;
    for (let k = 0; k < KERNEL_COUNT; k++) reach = Math.max(reach, report.queryFeatures[k]);
    const baseZ = TOP_Z + PANEL_TILE;
    for (let k = 0; k < KERNEL_COUNT; k++) {
      const x = 4.55 + k * 0.32;
      const height = reach > 0 ? Math.max(0.01, (report.queryFeatures[k] / reach) * (PANEL_TILE - 0.1)) : 0.01;
      this.featureBars.rect(k, x, baseZ - height, x + 0.24, baseZ);
      this.featureBars.tint(k, PALETTE.phosphor);
    }

    const rows: readonly [Int32Array, number, string][] = [
      [report.byPixels, report.pixelSameKind, 'BY PIXELS'],
      [report.byFeatures, report.featureSameKind, 'BY THE SIX NUMBERS'],
    ];
    rows.forEach(([nearest, sameKind, how], row) => {
      for (let rank = 0; rank < NEIGHBOUR_COUNT; rank++) {
        const tile = row * NEIGHBOUR_COUNT + rank;
        const picture = nearest[rank];
        this.neighbourTiles.show(tile, base + Math.max(0, picture));
        this.neighbourTiles.tint(tile, picture >= 0 && gallery.kinds[picture] === queryKind ? RIGHT_TINT : WRONG_TINT);
      }
      this.neighbourScores[row].setText(
        stageText(`${how}: ${sameKind} OF ${report.gallerySize} PICTURES HAVE A CLOSEST MATCH OF THEIR OWN KIND`),
        row === 0 ? PALETTE.amber : PALETTE.phosphor,
      );
    });
  }
}

/** Reads `picture:<set>:<index>` back into a picture. */
export function parsePictureId(id: string | null): PictureRef | null {
  if (!id || !id.startsWith('picture:')) return null;
  const [, set, index] = id.split(':');
  if (set !== 'left' && set !== 'right' && set !== 'gallery') return null;
  return { set, index: Number(index) };
}
