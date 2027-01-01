import * as THREE from 'three';
import type { PhotoSet } from '../../datasets/photoSet';
import { PHOTO_GREY_LEVELS } from '../../datasets/photoSet';
import { disposeObject } from '../../scene/dispose';
import { PALETTE } from '../../scene/palette';
import { createDynamicTextSprite, createTextSprite, type DynamicTextSprite } from '../../scene/textSprite';
import type { VisualizationSceneHandle } from '../../scene/types';
import type { PhotoClassifierPayload } from './photoClassifierEngine';

/** Side of one photo on the wall, in world units. */
const TILE = 0.15;
const BLOCK_COLUMNS = 20;
/** Gap between the block of class-0 photos and the block of class-1 photos. */
const BLOCK_GAP = 0.3;
const WALL_Y = 0.02;
const WALL_TOP_Z = -2.2;
/** The score strip: one bar chart per class, back to back. */
const STRIP_BINS = 40;
const STRIP_MID_Z = 2.45;
const STRIP_BAR_REACH = 0.48;
/** The panel to the right of the wall. */
const PANEL_X = 3.75;
const PANEL_TILE = 1.15;
const CURVE_LEFT = PANEL_X;
const CURVE_RIGHT = PANEL_X + 2.65;
const CURVE_TOP_Z = 0.05;
const CURVE_BOTTOM_Z = 1.55;
/** The error curve's scale tops out here; an untrained neuron sits at half. */
const CURVE_FULL_SHARE = 0.6;

const RIGHT_TINT = new THREE.Color(0.86, 0.9, 0.88);
const WRONG_TINT = PALETTE.alert;
const CLASS_COLORS: readonly [THREE.Color, THREE.Color] = [PALETTE.phosphor, PALETTE.amber];

export interface PhotoWallViewOptions {
  /** The pointer moved onto a photo of the wall (its index in the set) or off the wall (`null`). */
  readonly onPhotoHover?: (photo: number | null, clientX: number, clientY: number) => void;
}

/**
 * Chapter 01's last beat: every training photo as a tile, red while the model has it on the
 * wrong side.
 *
 * Left of the gap are the photos of class 0, right of it those of class 1. Below the wall each
 * photo is reduced to the one number the model gives it, which is all a single neuron has to
 * go on: the two classes' bar charts overlap, and whatever overlaps is wrong. To the right are
 * one photo, the weights it is multiplied by, and the share of photos wrong over the run.
 */
export class PhotoWallView implements VisualizationSceneHandle {
  readonly kind = 'point-cloud' as const;
  readonly root = new THREE.Group();

  private readonly options: PhotoWallViewOptions;
  private set: PhotoSet | null = null;
  private readonly content = new THREE.Group();
  private readonly notice: DynamicTextSprite;

  private atlas: THREE.DataTexture | null = null;
  private atlasColumns = 1;
  private atlasRows = 1;
  private wallColors: THREE.BufferAttribute | null = null;
  /** For each training photo, the first of its four vertices on the wall. */
  private tileVertex = new Uint32Array(0);
  /** World x and z of each training photo's tile centre. */
  private tileCentre = new Float32Array(0);
  private hovered = -1;
  private selected = 0;
  private readonly highlight: THREE.LineLoop;

  private stripPositions: THREE.BufferAttribute | null = null;
  private stripColors: THREE.BufferAttribute | null = null;
  private readonly stripCounts = new Float32Array(STRIP_BINS * 2);

  private weightTexture: THREE.DataTexture | null = null;
  private photoTileUv: THREE.BufferAttribute | null = null;
  private weightsHead: DynamicTextSprite | null = null;
  private curve: THREE.Line | null = null;
  private readonly wrongBanner: DynamicTextSprite;
  private readonly photoBanner: DynamicTextSprite;
  private latest: PhotoClassifierPayload | null = null;

  constructor(options: PhotoWallViewOptions = {}) {
    this.options = options;
    this.root.name = 'photo-wall-view';
    this.content.name = 'photo-wall-content';
    this.content.visible = false;

    const banner = { widthPx: 1100, heightPx: 68, worldHeight: 0.34, fontPx: 34 };
    this.notice = createDynamicTextSprite(banner);
    this.notice.sprite.position.set(1.4, 0.2, 0);
    this.wrongBanner = createDynamicTextSprite(banner);
    this.wrongBanner.sprite.position.set(0, 0.2, WALL_TOP_Z - 0.62);
    this.photoBanner = createDynamicTextSprite({ widthPx: 900, heightPx: 60, worldHeight: 0.26, fontPx: 30 });
    this.photoBanner.sprite.position.set(PANEL_X + 1.32, 0.2, WALL_TOP_Z + PANEL_TILE + 0.28);

    this.highlight = new THREE.LineLoop(
      new THREE.BufferGeometry().setAttribute(
        'position',
        new THREE.BufferAttribute(new Float32Array(12), 3),
      ),
      new THREE.LineBasicMaterial({ color: PALETTE.cyan, depthTest: false }),
    );
    this.highlight.name = 'photo-wall-highlight';
    this.highlight.renderOrder = 5;
    this.highlight.visible = false;

    this.content.add(this.wrongBanner.sprite, this.photoBanner.sprite, this.highlight);
    this.root.add(this.content, this.notice.sprite);
    this.showNotice('LOADING THE PHOTO SET');
  }

  /** Replaces the stage with a one-line message: the photos are loading, or are not installed. */
  showNotice(text: string): void {
    this.notice.setText(stageText(text), PALETTE.amber);
    this.notice.sprite.visible = true;
    this.content.visible = false;
  }

  /** Builds the wall for a photo set. Called once the set has arrived. */
  setPhotoSet(set: PhotoSet): void {
    if (this.set) throw new Error('PhotoWallView already holds a photo set');
    this.set = set;
    this.buildAtlas(set);
    this.buildWall(set);
    this.buildStrip();
    this.buildPanel(set);
    this.notice.sprite.visible = false;
    this.content.visible = true;
    this.selectPhoto(0);
    if (this.latest) this.apply(this.latest);
  }

  apply(payload: PhotoClassifierPayload): void {
    this.latest = payload;
    const set = this.set;
    if (!set || !this.wallColors || !this.stripPositions || !this.stripColors) return;
    if (payload.trainCount !== set.trainCount) {
      throw new Error(`PhotoWallView holds ${set.trainCount} training photos, payload has ${payload.trainCount}`);
    }

    const colors = this.wallColors.array as Float32Array;
    for (let photo = 0; photo < set.trainCount; photo++) {
      const tint = payload.wrong[photo] === 1 ? WRONG_TINT : RIGHT_TINT;
      const at = this.tileVertex[photo] * 3;
      for (let v = 0; v < 4; v++) {
        colors[at + v * 3] = tint.r;
        colors[at + v * 3 + 1] = tint.g;
        colors[at + v * 3 + 2] = tint.b;
      }
    }
    this.wallColors.needsUpdate = true;

    this.paintStrip(set, payload);
    this.paintWeights(payload);
    if (this.curve) {
      const positions = this.curve.geometry.getAttribute('position') as THREE.BufferAttribute;
      for (let step = 0; step <= payload.step; step++) {
        const share = Math.min(CURVE_FULL_SHARE, payload.history[step]) / CURVE_FULL_SHARE;
        positions.setXYZ(
          step,
          CURVE_LEFT + ((CURVE_RIGHT - CURVE_LEFT) * step) / payload.stepBudget,
          WALL_Y,
          CURVE_BOTTOM_Z - share * (CURVE_BOTTOM_Z - CURVE_TOP_Z),
        );
      }
      positions.needsUpdate = true;
      this.curve.geometry.setDrawRange(0, payload.step + 1);
    }

    const total = payload.trainCount.toLocaleString('en-US');
    this.wrongBanner.setText(
      stageText(`${payload.wrongCount.toLocaleString('en-US')} OF ${total} PHOTOS ON THE WRONG SIDE`),
      payload.wrongCount === 0 ? PALETTE.phosphor : WRONG_TINT,
    );
    // One neuron has one set of weights. A hidden layer has one set per neuron, so the tile
    // shows the set the output leans on most and says so.
    this.weightsHead?.setText(
      stageText(payload.model === 'perceptron' ? 'THE WEIGHTS' : 'ONE NEURON’S WEIGHTS'),
      PALETTE.cyan,
    );
    this.describeSelected();
  }

  update(): void {
    // Nothing here animates between training steps.
  }

  /** The training photo under a pointer ray, as `photo:<index>`. */
  pickInspectable(ray: THREE.Ray): string | null {
    const set = this.set;
    if (!set || !this.content.visible || Math.abs(ray.direction.y) < 1e-6) return null;
    const t = (WALL_Y - ray.origin.y) / ray.direction.y;
    if (t < 0) return null;
    const x = ray.origin.x + t * ray.direction.x;
    const z = ray.origin.z + t * ray.direction.z;
    const half = TILE / 2;
    for (let photo = 0; photo < set.trainCount; photo++) {
      if (Math.abs(x - this.tileCentre[photo * 2]) <= half && Math.abs(z - this.tileCentre[photo * 2 + 1]) <= half) {
        return `photo:${photo}`;
      }
    }
    return null;
  }

  onInspectableHover(id: string | null, clientX: number, clientY: number): void {
    const photo = id !== null && id.startsWith('photo:') ? Number(id.slice(6)) : -1;
    if (photo !== this.hovered) {
      this.hovered = photo;
      this.highlight.visible = photo >= 0;
      if (photo >= 0) {
        this.selectPhoto(photo);
        const x = this.tileCentre[photo * 2];
        const z = this.tileCentre[photo * 2 + 1];
        const half = TILE / 2;
        const positions = this.highlight.geometry.getAttribute('position') as THREE.BufferAttribute;
        positions.setXYZ(0, x - half, WALL_Y + 0.01, z - half);
        positions.setXYZ(1, x + half, WALL_Y + 0.01, z - half);
        positions.setXYZ(2, x + half, WALL_Y + 0.01, z + half);
        positions.setXYZ(3, x - half, WALL_Y + 0.01, z + half);
        positions.needsUpdate = true;
      }
    }
    this.options.onPhotoHover?.(photo >= 0 ? photo : null, clientX, clientY);
  }

  /** The photo shown enlarged beside the weights. */
  get selectedPhoto(): number {
    return this.selected;
  }

  /** The atlas and the weight tile's texture are materials' maps, so this releases them too. */
  dispose(): void {
    disposeObject(this.root);
  }

  /** One texture holding every training photo, so the whole wall is a single draw call. */
  private buildAtlas(set: PhotoSet): void {
    const { width, height, trainCount } = set;
    this.atlasColumns = Math.ceil(Math.sqrt(trainCount * 1.6));
    this.atlasRows = Math.ceil(trainCount / this.atlasColumns);
    const atlasWidth = this.atlasColumns * width;
    const atlasHeight = this.atlasRows * height;
    const data = new Uint8Array(atlasWidth * atlasHeight * 4);
    for (let photo = 0; photo < trainCount; photo++) {
      const left = (photo % this.atlasColumns) * width;
      const top = Math.floor(photo / this.atlasColumns) * height;
      for (let row = 0; row < height; row++) {
        for (let col = 0; col < width; col++) {
          const grey = Math.round((set.pixels[(photo * height + row) * width + col] * 255) / (PHOTO_GREY_LEVELS - 1));
          const at = ((top + row) * atlasWidth + left + col) * 4;
          data[at] = data[at + 1] = data[at + 2] = grey;
          data[at + 3] = 255;
        }
      }
    }
    const atlas = new THREE.DataTexture(data, atlasWidth, atlasHeight, THREE.RGBAFormat);
    atlas.magFilter = THREE.NearestFilter;
    atlas.minFilter = THREE.LinearFilter;
    atlas.colorSpace = THREE.SRGBColorSpace;
    atlas.needsUpdate = true;
    this.atlas = atlas;
  }

  /** Texture coordinates of a photo in the atlas: left, right, top and bottom edge. */
  private photoUv(photo: number): readonly [u0: number, u1: number, vTop: number, vBottom: number] {
    const col = photo % this.atlasColumns;
    const row = Math.floor(photo / this.atlasColumns);
    return [col / this.atlasColumns, (col + 1) / this.atlasColumns, row / this.atlasRows, (row + 1) / this.atlasRows];
  }

  private buildWall(set: PhotoSet): void {
    const { trainCount, labels } = set;
    const perClass = [0, 0];
    for (let photo = 0; photo < trainCount; photo++) perClass[labels[photo]]++;
    const blockWidth = BLOCK_COLUMNS * TILE;
    const blockLeft = [-(BLOCK_GAP / 2) - blockWidth, BLOCK_GAP / 2];

    const positions = new Float32Array(trainCount * 12);
    const uvs = new Float32Array(trainCount * 8);
    const colors = new Float32Array(trainCount * 12);
    const indices = new Uint32Array(trainCount * 6);
    this.tileVertex = new Uint32Array(trainCount);
    this.tileCentre = new Float32Array(trainCount * 2);
    const placed = [0, 0];
    // A hair of space between tiles keeps neighbouring photos apart.
    const half = TILE / 2 - 0.006;
    for (let photo = 0; photo < trainCount; photo++) {
      const label = labels[photo];
      const slot = placed[label]++;
      const cx = blockLeft[label] + ((slot % BLOCK_COLUMNS) + 0.5) * TILE;
      const cz = WALL_TOP_Z + (Math.floor(slot / BLOCK_COLUMNS) + 0.5) * TILE;
      this.tileCentre[photo * 2] = cx;
      this.tileCentre[photo * 2 + 1] = cz;
      this.tileVertex[photo] = photo * 4;
      const [u0, u1, vTop, vBottom] = this.photoUv(photo);
      // Corners: far-left, far-right, near-right, near-left (far is the top of the photo).
      const corners = [
        [cx - half, cz - half, u0, vTop],
        [cx + half, cz - half, u1, vTop],
        [cx + half, cz + half, u1, vBottom],
        [cx - half, cz + half, u0, vBottom],
      ];
      corners.forEach(([x, z, u, v], corner) => {
        positions.set([x, WALL_Y, z], (photo * 4 + corner) * 3);
        uvs.set([u, v], (photo * 4 + corner) * 2);
        colors.set([RIGHT_TINT.r, RIGHT_TINT.g, RIGHT_TINT.b], (photo * 4 + corner) * 3);
      });
      indices.set([0, 3, 2, 0, 2, 1].map((corner) => photo * 4 + corner), photo * 6);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
    this.wallColors = new THREE.BufferAttribute(colors, 3);
    geometry.setAttribute('color', this.wallColors);
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    const wall = new THREE.Mesh(
      geometry,
      new THREE.MeshBasicMaterial({ map: this.atlas, vertexColors: true, side: THREE.DoubleSide }),
    );
    wall.name = 'photo-wall-tiles';

    const headZ = WALL_TOP_Z - 0.2;
    for (const label of [0, 1] as const) {
      const head = createTextSprite(
        stageText(`${perClass[label]} × ${set.classes[label]}`),
        CLASS_COLORS[label],
        0.24,
      );
      head.position.set(blockLeft[label] + blockWidth / 2, 0.2, headZ);
      this.content.add(head);
    }
    this.content.add(wall);
  }

  private buildStrip(): void {
    const quads = STRIP_BINS * 2;
    const positions = new Float32Array(quads * 12);
    const colors = new Float32Array(quads * 12);
    const indices = new Uint16Array(quads * 6);
    for (let quad = 0; quad < quads; quad++) {
      indices.set([0, 3, 2, 0, 2, 1].map((corner) => quad * 4 + corner), quad * 6);
    }
    const geometry = new THREE.BufferGeometry();
    this.stripPositions = new THREE.BufferAttribute(positions, 3);
    this.stripColors = new THREE.BufferAttribute(colors, 3);
    geometry.setAttribute('position', this.stripPositions);
    geometry.setAttribute('color', this.stripColors);
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));
    const bars = new THREE.Mesh(
      geometry,
      new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide }),
    );
    bars.name = 'photo-wall-strip';

    const halfWidth = this.stripHalfWidth();
    const lines = new THREE.LineSegments(
      new THREE.BufferGeometry().setAttribute(
        'position',
        new THREE.BufferAttribute(
          new Float32Array([
            -halfWidth, WALL_Y, STRIP_MID_Z, halfWidth, WALL_Y, STRIP_MID_Z,
            0, WALL_Y, STRIP_MID_Z - STRIP_BAR_REACH - 0.08, 0, WALL_Y, STRIP_MID_Z + STRIP_BAR_REACH + 0.08,
          ]),
          3,
        ),
      ),
      new THREE.LineBasicMaterial({ color: PALETTE.cyan }),
    );
    lines.name = 'photo-wall-strip-axes';
    const says = (text: string, x: number): THREE.Sprite => {
      const sprite = createTextSprite(stageText(text), PALETTE.cyan, 0.2);
      sprite.position.set(x, 0.2, STRIP_MID_Z + STRIP_BAR_REACH + 0.3);
      return sprite;
    };
    const set = this.set!;
    this.content.add(
      bars,
      lines,
      says(`◀ SCORE BELOW ZERO: SAYS ${set.classes[0]}`, -halfWidth / 2),
      says(`SCORE ABOVE ZERO: SAYS ${set.classes[1]} ▶`, halfWidth / 2),
    );
  }

  private stripHalfWidth(): number {
    return BLOCK_GAP / 2 + BLOCK_COLUMNS * TILE;
  }

  /**
   * Two bar charts of the scores, back to back: class 0 above the line, class 1 below it.
   * Scores are scaled by the largest one, so the cut at zero is always in the middle. A bar on
   * the wrong side of the cut for its class is red.
   */
  private paintStrip(set: PhotoSet, payload: PhotoClassifierPayload): void {
    const counts = this.stripCounts;
    counts.fill(0);
    let reach = 0;
    for (let photo = 0; photo < set.trainCount; photo++) reach = Math.max(reach, Math.abs(payload.scores[photo]));
    const scale = reach > 0 ? 1 / reach : 0;
    for (let photo = 0; photo < set.trainCount; photo++) {
      // A score of exactly zero says class 0, so it belongs to the last bin left of the cut.
      const unit = payload.scores[photo] * scale * 0.5 + 0.5;
      const bin = Math.max(0, Math.min(STRIP_BINS - 1, Math.ceil(unit * STRIP_BINS) - 1));
      counts[set.labels[photo] * STRIP_BINS + bin]++;
    }
    let tallest = 1;
    for (const count of counts) tallest = Math.max(tallest, count);

    const positions = this.stripPositions!.array as Float32Array;
    const colors = this.stripColors!.array as Float32Array;
    const halfWidth = this.stripHalfWidth();
    const binWidth = (halfWidth * 2) / STRIP_BINS;
    for (let label = 0; label < 2; label++) {
      for (let bin = 0; bin < STRIP_BINS; bin++) {
        const quad = label * STRIP_BINS + bin;
        const x0 = -halfWidth + bin * binWidth + 0.01;
        const x1 = x0 + binWidth - 0.02;
        const reachZ = (counts[quad] / tallest) * STRIP_BAR_REACH * (label === 0 ? -1 : 1);
        const zFar = Math.min(STRIP_MID_Z, STRIP_MID_Z + reachZ);
        const zNear = Math.max(STRIP_MID_Z, STRIP_MID_Z + reachZ);
        positions.set(
          [x0, WALL_Y, zFar, x1, WALL_Y, zFar, x1, WALL_Y, zNear, x0, WALL_Y, zNear],
          quad * 12,
        );
        // Bins left of the middle say class 0, bins right of it say class 1.
        const saysOne = bin >= STRIP_BINS / 2;
        const color = saysOne === (label === 1) ? CLASS_COLORS[label] : WRONG_TINT;
        for (let v = 0; v < 4; v++) colors.set([color.r, color.g, color.b], quad * 12 + v * 3);
      }
    }
    this.stripPositions!.needsUpdate = true;
    this.stripColors!.needsUpdate = true;
  }

  private buildPanel(set: PhotoSet): void {
    const tile = (left: number): THREE.BufferGeometry => {
      const geometry = new THREE.BufferGeometry();
      const top = WALL_TOP_Z;
      geometry.setAttribute(
        'position',
        new THREE.BufferAttribute(
          new Float32Array([
            left, WALL_Y, top, left + PANEL_TILE, WALL_Y, top,
            left + PANEL_TILE, WALL_Y, top + PANEL_TILE, left, WALL_Y, top + PANEL_TILE,
          ]),
          3,
        ),
      );
      geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 1, 1, 0, 1]), 2));
      geometry.setIndex([0, 3, 2, 0, 2, 1]);
      return geometry;
    };

    // The photo under the pointer, enlarged.
    const photoGeometry = tile(PANEL_X);
    this.photoTileUv = photoGeometry.getAttribute('uv') as THREE.BufferAttribute;
    const photoTile = new THREE.Mesh(
      photoGeometry,
      new THREE.MeshBasicMaterial({ map: this.atlas, side: THREE.DoubleSide }),
    );
    photoTile.name = 'photo-wall-photo';

    // Its partner: one weight per pixel, cyan where a bright pixel pushes towards class 1.
    const weightData = new Uint8Array(set.width * set.height * 4);
    this.weightTexture = new THREE.DataTexture(weightData, set.width, set.height, THREE.RGBAFormat);
    this.weightTexture.magFilter = THREE.NearestFilter;
    this.weightTexture.minFilter = THREE.NearestFilter;
    this.weightTexture.colorSpace = THREE.SRGBColorSpace;
    const weightTile = new THREE.Mesh(
      tile(PANEL_X + PANEL_TILE + 0.35),
      new THREE.MeshBasicMaterial({ map: this.weightTexture, side: THREE.DoubleSide }),
    );
    weightTile.name = 'photo-wall-weights';

    const label = (text: string, x: number, z: number, color: THREE.Color, height = 0.2): THREE.Sprite => {
      const sprite = createTextSprite(stageText(text), color, height);
      sprite.position.set(x, 0.2, z);
      return sprite;
    };
    const headZ = WALL_TOP_Z - 0.2;
    this.weightsHead = createDynamicTextSprite({ widthPx: 560, heightPx: 44, worldHeight: 0.22, fontPx: 30 });
    this.weightsHead.sprite.position.set(PANEL_X + PANEL_TILE * 1.5 + 0.45, 0.2, headZ);
    this.weightsHead.setText(stageText('THE WEIGHTS'), PALETTE.cyan);
    const times = label('×', PANEL_X + PANEL_TILE + 0.175, WALL_TOP_Z + PANEL_TILE / 2, PALETTE.cyan, 0.3);

    // The share of photos wrong, step by step.
    const curvePositions = new Float32Array(((this.latest?.stepBudget ?? 240) + 1) * 3);
    const curveGeometry = new THREE.BufferGeometry();
    curveGeometry.setAttribute('position', new THREE.BufferAttribute(curvePositions, 3));
    curveGeometry.setDrawRange(0, 0);
    this.curve = new THREE.Line(curveGeometry, new THREE.LineBasicMaterial({ color: WRONG_TINT }));
    this.curve.name = 'photo-wall-curve';
    this.curve.frustumCulled = false;
    const halfZ = CURVE_BOTTOM_Z - (0.5 / CURVE_FULL_SHARE) * (CURVE_BOTTOM_Z - CURVE_TOP_Z);
    const frame = new THREE.LineSegments(
      new THREE.BufferGeometry().setAttribute(
        'position',
        new THREE.BufferAttribute(
          new Float32Array([
            CURVE_LEFT, WALL_Y, CURVE_TOP_Z, CURVE_LEFT, WALL_Y, CURVE_BOTTOM_Z,
            CURVE_LEFT, WALL_Y, CURVE_BOTTOM_Z, CURVE_RIGHT, WALL_Y, CURVE_BOTTOM_Z,
            CURVE_LEFT, WALL_Y, halfZ, CURVE_RIGHT, WALL_Y, halfZ,
          ]),
          3,
        ),
      ),
      new THREE.LineBasicMaterial({ color: PALETTE.frame, transparent: true, opacity: 0.8 }),
    );
    frame.name = 'photo-wall-curve-frame';

    this.content.add(
      photoTile,
      weightTile,
      times,
      label('ONE PHOTO', PANEL_X + PANEL_TILE / 2, headZ, PALETTE.cyan),
      this.weightsHead.sprite,
      this.curve,
      frame,
      label('SHARE OF PHOTOS WRONG, STEP BY STEP', (CURVE_LEFT + CURVE_RIGHT) / 2, CURVE_TOP_Z - 0.22, WRONG_TINT, 0.18),
      label('HALF', CURVE_RIGHT + 0.3, halfZ, PALETTE.frame, 0.18),
      label('NONE', CURVE_RIGHT + 0.3, CURVE_BOTTOM_Z, PALETTE.frame, 0.18),
    );
  }

  /** Cyan for weights that push towards class 1, magenta for class 0, black for none. */
  private paintWeights(payload: PhotoClassifierPayload): void {
    const texture = this.weightTexture;
    if (!texture) return;
    const data = texture.image.data as Uint8Array;
    let reach = 0;
    for (const weight of payload.weights) reach = Math.max(reach, Math.abs(weight));
    const scale = reach > 0 ? 1 / reach : 0;
    for (let i = 0; i < payload.weights.length; i++) {
      const strength = Math.abs(payload.weights[i]) * scale;
      const color = payload.weights[i] >= 0 ? PALETTE.cyan : PALETTE.magenta;
      data[i * 4] = Math.round(color.r * strength * 255);
      data[i * 4 + 1] = Math.round(color.g * strength * 255);
      data[i * 4 + 2] = Math.round(color.b * strength * 255);
      data[i * 4 + 3] = 255;
    }
    texture.needsUpdate = true;
  }

  private selectPhoto(photo: number): void {
    this.selected = photo;
    if (this.photoTileUv) {
      const [u0, u1, vTop, vBottom] = this.photoUv(photo);
      this.photoTileUv.set([u0, vTop, u1, vTop, u1, vBottom, u0, vBottom]);
      this.photoTileUv.needsUpdate = true;
    }
    this.describeSelected();
  }

  private describeSelected(): void {
    const set = this.set;
    const payload = this.latest;
    if (!set || !payload) return;
    const photo = this.selected;
    const score = payload.scores[photo];
    const says = set.classes[score > 0 ? 1 : 0];
    const verdict = payload.wrong[photo] === 1 ? 'WRONG' : 'RIGHT';
    this.photoBanner.setText(
      stageText(`A ${set.classes[set.labels[photo]]} · SCORE ${score >= 0 ? '+' : '−'}${Math.abs(score).toFixed(1)} · SAYS ${says} · ${verdict}`),
      payload.wrong[photo] === 1 ? WRONG_TINT : PALETTE.phosphor,
    );
  }
}

/**
 * The shared sprite draws an ordinary space as a visible `␣` mark (it was made for showing
 * tokens), so stage sentences use no-break spaces, which it leaves alone.
 */
function stageText(text: string): string {
  return text.replace(/ /g, '\u00a0');
}
