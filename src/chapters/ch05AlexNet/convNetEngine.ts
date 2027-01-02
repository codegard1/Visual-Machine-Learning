import { Rng } from '../../model/rng';
import {
  IMAGE_PIXELS,
  IMAGE_SIZE,
  KERNEL_SIZE,
  KERNEL_WEIGHTS,
  MAP_CELLS,
  MAP_SIZE,
  STROKE_KINDS,
  handKernel,
  makeStrokeSet,
  makeWindowFigure,
  windowSum,
  type StrokeSet,
} from './strokes';

/**
 * Chapter 05: two networks given the same pictures of strokes.
 *
 * The DENSE network is the kind the book has used so far: every pixel wired to every neuron of
 * one hidden layer. A weight belongs to one pixel, so what it learns about a stroke in one place
 * says nothing about the same stroke one pixel over.
 *
 * The CONV network slides a few small kernels over the picture instead. Each kernel is one set
 * of 25 weights used at every position; the network keeps, for each kernel, only the strongest
 * response anywhere in the picture, and a last small layer turns those few numbers into an
 * answer. Where the stroke lies makes no difference to what reaches that last layer.
 *
 * Both are trained on strokes kept inside one half of the field and then scored on new pictures
 * from that half and on pictures from the half they never saw.
 */

export type ConvModel = 'dense' | 'conv';
/** Where the strokes of the training pictures lie. */
export type TrainRegion = 'left' | 'anywhere';
/** The two sets of pictures a network is scored on, named after the half their strokes lie in. */
export type TestSide = 'left' | 'right';

export const TRAIN_PICTURES = 240;
export const TEST_PICTURES = 120;
/** Every run, of either network, gets this many steps. */
export const CONV_STEP_BUDGET = 160;
const BATCH_SIZE = 24;
const BATCHES_PER_STEP = 2;
export const DENSE_HIDDEN_UNITS = 32;
export const KERNEL_COUNT = 6;
const DENSE_LEARNING_RATE = 0.01;
const CONV_LEARNING_RATE = 0.01;
const ADAM_BETA1 = 0.9;
const ADAM_BETA2 = 0.999;
const ADAM_EPSILON = 1e-8;
/** How many nearest pictures the neighbour beat lists in each space. */
export const NEIGHBOUR_COUNT = 5;
/** Pictures in the neighbour beat's gallery. */
export const GALLERY_PICTURES = 60;
/** How many of the dense network's hidden neurons have their weights drawn. */
export const SHOWN_UNITS = 6;

/** Weights and biases of the dense network: pixels → hidden layer → four answers. */
export const DENSE_WEIGHT_COUNT =
  DENSE_HIDDEN_UNITS * IMAGE_PIXELS + DENSE_HIDDEN_UNITS + STROKE_KINDS * DENSE_HIDDEN_UNITS + STROKE_KINDS;
/** Weights and biases of the convolutional network: the kernels, then one small layer of answers. */
export const CONV_WEIGHT_COUNT =
  KERNEL_COUNT * KERNEL_WEIGHTS + KERNEL_COUNT + STROKE_KINDS * KERNEL_COUNT + STROKE_KINDS;

export interface ConvNetConfig {
  readonly seed?: number;
  /** Which random starting weights to use; 0 is the set every beat opens on. */
  readonly start?: number;
  readonly model?: ConvModel;
  readonly trainRegion?: TrainRegion;
  /** Pictures in the neighbour gallery, or 0 to skip the neighbour search. */
  readonly gallerySize?: number;
}

/** One picture of one of the engine's sets. */
export interface PictureRef {
  readonly set: TestSide | 'gallery';
  readonly index: number;
}

export interface TestScore {
  readonly count: number;
  /** Pictures of this set the network names correctly. */
  readonly right: number;
  /** The kind the network names for each picture. Reused between snapshots. */
  readonly predicted: Uint8Array;
}

export interface NeighbourReport {
  readonly gallerySize: number;
  /** The picture being asked about: an index into the gallery. */
  readonly query: number;
  /** The gallery pictures closest to the query by raw pixel brightness, nearest first. */
  readonly byPixels: Int32Array;
  /** The gallery pictures closest to the query by the network's own features, nearest first. */
  readonly byFeatures: Int32Array;
  /** Of all gallery pictures, how many have a nearest pixel neighbour of their own kind. */
  readonly pixelSameKind: number;
  /** The same count with distance measured between feature lists. */
  readonly featureSameKind: number;
  /** The query's features: one number per kernel. Reused between snapshots. */
  readonly queryFeatures: Float32Array;
}

export interface ConvNetPayload {
  readonly model: ConvModel;
  readonly trainRegion: TrainRegion;
  readonly start: number;
  readonly step: number;
  readonly stepBudget: number;
  readonly finished: boolean;
  readonly weightCount: number;
  /** Mean cross-entropy over the pictures of the last step; before any step, over the training set. */
  readonly loss: number;
  /** Training pictures named correctly. */
  readonly trainRight: number;
  readonly trainCount: number;
  readonly left: TestScore;
  readonly right: TestScore;

  /** The picture shown enlarged, and what the network makes of it. */
  readonly selected: PictureRef;
  readonly selectedKind: number;
  readonly selectedPredicted: number;
  /** The network's four answers for the selected picture, adding up to 1. Reused between snapshots. */
  readonly probabilities: Float32Array;

  /** CONV: `KERNEL_COUNT × 25` kernel weights, row by row. Reused between snapshots. */
  readonly kernels: Float32Array;
  /** CONV: each kernel's response at every window position of the selected picture, negatives cut to zero. */
  readonly maps: Float32Array;
  /** CONV: the map cell where each kernel responds most to the selected picture, or -1 if it is silent. */
  readonly peaks: Int32Array;
  /** CONV: that strongest response, which is all the last layer is given. */
  readonly pooled: Float32Array;
  /** CONV: each kernel's mean strongest response to test pictures of each kind (`kernel × kind`). */
  readonly kernelMeans: Float32Array;
  /** CONV: the kind each kernel responds to most, or -1 for a kernel that never responds at all. */
  readonly kernelFavourite: Int8Array;

  /** DENSE: the first-layer weights of the first `SHOWN_UNITS` hidden neurons, 256 each. */
  readonly denseUnits: Float32Array;

  /**
   * The share of training, left-half and right-half pictures named correctly at each step that
   * was scored (`3 × (stepBudget + 1)` numbers; `NaN` for a step nobody asked about).
   */
  readonly history: Float32Array;

  readonly neighbours: NeighbourReport | null;
}

/*
 * Local copies of the sizes the inner loops count to. Under the test runner an imported binding
 * is looked up on its module every time it is read, which made a run ten times slower there.
 */
const PIXELS = IMAGE_PIXELS;
const SIDE = IMAGE_SIZE;
const K_SIDE = KERNEL_SIZE;
const K_WEIGHTS = KERNEL_WEIGHTS;
const M_SIDE = MAP_SIZE;
const M_CELLS = MAP_CELLS;
const KINDS = STROKE_KINDS;

class AdamState {
  readonly m: Float32Array;
  readonly v: Float32Array;
  steps = 0;

  constructor(size: number) {
    this.m = new Float32Array(size);
    this.v = new Float32Array(size);
  }

  reset(): void {
    this.m.fill(0);
    this.v.fill(0);
    this.steps = 0;
  }

  apply(weights: Float32Array, gradient: Float32Array, learningRate: number): void {
    this.steps++;
    const correct1 = 1 - ADAM_BETA1 ** this.steps;
    const correct2 = 1 - ADAM_BETA2 ** this.steps;
    const m = this.m;
    const v = this.v;
    for (let i = 0; i < weights.length; i++) {
      const g = gradient[i];
      m[i] = ADAM_BETA1 * m[i] + (1 - ADAM_BETA1) * g;
      v[i] = ADAM_BETA2 * v[i] + (1 - ADAM_BETA2) * g * g;
      weights[i] -= (learningRate * (m[i] / correct1)) / (Math.sqrt(v[i] / correct2) + ADAM_EPSILON);
    }
  }
}

// Layout of the dense network's weights in one array.
const DENSE_HIDDEN_BIAS = DENSE_HIDDEN_UNITS * IMAGE_PIXELS;
const DENSE_OUT = DENSE_HIDDEN_BIAS + DENSE_HIDDEN_UNITS;
const DENSE_OUT_BIAS = DENSE_OUT + STROKE_KINDS * DENSE_HIDDEN_UNITS;
// Layout of the convolutional network's weights in one array.
const CONV_KERNEL_BIAS = KERNEL_COUNT * KERNEL_WEIGHTS;
const CONV_OUT = CONV_KERNEL_BIAS + KERNEL_COUNT;
const CONV_OUT_BIAS = CONV_OUT + STROKE_KINDS * KERNEL_COUNT;

export class ConvNetEngine {
  #seed: number;
  #start: number;
  #model: ConvModel;
  #trainRegion: TrainRegion;
  #gallerySize: number;

  #train!: StrokeSet;
  #left!: StrokeSet;
  #right!: StrokeSet;
  #gallery: StrokeSet | null = null;
  /** For each gallery picture, every other gallery picture ordered by pixel distance. */
  #pixelOrder: Int32Array | null = null;
  #pixelSameKind = 0;

  #rng: Rng;
  #step = 0;
  #loss = 0;

  readonly #dense = new Float32Array(DENSE_WEIGHT_COUNT);
  readonly #denseGradient = new Float32Array(DENSE_WEIGHT_COUNT);
  readonly #denseAdam = new AdamState(DENSE_WEIGHT_COUNT);
  readonly #hidden = new Float32Array(DENSE_HIDDEN_UNITS);
  readonly #hiddenDelta = new Float32Array(DENSE_HIDDEN_UNITS);

  readonly #conv = new Float32Array(CONV_WEIGHT_COUNT);
  readonly #convGradient = new Float32Array(CONV_WEIGHT_COUNT);
  readonly #convAdam = new AdamState(CONV_WEIGHT_COUNT);
  readonly #pooled = new Float32Array(KERNEL_COUNT);
  readonly #peaks = new Int32Array(KERNEL_COUNT);

  readonly #probabilities = new Float32Array(STROKE_KINDS);

  #selected: PictureRef = { set: 'left', index: 0 };
  #query = 0;

  // Scores are recomputed only after the weights have changed.
  #scoredAt = -1;
  #trainRight = 0;
  #leftRight = 0;
  #rightRight = 0;
  readonly #leftPredicted = new Uint8Array(TEST_PICTURES);
  readonly #rightPredicted = new Uint8Array(TEST_PICTURES);
  readonly #kernelMeans = new Float32Array(KERNEL_COUNT * STROKE_KINDS);
  readonly #kernelFavourite = new Int8Array(KERNEL_COUNT);
  #galleryFeatures: Float32Array | null = null;
  #featureSameKind = 0;

  readonly #shownProbabilities = new Float32Array(STROKE_KINDS);
  readonly #maps = new Float32Array(KERNEL_COUNT * MAP_CELLS);
  readonly #shownPeaks = new Int32Array(KERNEL_COUNT);
  readonly #shownPooled = new Float32Array(KERNEL_COUNT);
  readonly #history = new Float32Array(3 * (CONV_STEP_BUDGET + 1));
  readonly #byPixels = new Int32Array(NEIGHBOUR_COUNT);
  readonly #byFeatures = new Int32Array(NEIGHBOUR_COUNT);
  readonly #queryFeatures = new Float32Array(KERNEL_COUNT);

  constructor(config: ConvNetConfig = {}) {
    this.#seed = config.seed ?? 1958;
    this.#start = config.start ?? 0;
    this.#model = config.model ?? 'dense';
    this.#trainRegion = config.trainRegion ?? 'left';
    this.#gallerySize = config.gallerySize ?? 0;
    this.#rng = new Rng(this.#seed);
    this.#buildSets();
    this.reset();
  }

  get seed(): number {
    return this.#seed;
  }

  get start(): number {
    return this.#start;
  }

  get model(): ConvModel {
    return this.#model;
  }

  get trainRegion(): TrainRegion {
    return this.#trainRegion;
  }

  get gallerySize(): number {
    return this.#gallerySize;
  }

  get step(): number {
    return this.#step;
  }

  get stepBudget(): number {
    return CONV_STEP_BUDGET;
  }

  get finished(): boolean {
    return this.#step >= CONV_STEP_BUDGET;
  }

  get weightCount(): number {
    return this.#model === 'dense' ? DENSE_WEIGHT_COUNT : CONV_WEIGHT_COUNT;
  }

  get selected(): PictureRef {
    return this.#selected;
  }

  /** The gallery picture the neighbour search is about. */
  get query(): number {
    return this.#query;
  }

  /** The pictures of one set, for drawing. */
  pictures(set: PictureRef['set']): StrokeSet | null {
    return set === 'left' ? this.#left : set === 'right' ? this.#right : this.#gallery;
  }

  /** Changes what is trained on what. The network on hand is stale afterwards: call `reset()`. */
  configure(next: ConvNetConfig): void {
    const seed = next.seed ?? this.#seed;
    const trainRegion = next.trainRegion ?? this.#trainRegion;
    const gallerySize = next.gallerySize ?? this.#gallerySize;
    const setsChanged =
      seed !== this.#seed || trainRegion !== this.#trainRegion || gallerySize !== this.#gallerySize;
    this.#seed = seed;
    this.#trainRegion = trainRegion;
    this.#gallerySize = gallerySize;
    if (next.start !== undefined) this.#start = next.start;
    if (next.model !== undefined) this.#model = next.model;
    if (setsChanged) this.#buildSets();
  }

  /** Back to step 0 with the starting weights of this seed, start and model. */
  reset(): void {
    this.#rng = new Rng((this.#seed * 977 + this.#start * 7919 + (this.#model === 'dense' ? 5 : 11)) >>> 0);
    this.#step = 0;
    this.#scoredAt = -1;
    this.#history.fill(Number.NaN);
    if (this.#model === 'dense') {
      const w = this.#dense;
      w.fill(0);
      const spread = 0.5 * Math.sqrt(2 / IMAGE_PIXELS);
      for (let i = 0; i < DENSE_HIDDEN_BIAS; i++) w[i] = this.#rng.gaussian() * spread;
      const outSpread = Math.sqrt(1 / DENSE_HIDDEN_UNITS);
      for (let i = DENSE_OUT; i < DENSE_OUT_BIAS; i++) w[i] = this.#rng.gaussian() * outSpread;
      this.#denseAdam.reset();
    } else {
      const w = this.#conv;
      w.fill(0);
      for (let i = 0; i < CONV_KERNEL_BIAS; i++) w[i] = this.#rng.gaussian() * 0.2;
      const outSpread = Math.sqrt(1 / KERNEL_COUNT);
      for (let i = CONV_OUT; i < CONV_OUT_BIAS; i++) w[i] = this.#rng.gaussian() * outSpread;
      this.#convAdam.reset();
    }
    this.#loss = this.#meanLoss(this.#train);
  }

  /** One step: two batches of training pictures, each followed by a weight update. */
  trainStep(): void {
    if (this.finished) return;
    const train = this.#train;
    let loss = 0;
    for (let b = 0; b < BATCHES_PER_STEP; b++) {
      const gradient = this.#model === 'dense' ? this.#denseGradient : this.#convGradient;
      gradient.fill(0);
      for (let n = 0; n < BATCH_SIZE; n++) {
        const i = this.#rng.int(train.count);
        const base = i * IMAGE_PIXELS;
        const kind = train.kinds[i];
        if (this.#model === 'dense') {
          this.#forwardDense(train.pixels, base);
          this.#backwardDense(train.pixels, base, kind);
        } else {
          this.#forwardConv(train.pixels, base, null);
          this.#backwardConv(train.pixels, base, kind);
        }
        loss -= Math.log(Math.max(this.#probabilities[kind], 1e-9));
      }
      if (this.#model === 'dense') this.#denseAdam.apply(this.#dense, gradient, DENSE_LEARNING_RATE);
      else this.#convAdam.apply(this.#conv, gradient, CONV_LEARNING_RATE);
    }
    this.#loss = loss / (BATCH_SIZE * BATCHES_PER_STEP);
    this.#step++;
  }

  /** Chooses the picture shown enlarged. Out-of-range indices wrap around. */
  select(ref: PictureRef): void {
    const set = this.pictures(ref.set);
    if (!set) return;
    const index = ((ref.index % set.count) + set.count) % set.count;
    this.#selected = { set: ref.set, index };
    if (ref.set === 'gallery') this.#query = index;
  }

  /** Chooses the gallery picture the neighbour search is about. */
  setQuery(index: number): void {
    const gallery = this.#gallery;
    if (!gallery) return;
    this.#query = ((index % gallery.count) + gallery.count) % gallery.count;
    this.#selected = { set: 'gallery', index: this.#query };
  }

  snapshot(): ConvNetPayload {
    this.#score();
    const selected = this.#selected;
    const set = this.pictures(selected.set) ?? this.#left;
    const index = Math.min(selected.index, set.count - 1);
    const base = index * IMAGE_PIXELS;

    if (this.#model === 'dense') this.#forwardDense(set.pixels, base);
    else this.#forwardConv(set.pixels, base, this.#maps);
    this.#shownProbabilities.set(this.#probabilities);
    this.#shownPeaks.set(this.#peaks);
    this.#shownPooled.set(this.#pooled);

    return {
      model: this.#model,
      trainRegion: this.#trainRegion,
      start: this.#start,
      step: this.#step,
      stepBudget: CONV_STEP_BUDGET,
      finished: this.finished,
      weightCount: this.weightCount,
      loss: this.#loss,
      trainRight: this.#trainRight,
      trainCount: this.#train.count,
      left: { count: this.#left.count, right: this.#leftRight, predicted: this.#leftPredicted },
      right: { count: this.#right.count, right: this.#rightRight, predicted: this.#rightPredicted },
      selected: { set: selected.set, index },
      selectedKind: set.kinds[index],
      selectedPredicted: argmax(this.#shownProbabilities),
      probabilities: this.#shownProbabilities,
      kernels: this.#conv.subarray(0, CONV_KERNEL_BIAS),
      maps: this.#maps,
      peaks: this.#shownPeaks,
      pooled: this.#shownPooled,
      kernelMeans: this.#kernelMeans,
      kernelFavourite: this.#kernelFavourite,
      denseUnits: this.#dense.subarray(0, SHOWN_UNITS * IMAGE_PIXELS),
      history: this.#history,
      neighbours: this.#neighbourReport(),
    };
  }

  #buildSets(): void {
    const seed = this.#seed * 31;
    this.#train = makeStrokeSet(seed + 1, TRAIN_PICTURES, this.#trainRegion);
    this.#left = makeStrokeSet(seed + 2, TEST_PICTURES, 'left');
    this.#right = makeStrokeSet(seed + 3, TEST_PICTURES, 'right');
    this.#gallery = this.#gallerySize > 0 ? makeStrokeSet(seed + 9, this.#gallerySize, 'anywhere') : null;
    this.#pixelOrder = null;
    this.#galleryFeatures = null;
    this.#scoredAt = -1;
    this.#query = 0;
    if (this.#selected.set === 'gallery' && !this.#gallery) this.#selected = { set: 'left', index: 0 };
    if (this.#gallery) this.#rankByPixels(this.#gallery);
  }

  #forwardDense(pixels: Float32Array, base: number): void {
    const w = this.#dense;
    const hidden = this.#hidden;
    for (let j = 0; j < DENSE_HIDDEN_UNITS; j++) {
      let sum = w[DENSE_HIDDEN_BIAS + j];
      const row = j * PIXELS;
      for (let k = 0; k < PIXELS; k++) sum += w[row + k] * pixels[base + k];
      hidden[j] = sum > 0 ? sum : 0;
    }
    const out = this.#probabilities;
    for (let c = 0; c < KINDS; c++) {
      let sum = w[DENSE_OUT_BIAS + c];
      const row = DENSE_OUT + c * DENSE_HIDDEN_UNITS;
      for (let j = 0; j < DENSE_HIDDEN_UNITS; j++) sum += w[row + j] * hidden[j];
      out[c] = sum;
    }
    softmax(out);
  }

  /** Adds this picture's share of the gradient; expects `#forwardDense` to have just run on it. */
  #backwardDense(pixels: Float32Array, base: number, kind: number): void {
    const w = this.#dense;
    const g = this.#denseGradient;
    const hidden = this.#hidden;
    const delta = this.#hiddenDelta;
    const probabilities = this.#probabilities;
    delta.fill(0);
    for (let c = 0; c < KINDS; c++) {
      const d = (probabilities[c] - (c === kind ? 1 : 0)) / BATCH_SIZE;
      g[DENSE_OUT_BIAS + c] += d;
      const row = DENSE_OUT + c * DENSE_HIDDEN_UNITS;
      for (let j = 0; j < DENSE_HIDDEN_UNITS; j++) {
        g[row + j] += d * hidden[j];
        delta[j] += d * w[row + j];
      }
    }
    for (let j = 0; j < DENSE_HIDDEN_UNITS; j++) {
      if (hidden[j] <= 0) continue;
      g[DENSE_HIDDEN_BIAS + j] += delta[j];
      const row = j * PIXELS;
      for (let k = 0; k < PIXELS; k++) g[row + k] += delta[j] * pixels[base + k];
    }
  }

  /**
   * Slides every kernel over the picture and keeps its strongest response. When `maps` is given,
   * every response is also written there, with negatives cut to zero.
   */
  #forwardConv(pixels: Float32Array, base: number, maps: Float32Array | null): void {
    const w = this.#conv;
    const pooled = this.#pooled;
    const peaks = this.#peaks;
    for (let k = 0; k < KERNEL_COUNT; k++) {
      const kernel = k * K_WEIGHTS;
      const bias = w[CONV_KERNEL_BIAS + k];
      let best = 0;
      let at = -1;
      for (let oy = 0; oy < M_SIDE; oy++) {
        for (let ox = 0; ox < M_SIDE; ox++) {
          let sum = bias;
          for (let i = 0; i < K_SIDE; i++) {
            const row = base + (oy + i) * SIDE + ox;
            const kRow = kernel + i * K_SIDE;
            for (let j = 0; j < K_SIDE; j++) sum += w[kRow + j] * pixels[row + j];
          }
          const cell = oy * M_SIDE + ox;
          if (maps) maps[k * M_CELLS + cell] = sum > 0 ? sum : 0;
          if (sum > best) {
            best = sum;
            at = cell;
          }
        }
      }
      pooled[k] = best;
      peaks[k] = at;
    }
    const out = this.#probabilities;
    for (let c = 0; c < KINDS; c++) {
      let sum = w[CONV_OUT_BIAS + c];
      const row = CONV_OUT + c * KERNEL_COUNT;
      for (let k = 0; k < KERNEL_COUNT; k++) sum += w[row + k] * pooled[k];
      out[c] = sum;
    }
    softmax(out);
  }

  /**
   * Adds this picture's share of the gradient; expects `#forwardConv` to have just run on it.
   * A kernel is corrected only through the one window where it responded most, because that is
   * the only response the answer was built from.
   */
  #backwardConv(pixels: Float32Array, base: number, kind: number): void {
    const w = this.#conv;
    const g = this.#convGradient;
    const probabilities = this.#probabilities;
    const pooled = this.#pooled;
    for (let c = 0; c < KINDS; c++) {
      g[CONV_OUT_BIAS + c] += (probabilities[c] - (c === kind ? 1 : 0)) / BATCH_SIZE;
    }
    for (let k = 0; k < KERNEL_COUNT; k++) {
      let delta = 0;
      for (let c = 0; c < KINDS; c++) {
        const d = (probabilities[c] - (c === kind ? 1 : 0)) / BATCH_SIZE;
        delta += d * w[CONV_OUT + c * KERNEL_COUNT + k];
        g[CONV_OUT + c * KERNEL_COUNT + k] += d * pooled[k];
      }
      const at = this.#peaks[k];
      if (at < 0) continue;
      g[CONV_KERNEL_BIAS + k] += delta;
      const oy = Math.floor(at / M_SIDE);
      const ox = at % M_SIDE;
      for (let i = 0; i < K_SIDE; i++) {
        const row = base + (oy + i) * SIDE + ox;
        const kRow = k * K_WEIGHTS + i * K_SIDE;
        for (let j = 0; j < K_SIDE; j++) g[kRow + j] += delta * pixels[row + j];
      }
    }
  }

  #forward(pixels: Float32Array, base: number): void {
    if (this.#model === 'dense') this.#forwardDense(pixels, base);
    else this.#forwardConv(pixels, base, null);
  }

  #meanLoss(set: StrokeSet): number {
    let loss = 0;
    for (let i = 0; i < set.count; i++) {
      this.#forward(set.pixels, i * IMAGE_PIXELS);
      loss -= Math.log(Math.max(this.#probabilities[set.kinds[i]], 1e-9));
    }
    return loss / set.count;
  }

  /** Scores the network on every set it is asked about. Skipped while the weights are unchanged. */
  #score(): void {
    if (this.#scoredAt === this.#step) return;
    this.#scoredAt = this.#step;

    let trainRight = 0;
    for (let i = 0; i < this.#train.count; i++) {
      this.#forward(this.#train.pixels, i * IMAGE_PIXELS);
      if (argmax(this.#probabilities) === this.#train.kinds[i]) trainRight++;
    }
    this.#trainRight = trainRight;

    const means = this.#kernelMeans;
    means.fill(0);
    const perKind = new Float32Array(STROKE_KINDS);
    const scoreSet = (set: StrokeSet, predicted: Uint8Array): number => {
      let right = 0;
      for (let i = 0; i < set.count; i++) {
        this.#forward(set.pixels, i * IMAGE_PIXELS);
        const kind = set.kinds[i];
        predicted[i] = argmax(this.#probabilities);
        if (predicted[i] === kind) right++;
        if (this.#model === 'conv') {
          perKind[kind]++;
          for (let k = 0; k < KERNEL_COUNT; k++) means[k * STROKE_KINDS + kind] += this.#pooled[k];
        }
      }
      return right;
    };
    this.#leftRight = scoreSet(this.#left, this.#leftPredicted);
    this.#rightRight = scoreSet(this.#right, this.#rightPredicted);
    this.#history[this.#step * 3] = trainRight / this.#train.count;
    this.#history[this.#step * 3 + 1] = this.#leftRight / this.#left.count;
    this.#history[this.#step * 3 + 2] = this.#rightRight / this.#right.count;

    this.#kernelFavourite.fill(-1);
    if (this.#model === 'conv') {
      for (let k = 0; k < KERNEL_COUNT; k++) {
        let best = -1;
        for (let kind = 0; kind < STROKE_KINDS; kind++) {
          const at = k * STROKE_KINDS + kind;
          means[at] /= Math.max(1, perKind[kind]);
          if (means[at] > 0 && (best < 0 || means[at] > means[k * STROKE_KINDS + best])) best = kind;
        }
        this.#kernelFavourite[k] = best;
      }
    }

    this.#galleryFeatures = null;
    const gallery = this.#gallery;
    if (gallery && this.#model === 'conv') {
      const features = new Float32Array(gallery.count * KERNEL_COUNT);
      for (let i = 0; i < gallery.count; i++) {
        this.#forwardConv(gallery.pixels, i * IMAGE_PIXELS, null);
        features.set(this.#pooled, i * KERNEL_COUNT);
      }
      this.#galleryFeatures = features;
      let same = 0;
      for (let i = 0; i < gallery.count; i++) {
        if (gallery.kinds[nearestByFeatures(features, i, gallery.count, 1, null)] === gallery.kinds[i]) same++;
      }
      this.#featureSameKind = same;
    }
  }

  /** Pixel distances never change, so each picture's pixel neighbours are ranked once per gallery. */
  #rankByPixels(gallery: StrokeSet): void {
    const n = gallery.count;
    const order = new Int32Array(n * NEIGHBOUR_COUNT);
    const distance = new Float32Array(n);
    let same = 0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        let d = 0;
        for (let p = 0; p < IMAGE_PIXELS; p++) {
          const e = gallery.pixels[i * IMAGE_PIXELS + p] - gallery.pixels[j * IMAGE_PIXELS + p];
          d += e * e;
        }
        distance[j] = j === i ? Infinity : d;
      }
      takeNearest(distance, order, i * NEIGHBOUR_COUNT);
      if (gallery.kinds[order[i * NEIGHBOUR_COUNT]] === gallery.kinds[i]) same++;
    }
    this.#pixelOrder = order;
    this.#pixelSameKind = same;
  }

  #neighbourReport(): NeighbourReport | null {
    const gallery = this.#gallery;
    const features = this.#galleryFeatures;
    const order = this.#pixelOrder;
    if (!gallery || !features || !order) return null;
    const query = Math.min(this.#query, gallery.count - 1);
    this.#byPixels.set(order.subarray(query * NEIGHBOUR_COUNT, (query + 1) * NEIGHBOUR_COUNT));
    nearestByFeatures(features, query, gallery.count, NEIGHBOUR_COUNT, this.#byFeatures);
    this.#queryFeatures.set(features.subarray(query * KERNEL_COUNT, (query + 1) * KERNEL_COUNT));
    return {
      gallerySize: gallery.count,
      query,
      byPixels: this.#byPixels,
      byFeatures: this.#byFeatures,
      pixelSameKind: this.#pixelSameKind,
      featureSameKind: this.#featureSameKind,
      queryFeatures: this.#queryFeatures,
    };
  }
}

function softmax(values: Float32Array): void {
  let top = -Infinity;
  for (let i = 0; i < values.length; i++) if (values[i] > top) top = values[i];
  let total = 0;
  for (let i = 0; i < values.length; i++) {
    values[i] = Math.exp(values[i] - top);
    total += values[i];
  }
  for (let i = 0; i < values.length; i++) values[i] /= total;
}

function argmax(values: Float32Array): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}

/** Writes the indices of the `NEIGHBOUR_COUNT` smallest distances into `out`, nearest first. */
function takeNearest(distance: Float32Array, out: Int32Array, at: number): void {
  for (let rank = 0; rank < NEIGHBOUR_COUNT; rank++) {
    let best = -1;
    for (let j = 0; j < distance.length; j++) {
      if (distance[j] === Infinity) continue;
      if (best < 0 || distance[j] < distance[best]) best = j;
    }
    out[at + rank] = best;
    if (best >= 0) distance[best] = Infinity;
  }
}

/**
 * The `count` pictures whose feature lists lie closest to picture `i`'s, nearest first, written
 * into `out` when given. Returns the nearest one.
 */
function nearestByFeatures(
  features: Float32Array,
  i: number,
  pictures: number,
  count: number,
  out: Int32Array | null,
): number {
  const distance = new Float32Array(pictures);
  for (let j = 0; j < pictures; j++) {
    let d = 0;
    for (let k = 0; k < KERNEL_COUNT; k++) {
      const e = features[i * KERNEL_COUNT + k] - features[j * KERNEL_COUNT + k];
      d += e * e;
    }
    distance[j] = j === i ? Infinity : d;
  }
  if (count === 1 && !out) {
    let best = -1;
    for (let j = 0; j < pictures; j++) {
      if (distance[j] !== Infinity && (best < 0 || distance[j] < distance[best])) best = j;
    }
    return best;
  }
  const ranked = out ?? new Int32Array(NEIGHBOUR_COUNT);
  takeNearest(distance, ranked, 0);
  return ranked[0];
}

/**
 * The window beat: one hand-made kernel slid over one picture, a position at a time.
 *
 * Nothing here is learned. At each position the 25 kernel weights are multiplied by the 25
 * pixels under the window and added up, and the total goes into the map at that position.
 */
export class WindowSweep {
  readonly figure = makeWindowFigure();
  /** The totals so far, negatives cut to zero; cells not reached yet hold 0. */
  readonly map = new Float32Array(MAP_CELLS);
  #kind = 0;
  #kernel = handKernel(0);
  #done = 0;
  #lastSum = 0;

  get kind(): number {
    return this.#kind;
  }

  get kernel(): Float32Array {
    return this.#kernel;
  }

  /** Window positions visited so far. */
  get done(): number {
    return this.#done;
  }

  get finished(): boolean {
    return this.#done >= MAP_CELLS;
  }

  /** The window's current position: the last one visited, or the first one before any step. */
  get cell(): number {
    return Math.max(0, this.#done - 1);
  }

  /** The raw total at the current position, before negatives are cut. */
  get lastSum(): number {
    return this.#lastSum;
  }

  /** The largest total in the map so far. */
  get peak(): number {
    let peak = 0;
    for (let i = 0; i < this.#done; i++) if (this.map[i] > peak) peak = this.map[i];
    return peak;
  }

  /** Swaps the kernel for the hand-made one of another kind and starts the sweep over. */
  setKind(kind: number): void {
    this.#kind = ((kind % STROKE_KINDS) + STROKE_KINDS) % STROKE_KINDS;
    this.#kernel = handKernel(this.#kind);
    this.reset();
  }

  reset(): void {
    this.map.fill(0);
    this.#done = 0;
    this.#lastSum = windowSum(this.figure, 0, this.#kernel, 0, 0);
  }

  /** Moves the window to the next position, left to right and top to bottom, and records its total. */
  step(): void {
    if (this.finished) return;
    const cell = this.#done;
    const sum = windowSum(this.figure, 0, this.#kernel, cell % MAP_SIZE, Math.floor(cell / MAP_SIZE));
    this.#lastSum = sum;
    this.map[cell] = sum > 0 ? sum : 0;
    this.#done++;
  }

  constructor() {
    this.reset();
  }
}
