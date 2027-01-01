import { Rng } from '../../model/rng';
import {
  BAARLE_PARCELS,
  baarleLatticeCoord,
  baarleParcelAt,
  baarleParcelProbes,
  isBelgianParcel,
  rasterizeBaarle,
  type BaarleRaster,
} from './baarleMap';

/** Nodes per side of the lattice the network is drawn and scored on. */
export const BORDER_LATTICE_RES = 72;
/** Training points drawn from each country, so both weigh the same whatever their area. */
export const SURVEY_POINTS_PER_COUNTRY = 3000;
/** Unless told otherwise a run stops after this many steps, so every network gets the same schooling. */
export const BORDER_STEP_BUDGET = 200;

const BATCH_SIZE = 64;
const BATCHES_PER_STEP = 24;
/** The step size shrinks in a straight line over a run, down to this share of where it began. */
const FINAL_RATE_SHARE = 0.05;
const ADAM_BETA1 = 0.9;
const ADAM_BETA2 = 0.999;
const ADAM_EPSILON = 1e-8;
/** Random starts of one seed are this far apart in the generator's seed space. */
const START_STRIDE = 7919;

/** Same-sized points from both countries, as `x, y` pairs with a 0/1 label (1 = Belgium). */
export interface SurveyPool {
  readonly xy: Float32Array;
  readonly belgian: Uint8Array;
}

const surveyCache = new Map<number, SurveyPool>();

/**
 * The points the network learns from: equally many from each country, as `x, y` pairs in map
 * units with a 0/1 label (1 = Belgium). The same seed always gives the same points.
 */
export function borderSurveyPoints(seed: number): SurveyPool {
  return surveyPool(seed);
}

/** How many of a seed's survey points fall in each parcel of `BAARLE_PARCELS`. */
export function surveyPointsPerParcel(seed: number): Uint16Array {
  const { xy } = surveyPool(seed);
  const counts = new Uint16Array(BAARLE_PARCELS.length);
  for (let i = 0; i < xy.length; i += 2) {
    const parcel = baarleParcelAt(xy[i], xy[i + 1]);
    if (parcel >= 0) counts[parcel]++;
  }
  return counts;
}

function surveyPool(seed: number): SurveyPool {
  const cached = surveyCache.get(seed);
  if (cached) return cached;
  const rng = new Rng(seed ^ 0x0baa71e);
  const total = SURVEY_POINTS_PER_COUNTRY * 2;
  const xy = new Float32Array(total * 2);
  const belgian = new Uint8Array(total);
  // Slots alternate Dutch, Belgian, Dutch, … and each is filled by the next point that lands
  // in its country, so the pool is balanced and already interleaved.
  let dutchFilled = 0;
  let belgianFilled = 0;
  while (dutchFilled < SURVEY_POINTS_PER_COUNTRY || belgianFilled < SURVEY_POINTS_PER_COUNTRY) {
    const x = rng.next() * 2 - 1;
    const y = rng.next() * 2 - 1;
    const isBelgian = isBelgianParcel(baarleParcelAt(x, y));
    let slot: number;
    if (isBelgian) {
      if (belgianFilled >= SURVEY_POINTS_PER_COUNTRY) continue;
      slot = belgianFilled++ * 2 + 1;
    } else {
      if (dutchFilled >= SURVEY_POINTS_PER_COUNTRY) continue;
      slot = dutchFilled++ * 2;
    }
    xy[slot * 2] = x;
    xy[slot * 2 + 1] = y;
    belgian[slot] = isBelgian ? 1 : 0;
  }
  const pool = { xy, belgian };
  surveyCache.set(seed, pool);
  return pool;
}

/**
 * One fully connected layer over many inputs at once: `output[n] = weights * input[n] + biases`
 * for each of `count` rows. This is the hot loop of every redraw.
 */
function applyLayer(
  input: Float32Array,
  fanIn: number,
  weights: Float32Array,
  biases: Float32Array,
  output: Float32Array,
  fanOut: number,
  count: number,
): void {
  for (let n = 0; n < count; n++) {
    const inBase = n * fanIn;
    const outBase = n * fanOut;
    for (let j = 0; j < fanOut; j++) {
      const row = j * fanIn;
      let sum = biases[j];
      for (let k = 0; k < fanIn; k++) sum += weights[row + k] * input[inBase + k];
      output[outBase + j] = sum;
    }
  }
}

/** One hidden neuron singled out to be looked at by itself (see `BorderNetEngine.watchNeuron`). */
export interface BorderNetWatch {
  /** Hidden layer, 0 for the first. */
  readonly layer: number;
  /** Position of the neuron within its layer. */
  readonly index: number;
  /** The neuron's output at every lattice node: zero where it is switched off. */
  readonly field: Float32Array;
  /** Its largest output on the lattice. */
  readonly peak: number;
  /** Share of the lattice on which it is switched on. */
  readonly activeShare: number;
}

/** Everything the stage and the readouts show about the network at one training step. */
export interface BorderNetPayload {
  readonly step: number;
  /** Steps this run is allowed in all. */
  readonly stepBudget: number;
  /** Which random start this run began from: 0, 1, 2, … */
  readonly start: number;
  /** Neurons in each hidden layer, input side first. */
  readonly hiddenLayers: readonly number[];
  readonly neuronCount: number;
  /** Weights and biases together: what training has to find. */
  readonly weightCount: number;
  /** Mean training loss over the latest step. */
  readonly loss: number;
  /** Share of lattice nodes given the right country, the two countries weighted equally. */
  readonly accuracy: number;
  readonly resolution: number;
  /** Raw network output per lattice node, row 0 at y = -1; above zero means Belgium. */
  readonly logits: Float32Array;
  /** 1 per parcel of `BAARLE_PARCELS` the network has found (see `parcelsFound`). */
  readonly parcelFound: Uint8Array;
  /**
   * Parcels the network has told apart from their surroundings: most test points inside get the
   * parcel's country and most in a narrow band just outside it get the other one. Painting the
   * whole map one colour, or one generous blob, finds nothing.
   */
  readonly parcelsFound: number;
  readonly parcelCount: number;
  /** Per parcel, the share of test points inside it that the network gives the parcel's country. */
  readonly parcelInsideRight: Float32Array;
  /** Per parcel, the share of test points just outside it that the network gives the other country. */
  readonly parcelOutsideRight: Float32Array;
  /**
   * Fold lines: where each hidden neuron switches on. `x0, y0, x1, y1` per segment in map units;
   * only the first `foldSegmentCount` segments are current.
   */
  readonly foldSegments: Float32Array;
  /** Hidden layer (0 = first) of each fold segment. */
  readonly foldLayers: Uint8Array;
  /** Position within its layer of the neuron each fold segment belongs to. */
  readonly foldNeurons: Uint16Array;
  readonly foldSegmentCount: number;
  /** Per hidden neuron, layer after layer: the share of the lattice on which it is switched on. */
  readonly neuronActiveShare: Float32Array;
  /** Hidden neurons that output zero at every lattice node: they add no fold and pass no error back. */
  readonly deadNeuronCount: number;
  /** The neuron being looked at by itself, or `null` while the whole network is shown. */
  readonly watched: BorderNetWatch | null;
  /** The run has used its step budget. */
  readonly finished: boolean;
}

export interface BorderNetConfig {
  /** Picks the survey points, and with `start` the starting weights. */
  readonly seed?: number;
  /**
   * Which random start to train from: 0, 1, 2, … Each gives different starting weights and a
   * different order of training points; the survey points themselves stay the same.
   */
  readonly start?: number;
  readonly hiddenLayers?: readonly number[];
  readonly learningRate?: number;
  /** Steps in a run. The step size shrinks over this many steps, so a longer run is also a gentler one. */
  readonly stepBudget?: number;
}

/**
 * A small fully connected ReLU network learning which country each point of the Baarle map
 * belongs to. It follows `BaarleNet` in the ai_book notebook `4_deep_learning.ipynb` (ReLU
 * hidden layers of any width and number, trained with Adam on equally many points per country),
 * with a single output whose sign is the answer.
 */
export class BorderNetEngine {
  #seed: number;
  #start: number;
  #hiddenLayers: readonly number[];
  #learningRate: number;
  #stepBudget: number;
  #step = 0;
  #loss = Math.LN2;
  #rng: Rng;
  #adamSteps = 0;

  /** Layer sizes from input to output: `[2, …hiddenLayers, 1]`. */
  #sizes: number[] = [];
  /** Per layer, `out x in` weights in row-major order, then its biases, moments and gradients. */
  #weights: Float32Array[] = [];
  #biases: Float32Array[] = [];
  #weightGrads: Float32Array[] = [];
  #biasGrads: Float32Array[] = [];
  #weightM: Float32Array[] = [];
  #weightV: Float32Array[] = [];
  #biasM: Float32Array[] = [];
  #biasV: Float32Array[] = [];
  /** Per-sample scratch: activations per layer (index 0 is the input) and error terms. */
  #activations: Float32Array[] = [];
  #deltas: Float32Array[] = [];

  // Lattice scratch, sized on first snapshot and reused after that.
  #latticeA = new Float32Array(0);
  #latticeB = new Float32Array(0);
  #logits = new Float32Array(BORDER_LATTICE_RES * BORDER_LATTICE_RES);
  #parcelFound = new Uint8Array(BAARLE_PARCELS.length);
  #parcelInsideRight = new Float32Array(BAARLE_PARCELS.length);
  #parcelOutsideRight = new Float32Array(BAARLE_PARCELS.length);
  #foldSegments = new Float32Array(4096 * 4);
  #foldLayers = new Uint8Array(4096);
  #foldNeurons = new Uint16Array(4096);
  #foldSegmentCount = 0;
  #activeShare = new Float32Array(0);
  #deadNeuronCount = 0;
  #watch: { layer: number; index: number } | null = null;
  #watchField = new Float32Array(BORDER_LATTICE_RES * BORDER_LATTICE_RES);
  #watchPeak = 0;

  constructor(config: BorderNetConfig = {}) {
    this.#seed = config.seed ?? 1958;
    this.#start = config.start ?? 0;
    this.#hiddenLayers = [...(config.hiddenLayers ?? [8])];
    this.#learningRate = config.learningRate ?? 0.01;
    this.#stepBudget = config.stepBudget ?? BORDER_STEP_BUDGET;
    this.#rng = new Rng(this.#seed);
    this.reset();
  }

  get step(): number {
    return this.#step;
  }

  /** Seed of the survey points and, with `start`, of the starting weights. */
  get seed(): number {
    return this.#seed;
  }

  get start(): number {
    return this.#start;
  }

  /** The neuron being looked at by itself, or `null` while the whole network is shown. */
  get watched(): { readonly layer: number; readonly index: number } | null {
    return this.#watch;
  }

  get hiddenLayers(): readonly number[] {
    return this.#hiddenLayers;
  }

  get learningRate(): number {
    return this.#learningRate;
  }

  get neuronCount(): number {
    return this.#hiddenLayers.reduce((sum, width) => sum + width, 0);
  }

  get weightCount(): number {
    let count = 0;
    for (let layer = 0; layer < this.#weights.length; layer++) {
      count += this.#weights[layer].length + this.#biases[layer].length;
    }
    return count;
  }

  get stepBudget(): number {
    return this.#stepBudget;
  }

  get finished(): boolean {
    return this.#step >= this.#stepBudget;
  }

  /**
   * Singles out one hidden neuron: later snapshots carry its own output over the map. Layer and
   * position are counted from 0 and held inside the network's shape.
   */
  watchNeuron(layer: number, index: number): void {
    const lastLayer = this.#hiddenLayers.length - 1;
    const safeLayer = Math.max(0, Math.min(lastLayer, Math.trunc(layer) || 0));
    const lastIndex = this.#hiddenLayers[safeLayer] - 1;
    this.#watch = { layer: safeLayer, index: Math.max(0, Math.min(lastIndex, Math.trunc(index) || 0)) };
  }

  /** Back to showing the whole network. */
  watchOutput(): void {
    this.#watch = null;
  }

  /** Changes the network. A new shape, seed or start begins training over; the same is kept. */
  configure(next: BorderNetConfig): void {
    const layers = next.hiddenLayers;
    const shapeChanged =
      layers !== undefined &&
      (layers.length !== this.#hiddenLayers.length ||
        layers.some((width, i) => width !== this.#hiddenLayers[i]));
    const seedChanged = next.seed !== undefined && next.seed !== this.#seed;
    const startChanged = next.start !== undefined && next.start !== this.#start;
    if (next.start !== undefined && (!Number.isInteger(next.start) || next.start < 0)) {
      throw new Error(`start must be a whole number from 0 up, got ${next.start}`);
    }
    if (layers !== undefined) {
      if (layers.length === 0 || layers.some((width) => !Number.isInteger(width) || width < 1)) {
        throw new Error(`hiddenLayers must list one or more positive widths, got [${layers}]`);
      }
      this.#hiddenLayers = [...layers];
    }
    if (next.seed !== undefined) this.#seed = next.seed;
    if (next.start !== undefined) this.#start = next.start;
    if (next.learningRate !== undefined) this.#learningRate = next.learningRate;
    const budgetChanged = next.stepBudget !== undefined && next.stepBudget !== this.#stepBudget;
    if (next.stepBudget !== undefined) {
      if (!Number.isInteger(next.stepBudget) || next.stepBudget < 1) {
        throw new Error(`stepBudget must be a whole number of steps, got ${next.stepBudget}`);
      }
      this.#stepBudget = next.stepBudget;
    }
    if (shapeChanged || seedChanged || startChanged || budgetChanged) this.reset();
  }

  /** Back to step 0 with the starting weights this seed, start and shape always give. */
  reset(): void {
    this.#rng = new Rng(this.#seed + this.#start * START_STRIDE);
    if (this.#watch) this.watchNeuron(this.#watch.layer, this.#watch.index);
    this.#step = 0;
    this.#adamSteps = 0;
    this.#loss = Math.LN2;
    this.#sizes = [2, ...this.#hiddenLayers, 1];
    const layerCount = this.#sizes.length - 1;
    this.#weights = [];
    this.#biases = [];
    this.#weightGrads = [];
    this.#biasGrads = [];
    this.#weightM = [];
    this.#weightV = [];
    this.#biasM = [];
    this.#biasV = [];
    this.#activations = this.#sizes.map((size) => new Float32Array(size));
    this.#deltas = this.#sizes.map((size) => new Float32Array(size));
    for (let layer = 0; layer < layerCount; layer++) {
      const fanIn = this.#sizes[layer];
      const fanOut = this.#sizes[layer + 1];
      const weights = new Float32Array(fanOut * fanIn);
      const biases = new Float32Array(fanOut);
      // He initialisation keeps the signal alive through a stack of ReLU layers.
      const scale = Math.sqrt(2 / fanIn);
      for (let i = 0; i < weights.length; i++) weights[i] = this.#rng.gaussian() * scale;
      if (layer === 0) {
        // Spread the first layer's fold lines over the map instead of through its centre.
        for (let j = 0; j < fanOut; j++) biases[j] = (this.#rng.next() * 2 - 1) * 0.9;
      }
      this.#weights.push(weights);
      this.#biases.push(biases);
      this.#weightGrads.push(new Float32Array(weights.length));
      this.#biasGrads.push(new Float32Array(fanOut));
      this.#weightM.push(new Float32Array(weights.length));
      this.#weightV.push(new Float32Array(weights.length));
      this.#biasM.push(new Float32Array(fanOut));
      this.#biasV.push(new Float32Array(fanOut));
    }
  }

  /** The network's raw output for one point of the map; above zero means Belgium. */
  predict(x: number, y: number): number {
    return this.forward(x, y);
  }

  /** One step: a fixed number of mini-batches of survey points, each followed by an update. */
  trainStep(): void {
    const pool = surveyPool(this.#seed);
    const poolSize = pool.belgian.length;
    const rate =
      this.#learningRate * Math.max(FINAL_RATE_SHARE, 1 - this.#step / this.#stepBudget);
    let lossSum = 0;
    for (let batch = 0; batch < BATCHES_PER_STEP; batch++) {
      for (const grads of this.#weightGrads) grads.fill(0);
      for (const grads of this.#biasGrads) grads.fill(0);
      for (let n = 0; n < BATCH_SIZE; n++) {
        const sample = this.#rng.int(poolSize);
        const target = pool.belgian[sample];
        const logit = this.forward(pool.xy[sample * 2], pool.xy[sample * 2 + 1]);
        // Cross-entropy on the logit, written so that neither exponential can overflow.
        lossSum += Math.max(logit, 0) - logit * target + Math.log1p(Math.exp(-Math.abs(logit)));
        this.backward(1 / (1 + Math.exp(-logit)) - target);
      }
      this.applyAdam(1 / BATCH_SIZE, rate);
    }
    this.#loss = lossSum / (BATCHES_PER_STEP * BATCH_SIZE);
    this.#step++;
  }

  snapshot(): BorderNetPayload {
    const raster = rasterizeBaarle(BORDER_LATTICE_RES);
    this.evaluateLattice();
    const { accuracy, parcelsFound } = this.score(raster);
    const watch = this.#watch;
    return {
      step: this.#step,
      stepBudget: this.#stepBudget,
      start: this.#start,
      hiddenLayers: this.#hiddenLayers,
      neuronCount: this.neuronCount,
      weightCount: this.weightCount,
      loss: this.#loss,
      accuracy,
      resolution: BORDER_LATTICE_RES,
      logits: this.#logits,
      parcelFound: this.#parcelFound,
      parcelsFound,
      parcelCount: BAARLE_PARCELS.length,
      parcelInsideRight: this.#parcelInsideRight,
      parcelOutsideRight: this.#parcelOutsideRight,
      foldSegments: this.#foldSegments,
      foldLayers: this.#foldLayers,
      foldNeurons: this.#foldNeurons,
      foldSegmentCount: this.#foldSegmentCount,
      neuronActiveShare: this.#activeShare,
      deadNeuronCount: this.#deadNeuronCount,
      watched: watch
        ? {
            layer: watch.layer,
            index: watch.index,
            field: this.#watchField,
            peak: this.#watchPeak,
            activeShare: this.#activeShare[this.neuronOffset(watch.layer) + watch.index],
          }
        : null,
      finished: this.finished,
    };
  }

  private forward(x: number, y: number): number {
    const activations = this.#activations;
    activations[0][0] = x;
    activations[0][1] = y;
    const last = this.#weights.length - 1;
    for (let layer = 0; layer <= last; layer++) {
      const input = activations[layer];
      const output = activations[layer + 1];
      const weights = this.#weights[layer];
      const biases = this.#biases[layer];
      const fanIn = input.length;
      for (let j = 0, w = 0; j < output.length; j++) {
        let sum = biases[j];
        for (let k = 0; k < fanIn; k++, w++) sum += weights[w] * input[k];
        output[j] = layer < last && sum < 0 ? 0 : sum;
      }
    }
    return activations[last + 1][0];
  }

  /** Adds this sample's gradient to the running sums; `forward` must have just run on it. */
  private backward(outputError: number): void {
    const last = this.#weights.length - 1;
    this.#deltas[last + 1][0] = outputError;
    for (let layer = last; layer >= 0; layer--) {
      const input = this.#activations[layer];
      const delta = this.#deltas[layer + 1];
      const below = this.#deltas[layer];
      const weights = this.#weights[layer];
      const weightGrads = this.#weightGrads[layer];
      const biasGrads = this.#biasGrads[layer];
      const fanIn = input.length;
      if (layer > 0) below.fill(0);
      for (let j = 0, w = 0; j < delta.length; j++) {
        const d = delta[j];
        if (d === 0) {
          w += fanIn;
          continue;
        }
        biasGrads[j] += d;
        for (let k = 0; k < fanIn; k++, w++) {
          weightGrads[w] += d * input[k];
          if (layer > 0) below[k] += d * weights[w];
        }
      }
      // A ReLU that stayed at zero passes no error back.
      if (layer > 0) {
        for (let k = 0; k < fanIn; k++) if (input[k] <= 0) below[k] = 0;
      }
    }
  }

  private applyAdam(gradScale: number, learningRate: number): void {
    this.#adamSteps++;
    const correction1 = 1 - Math.pow(ADAM_BETA1, this.#adamSteps);
    const correction2 = 1 - Math.pow(ADAM_BETA2, this.#adamSteps);
    const rate = (learningRate * Math.sqrt(correction2)) / correction1;
    const update = (values: Float32Array, grads: Float32Array, m: Float32Array, v: Float32Array) => {
      for (let i = 0; i < values.length; i++) {
        const g = grads[i] * gradScale;
        m[i] = ADAM_BETA1 * m[i] + (1 - ADAM_BETA1) * g;
        v[i] = ADAM_BETA2 * v[i] + (1 - ADAM_BETA2) * g * g;
        values[i] -= (rate * m[i]) / (Math.sqrt(v[i]) + ADAM_EPSILON);
      }
    };
    for (let layer = 0; layer < this.#weights.length; layer++) {
      update(this.#weights[layer], this.#weightGrads[layer], this.#weightM[layer], this.#weightV[layer]);
      update(this.#biases[layer], this.#biasGrads[layer], this.#biasM[layer], this.#biasV[layer]);
    }
  }

  /**
   * Runs every lattice node through the network a layer at a time, filling `#logits` and
   * collecting each hidden neuron's fold line (where its input crosses zero) on the way.
   */
  private evaluateLattice(): void {
    const res = BORDER_LATTICE_RES;
    const nodeCount = res * res;
    const maxWidth = Math.max(...this.#hiddenLayers);
    if (this.#latticeA.length < nodeCount * maxWidth) {
      this.#latticeA = new Float32Array(nodeCount * maxWidth);
      this.#latticeB = new Float32Array(nodeCount * maxWidth);
    }
    this.#foldSegmentCount = 0;
    this.#deadNeuronCount = 0;
    if (this.#activeShare.length !== this.neuronCount) {
      this.#activeShare = new Float32Array(this.neuronCount);
    }
    // While counting, `#activeShare` holds how many nodes each neuron is on at.
    const onCounts = this.#activeShare.fill(0);

    // First hidden layer: its folds are exact straight lines, so they are clipped analytically.
    let current = this.#latticeA;
    let spare = this.#latticeB;
    let width = this.#sizes[1];
    {
      const weights = this.#weights[0];
      const biases = this.#biases[0];
      for (let row = 0, node = 0; row < res; row++) {
        const y = baarleLatticeCoord(row, res);
        for (let col = 0; col < res; col++, node++) {
          const x = baarleLatticeCoord(col, res);
          const base = node * width;
          for (let j = 0; j < width; j++) {
            const sum = weights[j * 2] * x + weights[j * 2 + 1] * y + biases[j];
            if (sum > 0) {
              current[base + j] = sum;
              onCounts[j]++;
            } else {
              current[base + j] = 0;
            }
          }
        }
      }
      for (let j = 0; j < width; j++) {
        this.pushClippedLine(weights[j * 2], weights[j * 2 + 1], biases[j], j);
      }
      this.keepWatchedField(0, current, width);
    }

    const last = this.#weights.length - 1;
    let offset = width;
    for (let layer = 1; layer < last; layer++) {
      const nextWidth = this.#sizes[layer + 1];
      applyLayer(current, width, this.#weights[layer], this.#biases[layer], spare, nextWidth, nodeCount);
      // Deeper folds bend wherever an earlier fold crosses them: trace them on the lattice,
      // then apply the ReLU.
      this.traceFolds(spare, nextWidth, layer);
      for (let node = 0, i = 0; node < nodeCount; node++) {
        for (let j = 0; j < nextWidth; j++, i++) {
          if (spare[i] > 0) onCounts[offset + j]++;
          else spare[i] = 0;
        }
      }
      this.keepWatchedField(layer, spare, nextWidth);
      const swap = current;
      current = spare;
      spare = swap;
      width = nextWidth;
      offset += nextWidth;
    }
    applyLayer(current, width, this.#weights[last], this.#biases[last], this.#logits, 1, nodeCount);

    for (let i = 0; i < onCounts.length; i++) {
      if (onCounts[i] === 0) this.#deadNeuronCount++;
      onCounts[i] /= nodeCount;
    }
  }

  /** Where a hidden layer's neurons begin in the per-neuron lists. */
  private neuronOffset(layer: number): number {
    let offset = 0;
    for (let i = 0; i < layer; i++) offset += this.#hiddenLayers[i];
    return offset;
  }

  /** Copies the watched neuron's column out of its layer's outputs, if it is in this layer. */
  private keepWatchedField(layer: number, outputs: Float32Array, width: number): void {
    const watch = this.#watch;
    if (!watch || watch.layer !== layer) return;
    const field = this.#watchField;
    let peak = 0;
    for (let node = 0; node < field.length; node++) {
      const value = outputs[node * width + watch.index];
      field[node] = value;
      if (value > peak) peak = value;
    }
    this.#watchPeak = peak;
  }

  /** The part of the line `a*x + b*y + c = 0` inside the map square, as a first-layer fold. */
  private pushClippedLine(a: number, b: number, c: number, neuron: number): void {
    const points: number[] = [];
    if (Math.abs(b) > 1e-9) {
      for (const x of [-1, 1]) {
        const y = -(a * x + c) / b;
        if (y >= -1 && y <= 1) points.push(x, y);
      }
    }
    if (Math.abs(a) > 1e-9) {
      for (const y of [-1, 1]) {
        const x = -(b * y + c) / a;
        if (x > -1 && x < 1) points.push(x, y);
      }
    }
    if (points.length >= 4) this.pushFold(points[0], points[1], points[2], points[3], 0, neuron);
  }

  /** Marching squares over the lattice for every neuron of one layer's pre-activations. */
  private traceFolds(values: Float32Array, width: number, layer: number): void {
    const res = BORDER_LATTICE_RES;
    const cell = 2 / (res - 1);
    for (let row = 0; row < res - 1; row++) {
      const y0 = baarleLatticeCoord(row, res);
      for (let col = 0; col < res - 1; col++) {
        const x0 = baarleLatticeCoord(col, res);
        const sw = (row * res + col) * width;
        const se = sw + width;
        const nw = sw + res * width;
        const ne = nw + width;
        for (let j = 0; j < width; j++) {
          const a = values[sw + j];
          const b = values[se + j];
          const c = values[ne + j];
          const d = values[nw + j];
          const mask = (a > 0 ? 1 : 0) | (b > 0 ? 2 : 0) | (c > 0 ? 4 : 0) | (d > 0 ? 8 : 0);
          if (mask === 0 || mask === 15) continue;
          // Zero crossings on the four sides: south, east, north, west.
          const sx = x0 + (a / (a - b)) * cell;
          const ey = y0 + (b / (b - c)) * cell;
          const nx = x0 + (d / (d - c)) * cell;
          const wy = y0 + (a / (a - d)) * cell;
          const x1 = x0 + cell;
          const y1 = y0 + cell;
          switch (mask) {
            case 1:
            case 14:
              this.pushFold(sx, y0, x0, wy, layer, j);
              break;
            case 2:
            case 13:
              this.pushFold(sx, y0, x1, ey, layer, j);
              break;
            case 4:
            case 11:
              this.pushFold(x1, ey, nx, y1, layer, j);
              break;
            case 8:
            case 7:
              this.pushFold(nx, y1, x0, wy, layer, j);
              break;
            case 3:
            case 12:
              this.pushFold(x0, wy, x1, ey, layer, j);
              break;
            case 6:
            case 9:
              this.pushFold(sx, y0, nx, y1, layer, j);
              break;
            case 5:
              this.pushFold(sx, y0, x1, ey, layer, j);
              this.pushFold(nx, y1, x0, wy, layer, j);
              break;
            case 10:
              this.pushFold(sx, y0, x0, wy, layer, j);
              this.pushFold(x1, ey, nx, y1, layer, j);
              break;
          }
        }
      }
    }
  }

  private pushFold(
    x0: number,
    y0: number,
    x1: number,
    y1: number,
    layer: number,
    neuron: number,
  ): void {
    if (this.#foldSegmentCount >= this.#foldLayers.length) {
      const segments = new Float32Array(this.#foldSegments.length * 2);
      segments.set(this.#foldSegments);
      this.#foldSegments = segments;
      const layers = new Uint8Array(this.#foldLayers.length * 2);
      layers.set(this.#foldLayers);
      this.#foldLayers = layers;
      const neurons = new Uint16Array(this.#foldNeurons.length * 2);
      neurons.set(this.#foldNeurons);
      this.#foldNeurons = neurons;
    }
    const at = this.#foldSegmentCount * 4;
    this.#foldSegments[at] = x0;
    this.#foldSegments[at + 1] = y0;
    this.#foldSegments[at + 2] = x1;
    this.#foldSegments[at + 3] = y1;
    this.#foldLayers[this.#foldSegmentCount] = layer;
    this.#foldNeurons[this.#foldSegmentCount] = neuron;
    this.#foldSegmentCount++;
  }

  private score(raster: BaarleRaster): { accuracy: number; parcelsFound: number } {
    const logits = this.#logits;
    let belgianRight = 0;
    let dutchRight = 0;
    for (let node = 0; node < logits.length; node++) {
      if (raster.belgian[node] === 1) {
        if (logits[node] > 0) belgianRight++;
      } else if (logits[node] <= 0) {
        dutchRight++;
      }
    }
    const dutchNodes = logits.length - raster.belgianNodes;
    const accuracy = (belgianRight / raster.belgianNodes + dutchRight / dutchNodes) / 2;

    const probes = baarleParcelProbes();
    const found = this.#parcelFound;
    let parcelsFound = 0;
    for (let i = 0; i < found.length; i++) {
      const wantBelgian = BAARLE_PARCELS[i].country === 'BE';
      const { inside, outside } = probes[i];
      const insideBelgian = this.shareSayingBelgian(inside);
      const outsideBelgian = this.shareSayingBelgian(outside);
      const insideRight = wantBelgian ? insideBelgian : 1 - insideBelgian;
      const outsideRight = wantBelgian ? 1 - outsideBelgian : outsideBelgian;
      this.#parcelInsideRight[i] = insideRight;
      this.#parcelOutsideRight[i] = outsideRight;
      found[i] = insideRight > 0.5 && outsideRight > 0.5 ? 1 : 0;
      parcelsFound += found[i];
    }
    return { accuracy, parcelsFound };
  }

  private shareSayingBelgian(points: Float32Array): number {
    let belgian = 0;
    for (let i = 0; i < points.length; i += 2) {
      if (this.forward(points[i], points[i + 1]) > 0) belgian++;
    }
    return belgian / (points.length / 2);
  }
}
