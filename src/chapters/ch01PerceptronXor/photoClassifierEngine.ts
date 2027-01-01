import type { PhotoSet } from '../../datasets/photoSet';
import { PHOTO_GREY_LEVELS } from '../../datasets/photoSet';
import { Rng } from '../../model/rng';

/**
 * Chapter 01, last beat: a neuron trained on real photographs.
 *
 * Each photo is a point in a space with one axis per pixel. The PERCEPTRON model is
 * Rosenblatt's rule unchanged: one weight per pixel and a bias, nudged towards or away from
 * each photo it gets wrong. No setting of those weights can sort a set that is not linearly
 * separable, so its error never settles. The HIDDEN model puts one layer of ReLU neurons in
 * front of it, which is enough to fit every training photo, and the photos held back from
 * training show how little of that carries over to pictures it has not seen.
 */

export type PhotoModel = 'perceptron' | 'hidden';

/** Steps in a run. A run of the hidden model ends early once every training photo is right. */
export const PHOTO_STEP_BUDGET = 240;
/** Photos the perceptron is shown per step; 40 steps are one pass over 1,000 photos. */
export const PERCEPTRON_PHOTOS_PER_STEP = 25;
export const PHOTO_HIDDEN_UNITS = 32;
const HIDDEN_BATCH_SIZE = 50;
/** Batches per step of the hidden model: half a pass over 1,000 photos. */
const HIDDEN_BATCHES_PER_STEP = 10;
const HIDDEN_LEARNING_RATE = 0.01;
const ADAM_BETA1 = 0.9;
const ADAM_BETA2 = 0.999;
const ADAM_EPSILON = 1e-8;

export interface PhotoClassifierConfig {
  readonly seed?: number;
  readonly model?: PhotoModel;
}

export interface PhotoClassifierPayload {
  readonly model: PhotoModel;
  readonly step: number;
  readonly stepBudget: number;
  readonly finished: boolean;
  readonly trainCount: number;
  readonly heldOutCount: number;
  /** Training photos on the wrong side right now. */
  readonly wrongCount: number;
  /** The fewest training photos wrong at any step of this run. */
  readonly bestWrongCount: number;
  /** Training photos wrong before any step of this run. */
  readonly startWrongCount: number;
  /** Training photos the last step moved to the right side: 0 before the first step. */
  readonly fixedLastStep: number;
  /** Training photos the last step moved to the wrong side: 0 before the first step. */
  readonly brokenLastStep: number;
  /** Held-out photos on the right side right now. */
  readonly heldOutRight: number;
  /** The model's output for each training photo; above zero means class 1. Reused between snapshots. */
  readonly scores: Float32Array;
  /** 1 for each training photo on the wrong side. Reused between snapshots. */
  readonly wrong: Uint8Array;
  /**
   * One weight per pixel: the perceptron's own weights, or the first-layer weights of the
   * hidden neuron the output leans on most. Reused between snapshots.
   */
  readonly weights: Float32Array;
  /** Share of training photos wrong after each step so far: `history[0]` is the untrained model. */
  readonly history: Float32Array;
  /** Photos shown to the model so far, repeats included. */
  readonly presentations: number;
  /** Times the perceptron changed its weights, or batches the hidden model has trained on. */
  readonly updates: number;
}

export class PhotoClassifierEngine {
  readonly #set: PhotoSet;
  readonly #pixelsPerPhoto: number;
  /** Every photo as pixel brightness measured from mid-grey: -0.5 (black) to 0.5 (white). */
  readonly #features: Float32Array;
  #seed: number;
  #model: PhotoModel;
  #rng: Rng;
  #order: Uint32Array;
  #step = 0;
  #presentations = 0;
  #updates = 0;
  #bestWrong: number;

  // Perceptron.
  readonly #weights: Float32Array;
  #bias = 0;

  // Hidden model: `#hidden[j * pixels + k]` is the weight from pixel k to hidden neuron j.
  readonly #hidden: Float32Array;
  readonly #hiddenBias: Float32Array;
  readonly #out: Float32Array;
  #outBias = 0;
  readonly #adamM: Float32Array;
  readonly #adamV: Float32Array;
  readonly #grad: Float32Array;
  readonly #activation: Float32Array;
  #adamSteps = 0;

  readonly #scores: Float32Array;
  readonly #wrong: Uint8Array;
  readonly #shownWeights: Float32Array;
  readonly #history: Float32Array;
  #wrongCount = 0;
  #heldOutRight = 0;
  #startWrong = 0;
  #fixedLastStep = 0;
  #brokenLastStep = 0;

  constructor(set: PhotoSet, config: PhotoClassifierConfig = {}) {
    this.#set = set;
    const pixels = set.width * set.height;
    this.#pixelsPerPhoto = pixels;
    this.#features = new Float32Array(set.pixels.length);
    for (let i = 0; i < set.pixels.length; i++) {
      this.#features[i] = set.pixels[i] / (PHOTO_GREY_LEVELS - 1) - 0.5;
    }
    this.#seed = config.seed ?? 1958;
    this.#model = config.model ?? 'perceptron';
    this.#rng = new Rng(this.#seed);
    this.#order = new Uint32Array(set.trainCount);
    this.#weights = new Float32Array(pixels);
    const hiddenParams = PHOTO_HIDDEN_UNITS * pixels + PHOTO_HIDDEN_UNITS + PHOTO_HIDDEN_UNITS + 1;
    this.#hidden = new Float32Array(PHOTO_HIDDEN_UNITS * pixels);
    this.#hiddenBias = new Float32Array(PHOTO_HIDDEN_UNITS);
    this.#out = new Float32Array(PHOTO_HIDDEN_UNITS);
    this.#adamM = new Float32Array(hiddenParams);
    this.#adamV = new Float32Array(hiddenParams);
    this.#grad = new Float32Array(hiddenParams);
    this.#activation = new Float32Array(PHOTO_HIDDEN_UNITS);
    this.#scores = new Float32Array(set.trainCount);
    this.#wrong = new Uint8Array(set.trainCount);
    this.#shownWeights = new Float32Array(pixels);
    this.#history = new Float32Array(PHOTO_STEP_BUDGET + 1);
    this.#bestWrong = set.trainCount;
    this.reset();
  }

  get model(): PhotoModel {
    return this.#model;
  }

  get seed(): number {
    return this.#seed;
  }

  get step(): number {
    return this.#step;
  }

  get stepBudget(): number {
    return PHOTO_STEP_BUDGET;
  }

  /** Weights and biases the model in use has. */
  get weightCount(): number {
    const pixels = this.#pixelsPerPhoto;
    return this.#model === 'perceptron'
      ? pixels + 1
      : PHOTO_HIDDEN_UNITS * pixels + PHOTO_HIDDEN_UNITS + PHOTO_HIDDEN_UNITS + 1;
  }

  /** A run ends at its step budget, or as soon as every training photo is on the right side. */
  get finished(): boolean {
    return this.#step >= PHOTO_STEP_BUDGET || (this.#step > 0 && this.#wrongCount === 0);
  }

  /** Changing the model or the seed starts over; repeating the current settings does nothing. */
  configure(next: PhotoClassifierConfig): void {
    const model = next.model ?? this.#model;
    const seed = next.seed ?? this.#seed;
    if (model === this.#model && seed === this.#seed) return;
    this.#model = model;
    this.#seed = seed;
    this.reset();
  }

  reset(): void {
    this.#rng = new Rng(this.#seed);
    const order = this.#order;
    for (let i = 0; i < order.length; i++) order[i] = i;
    for (let i = order.length - 1; i > 0; i--) {
      const j = this.#rng.int(i + 1);
      const swap = order[i];
      order[i] = order[j];
      order[j] = swap;
    }
    this.#weights.fill(0);
    this.#bias = 0;
    const pixels = this.#pixelsPerPhoto;
    const hiddenScale = Math.sqrt(2 / pixels);
    for (let i = 0; i < this.#hidden.length; i++) this.#hidden[i] = this.#rng.gaussian() * hiddenScale;
    this.#hiddenBias.fill(0);
    const outScale = Math.sqrt(1 / PHOTO_HIDDEN_UNITS);
    for (let j = 0; j < PHOTO_HIDDEN_UNITS; j++) this.#out[j] = this.#rng.gaussian() * outScale;
    this.#outBias = 0;
    this.#adamM.fill(0);
    this.#adamV.fill(0);
    this.#adamSteps = 0;
    this.#step = 0;
    this.#presentations = 0;
    this.#updates = 0;
    this.#bestWrong = this.#set.trainCount;
    this.evaluate();
    this.#bestWrong = this.#wrongCount;
    this.#startWrong = this.#wrongCount;
    this.#fixedLastStep = 0;
    this.#brokenLastStep = 0;
    this.#history.fill(0);
    this.#history[0] = this.#wrongCount / this.#set.trainCount;
  }

  trainStep(): void {
    if (this.finished) return;
    if (this.#model === 'perceptron') this.perceptronStep();
    else this.hiddenStep();
    this.#step++;
    this.evaluate();
    this.#bestWrong = Math.min(this.#bestWrong, this.#wrongCount);
    this.#history[this.#step] = this.#wrongCount / this.#set.trainCount;
  }

  /** The model's output for one photo of the set: above zero means class 1. */
  score(photo: number): number {
    const at = photo * this.#pixelsPerPhoto;
    return this.#model === 'perceptron' ? this.perceptronScore(at) : this.hiddenScore(at);
  }

  snapshot(): PhotoClassifierPayload {
    if (this.#model === 'perceptron') {
      this.#shownWeights.set(this.#weights);
    } else {
      let lead = 0;
      for (let j = 1; j < PHOTO_HIDDEN_UNITS; j++) {
        if (Math.abs(this.#out[j]) > Math.abs(this.#out[lead])) lead = j;
      }
      const pixels = this.#pixelsPerPhoto;
      const sign = this.#out[lead] < 0 ? -1 : 1;
      for (let k = 0; k < pixels; k++) this.#shownWeights[k] = sign * this.#hidden[lead * pixels + k];
    }
    return {
      model: this.#model,
      step: this.#step,
      stepBudget: PHOTO_STEP_BUDGET,
      finished: this.finished,
      trainCount: this.#set.trainCount,
      heldOutCount: this.#set.heldOut,
      wrongCount: this.#wrongCount,
      bestWrongCount: this.#bestWrong,
      startWrongCount: this.#startWrong,
      fixedLastStep: this.#fixedLastStep,
      brokenLastStep: this.#brokenLastStep,
      heldOutRight: this.#heldOutRight,
      scores: this.#scores,
      wrong: this.#wrong,
      weights: this.#shownWeights,
      history: this.#history,
      presentations: this.#presentations,
      updates: this.#updates,
    };
  }

  /**
   * Rosenblatt's rule: show one photo; if the neuron is wrong about it, add the photo to the
   * weights (it should have said class 1) or subtract it (it should have said class 0).
   */
  private perceptronStep(): void {
    const { labels, trainCount } = this.#set;
    const pixels = this.#pixelsPerPhoto;
    const features = this.#features;
    const weights = this.#weights;
    for (let n = 0; n < PERCEPTRON_PHOTOS_PER_STEP; n++) {
      const photo = this.#order[this.#presentations % trainCount];
      this.#presentations++;
      const at = photo * pixels;
      const saysOne = this.perceptronScore(at) > 0;
      if (saysOne === (labels[photo] === 1)) continue;
      const direction = labels[photo] === 1 ? 1 : -1;
      for (let k = 0; k < pixels; k++) weights[k] += direction * features[at + k];
      this.#bias += direction;
      this.#updates++;
    }
  }

  private perceptronScore(at: number): number {
    const features = this.#features;
    const weights = this.#weights;
    let sum = this.#bias;
    for (let k = 0; k < weights.length; k++) sum += weights[k] * features[at + k];
    return sum;
  }

  private hiddenScore(at: number): number {
    const pixels = this.#pixelsPerPhoto;
    const features = this.#features;
    const hidden = this.#hidden;
    let sum = this.#outBias;
    for (let j = 0; j < PHOTO_HIDDEN_UNITS; j++) {
      let a = this.#hiddenBias[j];
      const row = j * pixels;
      for (let k = 0; k < pixels; k++) a += hidden[row + k] * features[at + k];
      this.#activation[j] = a;
      if (a > 0) sum += this.#out[j] * a;
    }
    return sum;
  }

  /** Mini-batch gradient descent on the cross-entropy loss, with Adam step sizes. */
  private hiddenStep(): void {
    const { labels, trainCount } = this.#set;
    const pixels = this.#pixelsPerPhoto;
    const features = this.#features;
    const grad = this.#grad;
    const biasAt = PHOTO_HIDDEN_UNITS * pixels;
    const outAt = biasAt + PHOTO_HIDDEN_UNITS;
    const outBiasAt = outAt + PHOTO_HIDDEN_UNITS;
    for (let batch = 0; batch < HIDDEN_BATCHES_PER_STEP; batch++) {
      grad.fill(0);
      for (let n = 0; n < HIDDEN_BATCH_SIZE; n++) {
        const photo = this.#order[this.#presentations % trainCount];
        this.#presentations++;
        const at = photo * pixels;
        const z = this.hiddenScore(at);
        const error = (1 / (1 + Math.exp(-z)) - labels[photo]) / HIDDEN_BATCH_SIZE;
        grad[outBiasAt] += error;
        for (let j = 0; j < PHOTO_HIDDEN_UNITS; j++) {
          const a = this.#activation[j];
          if (a <= 0) continue;
          grad[outAt + j] += error * a;
          const back = error * this.#out[j];
          grad[biasAt + j] += back;
          const row = j * pixels;
          for (let k = 0; k < pixels; k++) grad[row + k] += back * features[at + k];
        }
      }
      this.applyAdam(biasAt, outAt, outBiasAt);
      this.#updates++;
    }
  }

  private applyAdam(biasAt: number, outAt: number, outBiasAt: number): void {
    this.#adamSteps++;
    const m = this.#adamM;
    const v = this.#adamV;
    const grad = this.#grad;
    const mScale = 1 / (1 - ADAM_BETA1 ** this.#adamSteps);
    const vScale = 1 / (1 - ADAM_BETA2 ** this.#adamSteps);
    const stepFor = (i: number): number => {
      m[i] = ADAM_BETA1 * m[i] + (1 - ADAM_BETA1) * grad[i];
      v[i] = ADAM_BETA2 * v[i] + (1 - ADAM_BETA2) * grad[i] * grad[i];
      return (HIDDEN_LEARNING_RATE * m[i] * mScale) / (Math.sqrt(v[i] * vScale) + ADAM_EPSILON);
    };
    for (let i = 0; i < biasAt; i++) this.#hidden[i] -= stepFor(i);
    for (let j = 0; j < PHOTO_HIDDEN_UNITS; j++) {
      this.#hiddenBias[j] -= stepFor(biasAt + j);
      this.#out[j] -= stepFor(outAt + j);
    }
    this.#outBias -= stepFor(outBiasAt);
  }

  /** Scores every photo: the training ones for the wall, the held-out ones for the honest count. */
  private evaluate(): void {
    const { labels, trainCount, count } = this.#set;
    let wrong = 0;
    let fixed = 0;
    let broken = 0;
    let heldOutRight = 0;
    for (let photo = 0; photo < count; photo++) {
      const score = this.score(photo);
      const isWrong = score > 0 !== (labels[photo] === 1);
      if (photo < trainCount) {
        const wasWrong = this.#wrong[photo] === 1;
        if (wasWrong && !isWrong) fixed++;
        else if (!wasWrong && isWrong) broken++;
        this.#scores[photo] = score;
        this.#wrong[photo] = isWrong ? 1 : 0;
        if (isWrong) wrong++;
      } else if (!isWrong) {
        heldOutRight++;
      }
    }
    this.#wrongCount = wrong;
    this.#fixedLastStep = fixed;
    this.#brokenLastStep = broken;
    this.#heldOutRight = heldOutRight;
  }
}
