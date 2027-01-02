import { CharModel, type ForwardCache } from '../../model/charModel';
import { Rng } from '../../model/rng';
import { LETTER_COUNT, MAX_MEMORY, type LetterQuestions } from './words';

/** Numbers each letter is described by. */
export const LETTER_NUMBERS = 8;
export const HIDDEN_UNITS = 64;
export const BATCH = 64;
/** Corrections made by one press of STEP. */
export const UPDATES_PER_STEP = 10;
export const NETWORK_STEPS = 400;
export const NETWORK_WEIGHTS =
  LETTER_COUNT * LETTER_NUMBERS +
  (MAX_MEMORY * LETTER_NUMBERS + 1) * HIDDEN_UNITS +
  (HIDDEN_UNITS + 1) * LETTER_COUNT;

const LEARNING_RATE = 0.01;
/** The last part of the run takes smaller steps, to settle. */
const SETTLE_AFTER = 0.7;
const SETTLE_FACTOR = 0.2;
const BETA_1 = 0.9;
const BETA_2 = 0.999;
const SCORE_BATCH = 512;

/**
 * The network of Bengio and colleagues (2003), on letters instead of words: each of the five
 * letters before is looked up as eight learned numbers, the forty numbers feed 64 tanh units,
 * and those give every letter a share. Trained with Adam.
 */
export class LetterNetwork {
  readonly data: LetterQuestions;
  step = 0;
  private model: CharModel;
  private rng: Rng;
  private updates = 0;
  private firstMoment: Record<string, Float32Array> = {};
  private secondMoment: Record<string, Float32Array> = {};
  private readonly contexts = new Int32Array(BATCH * MAX_MEMORY);
  private readonly targets = new Int32Array(BATCH);

  constructor(data: LetterQuestions, seed: number) {
    this.data = data;
    this.rng = new Rng(seed);
    this.model = this.build();
  }

  private build(): CharModel {
    return new CharModel(
      { vocabSize: LETTER_COUNT, contextSize: MAX_MEMORY, embedDim: LETTER_NUMBERS, hiddenSize: HIDDEN_UNITS },
      this.rng,
    );
  }

  reset(seed: number): void {
    this.rng = new Rng(seed);
    this.model = this.build();
    this.firstMoment = {};
    this.secondMoment = {};
    this.updates = 0;
    this.step = 0;
  }

  get finished(): boolean {
    return this.step >= NETWORK_STEPS;
  }

  /** 27 × 8: the numbers each letter is described by. */
  get letters(): Float32Array {
    return this.model.C;
  }

  trainStep(): void {
    if (this.finished) return;
    for (let i = 0; i < UPDATES_PER_STEP; i++) this.update();
    this.step++;
  }

  private update(): void {
    const memory = MAX_MEMORY;
    const { contexts, targets, data } = this;
    for (let b = 0; b < BATCH; b++) {
      const pick = this.rng.int(data.count);
      for (let i = 0; i < memory; i++) contexts[b * memory + i] = data.before[pick * memory + i];
      targets[b] = data.next[pick];
    }
    const cache = this.model.forward(contexts, BATCH);
    const gradients = this.model.gradients(cache, contexts, targets).byName;
    const t = ++this.updates;
    const settling = t > NETWORK_STEPS * UPDATES_PER_STEP * SETTLE_AFTER;
    const rate =
      (LEARNING_RATE * (settling ? SETTLE_FACTOR : 1) * Math.sqrt(1 - BETA_2 ** t)) / (1 - BETA_1 ** t);
    for (const [name, weights] of Object.entries(this.model.getNamedParameters())) {
      const gradient = gradients[name];
      const m = (this.firstMoment[name] ??= new Float32Array(weights.length));
      const v = (this.secondMoment[name] ??= new Float32Array(weights.length));
      for (let i = 0; i < weights.length; i++) {
        const g = gradient[i];
        m[i] = 0.9 * m[i] + 0.1 * g;
        v[i] = 0.999 * v[i] + 0.001 * g * g;
        weights[i] -= (rate * m[i]) / (Math.sqrt(v[i]) + 1e-8);
      }
    }
  }

  /** One question, with everything the stage draws: the forty numbers, the 64 units, the 27 shares. */
  forward(before: Int32Array): ForwardCache {
    return this.model.forward(before, 1);
  }

  /** Mean surprise over the first `limit` questions. */
  score(questions: LetterQuestions, limit = questions.count): number {
    const count = Math.min(limit, questions.count);
    let sum = 0;
    for (let from = 0; from < count; from += SCORE_BATCH) {
      const size = Math.min(SCORE_BATCH, count - from);
      const probs = this.model.forward(
        questions.before.subarray(from * MAX_MEMORY, (from + size) * MAX_MEMORY),
        size,
      ).probs;
      for (let i = 0; i < size; i++) sum -= Math.log(probs[i * LETTER_COUNT + questions.next[from + i]]);
    }
    return sum / count;
  }

  /** How unlike two letters' numbers are: the straight-line distance between them. */
  distance(a: number, b: number): number {
    let sum = 0;
    for (let i = 0; i < LETTER_NUMBERS; i++) {
      sum += (this.letters[a * LETTER_NUMBERS + i] - this.letters[b * LETTER_NUMBERS + i]) ** 2;
    }
    return Math.sqrt(sum);
  }

  /** The letter whose numbers are closest, leaving out the edge mark. */
  nearest(letter: number): number {
    let best = letter === 1 ? 2 : 1;
    for (let other = 1; other < LETTER_COUNT; other++) {
      if (other !== letter && this.distance(letter, other) < this.distance(letter, best)) best = other;
    }
    return best;
  }
}
