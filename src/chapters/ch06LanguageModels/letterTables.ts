import { LETTER_COUNT, MAX_MEMORY, type LetterQuestions } from './words';

/**
 * Every drawer starts with a tenth of a tally for each letter. Without it one letter the drawer
 * has never seen would get a share of exactly zero, and an infinite surprise when it comes.
 */
export const STARTING_TALLY = 0.1;

const LETTERS = LETTER_COUNT;
const START = STARTING_TALLY;

/**
 * One drawer of 27 tallies for every run of `memory` letters, made when a run is first met.
 * Counting is the whole of its training.
 */
export class LetterTable {
  readonly memory: number;
  /** Tallies by letter, then their sum. */
  private readonly drawers = new Map<number, Float32Array>();

  constructor(memory: number) {
    this.memory = memory;
  }

  /** Drawers there could be: 27 to the power of the memory. */
  get possible(): number {
    return LETTERS ** this.memory;
  }

  get filled(): number {
    return this.drawers.size;
  }

  clear(): void {
    this.drawers.clear();
  }

  /** The drawer's number: its letters read as digits in base 27. */
  key(before: ArrayLike<number>, base: number): number {
    let key = 0;
    for (let i = MAX_MEMORY - this.memory; i < MAX_MEMORY; i++) key = key * LETTERS + before[base + i];
    return key;
  }

  add(before: ArrayLike<number>, base: number, next: number): void {
    const key = this.key(before, base);
    let drawer = this.drawers.get(key);
    if (!drawer) {
      drawer = new Float32Array(LETTERS + 1);
      this.drawers.set(key, drawer);
    }
    drawer[next]++;
    drawer[LETTERS]++;
  }

  tally(before: ArrayLike<number>, base = 0): Float32Array | undefined {
    return this.drawers.get(this.key(before, base));
  }

  /** The share the table gives each letter. An empty drawer gives all 27 the same. */
  predict(before: ArrayLike<number>, base: number, out: Float32Array): void {
    const drawer = this.tally(before, base);
    const total = (drawer ? drawer[LETTERS] : 0) + START * LETTERS;
    for (let letter = 0; letter < LETTERS; letter++) out[letter] = ((drawer ? drawer[letter] : 0) + START) / total;
  }

  /**
   * The shares a word is written from: the tallies alone. Writing starts at the edge mark and
   * only ever adds letters that were tallied, so it never comes to an empty drawer.
   */
  writingShares(before: ArrayLike<number>, base: number, out: Float32Array): void {
    const drawer = this.tally(before, base);
    for (let letter = 0; letter < LETTERS; letter++) out[letter] = drawer ? drawer[letter] / drawer[LETTERS] : 1 / LETTERS;
  }

  /** Mean surprise over some questions, and how many of them asked for an empty drawer. */
  score(questions: LetterQuestions): { readonly surprise: number; readonly empty: number } {
    const { count, before, next } = questions;
    let sum = 0;
    let empty = 0;
    for (let i = 0; i < count; i++) {
      const drawer = this.drawers.get(this.key(before, i * MAX_MEMORY));
      if (!drawer) empty++;
      sum -= Math.log(((drawer ? drawer[next[i]] : 0) + START) / ((drawer ? drawer[LETTERS] : 0) + START * LETTERS));
    }
    return { surprise: sum / count, empty };
  }
}
