import type { Rng } from '../../model/rng';
import { EDGE, isTaboo, LETTER_COUNT, MAX_MEMORY, toWord, type WordBook, type WordKind } from './words';

/** Words longer than this are cut off; the training words stop at eight letters. */
export const LONGEST_WRITTEN = 14;

/** Gives every letter a share, from the letters before it. */
export type Predictor = (before: Int32Array, out: Float32Array) => void;

export interface WrittenWord {
  readonly word: string;
  readonly kind: WordKind;
  /** The shares each letter was drawn from, the last one being the draw that ended the word. */
  readonly shares: readonly Float32Array[];
}

function draw(shares: Float32Array, rng: Rng): number {
  let left = rng.next();
  for (let letter = 0; letter < LETTER_COUNT; letter++) {
    left -= shares[letter];
    if (left < 0) return letter;
  }
  return EDGE;
}

/**
 * Writes one word a letter at a time: draw a letter by its share, put it down, ask again, until
 * the edge mark is drawn. A word the book will not print is thrown away and another written.
 */
export function writeWord(predict: Predictor, rng: Rng, book: WordBook): WrittenWord {
  for (;;) {
    const before = new Int32Array(MAX_MEMORY).fill(EDGE);
    const letters: number[] = [];
    const shares: Float32Array[] = [];
    while (letters.length < LONGEST_WRITTEN) {
      const out = new Float32Array(LETTER_COUNT);
      predict(before, out);
      shares.push(out);
      const letter = draw(out, rng);
      // An empty word is not a word: draw again from the same shares.
      if (letter === EDGE && letters.length === 0) {
        shares.pop();
        continue;
      }
      if (letter === EDGE) break;
      letters.push(letter);
      before.copyWithin(0, 1);
      before[MAX_MEMORY - 1] = letter;
    }
    const word = toWord(letters);
    if (isTaboo(word) && !book.has(word)) continue;
    return { word, kind: book.kindOf(word), shares };
  }
}
