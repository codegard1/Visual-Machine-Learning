import { Rng } from '../../model/rng';
import { PACKED_WORDS, TABOO_HASHES, WORD_COUNT } from './wordData';

/** The alphabet of this chapter: 26 letters and one mark for "no letter", which starts and ends every word. */
export const LETTER_COUNT = 27;
/** The mark before the first letter and after the last one. */
export const EDGE = 0;
/** The longest memory any model of the chapter has. */
export const MAX_MEMORY = 5;

export const TRAIN_WORDS = 8000;
export const NEW_WORDS = 3000;

const SYMBOLS = '·abcdefghijklmnopqrstuvwxyz';

/** `·` for the mark, otherwise the letter. */
export function letterName(token: number): string {
  return SYMBOLS[token] ?? '?';
}

export function letterToken(letter: string): number {
  return Math.max(0, SYMBOLS.indexOf(letter));
}

export function toWord(tokens: readonly number[]): string {
  return tokens.map(letterName).join('');
}

/** Undoes the packing of `scripts/word-list-build.py`. */
export function unpackWords(packed: string = PACKED_WORDS): string[] {
  const words: string[] = [];
  let previous = '';
  for (const [, shared, rest] of packed.matchAll(/(\d)([a-z]*)/g)) {
    previous = previous.slice(0, Number(shared)) + rest;
    words.push(previous);
  }
  return words;
}

function fnv1a(word: string): number {
  let value = 0x811c9dc5;
  for (let i = 0; i < word.length; i++) value = Math.imul(value ^ word.charCodeAt(i), 0x01000193) >>> 0;
  return value;
}

const taboo = new Set(TABOO_HASHES);

/** Whether a word is, or has inside it, one of the words the book will not print. */
export function isTaboo(word: string): boolean {
  if (taboo.has(fnv1a(word))) return true;
  for (let from = 0; from < word.length; from++) {
    for (let to = from + 4; to <= word.length; to++) {
      if (taboo.has(fnv1a(word.slice(from, to)))) return true;
    }
  }
  return false;
}

/** Every letter of some words as a question: the five letters before it, and the letter itself. */
export interface LetterQuestions {
  readonly count: number;
  /** `count` × `MAX_MEMORY` tokens, oldest letter first. */
  readonly before: Int32Array;
  readonly next: Int32Array;
  /** Which word each question comes from. */
  readonly word: Int32Array;
}

export function questionsOf(words: readonly string[]): LetterQuestions {
  const memory = MAX_MEMORY;
  const count = words.reduce((sum, word) => sum + word.length + 1, 0);
  const before = new Int32Array(count * memory);
  const next = new Int32Array(count);
  const owner = new Int32Array(count);
  let at = 0;
  words.forEach((word, index) => {
    const tokens = [...word].map(letterToken);
    for (let i = 0; i <= tokens.length; i++) {
      for (let back = 1; back <= memory; back++) {
        before[at * memory + memory - back] = i - back >= 0 ? tokens[i - back] : EDGE;
      }
      next[at] = i < tokens.length ? tokens[i] : EDGE;
      owner[at] = index;
      at++;
    }
  });
  return { count, before, next, word: owner };
}

export type WordKind = 'copied' | 'real' | 'invented';

/** The chapter's words, dealt once into those a model learns from and those it never sees. */
export class WordBook {
  /** Words the models learn from. */
  readonly train: readonly string[];
  /** Words kept back to score them. */
  readonly fresh: readonly string[];
  readonly size: number;
  readonly trainQuestions: LetterQuestions;
  readonly freshQuestions: LetterQuestions;
  private readonly known: ReadonlySet<string>;
  private readonly shown: ReadonlySet<string>;

  constructor(seed: number) {
    const words = unpackWords();
    if (words.length !== WORD_COUNT) throw new Error('The word list of Chapter 06 is damaged');
    this.known = new Set(words);
    this.size = words.length;
    const rng = new Rng(seed);
    for (let i = words.length - 1; i > 0; i--) {
      const j = rng.int(i + 1);
      [words[i], words[j]] = [words[j], words[i]];
    }
    this.train = words.slice(0, TRAIN_WORDS);
    this.fresh = words.slice(TRAIN_WORDS, TRAIN_WORDS + NEW_WORDS);
    this.shown = new Set(this.train);
    this.trainQuestions = questionsOf(this.train);
    this.freshQuestions = questionsOf(this.fresh);
  }

  /** Copied from the training words, in the list but never shown, or in no list here. */
  kindOf(word: string): WordKind {
    if (this.shown.has(word)) return 'copied';
    return this.known.has(word) ? 'real' : 'invented';
  }

  has(word: string): boolean {
    return this.known.has(word);
  }
}
