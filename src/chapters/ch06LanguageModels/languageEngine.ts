import { Rng } from '../../model/rng';
import type { Chapter06BeatId } from '../types';
import { LetterNetwork, NETWORK_STEPS } from './letterNetwork';
import { LetterTable } from './letterTables';
import {
  EDGE,
  LETTER_COUNT,
  letterToken,
  MAX_MEMORY,
  WordBook,
  type LetterQuestions,
  type WordKind,
} from './words';
import { writeWord, type Predictor, type WrittenWord } from './wordWriter';

const LETTERS = LETTER_COUNT;
const MEMORY = MAX_MEMORY;

/** Letters read by one automatic step. A step pressed by hand reads one. */
export const LETTERS_PER_RUN_STEP = 300;
/** Scores are taken this often while reading, and again at the end. */
const READING_SCORES = 20;
/** The network is scored on this many questions while it trains, and on all of them at the end. */
export const SCORE_SAMPLE = 4000;
const NETWORK_SCORE_EVERY = 10;
/** Cells of the field on the stage: 27 × 27. */
export const FIELD_CELLS = LETTERS * LETTERS;
export const WORDS_TO_WRITE = 200;
/** The surprise of a guess that gives all 27 letters the same share. */
export const BLIND_SURPRISE = Math.log(LETTERS);

/** Random starts are this far apart, so that no two share a stream of numbers. */
const START_STRIDE = 7919;

export type Writer = 'count1' | 'count3' | 'count5' | 'network';
export const WRITERS: readonly Writer[] = ['count1', 'count3', 'count5', 'network'];
const WRITER_MEMORY: Readonly<Record<Writer, number>> = { count1: 1, count3: 3, count5: 5, network: MEMORY };

/** Two words that share the five letters before the one asked for, and differ in the sixth. */
export const WINDOW_WORDS = ['prisoner', 'poisoned'] as const;
const WINDOW_LETTERS = 'prisone';
/** Places on the board counted back from the letter asked for: 1 is the letter just before it. */
export const OUTSIDE_PLACE = MEMORY + 1;

export interface TableScore {
  readonly memory: number;
  readonly possible: number;
  readonly filled: number;
  /** Mean surprise on words it was counted from, and on new words. */
  readonly train: number;
  readonly fresh: number;
  /** Questions from new words that ask for an empty drawer, as a share. */
  readonly empty: number;
}

export interface Question {
  /** Where the letters come from. */
  readonly source: 'training' | 'new' | 'written' | 'window';
  /** Letters already on the board, oldest first, without the edge marks before the word. */
  readonly letters: readonly number[];
  /** What the model gives each letter. */
  readonly shares: Float32Array;
  readonly guess: number;
  /** The letter that did come, or that was drawn. */
  readonly next: number;
  /** Tallies in the drawer asked; `null` when a network answers. */
  readonly tallies: number | null;
}

export interface CurvePoint {
  readonly at: number;
  readonly train: number;
  readonly fresh: number;
}

export interface LanguageSnapshot {
  readonly beat: Chapter06BeatId;
  readonly question: Question;
  readonly memory: number;
  /** Letters read, and letters there are to read. */
  readonly read: number;
  readonly toRead: number;
  readonly readingDone: boolean;
  /** One per memory, 1 to 5. Empty until the first scores are taken. */
  readonly tables: readonly TableScore[];
  readonly networkStep: number;
  readonly networkDone: boolean;
  readonly networkTrain: number;
  readonly networkFresh: number;
  /** Whether the two numbers above cover every question or a sample of them. */
  readonly networkScoredFully: boolean;
  /** The five counting tables once they have read everything, to compare the network with. */
  readonly finished: readonly TableScore[];
  /** For a, e, i, o, u: the letter with the closest numbers. */
  readonly vowelNeighbours: readonly number[];
  readonly writer: Writer;
  readonly written: Readonly<Record<WordKind, number>>;
  readonly lastWord: WrittenWord | null;
  /** The place whose letter is being changed, counted back from the letter asked for. */
  readonly place: number;
  /** Letters tried in that place, and the most any share has moved. */
  readonly tried: number;
  readonly moved: number;
  readonly sweepDone: boolean;
}

const argmax = (values: Float32Array): number => {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
};

const isVowelLike = (letter: number): boolean => 'aeiouy'.includes(String.fromCharCode(96 + letter));
export const VOWELS: readonly number[] = [...'aeiou'].map(letterToken);

/** How many of the five vowels have another vowel, or y, as their closest letter. */
export function vowelsTogether(neighbours: readonly number[]): number {
  return neighbours.filter(isVowelLike).length;
}

/** Chapter 06's models: five counting tables and one small network, on the same words. */
export class LanguageEngine {
  readonly book: WordBook;
  private readonly seed: number;
  private beat: Chapter06BeatId = '01-pairs';

  // Counting.
  private readonly tables = Array.from({ length: MEMORY }, (_, i) => new LetterTable(i + 1));
  private readCount = 0;
  private scores: TableScore[] = [];
  private finishedScores: TableScore[] | null = null;
  private finishedTables: LetterTable[] | null = null;
  readonly readingCurves: CurvePoint[][] = Array.from({ length: MEMORY }, () => []);
  memory = 1;
  /** The new-word question on the board after reading ends. */
  private asked: number;

  // The network.
  private readonly network: LetterNetwork;
  readonly networkCurve: CurvePoint[] = [];
  private networkScoredFully = false;
  randomStart = 0;

  // Writing.
  private writerRng: Rng;
  writer: Writer = 'network';
  private written: Record<WordKind, number> = { copied: 0, real: 0, invented: 0 };
  private lastWord: WrittenWord | null = null;
  readonly shelf: Record<WordKind, string[]> = { copied: [], real: [], invented: [] };

  // The edge of the window.
  place = OUTSIDE_PLACE;
  private tried = 0;
  private moved = 0;
  private windowLetters = [...WINDOW_LETTERS].map(letterToken);
  private windowStart = new Float32Array(LETTERS);

  private question: Question;
  private readonly fieldSample: Int32Array;

  constructor(seed: number) {
    this.seed = seed;
    this.book = new WordBook(seed);
    this.network = new LetterNetwork(this.book.trainQuestions, seed);
    this.writerRng = new Rng(seed);
    const fresh = this.book.freshQuestions.count;
    this.fieldSample = Int32Array.from({ length: FIELD_CELLS }, (_, i) => Math.floor((i * fresh) / FIELD_CELLS));
    this.asked = this.firstAsked();
    this.question = this.askTable(this.tables[0], this.book.trainQuestions, 0, 'training');
    this.scoreNetwork(false);
  }

  // ---- Which beat is on ----

  open(beat: Chapter06BeatId): void {
    this.beat = beat;
    if (beat === '01-pairs') this.memory = 1;
    if (beat === '02-memory') this.memory = 2;
    if (beat === '01-pairs' || beat === '02-memory') {
      this.showCounting();
    } else if (beat === '03-learned') {
      this.askNetwork();
    } else if (beat === '04-write') {
      this.writer = 'network';
      this.clearWritten();
    } else {
      this.setPlace(OUTSIDE_PLACE);
    }
  }

  /** The step number the dock shows for the beat on screen. */
  get step(): number {
    switch (this.beat) {
      case '01-pairs':
      case '02-memory':
        return this.readCount;
      case '03-learned':
        return this.network.step;
      case '04-write':
        return this.needsTraining ? this.network.step : this.writtenCount;
      case '05-edge':
        return this.needsTraining ? this.network.step : this.tried;
    }
  }

  /** The last two beats use the trained network, and train it first if the reader has not. */
  get needsTraining(): boolean {
    return (
      !this.network.finished && (this.beat === '05-edge' || (this.beat === '04-write' && this.writer === 'network'))
    );
  }

  get finished(): boolean {
    switch (this.beat) {
      case '01-pairs':
      case '02-memory':
        return this.readingDone;
      case '03-learned':
        return this.network.finished;
      case '04-write':
        return !this.needsTraining && this.writtenCount >= WORDS_TO_WRITE;
      case '05-edge':
        return !this.needsTraining && this.sweepDone;
    }
  }

  /** `single` reads one letter, for a step pressed by hand; otherwise a run's worth. */
  advance(single: boolean): void {
    if (this.finished) return;
    if (this.beat === '01-pairs' || this.beat === '02-memory') this.read(single ? 1 : LETTERS_PER_RUN_STEP);
    else if (this.beat === '03-learned' || this.needsTraining) this.trainNetwork();
    else if (this.beat === '04-write') this.write();
    else this.tryLetter();
  }

  reset(): void {
    if (this.beat === '01-pairs' || this.beat === '02-memory') this.resetReading();
    else if (this.beat === '03-learned') this.resetNetwork();
    else if (this.beat === '04-write') this.clearWritten();
    else this.setPlace(this.place);
  }

  // ---- Counting ----

  get readingDone(): boolean {
    return this.readCount >= this.book.trainQuestions.count;
  }

  private resetReading(): void {
    for (const table of this.tables) table.clear();
    for (const curve of this.readingCurves) curve.length = 0;
    this.readCount = 0;
    this.scores = [];
    this.asked = this.firstAsked();
    this.showCounting();
  }

  /** The first question with a letter under every hand, so that no hand starts on an edge mark. */
  private firstAsked(): number {
    const { before, count } = this.book.freshQuestions;
    for (let i = 0; i < count; i++) if (before[i * MEMORY] !== EDGE) return i;
    return 0;
  }

  private read(letters: number): void {
    const questions = this.book.trainQuestions;
    const end = Math.min(questions.count, this.readCount + letters);
    const before = Math.floor((this.readCount * READING_SCORES) / questions.count);
    for (let i = this.readCount; i < end; i++) {
      // The guess on the board is made before its letter is counted.
      if (i === end - 1) this.question = this.askTable(this.tables[this.memory - 1], questions, i, 'training');
      for (const table of this.tables) table.add(questions.before, i * MEMORY, questions.next[i]);
    }
    this.readCount = end;
    const after = Math.floor((end * READING_SCORES) / questions.count);
    if (after > before) {
      this.scores = this.scoreTables(this.tables);
      this.scores.forEach((score, i) =>
        this.readingCurves[i].push({ at: end / questions.count, train: score.train, fresh: score.fresh }),
      );
    }
    if (this.readingDone) this.showCounting();
  }

  private scoreTables(tables: readonly LetterTable[]): TableScore[] {
    const { trainQuestions, freshQuestions } = this.book;
    return tables.map((table) => {
      const fresh = table.score(freshQuestions);
      return {
        memory: table.memory,
        possible: table.possible,
        filled: table.filled,
        train: table.score(trainQuestions).surprise,
        fresh: fresh.surprise,
        empty: fresh.empty / freshQuestions.count,
      };
    });
  }

  /** The five tables after reading everything, whatever the reader has let them read so far. */
  private whole(): readonly LetterTable[] {
    if (this.readingDone) return this.tables;
    if (!this.finishedTables) {
      const questions = this.book.trainQuestions;
      this.finishedTables = Array.from({ length: MEMORY }, (_, i) => new LetterTable(i + 1));
      for (let i = 0; i < questions.count; i++) {
        for (const table of this.finishedTables) table.add(questions.before, i * MEMORY, questions.next[i]);
      }
    }
    return this.finishedTables;
  }

  setMemory(memory: number): void {
    this.memory = Math.max(1, Math.min(MEMORY, Math.trunc(memory)));
    this.showCounting();
  }

  /** Puts the next letter of a new word to the table. */
  askNext(): void {
    this.asked = (this.asked + 1) % this.book.freshQuestions.count;
    this.showCounting();
  }

  private showCounting(): void {
    const table = this.tables[this.memory - 1];
    this.question = this.readingDone
      ? this.askTable(table, this.book.freshQuestions, this.asked, 'new')
      : this.askTable(table, this.book.trainQuestions, Math.max(0, this.readCount - 1), 'training');
  }

  private lettersOf(questions: LetterQuestions, index: number): number[] {
    const letters: number[] = [];
    for (let i = index - 1; i >= 0 && questions.word[i] === questions.word[index]; i--) letters.unshift(questions.next[i]);
    return letters;
  }

  private askTable(table: LetterTable, questions: LetterQuestions, index: number, source: Question['source']): Question {
    const shares = new Float32Array(LETTERS);
    table.predict(questions.before, index * MEMORY, shares);
    return {
      source,
      letters: this.lettersOf(questions, index),
      shares,
      guess: argmax(shares),
      next: questions.next[index],
      tallies: table.tally(questions.before, index * MEMORY)?.[LETTERS] ?? 0,
    };
  }

  /** 27 × 27 tallies of the one-letter table: row = letter before, column = letter after. */
  pairTallies(): Float32Array {
    const out = new Float32Array(FIELD_CELLS);
    const before = new Int32Array(MEMORY);
    for (let row = 0; row < LETTERS; row++) {
      before[MEMORY - 1] = row;
      const drawer = this.tables[0].tally(before);
      if (drawer) out.set(drawer.subarray(0, LETTERS), row * LETTERS);
    }
    return out;
  }

  /**
   * 729 questions taken evenly from the new words: the share the table on the stage gives the
   * right letter, or −1 where it asks for an empty drawer.
   */
  freshField(): Float32Array {
    const questions = this.book.freshQuestions;
    const table = this.tables[this.memory - 1];
    const shares = new Float32Array(LETTERS);
    return Float32Array.from(this.fieldSample, (index) => {
      if (!table.tally(questions.before, index * MEMORY)) return -1;
      table.predict(questions.before, index * MEMORY, shares);
      return shares[questions.next[index]];
    });
  }

  // ---- The network ----

  private resetNetwork(): void {
    this.network.reset(this.seed + this.randomStart * START_STRIDE);
    this.networkCurve.length = 0;
    this.scoreNetwork(false);
    this.askNetwork();
  }

  newRandomStart(): void {
    this.randomStart++;
    this.resetNetwork();
  }

  private trainNetwork(): void {
    this.network.trainStep();
    if (this.network.finished) this.scoreNetwork(true);
    else if (this.network.step % NETWORK_SCORE_EVERY === 0) this.scoreNetwork(false);
    if (this.beat === '05-edge') this.setPlace(this.place);
    else this.askNetwork();
  }

  private scoreNetwork(fully: boolean): void {
    const limit = fully ? undefined : SCORE_SAMPLE;
    this.networkScoredFully = fully;
    this.networkCurve.push({
      at: this.network.step / NETWORK_STEPS,
      train: this.network.score(this.book.trainQuestions, limit),
      fresh: this.network.score(this.book.freshQuestions, limit),
    });
  }

  /** Each step of training is shown on another letter of the new words. */
  private askNetwork(): void {
    const questions = this.book.freshQuestions;
    const index = (4 + this.network.step * 7) % questions.count;
    const shares = this.networkShares(questions.before.subarray(index * MEMORY, (index + 1) * MEMORY));
    this.question = {
      source: 'new',
      letters: this.lettersOf(questions, index),
      shares,
      guess: argmax(shares),
      next: questions.next[index],
      tallies: null,
    };
  }

  private networkShares(before: Int32Array): Float32Array {
    return this.network.forward(before).probs;
  }

  /** What the network's parts hold while it answers the question on the board. */
  networkParts(letters: readonly number[] = this.question.letters): {
    readonly letters: Float32Array;
    readonly inputs: Float32Array;
    readonly hidden: Float32Array;
  } {
    const cache = this.network.forward(this.beforeOf(letters));
    return { letters: this.network.letters, inputs: cache.x, hidden: cache.h };
  }

  private beforeOf(letters: readonly number[]): Int32Array {
    return Int32Array.from({ length: MEMORY }, (_, i) => letters[letters.length - MEMORY + i] ?? EDGE);
  }

  // ---- Writing ----

  private get writtenCount(): number {
    return this.written.copied + this.written.real + this.written.invented;
  }

  setWriter(writer: Writer): void {
    this.writer = writer;
    this.clearWritten();
  }

  private clearWritten(): void {
    this.written = { copied: 0, real: 0, invented: 0 };
    for (const shelf of Object.values(this.shelf)) shelf.length = 0;
    this.lastWord = null;
    this.writerRng = new Rng(this.seed);
    const predict = this.predictor();
    const shares = new Float32Array(LETTERS);
    predict(new Int32Array(MEMORY), shares);
    this.question = { source: 'written', letters: [], shares, guess: argmax(shares), next: argmax(shares), tallies: null };
  }

  private predictor(): Predictor {
    if (this.writer === 'network') return (before, out) => out.set(this.networkShares(before));
    const table = this.whole()[WRITER_MEMORY[this.writer] - 1];
    return (before, out) => table.writingShares(before, 0, out);
  }

  private write(): void {
    const written = writeWord(this.predictor(), this.writerRng, this.book);
    this.written[written.kind]++;
    this.lastWord = written;
    this.shelf[written.kind].unshift(written.word);
    this.shelf[written.kind].length = Math.min(this.shelf[written.kind].length, 9);
    const letters = [...written.word].map(letterToken);
    const shares = written.shares[letters.length - 1];
    this.question = {
      source: 'written',
      letters: letters.slice(0, -1),
      shares,
      guess: argmax(shares),
      next: letters[letters.length - 1],
      tallies: null,
    };
  }

  // ---- The edge of the window ----

  get sweepDone(): boolean {
    return this.tried >= LETTERS - 1;
  }

  /** Chooses which letter to change, and puts the word back as it was. */
  setPlace(place: number): void {
    this.place = Math.max(1, Math.min(OUTSIDE_PLACE, Math.trunc(place)));
    this.tried = 0;
    this.moved = 0;
    this.windowLetters = [...WINDOW_LETTERS].map(letterToken);
    this.askWindow();
    this.windowStart = this.question.shares.slice();
  }

  /** The shares before any letter was changed. */
  get windowBefore(): Float32Array {
    return this.windowStart;
  }

  private tryLetter(): void {
    const at = this.windowLetters.length - this.place;
    const original = letterToken(WINDOW_LETTERS[at]);
    this.tried++;
    // The other 25 letters in turn, then the original again.
    this.windowLetters[at] = ((original - 1 + this.tried) % (LETTERS - 1)) + 1;
    this.askWindow();
    for (let i = 0; i < LETTERS; i++) {
      this.moved = Math.max(this.moved, Math.abs(this.question.shares[i] - this.windowStart[i]));
    }
  }

  private askWindow(): void {
    const shares = this.networkShares(this.beforeOf(this.windowLetters));
    const guess = argmax(shares);
    this.question = { source: 'window', letters: [...this.windowLetters], shares, guess, next: guess, tallies: null };
  }

  // ---- Reporting ----

  snapshot(): LanguageSnapshot {
    const last = this.networkCurve[this.networkCurve.length - 1];
    if (this.beat !== '01-pairs' && this.beat !== '02-memory' && !this.finishedScores) {
      this.finishedScores = this.scoreTables(this.whole());
    }
    return {
      beat: this.beat,
      question: this.question,
      memory: this.beat === '04-write' ? WRITER_MEMORY[this.writer] : this.memoryOnStage,
      read: this.readCount,
      toRead: this.book.trainQuestions.count,
      readingDone: this.readingDone,
      tables: this.scores,
      networkStep: this.network.step,
      networkDone: this.network.finished,
      networkTrain: last.train,
      networkFresh: last.fresh,
      networkScoredFully: this.networkScoredFully,
      finished: this.finishedScores ?? [],
      vowelNeighbours: VOWELS.map((vowel) => this.network.nearest(vowel)),
      writer: this.writer,
      written: { ...this.written },
      lastWord: this.lastWord,
      place: this.place,
      tried: this.tried,
      moved: this.moved,
      sweepDone: this.sweepDone,
    };
  }

  private get memoryOnStage(): number {
    return this.beat === '01-pairs' || this.beat === '02-memory' ? this.memory : MEMORY;
  }
}
