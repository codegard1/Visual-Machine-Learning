import { beforeAll, describe, expect, it } from 'vitest';
import { stripGlossaryMarkup } from '../glossary';
import type { Chapter06BeatId } from '../types';
import { bestTable, languageHint } from './languageHints';
import {
  BLIND_SURPRISE,
  LanguageEngine,
  OUTSIDE_PLACE,
  vowelsTogether,
  WINDOW_WORDS,
  WRITERS,
  type LanguageSnapshot,
  type Writer,
} from './languageEngine';
import { CHAPTER_06_BEATS } from './languageModelsBeats';
import { NETWORK_WEIGHTS } from './letterNetwork';
import { STARTING_TALLY } from './letterTables';
import { LETTER_COUNT, letterToken } from './words';

/**
 * Every number in Chapter 06's text and hints, measured from the engine. The text gives the
 * network's results as ranges over random starts 0 to 9; the two starts run here are the
 * default and the one with the fewest vowels together and the highest surprise.
 * `scripts/language-models-measure.ts` runs all ten.
 */

function text(id: Chapter06BeatId): string {
  const beat = CHAPTER_06_BEATS.find((b) => b.id === id)!;
  const glosses = (beat.equationParts ?? []).map((part) => part.gloss ?? '');
  const aside = beat.digression?.sections.map((section) => section.body) ?? [];
  return stripGlossaryMarkup([beat.lede, ...beat.narrative, beat.prompt, ...glosses, ...aside].join(' '));
}

const two = (value: number): string => value.toFixed(2);
const grouped = (value: number): string => value.toLocaleString('en-US');

interface Written {
  readonly copied: number;
  readonly real: number;
  readonly invented: number;
  readonly oddLength: number;
}

describe('what Chapter 06 says', () => {
  let read: LanguageSnapshot;
  let engine: LanguageEngine;
  const trained: LanguageSnapshot[] = [];
  const written: Record<string, Written> = {};
  const moved: number[][] = [];
  const frames: LanguageSnapshot[] = [];
  const finish = (): void => {
    while (!engine.finished) {
      engine.advance(false);
      if (engine.snapshot().beat !== '04-write') frames.push(engine.snapshot());
    }
  };
  const write = (writer: Writer): Written => {
    engine.setWriter(writer);
    let oddLength = 0;
    while (!engine.finished) {
      engine.advance(false);
      const s = engine.snapshot();
      frames.push(s);
      const { length } = s.lastWord!.word;
      if (length < 3 || length > 8) oddLength++;
    }
    return { ...engine.snapshot().written, oddLength };
  };

  beforeAll(() => {
    engine = new LanguageEngine(1958);
    engine.open('01-pairs');
    frames.push(engine.snapshot());
    finish();
    engine.open('02-memory');
    for (let memory = 1; memory <= 5; memory++) {
      engine.setMemory(memory);
      frames.push(engine.snapshot());
    }
    read = engine.snapshot();
    for (const start of [0, 1]) {
      engine.open('03-learned');
      engine.randomStart = start;
      engine.reset();
      frames.push(engine.snapshot());
      finish();
      trained.push(engine.snapshot());
      engine.open('04-write');
      frames.push(engine.snapshot());
      for (const writer of start === 0 ? WRITERS : (['network'] as const)) written[`${writer}/${start}`] = write(writer);
      engine.open('05-edge');
      moved.push(
        [1, 2, 3, 4, 5, 6].map((place) => {
          engine.setPlace(place);
          frames.push(engine.snapshot());
          finish();
          return engine.snapshot().moved;
        }),
      );
    }
  }, 60_000);

  it('beat 01: the score of pairs, and what follows Q', () => {
    const said = text('01-pairs');
    expect(said).toContain(`Blind guessing scores ${two(BLIND_SURPRISE)}`);
    expect(said).toContain(`this table scores ${two(read.tables[0].fresh)}`);
    expect(said).toContain('about 12');
    expect(Math.round(Math.exp(read.tables[0].fresh))).toBe(12);
    expect(STARTING_TALLY).toBe(0.1);
    const q = letterToken('q');
    const row = engine.pairTallies().subarray(q * LETTER_COUNT, (q + 1) * LETTER_COUNT);
    const all = row.reduce((a, b) => a + b);
    expect(row[letterToken('u')]).toBe(all);
    expect(said).toContain(`in all ${all} words with a Q`);
    expect(engine.book.train.filter((word) => word.includes('q')).length).toBe(all);
  });

  it('beat 02: the drawers, and the two scores that part', () => {
    const said = text('02-memory');
    const [one, , three, four, five] = read.tables;
    for (const table of read.tables) expect(said).toContain(grouped(table.possible));
    expect(said).toContain(`of which ${grouped(five.filled)} get a tally`);
    expect(Math.round(1 / five.empty)).toBe(5);
    expect(said).toContain(`falls from ${two(one.train)} to ${two(four.train)} with four hands`);
    expect(said).toContain(`best with three hands, at ${two(three.fresh)}, and with five it is ${two(five.fresh)}, worse than with one`);
    expect(bestTable(read.tables)).toBe(three);
    expect(five.fresh).toBeGreaterThan(one.fresh);
  });

  it('beat 03: the network against the tables, and its vowels', () => {
    const said = text('03-learned');
    expect(said).toContain(`${grouped(NETWORK_WEIGHTS)} weights`);
    expect(said).toContain(`scored ${two(read.tables[4].fresh)} on new words`);
    for (const s of trained) {
      expect(s.networkScoredFully).toBe(true);
      expect(s.networkFresh).toBeGreaterThan(2.135);
      expect(s.networkFresh).toBeLessThan(2.155);
      // It beats the table with the same memory and loses, narrowly, to the best one.
      expect(s.networkFresh).toBeLessThan(read.tables[4].fresh);
      expect(s.networkFresh).toBeGreaterThan(read.tables[2].fresh);
      expect(vowelsTogether(s.vowelNeighbours)).toBeGreaterThanOrEqual(3);
    }
  });

  it('beat 04: what each writer copies and invents', () => {
    const said = text('04-write');
    expect(said).toContain(`the five-letter table writes ${written['count5/0'].copied} that it read`);
    expect(said).toContain(`${written['count1/0'].oddLength} of its 200 words are shorter or longer`);
    expect(written['count1/0'].invented).toBeGreaterThanOrEqual(180);
    expect(written['count1/0'].invented).toBeLessThanOrEqual(190);
    for (const start of [0, 1]) {
      const { copied, real, invented, oddLength } = written[`network/${start}`];
      expect(copied + real + invented).toBe(200);
      for (const [value, low, high] of [[copied, 4, 10], [real, 4, 13], [invented, 180, 190], [oddLength, 14, 42]]) {
        expect(value).toBeGreaterThanOrEqual(low);
        expect(value).toBeLessThanOrEqual(high);
      }
    }
  });

  it('beat 05: nothing moves for the letter out of reach, and the two words are a fair example', () => {
    for (const byPlace of moved) {
      expect(byPlace[OUTSIDE_PLACE - 1]).toBe(0);
      for (const value of byPlace.slice(0, 5)) {
        expect(value).toBeGreaterThanOrEqual(0.155);
        expect(value).toBeLessThanOrEqual(0.875);
      }
    }
    const [a, b] = WINDOW_WORDS;
    expect(engine.book.has(a) && engine.book.has(b)).toBe(true);
    expect(a.slice(2, 7)).toBe(b.slice(2, 7));
    expect(a[1]).not.toBe(b[1]);
    expect([a[7], b[7]]).toEqual(['r', 'd']);
  });

  it('hints say only what the numbers show, over every frame of every run', () => {
    expect(frames.length).toBeGreaterThan(1000);
    for (const s of frames) {
      const { text: hint } = languageHint(s);
      const rule = (sentence: string | RegExp, holds: boolean): void => {
        const found = typeof sentence === 'string' ? hint.includes(sentence) : sentence.test(hint);
        expect(found, `${s.beat}: "${hint}" and ${sentence}`).toBe(holds);
      };
      const table = s.tables[s.memory - 1];
      const counting = s.beat === '01-pairs' || s.beat === '02-memory';
      const trainingFirst = s.beat === '04-write' ? s.writer === 'network' && !s.networkDone : s.beat === '05-edge' && !s.networkDone;
      rule('the lowest of the five tables', s.beat === '02-memory' && s.readingDone && table === bestTable(s.tables));
      rule('Nothing read yet', counting && s.read === 0);
      rule(/^Training the network first/, trainingFirst && s.networkStep > 0);
      rule('does not beat', s.beat === '03-learned' && s.networkDone && s.networkFresh >= bestTable(s.finished)!.fresh);
      rule('no better than', s.beat === '03-learned' && s.networkDone && s.networkFresh >= s.finished[4].fresh);
      rule('no bar has moved', s.beat === '05-edge' && !trainingFirst && s.tried > 0 && s.moved === 0);
      rule('No hand is on', s.beat === '05-edge' && !trainingFirst && s.place === OUTSIDE_PLACE);
      if (s.beat === '03-learned') expect(hint).toContain(`${vowelsTogether(s.vowelNeighbours)} `);
      if (s.beat === '04-write' && hint.startsWith('200 words')) {
        expect(hint).toBe(
          `200 words: ${s.written.copied} copied, ${s.written.real} real ones it was never shown, ${s.written.invented} invented.`,
        );
      }
    }
  });

  it('keeps to plain punctuation', () => {
    for (const beat of CHAPTER_06_BEATS) expect(text(beat.id)).not.toContain('—');
  });
});
