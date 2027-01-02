import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { CharModel } from '../../model/charModel';
import { Rng } from '../../model/rng';
import { dotLit, DOT_COLUMNS, DOT_ROWS, touchPoints } from './letterDots';
import { mapLetters } from './letterMap';
import { HIDDEN_UNITS, LETTER_NUMBERS, LetterNetwork, NETWORK_WEIGHTS } from './letterNetwork';
import { LetterTable, STARTING_TALLY } from './letterTables';
import { BOARD_TILES, MachineView, type StageFrame } from './machineView';
import { LanguageEngine } from './languageEngine';
import { WORD_COUNT } from './wordData';
import { EDGE, isTaboo, LETTER_COUNT, letterName, letterToken, MAX_MEMORY, questionsOf, toWord, unpackWords, WordBook } from './words';
import { LONGEST_WRITTEN, writeWord } from './wordWriter';

const spell = (word: string): number[] => [...word].map(letterToken);

describe('the word list', () => {
  const words = unpackWords();

  it('unpacks to different words of three to eight plain letters, in order', () => {
    expect(words.length).toBe(WORD_COUNT);
    expect(new Set(words).size).toBe(words.length);
    expect(words.filter((word) => !/^[a-z]{3,8}$/.test(word))).toEqual([]);
    expect([...words].sort()).toEqual(words);
    expect(words).toContain('prisoner');
  });

  it('holds no word the book will not print', () => {
    // These two families have such a word inside them by accident, and are on the list all the same.
    expect(words.filter((word) => isTaboo(word) && !/^(drap|grap|trapez|spic)/.test(word))).toEqual([]);
    expect(isTaboo('xxrapistxx')).toBe(true);
  });

  it('deals the same words every time, with none in both piles', () => {
    const book = new WordBook(1958);
    expect(new WordBook(1958).train.slice(0, 50)).toEqual(book.train.slice(0, 50));
    expect(new WordBook(7).train.slice(0, 50)).not.toEqual(book.train.slice(0, 50));
    const train = new Set(book.train);
    expect(train.size).toBe(8000);
    expect(new Set(book.fresh).size).toBe(3000);
    expect(book.fresh.filter((word) => train.has(word))).toEqual([]);
  });

  it('sorts a written word by where it has been seen', () => {
    const book = new WordBook(1958);
    expect(book.kindOf(book.train[0])).toBe('copied');
    expect(book.kindOf(book.fresh[0])).toBe('real');
    expect(book.kindOf('zzyzx')).toBe('invented');
  });
});

describe('questions', () => {
  it('asks for every letter and for the end, and forgets the word before', () => {
    const q = questionsOf(['cat', 'on']);
    expect(q.count).toBe(7);
    expect(Array.from(q.next, letterName).join('')).toBe('cat·on·');
    const before = (i: number): string => toWord([...q.before.subarray(i * MAX_MEMORY, (i + 1) * MAX_MEMORY)]);
    expect([0, 1, 2, 3, 4, 5].map(before)).toEqual(['·····', '····c', '···ca', '··cat', '·····', '····o']);
    expect([...q.word]).toEqual([0, 0, 0, 0, 1, 1, 1]);
  });
});

describe('a counting table', () => {
  const q = questionsOf(['cat', 'cab', 'dab']);
  const fill = (memory: number): LetterTable => {
    const table = new LetterTable(memory);
    for (let i = 0; i < q.count; i++) table.add(q.before, i * MAX_MEMORY, q.next[i]);
    return table;
  };
  const ask = (table: LetterTable, before: string): Float32Array => {
    const out = new Float32Array(LETTER_COUNT);
    table.predict(spell(before.padStart(MAX_MEMORY, '·')), 0, out);
    return out;
  };

  it('gives shares by tallies, a tenth added to each', () => {
    const shares = ask(fill(1), 'a');
    const total = 3 + LETTER_COUNT * STARTING_TALLY;
    expect(shares[letterToken('b')]).toBeCloseTo((2 + STARTING_TALLY) / total, 6);
    expect(shares[letterToken('t')]).toBeCloseTo((1 + STARTING_TALLY) / total, 6);
    expect(shares.reduce((a, b) => a + b)).toBeCloseTo(1, 5);
  });

  it('tells "ca" from "da" only when it remembers two letters', () => {
    expect(ask(fill(1), 'ca')).toEqual(ask(fill(1), 'da'));
    expect(ask(fill(2), 'ca')[letterToken('t')]).toBeGreaterThan(ask(fill(2), 'da')[letterToken('t')]);
  });

  it('answers blindly from an empty drawer', () => {
    const table = fill(3);
    expect(table.tally(spell('··xyz'))).toBeUndefined();
    expect(new Set(ask(table, 'xyz'))).toEqual(new Set([Math.fround(1 / LETTER_COUNT)]));
    expect(table.score(questionsOf(['cat'])).empty).toBe(0);
    expect(table.score(questionsOf(['xyz'])).empty).toBe(3);
  });
});

describe('the network', () => {
  const book = new WordBook(1958);

  it('has the number of weights the text gives', () => {
    const model = new CharModel(
      { vocabSize: LETTER_COUNT, contextSize: MAX_MEMORY, embedDim: LETTER_NUMBERS, hiddenSize: HIDDEN_UNITS },
      new Rng(1),
    );
    const size = Object.values(model.getNamedParameters()).reduce((sum, tensor) => sum + tensor.length, 0);
    expect(size).toBe(NETWORK_WEIGHTS);
  });

  it('learns, and starts again from the same place', () => {
    const network = new LetterNetwork(book.trainQuestions, 3);
    const start = network.score(book.freshQuestions, 1000);
    for (let i = 0; i < 10; i++) network.trainStep();
    const after = network.score(book.freshQuestions, 1000);
    expect(after).toBeLessThan(start - 0.3);
    network.reset(3);
    expect(network.step).toBe(0);
    expect(network.score(book.freshQuestions, 1000)).toBe(start);
  });
});

describe('writing', () => {
  const book = new WordBook(1958);

  it('draws letters as often as their shares say', () => {
    const seen = new Map<string, number>();
    const rng = new Rng(5);
    for (let i = 0; i < 3000; i++) {
      const { word } = writeWord((before, out) => {
        out.fill(0);
        if (before[MAX_MEMORY - 1] === EDGE) {
          out[letterToken('a')] = 0.75;
          out[letterToken('b')] = 0.25;
        } else out[EDGE] = 1;
      }, rng, book);
      seen.set(word, (seen.get(word) ?? 0) + 1);
    }
    expect([...seen.keys()].sort()).toEqual(['a', 'b']);
    expect(seen.get('a')! / 3000).toBeCloseTo(0.75, 1);
  });

  it('cuts a word that never ends, and never gives out an empty one', () => {
    const { word, shares } = writeWord((_, out) => void out.fill(1 / LETTER_COUNT), new Rng(2), book);
    expect(word.length).toBeGreaterThan(0);
    expect(shares.length).toBeGreaterThanOrEqual(word.length);
    const endless = writeWord((_, out) => {
      out.fill(0);
      out[letterToken('a')] = 1;
    }, new Rng(2), book);
    expect(endless.word).toBe('a'.repeat(LONGEST_WRITTEN));
  });
});

describe('the letters on the board', () => {
  it('are 27 different drawings', () => {
    const drawings = Array.from({ length: LETTER_COUNT }, (_, token) => {
      let drawing = '';
      for (let row = 0; row < DOT_ROWS; row++) for (let column = 0; column < DOT_COLUMNS; column++) drawing += dotLit(token, column, row) ? '#' : '.';
      return drawing;
    });
    expect(new Set(drawings).size).toBe(LETTER_COUNT);
  });

  it('are touched only on lit dots', () => {
    for (let token = 0; token < LETTER_COUNT; token++) {
      const points = touchPoints(token, 8);
      expect(points.length).toBeGreaterThan(0);
      for (const [column, row] of points) expect(dotLit(token, column, row)).toBe(true);
    }
  });
});

describe('the map of the letters', () => {
  it('does not move when the numbers do not', () => {
    const rng = new Rng(9);
    const numbers = Float32Array.from({ length: LETTER_COUNT * LETTER_NUMBERS }, () => rng.gaussian());
    const first = mapLetters(numbers, null);
    // The same letters with every number's sign turned would flip both directions.
    const turned = mapLetters(numbers.map((v) => -v), first);
    const again = mapLetters(numbers, turned);
    first.places.forEach((place, i) => {
      expect(again.places[i]).toBeCloseTo(place, 2);
      expect(turned.places[i]).toBeCloseTo(place, 2);
    });
    expect(first.kept).toBeGreaterThan(0.25);
    expect(first.kept).toBeLessThan(1);
  });
});

describe('the machine on the stage', () => {
  const frameOf = (engine: LanguageEngine, more: Partial<StageFrame> = {}): StageFrame => ({
    snapshot: engine.snapshot(),
    field: null,
    parts: null,
    curve: [],
    rival: null,
    before: null,
    shelf: null,
    ...more,
  });
  const litDots = (view: MachineView, tile: number): number => {
    const mesh = view.root.getObjectByName('lm-board') as THREE.InstancedMesh;
    const matrix = new THREE.Matrix4();
    let lit = 0;
    for (let i = 0; i < DOT_COLUMNS * DOT_ROWS; i++) {
      mesh.getMatrixAt(tile * DOT_COLUMNS * DOT_ROWS + i, matrix);
      if (matrix.elements[0] > 0.04) lit++;
    }
    return lit;
  };

  it('plays a slow turn in order: hands, bars, then the letter that came', () => {
    const engine = new LanguageEngine(1958);
    engine.open('01-pairs');
    const view = new MachineView({ still: false });
    view.apply(frameOf(engine, { field: engine.pairTallies() }));
    for (let i = 0; i < 3; i++) engine.advance(true);
    const frame = frameOf(engine, { field: engine.pairTallies() });
    view.apply(frame, true);
    const cursor = MAX_MEMORY + frame.snapshot.question.letters.length;
    expect(view.shown.turning).toBe(true);
    view.update(0.6);
    expect(litDots(view, cursor)).toBe(0);
    for (let i = 0; i < 40; i++) view.update(0.1);
    expect(view.shown.turning).toBe(false);
    expect(litDots(view, cursor)).toBeGreaterThan(0);
    const { shares } = frame.snapshot.question;
    view.shown.barHeights.forEach((height, letter) => expect(height).toBeCloseTo(Math.max(0.015, shares[letter] * 3), 4));
    view.dispose();
  });

  it('skips to the latest state during a run', () => {
    const engine = new LanguageEngine(1958);
    engine.open('01-pairs');
    const view = new MachineView({ still: false });
    view.apply(frameOf(engine, { field: engine.pairTallies() }));
    for (let i = 0; i < 5; i++) {
      engine.advance(false);
      view.apply(frameOf(engine, { field: engine.pairTallies() }));
    }
    for (let i = 0; i < 40; i++) view.update(0.1);
    const { shares } = engine.snapshot().question;
    view.shown.barHeights.forEach((height, letter) => expect(height).toBeCloseTo(Math.max(0.015, shares[letter] * 3), 4));
    view.dispose();
  });

  it('shows everything at once when the reader asks for less motion', () => {
    const engine = new LanguageEngine(1958);
    engine.open('01-pairs');
    const view = new MachineView({ still: true });
    view.apply(frameOf(engine, { field: engine.pairTallies() }));
    engine.advance(true);
    view.apply(frameOf(engine, { field: engine.pairTallies() }), true);
    view.update(0.016);
    expect(view.shown.turning).toBe(false);
    expect(litDots(view, MAX_MEMORY)).toBeGreaterThan(1);
    view.dispose();
  });

  it('brings the letter down white when the tallest bar had it, and red when not', () => {
    const engine = new LanguageEngine(1958);
    engine.open('01-pairs');
    for (let i = 0; i < 40; i++) engine.advance(true);
    const snapshot = engine.snapshot();
    const view = new MachineView({ still: true });
    const color = new THREE.Color();
    const stamped = (next: number): string => {
      const question = { ...snapshot.question, letters: [], guess: 5, next };
      view.apply({ ...frameOf(engine, { field: engine.pairTallies() }), snapshot: { ...snapshot, question } });
      view.update(0.1);
      view.update(0.1);
      (view.root.getObjectByName('lm-shares') as THREE.InstancedMesh).getColorAt(next, color);
      return color.g > 0.9 && color.b > 0.9 ? 'white' : color.r > 2 * color.g ? 'red' : 'other';
    };
    expect(stamped(5)).toBe('white');
    expect(stamped(6)).toBe('red');
    view.dispose();
  });

  it('paints red exactly the new-word letters that ask for an empty drawer', () => {
    const engine = new LanguageEngine(1958);
    engine.open('02-memory');
    while (!engine.finished) engine.advance(false);
    const view = new MachineView({ still: true });
    const red: number[] = [];
    for (const memory of [1, 3, 5]) {
      engine.setMemory(memory);
      const field = engine.freshField();
      view.apply(frameOf(engine, { field }));
      view.update(0.1);
      red.push(view.shown.emptyCells);
      expect(view.shown.emptyCells).toBe(field.filter((value) => value < 0).length);
      expect(view.shown.hands).toBe(memory);
    }
    expect(red[0]).toBe(0);
    expect(red[2]).toBeGreaterThan(red[1]);
    // The 729 on the stage are a fair sample of all of them.
    expect(red[2] / 729).toBeCloseTo(engine.snapshot().tables[4].empty, 1);
    view.dispose();
  });

  it('keeps the end of a long word on the board', () => {
    const engine = new LanguageEngine(1958);
    engine.open('01-pairs');
    const snapshot = engine.snapshot();
    const view = new MachineView({ still: true });
    const question = { ...snapshot.question, letters: spell('abcdefghijklmnopq'), next: letterToken('r') };
    view.apply({ ...frameOf(engine, { field: engine.pairTallies() }), snapshot: { ...snapshot, question } });
    view.update(0.1);
    expect(litDots(view, BOARD_TILES - 1)).toBeGreaterThan(1);
    view.dispose();
  });
});
