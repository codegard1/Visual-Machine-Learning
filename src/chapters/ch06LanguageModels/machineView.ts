import * as THREE from 'three';
import { disposeObject } from '../../scene/dispose';
import { PALETTE } from '../../scene/palette';
import {
  createDynamicTextSprite,
  createFloorLabelStrip,
  stageText,
  type DynamicTextSprite,
} from '../../scene/textSprite';
import type { VisualizationSceneHandle } from '../../scene/types';
import type { Chapter06BeatId } from '../types';
import {
  BLIND_SURPRISE,
  FIELD_CELLS,
  OUTSIDE_PLACE,
  type CurvePoint,
  type LanguageSnapshot,
  type Question,
} from './languageEngine';
import { mapLetters, type LetterMap } from './letterMap';
import { HIDDEN_UNITS, LETTER_NUMBERS } from './letterNetwork';
import { DOT_COLUMNS, DOT_ROWS, dotLit, touchPoints } from './letterDots';
import { bend, Boxes, mix, part, Strands, type Point } from './machineParts';
import { EDGE, LETTER_COUNT, letterName, MAX_MEMORY, type WordKind } from './words';

/** Everything the stage shows at one moment. */
export interface StageFrame {
  readonly snapshot: LanguageSnapshot;
  /** Beat 01: tallies of the 27 × 27 pairs. Beat 02: shares given to 729 new-word letters, −1 for an empty drawer. */
  readonly field: Float32Array | null;
  /** The network's letters, its forty inputs and its 64 units for the question on the board. */
  readonly parts: { readonly letters: Float32Array; readonly inputs: Float32Array; readonly hidden: Float32Array } | null;
  readonly curve: readonly CurvePoint[];
  /** A flat line on the chart to compare with, if the beat has one. */
  readonly rival: { readonly value: number; readonly label: string } | null;
  /** Beat 05: the shares before any letter was changed. */
  readonly before: Float32Array | null;
  readonly shelf: Readonly<Record<WordKind, readonly string[]>> | null;
}

// The board: fourteen letters of dots, the five edge marks before a word first.
export const BOARD_TILES = 14;
const TILE_PITCH = 0.5;
const DOT = 0.08;
const BOARD_X = -3.5;
const BOARD_Z = 2.3;
const BOARD_MID_Z = BOARD_Z + (DOT_ROWS * DOT) / 2;
const FINGERS = 8;
const JOINT_Y = 0.95;

// The 27 shares, one bar each, in the columns of the field behind them.
const COLUMN = (BOARD_TILES * TILE_PITCH) / LETTER_COUNT;
const BARS_Z = 1.45;
const BAR_HEIGHT = 3;

// The field of 27 × 27, or the map of the letters in its place.
const ROW = 0.112;
const FIELD_Z = -2.55;
const FIELD_HEIGHT = 1.5;
const RAIL_Z = 0.7;
const MAP_MID: readonly [number, number] = [-1.6, -1.25];
const MAP_REACH: readonly [number, number] = [1.75, 1.15];
const ROD = 0.036;
/** Letters on the map closer than this are pushed apart, so that each can be read. */
const MAP_GAP = 0.4;

// The trunk: 64 units wound up a pole.
const TRUNK: readonly [number, number] = [2.35, -1.3];
const TRUNK_RADIUS = 0.5;
const TRUNK_HEIGHT = 2.9;
const TRUNK_TOP: Point = [TRUNK[0], TRUNK_HEIGHT + 0.35, TRUNK[1]];
/** Where the hands meet when a table answers: one drawer. While a table writes, it stands clear of the shelves. */
const DRAWER: Point = [0, 2.5, 0.6];
const WRITING_DRAWER: Point = [TRUNK[0], 2.3, TRUNK[1]];
const drawerAt = (beat: Chapter06BeatId): Point => (beat === '04-write' ? WRITING_DRAWER : DRAWER);

// The chart, on the floor to the right.
const CHART_X = 4.35;
const CHART_WIDTH = 2.3;
const CHART_Z = -2.45;
const CHART_DEPTH = 2;
const CHART_TOP = 3.4;
const CHART_BOTTOM = 1.5;

const SHELF_ROWS = 7;
const SHELVES: readonly WordKind[] = ['copied', 'real', 'invented'];
const SHELF_X: readonly number[] = [-3.2, -1.7, -0.2];
const SHELF_Z = -2.2;
const SHELF_PITCH = 0.3;

/** Seconds one turn takes when the reader pressed STEP, and while a run goes by. */
const SLOW_TURN = 2.4;
const FAST_TURN = 0.5;
const PULSES = 40;

const WHITE = new THREE.Color(1, 1, 1);
const KIND_COLORS: Readonly<Record<WordKind, THREE.Color>> = {
  copied: PALETTE.magenta,
  real: PALETTE.phosphor,
  invented: PALETTE.amber,
};
const KIND_NAMES: Readonly<Record<WordKind, string>> = {
  copied: 'COPIED',
  real: 'REAL, NEW',
  invented: 'INVENTED',
};

const tileX = (tile: number): number => BOARD_X + (tile + 0.5) * TILE_PITCH;
const columnX = (letter: number): number => BOARD_X + (letter + 0.5) * COLUMN;
const rowZ = (row: number): number => FIELD_Z + (row + 0.5) * ROW;
const capital = (token: number): string => letterName(token).toUpperCase();

function banner(x: number, y: number, z: number, widthPx = 900, worldHeight = 0.22): DynamicTextSprite {
  const made = createDynamicTextSprite({ widthPx, heightPx: 48, worldHeight, fontPx: 32 });
  made.sprite.position.set(x, y, z);
  return made;
}

function say(target: DynamicTextSprite, text: string, color: THREE.Color = PALETTE.frame): void {
  target.setText(stageText(text), color);
  target.sprite.visible = text !== '';
}

/** Places of the letters on the stage: the map fitted to its area, then crowded letters pushed apart. */
function spreadOut(places: Float32Array): Float32Array {
  const spots = new Float32Array(places.length);
  for (let axis = 0; axis < 2; axis++) {
    const sizes = Array.from({ length: LETTER_COUNT }, (_, i) => Math.abs(places[i * 2 + axis])).sort((a, b) => a - b);
    // One far-off letter, usually Q, would squeeze all the others together: it stops at the edge.
    const reach = Math.max(1e-6, sizes[LETTER_COUNT - 4]);
    for (let i = 0; i < LETTER_COUNT; i++) {
      spots[i * 2 + axis] = Math.max(-1, Math.min(1, places[i * 2 + axis] / reach)) * MAP_REACH[axis];
    }
  }
  for (let pass = 0; pass < 40; pass++) {
    for (let a = 0; a < LETTER_COUNT; a++) {
      for (let b = a + 1; b < LETTER_COUNT; b++) {
        let dx = spots[b * 2] - spots[a * 2];
        let dz = spots[b * 2 + 1] - spots[a * 2 + 1];
        let apart = Math.hypot(dx, dz);
        if (apart >= MAP_GAP) continue;
        if (apart < 1e-4) [dx, dz, apart] = [1e-4, 0, 1e-4];
        const push = (MAP_GAP - apart) / 2 / apart;
        spots[a * 2] -= dx * push;
        spots[a * 2 + 1] -= dz * push;
        spots[b * 2] += dx * push;
        spots[b * 2 + 1] += dz * push;
      }
    }
    for (let i = 0; i < spots.length; i++) spots[i] = Math.max(-MAP_REACH[i % 2], Math.min(MAP_REACH[i % 2], spots[i]));
  }
  for (let i = 0; i < spots.length; i++) spots[i] += MAP_MID[i % 2];
  return spots;
}

/** What the hands, the bars and the stamp are acting out. */
interface Turn {
  readonly question: Question;
  readonly memory: number;
  /** Tile the next letter goes on. */
  readonly cursor: number;
  readonly letters: readonly number[];
  readonly beat: Chapter06BeatId;
  readonly place: number;
}

/**
 * Chapter 06's stage: one machine that reads letters with its hands and guesses the next.
 *
 * Every turn goes the same way. The hands come down on the letters the model remembers; what
 * they touch travels to whatever holds the model's knowledge (a row of tallies, a drawer, or
 * the network's trunk); the 27 bars take the height of the 27 shares; and an arm carries the
 * letter that came down to the board, white if the tallest bar was that letter and red if not.
 * STEP plays a turn slowly. During a run turns are short and skip to the latest state.
 *
 * The drawing style, line-drawn hands over a board of dots, is after the animations of
 * the.poet.engineer. The machine and its parts are this book's own.
 */
export class MachineView implements VisualizationSceneHandle {
  readonly kind = 'point-cloud' as const;
  readonly root = new THREE.Group();

  private readonly dots = new Boxes('lm-board', BOARD_TILES * DOT_COLUMNS * DOT_ROWS);
  private readonly bars = new Boxes('lm-shares', LETTER_COUNT);
  private readonly ghosts = new Boxes('lm-shares-before', LETTER_COUNT);
  private readonly joints = new Boxes('lm-joints', MAX_MEMORY + 2);
  private readonly field = new Boxes('lm-field', FIELD_CELLS);
  private readonly rods = new Boxes('lm-letter-rods', LETTER_COUNT * LETTER_NUMBERS);
  private readonly rail = new Boxes('lm-rail', MAX_MEMORY * LETTER_NUMBERS);
  private readonly trunk = new Boxes('lm-trunk', HIDDEN_UNITS);
  private readonly pulses = new Boxes('lm-pulses', PULSES);
  private readonly strands = new Strands('lm-strands', 4000);
  private readonly chart = new Strands('lm-chart', 600);

  private readonly fieldLabels = new THREE.Group();
  private readonly mapLabels: DynamicTextSprite[] = [];
  private readonly shelfHeads: DynamicTextSprite[];
  private readonly shelfWords: DynamicTextSprite[] = [];
  private readonly title = banner(0, 3.0, FIELD_Z - 0.6, 1500, 0.3);
  private readonly machineNote = banner(DRAWER[0], DRAWER[1] + 0.4, DRAWER[2], 900, 0.3);
  private readonly boardNote = banner(-1.3, 0.05, BOARD_Z + 2.1, 700, 0.28);
  private readonly outsideNote = banner(0, 0.05, BOARD_Z + 0.75, 420, 0.24);
  private readonly chartNotes: DynamicTextSprite[];

  private frame: StageFrame | null = null;
  private waiting: Turn | null = null;
  private turn: Turn | null = null;
  private phase = 1;
  private slow = false;
  private barsSet = true;
  private stamped = true;
  private readonly handFrom = new Float32Array(MAX_MEMORY);
  private readonly handX = new Float32Array(MAX_MEMORY);
  private map: LetterMap | null = null;
  private readonly still: boolean;
  private newestShelf: WordKind | null = null;

  constructor(options: { readonly still?: boolean } = {}) {
    this.still =
      options.still ??
      (typeof window !== 'undefined' &&
        typeof window.matchMedia === 'function' &&
        window.matchMedia('(prefers-reduced-motion: reduce)').matches);
    this.root.name = 'language-machine';
    for (const boxes of [
      this.dots,
      this.bars,
      this.ghosts,
      this.joints,
      this.field,
      this.rods,
      this.rail,
      this.trunk,
      this.pulses,
    ]) {
      this.root.add(boxes.mesh);
    }
    this.root.add(this.strands.lines, this.chart.lines);

    const letters = Array.from({ length: LETTER_COUNT }, (_, i) => capital(i));
    const width = BOARD_TILES * TILE_PITCH;
    const strip = createFloorLabelStrip(letters, { worldWidth: width, worldHeight: 0.24, color: PALETTE.phosphor, alongX: true, fontPx: 20 });
    strip.position.set(BOARD_X + width / 2, 0.02, BARS_Z + 0.3);
    this.root.add(strip);

    // The field's rows are the letter before; a strip along its left edge names them.
    const rowStrip = createFloorLabelStrip([...letters].reverse(), {
      worldWidth: ROW * LETTER_COUNT,
      worldHeight: 0.2,
      color: PALETTE.phosphor,
      alongX: false,
      fontPx: 11,
    });
    rowStrip.position.set(BOARD_X - 0.18, 0.02, FIELD_Z + (ROW * LETTER_COUNT) / 2);
    this.fieldLabels.add(rowStrip);
    this.root.add(this.fieldLabels);

    for (let letter = 0; letter < LETTER_COUNT; letter++) {
      const made = createDynamicTextSprite({ widthPx: 48, heightPx: 48, worldHeight: 0.26, fontPx: 40 });
      made.setText(capital(letter), 'aeiou'.includes(letterName(letter)) ? PALETTE.amber : PALETTE.phosphor);
      this.mapLabels.push(made);
      this.root.add(made.sprite);
    }
    this.shelfHeads = SHELVES.map((kind, i) => {
      const head = banner(SHELF_X[i], 0.05, SHELF_Z - 0.42, 520, 0.24);
      this.root.add(head.sprite);
      for (let row = 0; row < SHELF_ROWS; row++) {
        const word = createDynamicTextSprite({ widthPx: 330, heightPx: 44, worldHeight: 0.22, fontPx: 32 });
        word.sprite.position.set(SHELF_X[i], 0.05, SHELF_Z + row * SHELF_PITCH);
        word.sprite.name = `lm-shelf-${kind}-${row}`;
        this.shelfWords.push(word);
        this.root.add(word.sprite);
      }
      return head;
    });
    this.chartNotes = Array.from({ length: 4 }, () => banner(0, 0.05, 0, 420, 0.26));
    for (const note of [this.title, this.machineNote, this.boardNote, this.outsideNote, ...this.chartNotes]) {
      this.root.add(note.sprite);
    }
  }

  // ---- Taking in a new state ----

  /** `slow` plays this state's turn from the start at reading pace; otherwise it waits its turn. */
  apply(frame: StageFrame, slow = false): void {
    const changedBeat = this.frame?.snapshot.beat !== frame.snapshot.beat;
    this.frame = frame;
    this.showKnowledge(frame, changedBeat);
    this.drawChart(frame);
    const { snapshot } = frame;
    const turn = this.turnOf(snapshot);
    if (changedBeat) {
      this.beginTurn(turn, false);
      this.settle();
    } else if (slow) {
      this.beginTurn(turn, true);
    } else {
      this.waiting = turn;
      if (this.phase >= 1) this.beginTurn(turn, false);
    }
    this.writeNotes(frame);
  }

  private turnOf(snapshot: LanguageSnapshot): Turn {
    const { question, memory, beat, place } = snapshot;
    // A word longer than the board keeps its end in view.
    const letters = question.letters.slice(-(BOARD_TILES - 1));
    return {
      question,
      memory,
      letters,
      cursor: Math.min(BOARD_TILES - 1, MAX_MEMORY + letters.length),
      beat,
      place,
    };
  }

  /** Ends every movement at once. */
  settle(): void {
    this.phase = 1;
    this.act(1);
  }

  private beginTurn(turn: Turn, slow: boolean): void {
    this.waiting = null;
    const first = this.turn === null;
    this.turn = turn;
    this.slow = slow;
    this.phase = this.still ? 1 : 0;
    this.barsSet = false;
    this.stamped = false;
    for (let hand = 0; hand < MAX_MEMORY; hand++) {
      const goal = tileX(turn.cursor - 1 - hand);
      this.handFrom[hand] = first ? goal : this.handX[hand];
    }
    this.setBoard(turn, false);
  }

  /** The letters on the board; the one asked for stays dark until the stamp comes down. */
  private setBoard(turn: Turn, withNext: boolean): void {
    const { question, letters, cursor } = turn;
    const lead = cursor - letters.length;
    for (let tile = 0; tile < BOARD_TILES; tile++) {
      let token = -1;
      let color = WHITE;
      if (tile < lead) token = EDGE;
      else if (tile < cursor) token = letters[tile - lead];
      else if (tile === cursor && withNext) {
        token = question.next;
        color = this.stampColor(turn);
      }
      const remembered = tile < cursor && tile >= cursor - turn.memory;
      if (turn.beat === '05-edge' && tile === cursor - turn.place) color = PALETTE.magenta;
      for (let row = 0; row < DOT_ROWS; row++) {
        for (let column = 0; column < DOT_COLUMNS; column++) {
          const lit = token >= 0 && dotLit(token, column, row);
          const light = lit ? (remembered || tile === cursor || color !== WHITE ? 1 : 0.45) : 0.12;
          const size = lit ? 0.055 : 0.03;
          this.dots.aim(
            (tile * DOT_ROWS + row) * DOT_COLUMNS + column,
            this.dotAt(tile, column, row),
            [size, lit ? 0.05 : 0.01, size],
            lit ? color : PALETTE.phosphor,
            light,
          );
        }
      }
    }
  }

  private dotAt(tile: number, column: number, row: number): Point {
    return [tileX(tile) + (column - (DOT_COLUMNS - 1) / 2) * DOT, 0.02, BOARD_Z + (row + 0.5) * DOT];
  }

  private stampColor(turn: Turn): THREE.Color {
    if (turn.question.source === 'window') return PALETTE.cyan;
    if (turn.question.source === 'written') return PALETTE.amber;
    return turn.question.guess === turn.question.next ? WHITE : PALETTE.alert;
  }

  private setBars(turn: Turn): void {
    const { shares, next } = turn.question;
    for (let letter = 0; letter < LETTER_COUNT; letter++) {
      const color = letter === next ? this.stampColor(turn) : PALETTE.phosphor;
      this.bars.aim(
        letter,
        [columnX(letter), 0.02, BARS_Z],
        [COLUMN * 0.62, Math.max(0.015, shares[letter] * BAR_HEIGHT), 0.16],
        color,
        letter === next ? 1 : 0.75,
      );
    }
  }

  // ---- What the model knows ----

  private showKnowledge(frame: StageFrame, changedBeat: boolean): void {
    const { beat } = frame.snapshot;
    const counting = beat === '01-pairs' || beat === '02-memory';
    const byNetwork = frame.parts !== null;
    const mapped = byNetwork && beat !== '04-write';
    this.field.mesh.visible = counting;
    this.fieldLabels.visible = beat === '01-pairs';
    this.rods.mesh.visible = mapped;
    for (const made of this.mapLabels) made.sprite.visible = mapped;
    this.rail.mesh.visible = byNetwork;
    this.trunk.mesh.visible = byNetwork;
    this.ghosts.mesh.visible = beat === '05-edge';
    this.chart.lines.visible = beat !== '04-write' && beat !== '05-edge';

    if (counting && frame.field) this.setField(frame.field, beat, frame.snapshot);
    if (frame.parts) this.setNetwork(frame.parts, mapped, changedBeat);
    if (frame.before) {
      for (let letter = 0; letter < LETTER_COUNT; letter++) {
        this.ghosts.aim(
          letter,
          [columnX(letter), 0.02, BARS_Z - 0.24],
          [COLUMN * 0.62, Math.max(0.015, frame.before[letter] * BAR_HEIGHT), 0.05],
          PALETTE.cyan,
          0.5,
        );
      }
    }
    this.setShelves(frame);
  }

  private setField(field: Float32Array, beat: Chapter06BeatId, snapshot: LanguageSnapshot): void {
    const pairs = beat === '01-pairs';
    const { letters } = snapshot.question;
    const readRow = letters[letters.length - 1] ?? EDGE;
    let tallest = 1;
    if (pairs) for (const tally of field) tallest = Math.max(tallest, tally);
    for (let cell = 0; cell < FIELD_CELLS; cell++) {
      const row = Math.floor(cell / LETTER_COUNT);
      const at: Point = [columnX(cell % LETTER_COUNT), 0.01, rowZ(row)];
      const value = field[cell];
      if (pairs) {
        // Square root, so that a pair seen ten times still shows next to one seen thousands of times.
        const height = value > 0 ? 0.03 + FIELD_HEIGHT * Math.sqrt(value / tallest) : 0.008;
        const light = value > 0 ? 0.25 + 0.5 * Math.sqrt(value / tallest) : 0.12;
        const lit = row === readRow;
        this.field.aim(cell, at, [COLUMN * 0.6, height, ROW * 0.6], lit ? PALETTE.amber : PALETTE.phosphor, lit ? 1 : light);
      } else if (value < 0) {
        this.field.aim(cell, at, [COLUMN * 0.6, 0.04, ROW * 0.6], PALETTE.alert, 0.9);
      } else {
        this.field.aim(cell, at, [COLUMN * 0.6, 0.02 + value * FIELD_HEIGHT, ROW * 0.6], PALETTE.phosphor, 0.3 + 0.7 * value);
      }
    }
  }

  private setNetwork(parts: NonNullable<StageFrame['parts']>, mapped: boolean, changedBeat: boolean): void {
    if (mapped) {
      this.map = mapLetters(parts.letters, this.map);
      const spots = spreadOut(this.map.places);
      for (let letter = 0; letter < LETTER_COUNT; letter++) {
        const x = spots[letter * 2];
        const z = spots[letter * 2 + 1];
        this.mapLabels[letter].sprite.userData.goal = [x, 0.05, z + 0.14];
        if (changedBeat) this.mapLabels[letter].sprite.position.set(x, 0.05, z + 0.14);
        for (let i = 0; i < LETTER_NUMBERS; i++) {
          const value = parts.letters[letter * LETTER_NUMBERS + i];
          this.rods.aim(
            letter * LETTER_NUMBERS + i,
            [x + (i - (LETTER_NUMBERS - 1) / 2) * ROD, 0.02, z - 0.04],
            [ROD * 0.7, 0.03 + Math.min(3, Math.abs(value)) * 0.16, ROD * 0.7],
            value >= 0 ? PALETTE.cyan : PALETTE.magenta,
            0.8,
          );
        }
      }
    }
    for (let unit = 0; unit < HIDDEN_UNITS; unit++) {
      const value = parts.hidden[unit];
      const size = 0.05 + 0.1 * Math.abs(value);
      this.trunk.aim(unit, this.unitAt(unit), [size, size, size], value >= 0 ? PALETTE.cyan : PALETTE.magenta, 0.25 + 0.75 * Math.abs(value));
    }
  }

  private unitAt(unit: number): Point {
    const angle = unit * 0.82;
    return [
      TRUNK[0] + Math.cos(angle) * TRUNK_RADIUS,
      0.3 + (unit / HIDDEN_UNITS) * TRUNK_HEIGHT,
      TRUNK[1] + Math.sin(angle) * TRUNK_RADIUS,
    ];
  }

  private setShelves(frame: StageFrame): void {
    const { shelf, snapshot } = frame;
    SHELVES.forEach((kind, i) => {
      const shown = shelf !== null;
      this.shelfHeads[i].sprite.visible = shown;
      if (shown) say(this.shelfHeads[i], `${KIND_NAMES[kind]}: ${snapshot.written[kind]}`, KIND_COLORS[kind]);
      for (let row = 0; row < SHELF_ROWS; row++) {
        say(this.shelfWords[i * SHELF_ROWS + row], (shelf?.[kind][row] ?? '').toUpperCase(), KIND_COLORS[kind]);
      }
    });
    this.newestShelf = shelf ? (snapshot.lastWord?.kind ?? null) : null;
  }

  // ---- Labels ----

  private writeNotes(frame: StageFrame): void {
    const { snapshot } = frame;
    const { question, beat, memory } = snapshot;
    const before = question.letters.slice(-memory);
    const touched = [...Array<number>(Math.max(0, memory - before.length)).fill(EDGE), ...before].map(capital).join('');
    if (beat === '01-pairs') {
      say(this.title, `TALLIES: ROW = LETTER BEFORE, COLUMN = LETTER AFTER`);
      say(this.machineNote, '');
    } else if (beat === '02-memory') {
      say(this.title, '729 LETTERS OF NEW WORDS: HEIGHT = SHARE GIVEN, RED = EMPTY DRAWER');
      this.machineNote.sprite.position.set(DRAWER[0], DRAWER[1] + 0.35, DRAWER[2]);
      const tallies = question.tallies ?? 0;
      say(
        this.machineNote,
        tallies === 0 ? `DRAWER ${touched}: EMPTY` : `DRAWER ${touched}: ${tallies.toLocaleString('en-US')} ${tallies === 1 ? 'TALLY' : 'TALLIES'}`,
        tallies === 0 ? PALETTE.alert : PALETTE.amber,
      );
    } else if (beat === '04-write') {
      // Over the shelves, where no word can run into it.
      say(this.title, frame.parts ? 'THE NETWORK WRITES' : `THE ${memory}-LETTER TABLE WRITES`, PALETTE.amber);
      say(this.machineNote, '');
    } else {
      say(this.title, `LETTERS BY THEIR 8 NUMBERS · FLAT MAP KEEPS ${Math.round((this.map?.kept ?? 0) * 100)}% OF THE SPREAD`);
      this.machineNote.sprite.position.set(TRUNK[0], TRUNK_TOP[1] + 0.3, TRUNK[1]);
      say(this.machineNote, '64 UNITS', PALETTE.cyan);
    }

    const source = { training: 'READING', new: 'A NEW WORD', written: 'WRITING', window: 'ONE LETTER CHANGED' }[question.source];
    say(this.boardNote, source, PALETTE.frame);
    const outside = beat === '05-edge';
    if (outside) {
      const turn = this.turnOf(snapshot);
      this.outsideNote.sprite.position.x = tileX(turn.cursor - OUTSIDE_PLACE);
      say(this.outsideNote, 'NO HAND', PALETTE.magenta);
    } else {
      say(this.outsideNote, '');
    }
  }

  private drawChart(frame: StageFrame): void {
    const shown = this.chart.lines.visible;
    const notes: [string, number, THREE.Color][] = [];
    const z = (surprise: number): number =>
      CHART_Z + CHART_DEPTH * (1 - (Math.max(CHART_BOTTOM, Math.min(CHART_TOP, surprise)) - CHART_BOTTOM) / (CHART_TOP - CHART_BOTTOM));
    this.chart.begin();
    if (shown) {
      const y = 0.03;
      const right = CHART_X + CHART_WIDTH;
      const bottom = CHART_Z + CHART_DEPTH;
      this.chart.line([CHART_X, y, CHART_Z], [CHART_X, y, bottom], PALETTE.frame, 0.7);
      this.chart.line([CHART_X, y, bottom], [right, y, bottom], PALETTE.frame, 0.7);
      const flat = (value: number, color: THREE.Color): void => {
        for (let i = 0; i < 24; i += 2) {
          const from = CHART_X + (CHART_WIDTH * i) / 24;
          this.chart.line([from, y, z(value)], [from + CHART_WIDTH / 24, y, z(value)], color, 0.8);
        }
      };
      flat(BLIND_SURPRISE, PALETTE.frame);
      notes.push([`BLIND ${BLIND_SURPRISE.toFixed(2)}`, BLIND_SURPRISE, PALETTE.frame]);
      if (frame.rival) {
        flat(frame.rival.value, PALETTE.phosphor);
        notes.push([`${frame.rival.label} ${frame.rival.value.toFixed(2)}`, frame.rival.value, PALETTE.phosphor]);
      }
      for (const [key, color, name] of [['train', PALETTE.cyan, 'SHOWN'], ['fresh', PALETTE.amber, 'NEW']] as const) {
        for (let i = 1; i < frame.curve.length; i++) {
          const a = frame.curve[i - 1];
          const b = frame.curve[i];
          this.chart.line([CHART_X + a.at * CHART_WIDTH, y, z(a[key])], [CHART_X + b.at * CHART_WIDTH, y, z(b[key])], color);
        }
        const last = frame.curve[frame.curve.length - 1];
        if (last) notes.push([`${name} ${last[key].toFixed(2)}`, last[key], color]);
      }
    }
    this.chart.end();
    // Labels stand at the height of their line, pushed apart where lines lie close together.
    notes.sort((a, b) => b[1] - a[1]);
    let free = -Infinity;
    this.chartNotes.forEach((note, i) => {
      const entry = notes[i];
      say(note, entry?.[0] ?? '', entry?.[2] ?? PALETTE.frame);
      if (!entry) return;
      free = Math.max(free + 0.52, z(entry[1]));
      note.sprite.position.set(CHART_X + CHART_WIDTH + 0.6, 0.05, free);
    });
  }

  // ---- Movement ----

  update(dt: number): void {
    if (!this.turn) return;
    if (this.phase < 1) this.phase = Math.min(1, this.phase + dt / (this.slow ? SLOW_TURN : FAST_TURN));
    else if (this.waiting && this.waiting.question !== this.turn.question) this.beginTurn(this.waiting, false);
    this.act(this.still ? 1 : 1 - Math.exp(-dt * (this.slow ? 7 : 14)));
  }

  /** Draws the turn at its present phase; `share` is how far gliding parts move this frame. */
  private act(share: number): void {
    const turn = this.turn;
    if (!turn) return;
    const { phase } = this;
    if (phase >= 0.5 && !this.barsSet) {
      this.setBars(turn);
      this.barsSet = true;
    }
    if (phase >= 0.92 && !this.stamped) {
      this.setBoard(turn, true);
      this.stamped = true;
    }

    const reach = part(phase, 0, 0.25);
    for (let hand = 0; hand < MAX_MEMORY; hand++) {
      const goal = tileX(turn.cursor - 1 - hand);
      this.handX[hand] = this.handFrom[hand] + (goal - this.handFrom[hand]) * reach;
    }
    this.strands.begin();
    for (let i = 0; i < PULSES; i++) this.pulses.hide(i);
    this.pulse = 0;
    this.drawHands(turn, reach);
    this.drawStamp(turn);
    this.strands.end();

    for (const boxes of [this.dots, this.bars, this.ghosts, this.joints, this.field, this.rods, this.rail, this.trunk]) boxes.glide(share);
    this.pulses.glide(1);
    for (const made of this.mapLabels) {
      const goal = made.sprite.userData.goal as Point | undefined;
      if (goal) made.sprite.position.lerp(new THREE.Vector3(...goal), share);
    }
    this.slideNewestWord(part(phase, 0.55, 1));
  }

  private pulse = 0;

  private sendPulse(from: Point, via: Point, to: Point, t: number, color: THREE.Color): void {
    if (t <= 0 || t >= 1 || this.pulse >= PULSES) return;
    this.pulses.aim(this.pulse++, bend(from, via, to, t), [0.07, 0.07, 0.07], color);
  }

  private drawHands(turn: Turn, reach: number): void {
    const { phase } = this;
    const { question, letters, cursor, memory } = turn;
    const frame = this.frame!;
    const travel = part(phase, 0.25, 0.5);
    const lift = Math.sin(Math.PI * reach) * 0.25;
    const byNetwork = frame.parts !== null;
    const drawerColor = question.tallies === 0 ? PALETTE.alert : PALETTE.amber;
    for (let hand = 0; hand < MAX_MEMORY; hand++) {
      if (hand >= memory) {
        this.joints.hide(hand);
        continue;
      }
      const tile = cursor - 1 - hand;
      const token = letters[letters.length - 1 - hand] ?? EDGE;
      const wrist: Point = [this.handX[hand], JOINT_Y + lift + (hand % 2) * 0.16, BOARD_MID_Z - 0.1];
      this.joints.aim(hand, [wrist[0], wrist[1] - 0.05, wrist[2]], [0.11, 0.11, 0.11], WHITE);
      this.joints.place(hand);
      touchPoints(token, FINGERS).forEach(([column, row]) => {
        const down = this.dotAt(tile, column, row);
        const shifted: Point = [down[0] + this.handX[hand] - tileX(tile), 0.07 + lift * 1.5, down[2]];
        const knuckle = mix(wrist, shifted, 0.45);
        this.strands.line(wrist, [knuckle[0], knuckle[1] + 0.12, knuckle[2]], PALETTE.phosphor, 0.75);
        this.strands.line([knuckle[0], knuckle[1] + 0.12, knuckle[2]], shifted, PALETTE.phosphor, 0.75);
      });
      if (byNetwork) this.drawNetworkArm(turn, hand, token, wrist, travel);
      else {
        const to = turn.beat === '01-pairs' ? ([BOARD_X - 0.05, 0.25, rowZ(token)] as Point) : drawerAt(turn.beat);
        const via: Point = turn.beat === '01-pairs' ? [BOARD_X - 0.9, 2.2, (wrist[2] + to[2]) / 2] : [(wrist[0] + to[0]) / 2, 2.4, 1.9];
        this.strands.curve(wrist, via, to, drawerColor, 0.9);
        this.sendPulse(wrist, via, to, travel, WHITE);
      }
    }
    if (byNetwork) this.drawTrunk(turn);
    else this.drawTableAnswer(turn, drawerColor);
  }

  /** From a row of tallies, or one drawer, to the 27 bars. */
  private drawTableAnswer(turn: Turn, color: THREE.Color): void {
    const { question, letters, beat } = turn;
    const grow = part(this.phase, 0.4, 0.62);
    const row = letters[letters.length - 1] ?? EDGE;
    const drawer = drawerAt(beat);
    if (beat === '01-pairs') this.joints.hide(MAX_MEMORY);
    else {
      this.joints.aim(MAX_MEMORY, [drawer[0], drawer[1] - 0.1, drawer[2]], [0.5, 0.2, 0.3], color, 0.9);
      this.joints.place(MAX_MEMORY);
    }
    const strongest = Math.max(...question.shares);
    for (let letter = 0; letter < LETTER_COUNT; letter++) {
      const light = 0.1 + 0.8 * (question.shares[letter] / strongest);
      const from: Point = beat === '01-pairs' ? this.field.top(row * LETTER_COUNT + letter) : drawer;
      const to = this.bars.top(letter);
      const via: Point = [(from[0] + to[0]) / 2, Math.max(from[1], to[1]) + (beat === '01-pairs' ? 0.5 : 0), (from[2] + to[2]) / 2];
      this.strands.curve(from, via, to, color, light, grow, 8);
    }
  }

  /** A touched letter's eight numbers slide from its place on the map to this hand's part of the rail. */
  private drawNetworkArm(turn: Turn, hand: number, token: number, wrist: Point, travel: number): void {
    const frame = this.frame!;
    const inputs = frame.parts!.inputs;
    const slot = MAX_MEMORY - 1 - hand;
    const railX = tileX(turn.cursor - 1 - hand);
    const fromMap = turn.beat !== '04-write';
    const railAt: Point = [railX, 0.35, RAIL_Z];
    const via: Point = [railX, 2.3, 1.75];
    this.strands.curve(wrist, via, railAt, PALETTE.phosphor, 0.55);
    if (fromMap) {
      const label = this.mapLabels[token].sprite.position;
      const tray: Point = [label.x, 0.2, label.z - 0.1];
      const over: Point = [(tray[0] + railX) / 2, 0.9, (tray[2] + RAIL_Z) / 2];
      this.strands.curve(tray, over, railAt, PALETTE.amber, 0.9, travel);
      this.sendPulse(tray, over, railAt, travel, WHITE);
    }
    for (let i = 0; i < LETTER_NUMBERS; i++) {
      const value = inputs[slot * LETTER_NUMBERS + i];
      const box = slot * LETTER_NUMBERS + i;
      const height = (0.03 + Math.min(3, Math.abs(value)) * 0.16) * (this.slow ? travel : 1);
      this.rail.aim(
        box,
        [railX + (i - (LETTER_NUMBERS - 1) / 2) * ROD, 0.02, RAIL_Z],
        [ROD * 0.75, height, 0.08],
        value >= 0 ? PALETTE.cyan : PALETTE.magenta,
      );
    }
  }

  private drawTrunk(turn: Turn): void {
    const frame = this.frame!;
    const { hidden } = frame.parts!;
    const { shares } = turn.question;
    const sum = part(this.phase, 0.35, 0.55);
    const out = part(this.phase, 0.45, 0.65);
    this.joints.hide(MAX_MEMORY);
    for (let slot = 0; slot < MAX_MEMORY; slot++) {
      const railX = tileX(turn.cursor - MAX_MEMORY + slot);
      for (let i = 0; i < LETTER_NUMBERS; i++) {
        const from: Point = [railX + (i - 3.5) * ROD, 0.25, RAIL_Z];
        const unit = (slot * LETTER_NUMBERS + i) % HIDDEN_UNITS;
        const to = this.unitAt(unit);
        const via: Point = [(from[0] + to[0]) / 2, 0.15, (from[2] + to[2]) / 2];
        this.strands.curve(from, via, to, PALETTE.cyan, 0.3, sum, 6);
        if (i === slot) this.sendPulse(from, via, to, sum, PALETTE.cyan);
      }
    }
    // The units in order, as one thread up the trunk.
    for (let unit = 1; unit < HIDDEN_UNITS; unit++) {
      const value = (Math.abs(hidden[unit]) + Math.abs(hidden[unit - 1])) / 2;
      this.strands.line(this.unitAt(unit - 1), this.unitAt(unit), PALETTE.cyan, 0.15 + 0.45 * value);
    }
    this.strands.line(this.unitAt(HIDDEN_UNITS - 1), TRUNK_TOP, PALETTE.cyan, 0.6);
    const strongest = Math.max(...shares);
    for (let letter = 0; letter < LETTER_COUNT; letter++) {
      const to = this.bars.top(letter);
      const via: Point = [(TRUNK_TOP[0] + to[0]) / 2, TRUNK_TOP[1] + 0.3, (TRUNK_TOP[2] + to[2]) / 2];
      this.strands.curve(TRUNK_TOP, via, to, PALETTE.amber, 0.08 + 0.8 * (shares[letter] / strongest), out, 10);
    }
  }

  /** The arm that carries the letter that came from its bar down to the board. */
  private drawStamp(turn: Turn): void {
    const go = part(this.phase, 0.66, 0.92);
    if (go <= 0) {
      this.joints.hide(MAX_MEMORY + 1);
      return;
    }
    const color = this.stampColor(turn);
    const from = this.bars.top(turn.question.next);
    const to: Point = [tileX(turn.cursor), 0.1, BOARD_MID_Z];
    const via: Point = [(from[0] + to[0]) / 2, from[1] + 0.9, (from[2] + to[2]) / 2];
    this.strands.curve(from, via, to, color, 1, go, 16);
    const tip = bend(from, via, to, go);
    this.joints.aim(MAX_MEMORY + 1, [tip[0], tip[1] - 0.05, tip[2]], [0.13, 0.13, 0.13], color);
    this.joints.place(MAX_MEMORY + 1);
  }

  /** The word just finished slides from the board to the top of its shelf. */
  private slideNewestWord(t: number): void {
    SHELVES.forEach((kind, i) => {
      const { position } = this.shelfWords[i * SHELF_ROWS].sprite;
      const from: Point = kind === this.newestShelf ? [tileX(7), 0.4, BOARD_MID_Z] : [SHELF_X[i], 0.05, SHELF_Z];
      position.set(...mix(from, [SHELF_X[i], 0.05, SHELF_Z], t));
    });
  }

  // ---- For tests, and the scene ----

  /** What is on the stage now, in the stage's own terms. */
  get shown(): {
    readonly hands: number;
    readonly barHeights: readonly number[];
    readonly emptyCells: number;
    readonly parts: readonly string[];
    readonly turning: boolean;
  } {
    const sizes = this.field.mesh.instanceColor!.array;
    let emptyCells = 0;
    for (let i = 0; i < FIELD_CELLS; i++) if (sizes[i * 3] > 0.5 && sizes[i * 3 + 1] < 0.4) emptyCells++;
    return {
      hands: this.turn?.memory ?? 0,
      barHeights: Array.from({ length: LETTER_COUNT }, (_, i) => this.bars.goalTop(i)[1] - 0.02),
      emptyCells,
      parts: [this.field, this.rods, this.rail, this.trunk, this.ghosts].filter((b) => b.mesh.visible).map((b) => b.mesh.name),
      turning: this.phase < 1,
    };
  }

  dispose(): void {
    disposeObject(this.root);
  }
}
