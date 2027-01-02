import type { ViewPreset, VisualizationSceneHandle } from '../../scene';
import type {
  ChapterHost,
  ChapterModule,
  ChapterTelemetry,
  FocusPoint,
  LiveHint,
} from '../chapterModule';
import type { Chapter06BeatId, ChapterBeatSpec } from '../types';
import { bestTable, languageHint } from './languageHints';
import {
  LanguageEngine,
  OUTSIDE_PLACE,
  WORDS_TO_WRITE,
  WRITERS,
  type LanguageSnapshot,
  type Question,
  type Writer,
} from './languageEngine';
import { CHAPTER_06_BEATS } from './languageModelsBeats';
import { MachineView, type StageFrame } from './machineView';
import { EDGE, letterName, letterToken, MAX_MEMORY, type WordKind } from './words';

const READ_INTERVAL_SEC = 0.05;
const TRAIN_INTERVAL_SEC = 0.03;
const WRITE_INTERVAL_SEC = 0.1;
const TRY_INTERVAL_SEC = 0.25;
/** A word written by STEP goes down a letter at a time, this far apart. */
const LETTER_INTERVAL_SEC = 0.6;

const WRITER_NAMES: Readonly<Record<Writer, string>> = {
  count1: 'TABLE · 1 LETTER',
  count3: 'TABLE · 3 LETTERS',
  count5: 'TABLE · 5 LETTERS',
  network: 'NETWORK',
};

const percent = (value: number): string => `${Math.round(value * 100)}%`;
const capital = (token: number): string => letterName(token).toUpperCase();

/** What `window.__VML_CHAPTER__.languageState` reports: the chapter's numbers, for tests. */
export interface LanguageChapterState {
  readonly memory: number;
  readonly read: number;
  readonly newWordSurprise: number | null;
  readonly networkStep: number;
  readonly networkSurprise: number;
  readonly writer: Writer;
  readonly written: Readonly<Record<WordKind, number>>;
  readonly board: string;
  readonly place: number;
  readonly tried: number;
  readonly moved: number;
  readonly hands: number;
}

/**
 * Chapter 06: language models on letters, from a table of pairs to a small network, and up to
 * the edge of what a fixed memory can do. One engine, one machine on the stage, five beats.
 */
export class LanguageModelsChapter implements ChapterModule {
  readonly id = '06';
  readonly beats: readonly ChapterBeatSpec[] = CHAPTER_06_BEATS;

  private readonly host: ChapterHost;
  private readonly engine: LanguageEngine;
  private view: MachineView | null = null;
  private snapshot: LanguageSnapshot | null = null;
  /** The next publish follows a step pressed by hand, and is played slowly. */
  private byHand = false;
  /** Letters of a word still to go down, when STEP wrote it. */
  private replay: Question[] = [];
  private replayClock = 0;
  private readonly memoriesSeen = new Set<number>();
  private readonly done = new Set<Chapter06BeatId>();

  constructor(host: ChapterHost) {
    this.host = host;
    this.engine = new LanguageEngine(host.baseSeed);
  }

  private get active(): boolean {
    return this.host.activeChapterId === this.id;
  }

  private get beat(): Chapter06BeatId {
    const id = this.host.beatId as Chapter06BeatId;
    return CHAPTER_06_BEATS.some((beat) => beat.id === id) ? id : '01-pairs';
  }

  get step(): number {
    return this.engine.step;
  }

  /** Share of the letter on the board that the model gave to what came. */
  get accuracy(): number {
    const question = this.snapshot?.question;
    return question ? question.shares[question.next] : 0;
  }

  get errorCount(): number {
    return 0;
  }

  /** Surprise on new words for the model on screen. */
  get loss(): number {
    const s = this.snapshot;
    if (!s) return 0;
    if (s.beat === '01-pairs' || s.beat === '02-memory') return s.tables[s.memory - 1]?.fresh ?? 0;
    return s.networkFresh;
  }

  get languageState(): LanguageChapterState {
    const s = this.snapshot ?? this.engine.snapshot();
    return {
      memory: s.memory,
      read: s.read,
      newWordSurprise: s.tables[s.memory - 1]?.fresh ?? null,
      networkStep: s.networkStep,
      networkSurprise: s.networkFresh,
      writer: s.writer,
      written: s.written,
      board: s.question.letters.map(letterName).join(''),
      place: s.place,
      tried: s.tried,
      moved: s.moved,
      hands: this.view?.shown.hands ?? 0,
    };
  }

  mount(): VisualizationSceneHandle {
    this.view = new MachineView();
    return this.view;
  }

  unmount(): void {
    this.view = null;
    this.replay = [];
  }

  /** Every beat opens waiting for the reader, with whatever the models have learned so far. */
  applyBeat(): void {
    this.host.running = false;
    this.host.explainTip.hide();
    this.replay = [];
    this.byHand = false;
    this.engine.open(this.beat);
  }

  settlePaused(): void {
    this.view?.settle();
  }

  trainStep(): void {
    this.replay = [];
    this.engine.advance(!this.host.running);
  }

  afterManualStep(): void {
    this.byHand = true;
  }

  stepIntervalSec(): number {
    if (this.beat === '03-learned' || this.engine.needsTraining) return TRAIN_INTERVAL_SEC;
    if (this.beat === '04-write') return WRITE_INTERVAL_SEC;
    return this.beat === '05-edge' ? TRY_INTERVAL_SEC : READ_INTERVAL_SEC;
  }

  restartIfFinished(): boolean {
    this.replay = [];
    if (!this.engine.finished) return false;
    this.engine.reset();
    return true;
  }

  reset(): void {
    this.replay = [];
    this.engine.reset();
    this.host.running = false;
  }

  shouldAutoHalt(): boolean {
    return this.engine.finished;
  }

  /** Puts a word written by STEP on the board a letter at a time. */
  tick(dt: number): void {
    if (this.replay.length === 0) return;
    this.replayClock += dt;
    if (this.replayClock < LETTER_INTERVAL_SEC) return;
    this.replayClock = 0;
    this.replay.shift();
    // With the last letter down, the word goes on its shelf and into the counts.
    if (this.replay.length === 0) this.host.publish();
    else this.draw(this.snapshot!, false);
  }

  publish(): ChapterTelemetry {
    let s = this.engine.snapshot();
    const byHand = this.byHand;
    this.byHand = false;
    if (byHand && s.beat === '04-write' && s.lastWord && !this.engine.needsTraining) this.startReplay(s);
    // A word still being put down is not counted or shelved yet.
    if (this.replay.length > 0 && s.lastWord) {
      const { kind } = s.lastWord;
      s = { ...s, written: { ...s.written, [kind]: s.written[kind] - 1 } };
    }
    this.snapshot = s;
    this.draw(s, byHand && this.replay.length === 0);
    this.writeReadouts(s);

    if (s.beat === '02-memory' && s.readingDone) this.memoriesSeen.add(s.memory);
    if (this.taskDone(s)) this.done.add(s.beat);
    return { ...this.metric(s), step: this.step, readyForNext: this.done.has(s.beat) };
  }

  private taskDone(s: LanguageSnapshot): boolean {
    switch (s.beat) {
      case '01-pairs':
        return s.readingDone;
      case '02-memory':
        return this.memoriesSeen.size >= 2;
      case '03-learned':
        return s.networkDone;
      case '04-write':
        return this.engine.finished;
      case '05-edge':
        return this.engine.finished && s.place === OUTSIDE_PLACE;
    }
  }

  private metric(s: LanguageSnapshot): Pick<ChapterTelemetry, 'metricLabel' | 'metricText' | 'solved'> {
    if (s.beat === '04-write' && !this.engine.needsTraining) {
      const total = s.written.copied + s.written.real + s.written.invented;
      return { metricLabel: 'WORDS', metricText: `${total} / ${WORDS_TO_WRITE}`, solved: this.engine.finished };
    }
    if (s.beat === '05-edge' && !this.engine.needsTraining) {
      return { metricLabel: 'MOST A BAR MOVED', metricText: percent(s.moved), solved: s.sweepDone };
    }
    const value = s.beat === '01-pairs' || s.beat === '02-memory' ? s.tables[s.memory - 1]?.fresh : s.networkFresh;
    return {
      metricLabel: 'SURPRISE ON NEW WORDS',
      metricText: value === undefined ? '--' : value.toFixed(2),
      solved: s.beat === '01-pairs' || s.beat === '02-memory' ? s.readingDone : s.networkDone,
    };
  }

  private startReplay(s: LanguageSnapshot): void {
    const { word, shares } = s.lastWord!;
    const letters = [...word].map(letterToken);
    this.replay = shares.map((share, i) => ({
      source: 'written',
      letters: letters.slice(0, i),
      shares: share,
      guess: share.indexOf(Math.max(...share)),
      next: letters[i] ?? EDGE,
      tallies: null,
    }));
    this.replayClock = 0;
  }

  private draw(s: LanguageSnapshot, slow: boolean): void {
    if (!this.view) return;
    const { engine } = this;
    const question = this.replay[0] ?? s.question;
    const counting = s.beat === '01-pairs' || s.beat === '02-memory';
    const byNetwork = !counting && (s.beat !== '04-write' || s.writer === 'network');
    const best = bestTable(s.finished);
    let shelf: StageFrame['shelf'] = s.beat === '04-write' ? engine.shelf : null;
    if (shelf && this.replay.length > 0 && s.lastWord) {
      shelf = { ...shelf, [s.lastWord.kind]: shelf[s.lastWord.kind].slice(1) };
    }
    this.view.apply(
      {
        snapshot: { ...s, question },
        field: s.beat === '01-pairs' ? engine.pairTallies() : s.beat === '02-memory' ? engine.freshField() : null,
        parts: byNetwork ? engine.networkParts(question.letters) : null,
        curve: counting ? engine.readingCurves[s.memory - 1] : engine.networkCurve,
        rival: s.beat === '03-learned' && best ? { value: best.fresh, label: `BEST TABLE` } : null,
        before: s.beat === '05-edge' ? engine.windowBefore : null,
        shelf,
      },
      slow,
    );
  }

  liveHint(): LiveHint | null {
    if (this.replay.length > 0) {
      return { text: 'Writing one word: each letter is drawn by its share, then the hands move along.', tone: 'info' };
    }
    return this.snapshot ? languageHint(this.snapshot) : null;
  }

  // ---- Dock ----

  private writeReadouts(s: LanguageSnapshot): void {
    for (const [name, text] of Object.entries(this.readouts(s))) {
      const el = this.host.controlsEl.querySelector<HTMLElement>(`[data-ch-field="${name}"]`);
      if (el) el.textContent = text;
    }
  }

  private readouts(s: LanguageSnapshot): Readonly<Record<string, string>> {
    const table = s.tables[s.memory - 1];
    const number = (value: number | undefined): string => (value === undefined ? '--' : value.toFixed(2));
    switch (s.beat) {
      case '01-pairs':
        return { lmTop: this.topLetters(s) };
      case '02-memory':
        return {
          lmShown: `WORDS IT READ ${number(table?.train)}`,
          lmNew: `NEW WORDS ${number(table?.fresh)}`,
          lmEmpty: `EMPTY ${table ? `${(table.empty * 100).toFixed(1)}%` : '--'}`,
        };
      case '03-learned':
        return {
          lmShown: `WORDS IT READ ${number(s.networkTrain)}`,
          lmNew: `NEW WORDS ${number(s.networkFresh)}`,
          lmSample: s.networkScoredFully ? 'ALL LETTERS' : 'A SAMPLE',
        };
      case '04-write':
        return {
          lmCopied: `COPIED ${s.written.copied}`,
          lmReal: `REAL ${s.written.real}`,
          lmInvented: `INVENTED ${s.written.invented}`,
        };
      case '05-edge':
        return {
          lmTop: this.topLetters(s),
          lmMoved: `MOST A BAR MOVED ${percent(s.moved)}`,
        };
    }
  }

  /** The three letters with the largest shares for what is on the board. */
  private topLetters(s: LanguageSnapshot): string {
    const { shares, letters } = s.question;
    const best = Array.from(shares, (share, letter) => ({ share, letter }))
      .sort((a, b) => b.share - a.share)
      .slice(0, 3)
      .map(({ share, letter }) => `${capital(letter)} ${percent(share)}`)
      .join(' · ');
    const touched = Array.from({ length: s.memory }, (_, i) => letters[letters.length - s.memory + i] ?? EDGE);
    return `AFTER ${touched.map(capital).join('')}: ${best}`;
  }

  renderControls(): string {
    const s = this.snapshot ?? this.engine.snapshot();
    const values = this.readouts(s);
    const row = (label: string, body: string): string =>
      `<div class="toy-row"><span class="toy-label">${label}</span>${body}</div>`;
    const readout = (name: string, live = false): string =>
      `<span class="toy-score${live ? ' is-live' : ''}" data-ch-field="${name}">${values[name]}</span>`;
    const button = (key: string, value: string | number, text: string, active = false): string =>
      `<button type="button" data-ch-lm-${key}="${value}" class="${active ? 'active' : ''}">${text}</button>`;

    switch (s.beat) {
      case '01-pairs':
        return row('GUESS', readout('lmTop', true));
      case '02-memory':
        return (
          row(
            'MEMORY',
            [1, 2, 3, 4, 5].map((n) => button('memory', n, n === 1 ? '1 LETTER' : String(n), s.memory === n)).join('') +
              button('ask', 1, 'NEXT QUESTION ▸'),
          ) + row('SURPRISE', readout('lmShown') + readout('lmNew', true) + readout('lmEmpty'))
        );
      case '03-learned':
        return (
          row('START', button('start', 1, 'NEW RANDOM START')) +
          row('SURPRISE', readout('lmShown') + readout('lmNew', true) + readout('lmSample'))
        );
      case '04-write':
        return (
          row('WRITER', WRITERS.map((writer) => button('writer', writer, WRITER_NAMES[writer], s.writer === writer)).join('')) +
          row('SHELVES', readout('lmCopied') + readout('lmReal', true) + readout('lmInvented'))
        );
      case '05-edge': {
        const places = Array.from({ length: OUTSIDE_PLACE }, (_, i) => OUTSIDE_PLACE - i);
        const names = ['R', 'I', 'S', 'O', 'N', 'E'];
        return (
          row(
            'CHANGE',
            places
              .map((place, i) => button('place', place, place > MAX_MEMORY ? `${names[i]} · NO HAND` : names[i], s.place === place))
              .join(''),
          ) + row('SHARES', readout('lmTop', true) + readout('lmMoved'))
        );
      }
    }
  }

  is3DBeat(): boolean {
    return true;
  }

  focusFor(preset: ViewPreset): FocusPoint {
    if (preset === 'top') return [0.1, 0.1, 1, 1.4];
    if (preset === 'front') return [0.2, 1.3, 0, 1.6];
    if (preset === 'side') return [0, 1.3, 0.6, 1.6];
    return [-0.83, 0.9, 1.28, 1.75];
  }

  handleClick(button: HTMLButtonElement): boolean {
    const { chLmMemory, chLmAsk, chLmStart, chLmWriter, chLmPlace } = button.dataset;
    if (chLmMemory !== undefined) this.setMemory(Number(chLmMemory));
    else if (chLmAsk !== undefined) this.askNext();
    else if (chLmStart !== undefined) this.newRandomStart();
    else if (chLmWriter !== undefined) this.setWriter(chLmWriter as Writer);
    else if (chLmPlace !== undefined) this.setPlace(Number(chLmPlace));
    else return false;
    return true;
  }

  handleInput(): void {}

  // ---- What the controls and the handle do. Each one waits for its own beat. ----

  private change(beat: Chapter06BeatId, slow: boolean, act: () => void): void {
    if (!this.active || this.beat !== beat) return;
    this.replay = [];
    act();
    this.byHand = slow && !this.host.running;
    this.host.publish();
    this.host.renderControls();
  }

  setMemory(memory: number): void {
    this.change('02-memory', true, () => this.engine.setMemory(memory));
  }

  askNext(): void {
    this.change('02-memory', true, () => this.engine.askNext());
  }

  newRandomStart(): void {
    this.change('03-learned', false, () => {
      this.host.running = false;
      this.host.syncPlayback();
      this.engine.newRandomStart();
    });
  }

  setWriter(writer: Writer): void {
    if (!WRITERS.includes(writer)) return;
    this.change('04-write', false, () => {
      this.host.running = false;
      this.host.syncPlayback();
      this.engine.setWriter(writer);
    });
  }

  setPlace(place: number): void {
    this.change('05-edge', false, () => {
      this.host.running = false;
      this.host.syncPlayback();
      this.engine.setPlace(place);
    });
  }
}
