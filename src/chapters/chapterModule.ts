import type { ViewPreset, VisualizationSceneHandle } from '../scene';
import type { ExplainTip } from './explainTip';
import type { ChapterBeatId, ChapterBeatSpec, ChapterId } from './types';

/** What the dock's readouts and the card's NEXT button show after a snapshot is published. */
export interface ChapterTelemetry {
  readonly step: number;
  /** Name of the dock's metric readout, e.g. `ACC` or `LOSS`. */
  readonly metricLabel: string;
  readonly metricText: string;
  /** Lights the metric readout up. */
  readonly solved: boolean;
  /** Lights NEXT up: the reader has now seen what this beat is there to show. */
  readonly readyForNext: boolean;
}

/** One line of live commentary under the card's text. */
export interface LiveHint {
  readonly text: string;
  readonly tone: 'info' | 'warn' | 'good';
}

/** Camera target for a view preset: a point and a zoom factor. */
export type FocusPoint = readonly [x: number, y: number, z: number, zoom: number];

/**
 * What a chapter may ask of the `ChapterController` that hosts it. A chapter owns its engine,
 * its 3D view and its own controls; everything shared (the card, the dock, playback) it
 * reaches through here.
 */
export interface ChapterHost {
  readonly baseSeed: number;
  readonly activeChapterId: ChapterId;
  /** The beat on screen. Only meaningful to a chapter while it is the active one. */
  readonly beatId: ChapterBeatId;
  /** The dock region a chapter fills through `renderControls`. */
  readonly controlsEl: HTMLElement;
  readonly explainTip: ExplainTip;
  /** Whether the engine is being stepped by the frame loop. */
  running: boolean;
  /** Engine state changed: publish a fresh snapshot to the view, the readouts and the hint. */
  publish(): void;
  /** The set or state of the chapter's controls changed: draw them again. */
  renderControls(): void;
  /** `running` changed: update the RUN / HALT button. */
  syncPlayback(): void;
}

/**
 * One chapter of the Monograph. `ChapterController` drives the active chapter through this
 * interface and knows nothing else about it, so adding a chapter means adding a module and
 * listing it in `registry.ts`.
 */
export interface ChapterModule {
  readonly id: ChapterId;
  readonly beats: readonly ChapterBeatSpec[];

  /** Live training step, and the headline numbers of the last published snapshot. */
  readonly step: number;
  readonly accuracy: number;
  readonly errorCount: number;
  readonly loss: number;

  /** Builds the chapter's 3D view. Called each time the chapter becomes the active one. */
  mount(): VisualizationSceneHandle;
  /** Drops the view. The engine and its state are kept for the next visit. */
  unmount(): void;

  /** Configures engine and view for the beat on screen and sets `host.running`. */
  applyBeat(opts: { readonly immediate: boolean }): void;
  /** Skips any entry animation when the chapter is opened paused (deep links, tests). */
  settlePaused?(): void;

  /** One training step. */
  trainStep(): void;
  /** Extra feedback for a step the reader asked for by hand. */
  afterManualStep?(): void;
  /** Seconds between automatic steps while running. */
  stepIntervalSec(): number;
  /** RUN on a finished run starts it over. Returns whether it did. */
  restartIfFinished(): boolean;
  /** Resets the engine and sets `host.running` for the beat on screen. */
  reset(): void;
  /** Whether the run just reached an end state and should stop by itself. */
  shouldAutoHalt(): boolean;
  /** Per-frame animation that is not a training step. */
  tick?(dt: number): void;

  /** Takes a fresh snapshot, hands it to the view and reports what the shared readouts show. */
  publish(): ChapterTelemetry;
  liveHint(): LiveHint | null;
  /** HTML for the dock's chapter-specific controls on the beat on screen. */
  renderControls(): string;
  /** Whether the beat on screen is worth orbiting: offers all four camera presets and ORBIT. */
  is3DBeat(): boolean;
  focusFor(preset: ViewPreset): FocusPoint;

  /** Handles a click on one of the chapter's own controls. Returns whether it was one. */
  handleClick(button: HTMLButtonElement): boolean;
  /** Handles input on one of the chapter's own sliders. */
  handleInput(input: HTMLInputElement): void;

  /** Highlights the stage object a tooltip is about, or clears the highlight. */
  setEmphasis?(sceneKey: string | null): void;
  /** Flat (0) to full relief (1), for chapters whose stage can unfold from 2D into 3D. */
  getMorph?(): number;
  setMorph?(value: number, immediate: boolean): void;
}

/** Writes a morph value into the 2D/3D slider and its readout, if the dock is showing them. */
export function syncMorphSlider(controlsEl: HTMLElement, value: number): void {
  const slider = controlsEl.querySelector<HTMLInputElement>('input[data-ch-input="foldMorph"]');
  const out = controlsEl.querySelector<HTMLElement>('output[data-ch-field="foldOut"]');
  if (slider && document.activeElement !== slider) {
    slider.value = value.toFixed(2);
  }
  if (out) {
    out.textContent = `${Math.round(value * 100)}%`;
  }
}
