import * as THREE from 'three';
import type { ViewPreset, VisualizationSceneHandle } from '../scene';
import type { ChapterHost, ChapterModule, ChapterTelemetry, FocusPoint, LiveHint } from './chapterModule';
import type { ChapterBeatSpec, ChapterId } from './types';

/**
 * Stands in for a chapter whose code has not arrived. The card already shows the beat's text,
 * so the reader can start reading; the stage is empty, the hint says why, and PREV, NEXT and
 * the tabs work as usual.
 */
export class PendingChapter implements ChapterModule {
  readonly id: ChapterId;
  readonly beats: readonly ChapterBeatSpec[];
  readonly step = 0;
  readonly accuracy = 0;
  readonly errorCount = 0;
  readonly loss = 0;
  failed = false;

  private readonly host: ChapterHost;
  private readonly reload: () => void;

  constructor(
    host: ChapterHost,
    id: ChapterId,
    beats: readonly ChapterBeatSpec[],
    reload: () => void = () => window.location.reload(),
  ) {
    this.host = host;
    this.id = id;
    this.beats = beats;
    this.reload = reload;
  }

  mount(): VisualizationSceneHandle {
    const root = new THREE.Group();
    root.name = 'pending-chapter';
    return { kind: 'point-cloud', root, update() {}, dispose() {} };
  }

  unmount(): void {}

  applyBeat(): void {
    this.host.running = false;
  }

  trainStep(): void {}

  stepIntervalSec(): number {
    return 1;
  }

  restartIfFinished(): boolean {
    return false;
  }

  reset(): void {}

  /** There is nothing to run yet, so RUN goes back to rest at the first step. */
  shouldAutoHalt(): boolean {
    return true;
  }

  publish(): ChapterTelemetry {
    // NEXT stays lit as on any beat that cannot be finished: a lost connection must not trap the reader.
    return { step: 0, metricLabel: 'STAGE', metricText: '--', solved: false, readyForNext: this.failed };
  }

  liveHint(): LiveHint {
    return this.failed
      ? {
          text: `The stage of Chapter ${this.id} did not arrive. The connection may have dropped, or the site may have been updated since this page was opened.`,
          tone: 'warn',
        }
      : { text: `Loading the stage of Chapter ${this.id}…`, tone: 'info' };
  }

  renderControls(): string {
    return this.failed
      ? '<div class="toy-row"><span class="toy-label">STAGE</span><button type="button" data-ch-pending="reload">RELOAD THE PAGE</button></div>'
      : '';
  }

  is3DBeat(): boolean {
    return false;
  }

  focusFor(_preset: ViewPreset): FocusPoint {
    return [0, 0, 0, 1];
  }

  handleClick(button: HTMLButtonElement): boolean {
    if (button.dataset.chPending !== 'reload') return false;
    this.reload();
    return true;
  }

  handleInput(): void {}
}
