import * as THREE from 'three';
import type { ViewPreset, VisualizationSceneHandle } from '../scene';
import type {
  ChapterHost,
  ChapterModule,
  ChapterTelemetry,
  FocusPoint,
  LiveHint,
} from './chapterModule';
import type { ChapterBeatId, ChapterBeatSpec, ChapterId } from './types';

/**
 * Several stage views mounted as one: only the view of the beat on screen is visible, updated
 * and offered the pointer. All of them are disposed together.
 */
export class StageSwitch implements VisualizationSceneHandle {
  readonly kind = 'point-cloud' as const;
  readonly root = new THREE.Group();
  private readonly views: readonly VisualizationSceneHandle[];
  private active = 0;

  constructor(views: readonly VisualizationSceneHandle[]) {
    this.views = views;
    this.root.name = 'stage-switch';
    for (const view of views) this.root.add(view.root);
    this.show(0);
  }

  get activeIndex(): number {
    return this.active;
  }

  show(index: number): void {
    this.active = index;
    this.views.forEach((view, i) => {
      view.root.visible = i === index;
    });
  }

  private get current(): VisualizationSceneHandle {
    return this.views[this.active];
  }

  update(dt: number): void {
    this.current.update(dt);
  }

  clearTransient(): void {
    this.current.clearTransient?.();
  }

  pickHandle(ray: THREE.Ray): string | null {
    return this.current.pickHandle?.(ray) ?? null;
  }

  setHoveredHandle(handleId: string | null): void {
    this.current.setHoveredHandle?.(handleId);
  }

  dragHandle(handleId: string, ray: THREE.Ray): void {
    this.current.dragHandle?.(handleId, ray);
  }

  endDragHandle(handleId: string): void {
    this.current.endDragHandle?.(handleId);
  }

  pickInspectable(ray: THREE.Ray): string | null {
    return this.current.pickInspectable?.(ray) ?? null;
  }

  onInspectableHover(id: string | null, clientX: number, clientY: number): void {
    this.current.onInspectableHover?.(id, clientX, clientY);
  }

  onInspectableClick(id: string | null, clientX: number, clientY: number): void {
    this.current.onInspectableClick?.(id, clientX, clientY);
  }

  dispose(): void {
    for (const view of this.views) view.dispose();
    this.root.removeFromParent();
  }
}

/**
 * A chapter whose beats are not all staged by the same module. Every call goes to the module
 * that owns the beat on screen: `main` unless the beat is listed in `guests`.
 *
 * It lets a beat with its own engine and view (Chapter 01's photographs) join a chapter
 * without the chapter's existing module having to know about it.
 */
export class BeatRoutedChapter implements ChapterModule {
  readonly id: ChapterId;
  readonly beats: readonly ChapterBeatSpec[];
  private readonly host: ChapterHost;
  private readonly main: ChapterModule;
  private readonly guests: ReadonlyMap<ChapterBeatId, ChapterModule>;
  private readonly modules: readonly ChapterModule[];
  private stage: StageSwitch | null = null;

  constructor(
    host: ChapterHost,
    beats: readonly ChapterBeatSpec[],
    main: ChapterModule,
    guests: ReadonlyMap<ChapterBeatId, ChapterModule>,
  ) {
    this.host = host;
    this.id = main.id;
    this.beats = beats;
    this.main = main;
    this.guests = guests;
    this.modules = [main, ...new Set(guests.values())];
  }

  private get current(): ChapterModule {
    return this.guests.get(this.host.beatId) ?? this.main;
  }

  get step(): number {
    return this.current.step;
  }

  get accuracy(): number {
    return this.current.accuracy;
  }

  get errorCount(): number {
    return this.current.errorCount;
  }

  get loss(): number {
    return this.current.loss;
  }

  mount(): VisualizationSceneHandle {
    this.stage = new StageSwitch(this.modules.map((module) => module.mount()));
    this.syncStage();
    return this.stage;
  }

  unmount(): void {
    for (const module of this.modules) module.unmount();
    this.stage = null;
  }

  applyBeat(opts: { readonly immediate: boolean }): void {
    this.syncStage();
    this.current.applyBeat(opts);
  }

  settlePaused(): void {
    this.current.settlePaused?.();
  }

  trainStep(): void {
    this.current.trainStep();
  }

  afterManualStep(): void {
    this.current.afterManualStep?.();
  }

  stepIntervalSec(): number {
    return this.current.stepIntervalSec();
  }

  restartIfFinished(): boolean {
    return this.current.restartIfFinished();
  }

  reset(): void {
    this.current.reset();
  }

  shouldAutoHalt(): boolean {
    return this.current.shouldAutoHalt();
  }

  tick(dt: number): void {
    this.current.tick?.(dt);
  }

  publish(): ChapterTelemetry {
    return this.current.publish();
  }

  liveHint(): LiveHint | null {
    return this.current.liveHint();
  }

  renderControls(): string {
    return this.current.renderControls();
  }

  is3DBeat(): boolean {
    return this.current.is3DBeat();
  }

  focusFor(preset: ViewPreset): FocusPoint {
    return this.current.focusFor(preset);
  }

  handleClick(button: HTMLButtonElement): boolean {
    return this.current.handleClick(button);
  }

  handleInput(input: HTMLInputElement): void {
    this.current.handleInput(input);
  }

  setEmphasis(sceneKey: string | null): void {
    this.current.setEmphasis?.(sceneKey);
  }

  getMorph(): number {
    return this.current.getMorph?.() ?? 0;
  }

  setMorph(value: number, immediate: boolean): void {
    this.current.setMorph?.(value, immediate);
  }

  private syncStage(): void {
    this.stage?.show(this.modules.indexOf(this.current));
  }
}
