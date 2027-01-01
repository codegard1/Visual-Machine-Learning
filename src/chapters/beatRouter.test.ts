import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import type { VisualizationSceneHandle } from '../scene';
import { BeatRoutedChapter, StageSwitch } from './beatRouter';
import type { ChapterHost, ChapterModule } from './chapterModule';
import type { ChapterBeatId, ChapterBeatSpec } from './types';

interface FakeView extends VisualizationSceneHandle {
  readonly calls: string[];
}

function fakeView(name: string): FakeView {
  const calls: string[] = [];
  return {
    kind: 'point-cloud',
    root: new THREE.Group(),
    calls,
    update: (dt) => void calls.push(`update:${dt}`),
    clearTransient: () => void calls.push('clearTransient'),
    pickHandle: () => `${name}-handle`,
    setHoveredHandle: (id) => void calls.push(`hoverHandle:${id}`),
    dragHandle: (id) => void calls.push(`drag:${id}`),
    endDragHandle: (id) => void calls.push(`endDrag:${id}`),
    pickInspectable: () => `${name}-thing`,
    onInspectableHover: (id) => void calls.push(`hover:${id}`),
    onInspectableClick: (id) => void calls.push(`click:${id}`),
    dispose: () => void calls.push('dispose'),
  };
}

/** A module that records every call made to it and answers with its own name. */
function fakeModule(name: string, view: FakeView, optional: boolean): ChapterModule & { readonly calls: string[] } {
  const calls: string[] = [];
  const log = (call: string): void => void calls.push(call);
  const module: ChapterModule & { readonly calls: string[] } = {
    id: '01',
    beats: [],
    calls,
    step: name.length,
    accuracy: name.length / 10,
    errorCount: name.length * 2,
    loss: name.length * 3,
    mount: () => (log('mount'), view),
    unmount: () => log('unmount'),
    applyBeat: (opts) => log(`applyBeat:${opts.immediate}`),
    trainStep: () => log('trainStep'),
    stepIntervalSec: () => name.length,
    restartIfFinished: () => (log('restartIfFinished'), name === 'guest'),
    reset: () => log('reset'),
    shouldAutoHalt: () => name === 'guest',
    publish: () => ({ step: 1, metricLabel: name, metricText: name, solved: false, readyForNext: false }),
    liveHint: () => ({ text: name, tone: 'info' }),
    renderControls: () => `<b>${name}</b>`,
    is3DBeat: () => name === 'main',
    focusFor: (preset) => [name.length, 0, 0, preset === 'top' ? 1 : 2],
    handleClick: () => (log('handleClick'), name === 'main'),
    handleInput: () => log('handleInput'),
  };
  if (optional) {
    Object.assign(module, {
      settlePaused: () => log('settlePaused'),
      afterManualStep: () => log('afterManualStep'),
      tick: (dt: number) => log(`tick:${dt}`),
      setEmphasis: (key: string | null) => log(`setEmphasis:${key}`),
      getMorph: () => 0.25,
      setMorph: (value: number, immediate: boolean) => log(`setMorph:${value}:${immediate}`),
    });
  }
  return module;
}

function setup() {
  // The made-up beats `a` and `b` stand in for real beat ids.
  const host = { beatId: 'a' } as unknown as { beatId: string } & Omit<ChapterHost, 'beatId'>;
  const mainView = fakeView('main');
  const guestView = fakeView('guest');
  const main = fakeModule('main', mainView, true);
  const guest = fakeModule('guest', guestView, false);
  const beats = [{ id: 'a' }, { id: 'b' }] as unknown as readonly ChapterBeatSpec[];
  const chapter = new BeatRoutedChapter(
    host as unknown as ChapterHost,
    beats,
    main,
    new Map([['b' as ChapterBeatId, guest]]),
  );
  return { host, main, guest, mainView, guestView, beats, chapter };
}

describe('StageSwitch', () => {
  it('shows, updates and offers the pointer to one view at a time, and disposes them all', () => {
    const a = fakeView('a');
    const b = fakeView('b');
    const stage = new StageSwitch([a, b]);
    const ray = new THREE.Ray();

    expect(stage.root.children).toEqual([a.root, b.root]);
    expect([a.root.visible, b.root.visible]).toEqual([true, false]);
    stage.update(0.5);
    expect(stage.pickInspectable(ray)).toBe('a-thing');
    expect(stage.pickHandle(ray)).toBe('a-handle');

    stage.show(1);
    expect(stage.activeIndex).toBe(1);
    expect([a.root.visible, b.root.visible]).toEqual([false, true]);
    stage.update(0.25);
    stage.clearTransient();
    stage.setHoveredHandle('h');
    stage.dragHandle('h', ray);
    stage.endDragHandle('h');
    stage.onInspectableHover('x', 1, 2);
    stage.onInspectableClick('x', 1, 2);
    expect(stage.pickInspectable(ray)).toBe('b-thing');
    expect(a.calls).toEqual(['update:0.5']);
    expect(b.calls).toEqual([
      'update:0.25',
      'clearTransient',
      'hoverHandle:h',
      'drag:h',
      'endDrag:h',
      'hover:x',
      'click:x',
    ]);

    stage.dispose();
    expect(a.calls.at(-1)).toBe('dispose');
    expect(b.calls.at(-1)).toBe('dispose');
  });

  it('answers for a view that has no pointer handling', () => {
    const bare: VisualizationSceneHandle = {
      kind: 'point-cloud',
      root: new THREE.Group(),
      update: () => {},
      dispose: () => {},
    };
    const stage = new StageSwitch([bare]);
    const ray = new THREE.Ray();

    expect(stage.pickInspectable(ray)).toBeNull();
    expect(stage.pickHandle(ray)).toBeNull();
    expect(() => {
      stage.clearTransient();
      stage.setHoveredHandle(null);
      stage.dragHandle('h', ray);
      stage.endDragHandle('h');
      stage.onInspectableHover(null, 0, 0);
      stage.onInspectableClick(null, 0, 0);
    }).not.toThrow();
  });
});

describe('BeatRoutedChapter', () => {
  it('presents the chapter as one module with the full beat list', () => {
    const { chapter, beats } = setup();
    expect(chapter.id).toBe('01');
    expect(chapter.beats).toBe(beats);
  });

  it('mounts every module as one stage and shows the view of the beat on screen', () => {
    const { chapter, host, main, guest, mainView, guestView } = setup();
    const stage = chapter.mount() as StageSwitch;

    expect(main.calls).toEqual(['mount']);
    expect(guest.calls).toEqual(['mount']);
    expect([mainView.root.visible, guestView.root.visible]).toEqual([true, false]);

    host.beatId = 'b';
    chapter.applyBeat({ immediate: true });
    expect([mainView.root.visible, guestView.root.visible]).toEqual([false, true]);
    expect(stage.activeIndex).toBe(1);
    expect(guest.calls).toEqual(['mount', 'applyBeat:true']);
    expect(main.calls).toEqual(['mount']);

    chapter.unmount();
    expect(main.calls.at(-1)).toBe('unmount');
    expect(guest.calls.at(-1)).toBe('unmount');
  });

  it('mounts showing the guest when the chapter opens on the guest beat', () => {
    const { chapter, host, mainView, guestView } = setup();
    host.beatId = 'b';
    chapter.mount();
    expect([mainView.root.visible, guestView.root.visible]).toEqual([false, true]);
  });

  it('sends every call to the module that owns the beat on screen', () => {
    const { chapter, host, main, guest } = setup();
    const button = {} as HTMLButtonElement;
    const input = {} as HTMLInputElement;
    const exercise = (): unknown[] => {
      chapter.applyBeat({ immediate: false });
      chapter.settlePaused();
      chapter.trainStep();
      chapter.afterManualStep();
      chapter.reset();
      chapter.tick(0.1);
      chapter.handleInput(input);
      chapter.setEmphasis('key');
      chapter.setMorph(0.5, true);
      return [
        chapter.step,
        chapter.accuracy,
        chapter.errorCount,
        chapter.loss,
        chapter.stepIntervalSec(),
        chapter.restartIfFinished(),
        chapter.shouldAutoHalt(),
        chapter.publish().metricText,
        chapter.liveHint()?.text,
        chapter.renderControls(),
        chapter.is3DBeat(),
        chapter.focusFor('top'),
        chapter.handleClick(button),
        chapter.getMorph(),
      ];
    };

    expect(exercise()).toEqual([4, 0.4, 8, 12, 4, false, false, 'main', 'main', '<b>main</b>', true, [4, 0, 0, 1], true, 0.25]);
    expect(main.calls).toEqual([
      'applyBeat:false',
      'settlePaused',
      'trainStep',
      'afterManualStep',
      'reset',
      'tick:0.1',
      'handleInput',
      'setEmphasis:key',
      'setMorph:0.5:true',
      'restartIfFinished',
      'handleClick',
    ]);
    expect(guest.calls).toEqual([]);

    // The guest has none of the optional methods: those calls are dropped, not misrouted.
    host.beatId = 'b';
    expect(exercise()).toEqual([5, 0.5, 10, 15, 5, true, true, 'guest', 'guest', '<b>guest</b>', false, [5, 0, 0, 1], false, 0]);
    expect(guest.calls).toEqual(['applyBeat:false', 'trainStep', 'reset', 'handleInput', 'restartIfFinished', 'handleClick']);
    expect(main.calls).toHaveLength(11);
  });
});
