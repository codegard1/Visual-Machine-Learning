import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { Trainer } from '../model/trainer';
import { NetworkView } from './networkView';
import { corpusWordSet, SampleOutputColumn, scoreSample } from './sampleOutputColumn';
import { trackDisposals } from './testHelpers';

describe('SampleOutputColumn (#40)', () => {
  it('scores which sampled words occur in the corpus', () => {
    const words = corpusWordSet('The plotter draws the line. Draw again!');
    expect(words.has('plotter')).toBe(true);
    expect(words.has('draw')).toBe(true);
    const entry = scoreSample('the plotr draw a xq', 40, words);
    // Single letters are not counted as words.
    expect(entry.wordCount).toBe(4);
    expect(entry.knownWordCount).toBe(2);
    expect(entry.known.slice(0, 3)).toEqual([true, true, true]);
    expect(entry.known.slice(4, 9).some(Boolean)).toBe(false);
  });

  it('logs new samples newest first, caps the log, and restarts when the step rewinds or the corpus changes', () => {
    const column = new SampleOutputColumn({ railSourceX: 6 });
    column.apply('aaa bbb', 0, 'aaa ccc');
    column.apply('aaa bbb', 5, 'aaa ccc');
    expect(column.shownEntries).toHaveLength(1);
    for (let i = 1; i <= 6; i++) column.apply(`ccc sample ${i}`, i * 25, 'aaa ccc');
    expect(column.shownEntries).toHaveLength(4);
    expect(column.shownEntries[0]).toMatchObject({ step: 150, text: 'ccc sample 6', knownWordCount: 1 });

    column.apply('fresh start', 0, 'aaa ccc');
    expect(column.shownEntries.map((e) => e.text)).toEqual(['fresh start']);
    column.apply('zzz', 25, 'zzz other corpus');
    expect(column.shownEntries.map((e) => e.knownWordCount)).toEqual([1]);
  });

  it('is mounted beside the corpus column, follows training, and leaks no GPU resources', () => {
    const trainer = new Trainer({ seed: 42 });
    const view = new NetworkView(trainer.topology());
    const column = view.root.getObjectByName('sample-output-column');
    const corpus = view.root.getObjectByName('corpus-stream-panel');
    const panel = view.root.getObjectByName('sample-output-panel');
    const rail = view.root.getObjectByName('sample-output-rail') as THREE.Line | undefined;
    expect(column && corpus && panel && rail).toBeTruthy();
    // Adjacent to the corpus, on the side away from the network, at the same depth.
    expect(panel!.position.x).toBeLessThan(corpus!.position.x);
    expect(corpus!.position.x - panel!.position.x).toBeLessThan(3);
    expect(panel!.position.z).toBe(corpus!.position.z);
    expect(view.getBounds().minX).toBeLessThan(panel!.position.x - 1);

    const baseline = trackDisposals(view.root).resources;
    for (let step = 0; step < 60; step++) {
      trainer.trainStep();
      view.apply(trainer.snapshot());
      view.update(0.1);
    }
    view.setOption('manifoldSpread', 1.6);
    view.update(0.1);
    view.setOption('links', false);
    expect(rail!.visible).toBe(false);
    view.setOption('links', true);
    expect(rail!.visible).toBe(true);

    const tracker = trackDisposals(view.root);
    expect(tracker.resources.geometries.size).toBe(baseline.geometries.size);
    expect(tracker.resources.textures.size).toBe(baseline.textures.size);
    view.dispose();
    tracker.assertAllDisposed();
  });
});
