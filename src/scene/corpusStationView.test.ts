import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import { Trainer } from '../model/trainer';
import { CorpusStationView } from './corpusStationView';
import { CorpusStreamColumn } from './corpusStreamColumn';
import { NetworkView } from './networkView';
import { CompositePipelineScene } from './pipelineScene';
import { trackDisposals } from './testHelpers';

const CORPUS = 'the plotter draws the line and the pen lifts. '.repeat(8);

describe('CorpusStationView (#40)', () => {
  it('shows the corpus column and the sample log side by side for any core', () => {
    const station = new CorpusStationView({ contextSize: 8, sampleLogEvery: 10 });
    const corpus = station.root.getObjectByName('corpus-stream-panel');
    const sample = station.root.getObjectByName('sample-output-panel');
    expect(corpus && sample).toBeTruthy();
    // Sample log outboard of the corpus, at the same depth, with no return rail of its own.
    expect(sample!.position.x).toBeLessThan(corpus!.position.x);
    expect(sample!.position.z).toBe(corpus!.position.z);
    const rail = station.root.getObjectByName('sample-output-rail');
    expect(rail?.visible ?? false).toBe(false);
    const bounds = station.getBounds();
    expect(bounds.maxX - bounds.minX).toBeCloseTo(station.getFootprint().widthX);

    const baseline = trackDisposals(station.root).resources;
    for (let step = 0; step <= 40; step++) {
      station.apply({ step, corpusText: CORPUS, corpusPosition: 8, corpusLabel: 'TEST', sample: `the pen ${step}` });
      station.update(0.1);
    }
    // One entry per 10 steps; each is refreshed in place until the next one opens.
    expect(station.shownSamples.map((entry) => entry.step)).toEqual([40, 39, 29, 19]);
    expect(station.shownSamples[0]!.text).toBe('the pen 40');

    station.setOption('links', false);
    station.setOption('links', true);
    expect(rail?.visible ?? false).toBe(false);
    station.clearTransient();
    const tracker = trackDisposals(station.root);
    expect(tracker.resources.geometries.size).toBe(baseline.geometries.size);
    expect(tracker.resources.textures.size).toBe(baseline.textures.size);
    station.dispose();
    tracker.assertAllDisposed();
  });

  it('draws projection rays only when a context target is supplied', () => {
    const drawnRayVertices = (column: CorpusStreamColumn): number => {
      const rays = column.root.getObjectByName('corpus-stream-projections') as THREE.LineSegments;
      return rays.geometry.drawRange.count;
    };
    const free = new CorpusStreamColumn({ contextSize: 3, x: 0, z: 0 });
    const wired = new CorpusStreamColumn({ contextSize: 3, contextTarget: { x: -7, z: 3, slotYs: [1, 2, 3] } });
    for (const column of [free, wired]) {
      column.apply(CORPUS, 3);
      column.update(0.1);
    }
    // Both frame the active window (4 segments); only the wired column adds one ray per context slot.
    expect(drawnRayVertices(free)).toBe(8);
    expect(drawnRayVertices(wired)).toBe(8 + 3 * 2);
  });

  it('mounts in the corpus slot upstream of the core', () => {
    const trainer = new Trainer({ seed: 3 });
    const pipeline = new CompositePipelineScene(new NetworkView(trainer.topology()));
    pipeline.mountSlot('corpus', new CorpusStationView({ contextSize: 8 }), 1.0);
    pipeline.update(0.5);
    expect(pipeline.getMountedSlotIds()[0]).toBe('corpus');
    expect(pipeline.getSlotSpanX('corpus')!.maxX).toBeLessThanOrEqual(pipeline.getSlotSpanX('core')!.minX);
    pipeline.dispose();
  });

  it('keeps the window frame on the panel when the read position jumps, and settles at once', () => {
    const station = new CorpusStationView({ contextSize: 16 });
    const text = 'the plotter draws the line and the pen lifts. '.repeat(120);
    const rays = station.root.getObjectByName('corpus-stream-projections') as THREE.LineSegments;
    const position = rays.geometry.getAttribute('position') as THREE.BufferAttribute;
    for (const corpusPosition of [16, 4000, 900, 5200, 2500]) {
      station.apply({ step: corpusPosition, corpusText: text, corpusPosition, sample: 'the pen' });
      station.update(0.016);
      for (let v = 0; v < rays.geometry.drawRange.count; v++) {
        expect(position.getY(v)).toBeGreaterThan(0);
        expect(position.getY(v)).toBeLessThan(4.6);
      }
    }
    // Idle frames after the jump upload nothing.
    const version = position.version;
    for (let frame = 0; frame < 5; frame++) station.update(0.016);
    expect(position.version).toBe(version);
  });
});
