// @vitest-environment happy-dom
import { describe, expect, it, vi } from 'vitest';
import { assertFiniteGeometry, trackDisposals } from '../../scene/testHelpers';
import {
  BAARLE_PARCELS,
  baarleCountryAt,
  baarleParcelAt,
  baarleParcelProbes,
  rasterizeBaarle,
} from './baarleMap';
import { BorderMapView } from './borderMapView';
import {
  BORDER_LATTICE_RES,
  BORDER_STEP_BUDGET,
  BorderNetEngine,
  type BorderNetPayload,
} from './borderNetEngine';
import { describeShape, WEIGHT_BUDGET, weightCountFor } from './deepLearningChapter';

function trained(hiddenLayers: readonly number[], steps: number, seed = 1958): BorderNetPayload {
  const engine = new BorderNetEngine({ hiddenLayers, seed });
  for (let i = 0; i < steps; i++) engine.trainStep();
  return engine.snapshot();
}

describe('Chapter 04: the Baarle map', () => {
  it('has the 16 Belgian and 7 Dutch parcels of the source map, each with a unique name', () => {
    expect(BAARLE_PARCELS).toHaveLength(23);
    expect(BAARLE_PARCELS.filter((parcel) => parcel.country === 'BE')).toHaveLength(16);
    expect(BAARLE_PARCELS.filter((parcel) => parcel.country === 'NL')).toHaveLength(7);
    expect(new Set(BAARLE_PARCELS.map((parcel) => parcel.name)).size).toBe(23);
    for (const parcel of BAARLE_PARCELS) {
      expect(parcel.ring.length).toBeGreaterThanOrEqual(6);
      expect(parcel.ring.every((v) => v >= -1 && v <= 1)).toBe(true);
    }
  });

  it('puts the map edge in the Netherlands and every Dutch parcel inside a Belgian one', () => {
    for (const [x, y] of [[-0.98, -0.98], [0.98, -0.98], [-0.98, 0.98], [0.98, 0.98]]) {
      expect(baarleParcelAt(x, y)).toBe(-1);
      expect(baarleCountryAt(x, y)).toBe('NL');
    }
    const probes = baarleParcelProbes();
    BAARLE_PARCELS.forEach((parcel, index) => {
      const { inside, outside } = probes[index];
      // Scoring divides by these counts, so neither list may be empty.
      expect(inside.length, `${parcel.name} inside probes`).toBeGreaterThanOrEqual(2);
      expect(outside.length, `${parcel.name} outside probes`).toBeGreaterThanOrEqual(2);
      for (let i = 0; i < inside.length; i += 2) {
        expect(baarleParcelAt(inside[i], inside[i + 1])).toBe(index);
      }
      for (let i = 0; i < outside.length; i += 2) {
        const country = baarleCountryAt(outside[i], outside[i + 1]);
        expect(country, `${parcel.name} outside probe`).not.toBe(parcel.country);
      }
    });
  });

  it('rasterises to about a fifth Belgium, as in the source image', () => {
    const raster = rasterizeBaarle(BORDER_LATTICE_RES);
    const share = raster.belgianNodes / (BORDER_LATTICE_RES * BORDER_LATTICE_RES);
    expect(share).toBeGreaterThan(0.17);
    expect(share).toBeLessThan(0.23);
  });
});

describe('Chapter 04: BorderNetEngine', () => {
  it('counts weights as the build-your-own beat states them', () => {
    expect(new BorderNetEngine({ hiddenLayers: [8] }).weightCount).toBe(33);
    expect(new BorderNetEngine({ hiddenLayers: [240] }).weightCount).toBe(961);
    expect(new BorderNetEngine({ hiddenLayers: [16, 16, 16, 16] }).weightCount).toBe(881);
    for (const depth of [1, 2, 3, 6]) {
      for (const width of [4, 16, 64]) {
        const engine = new BorderNetEngine({ hiddenLayers: new Array<number>(depth).fill(width) });
        expect(engine.weightCount).toBe(weightCountFor(depth, width));
        expect(engine.neuronCount).toBe(depth * width);
      }
    }
    expect(weightCountFor(6, 16)).toBeLessThanOrEqual(WEIGHT_BUDGET);
    expect(weightCountFor(2, 64)).toBeGreaterThan(WEIGHT_BUDGET);
    expect(describeShape([16, 16, 16, 16])).toBe('4 × 16');
    expect(describeShape([240])).toBe('1 × 240');
    expect(describeShape([8, 4])).toBe('8 → 4');
  });

  it('repeats a run exactly for the same seed and shape, and differs for another seed', () => {
    const a = Float32Array.from(trained([8, 8], 3).logits);
    const b = Float32Array.from(trained([8, 8], 3).logits);
    const c = Float32Array.from(trained([8, 8], 3, 7).logits);
    expect(b).toEqual(a);
    expect(c).not.toEqual(a);
  });

  it('resets to the same starting weights and only restarts when the shape or seed changes', () => {
    const engine = new BorderNetEngine({ hiddenLayers: [8] });
    const start = engine.predict(0.2, -0.3);
    for (let i = 0; i < 4; i++) engine.trainStep();
    expect(engine.predict(0.2, -0.3)).not.toBe(start);

    engine.configure({ hiddenLayers: [8] });
    expect(engine.step).toBe(4);
    engine.reset();
    expect(engine.step).toBe(0);
    expect(engine.predict(0.2, -0.3)).toBe(start);

    for (let i = 0; i < 2; i++) engine.trainStep();
    engine.configure({ hiddenLayers: [8, 8] });
    expect(engine.step).toBe(0);
    expect(engine.hiddenLayers).toEqual([8, 8]);
    expect(() => engine.configure({ hiddenLayers: [] })).toThrow();
    expect(() => engine.configure({ hiddenLayers: [8, 0] })).toThrow();
  });

  it('learns: the loss falls, accuracy rises, and the run ends at its step budget', () => {
    const engine = new BorderNetEngine({ hiddenLayers: [8] });
    const before = engine.snapshot();
    expect(before.step).toBe(0);
    expect(before.finished).toBe(false);
    for (let i = 0; i < BORDER_STEP_BUDGET; i++) engine.trainStep();
    const after = engine.snapshot();
    expect(after.finished).toBe(true);
    expect(after.loss).toBeLessThan(0.5);
    expect(after.accuracy).toBeGreaterThan(before.accuracy + 0.2);
    expect(after.accuracy).toBeGreaterThan(0.8);
    expect(after.logits.every(Number.isFinite)).toBe(true);
  });

  it('gives a first layer one straight fold per neuron and deeper layers bent ones', () => {
    const shallow = new BorderNetEngine({ hiddenLayers: [8] }).snapshot();
    expect(shallow.foldSegmentCount).toBeGreaterThan(0);
    expect(shallow.foldSegmentCount).toBeLessThanOrEqual(8);
    for (let i = 0; i < shallow.foldSegmentCount; i++) {
      expect(shallow.foldLayers[i]).toBe(0);
      // Each end of a first-layer fold lies on the edge of the map square.
      for (const end of [0, 2]) {
        const x = shallow.foldSegments[i * 4 + end];
        const y = shallow.foldSegments[i * 4 + end + 1];
        expect(Math.max(Math.abs(x), Math.abs(y))).toBeCloseTo(1, 5);
      }
    }

    // With a single neuron the output is flat on the switched-off side of its fold and sloped
    // on the other, so the fold drawn must be the line where that change happens.
    const single = new BorderNetEngine({ hiddenLayers: [1], seed: 3 });
    const one = single.snapshot();
    expect(one.foldSegmentCount).toBe(1);
    const [x0, y0, x1, y1] = one.foldSegments;
    const length = Math.hypot(x1 - x0, y1 - y0);
    const nx = -(y1 - y0) / length;
    const ny = (x1 - x0) / length;
    const mx = (x0 + x1) / 2;
    const my = (y0 + y1) / 2;
    const change = (side: number): number =>
      Math.abs(
        single.predict(mx + side * 0.02 * nx, my + side * 0.02 * ny) -
          single.predict(mx + side * 0.04 * nx, my + side * 0.04 * ny),
      );
    const changes = [change(1), change(-1)].sort((a, b) => a - b);
    expect(changes[0]).toBe(0);
    expect(changes[1]).toBeGreaterThan(1e-4);

    const deep = trained([8, 8, 8], 5);
    const layers = new Set(deep.foldLayers.subarray(0, deep.foldSegmentCount));
    expect([...layers].sort()).toEqual([0, 1, 2]);
    expect(deep.foldSegmentCount).toBeGreaterThan(24);
    const used = deep.foldSegments.subarray(0, deep.foldSegmentCount * 4);
    expect(used.every((v) => v >= -1.0001 && v <= 1.0001)).toBe(true);
    expect(deep.deadNeuronCount).toBeGreaterThanOrEqual(0);
    expect(deep.deadNeuronCount).toBeLessThan(deep.neuronCount);
  });

  // The claim beat 03 makes. Seed 1958 is the app's default; other seeds were checked by hand.
  it(
    'outlines parcels with four layers of 16 where one layer of 240 outlines none',
    () => {
      const wide = trained([240], BORDER_STEP_BUDGET);
      const deep = trained([16, 16, 16, 16], BORDER_STEP_BUDGET);
      expect(deep.weightCount).toBeLessThan(wide.weightCount);
      expect(wide.parcelsFound).toBe(0);
      expect(deep.parcelsFound).toBeGreaterThanOrEqual(3);
      expect(deep.accuracy).toBeGreaterThan(wide.accuracy + 0.015);
    },
    60_000,
  );
});

describe('Chapter 04: BorderMapView', () => {
  it('draws untrained, shallow and deep networks, lifts the sheet, and releases everything', () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      font: '',
      textAlign: 'left',
      textBaseline: 'middle',
      fillStyle: '#fff',
      clearRect: () => {},
      fillText: () => {},
      measureText: (t: string) => ({ width: t.length * 14 }),
    } as unknown as CanvasRenderingContext2D);

    const view = new BorderMapView();
    const tracker = trackDisposals(view.root);
    const labels = view.root.getObjectByName('border-map-labels')!;
    expect(labels.children).toHaveLength(23);
    expect(labels.children.every((label) => !label.visible)).toBe(true);

    const deepEngine = new BorderNetEngine({ hiddenLayers: [16, 16, 16] });
    for (const payload of [new BorderNetEngine().snapshot(), trained([32], 4), deepEngine.snapshot()]) {
      view.apply(payload);
      tracker.track(view.root);
      for (const relief of [1, 0.4, 0]) {
        view.setReliefMorph(relief);
        view.update(1 / 60);
        view.update(0.25);
        assertFiniteGeometry(view.root);
      }
    }
    expect(view.getReliefMorph()).toBe(0);

    // A parcel the network has found gets its name tag.
    const payload = deepEngine.snapshot();
    const found = new Uint8Array(payload.parcelFound.length);
    found[3] = 1;
    view.apply({ ...payload, parcelFound: found, parcelsFound: 1 });
    expect(labels.children.filter((label) => label.visible)).toHaveLength(1);
    expect(labels.children[3].visible).toBe(true);

    for (const key of ['survey', 'cut', 'folds', 'wash', 'no-such-layer', null]) {
      view.setEmphasis(key);
    }
    expect(() => view.apply({ ...payload, resolution: 10 })).toThrow();

    tracker.track(view.root);
    view.dispose();
    tracker.assertAllDisposed();
    vi.restoreAllMocks();
  });
});
