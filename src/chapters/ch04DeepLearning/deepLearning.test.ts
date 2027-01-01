// @vitest-environment happy-dom
import * as THREE from 'three';
import { describe, expect, it, vi } from 'vitest';
import { assertFiniteGeometry, trackDisposals } from '../../scene/testHelpers';
import {
  BAARLE_PARCELS,
  baarleCountryAt,
  baarleParcelAt,
  baarleParcelProbes,
  rasterizeBaarle,
} from './baarleMap';
import { BorderMapView, MAP_WORLD_SCALE } from './borderMapView';
import {
  BORDER_LATTICE_RES,
  BORDER_STEP_BUDGET,
  BorderNetEngine,
  borderSurveyPoints,
  surveyPointsPerParcel,
  type BorderNetPayload,
} from './borderNetEngine';
import {
  describeParcel,
  describeShape,
  LONG_STEP_BUDGET,
  WEIGHT_BUDGET,
  weightCountFor,
} from './deepLearningChapter';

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

  // The claim beat 05 makes, on the default start. Six starts were run by hand at 1,000 steps:
  // wide 91.6 to 92.1% with 0 to 2 parcels, deep 94.0 to 95.2% with 8 to 11.
  it(
    'still separates the two shapes when both get 1,000 steps',
    () => {
      const run = (hiddenLayers: readonly number[]): BorderNetPayload => {
        const engine = new BorderNetEngine({ hiddenLayers, stepBudget: LONG_STEP_BUDGET });
        for (let i = 0; i < LONG_STEP_BUDGET; i++) engine.trainStep();
        return engine.snapshot();
      };
      const wide = run([240]);
      const deep = run([16, 16, 16, 16]);
      expect(wide.finished && deep.finished).toBe(true);
      expect(wide.accuracy).toBeGreaterThan(0.905);
      expect(wide.accuracy).toBeLessThan(0.93);
      expect(wide.parcelsFound).toBeLessThanOrEqual(2);
      expect(deep.accuracy).toBeGreaterThan(0.94);
      expect(deep.parcelsFound).toBeGreaterThanOrEqual(8);
    },
    120_000,
  );

  it('starts from other weights on a new random start, on the same survey points', () => {
    const base = new BorderNetEngine({ hiddenLayers: [8, 8] });
    const again = new BorderNetEngine({ hiddenLayers: [8, 8], start: 0 });
    const other = new BorderNetEngine({ hiddenLayers: [8, 8], start: 1 });
    expect(base.start).toBe(0);
    expect(other.start).toBe(1);
    expect(again.predict(0.2, -0.3)).toBe(base.predict(0.2, -0.3));
    expect(other.predict(0.2, -0.3)).not.toBe(base.predict(0.2, -0.3));
    expect(other.snapshot().start).toBe(1);

    // Choosing a start is a restart; choosing the one already in use is not.
    for (let i = 0; i < 3; i++) base.trainStep();
    base.configure({ start: 0 });
    expect(base.step).toBe(3);
    base.configure({ start: 1 });
    expect(base.step).toBe(0);
    expect(base.predict(0.2, -0.3)).toBe(other.predict(0.2, -0.3));
    for (let i = 0; i < 2; i++) {
      base.trainStep();
      other.trainStep();
    }
    expect(Float32Array.from(base.snapshot().logits)).toEqual(Float32Array.from(other.snapshot().logits));
    expect(() => base.configure({ start: -1 })).toThrow();
    expect(() => base.configure({ start: 1.5 })).toThrow();

    // The survey itself does not move with the start.
    const pool = borderSurveyPoints(1958);
    expect(pool.belgian).toHaveLength(6000);
    expect(pool.xy).toHaveLength(12000);
    let belgian = 0;
    for (let i = 0; i < pool.belgian.length; i++) {
      belgian += pool.belgian[i];
      expect(baarleCountryAt(pool.xy[i * 2], pool.xy[i * 2 + 1])).toBe(pool.belgian[i] === 1 ? 'BE' : 'NL');
    }
    expect(belgian).toBe(3000);
    expect(borderSurveyPoints(1958).xy).toEqual(pool.xy);
  });

  it('ends a run at whatever step budget it is given', () => {
    const engine = new BorderNetEngine({ hiddenLayers: [4], stepBudget: 5 });
    expect(engine.stepBudget).toBe(5);
    for (let i = 0; i < 4; i++) engine.trainStep();
    expect(engine.finished).toBe(false);
    engine.trainStep();
    expect(engine.finished).toBe(true);
    expect(engine.snapshot().stepBudget).toBe(5);
    engine.configure({ stepBudget: 5 });
    expect(engine.step).toBe(5);
    engine.configure({ stepBudget: 9 });
    expect(engine.step).toBe(0);
    expect(engine.finished).toBe(false);
    expect(new BorderNetEngine().stepBudget).toBe(BORDER_STEP_BUDGET);
    expect(() => engine.configure({ stepBudget: 0 })).toThrow();
    expect(() => engine.configure({ stepBudget: 2.5 })).toThrow();
  });

  it('singles out one neuron: its sheet, its share of the map and its own fold', () => {
    // With one hidden neuron the answer is that neuron scaled and shifted, so the sheet
    // reported for it must line up with the network's own output everywhere.
    const single = new BorderNetEngine({ hiddenLayers: [1], seed: 3 });
    expect(single.snapshot().watched).toBeNull();
    single.watchNeuron(0, 0);
    const one = single.snapshot();
    const watched = one.watched!;
    expect(watched.layer).toBe(0);
    expect(watched.index).toBe(0);
    const on: number[] = [];
    let peak = 0;
    for (let node = 0; node < watched.field.length; node++) {
      expect(watched.field[node]).toBeGreaterThanOrEqual(0);
      if (watched.field[node] > 0) on.push(node);
      peak = Math.max(peak, watched.field[node]);
    }
    expect(on.length).toBeGreaterThan(0);
    expect(on.length).toBeLessThan(watched.field.length);
    expect(watched.peak).toBeCloseTo(peak, 6);
    expect(watched.activeShare).toBeCloseTo(on.length / watched.field.length, 6);
    expect(one.neuronActiveShare[0]).toBeCloseTo(watched.activeShare, 6);
    const off = [...watched.field.keys()].find((node) => watched.field[node] === 0)!;
    const top = on.reduce((best, node) => (watched.field[node] > watched.field[best] ? node : best));
    const gain = (one.logits[top] - one.logits[off]) / watched.field[top];
    for (const node of on) {
      expect(one.logits[node]).toBeCloseTo(one.logits[off] + gain * watched.field[node], 4);
    }

    // Out-of-range picks are clamped to the shape, and survive a restart with a new shape.
    const deep = new BorderNetEngine({ hiddenLayers: [8, 6, 4] });
    deep.watchNeuron(99, 99);
    expect(deep.watched).toEqual({ layer: 2, index: 3 });
    deep.watchNeuron(-5, -5);
    expect(deep.watched).toEqual({ layer: 0, index: 0 });
    deep.watchNeuron(1, 5);
    deep.configure({ hiddenLayers: [8, 3] });
    expect(deep.watched).toEqual({ layer: 1, index: 2 });
    for (let i = 0; i < 5; i++) deep.trainStep();
    const s = deep.snapshot();
    expect(s.watched!.layer).toBe(1);
    expect(s.neuronActiveShare).toHaveLength(11);
    expect(s.watched!.activeShare).toBeCloseTo(s.neuronActiveShare[8 + 2], 6);
    let dead = 0;
    for (const share of s.neuronActiveShare) {
      expect(share).toBeGreaterThanOrEqual(0);
      expect(share).toBeLessThanOrEqual(1);
      if (share === 0) dead++;
    }
    expect(s.deadNeuronCount).toBe(dead);
    // Every fold segment names a neuron that exists in its layer; a first-layer neuron has one.
    const perNeuron = new Map<number, number>();
    for (let i = 0; i < s.foldSegmentCount; i++) {
      expect(s.foldNeurons[i]).toBeLessThan(s.hiddenLayers[s.foldLayers[i]]);
      if (s.foldLayers[i] === 0) perNeuron.set(s.foldNeurons[i], (perNeuron.get(s.foldNeurons[i]) ?? 0) + 1);
    }
    expect([...perNeuron.values()].every((count) => count === 1)).toBe(true);
    deep.watchOutput();
    expect(deep.watched).toBeNull();
    expect(deep.snapshot().watched).toBeNull();
  });

  it('counts a parcel only when more than half of its inside and of its surround are right', () => {
    const s = trained([16, 16, 16, 16], 60);
    expect(s.parcelInsideRight).toHaveLength(23);
    let found = 0;
    for (let i = 0; i < 23; i++) {
      const passes = s.parcelInsideRight[i] > 0.5 && s.parcelOutsideRight[i] > 0.5;
      expect(s.parcelFound[i], BAARLE_PARCELS[i].name).toBe(passes ? 1 : 0);
      found += s.parcelFound[i];
    }
    expect(s.parcelsFound).toBe(found);
    // An untrained network calls most of the map one country, so it outlines nothing.
    expect(new BorderNetEngine({ hiddenLayers: [8] }).snapshot().parcelsFound).toBe(0);
  });

  it('samples the small parcels thinly, as beat 05 says', () => {
    const counts = surveyPointsPerParcel(1958);
    expect(counts).toHaveLength(23);
    const of = (name: string): number => counts[BAARLE_PARCELS.findIndex((parcel) => parcel.name === name)];
    expect(of('H7')).toBe(0);
    expect(of('H1')).toBeGreaterThan(2000);
    expect([...counts].filter((count) => count < 10)).toHaveLength(13);
    const belgianTotal = BAARLE_PARCELS.reduce(
      (sum, parcel, i) => sum + (parcel.country === 'BE' ? counts[i] : 0),
      0,
    );
    expect(belgianTotal).toBe(3000);
  });

  it('describes a parcel for its tooltip', () => {
    const counts = surveyPointsPerParcel(1958);
    const index = (name: string): number => BAARLE_PARCELS.findIndex((parcel) => parcel.name === name);
    const untrained = new BorderNetEngine({ hiddenLayers: [8] }).snapshot();
    const h7 = describeParcel(index('H7'), counts[index('H7')], untrained);
    expect(h7.heading).toBe('H7 · BELGIAN PARCEL');
    expect(h7.body).toContain('No survey point falls inside it');
    expect(h7.body).not.toContain('OUTLINED');
    const n3 = describeParcel(index('N3'), 1, untrained);
    expect(n3.heading).toBe('N3 · DUTCH PARCEL');
    expect(n3.body).toContain('Only 1 of the 6,000');

    const s = trained([16, 16, 16, 16], 60);
    const h1 = describeParcel(index('H1'), counts[index('H1')], s);
    expect(h1.body).toContain('2,243 of the 6,000 survey points');
    expect(h1.body).toContain(`${Math.round(s.parcelInsideRight[index('H1')] * 100)}% of its inside`);
    expect(h1.body).toContain(`${Math.round(s.parcelOutsideRight[index('H1')] * 100)}% of the band`);
    const fake = { ...s, parcelFound: new Uint8Array(23) };
    expect(describeParcel(index('H1'), 5, fake).body).toContain('NOT OUTLINED');
    fake.parcelFound[index('H1')] = 1;
    expect(describeParcel(index('H1'), 5, fake).body).toMatch(/band around it\. OUTLINED\.$/);
  });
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

  it('shows one neuron by itself, marks misses, plots the survey and picks parcels', () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      font: '',
      textAlign: 'left',
      textBaseline: 'middle',
      fillStyle: '#fff',
      clearRect: () => {},
      fillText: () => {},
      measureText: (t: string) => ({ width: t.length * 14 }),
    } as unknown as CanvasRenderingContext2D);

    const hovers: (number | null)[] = [];
    const clicks: (number | null)[] = [];
    const view = new BorderMapView({
      onParcelHover: (parcel) => hovers.push(parcel),
      onParcelClick: (parcel) => clicks.push(parcel),
    });
    const tracker = trackDisposals(view.root);
    const folds = view.root.getObjectByName('border-map-folds') as THREE.LineSegments;
    const wash = view.root.getObjectByName('border-map-wash') as THREE.Mesh;
    const colors = (): Float32Array =>
      Float32Array.from(wash.geometry.getAttribute('color').array as Float32Array);
    const heights = (): number[] => {
      const position = wash.geometry.getAttribute('position');
      return Array.from({ length: position.count }, (_, i) => position.getY(i));
    };

    const engine = new BorderNetEngine({ hiddenLayers: [16, 16, 16] });
    for (let i = 0; i < 20; i++) engine.trainStep();
    const whole = engine.snapshot();
    view.setReliefMorph(1, true);
    view.apply(whole);
    view.update(1 / 60);
    const wholeColors = colors();
    const wholeHeights = heights();
    // The whole network: every fold is drawn by the ordinary material.
    expect(folds.geometry.groups).toEqual([
      { start: 0, count: whole.foldSegmentCount * 2, materialIndex: 0 },
      { start: whole.foldSegmentCount * 2, count: 0, materialIndex: 1 },
    ]);

    // One neuron of the second layer: only first-layer folds stay, and its own fold is added
    // in the second group. Its sheet never dips below the floor.
    const pick = [...whole.foldNeurons.subarray(0, whole.foldSegmentCount)].findIndex(
      (_, i) => whole.foldLayers[i] === 1,
    );
    expect(pick).toBeGreaterThanOrEqual(0);
    engine.watchNeuron(1, whole.foldNeurons[pick]);
    const one = engine.snapshot();
    view.apply(one);
    view.update(1 / 60);
    const below = [...one.foldLayers.subarray(0, one.foldSegmentCount)].filter((layer) => layer === 0).length;
    const own = [...one.foldLayers.subarray(0, one.foldSegmentCount)].filter(
      (layer, i) => layer === 1 && one.foldNeurons[i] === one.watched!.index,
    ).length;
    expect(own).toBeGreaterThan(0);
    expect(folds.geometry.groups).toEqual([
      { start: 0, count: below * 2, materialIndex: 0 },
      { start: below * 2, count: own * 2, materialIndex: 1 },
    ]);
    expect(folds.geometry.drawRange.count).toBe((below + own) * 2);
    expect(colors()).not.toEqual(wholeColors);
    const floor = Math.min(...heights());
    expect(Math.max(...heights())).toBeGreaterThan(floor + 0.1);
    expect(Math.min(...wholeHeights)).toBeLessThan(floor - 0.01);
    assertFiniteGeometry(view.root);

    // Back to the whole network: the same picture as before.
    engine.watchOutput();
    view.apply(engine.snapshot());
    view.update(1 / 60);
    expect(colors()).toEqual(wholeColors);
    expect(heights()).toEqual(wholeHeights);

    // Misses repaint exactly the nodes the network gets wrong.
    const truth = rasterizeBaarle(BORDER_LATTICE_RES).belgian;
    let wrong = 0;
    for (let node = 0; node < truth.length; node++) wrong += whole.logits[node] > 0 !== (truth[node] === 1) ? 1 : 0;
    expect(wrong).toBeGreaterThan(0);
    view.setMisses(true);
    const missColors = colors();
    let red = 0;
    for (let node = 0; node < truth.length; node++) {
      const isMiss = whole.logits[node] > 0 !== (truth[node] === 1);
      const painted = missColors[node * 3] > 0.9 && missColors[node * 3 + 1] < 0.3;
      expect(painted).toBe(isMiss);
      red += painted ? 1 : 0;
    }
    expect(red).toBe(wrong);
    view.setMisses(false);
    expect(colors()).toEqual(wholeColors);

    // The survey points appear on demand and can be hidden again.
    expect(view.root.getObjectByName('border-map-survey-points')).toBeUndefined();
    view.showSurveyPoints(borderSurveyPoints(1958));
    const points = view.root.getObjectByName('border-map-survey-points') as THREE.Points;
    expect(points.visible).toBe(true);
    expect(points.geometry.getAttribute('position').count).toBe(6000);
    view.showSurveyPoints(null);
    expect(points.visible).toBe(false);
    view.showSurveyPoints(borderSurveyPoints(1958));
    expect(view.root.getObjectByName('border-map-survey-points')).toBe(points);
    tracker.track(view.root);

    // Picking: straight down onto a point of a parcel finds that parcel; off the map finds none.
    const probes = baarleParcelProbes();
    const ray = (x: number, y: number): THREE.Ray =>
      new THREE.Ray(
        new THREE.Vector3(x * MAP_WORLD_SCALE, 10, -y * MAP_WORLD_SCALE),
        new THREE.Vector3(0, -1, 0),
      );
    const h1 = BAARLE_PARCELS.findIndex((parcel) => parcel.name === 'H1');
    const h8 = BAARLE_PARCELS.findIndex((parcel) => parcel.name === 'H8');
    for (const parcel of [h1, h8]) {
      const { inside } = probes[parcel];
      expect(view.pickInspectable(ray(inside[0], inside[1]))).toBe(`parcel:${parcel}`);
    }
    expect(view.pickInspectable(ray(-0.97, -0.97))).toBeNull();
    expect(view.pickInspectable(ray(1.4, 0))).toBeNull();
    expect(
      view.pickInspectable(new THREE.Ray(new THREE.Vector3(0, 10, 0), new THREE.Vector3(0, 1, 0))),
    ).toBeNull();
    expect(
      view.pickInspectable(new THREE.Ray(new THREE.Vector3(0, 10, 0), new THREE.Vector3(1, 0, 0))),
    ).toBeNull();

    // Hovering names the parcel whether or not it has been outlined, and reports it.
    const labels = view.root.getObjectByName('border-map-labels')!;
    const visibleBefore = labels.children.filter((label) => label.visible).length;
    expect(labels.children[h8].visible).toBe(whole.parcelFound[h8] === 1);
    view.onInspectableHover(`parcel:${h8}`, 10, 20);
    expect(labels.children[h8].visible).toBe(true);
    view.onInspectableHover(null, 10, 20);
    expect(labels.children.filter((label) => label.visible)).toHaveLength(visibleBefore);
    view.onInspectableClick(`parcel:${h1}`, 1, 2);
    view.onInspectableClick(null, 1, 2);
    expect(hovers).toEqual([h8, null]);
    expect(clicks).toEqual([h1, null]);

    view.dispose();
    tracker.assertAllDisposed();
    vi.restoreAllMocks();
  });
});
