import { describe, expect, it } from 'vitest';
import { collectGlossaryRefs, isGlossaryId, stripGlossaryMarkup } from '../glossary';
import { CHAPTER_05_BEATS } from './alexNetBeats';
import {
  ALEXNET_CONV_WEIGHTS,
  ALEXNET_DENSE_WEIGHTS,
  ALEXNET_LAYERS,
  ALEXNET_TOTAL_WEIGHTS,
  describeLayer,
} from './alexNetLayers';
import {
  CONV_STEP_BUDGET,
  CONV_WEIGHT_COUNT,
  ConvNetEngine,
  DENSE_WEIGHT_COUNT,
  GALLERY_PICTURES,
  KERNEL_COUNT,
  NEIGHBOUR_COUNT,
  TEST_PICTURES,
  TRAIN_PICTURES,
  WindowSweep,
  type ConvModel,
  type TrainRegion,
} from './convNetEngine';
import {
  IMAGE_PIXELS,
  IMAGE_SIZE,
  KERNEL_WEIGHTS,
  MAP_CELLS,
  MAP_SIZE,
  STROKE_KINDS,
  centreColumns,
  handKernel,
  makeStrokeSet,
  strokePixels,
} from './strokes';

/** The seed the book opens on, and the random starts its stated ranges were measured over. */
const SEED = 1958;
const STARTS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

const text = (beatId: string): string => {
  const beat = CHAPTER_05_BEATS.find((candidate) => candidate.id === beatId);
  if (!beat) throw new Error(`No beat ${beatId}`);
  return beat.narrative.map(stripGlossaryMarkup).join(' ');
};
const range = (values: readonly number[]): string => `${Math.min(...values)} to ${Math.max(...values)}`;
const formatCount = (value: number): string => value.toLocaleString('en-US');

interface RunScores {
  readonly train: number;
  readonly left: number;
  readonly right: number;
}

function finalScores(model: ConvModel, trainRegion: TrainRegion): RunScores[] {
  return STARTS.map((start) => {
    const engine = new ConvNetEngine({ seed: SEED, start, model, trainRegion });
    while (!engine.finished) engine.trainStep();
    const s = engine.snapshot();
    return { train: s.trainRight, left: s.left.right, right: s.right.right };
  });
}

describe('Chapter 05 strokes', () => {
  it('draws the same pictures for the same seed, with every kind equally often', () => {
    const a = makeStrokeSet(7, 120, 'left');
    const b = makeStrokeSet(7, 120, 'left');
    expect([...a.pixels]).toEqual([...b.pixels]);
    expect([...a.kinds]).toEqual([...b.kinds]);
    const perKind = new Array<number>(STROKE_KINDS).fill(0);
    for (const kind of a.kinds) perKind[kind]++;
    expect(perKind).toEqual([30, 30, 30, 30]);
    expect([...makeStrokeSet(8, 120, 'left').kinds]).not.toEqual([...a.kinds]);
  });

  it('keeps every stroke of a left-half set left of the middle and of a right-half set right of it', () => {
    for (const region of ['left', 'right'] as const) {
      const set = makeStrokeSet(3, 200, region);
      const [lo, hi] = centreColumns(region);
      for (let i = 0; i < set.count; i++) {
        expect(set.centreX[i]).toBeGreaterThanOrEqual(lo);
        expect(set.centreX[i]).toBeLessThanOrEqual(hi);
        // Ink is brighter than any background pixel, and all of it lies in the set's own half.
        for (let p = 0; p < IMAGE_PIXELS; p++) {
          if (set.pixels[i * IMAGE_PIXELS + p] < 0.5) continue;
          const column = p % IMAGE_SIZE;
          expect(region === 'left' ? column < IMAGE_SIZE / 2 : column >= IMAGE_SIZE / 2).toBe(true);
        }
      }
    }
  });

  it('makes a stroke of five pixels and a hand kernel whose weights cancel out', () => {
    for (let kind = 0; kind < STROKE_KINDS; kind++) {
      expect(strokePixels(kind, 8, 8)).toHaveLength(5);
      const kernel = handKernel(kind);
      expect(kernel).toHaveLength(KERNEL_WEIGHTS);
      expect([...kernel].filter((weight) => weight === 1)).toHaveLength(5);
      expect([...kernel].filter((weight) => weight === -0.25)).toHaveLength(20);
      expect([...kernel].reduce((sum, weight) => sum + weight, 0)).toBeCloseTo(0, 10);
    }
  });
});

describe('Chapter 05 window sweep (beat 02)', () => {
  const sweepWith = (kind: number): WindowSweep => {
    const sweep = new WindowSweep();
    sweep.setKind(kind);
    while (!sweep.finished) sweep.step();
    return sweep;
  };

  it('visits 144 positions, 12 across and 12 down', () => {
    const sweep = new WindowSweep();
    expect(MAP_SIZE).toBe(12);
    expect(MAP_CELLS).toBe(144);
    expect(sweep.done).toBe(0);
    sweep.step();
    expect(sweep.done).toBe(1);
    while (!sweep.finished) sweep.step();
    expect(sweep.done).toBe(144);
    sweep.step();
    expect(sweep.done).toBe(144);
    expect(text('02-window')).toContain('12 positions across and 12 down, 144 totals');
  });

  it('finds the upright, level and falling strokes of the figure and no rising one, as the text says', () => {
    const peaks = [0, 1, 2, 3].map((kind) => sweepWith(kind).peak);
    expect(peaks).toEqual([5, 5, 1.5, 5]);
    const narrative = text('02-window');
    expect(narrative).toContain('The upright kernel reaches 5, the most it can');
    expect(narrative).toContain('The rising kernel never totals more than 1.5');
  });

  it('lights the upright kernel only along the two upright sides of the square', () => {
    const sweep = sweepWith(0);
    const columns = new Set<number>();
    for (let cell = 0; cell < MAP_CELLS; cell++) {
      // The kernel's stroke is its middle column, two pixels in from the window's left edge.
      if (sweep.map[cell] === 5) columns.add((cell % MAP_SIZE) + 2);
    }
    expect([...columns].sort((a, b) => a - b)).toEqual([3, 12]);
  });

  it('starts over when the kernel is changed', () => {
    const sweep = sweepWith(0);
    sweep.setKind(3);
    expect(sweep.kind).toBe(3);
    expect(sweep.done).toBe(0);
    expect(sweep.peak).toBe(0);
    expect([...sweep.map].every((value) => value === 0)).toBe(true);
  });
});

describe('Chapter 05 networks: the numbers the beats state', () => {
  it('counts 8,356 weights in the dense network and 184 in the sliding one', () => {
    expect(DENSE_WEIGHT_COUNT).toBe(8356);
    expect(CONV_WEIGHT_COUNT).toBe(184);
    expect(text('01-position')).toContain('8,356 weights in all');
    expect(text('03-kernels')).toContain('That is 184 weights against the dense network’s 8,356');
    expect(TRAIN_PICTURES).toBe(240);
    expect(TEST_PICTURES).toBe(120);
    expect(CONV_STEP_BUDGET).toBe(160);
    expect(KERNEL_COUNT).toBe(6);
  });

  it('is deterministic: the same seed and start give the same run', () => {
    const run = (): number[] => {
      const engine = new ConvNetEngine({ seed: SEED, model: 'conv' });
      for (let i = 0; i < 12; i++) engine.trainStep();
      const s = engine.snapshot();
      return [s.trainRight, s.left.right, s.right.right, ...s.kernels.slice(0, 8)];
    };
    expect(run()).toEqual(run());
  });

  it('dense, trained on the left half: learns its pictures, half of new ones, and guesses on the right', () => {
    const runs = finalScores('dense', 'left');
    const narrative = text('01-position');
    expect(narrative).toContain(`${range(runs.map((run) => run.train))} of its 240 training pictures correctly`);
    expect(narrative).toContain(`${range(runs.map((run) => run.left))} of the 120 new left-half pictures`);
    expect(narrative).toContain(`${range(runs.map((run) => run.right))} of the 120 right-half pictures`);
    // The effect itself, not just its wording: the right half is at chance and the left well short.
    for (const run of runs) {
      expect(run.train).toBeGreaterThanOrEqual(0.95 * TRAIN_PICTURES);
      expect(run.left).toBeLessThan(0.65 * TEST_PICTURES);
      expect(run.right).toBeLessThan(0.3 * TEST_PICTURES);
    }
    expect(narrative).toContain('A guess gets 30.');
  }, 60_000);

  it('dense, trained everywhere: the two halves come out alike', () => {
    const runs = finalScores('dense', 'anywhere');
    expect(text('01-position')).toContain(
      `at ${range(runs.map((run) => run.left))} and ${range(runs.map((run) => run.right))} of 120`,
    );
  }, 60_000);

  it('sliding kernels, trained on the left half: reads both halves, quickly, and makes a useful description', () => {
    const atStep35: RunScores[] = [];
    const untrainedSame: number[] = [];
    const trainedSame: number[] = [];
    const pixelSame: number[] = [];
    const runs = STARTS.map((start) => {
      const engine = new ConvNetEngine({ seed: SEED, start, model: 'conv', trainRegion: 'left', gallerySize: GALLERY_PICTURES });
      const first = engine.snapshot().neighbours!;
      untrainedSame.push(first.featureSameKind);
      pixelSame.push(first.pixelSameKind);
      while (!engine.finished) {
        engine.trainStep();
        if (engine.step === 35) {
          const s = engine.snapshot();
          atStep35.push({ train: s.trainRight, left: s.left.right, right: s.right.right });
        }
      }
      const s = engine.snapshot();
      trainedSame.push(s.neighbours!.featureSameKind);
      return { train: s.trainRight, left: s.left.right, right: s.right.right };
    });

    const kernels = text('03-kernels');
    expect(kernels).toContain(`${range(runs.map((run) => run.left))} of the 120 new left-half pictures correctly`);
    expect(kernels).toContain(`${range(runs.map((run) => run.right))} of the 120 right-half pictures`);
    expect(kernels).toContain('Both scores pass 108 of 120 within the first 35 steps');
    for (const run of atStep35) {
      expect(run.left).toBeGreaterThanOrEqual(108);
      expect(run.right).toBeGreaterThanOrEqual(108);
    }

    const neighbours = text('04-neighbours');
    expect(new Set(pixelSame).size).toBe(1);
    expect(neighbours).toContain(`${pixelSame[0]} of the 60 have a closest match of their own kind`);
    expect(trainedSame.every((count) => count === GALLERY_PICTURES)).toBe(true);
    expect(neighbours).toContain('all 60 do, in every one of ten random starts');
    expect(neighbours).toContain(`the count is already ${range(untrainedSame)}`);
  }, 60_000);

  it('names a favourite stroke for each kernel from its measured responses, or calls it silent', () => {
    const engine = new ConvNetEngine({ seed: SEED, model: 'conv' });
    while (!engine.finished) engine.trainStep();
    const s = engine.snapshot();
    const kinds = new Set<number>();
    for (let k = 0; k < KERNEL_COUNT; k++) {
      const means = [...s.kernelMeans.slice(k * STROKE_KINDS, (k + 1) * STROKE_KINDS)];
      const favourite = s.kernelFavourite[k];
      if (Math.max(...means) === 0) expect(favourite).toBe(-1);
      else expect(means[favourite]).toBe(Math.max(...means));
      if (favourite >= 0) kinds.add(favourite);
    }
    // Six kernels for four kinds of stroke: every kind has a kernel, so some kind has two.
    expect([...kinds].sort()).toEqual([0, 1, 2, 3]);
  });

  it('reports the picture asked about, its maps and its neighbours', () => {
    const engine = new ConvNetEngine({ seed: SEED, model: 'conv', gallerySize: GALLERY_PICTURES });
    for (let i = 0; i < 40; i++) engine.trainStep();
    engine.select({ set: 'right', index: 125 });
    let s = engine.snapshot();
    expect(s.selected).toEqual({ set: 'right', index: 5 });
    expect([...s.probabilities].reduce((sum, p) => sum + p, 0)).toBeCloseTo(1, 5);
    for (let k = 0; k < KERNEL_COUNT; k++) {
      const map = s.maps.slice(k * MAP_CELLS, (k + 1) * MAP_CELLS);
      expect(s.pooled[k]).toBeCloseTo(Math.max(...map), 5);
      if (s.peaks[k] >= 0) expect(map[s.peaks[k]]).toBeCloseTo(s.pooled[k], 5);
    }

    engine.setQuery(-1);
    s = engine.snapshot();
    const report = s.neighbours!;
    expect(report.query).toBe(GALLERY_PICTURES - 1);
    expect(s.selected).toEqual({ set: 'gallery', index: GALLERY_PICTURES - 1 });
    for (const nearest of [report.byPixels, report.byFeatures]) {
      expect(nearest).toHaveLength(NEIGHBOUR_COUNT);
      expect(new Set(nearest).size).toBe(NEIGHBOUR_COUNT);
      expect([...nearest]).not.toContain(report.query);
    }
    // The dense network has no kernels, so it has no such description to compare.
    engine.configure({ model: 'dense' });
    engine.reset();
    expect(engine.snapshot().neighbours).toBeNull();
  });

  it('records the three scores of every step that was looked at, and forgets them on reset', () => {
    const engine = new ConvNetEngine({ seed: SEED, model: 'dense' });
    engine.snapshot();
    engine.trainStep();
    engine.trainStep();
    const s = engine.snapshot();
    expect(s.history[0]).toBeCloseTo(engine.snapshot().history[0], 10);
    expect(Number.isNaN(s.history[3])).toBe(true);
    expect(s.history[6]).toBeCloseTo(s.trainRight / s.trainCount, 6);
    expect(s.history[7]).toBeCloseTo(s.left.right / s.left.count, 6);
    expect(s.history[8]).toBeCloseTo(s.right.right / s.right.count, 6);
    engine.reset();
    expect(Number.isNaN(engine.snapshot().history[6])).toBe(true);
    expect(engine.step).toBe(0);
  });
});

describe('Chapter 05 AlexNet table (beat 05)', () => {
  it('works out every layer’s size from the kernel sizes and strides', () => {
    expect(ALEXNET_LAYERS.map((layer) => layer.name)).toEqual([
      'INPUT', 'CONV 1', 'CONV 2', 'CONV 3', 'CONV 4', 'CONV 5', 'DENSE 6', 'DENSE 7', 'OUTPUT',
    ]);
    expect(ALEXNET_LAYERS.slice(1, 6).map((layer) => [layer.side, layer.channels])).toEqual([
      [55, 96], [27, 256], [13, 384], [13, 384], [13, 256],
    ]);
    expect(ALEXNET_LAYERS.slice(6).map((layer) => layer.channels)).toEqual([4096, 4096, 1000]);
    // The first dense layer reads the last maps after pooling: 6 × 6 × 256.
    expect(ALEXNET_LAYERS[6].inputs).toBe(9216);
    expect((227 - 11) / 4 + 1).toBe(55);
    expect((224 - 11) / 4 + 1).toBe(54.25);
  });

  it('counts the weights the text states', () => {
    expect(ALEXNET_LAYERS.slice(1).map((layer) => layer.weights)).toEqual([
      34_944, 307_456, 885_120, 663_936, 442_624, 37_752_832, 16_781_312, 4_097_000,
    ]);
    expect(ALEXNET_CONV_WEIGHTS).toBe(2_334_080);
    expect(ALEXNET_DENSE_WEIGHTS).toBe(58_631_144);
    expect(ALEXNET_TOTAL_WEIGHTS).toBe(60_965_224);
    const narrative = text('05-alexnet');
    expect(narrative).toContain(`The five kernel layers hold ${formatCount(ALEXNET_CONV_WEIGHTS)} of them`);
    expect(narrative).toContain(`hold ${formatCount(ALEXNET_DENSE_WEIGHTS)}`);
    expect(narrative).toContain(
      `${((ALEXNET_DENSE_WEIGHTS / ALEXNET_TOTAL_WEIGHTS) * 100).toFixed(1)}% of the network’s ${formatCount(ALEXNET_TOTAL_WEIGHTS)}`,
    );
    expect(narrative).toContain('the grid shrinks from 55 to 27 to 13 while the kernels grow from 96 to 384');
    expect(narrative).toContain('96 kernels of 11 × 11 pixels over a 227 × 227 colour photograph');
  });

  it('describes each layer in two lines', () => {
    expect(describeLayer(0)[0]).toContain('227 × 227 PIXELS × 3 COLOURS');
    expect(describeLayer(1)).toEqual([
      'CONV 1 · 96 KERNELS OF 11 × 11 × 3, MOVED 4 PIXELS AT A TIME',
      '96 MAPS OF 55 × 55 · 34,944 WEIGHTS · 0.06% OF THE NETWORK',
    ]);
    // Split across two graphics cards: each kernel of the second layer reads 48 of the 96 maps.
    expect(describeLayer(2)[0]).toContain('256 KERNELS OF 5 × 5 × 48');
    expect(describeLayer(6)[1]).toBe('37,752,832 WEIGHTS · 61.9% OF THE NETWORK');
    expect(describeLayer(99)).toEqual(describeLayer(8));
    expect(describeLayer(-3)).toEqual(describeLayer(0));
  });
});

describe('Chapter 05 beat text', () => {
  it('has five beats with resolved glossary terms and equations that match their parts', () => {
    expect(CHAPTER_05_BEATS.map((beat) => beat.id)).toEqual([
      '01-position', '02-window', '03-kernels', '04-neighbours', '05-alexnet',
    ]);
    for (const beat of CHAPTER_05_BEATS) {
      expect(beat.lede?.trim().length, `lede of ${beat.id}`).toBeGreaterThan(0);
      expect(beat.equationParts!.map((part) => part.text).join(''), `equation of ${beat.id}`).toBe(beat.equation);
      for (const id of collectGlossaryRefs(beat.narrative)) {
        expect(isGlossaryId(id), `glossary entry "${id}" used in ${beat.id}`).toBe(true);
      }
    }
  });
});
