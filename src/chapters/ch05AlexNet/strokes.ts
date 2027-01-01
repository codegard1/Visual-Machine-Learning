import { Rng } from '../../model/rng';

/**
 * Chapter 05's pictures: one short stroke on a noisy 16 × 16 field.
 *
 * The four kinds differ only in the direction of the stroke, and a stroke can lie anywhere, so
 * what makes a picture "a rising stroke" is an arrangement of five pixels, not any one pixel.
 * A set can be drawn with every stroke kept inside the left half of the field, or the right half,
 * which is how the chapter asks whether a network knows a stroke it has only met elsewhere.
 */

export const IMAGE_SIZE = 16;
export const IMAGE_PIXELS = IMAGE_SIZE * IMAGE_SIZE;
export const STROKE_KINDS = 4;
/** A stroke is its centre pixel and this many pixels to each side: five in all. */
export const STROKE_REACH = 2;
export const STROKE_LENGTH = 2 * STROKE_REACH + 1;

export const STROKE_NAMES: readonly string[] = ['UPRIGHT', 'LEVEL', 'RISING', 'FALLING'];
/** One character that draws each kind, for labels and readouts. */
export const STROKE_GLYPHS: readonly string[] = ['|', '–', '/', '\\'];

/** Pixel steps (column, row) along each kind of stroke; rows count downwards. */
const STROKE_STEPS: readonly (readonly [dx: number, dy: number])[] = [
  [0, 1],
  [1, 0],
  [1, -1],
  [1, 1],
];

/** Background pixels are uniform noise from 0 up to this brightness. */
export const BACKGROUND_NOISE = 0.25;
const INK_MIN = 0.75;

export type StrokeRegion = 'left' | 'right' | 'anywhere';

/** Columns a stroke's centre may take so that the whole stroke stays inside the region. */
export function centreColumns(region: StrokeRegion): readonly [first: number, last: number] {
  const half = IMAGE_SIZE / 2;
  if (region === 'left') return [STROKE_REACH, half - 1 - STROKE_REACH];
  if (region === 'right') return [half + STROKE_REACH, IMAGE_SIZE - 1 - STROKE_REACH];
  return [STROKE_REACH, IMAGE_SIZE - 1 - STROKE_REACH];
}

export interface StrokeSet {
  readonly count: number;
  readonly region: StrokeRegion;
  /** `count × IMAGE_PIXELS` brightnesses from 0 (dark) to 1, row by row from the top. */
  readonly pixels: Float32Array;
  /** The kind of each picture's stroke: an index into `STROKE_NAMES`. */
  readonly kinds: Uint8Array;
  readonly centreX: Uint8Array;
  readonly centreY: Uint8Array;
}

/** The pixel indices of a stroke of `kind` centred on (`cx`, `cy`). */
export function strokePixels(kind: number, cx: number, cy: number): number[] {
  const [dx, dy] = STROKE_STEPS[kind];
  const out: number[] = [];
  for (let d = -STROKE_REACH; d <= STROKE_REACH; d++) {
    out.push((cy + d * dy) * IMAGE_SIZE + cx + d * dx);
  }
  return out;
}

/**
 * Draws `count` pictures, the same number of each kind, with every stroke wholly inside
 * `region`. The same seed always gives the same set.
 */
export function makeStrokeSet(seed: number, count: number, region: StrokeRegion): StrokeSet {
  const rng = new Rng(seed);
  const pixels = new Float32Array(count * IMAGE_PIXELS);
  const kinds = new Uint8Array(count);
  const centreX = new Uint8Array(count);
  const centreY = new Uint8Array(count);
  const [firstColumn, lastColumn] = centreColumns(region);
  const firstRow = STROKE_REACH;
  const lastRow = IMAGE_SIZE - 1 - STROKE_REACH;

  // Equal numbers of each kind, in a shuffled order.
  for (let i = 0; i < count; i++) kinds[i] = i % STROKE_KINDS;
  for (let i = count - 1; i > 0; i--) {
    const j = rng.int(i + 1);
    const swap = kinds[i];
    kinds[i] = kinds[j];
    kinds[j] = swap;
  }

  for (let i = 0; i < count; i++) {
    const base = i * IMAGE_PIXELS;
    for (let p = 0; p < IMAGE_PIXELS; p++) pixels[base + p] = rng.next() * BACKGROUND_NOISE;
    const cx = firstColumn + rng.int(lastColumn - firstColumn + 1);
    const cy = firstRow + rng.int(lastRow - firstRow + 1);
    const ink = INK_MIN + rng.next() * (1 - INK_MIN);
    for (const p of strokePixels(kinds[i], cx, cy)) pixels[base + p] = ink;
    centreX[i] = cx;
    centreY[i] = cy;
  }
  return { count, region, pixels, kinds, centreX, centreY };
}

/** Side of a kernel: the small window a convolution slides over the picture. */
export const KERNEL_SIZE = 5;
export const KERNEL_WEIGHTS = KERNEL_SIZE * KERNEL_SIZE;
/** Positions the window can take along one side of the picture. */
export const MAP_SIZE = IMAGE_SIZE - KERNEL_SIZE + 1;
export const MAP_CELLS = MAP_SIZE * MAP_SIZE;

/**
 * A kernel drawn by hand for each kind of stroke: +1 on the five pixels of the stroke and a
 * small negative weight everywhere else, chosen so that the 25 weights add up to zero. A window
 * of even brightness then scores nothing, and only the stroke itself scores high.
 */
export function handKernel(kind: number): Float32Array {
  const kernel = new Float32Array(KERNEL_WEIGHTS).fill(-STROKE_LENGTH / (KERNEL_WEIGHTS - STROKE_LENGTH));
  const [dx, dy] = STROKE_STEPS[kind];
  const mid = (KERNEL_SIZE - 1) / 2;
  for (let d = -STROKE_REACH; d <= STROKE_REACH; d++) {
    kernel[(mid + d * dy) * KERNEL_SIZE + mid + d * dx] = 1;
  }
  return kernel;
}

/**
 * The picture the window beat slides a kernel over: a square with one falling diagonal, so it
 * holds upright, level and falling strokes and no rising one.
 */
export function makeWindowFigure(): Float32Array {
  const figure = new Float32Array(IMAGE_PIXELS);
  const lo = 3;
  const hi = 12;
  for (let t = lo; t <= hi; t++) {
    figure[lo * IMAGE_SIZE + t] = 1;
    figure[hi * IMAGE_SIZE + t] = 1;
    figure[t * IMAGE_SIZE + lo] = 1;
    figure[t * IMAGE_SIZE + hi] = 1;
    figure[t * IMAGE_SIZE + t] = 1;
  }
  return figure;
}

/** The sum of kernel weight × pixel brightness with the window's top-left corner at (`ox`, `oy`). */
export function windowSum(image: Float32Array, imageBase: number, kernel: Float32Array, ox: number, oy: number): number {
  let sum = 0;
  for (let i = 0; i < KERNEL_SIZE; i++) {
    const row = imageBase + (oy + i) * IMAGE_SIZE + ox;
    const k = i * KERNEL_SIZE;
    for (let j = 0; j < KERNEL_SIZE; j++) sum += kernel[k + j] * image[row + j];
  }
  return sum;
}
