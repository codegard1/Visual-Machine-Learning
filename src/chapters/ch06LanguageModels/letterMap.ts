import { LETTER_NUMBERS } from './letterNetwork';
import { LETTER_COUNT } from './words';

const ROWS = LETTER_COUNT;
const WIDTH = LETTER_NUMBERS;

/** The two directions in which the letters' numbers differ most, by repeated multiplication. */
function mainDirections(centred: Float64Array): readonly [Float64Array, Float64Array] {
  const found: Float64Array[] = [];
  for (let axis = 0; axis < 2; axis++) {
    let direction = Float64Array.from({ length: WIDTH }, (_, i) => 1 + ((i * 7 + axis * 3) % 5));
    for (let pass = 0; pass < 60; pass++) {
      const next = new Float64Array(WIDTH);
      for (let row = 0; row < ROWS; row++) {
        let along = 0;
        for (let i = 0; i < WIDTH; i++) along += centred[row * WIDTH + i] * direction[i];
        for (let i = 0; i < WIDTH; i++) next[i] += along * centred[row * WIDTH + i];
      }
      for (const earlier of found) {
        const overlap = next.reduce((sum, v, i) => sum + v * earlier[i], 0);
        for (let i = 0; i < WIDTH; i++) next[i] -= overlap * earlier[i];
      }
      const length = Math.hypot(...next) || 1;
      direction = next.map((v) => v / length);
    }
    found.push(direction);
  }
  return [found[0], found[1]];
}

export interface LetterMap {
  /** x and y of each letter, in the units of its eight numbers. */
  readonly places: Float32Array;
  /** Share of the spread among the letters that the flat map keeps. */
  readonly kept: number;
}

/**
 * A flat map of the letters: the two directions, out of eight, in which they differ most. The
 * map is turned to lie as close as it can to the one before, so that a letter moves on the
 * stage only when its numbers have changed and not because the directions flipped.
 */
export function mapLetters(numbers: Float32Array, previous: LetterMap | null): LetterMap {
  const centred = Float64Array.from(numbers);
  let spread = 0;
  for (let i = 0; i < WIDTH; i++) {
    let mean = 0;
    for (let row = 0; row < ROWS; row++) mean += numbers[row * WIDTH + i] / ROWS;
    for (let row = 0; row < ROWS; row++) {
      centred[row * WIDTH + i] -= mean;
      spread += centred[row * WIDTH + i] ** 2;
    }
  }
  const [first, second] = mainDirections(centred);
  const places = new Float32Array(ROWS * 2);
  let keptSpread = 0;
  for (let row = 0; row < ROWS; row++) {
    for (let i = 0; i < WIDTH; i++) {
      places[row * 2] += centred[row * WIDTH + i] * first[i];
      places[row * 2 + 1] += centred[row * WIDTH + i] * second[i];
    }
    keptSpread += places[row * 2] ** 2 + places[row * 2 + 1] ** 2;
  }
  if (previous) turnTowards(places, previous.places);
  return { places, kept: spread > 0 ? keptSpread / spread : 0 };
}

/** Rotates, and mirrors if that fits better, one set of points onto another. */
function turnTowards(points: Float32Array, target: Float32Array): void {
  let xx = 0;
  let xy = 0;
  let yx = 0;
  let yy = 0;
  for (let row = 0; row < ROWS; row++) {
    const [px, py, tx, ty] = [points[row * 2], points[row * 2 + 1], target[row * 2], target[row * 2 + 1]];
    xx += px * tx;
    xy += px * ty;
    yx += py * tx;
    yy += py * ty;
  }
  const turned = Math.hypot(xx + yy, xy - yx);
  const mirrored = Math.hypot(xx - yy, xy + yx);
  const flip = mirrored > turned ? -1 : 1;
  const angle = Math.atan2(xy - flip * yx, xx + flip * yy);
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  for (let row = 0; row < ROWS; row++) {
    const x = points[row * 2];
    const y = points[row * 2 + 1] * flip;
    points[row * 2] = c * x - s * y;
    points[row * 2 + 1] = s * x + c * y;
  }
}
