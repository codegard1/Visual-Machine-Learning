import { Rng } from '../model/rng';
import type { PhotoSet } from './photoSet';

export interface TestPhotoSetOptions {
  /**
   * `separable`: class 1 is bright on top and dark below, class 0 the reverse, so one flat cut
   * sorts it. `xor`: the class is whether exactly one of two pixels is bright, which no flat
   * cut can sort. `noise`: random pixels and random classes, so nothing learned from the
   * training photos can carry over to the held-out ones. `offset`: class 1 is uniformly
   * bright and class 0 uniformly a little less bright, which a neuron can sort only by
   * shifting its cut away from the origin, that is, with its bias.
   */
  readonly kind: 'separable' | 'xor' | 'noise' | 'offset';
  readonly count?: number;
  readonly heldOut?: number;
  readonly seed?: number;
}

/** A small made-up photo set (4 × 4 pixels) for tests: the real photos are not in the repository. */
export function makeTestPhotoSet(options: TestPhotoSetOptions): PhotoSet {
  const side = 4;
  const count = options.count ?? 240;
  const heldOut = options.heldOut ?? 40;
  const rng = new Rng(options.seed ?? 7);
  const labels = new Uint8Array(count);
  const pixels = new Uint8Array(count * side * side);
  for (let photo = 0; photo < count; photo++) {
    const at = photo * side * side;
    if (options.kind === 'separable') {
      const label = photo % 2;
      labels[photo] = label;
      for (let k = 0; k < side * side; k++) {
        const top = k < (side * side) / 2;
        pixels[at + k] = (top === (label === 1) ? 50 : 0) + rng.int(14);
      }
    } else if (options.kind === 'xor') {
      const a = photo % 2;
      const b = (photo >> 1) % 2;
      labels[photo] = a ^ b;
      pixels.fill(32, at, at + side * side);
      pixels[at] = a === 1 ? 60 : 3;
      pixels[at + 5] = b === 1 ? 60 : 3;
    } else if (options.kind === 'offset') {
      labels[photo] = photo % 2;
      pixels.fill(labels[photo] === 1 ? 60 : 40, at, at + side * side);
    } else {
      labels[photo] = photo % 2;
      for (let k = 0; k < side * side; k++) pixels[at + k] = rng.int(64);
    }
  }
  return {
    id: `test-${options.kind}`,
    width: side,
    height: side,
    count,
    heldOut,
    trainCount: count - heldOut,
    classes: ['CAT', 'DOG'],
    labels,
    pixels,
    source: 'made up for tests',
  };
}
