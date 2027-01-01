// @vitest-environment happy-dom
import * as THREE from 'three';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { makeTestPhotoSet } from '../../datasets/photoSetTestKit';
import { assertFiniteGeometry, trackDisposals } from '../../scene/testHelpers';
import {
  PERCEPTRON_PHOTOS_PER_STEP,
  PHOTO_HIDDEN_UNITS,
  PHOTO_STEP_BUDGET,
  PhotoClassifierEngine,
} from './photoClassifierEngine';
import { PhotoWallView } from './photoWallView';

function runToEnd(engine: PhotoClassifierEngine): void {
  while (!engine.finished) engine.trainStep();
}

describe('PhotoClassifierEngine', () => {
  it('starts untrained: one neuron with zero weights calls every photo class 0', () => {
    const set = makeTestPhotoSet({ kind: 'separable' });
    const s = new PhotoClassifierEngine(set).snapshot();

    expect(s.step).toBe(0);
    expect(s.finished).toBe(false);
    expect(s.trainCount).toBe(200);
    expect(s.heldOutCount).toBe(40);
    // Half the photos are class 1, and a score of zero says class 0.
    expect(s.wrongCount).toBe(100);
    expect(s.bestWrongCount).toBe(100);
    expect(s.heldOutRight).toBe(20);
    expect([...s.scores].every((score) => score === 0)).toBe(true);
    expect(s.history[0]).toBeCloseTo(0.5, 6);
    for (let photo = 0; photo < s.trainCount; photo++) expect(s.wrong[photo]).toBe(set.labels[photo]);
  });

  it('sorts a linearly separable set with one neuron and stops as soon as the wall is clear', () => {
    const engine = new PhotoClassifierEngine(makeTestPhotoSet({ kind: 'separable' }));
    runToEnd(engine);
    const s = engine.snapshot();

    expect(s.wrongCount).toBe(0);
    expect(s.step).toBeLessThan(PHOTO_STEP_BUDGET);
    expect(s.heldOutRight).toBe(40);
    expect(s.presentations).toBe(s.step * PERCEPTRON_PHOTOS_PER_STEP);
    // A finished run does not train further.
    engine.trainStep();
    expect(engine.step).toBe(s.step);
  });

  it('uses its bias: a set that differs only in overall brightness is sorted too', () => {
    const engine = new PhotoClassifierEngine(makeTestPhotoSet({ kind: 'offset' }));
    runToEnd(engine);
    const s = engine.snapshot();

    // Both kinds of photo point the same way from the origin, so no cut through it parts them.
    expect(s.wrongCount).toBe(0);
    expect(s.step).toBeLessThan(PHOTO_STEP_BUDGET);
    expect(s.heldOutRight).toBe(40);
  });

  it('cannot sort an XOR of two pixels with one neuron, however long it is shown the photos', () => {
    const engine = new PhotoClassifierEngine(makeTestPhotoSet({ kind: 'xor' }));
    let fewest = Infinity;
    while (!engine.finished) {
      engine.trainStep();
      fewest = Math.min(fewest, engine.snapshot().wrongCount);
    }
    const s = engine.snapshot();

    expect(s.step).toBe(PHOTO_STEP_BUDGET);
    // At least one of the four kinds of photo (50 each) is always on the wrong side.
    expect(fewest).toBeGreaterThanOrEqual(50);
    expect(s.bestWrongCount).toBe(fewest);
    expect(s.updates).toBeGreaterThan(100);
    expect(s.history[PHOTO_STEP_BUDGET]).toBeCloseTo(s.wrongCount / 200, 6);
  });

  it('sorts the same XOR set once a hidden layer is put in front', () => {
    const engine = new PhotoClassifierEngine(makeTestPhotoSet({ kind: 'xor' }), { model: 'hidden' });
    runToEnd(engine);
    const s = engine.snapshot();

    expect(s.model).toBe('hidden');
    expect(s.wrongCount).toBe(0);
    expect(s.step).toBeLessThan(PHOTO_STEP_BUDGET);
    expect(s.heldOutRight).toBe(40);
  });

  it('fits random photos with a hidden layer without learning anything that carries over', () => {
    const engine = new PhotoClassifierEngine(
      makeTestPhotoSet({ kind: 'noise', count: 100, heldOut: 40 }),
      { model: 'hidden' },
    );
    runToEnd(engine);
    const s = engine.snapshot();

    // 60 random photos are memorised outright; the 40 held back stay a coin toss.
    expect(s.wrongCount).toBe(0);
    expect(s.heldOutRight).toBeGreaterThan(8);
    expect(s.heldOutRight).toBeLessThan(32);
  });

  it('counts the weights of each model', () => {
    const engine = new PhotoClassifierEngine(makeTestPhotoSet({ kind: 'xor' }));
    expect(engine.weightCount).toBe(16 + 1);
    engine.configure({ model: 'hidden' });
    expect(engine.weightCount).toBe(PHOTO_HIDDEN_UNITS * 16 + PHOTO_HIDDEN_UNITS + PHOTO_HIDDEN_UNITS + 1);
  });

  it('repeats exactly from the same seed and differs from another', () => {
    const set = makeTestPhotoSet({ kind: 'noise' });
    const trace = (seed: number, model: 'perceptron' | 'hidden'): number[] => {
      const engine = new PhotoClassifierEngine(set, { seed, model });
      const out: number[] = [];
      for (let i = 0; i < 12; i++) {
        engine.trainStep();
        out.push(engine.snapshot().wrongCount);
      }
      return out;
    };

    expect(trace(3, 'perceptron')).toEqual(trace(3, 'perceptron'));
    expect(trace(3, 'hidden')).toEqual(trace(3, 'hidden'));
    expect(trace(3, 'perceptron')).not.toEqual(trace(4, 'perceptron'));
    expect(trace(3, 'hidden')).not.toEqual(trace(4, 'hidden'));
  });

  it('starts over on reset and when the model changes, and not when nothing changes', () => {
    const engine = new PhotoClassifierEngine(makeTestPhotoSet({ kind: 'xor' }));
    for (let i = 0; i < 5; i++) engine.trainStep();
    expect(engine.step).toBe(5);

    engine.configure({ model: 'perceptron' });
    expect(engine.step).toBe(5);

    engine.configure({ model: 'hidden' });
    expect(engine.step).toBe(0);
    expect(engine.model).toBe('hidden');

    for (let i = 0; i < 3; i++) engine.trainStep();
    engine.reset();
    const s = engine.snapshot();
    expect(s.step).toBe(0);
    expect(s.presentations).toBe(0);
    expect(s.updates).toBe(0);
    expect(s.history[1]).toBe(0);

    // A reset model is the untrained one again, not the trained one with its counters cleared.
    const fresh = new PhotoClassifierEngine(makeTestPhotoSet({ kind: 'xor' }), { model: 'hidden' }).snapshot();
    expect([...s.scores]).toEqual([...fresh.scores]);
    engine.configure({ model: 'perceptron' });
    for (let i = 0; i < 5; i++) engine.trainStep();
    expect([...engine.snapshot().weights].some((w) => w !== 0)).toBe(true);
    engine.reset();
    expect([...engine.snapshot().weights].every((w) => w === 0)).toBe(true);
    expect([...engine.snapshot().scores].every((score) => score === 0)).toBe(true);
    expect(engine.snapshot().wrongCount).toBe(100);
  });

  it('shows one weight per pixel for either model', () => {
    const set = makeTestPhotoSet({ kind: 'separable' });
    const engine = new PhotoClassifierEngine(set);
    runToEnd(engine);
    const weights = engine.snapshot().weights;

    expect(weights).toHaveLength(16);
    // Class 1 is bright on top: the top pixels pull towards class 1 and the bottom ones away.
    for (let k = 0; k < 8; k++) expect(weights[k]).toBeGreaterThan(0);
    for (let k = 8; k < 16; k++) expect(weights[k]).toBeLessThan(0);

    engine.configure({ model: 'hidden' });
    expect(engine.snapshot().weights).toHaveLength(16);
    expect([...engine.snapshot().weights].some((w) => w !== 0)).toBe(true);
  });
});

describe('PhotoWallView', () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  function stubCanvas(): void {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      font: '',
      textAlign: 'left',
      textBaseline: 'middle',
      fillStyle: '#fff',
      clearRect: () => {},
      fillText: () => {},
      measureText: (t: string) => ({ width: t.length * 14 }),
    } as unknown as CanvasRenderingContext2D);
  }

  const down = (x: number, z: number): THREE.Ray =>
    new THREE.Ray(new THREE.Vector3(x, 5, z), new THREE.Vector3(0, -1, 0));

  function tileCentre(view: PhotoWallView, photo: number): [number, number] {
    const wall = view.root.getObjectByName('photo-wall-tiles') as THREE.Mesh;
    const positions = wall.geometry.getAttribute('position');
    let x = 0;
    let z = 0;
    for (let v = 0; v < 4; v++) {
      x += positions.getX(photo * 4 + v) / 4;
      z += positions.getZ(photo * 4 + v) / 4;
    }
    return [x, z];
  }

  function tileRed(view: PhotoWallView, photo: number): boolean {
    const wall = view.root.getObjectByName('photo-wall-tiles') as THREE.Mesh;
    const colors = wall.geometry.getAttribute('color');
    return colors.getX(photo * 4) > 0.95 && colors.getY(photo * 4) < 0.4;
  }

  it('shows a notice until the photos arrive, then the wall', () => {
    stubCanvas();
    const view = new PhotoWallView();
    const content = view.root.getObjectByName('photo-wall-content')!;

    expect(content.visible).toBe(false);
    expect(view.pickInspectable(down(0, 0))).toBeNull();
    view.showNotice('THE PHOTO SET IS NOT INSTALLED ON THIS SERVER');
    expect(content.visible).toBe(false);

    const set = makeTestPhotoSet({ kind: 'separable' });
    view.setPhotoSet(set);
    expect(content.visible).toBe(true);
    expect(() => view.setPhotoSet(set)).toThrow('already holds');
    const [x, z] = tileCentre(view, 3);
    expect(view.pickInspectable(down(x, z))).toBe('photo:3');

    // A notice takes the wall down again, and a hidden wall cannot be pointed at.
    view.showNotice('THE PHOTO SET COULD NOT BE LOADED');
    expect(content.visible).toBe(false);
    expect(view.pickInspectable(down(x, z))).toBeNull();
    view.dispose();
  });

  it('lays out one tile per training photo, class 0 left of the gap and class 1 right of it', () => {
    stubCanvas();
    const set = makeTestPhotoSet({ kind: 'separable' });
    const view = new PhotoWallView();
    view.setPhotoSet(set);
    const wall = view.root.getObjectByName('photo-wall-tiles') as THREE.Mesh;

    expect(wall.geometry.getAttribute('position').count).toBe(set.trainCount * 4);
    const seen = new Set<string>();
    for (let photo = 0; photo < set.trainCount; photo++) {
      const [x, z] = tileCentre(view, photo);
      expect(x > 0).toBe(set.labels[photo] === 1);
      seen.add(`${x.toFixed(3)},${z.toFixed(3)}`);
    }
    // No two photos share a place, and the held-out photos are not on the wall.
    expect(seen.size).toBe(set.trainCount);
    assertFiniteGeometry(view.root);
    view.dispose();
  });

  it('reddens exactly the photos the model has on the wrong side', () => {
    stubCanvas();
    const set = makeTestPhotoSet({ kind: 'xor' });
    const engine = new PhotoClassifierEngine(set);
    const view = new PhotoWallView();
    view.setPhotoSet(set);

    for (const steps of [0, 3, 40]) {
      while (engine.step < steps) engine.trainStep();
      const s = engine.snapshot();
      view.apply(s);
      let red = 0;
      for (let photo = 0; photo < set.trainCount; photo++) {
        expect(tileRed(view, photo)).toBe(s.wrong[photo] === 1);
        if (tileRed(view, photo)) red++;
      }
      expect(red).toBe(s.wrongCount);
    }
    assertFiniteGeometry(view.root);
    view.dispose();
  });

  it('draws each photo on the side of the score strip the model puts it', () => {
    stubCanvas();
    const set = makeTestPhotoSet({ kind: 'separable' });
    const engine = new PhotoClassifierEngine(set);
    const view = new PhotoWallView();
    view.setPhotoSet(set);
    const strip = view.root.getObjectByName('photo-wall-strip') as THREE.Mesh;
    const positions = strip.geometry.getAttribute('position');
    const colors = strip.geometry.getAttribute('color');
    /** Bars with any height, as [bin is right of the cut, bar is red]. */
    const bars = (): [boolean, boolean][] => {
      const out: [boolean, boolean][] = [];
      for (let quad = 0; quad < positions.count / 4; quad++) {
        const depth = Math.abs(positions.getZ(quad * 4 + 2) - positions.getZ(quad * 4));
        if (depth < 1e-6) continue;
        out.push([positions.getX(quad * 4) > 0, colors.getX(quad * 4) > 0.95 && colors.getY(quad * 4) < 0.4]);
      }
      return out;
    };

    // Untrained, every score is zero, which says class 0: all photos sit just left of the cut,
    // and the class-1 bar there is the red one.
    view.apply(engine.snapshot());
    expect(bars()).toEqual([
      [false, false],
      [false, true],
    ]);

    // Trained, the set is sorted: no red bars, class 0 left of the cut and class 1 right of it.
    runToEnd(engine);
    view.apply(engine.snapshot());
    const sorted = bars();
    expect(sorted.some(([, red]) => red)).toBe(false);
    expect(sorted.some(([right]) => right)).toBe(true);
    expect(sorted.some(([right]) => !right)).toBe(true);
    assertFiniteGeometry(view.root);
    view.dispose();
  });

  it('draws the share of photos wrong as a curve that grows with the run', () => {
    stubCanvas();
    const set = makeTestPhotoSet({ kind: 'xor' });
    const engine = new PhotoClassifierEngine(set);
    const view = new PhotoWallView();
    view.setPhotoSet(set);
    const curve = view.root.getObjectByName('photo-wall-curve') as THREE.Line;

    view.apply(engine.snapshot());
    expect(curve.geometry.drawRange.count).toBe(1);
    for (let i = 0; i < 7; i++) engine.trainStep();
    view.apply(engine.snapshot());
    expect(curve.geometry.drawRange.count).toBe(8);
    const positions = curve.geometry.getAttribute('position');
    expect(positions.getX(7)).toBeGreaterThan(positions.getX(0));
    view.dispose();
  });

  it('applies a snapshot that arrived before the photos did', () => {
    stubCanvas();
    const set = makeTestPhotoSet({ kind: 'xor' });
    const engine = new PhotoClassifierEngine(set);
    const view = new PhotoWallView();
    const s = engine.snapshot();
    view.apply(s);
    view.setPhotoSet(set);

    for (let photo = 0; photo < set.trainCount; photo++) expect(tileRed(view, photo)).toBe(s.wrong[photo] === 1);
    view.dispose();
  });

  it('refuses a snapshot of another photo set', () => {
    stubCanvas();
    const view = new PhotoWallView();
    view.setPhotoSet(makeTestPhotoSet({ kind: 'xor' }));
    const other = new PhotoClassifierEngine(makeTestPhotoSet({ kind: 'xor', count: 100, heldOut: 20 }));

    expect(() => view.apply(other.snapshot())).toThrow('holds 200 training photos');
    view.dispose();
  });

  it('picks the photo under the pointer and reports it', () => {
    stubCanvas();
    const set = makeTestPhotoSet({ kind: 'separable' });
    const hovers: (number | null)[] = [];
    const view = new PhotoWallView({ onPhotoHover: (photo) => hovers.push(photo) });
    view.setPhotoSet(set);
    view.apply(new PhotoClassifierEngine(set).snapshot());
    const highlight = view.root.getObjectByName('photo-wall-highlight')!;

    for (const photo of [0, 1, 57, 199]) {
      const [x, z] = tileCentre(view, photo);
      expect(view.pickInspectable(down(x, z))).toBe(`photo:${photo}`);
    }
    // The gap between the two blocks, and far off the wall, hold no photo.
    expect(view.pickInspectable(down(0, tileCentre(view, 0)[1]))).toBeNull();
    expect(view.pickInspectable(down(40, 40))).toBeNull();
    // A ray that would only meet the floor behind its origin hits nothing, even under a photo.
    const [behindX, behindZ] = tileCentre(view, 57);
    expect(
      view.pickInspectable(new THREE.Ray(new THREE.Vector3(behindX, -5, behindZ), new THREE.Vector3(0, -1, 0))),
    ).toBeNull();
    // Nor does a ray that runs along the floor.
    expect(
      view.pickInspectable(new THREE.Ray(new THREE.Vector3(behindX, 5, behindZ), new THREE.Vector3(1, 0, 0))),
    ).toBeNull();

    expect(view.selectedPhoto).toBe(0);
    view.onInspectableHover('photo:57', 10, 20);
    expect(view.selectedPhoto).toBe(57);
    expect(highlight.visible).toBe(true);
    view.onInspectableHover(null, 0, 0);
    expect(highlight.visible).toBe(false);
    // The enlarged photo stays on the last one pointed at.
    expect(view.selectedPhoto).toBe(57);
    expect(hovers).toEqual([57, null]);
    view.dispose();
  });

  it('frees every GPU resource it made', () => {
    stubCanvas();
    const set = makeTestPhotoSet({ kind: 'xor' });
    const engine = new PhotoClassifierEngine(set, { model: 'hidden' });
    const view = new PhotoWallView();
    const early = trackDisposals(view.root);
    view.setPhotoSet(set);
    const tracker = trackDisposals(view.root);
    for (let i = 0; i < 4; i++) {
      engine.trainStep();
      view.apply(engine.snapshot());
      view.update();
      tracker.track(view.root);
    }
    view.dispose();

    early.assertAllDisposed();
    tracker.assertAllDisposed();
  });
});
