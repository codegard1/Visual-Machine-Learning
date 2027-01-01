import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import script from '../../../scripts/photo-set-build.py?raw';
import { decodePhotoSet, parsePhotoSetDocument } from '../../datasets/photoSet';
import { makeTestPhotoSet } from '../../datasets/photoSetTestKit';
import { Rng } from '../../model/rng';
import { stageText } from '../../scene/textSprite';
import { stripGlossaryMarkup } from '../glossary';
import type { Chapter01BeatId, Chapter01Dataset, FoldActivation } from '../types';
import { PerceptronFoldEngine, fewestLinearErrors, type SpaceFoldPayload } from './perceptronFoldEngine';
import { MEMORISED_BELOW, foldHint, photoHint, verdictBanner } from './perceptronHints';
import { CHAPTER_01_BEATS } from './perceptronXorBeats';
import {
  PERCEPTRON_PHOTOS_PER_STEP,
  PHOTO_HIDDEN_UNITS,
  PHOTO_STEP_BUDGET,
  PhotoClassifierEngine,
  type PhotoModel,
} from './photoClassifierEngine';
import { SpaceFoldView } from './spaceFoldView';

/**
 * Every number and every named behaviour in Chapter 01's text, its banner and its hints is measured
 * here from the engines that draw the beats.
 */

const SEED = 1958;
const DATASETS: readonly Chapter01Dataset[] = ['or', 'and', 'linear-blobs', 'xor-corners', 'xor-cloud', 'rings'];
const FLOOR_BEATS: readonly Chapter01BeatId[] = ['01-linear', '02-xor', '03-fold', '04-toy'];

function beat(id: Chapter01BeatId) {
  const spec = CHAPTER_01_BEATS.find((candidate) => candidate.id === id);
  if (!spec) throw new Error(`no beat ${id}`);
  return spec;
}

/** Everything a beat says, with the glossary markup taken out. */
function text(id: Chapter01BeatId): string {
  const spec = beat(id);
  const parts = [
    spec.lede,
    spec.equation,
    ...(spec.equationParts ?? []).flatMap((part) => [part.text, part.label ?? '', part.gloss ?? '']),
    ...spec.narrative,
    spec.prompt,
  ];
  return stripGlossaryMarkup(parts.join(' '));
}

/** The floor position of every point as `x, z` pairs: a straight line there is a straight line in the inputs. */
function floorPoints(s: SpaceFoldPayload): Float32Array {
  const out = new Float32Array(s.totalCount * 2);
  for (let i = 0; i < s.totalCount; i++) {
    out[i * 2] = s.positions2D[i * 3];
    out[i * 2 + 1] = s.positions2D[i * 3 + 2];
  }
  return out;
}

/**
 * The fewest points wrong over lines that exist: every threshold along each of `angles` directions,
 * either side called class 1. It can never be lower than the true minimum.
 */
function fewestOverSweep(points: Float32Array, labels: Int32Array, angles: number): number {
  const n = labels.length;
  let ones = 0;
  for (let i = 0; i < n; i++) ones += labels[i];
  let best = n;
  for (let a = 0; a < angles; a++) {
    const theta = (Math.PI * a) / angles;
    const along = Array.from({ length: n }, (_, i) => ({
      at: Math.cos(theta) * points[i * 2] + Math.sin(theta) * points[i * 2 + 1],
      label: labels[i],
    })).sort((p, q) => p.at - q.at);
    let onesBefore = 0;
    let zerosBefore = 0;
    for (let k = 0; k <= n; k++) {
      best = Math.min(best, onesBefore + (n - ones - zerosBefore), zerosBefore + (ones - onesBefore));
      if (k < n) {
        if (along[k].label === 1) onesBefore++;
        else zerosBefore++;
      }
    }
  }
  return best;
}

describe('Chapter 01 text: the numbers and names are the ones the engine gives', () => {
  it('counts the fewest points any line leaves wrong, and lines that exist reach that count', () => {
    for (const seed of [SEED, 7, 42]) {
      for (const dataset of DATASETS) {
        const s = new PerceptronFoldEngine({ seed, mode: 'perceptron', dataset }).snapshot();
        const points = floorPoints(s);
        // The same count from the drawn positions, and from lines that exist.
        expect(fewestLinearErrors(points, s.labels), `${dataset} ${seed}`).toBe(s.bestLinearErrorCount);
        expect(fewestOverSweep(points, s.labels, 1440), `${dataset} ${seed}`).toBe(s.bestLinearErrorCount);
      }
    }
    const best = (dataset: Chapter01Dataset): number =>
      new PerceptronFoldEngine({ seed: SEED, mode: 'perceptron', dataset }).snapshot().bestLinearErrorCount;
    expect(best('or')).toBe(0);
    expect(best('and')).toBe(0);
    expect(best('linear-blobs')).toBe(0);
    expect(best('xor-corners')).toBe(1);
    expect(best('xor-cloud')).toBe(9);
    expect(best('rings')).toBeGreaterThan(0);
  });

  it('counts by hand-checked examples, whichever side of the line is class 1', () => {
    expect(fewestLinearErrors([], [])).toBe(0);
    expect(fewestLinearErrors([0, 0, 1, 1, 2, 0], [1, 1, 1])).toBe(0);
    // The four XOR corners.
    expect(fewestLinearErrors([-1, -1, -1, 1, 1, -1, 1, 1], [0, 1, 1, 0])).toBe(1);
    // Two class-0 points with a triangle of class 1 across the segment between them: a line can give up one end.
    expect(fewestLinearErrors([0, 0, 1, 0.1, 2, -0.1, 3, 0.1, 4, 0], [0, 1, 1, 1, 0])).toBe(1);
    // y = 1.5 − 5x sorts these five, with class 0 above it: the count has to try both sides of a line.
    expect(fewestLinearErrors([0, 2, 0, 1, 1, -3, -1, -2, -3, -2], [0, 1, 0, 1, 1])).toBe(0);
    const above = (x: number, y: number): boolean => y > 1.5 - 5 * x;
    expect([above(0, 2), above(0, 1), above(1, -3), above(-1, -2), above(-3, -2)]).toEqual([true, false, true, false, false]);
  });

  it('beat 02: no line gets XOR below 1 of 4 wrong, by hand or by the rule', () => {
    expect(text('02-xor')).toContain('can never score better than 3 of 4 (75%)');
    expect(text('02-xor')).toContain('it never drops below 1 wrong');
    // The text no longer says that fixing any corner breaks another: from 2 wrong, a fix can leave 1.
    expect(text('02-xor')).not.toContain('fixing any corner');

    const engine = new PerceptronFoldEngine({ seed: SEED, mode: 'perceptron', dataset: 'xor-corners' });
    const rng = new Rng(11);
    const seen = new Set<number>();
    for (let i = 0; i < 4000; i++) {
      engine.setLinearWeights(rng.gaussian(), rng.gaussian(), rng.gaussian());
      seen.add(engine.snapshot().errorCount);
    }
    // Every line the reader can drag to leaves 1, 2 or 3 of the four corners wrong.
    expect([...seen].sort()).toEqual([1, 2, 3]);

    engine.reset();
    const during = new Set<number>();
    for (let step = 0; step <= 200; step++) {
      during.add(engine.snapshot().errorCount);
      engine.trainStep();
    }
    // Rosenblatt's rule does visit 2 wrong, which the old banner called "2 unsolvable errors".
    expect([...during].sort()).toEqual([1, 2]);
  });

  it('labels each corner with the coordinates the cut is written in', () => {
    for (const dataset of ['or', 'and', 'xor-corners'] as const) {
      const engine = new PerceptronFoldEngine({ seed: SEED, mode: 'perceptron', dataset });
      for (let step = 0; step < 40 && engine.snapshot().errorCount > 0; step++) engine.trainStep();
      const s = engine.snapshot();
      const { w1, w2, bias } = s.linearModel!;
      expect(s.pointLabels).toHaveLength(4);
      for (let i = 0; i < 4; i++) {
        const match = /^\(([−+])1,([−+])1\)→([01])$/.exec(s.pointLabels![i]);
        expect(match, s.pointLabels![i]).not.toBeNull();
        const x1 = match![1] === '+' ? 1 : -1;
        const x2 = match![2] === '+' ? 1 : -1;
        // The label names the point it is drawn on, and its class.
        expect(Math.sign(s.positions2D[i * 3])).toBe(x1);
        expect(Math.sign(-s.positions2D[i * 3 + 2])).toBe(x2);
        expect(Number(match![3])).toBe(s.labels[i]);
        // Put the labelled numbers into the equation on stage and it gives the side the point is on.
        expect(w1 * x1 + w2 * x2 + bias >= 0 ? 1 : 0).toBe(s.predictions[i]);
      }
      // On a solved gate that is the class on the label.
      if (dataset !== 'xor-corners') expect(s.errorCount).toBe(0);
    }
    for (const id of FLOOR_BEATS) expect(text(id)).not.toMatch(/\(0,0\)|\(0,1\)|\(1,0\)|\(1,1\)/);
    expect(text('01-linear')).toContain('−1 for off and +1 for on');
    expect(text('02-xor')).toContain('(−1,−1),(+1,+1) → 0');
    expect(text('02-xor')).toContain('(−1,+1),(+1,−1) → 1');
  });

  it('beat 03: the sheet passes between the amber and the green points, which are not lifted apart by height', () => {
    expect(text('03-fold')).toContain('until one flat cyan sheet passes between them');
    expect(text('03-fold')).not.toMatch(/lifts|pressing/);

    const engine = new PerceptronFoldEngine({
      seed: SEED,
      mode: 'mlp-fold',
      dataset: 'xor-cloud',
      activation: 'tanh',
      hiddenUnits: 3,
    });
    for (let step = 0; step < 200 && !engine.snapshot().converged; step++) engine.trainStep();
    const s = engine.snapshot();
    expect(s.errorCount).toBe(0);
    const [nx, ny, nz] = s.plane3D!.normal;
    let lowestAmber = Infinity;
    let highestGreen = -Infinity;
    for (let i = 0; i < s.totalCount; i++) {
      const side = nx * s.positions3D[i * 3] + ny * s.positions3D[i * 3 + 1] + nz * s.positions3D[i * 3 + 2] + s.plane3D!.offset;
      // Amber on one side of the sheet, green on the other.
      expect(side > 0).toBe(s.labels[i] === 1);
      const height = s.positions3D[i * 3 + 1];
      if (s.labels[i] === 1) lowestAmber = Math.min(lowestAmber, height);
      else highestGreen = Math.max(highestGreen, height);
    }
    // Height does not tell them apart: some green point stands above some amber one.
    expect(highestGreen).toBeGreaterThan(lowestAmber);
  });

  it('beat 05: the counts in the text are the ones the build script and the engine use', () => {
    const said = text('05-photos');
    const constant = (name: string): number => Number(new RegExp(`^${name} = (\\d+)$`, 'm').exec(script)![1]);
    const side = constant('SIZE');
    expect(said).toContain(`${(2 * constant('TRAIN_PER_CLASS')).toLocaleString('en-US')} small photographs`);
    expect(said).toContain(`${side} × ${side}`);
    expect(said).toContain(`${side * side} coordinates`);
    expect(said).toContain(`hidden layer of ${PHOTO_HIDDEN_UNITS} neurons sorts all ${(2 * constant('TRAIN_PER_CLASS')).toLocaleString('en-US')}`);
    // The text says the build script checks that no flat cut sorts the set: the script does, and stops otherwise.
    expect(said).toContain('The script that builds it checks');
    expect(said).not.toContain('linear program');
    expect(script).toMatch(/blend = shared_blend\(pixels\[~is_dog\], pixels\[is_dog\]\)\n\s+if blend is None:\n\s+raise SystemExit/);
  });
});

describe('Chapter 01 floor: every hint and banner is true of the snapshot it is shown with', () => {
  const setups: readonly { mode: 'perceptron' | 'mlp-fold'; activation: FoldActivation }[] = [
    { mode: 'perceptron', activation: 'tanh' },
    { mode: 'mlp-fold', activation: 'tanh' },
    { mode: 'mlp-fold', activation: 'relu' },
  ];

  it('says so on every set, in either mode, on all four beats, at every step of a run', () => {
    let hints = 0;
    for (const dataset of DATASETS) {
      for (const setup of setups) {
        const engine = new PerceptronFoldEngine({ seed: SEED, dataset, hiddenUnits: 3, ...setup });
        for (let step = 0; step <= 60; step++) {
          const s = engine.snapshot();
          const where = `${dataset} ${setup.mode} ${setup.activation} step ${step}`;
          const best = s.bestLinearErrorCount;
          const line = s.mode === 'perceptron';
          // No line does better than the best line, the run's own lines included.
          if (line) expect(s.errorCount, where).toBeGreaterThanOrEqual(best);

          for (const id of FLOOR_BEATS) {
            const hint = foldHint(id, s);
            const said = hint?.text ?? '';
            if (hint) hints++;
            const onLineBeat = id === '01-linear' || id === '02-xor';
            const sorted = onLineBeat && line && s.errorCount === 0;
            const atBest = id === '02-xor' && line && best > 0 && s.errorCount === best;
            const aboveBest = id === '02-xor' && line && best > 0 && s.errorCount > best;
            const folded = !onLineBeat && !line && s.errorCount === 0;

            expect(said.includes('one straight line is enough'), where).toBe(sorted);
            expect(said.includes('no straight line does better'), where).toBe(atBest);
            expect(said.includes('can get down to'), where).toBe(aboveBest);
            expect(said.includes('Solved:'), where).toBe(folded);
            expect(hint === null, where).toBe(!(sorted || atBest || aboveBest || folded));

            if (sorted || folded) expect(said).toContain(`ll ${s.totalCount} points are on the right side`);
            if (atBest || aboveBest) expect(said).toContain(`${s.errorCount} of ${s.totalCount} wrong`);
            if (aboveBest) expect(said).toContain(`get down to ${best} wrong and no lower`);
            if (atBest) expect(said).toContain(best === 1 ? 'fix this one' : 'fix any of them');
            expect(said.includes('a curved boundary'), where).toBe(folded && s.activation === 'tanh');
            expect(said.includes('a boundary of straight pieces'), where).toBe(folded && s.activation === 'relu');
            expect(said).not.toMatch(/—|Stuck at|100% separated/);
          }

          const banner = verdictBanner(s);
          const wall = line && (dataset === 'xor-corners' || dataset === 'xor-cloud') && s.errorCount > 0;
          expect(banner.text.startsWith('SEPARATED'), where).toBe(s.errorCount === 0);
          expect(banner.tone === 'solved', where).toBe(s.errorCount === 0);
          expect(banner.text.startsWith('XOR WALL'), where).toBe(wall);
          expect(banner.text.startsWith('STEP'), where).toBe(s.errorCount > 0 && !wall);
          expect(banner.text).not.toContain('UNSOLVABLE');
          if (wall) {
            expect(banner.text).toContain(`${s.errorCount} OF ${s.totalCount} WRONG`);
            expect(banner.text.includes('NO LINE DOES BETTER'), where).toBe(s.errorCount === best);
            expect(banner.text.includes(`BEST ANY LINE CAN DO: ${best} WRONG`), where).toBe(s.errorCount > best);
          }
          if (s.errorCount === 0) expect(banner.text).toContain(`${s.totalCount}/${s.totalCount} (100%)`);
          engine.trainStep();
        }
      }
    }
    expect(hints).toBeGreaterThan(200);
  });

  it('shows each kind of hint on the beat that opens on it', () => {
    const open = (config: ConstructorParameters<typeof PerceptronFoldEngine>[0], steps: number): SpaceFoldPayload => {
      const engine = new PerceptronFoldEngine({ seed: SEED, ...config });
      for (let i = 0; i < steps; i++) engine.trainStep();
      return engine.snapshot();
    };
    expect(foldHint('01-linear', open({ mode: 'perceptron', dataset: 'or' }, 0))).toBeNull();
    expect(foldHint('01-linear', open({ mode: 'perceptron', dataset: 'or' }, 5))?.text).toBe(
      'All 4 points are on the right side: one straight line is enough for this set.',
    );
    expect(foldHint('02-xor', open({ mode: 'perceptron', dataset: 'xor-corners' }, 0))?.text).toBe(
      '1 of 4 wrong, and no straight line does better: fix this one and another goes wrong.',
    );
    expect(foldHint('02-xor', open({ mode: 'perceptron', dataset: 'xor-corners' }, 2))?.text).toBe(
      '2 of 4 wrong. A straight line can get down to 1 wrong and no lower.',
    );
    expect(verdictBanner(open({ mode: 'perceptron', dataset: 'xor-corners' }, 2)).text).toBe(
      'XOR WALL · 2 OF 4 WRONG · BEST ANY LINE CAN DO: 1 WRONG',
    );
    expect(verdictBanner(open({ mode: 'perceptron', dataset: 'xor-cloud' }, 0)).text).toBe(
      'XOR WALL · 9 OF 36 WRONG · NO LINE DOES BETTER',
    );
    const fold = { mode: 'mlp-fold', dataset: 'xor-cloud', activation: 'tanh', hiddenUnits: 3 } as const;
    expect(foldHint('03-fold', open(fold, 0))).toBeNull();
    expect(foldHint('03-fold', open(fold, 13))?.text).toBe(
      'Solved: all 36 points are on the right side. The cut is one flat sheet in the folded space and a curved boundary on the floor.',
    );
    // A hidden layer staged on a line beat gets no line hint.
    expect(foldHint('01-linear', open(fold, 13))).toBeNull();
  });
});

describe('Chapter 01 stage: what is drawn on the floor is what was computed', () => {
  interface ViewInternals {
    readonly verdictBanner: { setText(text: string, color: THREE.Color): void };
    readonly pointLabelSprites: readonly { readonly sprite: THREE.Sprite; readonly index: number }[];
  }

  it('draws the computed banner, and each corner label beside its point', () => {
    const view = new SpaceFoldView();
    const internals = view as unknown as ViewInternals;
    const drawn: string[] = [];
    const setText = internals.verdictBanner.setText.bind(internals.verdictBanner);
    internals.verdictBanner.setText = (text, color) => {
      drawn.push(text);
      setText(text, color);
    };

    const engine = new PerceptronFoldEngine({ seed: SEED, mode: 'perceptron', dataset: 'xor-corners' });
    for (let step = 0; step < 6; step++) {
      const s = engine.snapshot();
      view.apply(s);
      view.update(1);
      expect(drawn.at(-1)).toBe(stageText(verdictBanner(s).text));
      engine.trainStep();
    }
    expect(new Set(drawn).size).toBe(2);

    const s = engine.snapshot();
    view.apply(s);
    view.update(1);
    expect(internals.pointLabelSprites).toHaveLength(4);
    for (const { sprite, index } of internals.pointLabelSprites) {
      const x = s.positions2D[index * 3];
      const z = s.positions2D[index * 3 + 2];
      // Level with its point across the floor, and further from the centre: the marker does not cover it.
      expect(sprite.position.x).toBeCloseTo(x, 5);
      expect(Math.sign(sprite.position.z)).toBe(Math.sign(z));
      expect(Math.abs(sprite.position.z) - Math.abs(z)).toBeGreaterThan(0.3);
    }
    view.dispose();
  });
});

describe('Chapter 01 photo wall: every hint is true of the run it is shown with', () => {
  const kinds = ['separable', 'xor', 'noise', 'offset'] as const;
  const models: readonly PhotoModel[] = ['perceptron', 'hidden'];

  it('says so for both models on every kind of set, at every step', () => {
    const shown = new Set<string>();
    for (const kind of kinds) {
      const set = makeTestPhotoSet({ kind, count: 120, heldOut: 40 });
      const ones = Array.from(set.labels.slice(0, set.trainCount)).filter((label) => label === 1).length;
      for (const model of models) {
        const engine = new PhotoClassifierEngine(set, { seed: SEED, model });
        let before = Uint8Array.from(engine.snapshot().wrong);
        for (;;) {
          const s = engine.snapshot();
          const where = `${kind} ${model} step ${s.step}`;
          const said = photoHint(s, set.classes).text;
          const total = s.trainCount.toLocaleString('en-US');

          // What the last step did, counted here from the two walls.
          let fixed = 0;
          let broken = 0;
          for (let i = 0; i < s.trainCount; i++) {
            if (before[i] === 1 && s.wrong[i] === 0) fixed++;
            if (before[i] === 0 && s.wrong[i] === 1) broken++;
          }
          expect(s.fixedLastStep, where).toBe(fixed);
          expect(s.brokenLastStep, where).toBe(broken);
          expect(s.bestWrongCount, where).toBeLessThanOrEqual(s.wrongCount);
          if (s.step === 0) expect(s.startWrongCount).toBe(s.wrongCount);

          const untrained = s.step === 0;
          const clear = !untrained && s.wrongCount === 0;
          const done = !untrained && s.finished && s.wrongCount > 0;
          const midRun = !untrained && !s.finished;
          expect(said.startsWith('Untrained'), where).toBe(untrained);
          expect(said.startsWith(`All ${total} photos are on the right side after ${s.step} steps`), where).toBe(clear);
          expect(said.startsWith('Run complete'), where).toBe(done);
          expect(said).not.toMatch(/cannot sort|and falling|Each correction|shown every photo/);

          if (model === 'perceptron') {
            if (untrained) {
              // Zero weights give every photo a total of zero, which is the first class.
              expect(said).toContain('calls every photo a CAT and is wrong about every DOG');
              expect(s.wrongCount).toBe(ones);
            }
            expect(said.includes('one flat cut sorts this set'), where).toBe(clear);
            if (midRun) {
              expect(said).toBe(
                `${s.wrongCount} of ${total} wrong. The last step moved ${fixed} to the right side and ${broken} to the wrong side.`,
              );
            }
            if (done) {
              expect(s.step).toBe(PHOTO_STEP_BUDGET);
              expect(s.presentations).toBe(PHOTO_STEP_BUDGET * PERCEPTRON_PHOTOS_PER_STEP);
              expect(said).toBe(
                `Run complete: ${s.presentations.toLocaleString('en-US')} photos shown, ${s.updates.toLocaleString('en-US')} corrections, and ${s.wrongCount} of ${total} are still on the wrong side. The fewest at any step was ${s.bestWrongCount}.`,
              );
            }
          } else {
            const share = s.heldOutRight / s.heldOutCount;
            if (midRun) {
              const trend =
                s.wrongCount < s.startWrongCount
                  ? `down from ${s.startWrongCount} at the start`
                  : s.wrongCount > s.startWrongCount
                    ? `up from ${s.startWrongCount} at the start`
                    : 'the same as at the start';
              expect(said).toBe(
                `${s.wrongCount} of ${total} wrong, ${trend}. The output combines ${PHOTO_HIDDEN_UNITS} cuts instead of making one.`,
              );
            }
            // A verdict on what was learned is given only once the set is fitted.
            expect(said.includes('memorised'), where).toBe(clear && share < MEMORISED_BELOW);
            expect(said.includes('carries over'), where).toBe(clear && share >= MEMORISED_BELOW);
            if (clear || done) expect(said).toContain(`Of ${s.heldOutCount} photos it was never shown it gets ${s.heldOutRight} right`);
            if (done) expect(said).toContain(`${s.wrongCount} of ${total} still wrong`);
          }
          shown.add(`${model}:${untrained ? 'untrained' : clear ? 'clear' : done ? 'done' : 'mid'}`);
          if (s.finished) break;
          before = Uint8Array.from(s.wrong);
          engine.trainStep();
        }
      }
    }
    // Every kind of hint came up somewhere in the sweep.
    expect([...shown].sort()).toEqual([
      'hidden:clear',
      'hidden:mid',
      'hidden:untrained',
      'perceptron:clear',
      'perceptron:done',
      'perceptron:mid',
      'perceptron:untrained',
    ]);
  }, 60_000);

  it('compares the count now with the count at the start, whichever way it went', () => {
    const set = makeTestPhotoSet({ kind: 'noise', count: 100, heldOut: 40 });
    const engine = new PhotoClassifierEngine(set, { seed: SEED, model: 'hidden' });
    engine.trainStep();
    const s = engine.snapshot();
    const said = (wrongCount: number): string => photoHint({ ...s, finished: false, wrongCount }, set.classes).text;
    expect(said(s.startWrongCount - 1)).toContain(`wrong, down from ${s.startWrongCount} at the start.`);
    expect(said(s.startWrongCount + 1)).toContain(`wrong, up from ${s.startWrongCount} at the start.`);
    expect(said(s.startWrongCount)).toContain('wrong, the same as at the start.');
  });

  it('reports a hidden layer that runs out of steps without calling the set memorised', () => {
    const set = makeTestPhotoSet({ kind: 'noise', count: 100, heldOut: 40 });
    const engine = new PhotoClassifierEngine(set, { seed: SEED, model: 'hidden' });
    engine.trainStep();
    const s = { ...engine.snapshot(), finished: true };
    expect(s.wrongCount).toBeGreaterThan(0);
    expect(photoHint(s, set.classes).text).toBe(
      `Run complete: ${s.wrongCount} of 60 still wrong. Of 40 photos it was never shown it gets ${s.heldOutRight} right.`,
    );
  });
});

/**
 * The photographs are not in the repository (see the README), so what the text says about them can
 * only be measured where they are installed. The build script's own check covers the rest.
 */
const installed = Object.values(
  import.meta.glob('../../../data/datasets/cats-dogs-16.json', { eager: true, import: 'default' }),
)[0];

describe('Chapter 01 beat 05 on the installed photographs', () => {
  it.runIf(installed !== undefined)(
    'one neuron never clears the wall, and the hidden layer clears it without learning much that carries over',
    () => {
      const set = decodePhotoSet(parsePhotoSetDocument(installed));
      const said = text('05-photos');
      expect(said).toContain('watch the red tiles move about without clearing');
      expect(said).toContain('Read NEW PHOTOS RIGHT to see how much of that carries over');

      const neuron = new PhotoClassifierEngine(set, { seed: SEED, model: 'perceptron' });
      while (!neuron.finished) {
        neuron.trainStep();
        expect(neuron.snapshot().wrongCount).toBeGreaterThan(0);
      }
      expect(neuron.snapshot().step).toBe(PHOTO_STEP_BUDGET);
      expect(photoHint(neuron.snapshot(), set.classes).text).toContain('are still on the wrong side');

      const hidden = new PhotoClassifierEngine(set, { seed: SEED, model: 'hidden' });
      while (!hidden.finished) hidden.trainStep();
      const end = hidden.snapshot();
      expect(end.wrongCount).toBe(0);
      expect(end.step).toBeLessThan(PHOTO_STEP_BUDGET);
      expect(end.heldOutRight / end.heldOutCount).toBeLessThan(MEMORISED_BELOW);
      expect(photoHint(end, set.classes).text).toContain('it has memorised this set');
    },
    60_000,
  );
});
