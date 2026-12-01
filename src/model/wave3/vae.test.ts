import { describe, expect, it } from 'vitest';
import { Rng } from '../rng';
import { VaeEngine } from './vae';

describe('VaeEngine (Wave 3 Autoencoder & VAE)', () => {
  it('analytic gradients match central finite differences across all 10 VAE tensors', () => {
    const engine = new VaeEngine({
      seed: 41,
      mode: 'vae',
      sampleCount: 12,
      inputDim: 6,
      hiddenDim: 4,
      latentDim: 2,
      beta: 0.5,
    });

    const epsRng = new Rng(99);
    const fixedEps = new Float32Array(12 * 2);
    for (let i = 0; i < fixedEps.length; i++) fixedEps[i] = epsRng.gaussian();

    const grads = engine.computeGradients(fixedEps);
    const fdStep = 5e-4;

    const tensors: readonly [string, Float32Array, Float32Array][] = [
      ['WEnc1', engine.WEnc1, grads.dWEnc1],
      ['bEnc1', engine.bEnc1, grads.dbEnc1],
      ['WMu', engine.WMu, grads.dWMu],
      ['bMu', engine.bMu, grads.dbMu],
      ['WLogVar', engine.WLogVar, grads.dWLogVar],
      ['bLogVar', engine.bLogVar, grads.dbLogVar],
      ['WDec1', engine.WDec1, grads.dWDec1],
      ['bDec1', engine.bDec1, grads.dbDec1],
      ['WDec2', engine.WDec2, grads.dWDec2],
      ['bDec2', engine.bDec2, grads.dbDec2],
    ];

    for (const [, param, grad] of tensors) {
      const stride = Math.max(1, Math.floor(param.length / 6));
      for (let i = 0; i < param.length; i += stride) {
        const orig = param[i];
        param[i] = orig + fdStep;
        const pUp = param[i];
        const up = engine.evaluateLoss(fixedEps).totalLoss;
        param[i] = orig - fdStep;
        const pDown = param[i];
        const down = engine.evaluateLoss(fixedEps).totalLoss;
        param[i] = orig;

        const numeric = (up - down) / (pUp - pDown);
        expect(grad[i]).toBeCloseTo(numeric, 2);
      }
    }
  });

  it('matches finite differences cleanly in deterministic autoencoder mode with zero KL terms', () => {
    const ae = new VaeEngine({
      seed: 43,
      mode: 'autoencoder',
      sampleCount: 9,
      inputDim: 5,
      hiddenDim: 4,
      latentDim: 2,
      beta: 0.5,
    });
    const grads = ae.computeGradients();
    expect(grads.klLoss).toBe(0);
    expect(grads.dWLogVar.every((v) => v === 0)).toBe(true);
    expect(grads.dbLogVar.every((v) => v === 0)).toBe(true);

    const fdStep = 5e-4;
    for (const [param, grad] of [
      [ae.WEnc1, grads.dWEnc1],
      [ae.WMu, grads.dWMu],
      [ae.WDec1, grads.dWDec1],
      [ae.WDec2, grads.dWDec2],
    ] as const) {
      for (let i = 0; i < param.length; i += Math.max(1, Math.floor(param.length / 5))) {
        const orig = param[i];
        param[i] = orig + fdStep;
        const pUp = param[i];
        const up = ae.evaluateLoss().totalLoss;
        param[i] = orig - fdStep;
        const pDown = param[i];
        const down = ae.evaluateLoss().totalLoss;
        param[i] = orig;
        expect(grad[i]).toBeCloseTo((up - down) / (pUp - pDown), 2);
      }
    }
  });

  it('reduces reconstruction & total loss and decodes live latent probes', () => {
    const vae = new VaeEngine({ seed: 3004, mode: 'vae', learningRate: 0.035, beta: 0.1 });
    const initial = vae.snapshot();
    for (let i = 0; i < 180; i++) vae.trainStep();
    const trained = vae.snapshot();

    expect(trained.reconLoss).toBeLessThan(initial.reconLoss * 0.25);
    expect(trained.totalLoss).toBeLessThan(initial.totalLoss * 0.3);
    expect(trained.klLoss).toBeGreaterThanOrEqual(0);
    expect(trained.ellipsoids).toHaveLength(3);

    vae.setHyperparameter('probeX', 1.4);
    vae.setHyperparameter('probeY', -1.2);
    const probedA = vae.snapshot().probeReconstruction;
    const probedB = vae.decodeLatent([-1.4, 1.2]);
    expect(probedA).toHaveLength(8);
    expect(probedA.every(Number.isFinite)).toBe(true);
    let diffSq = 0;
    for (let i = 0; i < probedA.length; i++) diffSq += (probedA[i] - probedB[i]) ** 2;
    expect(diffSq).toBeGreaterThan(0.05);

    const ae = new VaeEngine({ seed: 3005, mode: 'autoencoder', learningRate: 0.04 });
    const aeInit = ae.snapshot().reconLoss;
    for (let i = 0; i < 150; i++) ae.trainStep();
    expect(ae.snapshot().reconLoss).toBeLessThan(aeInit * 0.15);
  });

  it('hydrates checkpoints atomically, continues deterministically, and validates hyperparameters', () => {
    const source = new VaeEngine({ seed: 55, mode: 'vae' });
    for (let i = 0; i < 10; i++) source.trainStep();
    const checkpoint = source.getWeights();

    const restored = new VaeEngine({ seed: 55, mode: 'vae' });
    restored.loadWeights(checkpoint);
    source.trainStep();
    restored.trainStep();
    expect(restored.getWeights()).toEqual(source.getWeights());

    const before = restored.getWeights();
    expect(() => restored.loadWeights({ WEnc1: new Float32Array(1) })).toThrow(/exactly/);
    expect(() =>
      restored.loadWeights({ ...before, bDec2: new Float32Array(1) }),
    ).toThrow(/length/);
    expect(restored.getWeights()).toEqual(before);

    expect(() => restored.setHyperparameter('learningRate', 0)).toThrow();
    expect(() => restored.setHyperparameter('beta', -0.1)).toThrow();
    expect(() => restored.setHyperparameter('probeX', Number.NaN)).toThrow();
  });
});
