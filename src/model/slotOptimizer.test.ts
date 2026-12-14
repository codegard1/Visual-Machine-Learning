import { describe, expect, it } from 'vitest';
import { AlgorithmRegistry } from './registry';
import { SlotOptimizer } from './slotOptimizer';
import { decodeStageRecord, encodeStageRecord, splitStageRecord, STAGE_RECORD_KEY, withStageRecord } from './stageRecord';
import { LR_STEP_EVERY } from './trainer';
import { MlpEngine } from './wave3/mlp';
import { TransformerEngine } from './wave3/transformer';

const CORES = ['mlp-space-folding', 'tiny-cnn-2d', 'tiny-transformer', 'autoencoder-vae'] as const;

describe('SlotOptimizer (#40)', () => {
  it('applies each update rule and clears state on a swap', () => {
    const m = new Float32Array(1);
    const v = new Float32Array(1);
    const opt = new SlotOptimizer('sgd');
    opt.beginStep(0.1);
    expect(opt.delta(0, 2, m, v)).toBeCloseTo(0.2);

    opt.setHyperparameter('optimizer', 'momentum', m, v);
    opt.beginStep(0.1);
    expect(opt.delta(0, 2, m, v)).toBeCloseTo(0.2);
    opt.beginStep(0.1);
    expect(opt.delta(0, 2, m, v)).toBeCloseTo(0.38);

    opt.setHyperparameter('optimizer', 'adam', m, v);
    expect(m[0]).toBe(0);
    opt.beginStep(0.1);
    // Bias-corrected Adam takes a step of about the learning rate, whatever the gradient scale.
    expect(opt.delta(0, 50, m, v)).toBeCloseTo(0.1, 4);

    opt.setHyperparameter('optimizer', 'rmsprop', m, v);
    opt.beginStep(0.1);
    expect(opt.delta(0, 3, m, v)).toBeGreaterThan(0);

    expect(opt.setHyperparameter('beta', 1, m, v)).toBe(false);
    expect(() => opt.setHyperparameter('optimizer', 'lion', m, v)).toThrow();
    expect(() => opt.setHyperparameter('lrPolicy', 'bandit', m, v)).toThrow();
  });

  it('runs the LR schedule from the step it was mounted', () => {
    const m = new Float32Array(1);
    const v = new Float32Array(1);
    const opt = new SlotOptimizer('sgd');
    for (let i = 0; i < 30; i++) opt.beginStep(1);
    opt.setHyperparameter('lrPolicy', 'step', m, v);
    expect(opt.lrMultiplier).toBe(1);
    for (let i = 0; i < LR_STEP_EVERY; i++) opt.beginStep(1);
    expect(opt.lrMultiplier).toBe(0.5);
    opt.beginStep(1);
    expect(opt.delta(0, 1, m, v)).toBeCloseTo(0.5);
  });

  it.each(CORES)('%s exposes optimizer and LR policy as hot swaps that keep training', (id) => {
    const entry = new AlgorithmRegistry().get(id);
    const engine = entry.createEngine(7, { optimizer: 'rmsprop', lrPolicy: 'cosine' });
    expect(engine.getHyperparameters()).toMatchObject({ optimizer: 'rmsprop', lrPolicy: 'cosine' });
    for (let i = 0; i < 5; i++) engine.trainStep();
    for (const optimizer of ['sgd', 'momentum', 'adam']) {
      const stepBefore = engine.step;
      engine.setHyperparameter('optimizer', optimizer);
      expect(engine.step).toBe(stepBefore);
      for (let i = 0; i < 3; i++) engine.trainStep();
      expect(engine.getHyperparameters().optimizer).toBe(optimizer);
      expect(Number.isFinite(entry.summarize(engine.snapshot(), engine).loss)).toBe(true);
    }
    // Weights round-trip under whichever rule is mounted.
    const weights = engine.getWeights();
    engine.trainStep();
    engine.loadWeights(weights);
    expect(engine.getWeights()).toEqual(weights);
  });

  it('the transformer takes a catalog corpus and applies a swap on rebuild', () => {
    const registry = new AlgorithmRegistry();
    const entry = registry.get('tiny-transformer');
    const base = entry.createEngine(1, {}) as TransformerEngine;
    expect(base.getHyperparameters().corpus).toBe('cad-manual');
    base.setHyperparameter('corpus', 'names');
    // The live model keeps its vocabulary; the request is carried to the rebuilt engine.
    expect(base.getHyperparameters().corpus).toBe('names');
    const rebuilt = entry.createEngine(2, base.getHyperparameters()) as TransformerEngine;
    expect(rebuilt.vocab.size).not.toBe(base.vocab.size);
    rebuilt.trainStep();
    expect(Number.isFinite(rebuilt.snapshot().loss)).toBe(true);
    expect(() => base.setHyperparameter('corpus', 'nope')).toThrow();
  });
});

describe('checkpoint stage record (#40)', () => {
  it('round-trips the mounted hot-swap components through the weight map', () => {
    const weights = { W: new Float32Array([1, 2]) };
    const saved = withStageRecord(weights, { optimizer: 'adam', activation: 'relu', lrPolicy: 'step', corpus: 'names', probe: 'pca-svd', learningRate: 0.1 });
    expect(Object.keys(saved)).toEqual(['W', STAGE_RECORD_KEY]);
    const { weights: params, stage } = splitStageRecord(saved);
    expect(params).toEqual(weights);
    expect(stage).toEqual({ optimizer: 'adam', activation: 'relu', lrPolicy: 'step' });
  });

  it('leaves weights alone when there is nothing to record and ignores malformed records', () => {
    expect(encodeStageRecord({ learningRate: 0.1 })).toBeNull();
    expect(Object.keys(withStageRecord({ W: new Float32Array(1) }, {}))).toEqual(['W']);
    expect(splitStageRecord({ W: new Float32Array(1) }).stage).toEqual({});
    expect(decodeStageRecord(new Float32Array([1, 2, 3]))).toEqual({});
    expect(decodeStageRecord(new Float32Array(600).fill(65))).toEqual({});
    const text = 'optimizer=<script>;bogus=adam;lrPolicy=cosine';
    expect(decodeStageRecord(Float32Array.from(text, (c) => c.charCodeAt(0)))).toEqual({ lrPolicy: 'cosine' });
  });

  it('restores the rule and schedule clocks of a mid-run swap with a checkpoint', () => {
    const run = (): MlpEngine => {
      const engine = new MlpEngine({ seed: 9, optimizer: 'sgd' });
      for (let i = 0; i < 40; i++) engine.trainStep();
      engine.setHyperparameter('optimizer', 'adam');
      engine.setHyperparameter('lrPolicy', 'cosine');
      for (let i = 0; i < 5; i++) engine.trainStep();
      return engine;
    };
    const source = run();
    expect(source.getStageClocks()).toEqual({ ruleSteps: 5, policySteps: 5 });
    const saved = withStageRecord(source.getWeights(), source.getHyperparameters(), source.getStageClocks());

    const { weights, clocks } = splitStageRecord(saved);
    expect(clocks).toEqual({ ruleSteps: 5, policySteps: 5 });
    const restored = new MlpEngine({ seed: 9, optimizer: 'adam', lrPolicy: 'cosine' });
    restored.loadWeights(weights as ReturnType<MlpEngine['getWeights']>);
    restored.setStageClocks(clocks!);
    source.trainStep();
    restored.trainStep();
    expect(restored.getWeights()).toEqual(source.getWeights());

    // Checkpoints from before clocks were recorded, or with a damaged record, fall back to the step.
    expect(splitStageRecord(source.getWeights()).clocks).toBeNull();
    expect(splitStageRecord({ 'meta.clocks': new Float32Array([1.5, -2]) }).clocks).toBeNull();
  });
});
