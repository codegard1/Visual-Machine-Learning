import { describe, expect, it } from 'vitest';
import { TransformerEngine } from './transformer';

describe('TransformerEngine (Wave 3 Tiny Causal Transformer)', () => {
  it('analytic gradients match central finite differences across all 16 transformer parameter tensors', () => {
    const engine = new TransformerEngine({
      seed: 31,
      corpus: 'abcdeabcdeabcd',
      blockSize: 4,
      embedDim: 6,
      headCount: 2,
      ffnDim: 8,
      batchSize: 2,
    });

    const inputs = engine.vocab.encode('abcdbcde');
    const targets = engine.vocab.encode('bcdecdea');
    const grads = engine.computeGradients(inputs, targets, 2);
    const eps = 5e-4;

    const tensors: readonly [string, Float32Array, Float32Array][] = [
      ['tokEmb', engine.tokEmb, grads.dTokEmb],
      ['posEmb', engine.posEmb, grads.dPosEmb],
      ['ln1Gamma', engine.ln1Gamma, grads.dLn1Gamma],
      ['ln1Beta', engine.ln1Beta, grads.dLn1Beta],
      ['Wq', engine.Wq, grads.dWq],
      ['Wk', engine.Wk, grads.dWk],
      ['Wv', engine.Wv, grads.dWv],
      ['Wo', engine.Wo, grads.dWo],
      ['ln2Gamma', engine.ln2Gamma, grads.dLn2Gamma],
      ['ln2Beta', engine.ln2Beta, grads.dLn2Beta],
      ['Wff1', engine.Wff1, grads.dWff1],
      ['bff1', engine.bff1, grads.dbff1],
      ['Wff2', engine.Wff2, grads.dWff2],
      ['bff2', engine.bff2, grads.dbff2],
      ['Wlm', engine.Wlm, grads.dWlm],
      ['blm', engine.blm, grads.dblm],
    ];

    for (const [, param, grad] of tensors) {
      const stride = Math.max(1, Math.floor(param.length / 6));
      for (let i = 0; i < param.length; i += stride) {
        const orig = param[i];
        param[i] = orig + eps;
        const pUp = param[i];
        const up = engine.evaluateLoss(inputs, targets, 2);
        param[i] = orig - eps;
        const pDown = param[i];
        const down = engine.evaluateLoss(inputs, targets, 2);
        param[i] = orig;

        const numeric = (up - down) / (pUp - pDown);
        expect(grad[i]).toBeCloseTo(numeric, 2);
      }
    }
  });

  it('enforces strictly causal multi-head attention weights and lowers cross-entropy loss', () => {
    const engine = new TransformerEngine({
      seed: 3003,
      blockSize: 8,
      embedDim: 12,
      headCount: 2,
      ffnDim: 16,
      batchSize: 6,
      learningRate: 0.03,
    });

    const initialLoss = engine.snapshot().loss;
    for (let i = 0; i < 60; i++) engine.trainStep();
    const snap = engine.snapshot();

    // Loss is the batch loss over random windows (not one memorised probe window), so it falls more slowly.
    expect(snap.smoothedLoss).toBeLessThan(initialLoss * 0.85);
    expect(snap.loss).toBeLessThan(initialLoss);
    expect(Number.isFinite(snap.perplexity)).toBe(true);
    expect(snap.tokens).toHaveLength(8);
    expect(snap.headEntropies).toHaveLength(2);
    expect(snap.sample.length).toBeGreaterThan(0);

    const T = snap.tokens.length;
    for (let h = 0; h < snap.headCount; h++) {
      expect(snap.headEntropies[h]).toBeGreaterThanOrEqual(0);
      for (let r = 0; r < T; r++) {
        let rowSum = 0;
        for (let c = 0; c < T; c++) {
          const w = snap.weights[h * T * T + r * T + c];
          if (c > r) {
            expect(w).toBe(0);
          } else {
            expect(w).toBeGreaterThanOrEqual(0);
            rowSum += w;
          }
        }
        expect(rowSum).toBeCloseTo(1, 5);
      }
    }
  });

  it('hydrates checkpoints atomically, continues deterministically, and validates hyperparameters', () => {
    const source = new TransformerEngine({ seed: 91, corpus: 'abcdeabcdeabcd', blockSize: 4 });
    for (let i = 0; i < 5; i++) source.trainStep();
    const checkpoint = source.getWeights();

    const restored = new TransformerEngine({ seed: 91, corpus: 'abcdeabcdeabcd', blockSize: 4 });
    restored.loadWeights(checkpoint);
    source.trainStep();
    restored.trainStep();
    expect(restored.getWeights()).toEqual(source.getWeights());

    const before = restored.getWeights();
    expect(() => restored.loadWeights({ tokEmb: new Float32Array(1) })).toThrow(/exactly/);
    expect(() =>
      restored.loadWeights({ ...before, Wlm: new Float32Array(1) }),
    ).toThrow(/length/);
    expect(restored.getWeights()).toEqual(before);

    expect(() => restored.setHyperparameter('activeHead', 2)).toThrow();
    expect(() => restored.setHyperparameter('activeHead', -1)).toThrow();
    expect(() => restored.setHyperparameter('temperature', 0)).toThrow();
    expect(() => restored.setHyperparameter('learningRate', -0.1)).toThrow();

    restored.setHyperparameter('activeHead', 1);
    expect(restored.snapshot().activeHead).toBe(1);
    expect(restored.snapshot().attentionHeatmap.label).toContain('2/2');
  });

  it('exposes its corpus window and a cached sample for the corpus station (#40)', () => {
    const engine = new TransformerEngine({ seed: 5, corpusId: 'names', blockSize: 8 });
    const first = engine.snapshot();
    expect(first.corpus.text.length).toBeGreaterThan(8);
    expect(first.corpus.position).toBe(engine.blockSize);
    expect(first.corpus.label.length).toBeGreaterThan(0);
    expect(first.sample.length).toBeGreaterThan(20);

    // The window follows the first sequence of the batch each step trains on.
    const positions = new Set<number>();
    for (let i = 0; i < 3; i++) {
      engine.trainStep();
      const snap = engine.snapshot();
      const start = snap.corpus.position - engine.blockSize;
      expect(snap.tokens.join('')).toBe(snap.corpus.text.slice(start, snap.corpus.position));
      positions.add(snap.corpus.position);
    }
    expect(positions.size).toBeGreaterThan(1);
    // The sample is regenerated every 10 steps, not on every snapshot.
    expect(engine.snapshot().sample).toBe(first.sample);
    for (let i = 0; i < 10; i++) engine.trainStep();
    expect(engine.snapshot().sample).not.toBe(first.sample);
  });
});
