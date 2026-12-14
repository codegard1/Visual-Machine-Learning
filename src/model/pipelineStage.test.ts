import { describe, expect, it } from 'vitest';
import {
  compactOptionLabel,
  describeStage,
  formatStageSwap,
  HOT_SWAPPABLE_STAGE_KEYS,
  isPipelineCore,
  PIPELINE_CORE_IDS,
  STAGE_PARAM_KEYS,
  STAGE_SLOTS,
  stageSlotForParamKey,
  trailingMean,
} from './pipelineStage';
import { AlgorithmRegistry, CHAR_MLP_DESCRIPTOR } from './registry';

describe('pipeline stage contract (#40)', () => {
  const registry = new AlgorithmRegistry();
  const descriptors = registry.listDescriptors();
  const cores = descriptors.filter((d) => PIPELINE_CORE_IDS.has(d.id));

  it('every pipeline core id is registered and char-mlp is the baseline core', () => {
    for (const id of PIPELINE_CORE_IDS) expect(registry.has(id)).toBe(true);
    expect(cores[0].id).toBe('char-mlp');
    expect(isPipelineCore('gridworld-rl')).toBe(false);
  });

  it('resolves all char-mlp slots as supported, at baseline by default', () => {
    const slots = describeStage(CHAR_MLP_DESCRIPTOR, CHAR_MLP_DESCRIPTOR.defaultHyperparams, cores);
    expect(slots.map((s) => s.id)).toEqual(STAGE_SLOTS.map((s) => s.id));
    for (const slot of slots) {
      expect(slot.supported).toBe(true);
      expect(slot.swapped).toBe(false);
      expect(slot.options.some((o) => o.value === slot.value)).toBe(true);
    }
    expect(slots.find((s) => s.id === 'model')?.options).toHaveLength(cores.length);
  });

  it('flags swapped components and falls back to baseline on unknown values', () => {
    const slots = describeStage(
      CHAR_MLP_DESCRIPTOR,
      { ...CHAR_MLP_DESCRIPTOR.defaultHyperparams, optimizer: 'adam', probe: 'not-a-probe' },
      cores,
    );
    const optimizer = slots.find((s) => s.id === 'optimizer');
    expect(optimizer?.value).toBe('adam');
    expect(optimizer?.swapped).toBe(true);
    const probe = slots.find((s) => s.id === 'probe');
    expect(probe?.value).toBe('none');
    expect(probe?.swapped).toBe(false);
  });

  it('only offers probes that can consume the live embedding cloud', () => {
    const probe = describeStage(CHAR_MLP_DESCRIPTOR, {}, cores).find((s) => s.id === 'probe');
    for (const option of probe?.options ?? []) {
      if (option.value === 'none') continue;
      const engine = registry.get(option.value).createEngine(7) as { setExternalCloud?: unknown };
      expect(typeof engine.setExternalCloud).toBe('function');
    }
  });

  it('a core opts into a slot by exposing a select with the slot key; the rest are fixed', () => {
    const mlp = registry.get('mlp-space-folding').descriptor;
    const slots = describeStage(mlp, mlp.defaultHyperparams, cores);
    const byId = new Map(slots.map((s) => [s.id, s]));
    expect(byId.get('activation')?.supported).toBe(true);
    expect(byId.get('optimizer')?.supported).toBe(true);
    expect(byId.get('optimizer')?.value).toBe('adam');
    expect(byId.get('lrPolicy')?.supported).toBe(true);
    expect(byId.get('corpus')?.supported).toBe(false);
    expect(byId.get('init')?.supported).toBe(false);

    const transformer = registry.get('tiny-transformer').descriptor;
    const tSlots = new Map(describeStage(transformer, transformer.defaultHyperparams, cores).map((s) => [s.id, s]));
    expect(tSlots.get('corpus')?.supported).toBe(true);
    expect(tSlots.get('optimizer')?.supported).toBe(true);
    for (const id of ['tiny-cnn-2d', 'autoencoder-vae']) {
      const d = registry.get(id).descriptor;
      const s = new Map(describeStage(d, d.defaultHyperparams, cores).map((x) => [x.id, x]));
      expect(s.get('optimizer')?.supported).toBe(true);
      expect(s.get('lrPolicy')?.supported).toBe(true);
    }
    expect(byId.get('model')?.value).toBe('mlp-space-folding');
    expect(byId.get('model')?.swapped).toBe(true);
  });

  it('maps hyperparameter keys to slots and marks which swaps keep the run', () => {
    expect(stageSlotForParamKey('optimizer')?.id).toBe('optimizer');
    expect(stageSlotForParamKey('learningRate')).toBeNull();
    expect(STAGE_PARAM_KEYS.has('corpus')).toBe(true);
    expect(HOT_SWAPPABLE_STAGE_KEYS.has('optimizer')).toBe(true);
    expect(HOT_SWAPPABLE_STAGE_KEYS.has('corpus')).toBe(false);
  });

  it('formats swap markers and trailing means', () => {
    const optimizer = STAGE_SLOTS.find((s) => s.id === 'optimizer')!;
    expect(compactOptionLabel('SGD (Baseline)')).toBe('SGD');
    expect(formatStageSwap(optimizer, 'Adam')).toBe('OPT ADAM');
    expect(trailingMean([10, 1, 2, 3], 3)).toBeCloseTo(2);
    expect(trailingMean([1, Number.NaN, 3], 8)).toBeCloseTo(2);
    expect(Number.isNaN(trailingMean([]))).toBe(true);
  });
});
