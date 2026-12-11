// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import { describeStage, PIPELINE_CORE_IDS, type StageSlotId } from '../model/pipelineStage';
import { AlgorithmRegistry, CHAR_MLP_DESCRIPTOR } from '../model/registry';
import { PipelineConfigurator, type PipelineConfiguratorState } from './pipelineConfigurator';

const registry = new AlgorithmRegistry();
const descriptors = registry.listDescriptors();
const cores = descriptors.filter((d) => PIPELINE_CORE_IDS.has(d.id));
const sandbox = descriptors.filter((d) => !PIPELINE_CORE_IDS.has(d.id));

function stateFor(
  values: Record<string, string | number | boolean> = {},
  extra: Partial<PipelineConfiguratorState> = {},
): PipelineConfiguratorState {
  return {
    slots: describeStage(
      CHAR_MLP_DESCRIPTOR,
      { ...CHAR_MLP_DESCRIPTOR.defaultHyperparams, ...values },
      cores,
    ),
    sandbox,
    activeId: 'char-mlp',
    activeIsPipeline: true,
    description: CHAR_MLP_DESCRIPTOR.description,
    ...extra,
  };
}

function makeActions() {
  return {
    onSwap: vi.fn<(slotId: StageSlotId, value: string) => void>(),
    onFocus: vi.fn<(slotId: StageSlotId) => void>(),
    onSelectSandbox: vi.fn<(id: string) => void>(),
    onEnterPipeline: vi.fn<() => void>(),
  };
}

describe('PipelineConfigurator (#40)', () => {
  afterEach(() => {
    document.body.replaceChildren();
  });

  it('renders one selector per slot in forward/feedback rails and emits swaps', () => {
    const root = document.createElement('section');
    document.body.appendChild(root);
    const actions = makeActions();
    const widget = new PipelineConfigurator(root, actions);
    widget.render(stateFor());

    const rails = [...root.querySelectorAll<HTMLElement>('[data-stage-rail]')];
    expect(rails.map((r) => r.dataset.stageRail)).toEqual(['forward', 'feedback']);
    expect(
      [...rails[1].querySelectorAll<HTMLSelectElement>('select')].map((s) => s.dataset.stageSlot),
    ).toEqual(['optimizer', 'lrPolicy']);

    const optimizer = root.querySelector<HTMLSelectElement>('select[data-stage-slot="optimizer"]')!;
    expect(optimizer.value).toBe('sgd');
    optimizer.value = 'adam';
    optimizer.dispatchEvent(new Event('change', { bubbles: true }));
    expect(actions.onSwap).toHaveBeenCalledWith('optimizer', 'adam');

    widget.render(stateFor({ optimizer: 'adam' }));
    const row = root.querySelector<HTMLElement>('[data-stage-slot-row="optimizer"]')!;
    expect(row.classList.contains('is-swapped')).toBe(true);
    expect(
      root.querySelector('[data-stage-slot-row="corpus"]')?.classList.contains('is-swapped'),
    ).toBe(false);

    widget.dispose();
    expect(root.childElementCount).toBe(0);
  });

  it('disables locked and unsupported slots and only focuses slots with a fixture', () => {
    const root = document.createElement('section');
    document.body.appendChild(root);
    const actions = makeActions();
    const widget = new PipelineConfigurator(root, actions);
    widget.render(
      stateFor(
        {},
        {
          lockedSlots: new Set<StageSlotId>(['corpus']),
          focusableSlots: new Set<StageSlotId>(['model']),
        },
      ),
    );
    expect(root.querySelector<HTMLSelectElement>('select[data-stage-slot="corpus"]')!.disabled).toBe(true);
    expect(root.querySelector<HTMLSelectElement>('select[data-stage-slot="optimizer"]')!.disabled).toBe(false);

    root.querySelector<HTMLButtonElement>('button[data-stage-focus="optimizer"]')!.click();
    expect(actions.onFocus).not.toHaveBeenCalled();
    root.querySelector<HTMLButtonElement>('button[data-stage-focus="model"]')!.click();
    expect(actions.onFocus).toHaveBeenCalledWith('model');

    const mlp = registry.get('mlp-space-folding').descriptor;
    widget.render({
      ...stateFor(),
      slots: describeStage(mlp, mlp.defaultHyperparams, cores),
      activeId: mlp.id,
    });
    const fixed = root.querySelector<HTMLSelectElement>('select[data-stage-slot="optimizer"]')!;
    expect(fixed.disabled).toBe(true);
    expect(fixed.options[0].textContent).toBe('FIXED IN THIS MODEL');
    expect(root.querySelector<HTMLSelectElement>('select[data-stage-slot="model"]')!.value).toBe(mlp.id);
    widget.dispose();
  });

  it('lists sandbox environments separately and returns to the pipeline on demand', () => {
    const root = document.createElement('section');
    document.body.appendChild(root);
    const actions = makeActions();
    const widget = new PipelineConfigurator(root, actions);
    widget.render(stateFor());

    const stageEl = root.querySelector<HTMLElement>('.stage-rails')!;
    const sandboxEl = root.querySelector<HTMLElement>('.stage-sandbox')!;
    expect(stageEl.hidden).toBe(false);
    expect(sandboxEl.hidden).toBe(true);

    root.querySelector<HTMLButtonElement>('button[data-configurator-mode="sandbox"]')!.click();
    expect(sandboxEl.hidden).toBe(false);
    root.querySelector<HTMLButtonElement>('button[data-algo-id="gridworld-rl"]')!.click();
    expect(actions.onSelectSandbox).toHaveBeenCalledWith('gridworld-rl');

    widget.render({ ...stateFor(), activeId: 'gridworld-rl', activeIsPipeline: false });
    expect(sandboxEl.hidden).toBe(false);
    expect(
      root.querySelector('button[data-algo-id="gridworld-rl"]')?.classList.contains('active'),
    ).toBe(true);

    root.querySelector<HTMLButtonElement>('button[data-configurator-mode="pipeline"]')!.click();
    expect(actions.onEnterPipeline).toHaveBeenCalledTimes(1);
    widget.dispose();
  });
});
