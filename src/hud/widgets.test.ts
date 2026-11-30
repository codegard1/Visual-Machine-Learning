// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { AlgorithmDescriptor, HyperparameterValue } from '../telemetry/types';
import { AlgorithmPicker } from './algorithmPicker';
import { HyperparamForm } from './hyperparamForm';
import { RunScrubber } from './runScrubber';
import { Sparkline } from './sparkline';

const SAMPLE_ALGORITHMS: readonly AlgorithmDescriptor[] = [
  {
    id: 'char-mlp',
    name: 'Character-Level MLP LM',
    shortName: 'CHAR-MLP',
    wave: 0,
    category: 'language',
    description: 'Bengio-style character MLP predicting next token.',
    supportedViews: ['network'],
    hyperparameters: [
      { kind: 'number', key: 'lr', label: 'LR', min: 0.001, max: 2, step: 0.01, defaultValue: 0.2, logScale: true },
    ],
    defaultHyperparams: { lr: 0.2 },
  },
  {
    id: 'gd-optimizers',
    name: 'Gradient Descent Optimizers',
    shortName: 'OPT-SURFACE',
    wave: 1,
    category: 'optimization',
    description: 'Compare SGD, Momentum, RMSProp, and Adam on 3D loss surfaces.',
    supportedViews: ['loss-surface'],
    hyperparameters: [
      { kind: 'number', key: 'lr', label: 'LR', min: 0.01, max: 1, step: 0.01, defaultValue: 0.14 },
      {
        kind: 'select',
        key: 'surface',
        label: 'SURFACE',
        options: [
          { value: 'quadratic', label: 'Quadratic Bowl' },
          { value: 'rosenbrock', label: 'Rosenbrock' },
        ],
        defaultValue: 'quadratic',
      },
      { kind: 'boolean', key: 'momentum', label: 'MOMENTUM', defaultValue: true },
    ],
    defaultHyperparams: { lr: 0.14, surface: 'quadratic', momentum: true },
  },
];

describe('Isolated HUD widgets', () => {
  afterEach(() => {
    document.body.replaceChildren();
  });

  it('RunScrubber renders runs/checkpoints, emits actions, and cleans up on dispose', () => {
    const container = document.createElement('section');
    document.body.appendChild(container);

    const onSelectRun = vi.fn();
    const onScrubIndex = vi.fn();
    const onSaveCheckpoint = vi.fn();
    const onExportJson = vi.fn();
    const onImportJson = vi.fn();

    const scrubber = new RunScrubber(container, {
      onSelectRun,
      onScrubIndex,
      onSaveCheckpoint,
      onExportJson,
      onImportJson,
    });

    scrubber.render({
      runs: [
        { id: 'run-1', name: 'Run One', stepCount: 10 },
        { id: 'run-2', name: 'Run Two', stepCount: 25 },
      ],
      activeRunId: 'run-1',
      checkpoints: [
        { step: 0, loss: 3.1234 },
        { step: 10, loss: 1.5678 },
      ],
      activeIndex: 0,
      liveMode: false,
    });

    expect(container.querySelector('.widget-badge')?.textContent).toBe('REPLAY');
    expect(container.querySelector('.scrubber-readout')?.textContent).toContain('STEP 0000');

    const nextBtn = container.querySelector<HTMLButtonElement>('[data-scrubber-action="next"]');
    const saveBtn = container.querySelector<HTMLButtonElement>('[data-scrubber-action="save"]');
    const exportBtn = container.querySelector<HTMLButtonElement>('[data-scrubber-action="export"]');
    const importBtn = container.querySelector<HTMLButtonElement>('[data-scrubber-action="import"]');
    const select = container.querySelector<HTMLSelectElement>('[data-scrubber-run]');
    const range = container.querySelector<HTMLInputElement>('[data-scrubber-range]');

    nextBtn?.click();
    saveBtn?.click();
    exportBtn?.click();
    importBtn?.click();
    if (select) {
      select.value = 'run-2';
      select.dispatchEvent(new Event('change'));
    }
    if (range) {
      range.value = '1';
      range.dispatchEvent(new Event('input'));
    }

    expect(onScrubIndex).toHaveBeenCalledWith(1);
    expect(onSaveCheckpoint).toHaveBeenCalledTimes(1);
    expect(onExportJson).toHaveBeenCalledTimes(1);
    expect(onImportJson).toHaveBeenCalledTimes(1);
    expect(onSelectRun).toHaveBeenCalledWith('run-2');

    scrubber.dispose();
    expect(container.children).toHaveLength(0);
    expect(container.classList.contains('run-scrubber')).toBe(false);
  });

  it('AlgorithmPicker groups waves, emits onSelect, and disposes cleanly', () => {
    const container = document.createElement('section');
    document.body.appendChild(container);
    const onSelect = vi.fn();

    const picker = new AlgorithmPicker(container, { onSelect });
    picker.render({ algorithms: SAMPLE_ALGORITHMS, activeId: 'char-mlp' });

    const groups = container.querySelectorAll('.algo-wave-group');
    expect(groups).toHaveLength(2);
    expect(container.querySelector('button[data-algo-id="char-mlp"]')?.classList.contains('active')).toBe(true);

    const optBtn = container.querySelector<HTMLButtonElement>('button[data-algo-id="gd-optimizers"]');
    optBtn?.click();
    expect(onSelect).toHaveBeenCalledWith('gd-optimizers');

    picker.dispose();
    expect(container.children).toHaveLength(0);
  });

  it('HyperparamForm renders number/select/boolean specs, emits typed updates, and disposes', () => {
    const container = document.createElement('section');
    document.body.appendChild(container);
    const updates: [string, HyperparameterValue][] = [];

    const form = new HyperparamForm(container, {
      onChange: (key, value) => updates.push([key, value]),
    });

    const algo = SAMPLE_ALGORITHMS[1];
    form.render({ specs: algo.hyperparameters, values: algo.defaultHyperparams });

    const numInput = container.querySelector<HTMLInputElement>('input[data-param-key="lr"]');
    const select = container.querySelector<HTMLSelectElement>('select[data-param-key="surface"]');
    const toggle = container.querySelector<HTMLButtonElement>('button[data-param-toggle="momentum"]');

    expect(toggle?.textContent).toBe('ON');
    if (numInput) {
      numInput.value = '0.42';
      numInput.dispatchEvent(new Event('input', { bubbles: true }));
    }
    if (select) {
      select.value = 'rosenbrock';
      select.dispatchEvent(new Event('change', { bubbles: true }));
    }
    toggle?.click();

    expect(updates).toEqual([
      ['lr', 0.42],
      ['surface', 'rosenbrock'],
      ['momentum', false],
    ]);

    form.dispose();
    expect(container.children).toHaveLength(0);
  });

  it('Sparkline draws plotted polyline on 2D canvas without throwing', () => {
    const canvas = document.createElement('canvas');
    Object.defineProperty(canvas, 'clientWidth', { value: 240 });
    Object.defineProperty(canvas, 'clientHeight', { value: 90 });

    const ops: string[] = [];
    const mockCtx = {
      clearRect: () => ops.push('clearRect'),
      beginPath: () => ops.push('beginPath'),
      moveTo: () => ops.push('moveTo'),
      lineTo: () => ops.push('lineTo'),
      stroke: () => ops.push('stroke'),
      fillText: (txt: string) => ops.push(`fillText:${txt}`),
      lineWidth: 1,
      strokeStyle: '',
      fillStyle: '',
      font: '',
      textBaseline: 'top',
    };
    vi.spyOn(canvas, 'getContext').mockReturnValue(mockCtx as unknown as CanvasRenderingContext2D);

    const spark = new Sparkline(canvas);
    spark.draw([3.2, 2.4, 1.8, 1.2]);

    expect(ops).toContain('clearRect');
    expect(ops.some((op) => op.startsWith('fillText:MAX 3.200'))).toBe(true);
    expect(ops.some((op) => op.startsWith('fillText:MIN 1.200'))).toBe(true);
  });
});
