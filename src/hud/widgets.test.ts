// @vitest-environment happy-dom
import { afterEach, describe, expect, it, vi } from 'vitest';
import type { AlgorithmDescriptor, HyperparameterValue, TelemetryState } from '../telemetry/types';
import { AlgorithmPicker } from './algorithmPicker';
import { EmbeddingInspector } from './embeddingInspector';
import { ComparisonPanel, computeWeightDistance } from './comparisonPanel';
import { HyperparamForm } from './hyperparamForm';
import { RunScrubber } from './runScrubber';
import { SoftmaxInspector } from './softmaxInspector';
import { Sparkline } from './sparkline';
import { TanhInspector } from './tanhInspector';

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
    vi.restoreAllMocks();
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

  it('RunScrubber supports optional auto-save select, file import picker, and drag-and-drop', () => {
    const container = document.createElement('section');
    document.body.appendChild(container);
    const onAutoSaveChange = vi.fn();
    const onImportFile = vi.fn();

    const scrubber = new RunScrubber(container, {
      onSelectRun: vi.fn(),
      onScrubIndex: vi.fn(),
      onSaveCheckpoint: vi.fn(),
      onExportJson: vi.fn(),
      onImportJson: vi.fn(),
      onAutoSaveChange,
      onImportFile,
    });

    const autoSelect = container.querySelector<HTMLSelectElement>('[data-scrubber-autosave]');
    expect(autoSelect).not.toBeNull();
    if (autoSelect) {
      autoSelect.value = '25';
      autoSelect.dispatchEvent(new Event('change'));
    }
    expect(onAutoSaveChange).toHaveBeenCalledWith(25);

    const file = new File(['{}'], 'snapshot.json', { type: 'application/json' });
    const dropEvent = new Event('drop', { bubbles: true, cancelable: true }) as Event & {
      dataTransfer?: { files: File[] };
    };
    dropEvent.dataTransfer = { files: [file] };
    container.dispatchEvent(dropEvent);
    expect(onImportFile).toHaveBeenCalledWith(file);

    scrubber.dispose();
    expect(container.children).toHaveLength(0);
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

  it('HyperparamForm rebuilds controls when min/max/step/logScale/options change for same kind:key:label', () => {
    const container = document.createElement('section');
    document.body.appendChild(container);
    const updates: [string, HyperparameterValue][] = [];

    const form = new HyperparamForm(container, {
      onChange: (key, value) => updates.push([key, value]),
    });

    form.render({
      specs: [
        {
          kind: 'number',
          key: 'lr',
          label: 'Learning rate',
          min: 0.01,
          max: 1,
          step: 0.01,
          defaultValue: 0.1,
        },
        {
          kind: 'select',
          key: 'mode',
          label: 'Mode',
          options: [{ value: 'a', label: 'A' }],
          defaultValue: 'a',
        },
      ],
      values: { lr: 0.1, mode: 'a' },
    });

    const firstSlider = container.querySelector<HTMLInputElement>('input[data-param-key="lr"]');
    expect(firstSlider?.min).toBe('0.01');
    expect(firstSlider?.max).toBe('1');

    // Switch same kind:key:label to logScale [0.001, 2] and expanded select options.
    form.render({
      specs: [
        {
          kind: 'number',
          key: 'lr',
          label: 'Learning rate',
          min: 0.001,
          max: 2,
          step: 0.001,
          logScale: true,
          defaultValue: 0.01,
        },
        {
          kind: 'select',
          key: 'mode',
          label: 'Mode',
          options: [
            { value: 'a', label: 'A' },
            { value: 'b', label: 'B' },
          ],
          defaultValue: 'b',
        },
      ],
      values: { lr: 0.01, mode: 'b' },
    });

    const rebuiltSlider = container.querySelector<HTMLInputElement>('input[data-param-key="lr"]');
    const rebuiltSelect = container.querySelector<HTMLSelectElement>('select[data-param-key="mode"]');
    expect(rebuiltSlider).not.toBe(firstSlider);
    expect(rebuiltSlider?.min).toBe('-3.000');
    expect(rebuiltSelect?.options).toHaveLength(2);

    if (rebuiltSlider) {
      rebuiltSlider.value = '-2';
      rebuiltSlider.dispatchEvent(new Event('input', { bubbles: true }));
    }
    expect(updates).toHaveLength(1);
    expect(updates[0][0]).toBe('lr');
    expect(Number(updates[0][1])).toBeCloseTo(0.01, 6);

    form.dispose();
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

  it('EmbeddingInspector shows d0..d5 values, diverging bars, context state, nav wrap, and close/Escape', () => {
    const container = document.createElement('section');
    document.body.appendChild(container);
    const onSelectRow = vi.fn();
    const inspector = new EmbeddingInspector(container, { onSelectRow });

    expect(container.hidden).toBe(true);

    const state: TelemetryState = {
      topology: {
        vocab: [' ', 'a', 'b'],
        layers: [{ id: 'embed', label: 'EMBED 2x3', size: 6, kind: 'input', rows: 2, cols: 3 }],
        connections: [],
        embedding: { layerId: 'embed', contextSize: 2, embedDim: 3, vocabSize: 3 },
      },
      latest: {
        step: 4,
        loss: 1.1,
        smoothedLoss: 1.2,
        learningRate: 0.2,
        batchSize: 8,
        layers: [],
        weights: [],
        prediction: { context: 'ab', target: ' ', targetProbability: 0.5, topK: [] },
        sample: 'ab ',
        embedding: {
          contextIndices: [1, 2],
          table: new Float32Array([
            0.5, -0.5, 0.0,
            1.25, -0.75, 0.5,
            -0.1, 0.2, -0.3,
          ]),
          maxAbs: 1.25,
          tableDelta: new Float32Array([
            0.0, 0.0, 0.0,
            0.012, -0.025, 0.0001,
            0.0, 0.0, 0.0,
          ]),
          maxDeltaAbs: 0.025,
          snippet: 'ab',
          snippetContextStart: 0,
          snippetContextLength: 2,
        },
      },
      status: { running: false, learningRate: 0.2, stepsPerTick: 1, stepIntervalSec: 0 },
      lossHistory: [1.1],
    };

    inspector.render(state);
    expect(container.hidden).toBe(true);

    // Select row 1 ('a', in context)
    inspector.setSelectedRow(1);
    expect(container.hidden).toBe(false);
    expect(container.querySelector('[data-field="token"]')?.textContent).toBe('"a"');
    expect(container.querySelector('[data-field="row"]')?.textContent).toBe('2 / 3');
    expect(container.querySelector('[data-field="ctxState"]')?.textContent).toBe('IN CTX');
    expect(container.querySelector('[data-field="cluster"]')?.textContent).toBe('VOWELS');
    expect(container.querySelector('[data-field="velocity"]')?.textContent).toBe(
      Math.hypot(0.012, -0.025, 0.0001).toFixed(4),
    );
    const neighborBtns = container.querySelectorAll<HTMLButtonElement>('.embed-neighbor-btn');
    expect(neighborBtns).toHaveLength(2);
    const firstNeighborRow = Number(neighborBtns[0].dataset.neighborRow);
    neighborBtns[0].click();
    expect(onSelectRow).toHaveBeenLastCalledWith(firstNeighborRow);
    expect(container.querySelector('[data-field="norm"]')?.textContent).toBe(
      Math.sqrt(1.25 * 1.25 + 0.75 * 0.75 + 0.5 * 0.5).toFixed(3),
    );

    const rows = Array.from(container.querySelectorAll('.embed-dims li'));
    expect(rows).toHaveLength(3);
    expect(rows[0].querySelector('.value')?.textContent).toBe('+1.250');
    expect(rows[0].querySelector('.bar')?.classList.contains('is-pos')).toBe(true);
    expect(rows[0].querySelector('.delta')?.textContent).toBe('+0.012');
    expect(rows[1].querySelector('.value')?.textContent).toBe('-0.750');
    expect(rows[1].querySelector('.bar')?.classList.contains('is-neg')).toBe(true);
    expect(rows[1].querySelector('.delta')?.textContent).toBe('-0.025');
    expect(rows[2].querySelector('.delta')?.textContent).toBe('0.000');

    // Select row 0 (' ', idle)
    inspector.setSelectedRow(0);
    expect(container.querySelector('[data-field="token"]')?.textContent).toBe('"␣"');
    expect(container.querySelector('[data-field="ctxState"]')?.textContent).toBe('IDLE');

    // PREV wraps 0 -> 2, NEXT wraps after selecting 2 -> 0
    container.querySelector<HTMLButtonElement>('[data-step="-1"]')?.click();
    expect(onSelectRow).toHaveBeenLastCalledWith(2);

    inspector.setSelectedRow(2);
    container.querySelector<HTMLButtonElement>('[data-step="1"]')?.click();
    expect(onSelectRow).toHaveBeenLastCalledWith(0);

    // Escape and close button dismiss
    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    expect(onSelectRow).toHaveBeenLastCalledWith(null);

    container.querySelector<HTMLButtonElement>('[data-action="close"]')?.click();
    expect(onSelectRow).toHaveBeenLastCalledWith(null);

    inspector.dispose();
    expect(container.children).toHaveLength(0);
  });

  it('ComparisonPanel renders multi-optimizer cards, toggles trajectories, and computes checkpoint diffs', () => {
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
      clearRect: () => {},
      beginPath: () => {},
      moveTo: () => {},
      lineTo: () => {},
      stroke: () => {},
      fillText: () => {},
      lineWidth: 1,
      strokeStyle: '',
      fillStyle: '',
      font: '',
      textBaseline: 'top',
    } as unknown as CanvasRenderingContext2D);

    const container = document.createElement('section');
    document.body.appendChild(container);
    const onToggleSeries = vi.fn();
    const onPinBaseline = vi.fn();
    const onClearBaseline = vi.fn();

    const panel = new ComparisonPanel(container, {
      onToggleSeries,
      onPinBaseline,
      onClearBaseline,
    });

    const wA = { W: new Float32Array([0, 0]) };
    const wB = { W: new Float32Array([3, 4]) };
    expect(computeWeightDistance(wA, wB)).toBeCloseTo(5, 5);

    panel.render({
      visible: true,
      compareMode: true,
      series: [
        { id: 'sgd', label: 'SGD', colorKey: 'phosphor', value: 1.2, extra: '|∇| 0.5', history: [2, 1.2], enabled: true },
        { id: 'adam', label: 'Adam', colorKey: 'magenta', value: 0.4, extra: '|∇| 0.1', history: [2, 0.4], enabled: false },
      ],
      baseline: { label: 'PIN A', step: 2, loss: 2.0, weights: wA },
      current: { label: 'LIVE', step: 10, loss: 0.5, weights: wB },
      checkpoints: [
        { index: 0, step: 2, loss: 2.0 },
        { index: 1, step: 10, loss: 0.5 },
      ],
      selectedCheckpointA: 0,
      selectedCheckpointB: 1,
    });

    expect(container.hidden).toBe(false);
    expect(container.querySelectorAll('.compare-card')).toHaveLength(2);
    expect(container.textContent).toContain('2 → 10');
    expect(container.textContent).toContain('-1.5000');
    expect(container.textContent).toContain('5.0000');

    container.querySelector<HTMLButtonElement>('[data-series-toggle="adam"]')?.click();
    container.querySelector<HTMLButtonElement>('[data-compare-action="pin"]')?.click();
    container.querySelector<HTMLButtonElement>('[data-compare-action="clear"]')?.click();

    expect(onToggleSeries).toHaveBeenCalledWith('adam');
    expect(onPinBaseline).toHaveBeenCalledTimes(1);
    expect(onClearBaseline).toHaveBeenCalledTimes(1);

    panel.dispose();
    expect(container.children).toHaveLength(0);
  });

  it('TanhInspector renders curve, derivative, slot breakdown, drivers, cross-links, and navigation', () => {
    const container = document.createElement('section');
    document.body.appendChild(container);
    const onSelectUnit = vi.fn();
    const onSelectEmbeddingRow = vi.fn();
    const inspector = new TanhInspector(container, { onSelectUnit, onSelectEmbeddingRow });

    expect(container.hidden).toBe(true);

    const state: TelemetryState = {
      topology: {
        vocab: [' ', 'a', 'b'],
        layers: [
          { id: 'embed', label: 'EMBED 2x2', size: 4, kind: 'input', rows: 2, cols: 2 },
          { id: 'hidden', label: 'TANH 3', size: 3, kind: 'hidden' },
          { id: 'output', label: 'SOFTMAX 3', size: 3, kind: 'output' },
        ],
        connections: [
          { id: 'W1', fromLayer: 'embed', toLayer: 'hidden', rows: 4, cols: 3 },
          { id: 'W2', fromLayer: 'hidden', toLayer: 'output', rows: 3, cols: 3 },
        ],
        embedding: { layerId: 'embed', contextSize: 2, embedDim: 2, vocabSize: 3 },
      },
      latest: {
        step: 5,
        loss: 0.9,
        smoothedLoss: 1.0,
        learningRate: 0.2,
        batchSize: 8,
        layers: [
          { id: 'embed', activations: new Float32Array([1.0, -0.5, 0.5, 2.0]) },
          {
            id: 'hidden',
            activations: new Float32Array([0.1, Math.tanh(2.5), -0.3]),
          },
          { id: 'output', activations: new Float32Array([0.2, 0.5, 0.3]) },
        ],
        weights: [
          {
            id: 'W1',
            values: new Float32Array([
              0, 0.8, 0,
              0, -0.4, 0,
              0, 1.0, 0,
              0, 0.4, 0,
            ]),
            meanAbs: 0.3,
            maxAbs: 1.0,
          },
          { id: 'W2', values: new Float32Array(9), meanAbs: 0, maxAbs: 0 },
        ],
        prediction: { context: 'ab', target: ' ', targetProbability: 0.2, topK: [] },
        sample: 'ab',
        embedding: {
          contextIndices: [1, 2],
          table: new Float32Array(6),
          maxAbs: 1,
          snippet: 'ab',
          snippetContextStart: 0,
          snippetContextLength: 2,
        },
        layerMath: {
          hiddenPreAct: new Float32Array([0.1, 2.5, -0.31]),
          hiddenBias: new Float32Array([0, 0.2, 0]),
          logits: new Float32Array([0, 1, 0.5]),
          outputBias: new Float32Array(3),
          logitMax: 1,
          expSum: 3.37,
          targetIndex: 0,
        },
      },
      status: { running: false, learningRate: 0.2, stepsPerTick: 1, stepIntervalSec: 0 },
      lossHistory: [0.9],
    };

    inspector.render(state);
    inspector.setSelectedUnit(1);

    expect(container.hidden).toBe(false);
    expect(container.querySelector('[data-field="unit"]')?.textContent).toBe('h01 · 2/3');
    expect(container.querySelector('[data-field="preAct"]')?.textContent).toBe('+2.500');
    const expectedH = Math.tanh(2.5);
    expect(container.querySelector('[data-field="act"]')?.textContent).toBe(`+${expectedH.toFixed(3)}`);
    expect(container.querySelector('[data-field="deriv"]')?.textContent).toBe(
      (1 - expectedH * expectedH).toFixed(3),
    );
    expect(container.querySelector('[data-svg="regime"]')?.textContent).toContain('SATURATED');
    expect(container.querySelector('[data-svg="dot"]')?.getAttribute('cx')).toBeTruthy();
    expect(container.querySelector('[data-svg="tangent"]')?.getAttribute('x1')).toBeTruthy();

    // Context slot click jumps to embedding row
    container.querySelector<HTMLButtonElement>('[data-embed-row="1"]')?.click();
    expect(onSelectEmbeddingRow).toHaveBeenCalledWith(1);

    // Top driver is t-1:d1 (2.0 * 0.4 = +0.800) or t-2:d0 (1.0 * 0.8 = +0.800)
    const drivers = container.querySelectorAll('[data-list="drivers"] li');
    expect(drivers).toHaveLength(4);

    // NEXT wraps 1 -> 2, PREV wraps 0 -> 2
    container.querySelector<HTMLButtonElement>('[data-step="1"]')?.click();
    expect(onSelectUnit).toHaveBeenLastCalledWith(2);
    inspector.setSelectedUnit(0);
    container.querySelector<HTMLButtonElement>('[data-step="-1"]')?.click();
    expect(onSelectUnit).toHaveBeenLastCalledWith(2);

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    expect(onSelectUnit).toHaveBeenLastCalledWith(null);
    container.querySelector<HTMLButtonElement>('[data-action="close"]')?.click();
    expect(onSelectUnit).toHaveBeenLastCalledWith(null);

    // Switching hidden layer activation updates title, curve, derivative, and regime
    inspector.setSelectedUnit(0);
    inspector.render({
      ...state,
      topology: {
        ...state.topology!,
        layers: state.topology!.layers.map((l) =>
          l.kind === 'hidden' ? { ...l, label: 'RELU 3' } : l,
        ),
      },
      latest: {
        ...state.latest!,
        layers: state.latest!.layers.map((l) =>
          l.id === 'hidden' ? { ...l, activations: new Float32Array([0, 1.8, 0.5]) } : l,
        ),
        layerMath: {
          ...state.latest!.layerMath!,
          hiddenPreAct: new Float32Array([-0.6, 1.8, 0.5]),
        },
      },
    });
    expect(container.querySelector('[data-field="title"]')?.textContent).toBe('RELU//UNIT');
    expect(container.querySelector('[data-field="actLabel"]')?.textContent).toBe('relu(z)');
    expect(container.querySelector('[data-field="deriv"]')?.textContent).toBe('0.000');
    expect(container.querySelector('[data-svg="regime"]')?.textContent).toContain('DEAD');

    inspector.setSelectedUnit(1);
    expect(container.querySelector('[data-field="deriv"]')?.textContent).toBe('1.000');
    expect(container.querySelector('[data-svg="regime"]')?.textContent).toContain('ACTIVE');

    inspector.dispose();
    expect(container.children).toHaveLength(0);
  });

  it('SoftmaxInspector renders logit->exp->grad pipeline, clickable SVG bars, hidden drivers, and navigation', () => {
    const container = document.createElement('section');
    document.body.appendChild(container);
    const onSelectToken = vi.fn();
    const onSelectHiddenUnit = vi.fn();
    const inspector = new SoftmaxInspector(container, { onSelectToken, onSelectHiddenUnit });

    expect(container.hidden).toBe(true);

    const logits = new Float32Array([1.2, 0.2, -0.5]);
    const logitMax = 1.2;
    const exp0 = Math.exp(1.2 - logitMax);
    const exp1 = Math.exp(0.2 - logitMax);
    const exp2 = Math.exp(-0.5 - logitMax);
    const expSum = exp0 + exp1 + exp2;
    const probs = new Float32Array([exp0 / expSum, exp1 / expSum, exp2 / expSum]);

    const state: TelemetryState = {
      topology: {
        vocab: [' ', 'a', 'b'],
        layers: [
          { id: 'embed', label: 'EMBED 2x2', size: 4, kind: 'input', rows: 2, cols: 2 },
          { id: 'hidden', label: 'TANH 2', size: 2, kind: 'hidden' },
          { id: 'output', label: 'SOFTMAX 3', size: 3, kind: 'output' },
        ],
        connections: [
          { id: 'W1', fromLayer: 'embed', toLayer: 'hidden', rows: 4, cols: 2 },
          { id: 'W2', fromLayer: 'hidden', toLayer: 'output', rows: 2, cols: 3 },
        ],
      },
      latest: {
        step: 6,
        loss: 0.7,
        smoothedLoss: 0.8,
        learningRate: 0.2,
        batchSize: 8,
        layers: [
          { id: 'embed', activations: new Float32Array(4) },
          { id: 'hidden', activations: new Float32Array([0.8, -0.5]) },
          { id: 'output', activations: probs },
        ],
        weights: [
          { id: 'W1', values: new Float32Array(8), meanAbs: 0, maxAbs: 0 },
          {
            id: 'W2',
            values: new Float32Array([
              1.0, 0.2, -0.5,
              -0.4, 0.3, 0.1,
            ]),
            meanAbs: 0.4,
            maxAbs: 1.0,
          },
        ],
        prediction: { context: 'ab', target: 'a', targetProbability: probs[1], topK: [] },
        sample: 'ab',
        layerMath: {
          hiddenPreAct: new Float32Array([1.1, -0.55]),
          hiddenBias: new Float32Array(2),
          logits,
          outputBias: new Float32Array([0.2, 0.19, -0.05]),
          logitMax,
          expSum,
          targetIndex: 1,
        },
      },
      status: { running: false, learningRate: 0.2, stepsPerTick: 1, stepIntervalSec: 0 },
      lossHistory: [0.7],
    };

    inspector.render(state);
    inspector.setSelectedToken(1); // target token 'a', rank #2

    expect(container.hidden).toBe(false);
    expect(container.querySelector('[data-field="token"]')?.textContent).toBe('"a"');
    expect(container.querySelector('[data-field="rank"]')?.textContent).toBe('#2 / 3');
    expect(container.querySelector('[data-field="role"]')?.textContent).toBe('TARGET');
    expect(container.querySelector('[data-field="logit"]')?.textContent).toBe('+0.200');
    expect(container.querySelector('[data-field="gradDir"]')?.textContent).toContain('PUSH');
    expect(container.querySelector('[data-field="grad"]')?.textContent).toBe(
      (probs[1] - 1).toFixed(3),
    );

    // Click SVG bar for token 0 (' ')
    const bars = container.querySelectorAll<SVGRectElement>('.dist-bar');
    expect(bars).toHaveLength(3);
    bars[0].dispatchEvent(new MouseEvent('click', { bubbles: true }));
    expect(onSelectToken).toHaveBeenLastCalledWith(0);

    // Switch to non-target token 0 (' ')
    inspector.setSelectedToken(0);
    expect(container.querySelector('[data-field="token"]')?.textContent).toBe('"␣"');
    expect(container.querySelector('[data-field="role"]')?.textContent).toBe('OTHER');
    expect(container.querySelector('[data-field="gradDir"]')?.textContent).toContain('SUPPRESS');

    // Click hidden driver row h00
    container.querySelector<HTMLButtonElement>('[data-hidden-unit="0"]')?.click();
    expect(onSelectHiddenUnit).toHaveBeenCalledWith(0);

    // PREV wraps 0 -> 2, NEXT wraps 2 -> 0
    container.querySelector<HTMLButtonElement>('[data-step="-1"]')?.click();
    expect(onSelectToken).toHaveBeenLastCalledWith(2);
    inspector.setSelectedToken(2);
    container.querySelector<HTMLButtonElement>('[data-step="1"]')?.click();
    expect(onSelectToken).toHaveBeenLastCalledWith(0);

    window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }));
    expect(onSelectToken).toHaveBeenLastCalledWith(null);
    container.querySelector<HTMLButtonElement>('[data-action="close"]')?.click();
    expect(onSelectToken).toHaveBeenLastCalledWith(null);

    inspector.dispose();
    expect(container.children).toHaveLength(0);
  });
});
