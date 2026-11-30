import type { HyperparameterSpec, HyperparameterValue } from '../telemetry/types';

export interface HyperparamFormState {
  readonly specs: readonly HyperparameterSpec[];
  readonly values: Readonly<Record<string, HyperparameterValue>>;
}

export interface HyperparamFormActions {
  onChange(key: string, value: HyperparameterValue): void;
}

interface NumberBinding {
  readonly kind: 'number';
  readonly spec: Extract<HyperparameterSpec, { kind: 'number' }>;
  readonly input: HTMLInputElement;
  readonly output: HTMLOutputElement;
}

interface SelectBinding {
  readonly kind: 'select';
  readonly spec: Extract<HyperparameterSpec, { kind: 'select' }>;
  readonly select: HTMLSelectElement;
}

interface BooleanBinding {
  readonly kind: 'boolean';
  readonly spec: Extract<HyperparameterSpec, { kind: 'boolean' }>;
  readonly button: HTMLButtonElement;
}

type FieldBinding = NumberBinding | SelectBinding | BooleanBinding;

/**
 * Isolated schema-driven HUD form rendering `number` sliders (linear or log),
 * `select` dropdowns, and `boolean` toggles from `HyperparameterSpec[]`.
 */
export class HyperparamForm {
  private readonly root: HTMLElement;
  private readonly actions: HyperparamFormActions;
  private readonly bodyEl: HTMLElement;
  private readonly bindings = new Map<string, FieldBinding>();
  private schemaSignature = '';

  constructor(root: HTMLElement, actions: HyperparamFormActions) {
    this.root = root;
    this.actions = actions;
    root.classList.add('panel', 'hyperparam-form');

    const title = document.createElement('h2');
    title.textContent = 'PARAMS // HYPERPARAMETERS';
    this.bodyEl = document.createElement('div');
    this.bodyEl.className = 'hyperparam-fields';
    root.replaceChildren(title, this.bodyEl);

    root.addEventListener('input', this.onInput);
    root.addEventListener('change', this.onChange);
    root.addEventListener('click', this.onClick);
  }

  render(state: HyperparamFormState): void {
    const sig = state.specs.map((s) => `${s.kind}:${s.key}:${s.label}`).join('|');
    if (sig !== this.schemaSignature) {
      this.schemaSignature = sig;
      this.rebuildFields(state.specs);
    }

    for (const spec of state.specs) {
      const binding = this.bindings.get(spec.key);
      if (!binding) continue;
      const val = state.values[spec.key] ?? spec.defaultValue;

      if (binding.kind === 'number' && typeof val === 'number') {
        const encoded = binding.spec.logScale ? Math.log10(Math.max(1e-9, val)) : val;
        if (document.activeElement !== binding.input) {
          binding.input.value = String(encoded);
        }
        binding.output.textContent = formatNumber(val);
      } else if (binding.kind === 'select' && typeof val === 'string') {
        binding.select.value = val;
      } else if (binding.kind === 'boolean' && typeof val === 'boolean') {
        binding.button.classList.toggle('active', val);
        binding.button.textContent = val ? 'ON' : 'OFF';
      }
    }
  }

  dispose(): void {
    this.root.removeEventListener('input', this.onInput);
    this.root.removeEventListener('change', this.onChange);
    this.root.removeEventListener('click', this.onClick);
    this.bindings.clear();
    this.root.replaceChildren();
    this.root.classList.remove('panel', 'hyperparam-form');
  }

  private rebuildFields(specs: readonly HyperparameterSpec[]): void {
    this.bindings.clear();
    this.bodyEl.replaceChildren();

    if (specs.length === 0) {
      const empty = document.createElement('div');
      empty.className = 'hyperparam-empty';
      empty.textContent = 'No tunable hyperparameters.';
      this.bodyEl.appendChild(empty);
      return;
    }

    for (const spec of specs) {
      if (spec.kind === 'number') {
        const row = document.createElement('label');
        row.className = 'slider hyperparam-row';
        const label = document.createElement('span');
        label.textContent = spec.label;
        const input = document.createElement('input');
        input.type = 'range';
        input.dataset.paramKey = spec.key;
        if (spec.logScale) {
          input.min = Math.log10(Math.max(1e-9, spec.min)).toFixed(3);
          input.max = Math.log10(Math.max(1e-9, spec.max)).toFixed(3);
          input.step = '0.02';
        } else {
          input.min = String(spec.min);
          input.max = String(spec.max);
          input.step = String(spec.step);
        }
        const output = document.createElement('output');
        row.append(label, input, output);
        this.bodyEl.appendChild(row);
        this.bindings.set(spec.key, { kind: 'number', spec, input, output });
      } else if (spec.kind === 'select') {
        const row = document.createElement('label');
        row.className = 'widget-field';
        const label = document.createElement('span');
        label.textContent = spec.label;
        const select = document.createElement('select');
        select.className = 'widget-select';
        select.dataset.paramKey = spec.key;
        for (const optSpec of spec.options) {
          const opt = document.createElement('option');
          opt.value = optSpec.value;
          opt.textContent = optSpec.label;
          select.appendChild(opt);
        }
        row.append(label, select);
        this.bodyEl.appendChild(row);
        this.bindings.set(spec.key, { kind: 'select', spec, select });
      } else {
        const row = document.createElement('div');
        row.className = 'widget-field';
        const label = document.createElement('span');
        label.textContent = spec.label;
        const button = document.createElement('button');
        button.type = 'button';
        button.dataset.paramToggle = spec.key;
        row.append(label, button);
        this.bodyEl.appendChild(row);
        this.bindings.set(spec.key, { kind: 'boolean', spec, button });
      }
    }
  }

  private readonly onInput = (e: Event): void => {
    const input = e.target;
    if (!(input instanceof HTMLInputElement)) return;
    const key = input.dataset.paramKey;
    if (!key) return;
    const binding = this.bindings.get(key);
    if (!binding || binding.kind !== 'number') return;

    const raw = Number(input.value);
    const val = binding.spec.logScale ? 10 ** raw : raw;
    binding.output.textContent = formatNumber(val);
    this.actions.onChange(key, val);
  };

  private readonly onChange = (e: Event): void => {
    const select = e.target;
    if (!(select instanceof HTMLSelectElement)) return;
    const key = select.dataset.paramKey;
    if (!key) return;
    const binding = this.bindings.get(key);
    if (!binding || binding.kind !== 'select') return;
    this.actions.onChange(key, select.value);
  };

  private readonly onClick = (e: MouseEvent): void => {
    const btn = (e.target as Element | null)?.closest<HTMLButtonElement>('button[data-param-toggle]');
    if (!btn) return;
    btn.blur();
    const key = btn.dataset.paramToggle;
    if (!key) return;
    const binding = this.bindings.get(key);
    if (!binding || binding.kind !== 'boolean') return;
    const next = !btn.classList.contains('active');
    btn.classList.toggle('active', next);
    btn.textContent = next ? 'ON' : 'OFF';
    this.actions.onChange(key, next);
  };
}

function formatNumber(n: number): string {
  if (Math.abs(n) >= 10 || Number.isInteger(n)) return String(Math.round(n * 100) / 100);
  if (Math.abs(n) >= 0.1) return n.toFixed(2);
  return n.toFixed(3);
}
