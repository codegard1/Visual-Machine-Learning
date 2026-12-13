import type { AlgorithmDescriptor, HyperparameterValue } from '../telemetry/types';

/**
 * Stage contract for the composable training pipeline.
 *
 * A "stage slot" is a position in the pipeline where one component can be
 * swapped for another. A core model opts into a slot simply by exposing a
 * `select` hyperparameter with the slot's `paramKey`; the configurator, the
 * params form, swap markers and persistence all derive from that one fact, so
 * plugging a new architecture into the stage needs no HUD changes.
 */
export type StageSlotId =
  | 'corpus'
  | 'probe'
  | 'model'
  | 'init'
  | 'activation'
  | 'optimizer'
  | 'lrPolicy';

/** `forward` slots carry data toward the output; `feedback` slots act on the backward pass. */
export type StageRail = 'forward' | 'feedback';

export interface StageSlotDefinition {
  readonly id: StageSlotId;
  readonly label: string;
  /** Compact tag used in swap markers on the metric trace. */
  readonly shortLabel: string;
  readonly rail: StageRail;
  /** Hyperparameter key backing the slot, or `null` for the core-model slot. */
  readonly paramKey: string | null;
  /** Swapping keeps the current weights and step count (no re-initialization). */
  readonly hotSwappable: boolean;
}

export const STAGE_SLOTS: readonly StageSlotDefinition[] = [
  { id: 'corpus', label: 'CORPUS', shortLabel: 'DATA', rail: 'forward', paramKey: 'corpus', hotSwappable: false },
  { id: 'probe', label: 'EMBED PROBE', shortLabel: 'PROBE', rail: 'forward', paramKey: 'probe', hotSwappable: true },
  { id: 'model', label: 'MODEL', shortLabel: 'MODEL', rail: 'forward', paramKey: null, hotSwappable: false },
  { id: 'init', label: 'WEIGHT INIT', shortLabel: 'INIT', rail: 'forward', paramKey: 'init', hotSwappable: false },
  { id: 'activation', label: 'HIDDEN UNIT', shortLabel: 'UNIT', rail: 'forward', paramKey: 'activation', hotSwappable: true },
  { id: 'optimizer', label: 'OPTIMIZER', shortLabel: 'OPT', rail: 'feedback', paramKey: 'optimizer', hotSwappable: true },
  { id: 'lrPolicy', label: 'LR POLICY', shortLabel: 'LR', rail: 'feedback', paramKey: 'lrPolicy', hotSwappable: true },
];

const SLOT_BY_PARAM_KEY: ReadonlyMap<string, StageSlotDefinition> = new Map(
  STAGE_SLOTS.filter((s) => s.paramKey !== null).map((s) => [s.paramKey as string, s]),
);

/** Hyperparameter keys owned by the stage configurator rather than the params form. */
export const STAGE_PARAM_KEYS: ReadonlySet<string> = new Set(SLOT_BY_PARAM_KEY.keys());

/** Stage hyperparameters that may be swapped mid-run without invalidating trained weights. */
export const HOT_SWAPPABLE_STAGE_KEYS: ReadonlySet<string> = new Set(
  STAGE_SLOTS.filter((s) => s.hotSwappable && s.paramKey !== null).map((s) => s.paramKey as string),
);

/** Core architectures that mount into the pipeline's center slot (everything else is sandbox). */
export const PIPELINE_CORE_IDS: ReadonlySet<string> = new Set([
  'char-mlp',
  'mlp-space-folding',
  'tiny-cnn-2d',
  'tiny-transformer',
  'autoencoder-vae',
]);

export function isPipelineCore(algorithmId: string): boolean {
  return PIPELINE_CORE_IDS.has(algorithmId);
}

export function stageSlotForParamKey(key: string): StageSlotDefinition | null {
  return SLOT_BY_PARAM_KEY.get(key) ?? null;
}

export interface StageSlotOption {
  readonly value: string;
  readonly label: string;
  /** Shown but not selectable (e.g. not yet earned in the campaign). */
  readonly locked?: boolean;
}

export interface StageSlotState extends StageSlotDefinition {
  /** `false` when the active core has a fixed component in this position. */
  readonly supported: boolean;
  readonly options: readonly StageSlotOption[];
  readonly value: string;
  readonly baselineValue: string;
  /** `true` when the mounted component differs from the core's baseline. */
  readonly swapped: boolean;
}

/**
 * Resolves every stage slot for the active core: which components can be
 * mounted, which one is mounted now, and whether it differs from baseline.
 */
export function describeStage(
  active: AlgorithmDescriptor,
  values: Readonly<Record<string, HyperparameterValue>>,
  cores: readonly AlgorithmDescriptor[],
): StageSlotState[] {
  return STAGE_SLOTS.map((slot): StageSlotState => {
    if (slot.paramKey === null) {
      const baselineValue = cores[0]?.id ?? active.id;
      return {
        ...slot,
        supported: cores.length > 0,
        options: cores.map((c) => ({ value: c.id, label: c.shortName })),
        value: active.id,
        baselineValue,
        swapped: active.id !== baselineValue,
      };
    }
    const spec = active.hyperparameters.find((h) => h.key === slot.paramKey);
    if (!spec || spec.kind !== 'select') {
      return { ...slot, supported: false, options: [], value: '', baselineValue: '', swapped: false };
    }
    const raw = values[slot.paramKey];
    const candidate = typeof raw === 'number' ? String(raw) : raw;
    const value =
      typeof candidate === 'string' && spec.options.some((o) => o.value === candidate)
        ? candidate
        : spec.defaultValue;
    return {
      ...slot,
      supported: true,
      options: spec.options,
      value,
      baselineValue: spec.defaultValue,
      swapped: value !== spec.defaultValue,
    };
  });
}

/** Strips the "(Baseline)" style suffix so option labels fit in trace markers. */
export function compactOptionLabel(label: string): string {
  return label.replace(/\s*\(.*\)\s*$/, '').trim().toUpperCase();
}

/** Marker text for a component swap, e.g. `OPT ADAM`. */
export function formatStageSwap(slot: StageSlotDefinition, optionLabel: string): string {
  return `${slot.shortLabel} ${compactOptionLabel(optionLabel)}`;
}

export interface StageSwapMarker {
  readonly label: string;
  /** Training step at which the component was swapped. */
  readonly step: number;
  /** Total number of metric samples recorded when the swap happened. */
  readonly sampleIndex: number;
  /** Smoothed metric just before the swap, or `NaN` when no history existed. */
  readonly lossBefore: number;
}

/** Mean of the trailing `window` finite samples, used to compare loss before/after a swap. */
export function trailingMean(values: readonly number[], window = 8): number {
  let sum = 0;
  let count = 0;
  for (let i = values.length - 1; i >= 0 && count < window; i--) {
    if (Number.isFinite(values[i])) {
      sum += values[i];
      count++;
    }
  }
  return count > 0 ? sum / count : Number.NaN;
}
