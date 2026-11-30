import { Rng } from '../model/rng';
import type {
  ConnectionDescriptor,
  LayerDescriptor,
  LayerTelemetry,
  NetworkPayload,
  NetworkTopology,
  TokenProbability,
  WeightTelemetry,
} from '../telemetry/types';
import type { FixtureSequence } from './types';

export type NetworkFixturePreset = 'tiny' | 'default' | 'wide' | 'deep';

interface PresetSpec {
  readonly label: string;
  readonly layers: readonly { readonly id: string; readonly label: string; readonly size: number; readonly kind: LayerDescriptor['kind'] }[];
  readonly vocab: readonly string[];
  readonly topK: number;
}

const PRESETS: Record<NetworkFixturePreset, PresetSpec> = {
  tiny: {
    label: 'Tiny (6 -> 8 -> 8)',
    vocab: ['a', 'b', 'c', 'd', 'e', 'f', 'g', ' '],
    topK: 4,
    layers: [
      { id: 'embed', label: 'EMBED 2x3', size: 6, kind: 'input' },
      { id: 'hidden', label: 'TANH 8', size: 8, kind: 'hidden' },
      { id: 'output', label: 'SOFTMAX 8', size: 8, kind: 'output' },
    ],
  },
  default: {
    label: 'Default (18 -> 24 -> 28)',
    vocab: Array.from('abcdefghijklmnopqrstuvwxyz .'),
    topK: 8,
    layers: [
      { id: 'embed', label: 'EMBED 3x6', size: 18, kind: 'input' },
      { id: 'hidden', label: 'TANH 24', size: 24, kind: 'hidden' },
      { id: 'output', label: 'SOFTMAX 28', size: 28, kind: 'output' },
    ],
  },
  wide: {
    label: 'Wide (24 -> 48 -> 28)',
    vocab: Array.from('abcdefghijklmnopqrstuvwxyz .'),
    topK: 8,
    layers: [
      { id: 'embed', label: 'EMBED 4x6', size: 24, kind: 'input' },
      { id: 'hidden', label: 'TANH 48', size: 48, kind: 'hidden' },
      { id: 'output', label: 'SOFTMAX 28', size: 28, kind: 'output' },
    ],
  },
  deep: {
    label: 'Deep (12 -> 16 -> 16 -> 12 -> 16)',
    vocab: Array.from('abcdefghijklmnop'),
    topK: 6,
    layers: [
      { id: 'embed', label: 'EMBED 3x4', size: 12, kind: 'input' },
      { id: 'h1', label: 'TANH 16', size: 16, kind: 'hidden' },
      { id: 'h2', label: 'TANH 16', size: 16, kind: 'hidden' },
      { id: 'h3', label: 'TANH 12', size: 12, kind: 'hidden' },
      { id: 'output', label: 'SOFTMAX 16', size: 16, kind: 'output' },
    ],
  },
};

const STEP_COUNT = 25;

/** Creates a deterministic sequence of `NetworkPayload` steps for isolated `NetworkView` testing. */
export function createNetworkFixture(
  preset: NetworkFixturePreset = 'default',
  seed = 1337,
): FixtureSequence<NetworkPayload> {
  const spec = PRESETS[preset];
  const connections: ConnectionDescriptor[] = [];
  for (let i = 0; i < spec.layers.length - 1; i++) {
    const from = spec.layers[i];
    const to = spec.layers[i + 1];
    connections.push({
      id: `W${i + 1}`,
      fromLayer: from.id,
      toLayer: to.id,
      rows: from.size,
      cols: to.size,
    });
  }
  const topology: NetworkTopology = {
    layers: spec.layers,
    connections,
    vocab: spec.vocab,
  };

  return {
    id: `network-${preset}`,
    label: spec.label,
    kind: 'network',
    stepCount: STEP_COUNT,
    getStep(stepIndex: number): NetworkPayload {
      const step = Math.max(0, Math.min(STEP_COUNT - 1, Math.trunc(stepIndex)));
      const rng = new Rng((seed + step * 7919) >>> 0);
      const progress = step / Math.max(1, STEP_COUNT - 1);

      const layers: LayerTelemetry[] = spec.layers.map((layer) => {
        const activations = new Float32Array(layer.size);
        if (layer.kind === 'output') {
          let maxLogit = -Infinity;
          for (let i = 0; i < layer.size; i++) {
            const bias = i === step % layer.size ? 1.5 * progress : 0;
            const v = rng.gaussian() * 0.8 + bias;
            activations[i] = v;
            if (v > maxLogit) maxLogit = v;
          }
          let sum = 0;
          for (let i = 0; i < layer.size; i++) {
            const e = Math.exp(activations[i] - maxLogit);
            activations[i] = e;
            sum += e;
          }
          for (let i = 0; i < layer.size; i++) {
            activations[i] /= sum;
          }
        } else {
          for (let i = 0; i < layer.size; i++) {
            activations[i] = Math.tanh(rng.gaussian() * 0.9);
          }
        }
        return { id: layer.id, activations };
      });

      const weights: WeightTelemetry[] = connections.map((conn, cIdx) => {
        const values = new Float32Array(conn.rows * conn.cols);
        const wRng = new Rng((seed + cIdx * 104729 + step * 31) >>> 0);
        const scale = (0.35 + 0.4 * progress) / Math.sqrt(conn.rows);
        let sumAbs = 0;
        let maxAbs = 0;
        for (let i = 0; i < values.length; i++) {
          const val = wRng.gaussian() * scale;
          values[i] = val;
          const a = Math.abs(val);
          sumAbs += a;
          if (a > maxAbs) maxAbs = a;
        }
        return {
          id: conn.id,
          values,
          meanAbs: values.length > 0 ? sumAbs / values.length : 0,
          maxAbs,
        };
      });

      const outProbs = layers[layers.length - 1].activations;
      const targetIdx = step % spec.vocab.length;
      const ranked: TokenProbability[] = [];
      for (let i = 0; i < spec.vocab.length; i++) {
        ranked.push({
          token: spec.vocab[i],
          index: i,
          probability: outProbs[i],
        });
      }
      ranked.sort((a, b) => b.probability - a.probability);

      const loss = Math.max(0.25, Math.log(spec.vocab.length) * (1 - 0.65 * progress) + 0.05 * Math.sin(step));
      const smoothedLoss = Math.max(0.25, Math.log(spec.vocab.length) * (1 - 0.6 * progress));

      const contextChars: string[] = [];
      for (let i = 0; i < 3; i++) {
        contextChars.push(spec.vocab[(step + i) % spec.vocab.length]);
      }

      return {
        kind: 'network',
        topology,
        snapshot: {
          step,
          loss,
          smoothedLoss,
          learningRate: 0.2,
          batchSize: 32,
          layers,
          weights,
          prediction: {
            context: contextChars.join(''),
            target: spec.vocab[targetIdx],
            targetProbability: outProbs[targetIdx],
            topK: ranked.slice(0, spec.topK),
          },
          sample: `step-${step.toString().padStart(2, '0')} synthetic cad sequence`,
        },
      };
    },
  };
}
