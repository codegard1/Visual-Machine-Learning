/**
 * AlexNet as published in 2012 (Krizhevsky, Sutskever and Hinton, "ImageNet Classification with
 * Deep Convolutional Neural Networks"), reduced to the numbers needed to draw it to scale.
 *
 * Nothing here is typed in as a total: every output size and weight count is worked out from
 * the kernel sizes, strides and channel counts below.
 */

interface ConvSpec {
  readonly kind: 'conv';
  readonly name: string;
  readonly kernels: number;
  readonly kernelSide: number;
  readonly stride: number;
  readonly padding: number;
  /**
   * The paper split some layers between its two graphics cards, so that each kernel there sees
   * only half of the channels below it.
   */
  readonly groups: number;
  /** Side and stride of the max-pooling window that follows, or null when there is none. */
  readonly pool: readonly [side: number, stride: number] | null;
}

interface DenseSpec {
  readonly kind: 'dense';
  readonly name: string;
  readonly neurons: number;
}

/** The side of the input picture that makes the first layer's arithmetic come out whole. */
export const ALEXNET_INPUT_SIDE = 227;
export const ALEXNET_INPUT_CHANNELS = 3;

const SPECS: readonly (ConvSpec | DenseSpec)[] = [
  { kind: 'conv', name: 'CONV 1', kernels: 96, kernelSide: 11, stride: 4, padding: 0, groups: 1, pool: [3, 2] },
  { kind: 'conv', name: 'CONV 2', kernels: 256, kernelSide: 5, stride: 1, padding: 2, groups: 2, pool: [3, 2] },
  { kind: 'conv', name: 'CONV 3', kernels: 384, kernelSide: 3, stride: 1, padding: 1, groups: 1, pool: null },
  { kind: 'conv', name: 'CONV 4', kernels: 384, kernelSide: 3, stride: 1, padding: 1, groups: 2, pool: null },
  { kind: 'conv', name: 'CONV 5', kernels: 256, kernelSide: 3, stride: 1, padding: 1, groups: 2, pool: [3, 2] },
  { kind: 'dense', name: 'DENSE 6', neurons: 4096 },
  { kind: 'dense', name: 'DENSE 7', neurons: 4096 },
  { kind: 'dense', name: 'OUTPUT', neurons: 1000 },
];

export interface AlexNetLayer {
  readonly name: string;
  readonly kind: 'input' | 'conv' | 'dense';
  /** Side of the square grid of outputs; 1 for a dense layer, which has no grid. */
  readonly side: number;
  /** Output channels (kernels) of a convolution layer, or neurons of a dense layer. */
  readonly channels: number;
  /** Weights and biases; 0 for the input. */
  readonly weights: number;
  /** Numbers this layer hands to the next. */
  readonly outputs: number;
  /** Convolution layers only: kernel side, stride, and channels each kernel reads. */
  readonly kernelSide: number;
  readonly stride: number;
  readonly kernelDepth: number;
  /** Numbers each neuron of a dense layer reads. */
  readonly inputs: number;
}

function buildLayers(): AlexNetLayer[] {
  const layers: AlexNetLayer[] = [
    {
      name: 'INPUT',
      kind: 'input',
      side: ALEXNET_INPUT_SIDE,
      channels: ALEXNET_INPUT_CHANNELS,
      weights: 0,
      outputs: ALEXNET_INPUT_SIDE * ALEXNET_INPUT_SIDE * ALEXNET_INPUT_CHANNELS,
      kernelSide: 0,
      stride: 0,
      kernelDepth: 0,
      inputs: 0,
    },
  ];
  // What the next layer reads: a grid of `side × side × channels` numbers.
  let side = ALEXNET_INPUT_SIDE;
  let channels = ALEXNET_INPUT_CHANNELS;
  for (const spec of SPECS) {
    if (spec.kind === 'conv') {
      const outSide = Math.floor((side + 2 * spec.padding - spec.kernelSide) / spec.stride) + 1;
      const kernelDepth = channels / spec.groups;
      layers.push({
        name: spec.name,
        kind: 'conv',
        side: outSide,
        channels: spec.kernels,
        weights: spec.kernels * spec.kernelSide * spec.kernelSide * kernelDepth + spec.kernels,
        outputs: outSide * outSide * spec.kernels,
        kernelSide: spec.kernelSide,
        stride: spec.stride,
        kernelDepth,
        inputs: 0,
      });
      side = spec.pool ? Math.floor((outSide - spec.pool[0]) / spec.pool[1]) + 1 : outSide;
      channels = spec.kernels;
    } else {
      const inputs = side * side * channels;
      layers.push({
        name: spec.name,
        kind: 'dense',
        side: 1,
        channels: spec.neurons,
        weights: spec.neurons * inputs + spec.neurons,
        outputs: spec.neurons,
        kernelSide: 0,
        stride: 0,
        kernelDepth: 0,
        inputs,
      });
      side = 1;
      channels = spec.neurons;
    }
  }
  return layers;
}

/** The input and the eight layers with weights, in order. */
export const ALEXNET_LAYERS: readonly AlexNetLayer[] = buildLayers();

const sumWeights = (kind: AlexNetLayer['kind']): number =>
  ALEXNET_LAYERS.reduce((total, layer) => total + (layer.kind === kind ? layer.weights : 0), 0);

export const ALEXNET_CONV_WEIGHTS = sumWeights('conv');
export const ALEXNET_DENSE_WEIGHTS = sumWeights('dense');
export const ALEXNET_TOTAL_WEIGHTS = ALEXNET_CONV_WEIGHTS + ALEXNET_DENSE_WEIGHTS;

const formatCount = (value: number): string => value.toLocaleString('en-US');

/** Two lines about one layer: what it is and what it produces, then what it costs. */
export function describeLayer(index: number): readonly [headline: string, detail: string] {
  const layer = ALEXNET_LAYERS[Math.min(ALEXNET_LAYERS.length - 1, Math.max(0, index))];
  if (layer.kind === 'input') {
    return [
      `INPUT · A COLOUR PHOTOGRAPH, ${layer.side} × ${layer.side} PIXELS × ${layer.channels} COLOURS`,
      `${formatCount(layer.outputs)} NUMBERS · NO WEIGHTS`,
    ];
  }
  const share = ((layer.weights / ALEXNET_TOTAL_WEIGHTS) * 100).toFixed(layer.weights / ALEXNET_TOTAL_WEIGHTS < 0.01 ? 2 : 1);
  const cost = `${formatCount(layer.weights)} WEIGHTS · ${share}% OF THE NETWORK`;
  if (layer.kind === 'conv') {
    return [
      `${layer.name} · ${layer.channels} KERNELS OF ${layer.kernelSide} × ${layer.kernelSide} × ${layer.kernelDepth}, MOVED ${layer.stride} PIXEL${layer.stride === 1 ? '' : 'S'} AT A TIME`,
      `${layer.channels} MAPS OF ${layer.side} × ${layer.side} · ${cost}`,
    ];
  }
  return [
    `${layer.name} · ${formatCount(layer.channels)} NEURONS, EACH WIRED TO ALL ${formatCount(layer.inputs)} NUMBERS BELOW`,
    cost,
  ];
}
