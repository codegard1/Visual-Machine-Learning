/**
 * Shared Monograph glossary (#45).
 *
 * Beat narrative strings reference entries with lightweight markup:
 *   - `[[perceptron]]`              → shows the entry's `term`, links to `perceptron`
 *   - `[[straight cut|decision-boundary]]` → shows "straight cut", links to `decision-boundary`
 *
 * Keep each definition to one or two plain-English sentences. Define a term once here
 * and reuse it from any chapter.
 */

export interface GlossaryEntry {
  /** Display name shown as the tooltip heading (and default link text). */
  readonly term: string;
  /** One- or two-sentence plain-English definition. */
  readonly definition: string;
}

export const GLOSSARY = {
  perceptron: {
    term: 'perceptron',
    definition:
      'The simplest artificial neuron: it multiplies each input by a weight, adds them up with a bias, and outputs 1 if the total is above zero, otherwise 0.',
  },
  'decision-boundary': {
    term: 'decision boundary',
    definition:
      'The line where the model switches its answer from 0 to 1. Points on one side get one answer, points on the other side get the other.',
  },
  'linearly-separable': {
    term: 'linearly separable',
    definition:
      'A dataset is linearly separable if one straight line (a flat plane in 3D) can put every 0 on one side and every 1 on the other.',
  },
  xor: {
    term: 'XOR (exclusive-or)',
    definition:
      'A logic gate that outputs 1 when its two inputs differ, and 0 when they match. Written x₁ ⊕ x₂.',
  },
  'single-layer': {
    term: 'single-layer',
    definition:
      'A network whose inputs connect straight to the output, with no hidden neurons in between. It can only ever draw one straight decision boundary.',
  },
  weights: {
    term: 'weights',
    definition:
      'Numbers that scale each input. Together they set which direction the decision boundary faces.',
  },
  bias: {
    term: 'bias',
    definition:
      'A number added after the weighted sum. It slides the decision boundary without rotating it.',
  },
  'hidden-layer': {
    term: 'hidden layer',
    definition:
      'Neurons between the input and output. Each hidden neuron transforms the input coordinates into a new feature, letting the network warp space before the final cut.',
  },
  backpropagation: {
    term: 'backpropagation',
    definition:
      'The algorithm that nudges every weight in the network — even hidden layers — by tracing how much each weight contributed to the final error.',
  },
  tanh: {
    term: 'tanh',
    definition:
      'A smooth S-shaped curve that squashes any number into the range −1 to +1, giving each hidden unit a smooth bend.',
  },
  relu: {
    term: 'ReLU',
    definition:
      'Rectified Linear Unit: outputs 0 for negative inputs and passes positive inputs unchanged, creating a sharp origami crease.',
  },
  'hinge-line': {
    term: 'hinge line',
    definition:
      'The straight boundary on the 2D floor where a ReLU neuron switches from flat (0) to sloping upward — like the fold line of a sheet of paper.',
  },
  'universal-approximation': {
    term: 'universal approximation',
    definition:
      'The principle that a neural network with enough hidden units can approximate any smooth shape or decision boundary.',
  },
  loss: {
    term: 'loss',
    definition:
      'A single score measuring how wrong the model’s predictions are. Training tries to move the weights to the lowest point on the loss surface.',
  },
  gradient: {
    term: 'gradient (∇L)',
    definition:
      'A vector pointing in the direction where the loss rises fastest. Moving in the opposite direction (−∇L) steps downhill.',
  },
  'learning-rate': {
    term: 'learning rate (η)',
    definition:
      'The step-size multiplier used when updating weights. Too small crawls; too large overshoots the valley and can explode.',
  },
  mse: {
    term: 'mean squared error (MSE)',
    definition:
      'A smooth loss that averages the squared distance between each prediction and its target, giving calculus a continuous slope everywhere.',
  },
  'step-function': {
    term: 'step function',
    definition:
      'A hard 0-or-1 threshold. Because its output stays flat almost everywhere and jumps at cliffs, its slope is zero and gradient descent cannot tell which way to move.',
  },
  paraboloid: {
    term: 'paraboloid',
    definition:
      'A smooth bowl-shaped 3D surface with a single lowest point at the bottom.',
  },
  contour: {
    term: 'contour line',
    definition:
      'A loop connecting weight pairs that have the exact same loss — like elevation rings on a topographic map.',
  },
  'condition-number': {
    term: 'condition number (κ)',
    definition:
      'The ratio of steepest to shallowest curvature (λ_max / λ_min). When κ is large, the loss bowl stretches into a narrow canyon.',
  },
  sgd: {
    term: 'SGD',
    definition:
      'Stochastic Gradient Descent: updates weights purely by taking a step of size η in the −∇L direction.',
  },
  momentum: {
    term: 'Momentum',
    definition:
      'Adds velocity to gradient descent so opposing wall bounces cancel out while steady downhill progress builds speed.',
  },
  rmsprop: {
    term: 'RMSProp',
    definition:
      'Scales each weight’s step by its recent gradient size, shrinking wild oscillations on steep walls and boosting tiny slopes.',
  },
  adam: {
    term: 'Adam',
    definition:
      'Combines Momentum (running average of gradients) with RMSProp (per-axis step scaling) for fast, stable progress across ravines and saddles.',
  },
  saddle: {
    term: 'saddle point',
    definition:
      'A flat ridge where the slope is nearly zero even though the surface drops away in another direction — like the middle of a horse saddle.',
  },
  'credit-assignment': {
    term: 'credit assignment',
    definition:
      'The problem of figuring out how much each buried weight in a multi-layer network helped or hurt the final loss.',
  },
  'chain-rule': {
    term: 'chain rule',
    definition:
      'A calculus rule that finds how a change in an early variable affects the final loss by multiplying each step’s local slope along the path between them.',
  },
  'local-derivative': {
    term: 'local slope',
    definition:
      'How steeply a single node’s output changes when its own input nudges slightly, ignoring the rest of the network. Backprop multiplies this by the incoming blame.',
  },
  'computational-graph': {
    term: 'computational graph',
    definition:
      'A diagram of nodes (values) and directed edges (operations/weights). Signals flow forward to compute loss, and blame flows backward to compute gradients.',
  },
  'vanishing-gradient': {
    term: 'vanishing gradient',
    definition:
      'When repeated multiplication by tiny local slopes (such as saturated tanh derivatives near 0) shrinks the backward blame signal until early weights barely learn.',
  },
  'dead-relu': {
    term: 'dead ReLU',
    definition:
      'A ReLU neuron whose pre-activation stays ≤ 0, outputting 0 with a local slope of exactly 0 — completely blocking backward gradients through that unit.',
  },
  autodiff: {
    term: 'reverse-mode autodiff',
    definition:
      'Computing every weight’s exact gradient in one forward pass plus one backward sweep through the graph, rather than nudging and re-evaluating each weight separately.',
  },
  'exploding-gradient': {
    term: 'exploding gradient',
    definition:
      'When repeated multiplication by large weights (> 1) amplifies backward blame exponentially across layers, causing updates to overshoot or overflow.',
  },
  'xavier-he-init': {
    term: 'Xavier / He initialization',
    definition:
      'Scaling starting weights to match layer width so signals and gradients neither shrink to zero nor blow up as they cross many layers.',
  },
  'gradient-clipping': {
    term: 'gradient clipping',
    definition:
      'Capping the global gradient norm at a safe ceiling (e.g. 1.0) so exploding spikes cannot wreck the weights in a single step.',
  },
  'skip-connection': {
    term: 'residual skip connection',
    definition:
      'A shortcut rail adding a layer’s input directly to its output (aₗ = aₗ₋₁ + F(aₗ₋₁)). During backprop it adds a +1 identity term so gradients flow straight back to early layers.',
  },
  'layer-norm': {
    term: 'LayerNorm / RMSNorm',
    definition:
      'Rescaling a layer’s activation vector to a steady unit size before the next weight matrix. Paired with +x skip connections, it prevents signals and gradients from compounding out of control across deep stacks.',
  },
  enclave: {
    term: 'enclave',
    definition:
      'A piece of one country’s land entirely surrounded by another country. Baarle has Belgian enclaves inside the Netherlands, with Dutch enclaves inside some of those.',
  },
  width: {
    term: 'width',
    definition:
      'The number of neurons in one layer. A wider layer has more folds to place, but each fold is still made the same way.',
  },
  depth: {
    term: 'depth',
    definition:
      'The number of layers stacked between input and output. Each layer works on what the layer below produced, so its folds build on the earlier ones.',
  },
  'linear-region': {
    term: 'linear region',
    definition:
      'One of the flat pieces a ReLU network’s surface is made of. Inside a region no neuron switches on or off, so the output changes in a straight line; the fold lines are the region boundaries.',
  },
  'dense-layer': {
    term: 'dense layer',
    definition:
      'A layer in which every neuron has its own weight for every input it is given. Also called a fully connected layer.',
  },
  kernel: {
    term: 'kernel',
    definition:
      'A small grid of weights, here 5 × 5, that is laid over one patch of a picture at a time. Also called a filter.',
  },
  convolution: {
    term: 'convolution',
    definition:
      'Sliding one kernel over a picture and, at every position, adding up weight × pixel for the patch underneath. The result is one total per position.',
  },
  'feature-map': {
    term: 'feature map',
    definition:
      'The grid of totals one kernel produces as it slides over a picture: bright where the patch under it matched the kernel.',
  },
  'weight-sharing': {
    term: 'weight sharing',
    definition:
      'Using the same weights at every position of a picture instead of separate weights for each pixel, so that what is learned in one place applies in all of them.',
  },
  'max-pooling': {
    term: 'max pooling',
    definition:
      'Keeping only the largest of a group of values in a feature map. It records that the kernel matched somewhere and throws away exactly where.',
  },
  embedding: {
    term: 'embedding',
    definition:
      'The list of numbers a network computes for an input on the way to its answer. Inputs the network treats as alike get lists that lie close together.',
  },
  'language-model': {
    term: 'language model',
    definition:
      'Anything that, given the letters or words so far, gives every possible next one a share. The shares add up to 1.',
  },
  surprise: {
    term: 'surprise',
    definition:
      'A score for one guess: −ln of the share given to what actually came. It is 0 when the guess was certain and right, and grows as the share shrinks. Also called cross-entropy loss when averaged.',
  },
  overfitting: {
    term: 'overfitting',
    definition:
      'Doing better and better on the examples a model learned from while doing worse on new ones. The model has stored the examples instead of what they have in common.',
  },
  attention: {
    term: 'attention',
    definition:
      'A way for a network to look back over everything it was given and weigh each part by how much it matters now, instead of reading a fixed number of places.',
  },
  imagenet: {
    term: 'ImageNet',
    definition:
      'A collection of labelled photographs gathered for research. Its yearly contest used 1.2 million training photographs in 1,000 categories.',
  },
} as const satisfies Record<string, GlossaryEntry>;

export type GlossaryId = keyof typeof GLOSSARY;

export function isGlossaryId(id: string): id is GlossaryId {
  return Object.prototype.hasOwnProperty.call(GLOSSARY, id);
}

export function getGlossaryEntry(id: string): GlossaryEntry | null {
  return isGlossaryId(id) ? GLOSSARY[id] : null;
}

export interface GlossaryItem extends GlossaryEntry {
  readonly id: GlossaryId;
}

/** Returns all glossary entries sorted alphabetically by `term`. */
export function listGlossaryEntries(): GlossaryItem[] {
  return (Object.keys(GLOSSARY) as GlossaryId[])
    .map((id) => ({ id, ...GLOSSARY[id] }))
    .sort((a, b) => a.term.localeCompare(b.term, 'en', { sensitivity: 'base' }));
}

export type GlossarySegment =
  | { readonly kind: 'text'; readonly text: string }
  | { readonly kind: 'term'; readonly text: string; readonly id: string };

const MARKUP_RE = /\[\[([^\]|]+?)(?:\|([^\]]+?))?\]\]/g;

/** Splits narrative text into plain text and glossary-term segments. */
export function parseGlossaryMarkup(source: string): GlossarySegment[] {
  const segments: GlossarySegment[] = [];
  let cursor = 0;
  for (const match of source.matchAll(MARKUP_RE)) {
    const start = match.index ?? 0;
    if (start > cursor) {
      segments.push({ kind: 'text', text: source.slice(cursor, start) });
    }
    const first = match[1].trim();
    const second = match[2]?.trim();
    const id = second ?? first;
    const text = second ? first : getGlossaryEntry(id)?.term ?? first;
    segments.push({ kind: 'term', text, id });
    cursor = start + match[0].length;
  }
  if (cursor < source.length) {
    segments.push({ kind: 'text', text: source.slice(cursor) });
  }
  return segments;
}

/** Returns the plain reading text with all glossary markup resolved. */
export function stripGlossaryMarkup(source: string): string {
  return parseGlossaryMarkup(source)
    .map((s) => s.text)
    .join('');
}

/** Lists every glossary id referenced by the given strings (duplicates removed). */
export function collectGlossaryRefs(sources: readonly string[]): string[] {
  const ids = new Set<string>();
  for (const src of sources) {
    for (const seg of parseGlossaryMarkup(src)) {
      if (seg.kind === 'term') ids.add(seg.id);
    }
  }
  return [...ids];
}
