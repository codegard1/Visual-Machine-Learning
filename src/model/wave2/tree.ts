import type {
  AlgorithmDescriptor,
  HyperparameterValue,
  PointCloudPayload,
} from '../../telemetry/types';
import type { AlgorithmEngine, AlgorithmWeights } from '../engine';
import { Rng } from '../rng';

export type TreeCriterion = 'gini' | 'entropy';
export type TreeMode = 'cart' | 'forest';

export interface TreeEngineConfig {
  readonly seed: number;
  readonly mode: TreeMode;
  readonly criterion: TreeCriterion;
  readonly treeCount: number;
  readonly maxDepth: number;
  readonly minSamplesSplit: number;
  readonly maxFeatures: number;
  readonly sampleCount: number;
}

export const DEFAULT_TREE_CONFIG: TreeEngineConfig = {
  seed: 4242,
  mode: 'cart',
  criterion: 'gini',
  treeCount: 12,
  maxDepth: 6,
  minSamplesSplit: 4,
  maxFeatures: 2,
  sampleCount: 120,
};

interface TreeNode {
  readonly leaf: boolean;
  readonly feature: number;
  readonly threshold: number;
  readonly prediction: number;
  readonly impurity: number;
  readonly impurityDecrease: number;
  readonly sampleCount: number;
  readonly left?: TreeNode;
  readonly right?: TreeNode;
}

export interface TreePartition {
  readonly treeIndex: number;
  readonly feature: 0 | 1;
  readonly threshold: number;
  readonly impurityDecrease: number;
  readonly depth: number;
  readonly min: readonly [number, number];
  readonly max: readonly [number, number];
}

export interface TreeSnapshot extends PointCloudPayload {
  readonly accuracy: number;
  readonly depth: number;
  readonly leafCount: number;
  readonly impurityReduction: number;
  readonly featureImportance: Float32Array;
  readonly predictions: Int32Array;
  readonly partitions: readonly TreePartition[];
}

export const TREE_DESCRIPTOR: AlgorithmDescriptor = {
  id: 'tree-forest',
  name: 'Decision Tree (CART) & Random Forest',
  shortName: 'Tree / Forest',
  wave: 2,
  category: 'classification',
  description: 'CART partitioning and bootstrap random forests with Gini or entropy splits.',
  supportedViews: ['point-cloud'],
  hyperparameters: [
    {
      kind: 'number',
      key: 'maxDepth',
      label: 'Maximum depth',
      min: 1,
      max: 8,
      step: 1,
      defaultValue: DEFAULT_TREE_CONFIG.maxDepth,
    },
    {
      kind: 'number',
      key: 'minSamplesSplit',
      label: 'Minimum split samples',
      min: 2,
      max: 20,
      step: 1,
      defaultValue: DEFAULT_TREE_CONFIG.minSamplesSplit,
    },
  ],
  defaultHyperparams: {
    maxDepth: DEFAULT_TREE_CONFIG.maxDepth,
    minSamplesSplit: DEFAULT_TREE_CONFIG.minSamplesSplit,
  },
};

/** Incrementally deepens a CART tree or bootstrap random forest on a 2D cloud. */
export class TreeEngine implements AlgorithmEngine<TreeSnapshot, AlgorithmDescriptor> {
  readonly #config: TreeEngineConfig;
  readonly #features: Float32Array;
  readonly #labels: Int32Array;
  readonly #bootstrapIndices: readonly Int32Array[];
  readonly #nodeCapacity: number;
  #maxDepth: number;
  #minSamplesSplit: number;
  #trees: TreeNode[] = [];
  #step = 0;

  constructor(config: Partial<TreeEngineConfig> = {}) {
    this.#config = { ...DEFAULT_TREE_CONFIG, ...config };
    this.validate();
    this.#maxDepth = this.#config.maxDepth;
    this.#minSamplesSplit = this.#config.minSamplesSplit;
    this.#nodeCapacity = 2 ** 9 - 1;
    this.#features = new Float32Array(this.#config.sampleCount * 2);
    this.#labels = new Int32Array(this.#config.sampleCount);
    const rng = new Rng(this.#config.seed);
    this.generateCloud(rng);
    const count = this.#config.mode === 'forest' ? this.#config.treeCount : 1;
    this.#bootstrapIndices = Array.from({ length: count }, () => {
      const indices = new Int32Array(this.#config.sampleCount);
      for (let i = 0; i < indices.length; i++) indices[i] = rng.int(indices.length);
      return indices;
    });
    this.rebuild(0);
  }

  get step(): number {
    return this.#step;
  }

  trainStep(): number {
    const nextDepth = Math.min(this.#step + 1, this.#maxDepth);
    this.rebuild(nextDepth);
    this.#step++;
    return 1 - this.snapshot().accuracy;
  }

  snapshot(): TreeSnapshot {
    const predictions = new Int32Array(this.#labels.length);
    const highlighted: number[] = [];
    let correct = 0;
    for (let i = 0; i < this.#labels.length; i++) {
      const votes = new Float32Array(3);
      for (const tree of this.#trees) votes[this.predict(tree, this.#features, i)]++;
      predictions[i] = argmax(votes);
      if (predictions[i] === this.#labels[i]) correct++;
      else highlighted.push(i);
    }

    const importance = new Float32Array(2);
    let rootImpurity = 0;
    let remainingImpurity = 0;
    let leaves = 0;
    let maxDepth = 0;
    const partitions: TreePartition[] = [];
    for (let i = 0; i < this.#trees.length; i++) {
      this.collectTreeStats(
        this.#trees[i],
        i,
        0,
        [-Infinity, -Infinity],
        [Infinity, Infinity],
        importance,
        partitions,
        (leaf, depth) => {
          leaves++;
          remainingImpurity += leaf.impurity * leaf.sampleCount;
          maxDepth = Math.max(maxDepth, depth);
        },
      );
      rootImpurity += this.#trees[i].impurity * this.#labels.length;
    }
    const importanceSum = importance[0] + importance[1];
    if (importanceSum > 0) {
      importance[0] /= importanceSum;
      importance[1] /= importanceSum;
    }
    const positions = new Float32Array(this.#labels.length * 3);
    for (let i = 0; i < this.#labels.length; i++) {
      positions[i * 3] = this.#features[i * 2];
      positions[i * 3 + 1] = predictions[i];
      positions[i * 3 + 2] = this.#features[i * 2 + 1];
    }
    return {
      kind: 'point-cloud',
      step: this.#step,
      positions,
      labels: this.#labels.slice(),
      highlighted,
      accuracy: correct / this.#labels.length,
      depth: maxDepth,
      leafCount: leaves,
      impurityReduction: rootImpurity - remainingImpurity,
      featureImportance: importance,
      predictions,
      partitions,
    };
  }

  topology(): AlgorithmDescriptor {
    return TREE_DESCRIPTOR;
  }

  getHyperparameters(): Readonly<Record<string, HyperparameterValue>> {
    return { maxDepth: this.#maxDepth, minSamplesSplit: this.#minSamplesSplit };
  }

  setHyperparameter(key: string, value: HyperparameterValue): void {
    if (key === 'maxDepth') {
      if (typeof value !== 'number' || !Number.isInteger(value) || value < 1 || value > 8) {
        throw new Error('maxDepth must be an integer between 1 and 8');
      }
      this.#maxDepth = value;
      return;
    }
    if (key === 'minSamplesSplit') {
      if (typeof value !== 'number' || !Number.isInteger(value) || value < 2) {
        throw new Error('minSamplesSplit must be an integer of at least 2');
      }
      this.#minSamplesSplit = value;
      return;
    }
    throw new Error(`Unknown tree hyperparameter "${key}"`);
  }

  getWeights(): AlgorithmWeights {
    const nodes = new Float32Array(this.#trees.length * this.#nodeCapacity * 7);
    nodes.fill(-1);
    for (let tree = 0; tree < this.#trees.length; tree++) {
      this.serializeNode(
        this.#trees[tree],
        tree * this.#nodeCapacity,
        0,
        nodes,
      );
    }
    return { step: new Float32Array([this.#step]), nodes };
  }

  loadWeights(weights: AlgorithmWeights): void {
    const nodeCount = this.#trees.length * this.#nodeCapacity * 7;
    if (
      Object.keys(weights).length !== 2 ||
      !Object.hasOwn(weights, 'step') ||
      !Object.hasOwn(weights, 'nodes')
    ) {
      throw new Error('Weights must contain exactly: step, nodes');
    }
    if (!(weights.step instanceof Float32Array) || weights.step.length !== 1) {
      throw new Error('Weight "step" must be a Float32Array of length 1');
    }
    const nextStep = weights.step[0];
    if (!Number.isInteger(nextStep) || nextStep < 0) {
      throw new Error('Weight "step" must contain a non-negative integer');
    }
    if (!(weights.nodes instanceof Float32Array) || weights.nodes.length !== nodeCount) {
      throw new Error(`Weight "nodes" must be a Float32Array of length ${nodeCount}`);
    }
    const nextTrees = Array.from({ length: this.#trees.length }, (_, tree) =>
      this.deserializeNode(weights.nodes, tree * this.#nodeCapacity, 0),
    );
    this.#step = nextStep;
    this.#trees = nextTrees;
  }

  private validate(): void {
    if (!Number.isInteger(this.#config.treeCount) || this.#config.treeCount < 1) {
      throw new Error('treeCount must be a positive integer');
    }
    if (!Number.isInteger(this.#config.maxDepth) || this.#config.maxDepth < 1 ||
      this.#config.maxDepth > 8) {
      throw new Error('maxDepth must be between 1 and 8');
    }
    if (!Number.isInteger(this.#config.minSamplesSplit) ||
      this.#config.minSamplesSplit < 2) {
      throw new Error('minSamplesSplit must be at least 2');
    }
    if (
      !Number.isInteger(this.#config.maxFeatures) ||
      this.#config.maxFeatures < 1 ||
      this.#config.maxFeatures > 2
    ) {
      throw new Error('maxFeatures must be integer 1 or 2');
    }
    if (!Number.isInteger(this.#config.sampleCount) || this.#config.sampleCount < 6) {
      throw new Error('sampleCount must be an integer of at least 6');
    }
  }

  private generateCloud(rng: Rng): void {
    const centers = [
      [-1.3, -1.1],
      [1.25, -0.6],
      [0.1, 1.4],
    ] as const;
    for (let i = 0; i < this.#labels.length; i++) {
      const label = i % 3;
      this.#labels[i] = label;
      this.#features[i * 2] = centers[label][0] + rng.gaussian() * 0.52;
      this.#features[i * 2 + 1] = centers[label][1] + rng.gaussian() * 0.52;
    }
  }

  private rebuild(depth: number): void {
    this.#trees = this.#bootstrapIndices.map((indices) => {
      const samples = new Int32Array(this.#config.mode === 'cart' ? this.#labels.length : indices.length);
      for (let i = 0; i < samples.length; i++) {
        samples[i] = this.#config.mode === 'cart' ? i : indices[i];
      }
      return this.buildNode(samples, depth, 0, new Rng(this.#config.seed ^ (depth + 1)));
    });
  }

  private buildNode(samples: Int32Array, remainingDepth: number, depth: number, rng: Rng): TreeNode {
    const counts = this.classCounts(samples);
    const prediction = argmax(counts);
    const impurity = this.impurity(counts, samples.length);
    if (remainingDepth <= 0 || samples.length < this.#minSamplesSplit || impurity === 0) {
      return this.node(true, -1, 0, prediction, impurity, 0, samples.length);
    }

    const features: number[] = [];
    while (features.length < Math.min(this.#config.maxFeatures, 2)) {
      const feature = rng.int(2);
      if (!features.includes(feature)) features.push(feature);
    }
    let best: {
      feature: number;
      threshold: number;
      left: Int32Array;
      right: Int32Array;
      weightedImpurity: number;
    } | null = null;
    for (const feature of features) {
      const sorted = Array.from(samples).sort(
        (a, b) => this.#features[a * 2 + feature] - this.#features[b * 2 + feature],
      );
      for (let i = 0; i < sorted.length - 1; i++) {
        if (this.#labels[sorted[i]] === this.#labels[sorted[i + 1]]) continue;
        const threshold =
          (this.#features[sorted[i] * 2 + feature] +
            this.#features[sorted[i + 1] * 2 + feature]) /
          2;
        const left = samples.filter((index) => this.#features[index * 2 + feature] <= threshold);
        const right = samples.filter((index) => this.#features[index * 2 + feature] > threshold);
        if (left.length === 0 || right.length === 0) continue;
        const weighted =
          (left.length * this.impurity(this.classCounts(left), left.length) +
            right.length * this.impurity(this.classCounts(right), right.length)) /
          samples.length;
        if (!best || weighted < best.weightedImpurity) {
          best = { feature, threshold, left, right, weightedImpurity: weighted };
        }
      }
    }
    if (!best || impurity <= best.weightedImpurity) {
      return this.node(true, -1, 0, prediction, impurity, 0, samples.length);
    }
    return {
      leaf: false,
      feature: best.feature,
      threshold: best.threshold,
      prediction,
      impurity,
      impurityDecrease: impurity - best.weightedImpurity,
      sampleCount: samples.length,
      left: this.buildNode(best.left, remainingDepth - 1, depth + 1, rng),
      right: this.buildNode(best.right, remainingDepth - 1, depth + 1, rng),
    };
  }

  private node(
    leaf: boolean,
    feature: number,
    threshold: number,
    prediction: number,
    impurity: number,
    impurityDecrease: number,
    sampleCount: number,
  ): TreeNode {
    return { leaf, feature, threshold, prediction, impurity, impurityDecrease, sampleCount };
  }

  private classCounts(samples: Int32Array): Float32Array {
    const counts = new Float32Array(3);
    for (const index of samples) counts[this.#labels[index]]++;
    return counts;
  }

  private impurity(counts: Float32Array, total: number): number {
    if (total === 0) return 0;
    if (this.#config.criterion === 'gini') {
      let value = 1;
      for (const count of counts) value -= (count / total) ** 2;
      return value;
    }
    let entropy = 0;
    for (const count of counts) {
      if (count > 0) {
        const probability = count / total;
        entropy -= probability * Math.log2(probability);
      }
    }
    return entropy;
  }

  private predict(node: TreeNode, features: Float32Array, sample: number): number {
    let current = node;
    while (!current.leaf) {
      current =
        features[sample * 2 + current.feature] <= current.threshold
          ? (current.left as TreeNode)
          : (current.right as TreeNode);
    }
    return current.prediction;
  }

  private collectTreeStats(
    node: TreeNode,
    treeIndex: number,
    depth: number,
    min: number[],
    max: number[],
    importance: Float32Array,
    partitions: TreePartition[],
    onLeaf: (leaf: TreeNode, depth: number) => void,
  ): void {
    if (node.leaf) {
      onLeaf(node, depth);
      return;
    }
    importance[node.feature] += node.impurityDecrease * node.sampleCount;
    partitions.push({
      treeIndex,
      feature: node.feature as 0 | 1,
      threshold: node.threshold,
      impurityDecrease: node.impurityDecrease,
      depth,
      min: [min[0], min[1]],
      max: [max[0], max[1]],
    });
    const leftMax = [...max];
    leftMax[node.feature] = node.threshold;
    const rightMin = [...min];
    rightMin[node.feature] = node.threshold;
    this.collectTreeStats(
      node.left as TreeNode,
      treeIndex,
      depth + 1,
      min,
      leftMax,
      importance,
      partitions,
      onLeaf,
    );
    this.collectTreeStats(
      node.right as TreeNode,
      treeIndex,
      depth + 1,
      rightMin,
      max,
      importance,
      partitions,
      onLeaf,
    );
  }

  private serializeNode(
    node: TreeNode,
    base: number,
    index: number,
    destination: Float32Array,
  ): void {
    const offset = (base + index) * 7;
    destination[offset] = node.leaf ? 1 : 0;
    destination[offset + 1] = node.feature;
    destination[offset + 2] = node.threshold;
    destination[offset + 3] = node.prediction;
    destination[offset + 4] = node.impurity;
    destination[offset + 5] = node.impurityDecrease;
    destination[offset + 6] = node.sampleCount;
    if (!node.leaf) {
      this.serializeNode(node.left as TreeNode, base, index * 2 + 1, destination);
      this.serializeNode(node.right as TreeNode, base, index * 2 + 2, destination);
    }
  }

  private deserializeNode(
    source: Float32Array,
    base: number,
    index: number,
  ): TreeNode {
    if (index < 0 || index >= this.#nodeCapacity) {
      throw new Error(`Serialized tree node index ${index} out of bounds [0, ${this.#nodeCapacity - 1}]`);
    }
    const offset = (base + index) * 7;
    const leafFlag = source[offset];
    if (leafFlag !== 0 && leafFlag !== 1) {
      throw new Error(`Invalid serialized tree node leaf flag: ${leafFlag}`);
    }
    const leaf = leafFlag === 1;
    const feature = source[offset + 1];
    const threshold = source[offset + 2];
    const prediction = source[offset + 3];
    const impurity = source[offset + 4];
    const impurityDecrease = source[offset + 5];
    const sampleCount = source[offset + 6];

    if (!Number.isInteger(prediction) || prediction < 0 || prediction > 2) {
      throw new Error(`Invalid serialized tree node prediction class: ${prediction}`);
    }
    if (!Number.isFinite(threshold) || !Number.isFinite(impurity) || !Number.isFinite(impurityDecrease)) {
      throw new Error('Serialized tree node contains non-finite scalar values');
    }
    if (!Number.isInteger(sampleCount) || sampleCount < 0) {
      throw new Error(`Invalid serialized tree node sampleCount: ${sampleCount}`);
    }

    const node: TreeNode = {
      leaf,
      feature,
      threshold,
      prediction,
      impurity,
      impurityDecrease,
      sampleCount,
    };
    if (leaf) return node;
    if (feature !== 0 && feature !== 1) {
      throw new Error(`Invalid serialized internal node feature index: ${feature}`);
    }
    const leftIdx = index * 2 + 1;
    const rightIdx = index * 2 + 2;
    if (leftIdx >= this.#nodeCapacity || rightIdx >= this.#nodeCapacity) {
      throw new Error(`Serialized internal node at index ${index} has out-of-bounds children`);
    }
    return {
      ...node,
      left: this.deserializeNode(source, base, leftIdx),
      right: this.deserializeNode(source, base, rightIdx),
    };
  }
}

function argmax(values: Float32Array): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}
