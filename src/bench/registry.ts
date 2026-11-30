import {
  createAttentionFixture,
  createGridWorldFixture,
  createLossSurfaceFixture,
  createMatrixHeatmapFixture,
  createNetworkFixture,
  createPointCloudFixture,
  type FixtureSequence,
  type LossSurfacePreset,
  type MatrixHeatmapPreset,
  type NetworkFixturePreset,
  type PointCloudPreset,
} from '../fixtures';
import { Sparkline } from '../hud/sparkline';
import { AttentionArcView } from '../scene/attentionArcView';
import { GridWorldView } from '../scene/gridWorldView';
import { LossSurfaceView } from '../scene/lossSurfaceView';
import { MatrixHeatmapView } from '../scene/matrixHeatmapView';
import { NetworkView } from '../scene/networkView';
import { PointCloudView } from '../scene/pointCloudView';
import type { SceneController } from '../scene/sceneController';
import type {
  AttentionArcPayload,
  GridWorldPayload,
  LossSurfacePayload,
  MatrixHeatmapPayload,
  NetworkPayload,
  PointCloudPayload,
} from '../telemetry/types';

export interface BenchFixtureOption {
  readonly id: string;
  readonly label: string;
}

export interface BenchMountContext {
  readonly scene: SceneController;
  readonly stageOverlay: HTMLElement;
  readonly initialFixtureId?: string;
}

export interface BenchInstance {
  readonly stepCount: number;
  readonly fixtures: readonly BenchFixtureOption[];
  readonly activeFixtureId: string;
  setFixture(fixtureId: string): void;
  applyStep(step: number): void;
  dispose(): void;
}

export interface BenchEntry {
  readonly id: string;
  readonly label: string;
  mount(ctx: BenchMountContext): BenchInstance;
}

const NETWORK_PRESETS: readonly { readonly id: NetworkFixturePreset; readonly label: string }[] = [
  { id: 'tiny', label: 'Tiny (6 -> 8 -> 8)' },
  { id: 'default', label: 'Default (18 -> 24 -> 28)' },
  { id: 'wide', label: 'Wide (24 -> 48 -> 28)' },
  { id: 'deep', label: 'Deep (5 layers)' },
];

function createCadStageBench(): BenchEntry {
  return {
    id: 'cad-stage',
    label: 'CAD Stage (Grid & Rig)',
    mount(ctx) {
      ctx.scene.mountScene(null);
      return {
        stepCount: 1,
        fixtures: [{ id: 'default', label: 'Default CAD Grid (20x40x8)' }],
        activeFixtureId: 'default',
        setFixture() {
          // Single static stage fixture.
        },
        applyStep() {
          // Static geometry.
        },
        dispose() {
          ctx.scene.mountScene(null);
        },
      };
    },
  };
}

function createNetworkViewBench(): BenchEntry {
  return {
    id: 'network-view',
    label: 'NetworkView (3D MLP Panels)',
    mount(ctx) {
      let currentPreset: NetworkFixturePreset = NETWORK_PRESETS.some(
        (p) => p.id === ctx.initialFixtureId,
      )
        ? (ctx.initialFixtureId as NetworkFixturePreset)
        : 'tiny';
      let seq: FixtureSequence<NetworkPayload> = createNetworkFixture(currentPreset);
      let view: NetworkView | null = null;

      const rebuild = (preset: NetworkFixturePreset): void => {
        currentPreset = preset;
        seq = createNetworkFixture(preset);
        const first = seq.getStep(0);
        view = new NetworkView(first.topology);
        ctx.scene.mountScene(view);
        view.apply(first);
        view.update(0.5);
      };

      rebuild(currentPreset);

      return {
        get stepCount() {
          return seq.stepCount;
        },
        fixtures: NETWORK_PRESETS,
        get activeFixtureId() {
          return currentPreset;
        },
        setFixture(fixtureId) {
          const next = NETWORK_PRESETS.find((p) => p.id === fixtureId)?.id ?? 'tiny';
          rebuild(next);
        },
        applyStep(step) {
          if (!view) return;
          view.apply(seq.getStep(step));
          view.update(0.5);
        },
        dispose() {
          ctx.scene.mountScene(null);
          view = null;
        },
      };
    },
  };
}

function buildSparklineSeries(fixtureId: string): number[] {
  const len = 30;
  const values: number[] = [];
  for (let i = 0; i < len; i++) {
    const t = i / (len - 1);
    if (fixtureId === 'noisy-oscillation') {
      values.push(3.2 * Math.exp(-2.2 * t) + 0.35 + 0.25 * Math.sin(i * 1.4));
    } else {
      values.push(3.4 * Math.exp(-3.0 * t) + 0.28 + 0.04 * Math.cos(i * 0.9));
    }
  }
  return values;
}

function createSparklineBench(): BenchEntry {
  const fixtures: readonly BenchFixtureOption[] = [
    { id: 'smooth-decay', label: 'Smooth Exponential Decay' },
    { id: 'noisy-oscillation', label: 'Noisy Minibatch Oscillation' },
  ];

  return {
    id: 'hud-sparkline',
    label: 'HUD Sparkline (2D Canvas)',
    mount(ctx) {
      ctx.scene.mountScene(null);
      let activeId = fixtures.some((f) => f.id === ctx.initialFixtureId)
        ? (ctx.initialFixtureId as string)
        : fixtures[0].id;
      let series = buildSparklineSeries(activeId);

      const panel = document.createElement('section');
      panel.className = 'panel bench-widget-card';
      const title = document.createElement('h2');
      title.textContent = 'ISOLATED // SPARKLINE';
      const canvas = document.createElement('canvas');
      canvas.className = 'sparkline bench-sparkline';
      const meta = document.createElement('div');
      meta.className = 'bench-widget-meta';
      panel.append(title, canvas, meta);
      ctx.stageOverlay.replaceChildren(panel);

      const sparkline = new Sparkline(canvas);

      const renderStep = (step: number): void => {
        const count = Math.max(2, Math.min(series.length, Math.trunc(step) + 2));
        const slice = series.slice(0, count);
        sparkline.draw(slice);
        meta.textContent = `SAMPLES: ${count}/${series.length}  LAST: ${slice[slice.length - 1].toFixed(3)}`;
      };

      renderStep(0);

      return {
        stepCount: series.length - 1,
        fixtures,
        get activeFixtureId() {
          return activeId;
        },
        setFixture(fixtureId) {
          activeId = fixtures.some((f) => f.id === fixtureId) ? fixtureId : fixtures[0].id;
          series = buildSparklineSeries(activeId);
          renderStep(0);
        },
        applyStep(step) {
          renderStep(step);
        },
        dispose() {
          ctx.stageOverlay.replaceChildren();
        },
      };
    },
  };
}

const LOSS_SURFACE_PRESETS: readonly { readonly id: LossSurfacePreset; readonly label: string }[] = [
  { id: 'quadratic', label: 'Anisotropic Quadratic Bowl' },
  { id: 'saddle', label: 'Hyperbolic Saddle' },
  { id: 'rosenbrock', label: 'Rosenbrock Valley' },
];

function createLossSurfaceBench(): BenchEntry {
  return {
    id: 'loss-surface',
    label: 'LossSurfaceView (Wave 1 Optimizers)',
    mount(ctx) {
      let currentPreset: LossSurfacePreset = LOSS_SURFACE_PRESETS.some(
        (p) => p.id === ctx.initialFixtureId,
      )
        ? (ctx.initialFixtureId as LossSurfacePreset)
        : 'quadratic';
      let seq: FixtureSequence<LossSurfacePayload> = createLossSurfaceFixture(currentPreset);
      const view = new LossSurfaceView();
      ctx.scene.mountScene(view);
      view.apply(seq.getStep(0));

      return {
        get stepCount() {
          return seq.stepCount;
        },
        fixtures: LOSS_SURFACE_PRESETS,
        get activeFixtureId() {
          return currentPreset;
        },
        setFixture(fixtureId) {
          currentPreset =
            LOSS_SURFACE_PRESETS.find((p) => p.id === fixtureId)?.id ?? 'quadratic';
          seq = createLossSurfaceFixture(currentPreset);
          view.apply(seq.getStep(0));
        },
        applyStep(step) {
          view.apply(seq.getStep(step));
        },
        dispose() {
          ctx.scene.mountScene(null);
        },
      };
    },
  };
}

const POINT_CLOUD_PRESETS: readonly { readonly id: PointCloudPreset; readonly label: string }[] = [
  { id: 'blobs', label: '3-Class Blobs + Plane' },
  { id: 'moons', label: '2-Class Moons' },
  { id: 'pca-3d', label: '3D Cloud + PCA Basis' },
  { id: 'gmm-clusters', label: 'GMM + Covariance Ellipsoids' },
];

function createPointCloudBench(): BenchEntry {
  return {
    id: 'point-cloud',
    label: 'PointCloudView (Wave 1 Geometry)',
    mount(ctx) {
      let currentPreset: PointCloudPreset = POINT_CLOUD_PRESETS.some(
        (p) => p.id === ctx.initialFixtureId,
      )
        ? (ctx.initialFixtureId as PointCloudPreset)
        : 'gmm-clusters';
      let seq: FixtureSequence<PointCloudPayload> = createPointCloudFixture(currentPreset);
      const view = new PointCloudView();
      ctx.scene.mountScene(view);
      view.apply(seq.getStep(0));

      return {
        get stepCount() {
          return seq.stepCount;
        },
        fixtures: POINT_CLOUD_PRESETS,
        get activeFixtureId() {
          return currentPreset;
        },
        setFixture(fixtureId) {
          currentPreset =
            POINT_CLOUD_PRESETS.find((p) => p.id === fixtureId)?.id ?? 'gmm-clusters';
          seq = createPointCloudFixture(currentPreset);
          view.apply(seq.getStep(0));
        },
        applyStep(step) {
          view.apply(seq.getStep(step));
        },
        dispose() {
          ctx.scene.mountScene(null);
        },
      };
    },
  };
}

const HEATMAP_PRESETS: readonly { readonly id: MatrixHeatmapPreset; readonly label: string }[] = [
  { id: 'attention', label: 'Attention Map (8x8)' },
  { id: 'confusion', label: 'Confusion Matrix (4x4)' },
  { id: 'conv-kernel', label: 'Conv2D Filter Bank (3x3)' },
];

function createAttentionArcBench(): BenchEntry {
  return {
    id: 'attention-arc',
    label: 'AttentionArcView (Self-Attention)',
    mount(ctx) {
      const seq: FixtureSequence<AttentionArcPayload> = createAttentionFixture();
      const view = new AttentionArcView();
      ctx.scene.mountScene(view);
      view.apply(seq.getStep(0));

      return {
        stepCount: seq.stepCount,
        fixtures: [{ id: 'default', label: seq.label }],
        activeFixtureId: 'default',
        setFixture() {
          // Single preset sequence.
        },
        applyStep(step) {
          view.apply(seq.getStep(step));
        },
        dispose() {
          ctx.scene.mountScene(null);
        },
      };
    },
  };
}

function createMatrixHeatmapBench(): BenchEntry {
  return {
    id: 'matrix-heatmap',
    label: 'MatrixHeatmapView (3D Tiles)',
    mount(ctx) {
      let currentPreset: MatrixHeatmapPreset = HEATMAP_PRESETS.some(
        (p) => p.id === ctx.initialFixtureId,
      )
        ? (ctx.initialFixtureId as MatrixHeatmapPreset)
        : 'confusion';
      let seq: FixtureSequence<MatrixHeatmapPayload> = createMatrixHeatmapFixture(currentPreset);
      const view = new MatrixHeatmapView();
      ctx.scene.mountScene(view);
      view.apply(seq.getStep(0));
      view.update(1);

      return {
        get stepCount() {
          return seq.stepCount;
        },
        fixtures: HEATMAP_PRESETS,
        get activeFixtureId() {
          return currentPreset;
        },
        setFixture(fixtureId) {
          currentPreset = HEATMAP_PRESETS.find((p) => p.id === fixtureId)?.id ?? 'confusion';
          seq = createMatrixHeatmapFixture(currentPreset);
          view.apply(seq.getStep(0));
          view.update(1);
        },
        applyStep(step) {
          view.apply(seq.getStep(step));
          view.update(1);
        },
        dispose() {
          ctx.scene.mountScene(null);
        },
      };
    },
  };
}

function createGridWorldBench(): BenchEntry {
  return {
    id: 'gridworld',
    label: 'GridWorldView (RL Maze)',
    mount(ctx) {
      const seq: FixtureSequence<GridWorldPayload> = createGridWorldFixture();
      const view = new GridWorldView();
      ctx.scene.mountScene(view);
      view.apply(seq.getStep(0));

      return {
        stepCount: seq.stepCount,
        fixtures: [{ id: 'default', label: seq.label }],
        activeFixtureId: 'default',
        setFixture() {
          // Single maze fixture.
        },
        applyStep(step) {
          view.apply(seq.getStep(step));
        },
        dispose() {
          ctx.scene.mountScene(null);
        },
      };
    },
  };
}

export const BENCH_REGISTRY: readonly BenchEntry[] = [
  createCadStageBench(),
  createNetworkViewBench(),
  createLossSurfaceBench(),
  createPointCloudBench(),
  createAttentionArcBench(),
  createMatrixHeatmapBench(),
  createGridWorldBench(),
  createSparklineBench(),
];

export function getBenchEntry(id: string): BenchEntry {
  return BENCH_REGISTRY.find((entry) => entry.id === id) ?? BENCH_REGISTRY[0];
}
