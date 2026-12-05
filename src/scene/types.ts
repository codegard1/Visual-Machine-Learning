import type * as THREE from 'three';
import type { VisualizationKind, VisualizationPayload } from '../telemetry/types';

/** Toggleable scene layers / behaviours exposed to the HUD. */
export interface ViewOptions {
  grid: boolean;
  links: boolean;
  pulses: boolean;
  orbit: boolean;
  bloom: boolean;
  manifold: boolean;
  manifoldSpread: number;
}

export const DEFAULT_VIEW_OPTIONS: ViewOptions = {
  grid: true,
  links: true,
  pulses: true,
  orbit: false,
  bloom: false,
  manifold: true,
  manifoldSpread: 1,
};

/** Snapshot of WebGL renderer draw/resource counters for performance and leak diagnostics. */
export interface RendererStats {
  readonly drawCalls: number;
  readonly triangles: number;
  readonly lines: number;
  readonly points: number;
  readonly geometries: number;
  readonly textures: number;
}

/** Lifecycle-only handle for mounting any `VisualizationScene` in `SceneController`. */
export interface VisualizationSceneHandle {
  readonly kind: VisualizationKind;
  readonly root: THREE.Object3D;
  update(dt: number): void;
  clearTransient?(): void;
  setOption?<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void;
  /** Release GPU resources (geometries, materials, textures) and detach `root`; `SceneController` also ensures detachment on unmount. */
  dispose(): void;
}

/**
 * Contract implemented by every 3D visualization primitive (`NetworkView`,
 * `LossSurfaceView`, `PointCloudView`, etc.) so it can be mounted and tested
 * in isolation via the Workbench or composed in `SceneController`.
 */
export interface VisualizationScene<TPayload extends VisualizationPayload = VisualizationPayload>
  extends VisualizationSceneHandle {
  apply(payload: TPayload): void;
}
