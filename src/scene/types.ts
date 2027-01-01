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

/** Spatial footprint of a single fixture slot along the linear CAD pipeline rail. */
export interface FixtureFootprint {
  readonly widthX: number;
  readonly depthZ: number;
  readonly heightY: number;
  /** Optional expansion multiplier (e.g. 1.0–3.0) used for wider-berth reflow. */
  readonly expansion?: number;
}

/** World-space bounding box of the active pipeline used by `DynamicCadGrid` and `CameraRig`. */
export interface PipelineBounds {
  readonly minX: number;
  readonly maxX: number;
  readonly minZ: number;
  readonly maxZ: number;
  readonly maxY: number;
}

/** Soft GPU budget guardrails for composite multi-fixture pipeline scenes. */
export const GPU_BUDGET_LIMITS = {
  MAX_DRAW_CALLS: 120,
  MAX_GEOMETRIES: 220,
  MAX_TEXTURES: 128,
} as const;

/** Lifecycle-only handle for mounting any `VisualizationScene` in `SceneController`. */
export interface VisualizationSceneHandle {
  readonly kind: VisualizationKind;
  readonly root: THREE.Object3D;
  update(dt: number): void;
  clearTransient?(): void;
  setOption?<K extends keyof ViewOptions>(key: K, value: ViewOptions[K]): void;
  /** Optional dynamic world bounds reported to `SceneController` for `DynamicCadGrid` & `CameraRig`. */
  getBounds?(): PipelineBounds;
  /** Optional footprint reported when mounted as a slot inside `CompositePipelineScene`. */
  getFootprint?(): FixtureFootprint;
  /** Optional expansion toggle/multiplier for fixtures that request wider berth along the rail. */
  setExpanded?(expanded: boolean | number): void;
  /** Optional ray-picking hook for interactive 3D manipulation handles (returns handle ID or null). */
  pickHandle?(ray: THREE.Ray): string | null;
  /** Optional hover feedback hook when the pointer moves over/off a 3D handle. */
  setHoveredHandle?(handleId: string | null): void;
  /** Optional drag update hook receiving world-space pointer rays while a handle is captured. */
  dragHandle?(handleId: string, ray: THREE.Ray): void;
  /** Optional release hook invoked when an active handle drag completes or cancels. */
  endDragHandle?(handleId: string): void;
  /** Optional ray-picking hook for inspectable 3D scene items (nodes/edges) that do not capture camera drag. */
  pickInspectable?(ray: THREE.Ray): string | null;
  /** Optional hover feedback hook when the pointer moves over/off an inspectable 3D item. */
  onInspectableHover?(id: string | null, clientX: number, clientY: number): void;
  /** Optional click hook when an inspectable 3D item (or empty canvas, id=null) is clicked without dragging. */
  onInspectableClick?(id: string | null, clientX: number, clientY: number): void;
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
