import * as THREE from 'three';
import type { PipelineBounds } from './types';

export type ViewPreset = 'iso' | 'top' | 'front' | 'side' | 'embed';

const DEG = Math.PI / 180;
/** True isometric elevation: atan(1 / sqrt(2)). */
const ISO_ELEVATION = Math.atan(1 / Math.SQRT2);

interface PresetSpec {
  readonly azimuth: number;
  readonly elevation: number;
  readonly target: readonly [number, number, number];
  readonly zoom: number;
}

const PRESETS: Record<ViewPreset, PresetSpec> = {
  iso: { azimuth: 45 * DEG, elevation: ISO_ELEVATION, target: [0, 1, 0], zoom: 1 },
  top: { azimuth: 0, elevation: 89.5 * DEG, target: [0, 1, 0], zoom: 1 },
  front: { azimuth: 0, elevation: 0, target: [0, 1, 0], zoom: 1 },
  side: { azimuth: 90 * DEG, elevation: 0, target: [0, 1, 0], zoom: 1 },
  embed: { azimuth: 38 * DEG, elevation: 26 * DEG, target: [-5.4, 1.75, 0.2], zoom: 1.55 },
};

const DISTANCE = 60;
const MIN_ZOOM = 0.4;
const MAX_ZOOM = 4;
const PAN_LIMIT_XZ = 30;
const PAN_MIN_Y = -15;
const PAN_MAX_Y = 25;

/**
 * Orthographic camera with eased transitions between isometric/orthographic
 * presets, optional slow orbit, drag-to-rotate, screen-space pan, and wheel zoom.
 */
export class CameraRig {
  readonly camera: THREE.OrthographicCamera;
  readonly target = new THREE.Vector3(0, 1, 0);
  orbit = false;

  private azimuth = PRESETS.iso.azimuth;
  private elevation = PRESETS.iso.elevation;
  private goalAzimuth = this.azimuth;
  private goalElevation = this.elevation;
  private readonly goalTarget = new THREE.Vector3(0, 1, 0);
  private readonly panRight = new THREE.Vector3();
  private readonly panUp = new THREE.Vector3();
  private goalZoom = 1;
  private readonly viewSize: number;
  private panMinX = -PAN_LIMIT_XZ;
  private panMaxX = PAN_LIMIT_XZ;
  private panMinZ = -PAN_LIMIT_XZ;
  private panMaxZ = PAN_LIMIT_XZ;

  /** `viewSize` is the vertical extent of the view in world units at zoom 1. */
  constructor(viewSize = 18) {
    this.viewSize = viewSize;
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 200);
    this.setAspect(1);
    this.applyTransform();
  }

  setAspect(aspect: number): void {
    const h = this.viewSize / 2;
    const w = h * (Number.isFinite(aspect) && aspect > 0 ? aspect : 1);
    this.camera.left = -w;
    this.camera.right = w;
    this.camera.top = h;
    this.camera.bottom = -h;
    this.camera.updateProjectionMatrix();
  }

  setPreset(preset: ViewPreset): void {
    const p = PRESETS[preset];
    // Take the shortest way round in azimuth.
    const delta = Math.atan2(Math.sin(p.azimuth - this.goalAzimuth), Math.cos(p.azimuth - this.goalAzimuth));
    this.goalAzimuth += delta;
    this.goalElevation = p.elevation;
    this.goalTarget.set(p.target[0], p.target[1], p.target[2]);
    this.goalZoom = p.zoom;
  }

  /** Updates pan limits dynamically to match an expanded pipeline's world bounds. */
  setPanBounds(bounds: PipelineBounds): void {
    this.panMinX = Math.min(-PAN_LIMIT_XZ, bounds.minX - 10);
    this.panMaxX = Math.max(PAN_LIMIT_XZ, bounds.maxX + 10);
    this.panMinZ = Math.min(-PAN_LIMIT_XZ, bounds.minZ - 10);
    this.panMaxZ = Math.max(PAN_LIMIT_XZ, bounds.maxZ + 10);
  }

  /** Smoothly centers the camera target on a specific X coordinate along the linear rail. */
  focusX(x: number, zoom?: number, y = 1.2, z = 0): void {
    this.goalTarget.set(THREE.MathUtils.clamp(x, this.panMinX, this.panMaxX), y, z);
    if (zoom !== undefined) {
      this.goalZoom = THREE.MathUtils.clamp(zoom, MIN_ZOOM, MAX_ZOOM);
    }
  }

  /**
   * Smoothly centers on an X span of the rail and zooms out just far enough to
   * keep it in view (never zooming in past `maxZoom`). `visibleFraction` is the
   * share of the viewport width not covered by HUD columns.
   */
  frameSpanX(
    minX: number,
    maxX: number,
    maxZoom = 1,
    visibleFraction = 0.6,
    targetY?: number,
    targetZ?: number,
  ): void {
    if (!Number.isFinite(minX) || !Number.isFinite(maxX)) return;
    const span = Math.max(1, maxX - minX);
    const worldWidth = (this.camera.right - this.camera.left) * visibleFraction;
    // Rail length foreshortens with azimuth; depth and height add a fixed margin.
    const projected = span * Math.max(0.35, Math.abs(Math.cos(this.goalAzimuth))) + 6;
    this.focusX((minX + maxX) / 2, Math.min(maxZoom, worldWidth / projected), targetY, targetZ);
  }

  rotate(dAzimuth: number, dElevation: number): void {
    this.goalAzimuth += dAzimuth;
    this.goalElevation = THREE.MathUtils.clamp(this.goalElevation + dElevation, -10 * DEG, 89.5 * DEG);
  }

  /** Pans the camera target in screen space given pointer deltas and viewport size in pixels. */
  pan(dxPx: number, dyPx: number, viewportWidth: number, viewportHeight: number): void {
    if (
      !Number.isFinite(dxPx) ||
      !Number.isFinite(dyPx) ||
      !Number.isFinite(viewportWidth) ||
      !Number.isFinite(viewportHeight) ||
      viewportWidth <= 0 ||
      viewportHeight <= 0
    ) {
      return;
    }
    this.camera.updateMatrixWorld();
    const zoom = Math.max(MIN_ZOOM, this.camera.zoom);
    const worldWidth = (this.camera.right - this.camera.left) / zoom;
    const worldHeight = (this.camera.top - this.camera.bottom) / zoom;

    this.panRight.setFromMatrixColumn(this.camera.matrixWorld, 0).normalize();
    this.panUp.setFromMatrixColumn(this.camera.matrixWorld, 1).normalize();

    const moveRight = -(dxPx / viewportWidth) * worldWidth;
    const moveUp = (dyPx / viewportHeight) * worldHeight;

    this.goalTarget.addScaledVector(this.panRight, moveRight);
    this.goalTarget.addScaledVector(this.panUp, moveUp);
    this.goalTarget.x = THREE.MathUtils.clamp(this.goalTarget.x, this.panMinX, this.panMaxX);
    this.goalTarget.y = THREE.MathUtils.clamp(this.goalTarget.y, PAN_MIN_Y, PAN_MAX_Y);
    this.goalTarget.z = THREE.MathUtils.clamp(this.goalTarget.z, this.panMinZ, this.panMaxZ);
  }

  zoomBy(factor: number): void {
    this.camera.zoom = THREE.MathUtils.clamp(this.camera.zoom * factor, MIN_ZOOM, MAX_ZOOM);
    this.goalZoom = this.camera.zoom;
    this.camera.updateProjectionMatrix();
  }

  update(dt: number): void {
    if (this.orbit) this.goalAzimuth += dt * 0.25;
    const k = 1 - Math.exp(-dt * 6);
    this.azimuth += (this.goalAzimuth - this.azimuth) * k;
    this.elevation += (this.goalElevation - this.elevation) * k;
    this.target.lerp(this.goalTarget, k);
    if (Math.abs(this.goalZoom - this.camera.zoom) > 1e-4) {
      this.camera.zoom += (this.goalZoom - this.camera.zoom) * k;
      this.camera.updateProjectionMatrix();
    }
    this.applyTransform();
  }

  private applyTransform(): void {
    const ce = Math.cos(this.elevation);
    this.camera.position.set(
      this.target.x + DISTANCE * ce * Math.sin(this.azimuth),
      this.target.y + DISTANCE * Math.sin(this.elevation),
      this.target.z + DISTANCE * ce * Math.cos(this.azimuth),
    );
    this.camera.lookAt(this.target);
  }
}
