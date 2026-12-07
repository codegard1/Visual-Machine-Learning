import * as THREE from 'three';
import { disposeObject } from './dispose';
import { PALETTE } from './palette';
import { createTextSprite } from './textSprite';
import type { FixtureFootprint, PipelineBounds, VisualizationSceneHandle } from './types';

export interface BanditGaugePayload {
  readonly multipliers: readonly number[];
  readonly pulls: readonly number[];
  readonly meanRewards: readonly number[];
  readonly activeArm: number;
  readonly totalPulls: number;
}

const ARM_COUNT = 4;
const ARM_GAP = 0.72;
const BAR_WIDTH = 0.42;
const MAX_BAR_HEIGHT = 2.6;

/**
 * Compact 3D CAD bar-gauge fixture for the `LR Policy` slot when `Bandit UCB1` is active.
 * Displays the 4 LR multiplier arms, pull proportions, and highlights the currently chosen arm.
 */
export class BanditGaugeView implements VisualizationSceneHandle {
  readonly kind = 'network' as const;
  readonly root = new THREE.Group();
  private readonly bars: THREE.Mesh[] = [];
  private readonly materials: THREE.MeshBasicMaterial[] = [];
  private readonly targetHeights = new Float32Array(ARM_COUNT).fill(0.25);
  private readonly currentHeights = new Float32Array(ARM_COUNT).fill(0.25);
  private activeArm = 2;
  private expansion = 1;

  constructor(multipliers: readonly number[] = [0.25, 0.6, 1.0, 2.0]) {
    this.root.name = 'bandit-gauge-view';

    const spanZ = (ARM_COUNT - 1) * ARM_GAP;
    const halfZ = spanZ / 2 + 0.55;
    const halfX = 0.9;

    // CAD base plate frame
    const framePts = [
      -halfX, 0.02, -halfZ, halfX, 0.02, -halfZ,
      halfX, 0.02, -halfZ, halfX, 0.02, halfZ,
      halfX, 0.02, halfZ, -halfX, 0.02, halfZ,
      -halfX, 0.02, halfZ, -halfX, 0.02, -halfZ,
    ];
    const frameGeom = new THREE.BufferGeometry();
    frameGeom.setAttribute('position', new THREE.Float32BufferAttribute(framePts, 3));
    this.root.add(new THREE.LineSegments(frameGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })));

    const title = createTextSprite('UCB1 LR POLICY', PALETTE.cyan, 0.28);
    title.position.set(0, MAX_BAR_HEIGHT + 1.05, 0);
    this.root.add(title);

    for (let i = 0; i < ARM_COUNT; i++) {
      const z = (i - (ARM_COUNT - 1) / 2) * ARM_GAP;
      const geom = new THREE.BoxGeometry(BAR_WIDTH, 1, BAR_WIDTH);
      const mat = new THREE.MeshBasicMaterial({
        color: PALETTE.dim,
        transparent: true,
        opacity: 0.85,
      });
      const mesh = new THREE.Mesh(geom, mat);
      mesh.position.set(0, 0.2, z);
      this.root.add(mesh);
      this.bars.push(mesh);
      this.materials.push(mat);

      const mult = multipliers[i] ?? 1;
      const lbl = createTextSprite(`${mult}x`, PALETTE.amber, 0.22);
      lbl.position.set(0, 0.22, z + (z >= 0 ? 0.32 : -0.32));
      this.root.add(lbl);
    }
  }

  apply(payload: BanditGaugePayload): void {
    this.activeArm = payload.activeArm;
    const total = Math.max(1, payload.totalPulls);
    for (let i = 0; i < ARM_COUNT; i++) {
      const pulls = payload.pulls[i] ?? 0;
      const share = pulls / total;
      this.targetHeights[i] = Math.max(0.18, Math.min(MAX_BAR_HEIGHT, 0.2 + share * MAX_BAR_HEIGHT));
    }
  }

  update(dt: number): void {
    const k = 1 - Math.exp(-Math.max(0.001, dt) * 10);
    for (let i = 0; i < ARM_COUNT; i++) {
      const h = (this.currentHeights[i] += (this.targetHeights[i] - this.currentHeights[i]) * k);
      const bar = this.bars[i];
      bar.scale.set(1, h, 1);
      bar.position.y = h / 2 + 0.04;
      const isActive = i === this.activeArm;
      this.materials[i].color.copy(isActive ? PALETTE.cyan : PALETTE.phosphor);
      this.materials[i].opacity = isActive ? 0.95 : 0.45;
    }
  }

  setExpanded(expanded: boolean | number): void {
    this.expansion = typeof expanded === 'number' ? Math.max(1, expanded) : expanded ? 1.5 : 1;
    this.root.scale.setScalar(this.expansion);
  }

  getFootprint(): FixtureFootprint {
    return { widthX: 2.2, depthZ: 3.6, heightY: MAX_BAR_HEIGHT + 1.4, expansion: this.expansion };
  }

  getBounds(): PipelineBounds {
    const fp = this.getFootprint();
    const hw = (fp.widthX * (fp.expansion ?? 1)) / 2;
    const hd = (fp.depthZ * (fp.expansion ?? 1)) / 2;
    return { minX: -hw, maxX: hw, minZ: -hd, maxZ: hd, maxY: fp.heightY };
  }

  clearTransient(): void {
    this.targetHeights.fill(0.25);
    this.activeArm = 2;
  }

  dispose(): void {
    disposeObject(this.root);
    this.root.clear();
  }
}
