import * as THREE from 'three';

export type Point = readonly [x: number, y: number, z: number];

/** Numbers per box: place, size and colour. */
const SLOT = 9;

/** A box whose top is full colour and whose sides are darker, so that it reads as solid without lights. */
function shadedBox(): THREE.BoxGeometry {
  const box = new THREE.BoxGeometry(1, 1, 1);
  box.translate(0, 0.5, 0);
  const colors = new Float32Array(box.getAttribute('position').count * 3);
  // Faces come in the order +x, −x, +y, −y, +z, −z, four corners each.
  [0.5, 0.5, 1, 0.3, 0.7, 0.7].forEach((shade, face) => colors.fill(shade, face * 12, face * 12 + 12));
  box.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  return box;
}

/** Many boxes in one draw call. Each is given a goal and glides to it. */
export class Boxes {
  readonly mesh: THREE.InstancedMesh;
  readonly count: number;
  private readonly now: Float32Array;
  private readonly goal: Float32Array;
  private moving = true;

  constructor(name: string, count: number) {
    this.count = count;
    this.now = new Float32Array(count * SLOT);
    this.goal = new Float32Array(count * SLOT);
    this.mesh = new THREE.InstancedMesh(shadedBox(), new THREE.MeshBasicMaterial({ vertexColors: true }), count);
    this.mesh.name = name;
    this.mesh.frustumCulled = false;
    this.mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    this.mesh.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(count * 3), 3);
    this.write();
  }

  /** Where box `i` should stand (middle of its base), how large, and its colour times `light`. */
  aim(i: number, at: Point, size: Point, color: THREE.Color, light = 1): void {
    const o = i * SLOT;
    const { goal } = this;
    goal[o] = at[0];
    goal[o + 1] = at[1];
    goal[o + 2] = at[2];
    goal[o + 3] = size[0];
    goal[o + 4] = size[1];
    goal[o + 5] = size[2];
    goal[o + 6] = color.r * light;
    goal[o + 7] = color.g * light;
    goal[o + 8] = color.b * light;
    this.moving = true;
  }

  /** Puts box `i` at its goal at once, for boxes that should appear rather than fly in. */
  place(i: number): void {
    this.now.set(this.goal.subarray(i * SLOT, (i + 1) * SLOT), i * SLOT);
    this.moving = true;
  }

  hide(i: number): void {
    const o = i * SLOT;
    this.goal.fill(0, o + 3, o + 6);
    this.now.fill(0, o + 3, o + 6);
    this.moving = true;
  }

  /** Where the middle of the top of box `i` is now. */
  top(i: number): Point {
    const o = i * SLOT;
    return [this.now[o], this.now[o + 1] + Math.max(0, this.now[o + 4]), this.now[o + 2]];
  }

  goalTop(i: number): Point {
    const o = i * SLOT;
    return [this.goal[o], this.goal[o + 1] + Math.max(0, this.goal[o + 4]), this.goal[o + 2]];
  }

  /** Moves every box the given share of the way to its goal. */
  glide(share: number): void {
    if (!this.moving) return;
    const { now, goal } = this;
    let furthest = 0;
    for (let i = 0; i < now.length; i++) {
      const gap = goal[i] - now[i];
      now[i] += gap * share;
      furthest = Math.max(furthest, Math.abs(gap));
    }
    if (furthest < 1e-4) {
      now.set(goal);
      this.moving = false;
    }
    this.write();
  }

  private write(): void {
    const matrices = this.mesh.instanceMatrix.array as Float32Array;
    const colors = this.mesh.instanceColor!.array as Float32Array;
    const { now } = this;
    for (let i = 0; i < this.count; i++) {
      const o = i * SLOT;
      const m = i * 16;
      matrices[m] = now[o + 3];
      matrices[m + 5] = now[o + 4];
      matrices[m + 10] = now[o + 5];
      matrices[m + 12] = now[o];
      matrices[m + 13] = now[o + 1];
      matrices[m + 14] = now[o + 2];
      matrices[m + 15] = 1;
      colors[i * 3] = now[o + 6];
      colors[i * 3 + 1] = now[o + 7];
      colors[i * 3 + 2] = now[o + 8];
    }
    this.mesh.instanceMatrix.needsUpdate = true;
    this.mesh.instanceColor!.needsUpdate = true;
  }
}

/** Thin lines, drawn afresh every frame into one buffer. */
export class Strands {
  readonly lines: THREE.LineSegments;
  private readonly positions: Float32Array;
  private readonly colors: Float32Array;
  private used = 0;

  constructor(name: string, capacity: number) {
    this.positions = new Float32Array(capacity * 6);
    this.colors = new Float32Array(capacity * 6);
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(this.positions, 3).setUsage(THREE.DynamicDrawUsage));
    geometry.setAttribute('color', new THREE.BufferAttribute(this.colors, 3).setUsage(THREE.DynamicDrawUsage));
    this.lines = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ vertexColors: true }));
    this.lines.name = name;
    this.lines.frustumCulled = false;
  }

  begin(): void {
    this.used = 0;
  }

  line(from: Point, to: Point, color: THREE.Color, light = 1): void {
    const o = this.used * 6;
    if (o + 6 > this.positions.length) return;
    this.positions.set(from, o);
    this.positions.set(to, o + 3);
    for (const at of [o, o + 3]) {
      this.colors[at] = color.r * light;
      this.colors[at + 1] = color.g * light;
      this.colors[at + 2] = color.b * light;
    }
    this.used++;
  }

  /** A curve from `from` to `to`, pulled towards `via`, drawn as far as `share` of its length. */
  curve(from: Point, via: Point, to: Point, color: THREE.Color, light = 1, share = 1, pieces = 12): void {
    if (share <= 0) return;
    let last = from;
    for (let i = 1; i <= pieces; i++) {
      const at = bend(from, via, to, (share * i) / pieces);
      this.line(last, at, color, light);
      last = at;
    }
  }

  end(): void {
    const { geometry } = this.lines;
    geometry.setDrawRange(0, this.used * 2);
    geometry.getAttribute('position').needsUpdate = true;
    geometry.getAttribute('color').needsUpdate = true;
  }

  get drawn(): number {
    return this.used;
  }
}

/** A point `t` of the way along the curve that `Strands.curve` draws. */
export function bend(from: Point, via: Point, to: Point, t: number): Point {
  const a = (1 - t) * (1 - t);
  const b = 2 * t * (1 - t);
  const c = t * t;
  return [a * from[0] + b * via[0] + c * to[0], a * from[1] + b * via[1] + c * to[1], a * from[2] + b * via[2] + c * to[2]];
}

export function mix(a: Point, b: Point, t: number): Point {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
}

/** How far a movement that lasts from `start` to `end` of a turn has come, easing in and out. */
export function part(phase: number, start: number, end: number): number {
  const t = Math.max(0, Math.min(1, (phase - start) / (end - start)));
  return t * t * (3 - 2 * t);
}
