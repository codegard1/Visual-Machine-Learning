import * as THREE from 'three';

/**
 * 1980s vector-workstation palette. Kept in one place so the scene can be
 * re-themed (EXTENSION POINT: Antigravity theme tokens). The HUD mirrors these
 * values as CSS custom properties in `style.css`.
 */
export const PALETTE = {
  background: new THREE.Color('#04070a'),
  gridMinor: new THREE.Color('#0c2a1f'),
  gridMajor: new THREE.Color('#145c3d'),
  wall: new THREE.Color('#0a1f2a'),
  phosphor: new THREE.Color('#39ff9c'),
  amber: new THREE.Color('#ffb02e'),
  cyan: new THREE.Color('#3ce6ff'),
  magenta: new THREE.Color('#ff4fd8'),
  frame: new THREE.Color('#2f8f6a'),
  dim: new THREE.Color('#1b3b30'),
  /** Mistakes only: a misclassified point, a photo on the wrong side. Not a series color. */
  alert: new THREE.Color('#ff3d5a'),
} as const;

export const FONT_STACK = '"IBM Plex Mono", "Cascadia Mono", "Consolas", "Courier New", monospace';
