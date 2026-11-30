import * as THREE from 'three';
import { FONT_STACK } from './palette';

/**
 * Creates a crisp monospace text label as a camera-facing sprite.
 * `worldHeight` is the label's height in world units. The texture is owned by
 * the sprite's material and released by `disposeObject`.
 */
export function createTextSprite(text: string, color: THREE.Color, worldHeight = 0.4): THREE.Sprite {
  const fontPx = 48;
  const pad = 8;
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) throw new Error('2D canvas context unavailable');
  ctx.font = `600 ${fontPx}px ${FONT_STACK}`;
  const width = Math.ceil(ctx.measureText(text).width) + pad * 2;
  canvas.width = Math.max(width, 1);
  canvas.height = fontPx + pad * 2;
  // Resizing the canvas resets context state.
  ctx.font = `600 ${fontPx}px ${FONT_STACK}`;
  ctx.textBaseline = 'middle';
  ctx.fillStyle = `#${color.getHexString()}`;
  ctx.fillText(text, pad, canvas.height / 2);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.minFilter = THREE.LinearFilter;
  texture.generateMipmaps = false;
  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthWrite: false,
    depthTest: false,
  });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set((worldHeight * canvas.width) / canvas.height, worldHeight, 1);
  sprite.renderOrder = 10;
  return sprite;
}
