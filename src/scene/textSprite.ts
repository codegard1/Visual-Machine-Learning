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

  let texture: THREE.Texture;
  let aspectRatio = Math.max(1, text.length * 0.6);

  if (typeof document === 'undefined') {
    // Headless Node environment (Vitest): provide a valid 1x1 DataTexture so
    // scene graphs construct and dispose cleanly without a DOM canvas.
    const data = new Uint8Array([255, 255, 255, 255]);
    const dt = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
    dt.needsUpdate = true;
    texture = dt;
  } else {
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

    const ct = new THREE.CanvasTexture(canvas);
    ct.colorSpace = THREE.SRGBColorSpace;
    ct.minFilter = THREE.LinearFilter;
    ct.generateMipmaps = false;
    texture = ct;
    aspectRatio = canvas.width / canvas.height;
  }

  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthWrite: false,
    depthTest: false,
  });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(worldHeight * aspectRatio, worldHeight, 1);
  sprite.renderOrder = 10;
  return sprite;
}
