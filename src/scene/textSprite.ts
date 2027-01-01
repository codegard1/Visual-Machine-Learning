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
    texture = createHeadlessTexture();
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

export interface DynamicTextSprite {
  readonly sprite: THREE.Sprite;
  setText(text: string, color: THREE.Color): void;
  setSnippet(snippet: string, ctxStart: number, ctxLen: number): void;
}

export interface DynamicTextSpriteOptions {
  readonly widthPx: number;
  readonly heightPx: number;
  readonly worldHeight: number;
  readonly fontPx?: number;
}

/**
 * Fixed-canvas sprite whose texture is updated in place without allocating new
 * GPU textures across snapshots. Disposed cleanly via `disposeObject`.
 */
export function createDynamicTextSprite(options: DynamicTextSpriteOptions): DynamicTextSprite {
  const { widthPx, heightPx, worldHeight, fontPx = 48 } = options;
  const aspect = Math.max(0.1, widthPx / Math.max(1, heightPx));

  let canvas: HTMLCanvasElement | null = null;
  let ctx: CanvasRenderingContext2D | null = null;
  let texture: THREE.Texture;

  if (typeof document === 'undefined') {
    texture = createHeadlessTexture();
  } else {
    canvas = document.createElement('canvas');
    canvas.width = Math.max(1, widthPx);
    canvas.height = Math.max(1, heightPx);
    ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas context unavailable');
    const ct = new THREE.CanvasTexture(canvas);
    ct.colorSpace = THREE.SRGBColorSpace;
    ct.minFilter = THREE.LinearFilter;
    ct.generateMipmaps = false;
    texture = ct;
  }

  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthWrite: false,
    depthTest: false,
  });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(worldHeight * aspect, worldHeight, 1);
  sprite.renderOrder = 10;

  let lastKey = '';

  return {
    sprite,
    setText(text: string, color: THREE.Color): void {
      const display = visibleGlyph(text);
      const hex = color.getHexString();
      const key = `t:${display}:${hex}`;
      if (key === lastKey) return;
      lastKey = key;
      if (!ctx || !canvas) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.font = `700 ${fontPx}px ${FONT_STACK}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = `#${hex}`;
      // The fourth argument narrows a line that is wider than the canvas, where it used to be cut off at both ends.
      ctx.fillText(display, canvas.width / 2, canvas.height / 2, canvas.width - 12);
      texture.needsUpdate = true;
    },
    setSnippet(snippet: string, ctxStart: number, ctxLen: number): void {
      const key = `s:${snippet}:${ctxStart}:${ctxLen}`;
      if (key === lastKey) return;
      lastKey = key;
      if (!ctx || !canvas) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      const safeStart = Math.max(0, Math.min(snippet.length, ctxStart));
      const safeEnd = Math.max(safeStart, Math.min(snippet.length, safeStart + ctxLen));
      const before = snippet.slice(0, safeStart);
      const active = snippet.slice(safeStart, safeEnd);
      const after = snippet.slice(safeEnd);

      const topFontPx = Math.round(fontPx * 0.56);
      ctx.font = `600 ${topFontPx}px ${FONT_STACK}`;
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      const wBefore = ctx.measureText(before).width;
      const wActive = ctx.measureText(active).width;
      const wAfter = ctx.measureText(after).width;
      let cursorX = (canvas.width - (wBefore + wActive + wAfter)) / 2;
      const topY = canvas.height * 0.30;

      if (before) {
        ctx.fillStyle = '#5aa894';
        ctx.fillText(before, cursorX, topY);
        cursorX += wBefore;
      }
      if (active) {
        ctx.fillStyle = '#39ff9c';
        ctx.fillText(active, cursorX, topY);
        cursorX += wActive;
      }
      if (after) {
        ctx.fillStyle = '#5aa894';
        ctx.fillText(after, cursorX, topY);
      }

      // Bottom bracketed context readout: [ t h e ]
      const tokens = Array.from(active).map((ch) => visibleGlyph(ch));
      const spaced = tokens.join(' ');
      const botFontPx = Math.round(fontPx * 0.82);
      ctx.font = `700 ${botFontPx}px ${FONT_STACK}`;
      const leftBr = '[ ';
      const rightBr = ' ]';
      const wL = ctx.measureText(leftBr).width;
      const wBody = ctx.measureText(spaced).width;
      const wR = ctx.measureText(rightBr).width;
      let bx = (canvas.width - (wL + wBody + wR)) / 2;
      const botY = canvas.height * 0.72;

      ctx.fillStyle = '#3ce6ff';
      ctx.fillText(leftBr, bx, botY);
      bx += wL;
      ctx.fillStyle = '#ffb02e';
      ctx.fillText(spaced, bx, botY);
      bx += wBody;
      ctx.fillStyle = '#3ce6ff';
      ctx.fillText(rightBr, bx, botY);

      texture.needsUpdate = true;
    },
  };
}

export interface FloorLabelStripOptions {
  readonly worldWidth: number;
  readonly worldHeight: number;
  readonly color: THREE.Color;
  /** True: labels advance along local +X (world +X); false: rotates onto +Z -> -Z reading axis. */
  readonly alongX: boolean;
  readonly fontPx?: number;
}

/**
 * Renders an evenly spaced array of monospace labels onto a single flat plane
 * texture lying on the CAD floor (1 texture total).
 */
export function createFloorLabelStrip(
  labels: readonly string[],
  options: FloorLabelStripOptions,
): THREE.Mesh {
  const { worldWidth, worldHeight, color, alongX, fontPx = 28 } = options;
  const count = Math.max(1, labels.length);
  const pxPerUnit = 96;
  const widthPx = Math.max(32, Math.round(worldWidth * pxPerUnit));
  const heightPx = Math.max(24, Math.round(worldHeight * pxPerUnit));

  let texture: THREE.Texture;
  if (typeof document === 'undefined') {
    texture = createHeadlessTexture();
  } else {
    const canvas = document.createElement('canvas');
    canvas.width = widthPx;
    canvas.height = heightPx;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas context unavailable');
    ctx.clearRect(0, 0, widthPx, heightPx);
    ctx.font = `600 ${fontPx}px ${FONT_STACK}`;
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = `#${color.getHexString()}`;
    const cellW = widthPx / count;
    for (let i = 0; i < labels.length; i++) {
      ctx.fillText(visibleGlyph(labels[i]), (i + 0.5) * cellW, heightPx / 2);
    }
    const ct = new THREE.CanvasTexture(canvas);
    ct.colorSpace = THREE.SRGBColorSpace;
    ct.minFilter = THREE.LinearFilter;
    ct.generateMipmaps = false;
    texture = ct;
  }

  const geom = new THREE.PlaneGeometry(worldWidth, worldHeight);
  const mat = new THREE.MeshBasicMaterial({
    map: texture,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(geom, mat);
  if (!alongX) {
    // Maps local +X (canvas left->right) to world -Z (screen left->right in ISO).
    mesh.rotateY(Math.PI / 2);
  }
  mesh.rotateX(-Math.PI / 2);
  mesh.renderOrder = 4;
  return mesh;
}

/**
 * Text for a stage banner. `setText` draws an ordinary space as a visible mark, which the
 * Lab's token views want and a sentence does not; a no-break space is drawn as a space.
 */
export function stageText(text: string): string {
  return text.replace(/ /g, '\u00a0');
}

function visibleGlyph(s: string): string {
  return s.replace(/ /g, '␣').replace(/\n/g, '⏎');
}

function createHeadlessTexture(): THREE.DataTexture {
  // Headless Node environment (Vitest): valid 1x1 DataTexture so scene graphs
  // construct and dispose cleanly without a DOM canvas.
  const data = new Uint8Array([255, 255, 255, 255]);
  const dt = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat);
  dt.needsUpdate = true;
  return dt;
}
