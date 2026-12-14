import * as THREE from 'three';
import { FONT_STACK, PALETTE } from './palette';
import { createTextSprite } from './textSprite';

/** Default berth beside the Char-MLP context stand. */
export const CORPUS_COLUMN_X = -9.55;
export const CORPUS_COLUMN_Z = 3.9;
export const CORPUS_PANEL_W = 2.14;
const PANEL_W = CORPUS_PANEL_W;
const PANEL_H = 3.5;
const PANEL_BOT_Y = 0.38;
const PANEL_TOP_Y = PANEL_BOT_Y + PANEL_H;
const PANEL_CENTER_Y = (PANEL_BOT_Y + PANEL_TOP_Y) / 2;

const CANVAS_W = 512;
const CANVAS_H = 840;
const CHARS_PER_ROW = 18;
const VISIBLE_ROWS = 15;
const CENTER_ROW_OFFSET = Math.floor(VISIBLE_ROWS / 2);

const HEADER_H_PX = 58;
const FOOTER_H_PX = 52;
const BODY_TOP_PX = HEADER_H_PX + 10;
const BODY_H_PX = CANVAS_H - HEADER_H_PX - FOOTER_H_PX - 20;
const ROW_H_PX = BODY_H_PX / VISIBLE_ROWS;
const PAD_X_PX = 24;
const CELL_W_PX = (CANVAS_W - PAD_X_PX * 2) / CHARS_PER_ROW;

export interface CorpusStreamColumnOptions {
  /** Characters in the highlighted reading window. */
  readonly contextSize: number;
  /** Panel center X (default: the Char-MLP berth). */
  readonly x?: number;
  /** Panel Z (default: the Char-MLP berth). */
  readonly z?: number;
  /**
   * Where the highlighted letters project to: one Y per context slot. Omit for
   * architectures with no context stand; the reading window is still framed.
   */
  readonly contextTarget?: { readonly x: number; readonly z: number; readonly slotYs: readonly number[] };
}

/**
 * 3D CAD fixture displaying a continuous scrolling column of the active corpus
 * text, with a moving highlight window tracking the exact context letters being
 * projected into the adjacent `CONTEXT` stand. It is architecture-agnostic: any
 * core that reads a character corpus can show it, either embedded in its own
 * view (Char-MLP) or through `CorpusStationView` in the pipeline's corpus slot.
 *
 * All GPU resources are pre-allocated in the constructor and released cleanly by
 * `disposeObject(root)`.
 */
export class CorpusStreamColumn {
  readonly root = new THREE.Group();

  private readonly contextSize: number;
  private readonly colX: number;
  private readonly colZ: number;
  /** Whether highlighted letters project into a context stand. */
  private readonly hasContextTarget: boolean;
  private readonly contextX: number;
  private readonly contextZ: number;
  private readonly contextSlotYs: Float32Array;

  private readonly ctx: CanvasRenderingContext2D | null;
  private readonly texture: THREE.Texture;

  // Dynamic 3D highlight window + projection rays into CONTEXT slots
  private readonly projLines: THREE.LineSegments;
  private readonly projPosAttr: THREE.BufferAttribute;
  private readonly projColAttr: THREE.BufferAttribute;

  private corpusText = '';
  private corpusLabel = 'CAD-1 MANUAL';
  private targetPos = 0;
  private targetScrollRow = 0;
  private displayScrollRow = 0;
  private initializedScroll = false;
  private dirty = true;
  private linksVisible = true;
  private pulseIntensity = 0.55;

  constructor(options: CorpusStreamColumnOptions) {
    this.root.name = 'corpus-stream-column';
    this.contextSize = Math.max(1, options.contextSize);
    this.colX = options.x ?? CORPUS_COLUMN_X;
    this.colZ = options.z ?? CORPUS_COLUMN_Z;
    const target = options.contextTarget ?? null;
    this.hasContextTarget = target !== null;
    this.contextX = target?.x ?? 0;
    this.contextZ = target?.z ?? 0;
    this.contextSlotYs = Float32Array.from(target?.slotYs ?? []);

    // 1. Pre-allocated high-DPI canvas & CanvasTexture for the scrolling text column
    if (typeof document === 'undefined') {
      this.ctx = null;
      this.texture = new THREE.DataTexture(new Uint8Array([0, 0, 0, 0]), 1, 1);
      this.texture.needsUpdate = true;
    } else {
      const canvas = document.createElement('canvas');
      canvas.width = CANVAS_W;
      canvas.height = CANVAS_H;
      this.ctx = canvas.getContext('2d');
      const ct = new THREE.CanvasTexture(canvas);
      ct.colorSpace = THREE.SRGBColorSpace;
      ct.minFilter = THREE.LinearFilter;
      ct.magFilter = THREE.LinearFilter;
      ct.generateMipmaps = false;
      this.texture = ct;
    }

    const panelGeom = new THREE.PlaneGeometry(PANEL_W, PANEL_H);
    const panelMat = new THREE.MeshBasicMaterial({
      map: this.texture,
      transparent: true,
      side: THREE.DoubleSide,
      depthWrite: false,
    });
    const panelMesh = new THREE.Mesh(panelGeom, panelMat);
    panelMesh.name = 'corpus-stream-panel';
    panelMesh.position.set(this.colX, PANEL_CENTER_Y, this.colZ);
    panelMesh.renderOrder = 3;
    this.root.add(panelMesh);

    // 2. CAD wireframe stand, floor legs, and reading-band ticks
    this.buildStandFrame();

    const title = createTextSprite('CORPUS // STREAM', PALETTE.phosphor, 0.28);
    title.position.set(this.colX, PANEL_TOP_Y + 0.32, this.colZ);
    this.root.add(title);

    // 3. Projection rays (N rays from highlighted letters -> CONTEXT slots)
    //    + 3D highlight reticle edges around active window (up to 8 segments = 16 verts)
    const maxSegs = this.contextSize + 8;
    this.projPosAttr = new THREE.BufferAttribute(new Float32Array(maxSegs * 2 * 3), 3);
    this.projColAttr = new THREE.BufferAttribute(new Float32Array(maxSegs * 2 * 3), 3);
    this.projPosAttr.setUsage(THREE.DynamicDrawUsage);
    this.projColAttr.setUsage(THREE.DynamicDrawUsage);
    const projGeom = new THREE.BufferGeometry();
    projGeom.setAttribute('position', this.projPosAttr);
    projGeom.setAttribute('color', this.projColAttr);
    projGeom.setDrawRange(0, 0);
    this.projLines = new THREE.LineSegments(
      projGeom,
      new THREE.LineBasicMaterial({
        vertexColors: true,
        transparent: true,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      }),
    );
    this.projLines.name = 'corpus-stream-projections';
    this.projLines.frustumCulled = false;
    this.projLines.renderOrder = 5;
    this.root.add(this.projLines);

    this.redrawCanvas();
  }

  setLinksVisible(visible: boolean): void {
    this.linksVisible = visible;
    this.updateProjectionGeometry();
  }

  apply(
    corpusText: string,
    corpusPosition: number,
    corpusLabel?: string,
  ): void {
    const textChanged = corpusText !== this.corpusText;
    this.corpusText = corpusText;
    if (corpusLabel) this.corpusLabel = corpusLabel.toUpperCase();

    const len = Math.max(1, corpusText.length);
    const clampedPos =
      corpusPosition >= 0 ? corpusPosition % len : Math.min(this.contextSize, len - 1);
    this.targetPos = clampedPos;

    const ctxStart = (clampedPos - this.contextSize + len) % len;
    const nextRow = Math.floor(ctxStart / CHARS_PER_ROW);
    const totalRows = Math.max(1, Math.ceil(len / CHARS_PER_ROW));

    if (textChanged || !this.initializedScroll) {
      this.displayScrollRow = nextRow;
      this.targetScrollRow = nextRow;
      this.initializedScroll = true;
    } else {
      // Handle wrap-around at end of corpus cleanly without rewinding the whole column
      if (this.targetScrollRow > totalRows - 4 && nextRow < 4) {
        this.displayScrollRow = nextRow - 0.65;
      } else if (Math.abs(nextRow - this.targetScrollRow) > VISIBLE_ROWS) {
        // A jump (random batch window, checkpoint scrub) lands at once; easing across the
        // corpus would leave the window frame off the panel and redraw the canvas every frame.
        this.displayScrollRow = nextRow;
      }
      this.targetScrollRow = nextRow;
    }

    this.dirty = true;
    this.redrawCanvas();
    this.updateProjectionGeometry();
  }

  update(dt: number, activeSlot = -1, intensity = 0.55): void {
    this.pulseIntensity = intensity;
    const diff = this.targetScrollRow - this.displayScrollRow;
    if (Math.abs(diff) > 0.002) {
      const alpha = 1 - Math.exp(-9 * Math.max(0, dt));
      this.displayScrollRow += diff * alpha;
      if (Math.abs(this.targetScrollRow - this.displayScrollRow) <= 0.002) {
        this.displayScrollRow = this.targetScrollRow;
      }
      this.dirty = true;
    }
    const scrolled = this.dirty;
    if (this.dirty) {
      this.redrawCanvas();
    }
    // Without context rays only the window frame is drawn, and it moves only with the scroll.
    if (this.hasContextTarget || scrolled) this.updateProjectionGeometry(activeSlot);
  }

  clearTransient(): void {
    this.displayScrollRow = this.targetScrollRow;
    this.dirty = true;
    this.redrawCanvas();
    this.updateProjectionGeometry(-1);
  }

  private buildStandFrame(): void {
    const x0 = this.colX - PANEL_W / 2 - 0.05;
    const x1 = this.colX + PANEL_W / 2 + 0.05;
    const y0 = PANEL_BOT_Y - 0.05;
    const y1 = PANEL_TOP_Y + 0.05;
    const z = this.colZ;
    const foot = 0.24;

    const framePts = [
      // Outer bezel
      x0, y0, z, x1, y0, z,
      x1, y0, z, x1, y1, z,
      x1, y1, z, x0, y1, z,
      x0, y1, z, x0, y0, z,
      // Twin floor legs
      x0 + 0.14, y0, z, x0 + 0.14, 0, z,
      x1 - 0.14, y0, z, x1 - 0.14, 0, z,
      // Floor anchor feet
      x0 + 0.14, 0, z - foot, x0 + 0.14, 0, z + foot,
      x1 - 0.14, 0, z - foot, x1 - 0.14, 0, z + foot,
      x0 + 0.14, 0, z, x1 - 0.14, 0, z,
      // Reading-band side reticle ticks (center band)
      x0 - 0.12, PANEL_CENTER_Y, z, x0, PANEL_CENTER_Y, z,
      x1, PANEL_CENTER_Y, z, x1 + 0.12, PANEL_CENTER_Y, z,
    ];
    const frameGeom = new THREE.BufferGeometry();
    frameGeom.setAttribute('position', new THREE.Float32BufferAttribute(framePts, 3));
    this.root.add(
      new THREE.LineSegments(frameGeom, new THREE.LineBasicMaterial({ color: PALETTE.frame })),
    );
  }

  private redrawCanvas(): void {
    this.dirty = false;
    const ctx = this.ctx;
    if (!ctx) return;

    ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);

    // Translucent dark CRT backing
    ctx.fillStyle = paletteRgba(PALETTE.background, 0.9);
    ctx.fillRect(0, 0, CANVAS_W, CANVAS_H);

    // Subtle inner hairline border
    ctx.strokeStyle = paletteRgba(PALETTE.gridMajor, 0.85);
    ctx.lineWidth = 2;
    ctx.strokeRect(4, 4, CANVAS_W - 8, CANVAS_H - 8);

    // Header band
    ctx.fillStyle = paletteRgba(PALETTE.phosphor, 0.08);
    ctx.fillRect(6, 6, CANVAS_W - 12, HEADER_H_PX - 6);
    ctx.strokeStyle = paletteRgba(PALETTE.phosphor, 0.35);
    ctx.beginPath();
    ctx.moveTo(8, HEADER_H_PX);
    ctx.lineTo(CANVAS_W - 8, HEADER_H_PX);
    ctx.stroke();

    ctx.font = `bold 20px ${FONT_STACK}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = paletteHex(PALETTE.cyan);
    ctx.fillText(this.corpusLabel, 18, HEADER_H_PX / 2 + 2);

    const len = this.corpusText.length;
    ctx.textAlign = 'right';
    ctx.fillStyle = paletteHex(PALETTE.frame);
    ctx.fillText(`${len} CH`, CANVAS_W - 18, HEADER_H_PX / 2 + 2);

    // Subtle center reading-band highlight strip
    const bandY = BODY_TOP_PX + CENTER_ROW_OFFSET * ROW_H_PX;
    ctx.fillStyle = paletteRgba(PALETTE.cyan, 0.05);
    ctx.fillRect(8, bandY - 2, CANVAS_W - 16, ROW_H_PX + 4);

    if (len > 0) {
      const totalRows = Math.max(1, Math.ceil(len / CHARS_PER_ROW));
      const baseRow = Math.floor(this.displayScrollRow);
      const fracRow = this.displayScrollRow - baseRow;
      const ctxStart = (this.targetPos - this.contextSize + len) % len;
      const activeIndices = new Set<number>();
      for (let n = 0; n < this.contextSize; n++) {
        activeIndices.add((ctxStart + n) % len);
      }

      ctx.save();
      ctx.beginPath();
      ctx.rect(8, BODY_TOP_PX - 2, CANVAS_W - 16, BODY_H_PX + 4);
      ctx.clip();

      ctx.font = `bold 25px ${FONT_STACK}`;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';

      for (let vis = -1; vis <= VISIBLE_ROWS; vis++) {
        const logicalRow =
          (((baseRow - CENTER_ROW_OFFSET + vis) % totalRows) + totalRows) % totalRows;
        const rowY = BODY_TOP_PX + (vis - fracRow + 0.5) * ROW_H_PX;
        const distFromCenter = Math.abs(vis - fracRow - CENTER_ROW_OFFSET);
        const fade = Math.max(0.22, 1 - distFromCenter / (CENTER_ROW_OFFSET + 2.2));

        // Faint drafting guide rule
        ctx.strokeStyle = paletteRgba(PALETTE.gridMajor, 0.28 * fade);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(PAD_X_PX - 6, rowY + ROW_H_PX * 0.5);
        ctx.lineTo(CANVAS_W - PAD_X_PX + 6, rowY + ROW_H_PX * 0.5);
        ctx.stroke();

        const rowStartChar = logicalRow * CHARS_PER_ROW;
        for (let col = 0; col < CHARS_PER_ROW; col++) {
          const charIdx = rowStartChar + col;
          if (charIdx >= len) break;
          const rawCh = this.corpusText.charAt(charIdx);
          const cellX = PAD_X_PX + (col + 0.5) * CELL_W_PX;
          const isCtx = activeIndices.has(charIdx);
          const isTarget = charIdx === this.targetPos;

          if (isCtx) {
            ctx.fillStyle = paletteRgba(PALETTE.amber, 0.24);
            ctx.fillRect(
              PAD_X_PX + col * CELL_W_PX + 1,
              rowY - ROW_H_PX * 0.44,
              CELL_W_PX - 2,
              ROW_H_PX * 0.88,
            );
            ctx.strokeStyle = paletteHex(PALETTE.amber);
            ctx.lineWidth = 2;
            ctx.strokeRect(
              PAD_X_PX + col * CELL_W_PX + 1,
              rowY - ROW_H_PX * 0.44,
              CELL_W_PX - 2,
              ROW_H_PX * 0.88,
            );
            ctx.fillStyle = paletteHex(PALETTE.amber);
            ctx.fillText(rawCh === ' ' ? '␣' : rawCh, cellX, rowY + 1);
          } else if (isTarget) {
            ctx.fillStyle = paletteRgba(PALETTE.cyan, 0.14);
            ctx.fillRect(
              PAD_X_PX + col * CELL_W_PX + 1,
              rowY - ROW_H_PX * 0.44,
              CELL_W_PX - 2,
              ROW_H_PX * 0.88,
            );
            ctx.strokeStyle = paletteHex(PALETTE.cyan);
            ctx.lineWidth = 1.5;
            ctx.strokeRect(
              PAD_X_PX + col * CELL_W_PX + 1,
              rowY - ROW_H_PX * 0.44,
              CELL_W_PX - 2,
              ROW_H_PX * 0.88,
            );
            ctx.fillStyle = paletteHex(PALETTE.cyan);
            ctx.fillText(rawCh === ' ' ? '␣' : rawCh, cellX, rowY + 1);
          } else {
            ctx.fillStyle = paletteRgba(PALETTE.phosphor, 0.88 * fade);
            ctx.fillText(rawCh, cellX, rowY + 1);
          }
        }
      }
      ctx.restore();
    }

    // Footer status bar
    const footerTop = CANVAS_H - FOOTER_H_PX;
    ctx.strokeStyle = paletteRgba(PALETTE.phosphor, 0.35);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(8, footerTop);
    ctx.lineTo(CANVAS_W - 8, footerTop);
    ctx.stroke();

    ctx.font = `bold 18px ${FONT_STACK}`;
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = paletteHex(PALETTE.amber);
    const posStr = String(this.targetPos).padStart(5, '0');
    const lenStr = String(len).padStart(5, '0');
    ctx.fillText(`WIN ${posStr}/${lenStr}`, 18, footerTop + FOOTER_H_PX / 2);

    ctx.textAlign = 'right';
    ctx.fillStyle = paletteHex(PALETTE.cyan);
    ctx.fillText(`CTX ${this.contextSize}→TGT`, CANVAS_W - 18, footerTop + FOOTER_H_PX / 2);

    this.texture.needsUpdate = true;
  }

  private updateProjectionGeometry(activeSlot = -1): void {
    const len = this.corpusText.length;
    if (len === 0) {
      this.projLines.geometry.setDrawRange(0, 0);
      this.projLines.visible = false;
      return;
    }

    const posArr = this.projPosAttr.array as Float32Array;
    const colArr = this.projColAttr.array as Float32Array;
    let vert = 0;

    const totalRows = Math.max(1, Math.ceil(len / CHARS_PER_ROW));
    const ctxStart = (this.targetPos - this.contextSize + len) % len;
    const zFront = this.colZ + 0.03;

    const charWorldPos = (charIdx: number): { x: number; y: number } => {
      const logicalRow = Math.floor(charIdx / CHARS_PER_ROW);
      const col = charIdx % CHARS_PER_ROW;
      // Shortest signed row offset relative to displayScrollRow
      let dRow = logicalRow - this.displayScrollRow;
      if (dRow > totalRows / 2) dRow -= totalRows;
      else if (dRow < -totalRows / 2) dRow += totalRows;
      const visRow = CENTER_ROW_OFFSET + dRow;
      const px = PAD_X_PX + (col + 0.5) * CELL_W_PX;
      const py = BODY_TOP_PX + (visRow + 0.5) * ROW_H_PX;
      const u = px / CANVAS_W;
      const v = 1 - py / CANVAS_H;
      return {
        x: this.colX - PANEL_W / 2 + u * PANEL_W,
        y: PANEL_BOT_Y + v * PANEL_H,
      };
    };

    // Draw 3D projection rays from each highlighted context character -> its CONTEXT slot
    if (this.linksVisible && this.hasContextTarget) {
      for (let n = 0; n < this.contextSize; n++) {
        const charIdx = (ctxStart + n) % len;
        const src = charWorldPos(charIdx);
        const dstY = this.contextSlotYs[n] ?? PANEL_CENTER_Y;
        const isHot = activeSlot === n;
        const i0 = isHot ? 0.95 : this.pulseIntensity;
        const i1 = isHot ? 0.95 : this.pulseIntensity * 0.72;
        const col = isHot ? PALETTE.cyan : PALETTE.amber;
        vert = writeSeg(
          posArr,
          colArr,
          vert,
          src.x,
          src.y,
          zFront,
          this.contextX - 0.24,
          dstY,
          this.contextZ,
          col,
          i0,
          i1,
        );
      }
    }

    // Subtle 3D amber frame around the active window on the panel surface
    const firstPos = charWorldPos(ctxStart);
    const cellW = (CELL_W_PX / CANVAS_W) * PANEL_W;
    const cellH = (ROW_H_PX / CANVAS_H) * PANEL_H;
    const firstRow = Math.floor(ctxStart / CHARS_PER_ROW);
    const lastIdx = (ctxStart + this.contextSize - 1) % len;
    const lastRow = Math.floor(lastIdx / CHARS_PER_ROW);
    const spanChars =
      firstRow === lastRow
        ? this.contextSize
        : CHARS_PER_ROW - (ctxStart % CHARS_PER_ROW);
    const bx0 = firstPos.x - cellW * 0.52;
    const bx1 = bx0 + cellW * spanChars + cellW * 0.04;
    const by0 = firstPos.y - cellH * 0.48;
    const by1 = firstPos.y + cellH * 0.48;
    const fInt = 0.85;
    vert = writeSeg(posArr, colArr, vert, bx0, by0, zFront, bx1, by0, zFront, PALETTE.amber, fInt);
    vert = writeSeg(posArr, colArr, vert, bx1, by0, zFront, bx1, by1, zFront, PALETTE.amber, fInt);
    vert = writeSeg(posArr, colArr, vert, bx1, by1, zFront, bx0, by1, zFront, PALETTE.amber, fInt);
    vert = writeSeg(posArr, colArr, vert, bx0, by1, zFront, bx0, by0, zFront, PALETTE.amber, fInt);

    this.projLines.geometry.setDrawRange(0, vert);
    this.projPosAttr.needsUpdate = true;
    this.projColAttr.needsUpdate = true;
    this.projLines.visible = vert > 0;
  }
}

function writeSeg(
  pos: Float32Array,
  col: Float32Array,
  vertCursor: number,
  x0: number,
  y0: number,
  z0: number,
  x1: number,
  y1: number,
  z1: number,
  color: THREE.Color,
  i0: number,
  i1 = i0,
): number {
  const o = vertCursor * 3;
  pos[o] = x0;
  pos[o + 1] = y0;
  pos[o + 2] = z0;
  pos[o + 3] = x1;
  pos[o + 4] = y1;
  pos[o + 5] = z1;

  col[o] = color.r * i0;
  col[o + 1] = color.g * i0;
  col[o + 2] = color.b * i0;
  col[o + 3] = color.r * i1;
  col[o + 4] = color.g * i1;
  col[o + 5] = color.b * i1;
  return vertCursor + 2;
}

const tmpSrgb = { r: 0, g: 0, b: 0 };

export function paletteHex(color: THREE.Color): string {
  return `#${color.getHexString()}`;
}

export function paletteRgba(color: THREE.Color, alpha: number): string {
  color.getRGB(tmpSrgb, THREE.SRGBColorSpace);
  const r = Math.round(tmpSrgb.r * 255);
  const g = Math.round(tmpSrgb.g * 255);
  const b = Math.round(tmpSrgb.b * 255);
  return `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(2)})`;
}
