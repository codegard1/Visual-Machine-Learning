/**
 * Draws a loss trace on a 2D canvas in plotter style: reference grid, the
 * raw series, and min/max readouts. Handles devicePixelRatio for crisp lines.
 */
export interface SparklineMarker {
  /** Index into the drawn series where the event happened. */
  readonly index: number;
  readonly label: string;
}

export interface SparklineGhost {
  /** Index into the drawn series where the ghost series starts. */
  readonly startIndex: number;
  readonly values: readonly number[];
}

export class Sparkline {
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error('2D canvas context unavailable');
    this.ctx = ctx;
  }

  draw(
    values: readonly number[],
    strokeColor?: string,
    markers?: readonly SparklineMarker[],
    ghost?: SparklineGhost,
  ): void {
    const { canvas, ctx } = this;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    const css = getComputedStyle(canvas);
    const line = strokeColor ?? (css.getPropertyValue('--phosphor').trim() || '#39ff9c');
    const grid = css.getPropertyValue('--grid').trim() || '#145c3d';
    const text = css.getPropertyValue('--amber').trim() || '#ffb02e';

    ctx.clearRect(0, 0, w, h);
    ctx.lineWidth = 1;
    ctx.strokeStyle = grid;
    ctx.beginPath();
    for (let i = 1; i < 4; i++) {
      const y = Math.round((h * i) / 4) + 0.5;
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
    }
    for (let i = 1; i < 8; i++) {
      const x = Math.round((w * i) / 8) + 0.5;
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
    }
    ctx.stroke();

    if (values.length < 2) return;
    let min = Infinity;
    let max = -Infinity;
    for (const v of values) {
      if (v < min) min = v;
      if (v > max) max = v;
    }
    const ghostValues = ghost && ghost.values.length > 1 ? ghost.values : null;
    if (ghostValues) {
      for (const v of ghostValues) {
        if (v < min) min = v;
        if (v > max) max = v;
      }
    }
    const span = Math.max(max - min, 1e-6);
    const pad = 4 * dpr;
    if (ghost && ghostValues) {
      // Dashed amber trace: the ghost run that kept the pre-swap component.
      ctx.strokeStyle = text;
      ctx.lineWidth = dpr;
      ctx.setLineDash([2 * dpr, 2 * dpr]);
      ctx.beginPath();
      let started = false;
      ghostValues.forEach((v, i) => {
        const index = ghost.startIndex + i;
        if (index < 0 || index > values.length - 1) return;
        const x = (index / (values.length - 1)) * w;
        const y = pad + (1 - (v - min) / span) * (h - pad * 2);
        if (started) ctx.lineTo(x, y);
        else ctx.moveTo(x, y);
        started = true;
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }
    ctx.strokeStyle = line;
    ctx.lineWidth = 1.25 * dpr;
    ctx.beginPath();
    values.forEach((v, i) => {
      const x = (i / (values.length - 1)) * w;
      const y = pad + (1 - (v - min) / span) * (h - pad * 2);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    if (markers && markers.length > 0) {
      const markerColor = css.getPropertyValue('--cyan').trim() || '#3ce6ff';
      ctx.strokeStyle = markerColor;
      ctx.fillStyle = markerColor;
      ctx.lineWidth = dpr;
      ctx.font = `${9 * dpr}px monospace`;
      ctx.textBaseline = 'middle';
      ctx.setLineDash([3 * dpr, 3 * dpr]);
      ctx.beginPath();
      for (const marker of markers) {
        if (marker.index < 0 || marker.index > values.length - 1) continue;
        const x = Math.round((marker.index / (values.length - 1)) * w) + 0.5;
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
      }
      ctx.stroke();
      ctx.setLineDash([]);
      // Only the newest visible marker is labelled so tags never pile up.
      const last = [...markers].reverse().find((m) => m.index >= 0 && m.index <= values.length - 1);
      if (last) {
        const x = (last.index / (values.length - 1)) * w;
        const textWidth = ctx.measureText(last.label).width;
        const tx = x + textWidth + 6 * dpr > w ? x - textWidth - 3 * dpr : x + 3 * dpr;
        ctx.fillText(last.label, Math.max(0, tx), h / 2);
      }
    }

    ctx.fillStyle = text;
    ctx.font = `${10 * dpr}px monospace`;
    ctx.textBaseline = 'top';
    ctx.fillText(`MAX ${max.toFixed(3)}`, 4 * dpr, 2 * dpr);
    ctx.textBaseline = 'bottom';
    ctx.fillText(`MIN ${min.toFixed(3)}`, 4 * dpr, h - 2 * dpr);
  }
}
