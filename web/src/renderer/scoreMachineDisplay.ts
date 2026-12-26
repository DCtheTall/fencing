/**
 * Dynamic 2D-canvas -> WebGPU texture renderer for the 3D Favero-style scoring machine faceplate.
 * Renders authentic Red (Left) / Green (Right) valid-touch panels, White off-target lamps,
 * crisp 7-segment LED scores & bout clock, and Priority indicator.
 * Only redraws and uploads to GPU when the visible state changes.
 */

export interface ScoreMachineState {
  p1Score: number;
  p2Score: number;
  clockSecs: number;
  p1Valid: boolean;
  p2Valid: boolean;
  p1OffTarget: boolean;
  p2OffTarget: boolean;
  priority?: number; // 0 = none, 1 = P1, 2 = P2
}

// Standard 7-segment bitmasks: a(top), b(tr), c(br), d(bot), e(bl), f(tl), g(mid)
const SEG_MASKS: Record<string, number> = {
  "0": 0b0111111,
  "1": 0b0000110,
  "2": 0b1011011,
  "3": 0b1001111,
  "4": 0b1100110,
  "5": 0b1101101,
  "6": 0b1111101,
  "7": 0b0000111,
  "8": 0b1111111,
  "9": 0b1101111,
  "-": 0b1000000,
  " ": 0b0000000,
};

export class ScoreMachineDisplay {
  public readonly texture: GPUTexture;
  private readonly device: GPUDevice;
  private readonly canvas: HTMLCanvasElement;
  private readonly ctx: CanvasRenderingContext2D;
  private lastKey = "";

  constructor(device: GPUDevice) {
    this.device = device;
    this.canvas = document.createElement("canvas");
    this.canvas.width = 512;
    this.canvas.height = 160;
    this.ctx = this.canvas.getContext("2d")!;

    this.texture = device.createTexture({
      size: [this.canvas.width, this.canvas.height, 1],
      format: "rgba8unorm",
      usage:
        GPUTextureUsage.TEXTURE_BINDING |
        GPUTextureUsage.COPY_DST |
        GPUTextureUsage.RENDER_ATTACHMENT,
    });

    this.update({
      p1Score: 0,
      p2Score: 0,
      clockSecs: 180,
      p1Valid: false,
      p2Valid: false,
      p1OffTarget: false,
      p2OffTarget: false,
      priority: 0,
    });
  }

  public update(state: ScoreMachineState): void {
    const secs = Math.max(0, Math.ceil(state.clockSecs));
    const key = `${state.p1Score}|${state.p2Score}|${secs}|${state.p1Valid ? 1 : 0}|${state.p2Valid ? 1 : 0}|${state.p1OffTarget ? 1 : 0}|${state.p2OffTarget ? 1 : 0}|${state.priority ?? 0}`;
    if (key === this.lastKey) return;
    this.lastKey = key;

    this.drawFaceplate(state, secs);
    this.device.queue.copyExternalImageToTexture(
      { source: this.canvas },
      { texture: this.texture },
      [this.canvas.width, this.canvas.height],
    );
  }

  private drawSevenSegDigit(
    x: number,
    y: number,
    w: number,
    h: number,
    char: string,
    onColor: string,
    offColor: string,
  ): void {
    const ctx = this.ctx;
    const mask = SEG_MASKS[char] ?? 0;
    const t = Math.max(3, Math.round(w * 0.19));
    const halfH = h * 0.5;
    const pad = 1.5;

    const drawH = (sx: number, sy: number, sw: number, on: boolean) => {
      ctx.fillStyle = on ? onColor : offColor;
      ctx.fillRect(sx + t * 0.6, sy, sw - t * 1.2, t);
    };
    const drawV = (sx: number, sy: number, sh: number, on: boolean) => {
      ctx.fillStyle = on ? onColor : offColor;
      ctx.fillRect(sx, sy + t * 0.5, t, sh - t);
    };

    // a (top), b (top-right), c (bot-right), d (bottom), e (bot-left), f (top-left), g (mid)
    drawH(x, y, w, Boolean(mask & 0b0000001));
    drawV(x + w - t, y + pad, halfH - pad, Boolean(mask & 0b0000010));
    drawV(x + w - t, y + halfH, halfH - pad, Boolean(mask & 0b0000100));
    drawH(x, y + h - t, w, Boolean(mask & 0b0001000));
    drawV(x, y + halfH, halfH - pad, Boolean(mask & 0b0010000));
    drawV(x, y + pad, halfH - pad, Boolean(mask & 0b0100000));
    drawH(x, y + halfH - t * 0.5, w, Boolean(mask & 0b1000000));
  }

  private drawFaceplate(s: ScoreMachineState, secs: number): void {
    const ctx = this.ctx;
    const W = this.canvas.width;
    const H = this.canvas.height;

    // 1. Matte smoked-acrylic Favero faceplate background
    ctx.fillStyle = "#080b12";
    ctx.fillRect(0, 0, W, H);

    // Subtle dark inner border & brushed bezel frame
    ctx.strokeStyle = "#222c3f";
    ctx.lineWidth = 4;
    ctx.strokeRect(2, 2, W - 4, H - 4);

    // Subtle vertical divider lines separating Left Lamps | Center Score+Clock | Right Lamps
    ctx.strokeStyle = "#192132";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(142, 10);
    ctx.lineTo(142, H - 10);
    ctx.moveTo(W - 142, 10);
    ctx.lineTo(W - 142, H - 10);
    ctx.stroke();

    // 2. Left (P1) Red Valid-Touch Lamp + White Off-Target Lamp below
    this.drawLampPanel(14, 14, 116, 86, s.p1Valid, "#ff2a38", "#3a1016", "#ff6872");
    this.drawLampPanel(26, 110, 92, 34, s.p1OffTarget, "#f2f6ff", "#1c2230", "#ffffff");

    // 3. Right (P2) Green Valid-Touch Lamp + White Off-Target Lamp below
    this.drawLampPanel(W - 130, 14, 116, 86, s.p2Valid, "#1ee86a", "#0d301c", "#74ffaa");
    this.drawLampPanel(W - 118, 110, 92, 34, s.p2OffTarget, "#f2f6ff", "#1c2230", "#ffffff");

    // 4. Center Display: Top = P1 & P2 7-segment scores; Bottom = M:SS bout clock
    const p1Str = String(Math.min(99, Math.max(0, s.p1Score))).padStart(2, " ");
    const p2Str = String(Math.min(99, Math.max(0, s.p2Score))).padStart(2, " ");

    // Recessed score screen window
    ctx.fillStyle = "#05070c";
    ctx.fillRect(154, 12, W - 308, 76);
    ctx.strokeStyle = "#1d2638";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(154, 12, W - 308, 76);

    // P1 Score (Red-Amber 7-segment)
    this.drawSevenSegDigit(164, 22, 28, 56, p1Str[0], "#ff4b3e", "#221114");
    this.drawSevenSegDigit(200, 22, 28, 56, p1Str[1], "#ff4b3e", "#221114");

    // Center dash / priority indicator
    if (s.priority === 1) {
      ctx.fillStyle = "#ffcf48";
      ctx.fillRect(244, 42, 8, 14);
    } else if (s.priority === 2) {
      ctx.fillStyle = "#ffcf48";
      ctx.fillRect(260, 42, 8, 14);
    } else {
      ctx.fillStyle = "#485874";
      ctx.fillRect(248, 47, 16, 5);
    }

    // P2 Score (Green-Amber 7-segment)
    this.drawSevenSegDigit(284, 22, 28, 56, p2Str[0], "#2ee878", "#0e2217");
    this.drawSevenSegDigit(320, 22, 28, 56, p2Str[1], "#2ee878", "#0e2217");

    // Recessed bout clock window (Amber 7-segment M:SS)
    ctx.fillStyle = "#05070c";
    ctx.fillRect(172, 96, W - 344, 52);
    ctx.strokeStyle = "#1d2638";
    ctx.strokeRect(172, 96, W - 344, 52);

    const mins = Math.min(9, Math.floor(secs / 60));
    const remS = secs % 60;
    const mChar = String(mins);
    const sHi = String(Math.floor(remS / 10));
    const sLo = String(remS % 10);

    this.drawSevenSegDigit(200, 103, 21, 38, mChar, "#ffb838", "#241b0c");
    // Colon dots
    ctx.fillStyle = "#ffb838";
    ctx.fillRect(231, 113, 5, 5);
    ctx.fillRect(231, 127, 5, 5);
    this.drawSevenSegDigit(246, 103, 21, 38, sHi, "#ffb838", "#241b0c");
    this.drawSevenSegDigit(274, 103, 21, 38, sLo, "#ffb838", "#241b0c");
  }

  private drawLampPanel(
    x: number,
    y: number,
    w: number,
    h: number,
    lit: boolean,
    onCol: string,
    offCol: string,
    coreCol: string,
  ): void {
    const ctx = this.ctx;
    ctx.save();
    ctx.fillStyle = lit ? onCol : offCol;
    if (lit) {
      ctx.shadowColor = onCol;
      ctx.shadowBlur = 18;
    }
    ctx.fillRect(x, y, w, h);
    if (lit) {
      ctx.shadowBlur = 0;
      ctx.fillStyle = coreCol;
      ctx.globalAlpha = 0.55;
      ctx.fillRect(x + 8, y + 8, w - 16, h - 16);
      ctx.globalAlpha = 1.0;
    }
    ctx.strokeStyle = lit ? "#ffffff" : "#253044";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);
    ctx.restore();
  }
}
