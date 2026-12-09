/** Real-time deterministic Replay Theater state & drag-and-drop helper. */

export interface ReplayLoadSummary {
  totalTicks: number;
  weapon: string;
  /** Elastic blade segment count recorded in the replay (`4` for legacy files). */
  bladeSegments: number;
  p1FrenchGrip?: boolean;
  p2FrenchGrip?: boolean;
  p1ShoeColor?: [number, number, number] | null;
  p2ShoeColor?: [number, number, number] | null;
  p1Gender?: string | null;
  p2Gender?: string | null;
  p1FinalScore: number;
  p2FinalScore: number;
  expectedHash: string;
  computedHash: string;
  hashVerified: boolean;
}

export class ReplayTheaterController {
  public loaded = false;
  public playing = false;
  public currentTick = 0;
  public totalTicks = 0;
  public speed = 1.0;
  public summary: ReplayLoadSummary | null = null;
  private accumulator = 0;

  public loadSummary(summary: ReplayLoadSummary): void {
    this.summary = summary;
    this.loaded = true;
    this.playing = true;
    this.currentTick = 0;
    this.totalTicks = summary.totalTicks;
    this.accumulator = 0;
  }

  public seek(tick: number): number {
    this.currentTick = Math.max(0, Math.min(this.totalTicks, Math.floor(tick)));
    this.accumulator = 0;
    return this.currentTick;
  }

  public stepDelta(delta: number): number {
    this.playing = false;
    return this.seek(this.currentTick + delta);
  }

  /** Advances playback by `dt` seconds; returns new tick if state changed, else `null`. */
  public advance(dt: number): number | null {
    if (!this.loaded || !this.playing || this.totalTicks === 0) return null;
    this.accumulator += dt * this.speed * 60.0;
    const steps = Math.floor(this.accumulator);
    if (steps <= 0) return null;
    this.accumulator -= steps;
    const next = Math.min(this.totalTicks, this.currentTick + steps);
    if (next >= this.totalTicks) {
      this.playing = false;
    }
    this.currentTick = next;
    return next;
  }
}

export function attachReplayDropZone(
  target: HTMLElement,
  onJsonLoaded: (json: string, fileName: string) => void,
): () => void {
  const onDragOver = (e: DragEvent) => {
    e.preventDefault();
  };
  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    const file = e.dataTransfer?.files?.[0];
    if (!file) return;
    void file.text().then((text) => onJsonLoaded(text, file.name));
  };
  target.addEventListener("dragover", onDragOver);
  target.addEventListener("drop", onDrop);
  return () => {
    target.removeEventListener("dragover", onDragOver);
    target.removeEventListener("drop", onDrop);
  };
}
