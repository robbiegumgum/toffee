export const clamp = (x: number, lo = 0, hi = 1): number => (x < lo ? lo : x > hi ? hi : x);
export const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));

export function median(values: number[]): number {
  if (values.length === 0) return NaN;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** Median absolute deviation (unscaled). */
export function mad(values: number[], med = median(values)): number {
  return median(values.map((v) => Math.abs(v - med)));
}

/** Time-correct exponential moving average: α = 1 − exp(−Δt/τ). */
export class TimeEma {
  private value: number | null = null;
  private lastT: number | null = null;
  /** `initial` seeds the filter (e.g. 0) so the first sample is smoothed like any other. */
  constructor(private readonly tauMs: number, private readonly initial: number | null = null) {}
  update(x: number, t: number): number {
    if (this.value === null || this.lastT === null) {
      this.value = this.initial ?? x;
    } else {
      const dt = Math.max(0, t - this.lastT);
      const a = 1 - Math.exp(-dt / this.tauMs);
      this.value += a * (x - this.value);
    }
    this.lastT = t;
    return this.value;
  }
  get current(): number {
    return this.value ?? 0;
  }
  reset(): void {
    this.value = null;
    this.lastT = null;
  }
}

/** Time-indexed sample buffer that keeps only the last `horizonMs`. */
export class TimeSeries<T> {
  private items: { t: number; v: T }[] = [];
  constructor(private readonly horizonMs: number) {}
  push(t: number, v: T): void {
    this.items.push({ t, v });
    const cutoff = t - this.horizonMs;
    let i = 0;
    while (i < this.items.length && this.items[i].t < cutoff) i++;
    if (i > 0) this.items.splice(0, i);
  }
  since(t: number): { t: number; v: T }[] {
    return this.items.filter((it) => it.t >= t);
  }
  all(): { t: number; v: T }[] {
    return this.items;
  }
  clear(): void {
    this.items = [];
  }
}

export const countWords = (s: string): number => (s.trim() ? s.trim().split(/\s+/).length : 0);

export function truncateWords(s: string, maxWords: number): string {
  const words = s.trim().split(/\s+/);
  if (words.length <= maxWords) return s.trim();
  return words.slice(0, maxWords).join(' ').replace(/[,;:]$/, '') + '…';
}

let idCounter = 0;
export const newId = (prefix: string): string =>
  `${prefix}_${Date.now().toString(36)}_${(idCounter++).toString(36)}`;
