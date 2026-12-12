// Fixed-rate tick loop that survives background-tab throttling by running on whichever
// window is visible (the main tab or the always-on-top Document PiP window). ARCHITECTURE.md §1.
const defaultHost = (): Window => (typeof window !== 'undefined' ? window : (globalThis as unknown as Window));

export class VisibleWindowScheduler {
  private host: Window = defaultHost();
  private handle: number | null = null;
  private running = false;
  private ticks: number[] = [];

  constructor(private readonly hz: number, private readonly tick: (now: number) => void) {}

  /** Route ticks through another window (e.g. the PiP window) while it is open. */
  setHost(w: Window | null): void {
    const next = w ?? defaultHost();
    if (next === this.host) return;
    this.cancel();
    this.host = next;
    if (this.running) this.schedule();
  }

  start(): void {
    if (this.running) return;
    this.running = true;
    this.schedule();
  }

  stop(): void {
    this.running = false;
    this.cancel();
  }

  /** Achieved rate over the last second. */
  get rateHz(): number {
    const now = performance.now();
    this.ticks = this.ticks.filter((t) => now - t <= 1000);
    return this.ticks.length;
  }

  private schedule(): void {
    const period = 1000 / this.hz;
    const run = () => {
      if (!this.running) return;
      const now = performance.now();
      this.ticks.push(now);
      try {
        this.tick(now);
      } catch (e) {
        console.error('[toffee] tick failed', e);
      }
      const spent = performance.now() - now;
      this.handle = this.host.setTimeout(run, Math.max(0, period - spent));
    };
    this.handle = this.host.setTimeout(run, 0);
  }

  private cancel(): void {
    if (this.handle !== null) {
      try {
        this.host.clearTimeout(this.handle);
      } catch {
        /* host window may be closed */
      }
    }
    this.handle = null;
  }
}
