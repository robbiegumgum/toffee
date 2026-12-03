// Deterministic transcript input for tests and the diagnostic panel's mock transcript box.
import type { TranscriptionEvents, TranscriptionProvider } from '../types';
import { newId } from '../util/math';

export class MockTranscriptionProvider implements TranscriptionProvider {
  readonly name = 'mock';
  private events: TranscriptionEvents | null = null;

  constructor(private readonly now: () => number) {}

  async start(events: TranscriptionEvents): Promise<void> {
    this.events = events;
    events.onStatus('listening', 'mock input');
  }

  stop(): void {
    this.events?.onStatus('stopped');
    this.events = null;
  }

  /**
   * Inject text as if it had just been spoken. Sentences are spread backwards over
   * `spanMs` (default: ~2.5 words/s speaking rate) so context windows behave realistically.
   */
  inject(text: string, spanMs?: number): void {
    const ev = this.events;
    if (!ev) return;
    const sentences = text.match(/[^.!?]+[.!?]*/g)?.map((s) => s.trim()).filter(Boolean) ?? [];
    const words = sentences.map((s) => s.split(/\s+/).length);
    const total = words.reduce((a, b) => a + b, 0) || 1;
    const span = spanMs ?? (total / 2.5) * 1000;
    const end = this.now();
    let t = end - span;
    sentences.forEach((s, i) => {
      const d = (words[i] / total) * span;
      ev.onSegment({ id: newId('seg'), tStart: Math.max(0, t), tEnd: Math.max(0, t + d), text: s, final: true, source: this.name });
      t += d;
    });
  }
}
