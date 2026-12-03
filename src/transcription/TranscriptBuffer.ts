// Timestamped transcript buffer. Interim results replace each other; final segments are appended.
import type { TranscriptSegment } from '../types';
import { countWords } from '../util/math';

export class TranscriptBuffer {
  private finals: TranscriptSegment[] = [];
  private interim: TranscriptSegment | null = null;
  private listeners = new Set<(s: TranscriptSegment) => void>();

  add(seg: TranscriptSegment): void {
    const text = seg.text.trim();
    if (!text) return;
    if (seg.final) {
      this.finals.push({ ...seg, text });
      this.interim = null;
    } else {
      this.interim = { ...seg, text };
    }
    this.listeners.forEach((l) => l(seg));
  }

  onChange(l: (s: TranscriptSegment) => void): () => void {
    this.listeners.add(l);
    return () => this.listeners.delete(l);
  }

  /** Final segments plus the current interim one. */
  segments(includeInterim = true): TranscriptSegment[] {
    return includeInterim && this.interim ? [...this.finals, this.interim] : [...this.finals];
  }

  /** Segments overlapping [start, end]. */
  between(start: number, end: number, includeInterim = true): TranscriptSegment[] {
    return this.segments(includeInterim).filter((s) => s.tEnd >= start && s.tStart <= end);
  }

  text(start: number, end: number): string {
    return this.between(start, end).map((s) => s.text).join(' ');
  }

  wordsBetween(start: number, end: number): number {
    return countWords(this.text(start, end));
  }

  get lastFinalEnd(): number {
    return this.finals.length ? this.finals[this.finals.length - 1].tEnd : 0;
  }

  get totalWords(): number {
    return this.finals.reduce((n, s) => n + countWords(s.text), 0);
  }

  clear(): void {
    this.finals = [];
    this.interim = null;
  }
}
