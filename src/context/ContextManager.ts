// Hybrid context strategy: rolling summary + on-demand raw slice + lexical retrieval (ARCHITECTURE.md §5).
import { CONTEXT } from '../config';
import type { TranscriptBuffer } from '../transcription/TranscriptBuffer';
import type { ContextStrategy, InterventionPayload, TriggerDecision } from '../types';
import { countWords, truncateWords } from '../util/math';
import { chunkWords, keySentences, retrieve } from './extractive';

export type Summarizer = (previous: string, newText: string) => Promise<{ summary: string; provider: string }>;

export class RollingSummary {
  text = '';
  provider = 'none';
  coveredUntil = 0; // session ms
  private lastRun = -Infinity;
  private running = false;

  constructor(private readonly buf: TranscriptBuffer, private readonly summarize?: Summarizer) {}

  /** Call periodically; refreshes only within the free-tier budget (≥180 s and ≥250 new words). */
  async maybeRefresh(now: number, force = false): Promise<boolean> {
    if (this.running) return false;
    const newText = this.buf.between(this.coveredUntil, now, false).map((s) => s.text).join(' ');
    const newWords = countWords(newText);
    if (!force && (now - this.lastRun < CONTEXT.summaryMinIntervalMs || newWords < CONTEXT.summaryMinNewWords)) return false;
    if (newWords === 0) return false;
    this.running = true;
    this.lastRun = now;
    const until = this.buf.lastFinalEnd;
    try {
      let result: { summary: string; provider: string } | null = null;
      if (this.summarize) {
        try {
          result = await this.summarize(this.text, newText);
        } catch {
          result = null;
        }
      }
      result ??= { summary: extractiveSummary(this.text, newText), provider: 'extractive' };
      this.text = truncateWords(result.summary, CONTEXT.summaryMaxWords);
      this.provider = result.provider;
      this.coveredUntil = until;
      return true;
    } finally {
      this.running = false;
    }
  }
}

/** Local fallback: keep key sentences from (old summary + new text) within the word cap. */
export function extractiveSummary(previous: string, newText: string): string {
  const prevKeep = previous ? keySentences(previous, 2, 0) : [];
  const fresh = keySentences(newText, 3);
  let out = [...prevKeep, ...fresh].join(' ');
  if (countWords(out) > CONTEXT.summaryMaxWords) out = [...prevKeep.slice(-1), ...fresh].join(' ');
  return truncateWords(out, CONTEXT.summaryMaxWords);
}

export class HybridContextStrategy implements ContextStrategy {
  readonly name = 'hybrid';
  constructor(private readonly buf: TranscriptBuffer, private readonly summary: RollingSummary) {}

  /** Clarify window: last 45 s, extended back (≤90 s) until at least 40 words. */
  clarifyWindow(t: number): { start: number; end: number } {
    let start = t - CONTEXT.clarifyWindowMs;
    while (this.buf.wordsBetween(start, t) < CONTEXT.clarifyMinWords && t - start < CONTEXT.clarifyMaxWindowMs) start -= 5_000;
    return { start: Math.max(0, start), end: t };
  }

  buildPayload(d: TriggerDecision, triggerId: string): InterventionPayload {
    let windowStart: number, windowEnd: number;
    if (d.type === 'CLARIFY') {
      ({ start: windowStart, end: windowEnd } = this.clarifyWindow(d.firedAt));
    } else {
      windowEnd = d.windowEnd;
      windowStart = Math.max(d.windowStart, windowEnd - CONTEXT.recapMaxWindowMs);
    }
    let slice = this.buf.text(windowStart, windowEnd);
    if (slice.length > CONTEXT.maxPromptChars * 0.6) slice = '…' + slice.slice(-Math.floor(CONTEXT.maxPromptChars * 0.6));

    let retrieved: string[] = [];
    if (d.type === 'CLARIFY') {
      const earlier = this.buf.text(0, windowStart - 1);
      if (earlier) retrieved = retrieve(slice, chunkWords(earlier, CONTEXT.retrievalChunkWords), CONTEXT.retrievedSegments);
    }
    return {
      triggerId,
      type: d.type,
      manual: d.manual,
      firedAt: d.firedAt,
      windowStart,
      windowEnd,
      transcriptSlice: slice,
      rollingSummary: this.summary.text,
      retrievedContext: retrieved,
      driftDurationMs: d.driftDurationMs,
      scoresAtTrigger: d.scores,
    };
  }
}

/** Baseline strategy for benchmarking: raw slice only. */
export class RawSliceContextStrategy implements ContextStrategy {
  readonly name = 'raw-slice';
  constructor(private readonly buf: TranscriptBuffer) {}
  buildPayload(d: TriggerDecision, triggerId: string): InterventionPayload {
    const windowStart = d.type === 'CLARIFY' ? Math.max(0, d.firedAt - CONTEXT.clarifyWindowMs) : d.windowStart;
    return {
      triggerId, type: d.type, manual: d.manual, firedAt: d.firedAt, windowStart, windowEnd: d.windowEnd,
      transcriptSlice: this.buf.text(windowStart, d.windowEnd), rollingSummary: '', retrievedContext: [],
      driftDurationMs: d.driftDurationMs, scoresAtTrigger: d.scores,
    };
  }
}
