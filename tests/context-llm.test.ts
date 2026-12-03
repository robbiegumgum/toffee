import { describe, expect, it, vi } from 'vitest';
import { CARD_LIMITS } from '../src/config';
import { extractiveSummary, HybridContextStrategy, RollingSummary } from '../src/context/ContextManager';
import { keySentences, retrieve } from '../src/context/extractive';
import { extractiveCard, OpenAICompatibleProvider, ProviderChain, RateLimitError } from '../src/llm/providers';
import { validateCard } from '../src/llm/validate';
import { TranscriptBuffer } from '../src/transcription/TranscriptBuffer';
import type { InterventionPayload, LLMProvider, LLMRequest, TriggerDecision } from '../src/types';
import { countWords } from '../src/util/math';

const LECTURE = [
  'Welcome to the lecture on linear algebra.',
  'A matrix is a rectangular array of numbers that represents a linear transformation.',
  'Today we focus on eigenvectors and eigenvalues.',
  'An eigenvector of a matrix is a nonzero vector that only gets scaled when the matrix is applied.',
  'The scale factor is called the eigenvalue.',
  'To find eigenvalues we solve the characteristic polynomial, the determinant of A minus lambda I equals zero.',
  'Each root of that polynomial is an eigenvalue.',
  'Diagonalization writes a matrix as P D P inverse, where D holds the eigenvalues.',
  'This makes computing powers of the matrix very cheap.',
  'Markov chains use exactly this idea to find long run behaviour.',
];

function filledBuffer(): TranscriptBuffer {
  const b = new TranscriptBuffer();
  LECTURE.forEach((text, i) => b.add({ id: `s${i}`, tStart: i * 10_000, tEnd: i * 10_000 + 9_000, text, final: true, source: 'test' }));
  return b;
}

const decision = (o: Partial<TriggerDecision> = {}): TriggerDecision => ({
  type: 'CLARIFY', manual: false, firedAt: 100_000, windowStart: 100_000, windowEnd: 100_000, scores: { confusion: 0.7, drift: 0 }, ...o,
});

describe('transcript buffer', () => {
  it('replaces interim results and slices by time', () => {
    const b = new TranscriptBuffer();
    b.add({ id: 'a', tStart: 0, tEnd: 1000, text: 'hello wor', final: false, source: 't' });
    b.add({ id: 'a', tStart: 0, tEnd: 1500, text: 'hello world', final: true, source: 't' });
    b.add({ id: 'b', tStart: 5000, tEnd: 6000, text: 'second part', final: true, source: 't' });
    expect(b.segments().length).toBe(2);
    expect(b.text(4000, 7000)).toBe('second part');
  });
});

describe('extractive tools', () => {
  it('retrieves the earlier definition relevant to a later question', () => {
    const passages = LECTURE.slice(0, 6);
    const r = retrieve('why is the eigenvalue the scale factor of the eigenvector', passages, 2);
    expect(r.join(' ')).toMatch(/scale factor|eigenvector of a matrix/);
  });

  it('keeps summaries within the word cap', () => {
    const s = extractiveSummary('', LECTURE.join(' ').repeat(3));
    expect(countWords(s)).toBeLessThanOrEqual(121);
    expect(keySentences(LECTURE.join(' '), 3).length).toBe(3);
  });
});

describe('hybrid context strategy', () => {
  it('builds a CLARIFY payload with last-45 s slice and retrieved earlier context', () => {
    const buf = filledBuffer();
    const s = new HybridContextStrategy(buf, new RollingSummary(buf));
    const p = s.buildPayload(decision(), 'trg_1');
    expect(p.windowEnd - p.windowStart).toBeGreaterThanOrEqual(45_000);
    expect(p.transcriptSlice).toMatch(/Markov/);
    expect(p.transcriptSlice).not.toMatch(/Welcome/);
    expect(p.retrievedContext.length).toBeGreaterThan(0);
  });

  it('caps RECAP windows at 5 minutes and starts before drift onset', () => {
    const buf = filledBuffer();
    const s = new HybridContextStrategy(buf, new RollingSummary(buf));
    const p = s.buildPayload(decision({ type: 'RECAP', windowStart: 25_000, windowEnd: 70_000 }), 'trg_2');
    expect(p.transcriptSlice).toMatch(/eigenvector of a matrix/);
    expect(p.transcriptSlice).not.toMatch(/Markov/);
  });

  it('refreshes the rolling summary only within budget and falls back locally', async () => {
    const buf = filledBuffer();
    const summarize = vi.fn().mockRejectedValue(new Error('down'));
    const rs = new RollingSummary(buf, summarize);
    expect(await rs.maybeRefresh(100_000)).toBe(false); // < 250 new words
    expect(await rs.maybeRefresh(100_000, true)).toBe(true);
    expect(rs.provider).toBe('extractive');
    expect(rs.text.length).toBeGreaterThan(20);
  });
});

describe('card validation', () => {
  it('trims to limits and drops terms on RECAP', () => {
    const long = Array(40).fill('word').join(' ');
    const c = validateCard({ title: long, bullets: [long, 'b', 'c', 'd', 'e'], terms: [{ term: 'x', definition: long }] }, 'RECAP');
    expect(countWords(c.title)).toBeLessThanOrEqual(CARD_LIMITS.titleWords);
    expect(c.bullets.length).toBe(CARD_LIMITS.RECAP.bullets);
    expect(c.terms).toEqual([]);
  });
  it('keeps leading numerals that are content', () => {
    expect(validateCard({ title: 't', bullets: ['3D printing builds layers'], terms: [] }, 'CLARIFY').bullets[0]).toBe('3D printing builds layers');
  });
});

describe('provider chain', () => {
  const payload = (): InterventionPayload =>
    new HybridContextStrategy(filledBuffer(), new RollingSummary(filledBuffer())).buildPayload(decision(), 'trg');

  const fake = (name: string, impl: (r: LLMRequest) => Promise<unknown>): LLMProvider => ({
    name, local: false, isAvailable: () => true, generate: impl as LLMProvider['generate'],
  });

  it('falls back to the next provider on rate limit and opens a circuit breaker', async () => {
    let t = 0;
    const a = fake('a', async () => { throw new RateLimitError('429', 30_000); });
    const b = fake('b', async () => ({ card: { title: 'B', bullets: ['ok'] }, provider: 'b' }));
    const chain = new ProviderChain([a, b], undefined, 1000, () => t);
    const o1 = await chain.generate({ kind: 'card', payload: payload() });
    expect(o1.result.provider).toBe('b');
    expect(o1.errors[0].provider).toBe('a');
    const o2 = await chain.generate({ kind: 'card', payload: payload() });
    expect(o2.errors.length).toBe(0); // 'a' skipped while backing off
    t = 31_000;
    const o3 = await chain.generate({ kind: 'card', payload: payload() });
    expect(o3.errors.length).toBe(1);
  });

  it('times out slow providers and always returns an extractive card', async () => {
    const slow = fake('slow', (r) => new Promise((_res, rej) => r.signal?.addEventListener('abort', () => rej(new Error('aborted')))));
    const chain = new ProviderChain([slow], undefined, 50);
    const o = await chain.generate({ kind: 'card', payload: payload() });
    expect(o.degraded).toBe(true);
    expect(o.result.provider).toBe('extractive');
    expect(o.errors[0].error).toMatch(/timeout/);
    expect(o.result.card!.bullets.length).toBeGreaterThan(0);
  });

  it('extractive RECAP handles silence', () => {
    const c = extractiveCard({ ...payload(), type: 'RECAP', transcriptSlice: '', driftDurationMs: 20_000 });
    expect(c.bullets[0]).toMatch(/No speech/);
  });
});

describe('OpenAI-compatible provider', () => {
  it('parses a structured response and reads rate-limit headers', async () => {
    const body = { choices: [{ message: { content: JSON.stringify({ title: 'Eigenvectors', bullets: ['Scaled, not rotated.'], terms: [] }) } }] };
    const fetchMock = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(body), { status: 200, headers: { 'x-ratelimit-remaining-requests': '999' } }),
    );
    vi.stubGlobal('fetch', fetchMock);
    const p = new OpenAICompatibleProvider({ id: 'groq', baseUrl: 'https://x', model: 'm', apiKey: () => 'k', reasoningEffort: 'low' });
    const r = await p.generate({ kind: 'card', payload: new HybridContextStrategy(filledBuffer(), new RollingSummary(filledBuffer())).buildPayload(decision(), 't') });
    expect(r.card!.title).toBe('Eigenvectors');
    expect(p.quota.remainingRequests).toBe(999);
    const sent = JSON.parse(fetchMock.mock.calls[0][1].body);
    expect(sent.response_format.type).toBe('json_schema');
    expect(sent.reasoning_effort).toBe('low');
    vi.unstubAllGlobals();
  });

  it('maps 429 to RateLimitError with retry-after', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response('{}', { status: 429, headers: { 'retry-after': '7' } })));
    const p = new OpenAICompatibleProvider({ id: 'g', baseUrl: 'https://x', model: 'm', apiKey: () => 'k' });
    await expect(p.generate({ kind: 'summary', summaryInput: { previous: '', newText: 'x' } })).rejects.toMatchObject({ retryAfterMs: 7000 });
    vi.unstubAllGlobals();
  });
});
