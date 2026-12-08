// LLM providers behind the LLMProvider interface, plus the fallback chain (ARCHITECTURE.md §4).
import { LLM } from '../config';
import { extractiveSummary } from '../context/ContextManager';
import { definitionalSentence, jargonCandidates, keySentences } from '../context/extractive';
import type { CardDraft, InterventionPayload, LLMProvider, LLMRequest, LLMResult } from '../types';
import { truncateWords } from '../util/math';
import { CARD_SCHEMA, cardPrompt, SUMMARY_SCHEMA, summaryPrompt, SYSTEM_PROMPT } from './prompts';
import { CardValidationError, parseJsonObject, validateCard, validateSummary } from './validate';

export class RateLimitError extends Error {
  constructor(message: string, public readonly retryAfterMs: number) {
    super(message);
  }
}
export class ProviderError extends Error {
  constructor(message: string, public readonly status?: number) {
    super(message);
  }
}

function buildMessages(req: LLMRequest): { messages: { role: string; content: string }[]; schema: object; name: string } {
  if (req.kind === 'card' && req.payload) {
    return {
      messages: [{ role: 'system', content: SYSTEM_PROMPT }, { role: 'user', content: cardPrompt(req.payload) }],
      schema: CARD_SCHEMA,
      name: 'help_card',
    };
  }
  const s = req.summaryInput ?? { previous: '', newText: '' };
  return {
    messages: [{ role: 'system', content: SYSTEM_PROMPT }, { role: 'user', content: summaryPrompt(s.previous, s.newText) }],
    schema: SUMMARY_SCHEMA,
    name: 'talk_summary',
  };
}

function toResult(req: LLMRequest, text: string, provider: string): LLMResult {
  try {
    const obj = parseJsonObject(text);
    if (req.kind === 'card') return { card: validateCard(obj, req.payload!.type, req.payload!.style), provider };
    return { summary: validateSummary(obj), provider };
  } catch (e) {
    // Keep the start of the raw reply in the error log so malformed answers can be diagnosed.
    if (e instanceof CardValidationError) throw new CardValidationError(`${e.message}; reply began: ${text.trim().slice(0, 120)}`);
    throw e;
  }
}

export interface OpenAICompatibleConfig {
  id: string; // 'groq' | 'gemini' | custom
  baseUrl: string;
  model: string;
  apiKey: () => string | undefined;
  reasoningEffort?: 'low' | 'medium' | 'high';
}

/** Any OpenAI-compatible chat-completions endpoint (Groq, Gemini's compatibility layer, …). */
export class OpenAICompatibleProvider implements LLMProvider {
  readonly local = false;
  /** Remaining daily requests / per-minute tokens from rate-limit headers (when the provider sends them). */
  quota: { remainingRequests?: number; remainingTokens?: number } = {};
  private simpleMode = false; // set after a 400 to drop optional parameters

  constructor(private readonly cfg: OpenAICompatibleConfig) {}

  get name(): string {
    return `${this.cfg.id}:${this.cfg.model}`;
  }

  isAvailable(): boolean {
    return !!this.cfg.apiKey();
  }

  async generate(req: LLMRequest): Promise<LLMResult> {
    try {
      return await this.call(req, this.simpleMode);
    } catch (e) {
      if (e instanceof ProviderError && e.status === 400 && !this.simpleMode) {
        this.simpleMode = true; // e.g. a model without json_schema or reasoning_effort support
        return this.call(req, true);
      }
      throw e;
    }
  }

  private async call(req: LLMRequest, simple: boolean): Promise<LLMResult> {
    const key = this.cfg.apiKey();
    if (!key) throw new ProviderError('no API key');
    const { messages, schema, name } = buildMessages(req);
    const body: Record<string, unknown> = {
      model: this.cfg.model,
      messages,
      temperature: 0.2,
      max_tokens: 900,
      response_format: simple
        ? { type: 'json_object' }
        : { type: 'json_schema', json_schema: { name, strict: true, schema } },
    };
    if (simple) messages[1].content += `\n\nJSON schema: ${JSON.stringify(schema)}`;
    if (!simple && this.cfg.reasoningEffort) body.reasoning_effort = this.cfg.reasoningEffort;

    const res = await fetch(`${this.cfg.baseUrl}/chat/completions`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${key}` },
      body: JSON.stringify(body),
      signal: req.signal,
    });
    const rr = res.headers.get('x-ratelimit-remaining-requests');
    const rt = res.headers.get('x-ratelimit-remaining-tokens');
    if (rr !== null) this.quota.remainingRequests = Number(rr);
    if (rt !== null) this.quota.remainingTokens = Number(rt);

    if (res.status === 429) {
      const ra = Number(res.headers.get('retry-after'));
      throw new RateLimitError('rate limited (429)', Number.isFinite(ra) && ra > 0 ? ra * 1000 : LLM.defaultBackoffMs);
    }
    if (!res.ok) {
      const detail = (await res.text().catch(() => '')).slice(0, 200);
      throw new ProviderError(`HTTP ${res.status} ${detail}`, res.status);
    }
    const data = await res.json();
    const text: string = data?.choices?.[0]?.message?.content ?? '';
    if (!text) throw new ProviderError('empty completion');
    return toResult(req, text, this.name);
  }
}

// ---- Chrome built-in AI (Gemini Nano), used only when the device reports it as available ----
interface LanguageModelSession {
  prompt(input: string, opts?: { responseConstraint?: object; signal?: AbortSignal }): Promise<string>;
  destroy(): void;
}
interface LanguageModelStatic {
  availability(opts?: object): Promise<string>;
  create(opts?: object): Promise<LanguageModelSession>;
}

export class ChromeBuiltInProvider implements LLMProvider {
  readonly name = 'chrome-built-in';
  readonly local = true;
  private session: LanguageModelSession | null = null;

  private get api(): LanguageModelStatic | undefined {
    return (globalThis as unknown as { LanguageModel?: LanguageModelStatic }).LanguageModel;
  }

  async isAvailable(): Promise<boolean> {
    try {
      return !!this.api && (await this.api.availability({ expectedOutputs: [{ type: 'text', languages: ['en'] }] })) === 'available';
    } catch {
      return false;
    }
  }

  async generate(req: LLMRequest): Promise<LLMResult> {
    const api = this.api;
    if (!api) throw new ProviderError('Prompt API unavailable');
    this.session ??= await api.create({ initialPrompts: [{ role: 'system', content: SYSTEM_PROMPT }] });
    const { messages, schema } = buildMessages(req);
    const text = await this.session.prompt(messages[1].content, { responseConstraint: schema, signal: req.signal });
    return toResult(req, text, this.name);
  }
}

// ---- Deterministic local fallback: never fails, answers in milliseconds ----
export class ExtractiveProvider implements LLMProvider {
  readonly name = 'extractive';
  readonly local = true;
  isAvailable(): boolean {
    return true;
  }
  async generate(req: LLMRequest): Promise<LLMResult> {
    if (req.kind === 'summary') {
      const s = req.summaryInput ?? { previous: '', newText: '' };
      return { summary: extractiveSummary(s.previous, s.newText), provider: this.name };
    }
    return { card: extractiveCard(req.payload!), provider: this.name };
  }
}

export function extractiveCard(p: InterventionPayload): CardDraft {
  const slice = p.transcriptSlice.trim();
  if (p.type === 'RECAP') {
    const secs = Math.round((p.driftDurationMs ?? p.windowEnd - p.windowStart) / 1000);
    const bullets = slice ? keySentences(slice, 4).map((s) => truncateWords(s, 16)) : ['No speech was captured while you were away.'];
    return { title: `While you were away (${secs} s)`, bullets, terms: [] };
  }
  const background = [p.rollingSummary, ...p.retrievedContext].join(' ');
  const cands = jargonCandidates(slice, background, 6);
  const terms = cands
    .map((term) => {
      const s = definitionalSentence(term, [...p.retrievedContext, slice].join(' '), true);
      return s ? { term, definition: truncateWords(s, 15) } : null;
    })
    .filter((x): x is { term: string; definition: string } => !!x)
    .slice(0, 3);
  const bullets = slice ? keySentences(slice, 2).map((s) => truncateWords(s, 18)) : ['Not enough speech captured yet to clarify.'];
  if (p.rollingSummary) bullets.push(truncateWords(`Context: ${keySentences(p.rollingSummary, 1)[0] ?? p.rollingSummary}`, 18));
  return { title: cands[0] ? `Key point: ${cands[0]}` : 'Key point just now', bullets: bullets.slice(0, 3), terms };
}

// ---- Fallback chain with per-provider timeouts and circuit breakers ----
export interface ChainOutcome {
  result: LLMResult;
  degraded: boolean;
  errors: { provider: string; error: string }[];
}

export class ProviderChain {
  private openUntil = new Map<string, number>();
  readonly fallback = new ExtractiveProvider();

  constructor(
    public providers: LLMProvider[],
    private readonly onError?: (provider: string, error: string) => void,
    private readonly timeoutMs = LLM.timeoutMs,
    private readonly clock: () => number = () => Date.now(),
  ) {}

  /** Providers that would be tried right now (for diagnostics). */
  async status(): Promise<{ name: string; available: boolean; backoffMs: number }[]> {
    const now = this.clock();
    return Promise.all(
      this.providers.map(async (p) => ({
        name: p.name,
        available: await p.isAvailable(),
        backoffMs: Math.max(0, (this.openUntil.get(p.name) ?? 0) - now),
      })),
    );
  }

  async generate(req: Omit<LLMRequest, 'signal'>): Promise<ChainOutcome> {
    const errors: { provider: string; error: string }[] = [];
    for (const p of this.providers) {
      if ((this.openUntil.get(p.name) ?? 0) > this.clock()) continue;
      if (!(await p.isAvailable())) continue;
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), this.timeoutMs);
      try {
        const result = await p.generate({ ...req, signal: ctrl.signal });
        return { result, degraded: false, errors };
      } catch (e) {
        const err = e as Error;
        const msg = ctrl.signal.aborted ? `timeout after ${this.timeoutMs} ms` : err.message;
        errors.push({ provider: p.name, error: msg });
        this.onError?.(p.name, msg);
        if (e instanceof RateLimitError) this.openUntil.set(p.name, this.clock() + e.retryAfterMs);
        else if (e instanceof ProviderError && (e.status === 401 || e.status === 403)) this.openUntil.set(p.name, this.clock() + 10 * 60_000);
        else if (ctrl.signal.aborted) this.openUntil.set(p.name, this.clock() + 15_000);
      } finally {
        clearTimeout(timer);
      }
    }
    const result = await this.fallback.generate(req);
    return { result, degraded: true, errors };
  }
}

export function defaultCloudProviders(keys: { groq?: () => string | undefined; gemini?: () => string | undefined }): LLMProvider[] {
  return [
    new OpenAICompatibleProvider({ id: 'groq', baseUrl: LLM.groq.baseUrl, model: LLM.groq.model, apiKey: keys.groq ?? (() => undefined), reasoningEffort: 'low' }),
    new OpenAICompatibleProvider({ id: 'gemini', baseUrl: LLM.gemini.baseUrl, model: LLM.gemini.model, apiKey: keys.gemini ?? (() => undefined) }),
  ];
}

