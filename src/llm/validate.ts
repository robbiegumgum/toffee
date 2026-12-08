// Validates and trims LLM output to the card limits so nothing oversized reaches the UI.
import { CARD_LIMITS } from '../config';
import { styleLimits } from '../learning/styles';
import type { CardDraft, CardStyleId, TriggerType } from '../types';
import { truncateWords } from '../util/math';

export class CardValidationError extends Error {}

/** Extracts the first JSON object from a model response (tolerates code fences or leading prose). */
export function parseJsonObject(text: string): unknown {
  const t = text.trim().replace(/^```(?:json)?\s*/i, '').replace(/```$/, '');
  try {
    return JSON.parse(t);
  } catch {
    const i = t.indexOf('{');
    const j = t.lastIndexOf('}');
    if (i >= 0 && j > i) return JSON.parse(t.slice(i, j + 1));
    throw new CardValidationError('response is not JSON');
  }
}

const clean = (s: unknown) => (typeof s === 'string' ? s.replace(/\s+/g, ' ').replace(/^(?:[-•*]\s*|\d+[.)]\s+)/, '').trim() : '');

export function validateCard(obj: unknown, type: TriggerType, style?: CardStyleId): CardDraft {
  if (!obj || typeof obj !== 'object') throw new CardValidationError('not an object');
  const o = obj as Record<string, unknown>;
  const L = styleLimits(style, type);
  const title = truncateWords(clean(o.title), CARD_LIMITS.titleWords);
  const bullets = (Array.isArray(o.bullets) ? o.bullets : [])
    .map(clean)
    .filter(Boolean)
    .slice(0, L.bullets)
    .map((b) => truncateWords(b, L.bulletWords));
  if (!title || bullets.length === 0) throw new CardValidationError('missing title or bullets');
  const terms =
    L.terms > 0 && Array.isArray(o.terms)
      ? o.terms
          .map((x) => (x && typeof x === 'object' ? (x as Record<string, unknown>) : {}))
          .map((x) => ({ term: truncateWords(clean(x.term), 4), definition: truncateWords(clean(x.definition), L.termDefWords) }))
          .filter((x) => x.term && x.definition)
          .slice(0, L.terms)
      : [];
  return { title, bullets, terms };
}

export function validateSummary(obj: unknown): string {
  const s = obj && typeof obj === 'object' ? clean((obj as Record<string, unknown>).summary) : '';
  if (!s) throw new CardValidationError('empty summary');
  return s;
}
