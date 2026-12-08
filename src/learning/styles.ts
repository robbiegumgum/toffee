// Card writing styles for the wording-preference study (ARCHITECTURE.md §10).
// A style changes only the prompt instruction and the length limits; content rules stay the same.
import { CARD_LIMITS } from '../config';
import type { CardStyleId, TriggerType } from '../types';

export const CARD_STYLE_IDS: CardStyleId[] = ['standard', 'concise', 'detailed', 'example'];

export interface StyleLimits {
  bullets: number;
  bulletWords: number;
  terms: number;
  termDefWords: number;
}

interface StyleDef {
  label: string;
  instruction: (type: TriggerType) => string;
  limits: (type: TriggerType) => StyleLimits;
}

const base = (t: TriggerType): StyleLimits => ({ ...CARD_LIMITS[t] });

export const CARD_STYLES: Record<CardStyleId, StyleDef> = {
  standard: { label: 'Standard', instruction: () => '', limits: base },
  concise: {
    label: 'Concise',
    instruction: () => 'Be as brief as possible: use the fewest and shortest bullets that still make the point.',
    limits: (t) => ({ ...base(t), bullets: 2, bulletWords: 12, terms: Math.min(1, base(t).terms) }),
  },
  detailed: {
    label: 'Detailed',
    instruction: () => 'Explain a little more fully, and connect the point to what the talk covered earlier.',
    limits: (t) => ({ ...base(t), bullets: base(t).bullets + 1, bulletWords: base(t).bulletWords + 6 }),
  },
  example: {
    label: 'Example-first',
    instruction: (t) =>
      t === 'CLARIFY'
        ? 'Open with one concrete everyday example or analogy that makes the idea tangible, then give the explanation.'
        : 'Make each bullet concrete: name the specific example, case or number the speaker used.',
    limits: base,
  },
};

export const isStyleId = (s: unknown): s is CardStyleId => typeof s === 'string' && (CARD_STYLE_IDS as string[]).includes(s);

export const styleLimits = (style: CardStyleId | undefined, type: TriggerType): StyleLimits =>
  CARD_STYLES[style ?? 'standard'].limits(type);

export const styleInstruction = (style: CardStyleId | undefined, type: TriggerType): string =>
  CARD_STYLES[style ?? 'standard'].instruction(type);

/** A different style to compare against, chosen uniformly at random. */
export function alternativeStyle(shown: CardStyleId, rand: () => number = Math.random): CardStyleId {
  const others = CARD_STYLE_IDS.filter((s) => s !== shown);
  return others[Math.min(others.length - 1, Math.floor(rand() * others.length))];
}
