// Prompt templates and JSON schemas for card and summary generation.
import { CARD_LIMITS, CONTEXT } from '../config';
import { styleInstruction, styleLimits } from '../learning/styles';
import type { InterventionPayload } from '../types';

const fmtDur = (ms?: number) => (ms ? `${Math.round(ms / 1000)} seconds` : 'a short while');

export const SYSTEM_PROMPT =
  'You help a listener follow a live talk in real time. Write in plain, concrete English that can be read in a few seconds. ' +
  'Use only information present in the provided transcript and context; never invent facts, numbers or claims the speaker did not make. ' +
  'Speech-to-text may contain errors; silently correct obvious mis-hearings. Return only JSON matching the schema.';

export function cardPrompt(p: InterventionPayload): string {
  const L = styleLimits(p.style, p.type);
  const style = styleInstruction(p.style, p.type);
  const styleLine = style ? `\n- style: ${style}` : '';
  const ctx: string[] = [];
  if (p.rollingSummary) ctx.push(`TALK SO FAR (summary):\n${p.rollingSummary}`);
  if (p.retrievedContext.length) ctx.push(`EARLIER RELATED PASSAGES:\n${p.retrievedContext.map((r) => `- ${r}`).join('\n')}`);
  if (p.type === 'CLARIFY') {
    return [
      ...ctx,
      `WHAT THE SPEAKER JUST SAID (last ~${Math.round((p.windowEnd - p.windowStart) / 1000)} s):\n${p.transcriptSlice}`,
      `TASK: The listener looks confused by what was just said. Write a Clarify card.\n` +
        `- title: at most ${CARD_LIMITS.titleWords} words naming the idea being explained.\n` +
        `- bullets: 1 to ${L.bullets} plain-language bullets, each at most ${L.bulletWords} words, explaining the point simply.\n` +
        `- terms: up to ${L.terms} jargon terms from the passage with definitions of at most ${L.termDefWords} words (empty list if none).` +
        styleLine,
    ].join('\n\n');
  }
  return [
    ...ctx,
    `WHAT WAS SAID WHILE THE LISTENER WAS AWAY (${fmtDur(p.driftDurationMs)}):\n${p.transcriptSlice || '(no speech captured)'}`,
    `TASK: The listener's attention drifted and they just came back. Write a Recap card.\n` +
      `- title: at most ${CARD_LIMITS.titleWords} words.\n` +
      `- bullets: 1 to ${L.bullets} TL;DR bullets, each at most ${L.bulletWords} words, of what they missed, in order.\n` +
      `- terms: empty list.` +
      styleLine,
  ].join('\n\n');
}

export function summaryPrompt(previous: string, newText: string): string {
  return [
    previous ? `CURRENT SUMMARY:\n${previous}` : 'CURRENT SUMMARY: (none yet)',
    `NEW TRANSCRIPT:\n${newText.slice(-CONTEXT.maxPromptChars)}`,
    `TASK: Update the running summary of this talk so it covers both. At most ${CONTEXT.summaryMaxWords} words. ` +
      'Keep the main topic, key claims, defined terms and the current subtopic. Return JSON {"summary": string}.',
  ].join('\n\n');
}

export const CARD_SCHEMA = {
  type: 'object',
  properties: {
    title: { type: 'string' },
    bullets: { type: 'array', items: { type: 'string' } },
    terms: {
      type: 'array',
      items: {
        type: 'object',
        properties: { term: { type: 'string' }, definition: { type: 'string' } },
        required: ['term', 'definition'],
        additionalProperties: false,
      },
    },
  },
  required: ['title', 'bullets', 'terms'],
  additionalProperties: false,
} as const;

export const SUMMARY_SCHEMA = {
  type: 'object',
  properties: { summary: { type: 'string' } },
  required: ['summary'],
  additionalProperties: false,
} as const;
