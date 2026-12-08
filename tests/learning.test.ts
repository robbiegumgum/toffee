import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { InterventionController } from '../src/cards/InterventionController';
import { bestStyle, describeModel, gateProbability, parseModel } from '../src/learning/CardGate';
import { extractGateFeatures, FrameHistory, GATE_FEATURES, type GateFeatures } from '../src/learning/features';
import { configFingerprint, StudyRecorder } from '../src/learning/StudyRecorder';
import { alternativeStyle, CARD_STYLE_IDS, styleLimits } from '../src/learning/styles';
import { cardPrompt } from '../src/llm/prompts';
import { ProviderChain } from '../src/llm/providers';
import { validateCard } from '../src/llm/validate';
import { EventLog } from '../src/log/EventLog';
import type { HelpCard, InterventionPayload, LLMProvider, SensingTelemetryFrame, TriggerDecision } from '../src/types';

const frame = (t: number, o: Partial<{ conf: number; att: boolean; brow: number; squint: number; smile: number }> = {}): SensingTelemetryFrame =>
  ({
    t,
    confusionScore: o.conf ?? 0.2,
    driftScore: 0,
    attentionOnScreen: o.att ?? true,
    normalized: { browDown: o.brow ?? 0, eyeSquint: o.squint ?? 0, smile: o.smile ?? 0 },
  }) as unknown as SensingTelemetryFrame;

const decision = (o: Partial<TriggerDecision> = {}): TriggerDecision => ({
  type: 'CLARIFY',
  manual: false,
  firedAt: 100_000,
  windowStart: 92_000,
  windowEnd: 100_000,
  scores: { confusion: 0.7, drift: 0.1 },
  ...o,
});

const payload = (o: Partial<InterventionPayload> = {}): InterventionPayload => ({
  triggerId: 'trg_1',
  type: 'CLARIFY',
  manual: false,
  firedAt: 100_000,
  windowStart: 55_000,
  windowEnd: 100_000,
  transcriptSlice: 'An eigenvector only gets scaled when the matrix is applied.',
  rollingSummary: '',
  retrievedContext: [],
  scoresAtTrigger: { confusion: 0.7, drift: 0.1 },
  ...o,
});

const memStorage = () => {
  const m = new Map<string, string>();
  return { getItem: (k: string) => m.get(k) ?? null, setItem: (k: string, v: string) => void m.set(k, v), removeItem: (k: string) => void m.delete(k) };
};

describe('gate features', () => {
  it('summarises the last 8 s and 30 s of telemetry', () => {
    const h = new FrameHistory();
    // 0–69.9 s: attending, low confusion. 70–91.9 s: looking away. 92–100 s: attending, frowning.
    for (let t = 0; t <= 100_000; t += 100) {
      if (t < 70_000) h.push(frame(t, { conf: 0.2 }));
      else if (t < 92_000) h.push(frame(t, { att: false, conf: 0.1, brow: 9 }));
      else h.push(frame(t, { conf: 0.9, brow: 3, squint: 1, smile: -0.5 }));
    }
    expect(h.size).toBeLessThanOrEqual(602); // only the last minute is kept
    const f = extractGateFeatures(h, decision(), { now: 100_000, sessionStart: 40_000, lastCardAt: 10_000, wordsLast60s: 130 });
    expect(Object.keys(f)).toEqual([...GATE_FEATURES]);
    expect(f.isRecap).toBe(0);
    expect(f.confPeak8s).toBeCloseTo(0.9, 6);
    expect(f.browZ8s).toBeCloseTo(3, 6); // the off-screen brow values are excluded
    expect(f.squintZ8s).toBeCloseTo(1, 6);
    expect(f.smileZ8s).toBeCloseTo(-0.5, 6);
    expect(f.attendFrac30s).toBeCloseTo(81 / 301, 2); // 92–100 s attending out of 70–100 s
    expect(f.sinceLastCardS).toBe(90);
    expect(f.wordsPerMin).toBe(130);
    expect(f.sessionMin).toBe(1);
  });

  it('caps time since the last card and handles the first card', () => {
    const h = new FrameHistory();
    h.push(frame(0));
    const first = extractGateFeatures(h, decision({ type: 'RECAP', driftDurationMs: 31_500 }), { now: 1_000, sessionStart: 0, lastCardAt: null, wordsLast60s: 0 });
    expect(first.sinceLastCardS).toBe(600);
    expect(first.isRecap).toBe(1);
    expect(first.driftDurationS).toBe(31.5);
  });
});

describe('learned gate model', () => {
  // Values exported from a scikit-learn StandardScaler + LogisticRegression pipeline; its predict_proba gave 0.8950887281661657.
  const gate = {
    features: ['confPeak8s', 'browZ8s', 'sinceLastCardS'],
    mean: [0.8039961191690098, 1.1074297424000223, 148.72804677386512],
    std: [0.10886619640968491, 1.614836134817568, 77.10529793169904],
    weights: [1.6607976828365556, -2.0537000720703564, 0.22188097392110973],
    bias: -0.13778901881636169,
    threshold: 0.5,
  };
  const x = { confPeak8s: 0.9, browZ8s: 0.4, sinceLastCardS: 120 } as GateFeatures;

  it('matches scikit-learn predict_proba exactly', () => {
    expect(gateProbability(gate, x)).toBeCloseTo(0.8950887281661657, 10);
  });

  it('treats a missing feature as average', () => {
    const partial = { confPeak8s: 0.9, browZ8s: 0.4 } as GateFeatures;
    const withMean = { ...partial, sinceLastCardS: gate.mean[2] } as GateFeatures;
    expect(gateProbability(gate, partial)).toBeCloseTo(gateProbability(gate, withMean), 12);
  });

  it('loads the model file written by training/train_toffee.py --demo', () => {
    const m = parseModel(JSON.parse(readFileSync(new URL('./fixtures/demo-model.json', import.meta.url), 'utf8')));
    expect(m.gate!.features).toEqual([...GATE_FEATURES]);
    expect(m.styles!.scores.standard).toBe(0);
    expect(bestStyle(m.styles, 'CLARIFY')).toBe('concise'); // the synthetic data prefers concise
    expect(describeModel(m)).toMatch(/gate trained on \d+ rated cards/);
    const p = gateProbability(m.gate!, Object.fromEntries(GATE_FEATURES.map((f, i) => [f, m.gate!.mean[i]])) as GateFeatures);
    expect(p).toBeGreaterThan(0);
    expect(p).toBeLessThan(1);
  });

  it('rejects files that are not Toffee models', () => {
    expect(() => parseModel({})).toThrow(/schema/);
    expect(() => parseModel({ schema: 'toffee-model/1', gate: { features: ['a'], mean: [0], std: [1], weights: [1, 2], bias: 0 } })).toThrow(/one per feature/);
    expect(() => parseModel({ schema: 'toffee-model/1' })).toThrow(/neither/);
  });

  it('falls back to the standard style without a style model, and honours per-type scores', () => {
    expect(bestStyle(undefined, 'RECAP')).toBe('standard');
    const s = { scores: { concise: 0.4, detailed: -0.2 }, byType: { RECAP: { detailed: 0.9 } } };
    expect(bestStyle(s, 'CLARIFY')).toBe('concise');
    expect(bestStyle(s, 'RECAP')).toBe('detailed');
    expect(bestStyle({ scores: { concise: -0.3 } }, 'CLARIFY')).toBe('standard');
  });
});

describe('card styles', () => {
  it('changes the length limits that validation enforces', () => {
    const many = { title: 'Eigenvectors', bullets: ['one', 'two', 'three', 'four', 'five'], terms: [] };
    expect(validateCard(many, 'CLARIFY', 'concise').bullets).toHaveLength(2);
    expect(validateCard(many, 'CLARIFY').bullets).toHaveLength(3);
    expect(validateCard(many, 'CLARIFY', 'detailed').bullets).toHaveLength(4);
    expect(styleLimits('detailed', 'RECAP').bullets).toBe(5);
  });

  it('adds the style instruction to the prompt only for non-standard styles', () => {
    expect(cardPrompt(payload())).not.toMatch(/- style:/);
    expect(cardPrompt(payload({ style: 'example' }))).toMatch(/- style: Open with one concrete everyday example/);
    expect(cardPrompt(payload({ style: 'concise' }))).toMatch(/1 to 2 plain-language bullets, each at most 12 words/);
  });

  it('always picks a different style to compare against', () => {
    for (const s of CARD_STYLE_IDS) for (const r of [0, 0.5, 0.999]) expect(alternativeStyle(s, () => r)).not.toBe(s);
  });
});

describe('study recorder', () => {
  const card = (o: Partial<HelpCard> = {}): HelpCard => ({
    cardId: 'card_1',
    triggerId: 'trg_1',
    type: 'CLARIFY',
    title: 'Eigenvectors',
    bullets: ['Only scaled by the matrix.'],
    sourceSnippet: '',
    provider: 'gemini',
    degraded: false,
    latency: { triggerToRequestMs: 1, requestToResponseMs: 900 },
    createdAt: 101_000,
    ...o,
  });
  const features = Object.fromEntries(GATE_FEATURES.map((f) => [f, 0])) as GateFeatures;

  it('records a trigger, its card, display time, rating and comparison, and saves to storage', () => {
    const storage = memStorage();
    const r = new StudyRecorder('P01', 'collect', () => 5_000, storage);
    r.addTrigger(decision(), payload(), features, null, true, 'standard');
    r.attachCard(card());
    r.markShown('card_1', 101_000);
    r.rate('card_1', 'up', 'live');
    r.dismissed('card_1', 'timeout', 146_000);
    r.compare('card_1', { alternative: 'concise', altTitle: 'E', altBullets: ['b'], altProvider: 'gemini', shownOnLeft: true, winner: 'alternative', decidedAt: 'x' });
    const c = r.session.cards[0];
    expect(c).toMatchObject({ cardId: 'card_1', mode: 'collect', rating: 'up', ratingSource: 'live', visibleMs: 45_000, dismissed: 'timeout' });
    expect(r.stats()).toMatchObject({ triggers: 1, shown: 1, rated: 1, up: 1, compared: 1 });
    expect(r.session.startedAtMs).toBe(5_000);
    expect(r.session.configFingerprint).toBe(configFingerprint());
    const saved = StudyRecorder.loadSaved(storage)!;
    expect(saved.cards[0].comparison?.winner).toBe('alternative');
    expect(r.fileName()).toMatch(/^toffee-P01-\d{8}-\d{4}\.json$/);
  });

  it('moves the record to a regenerated recap card and ignores the old card being removed', () => {
    const r = new StudyRecorder('P02', 'collect', () => 0, memStorage());
    r.addTrigger(decision({ type: 'RECAP' }), payload({ type: 'RECAP' }), features, null, true, 'standard');
    r.attachCard(card({ type: 'RECAP' }));
    r.markShown('card_1', 50_000);
    r.attachCard(card({ cardId: 'card_2', triggerId: 'trg_2', type: 'RECAP', title: 'Longer recap' }), 'card_1');
    r.dismissed('card_1', 'timeout', 51_000); // the replaced card leaving the screen
    r.markShown('card_2', 51_000);
    const c = r.session.cards[0];
    expect(c.cardId).toBe('card_2');
    expect(c.title).toBe('Longer recap');
    expect(c.dismissed).toBeUndefined();
    expect(c.shownAt).toBe(50_000); // visible since the first version appeared
  });
});

describe('intervention controller with study hooks', () => {
  const view = () => {
    const shown: string[] = [];
    return {
      shown,
      v: { show: (c: HelpCard) => shown.push(c.cardId), remove: () => {}, onDismiss: undefined, onRendered: undefined } as never,
    };
  };
  const ctx = { name: 'test', buildPayload: (d: TriggerDecision, id: string) => payload({ triggerId: id, type: d.type }) };

  it('skips the LLM call entirely when the gate hides a card', async () => {
    let calls = 0;
    const llm: LLMProvider = {
      name: 'fake',
      local: true,
      isAvailable: () => true,
      generate: async () => {
        calls++;
        return { card: { title: 'T', bullets: ['b'] }, provider: 'fake' };
      },
    };
    const { v, shown } = view();
    const ctl = new InterventionController(ctx, new ProviderChain([llm]), v, new EventLog(), () => 0, {
      beforeGenerate: () => ({ show: false, style: 'standard' }),
    });
    expect(await ctl.handle(decision())).toBeNull();
    expect(calls).toBe(0);
    expect(shown).toHaveLength(0);
  });

  it('passes the chosen style to the LLM', async () => {
    let style: string | undefined;
    const llm: LLMProvider = {
      name: 'fake',
      local: true,
      isAvailable: () => true,
      generate: async (req) => {
        style = req.payload?.style;
        return { card: { title: 'T', bullets: ['b'] }, provider: 'fake' };
      },
    };
    const { v, shown } = view();
    const ctl = new InterventionController(ctx, new ProviderChain([llm]), v, new EventLog(), () => 0, {
      beforeGenerate: () => ({ show: true, style: 'concise' }),
    });
    const c = await ctl.handle(decision());
    expect(style).toBe('concise');
    expect(shown).toEqual([c!.cardId]);
  });
});
