// The trained model produced by training/train_toffee.py: a logistic-regression card gate
// and a Bradley–Terry ranking of card wording styles (ARCHITECTURE.md §10).
import { STUDY } from '../config';
import type { CardStyleId, TriggerType } from '../types';
import { sigmoid } from '../util/math';
import type { GateFeatures } from './features';
import { CARD_STYLE_IDS, isStyleId } from './styles';

export interface GateModel {
  features: string[];
  mean: number[];
  std: number[];
  weights: number[];
  bias: number;
  threshold: number;
  n?: number;
  metrics?: Record<string, number | string | null>;
}

export type StyleScores = Partial<Record<CardStyleId, number>>;

export interface StyleModel {
  /** Bradley–Terry strengths on the log-odds scale; 'standard' is the reference (0). */
  scores: StyleScores;
  byType?: Partial<Record<TriggerType, StyleScores>>;
  n?: number;
}

export interface ToffeeModel {
  schema: 'toffee-model/1';
  trainedAt: string;
  configFingerprints?: string[];
  gate?: GateModel;
  styles?: StyleModel;
}

const isNumArray = (x: unknown, n?: number): x is number[] =>
  Array.isArray(x) && x.every((v) => typeof v === 'number' && Number.isFinite(v)) && (n === undefined || x.length === n);

function parseScores(x: unknown, where: string): StyleScores {
  if (!x || typeof x !== 'object') throw new Error(`${where} must be an object`);
  const out: StyleScores = {};
  for (const [k, v] of Object.entries(x)) {
    if (!isStyleId(k)) continue; // ignore unknown styles from newer files
    if (typeof v !== 'number' || !Number.isFinite(v)) throw new Error(`${where}.${k} must be a number`);
    out[k] = v;
  }
  return out;
}

/** Validates a model file. Throws an Error whose message says what is wrong. */
export function parseModel(json: unknown): ToffeeModel {
  if (!json || typeof json !== 'object') throw new Error('not a JSON object');
  const m = json as Record<string, unknown>;
  if (m.schema !== 'toffee-model/1') throw new Error('not a Toffee model file (schema should be "toffee-model/1")');
  const out: ToffeeModel = {
    schema: 'toffee-model/1',
    trainedAt: typeof m.trainedAt === 'string' ? m.trainedAt : '',
    configFingerprints: Array.isArray(m.configFingerprints) ? m.configFingerprints.filter((s): s is string => typeof s === 'string') : undefined,
  };
  if (m.gate != null) {
    const g = m.gate as Record<string, unknown>;
    if (!Array.isArray(g.features) || !g.features.every((f) => typeof f === 'string')) throw new Error('gate.features must be a list of names');
    const n = g.features.length;
    if (!isNumArray(g.mean, n) || !isNumArray(g.std, n) || !isNumArray(g.weights, n)) {
      throw new Error('gate.mean, gate.std and gate.weights must be numbers, one per feature');
    }
    if (typeof g.bias !== 'number' || !Number.isFinite(g.bias)) throw new Error('gate.bias must be a number');
    const threshold = typeof g.threshold === 'number' && g.threshold > 0 && g.threshold < 1 ? g.threshold : STUDY.defaultGateThreshold;
    out.gate = {
      features: g.features as string[],
      mean: g.mean,
      std: g.std,
      weights: g.weights,
      bias: g.bias,
      threshold,
      n: typeof g.n === 'number' ? g.n : undefined,
      metrics: g.metrics && typeof g.metrics === 'object' ? (g.metrics as GateModel['metrics']) : undefined,
    };
  }
  if (m.styles != null) {
    const s = m.styles as Record<string, unknown>;
    const byType: StyleModel['byType'] = {};
    if (s.byType && typeof s.byType === 'object') {
      for (const t of ['CLARIFY', 'RECAP'] as const) {
        const v = (s.byType as Record<string, unknown>)[t];
        if (v != null) byType[t] = parseScores(v, `styles.byType.${t}`);
      }
    }
    out.styles = { scores: parseScores(s.scores, 'styles.scores'), byType, n: typeof s.n === 'number' ? s.n : undefined };
  }
  if (!out.gate && !out.styles) throw new Error('the file contains neither a gate nor a style model');
  return out;
}

/** P(card is useful) from the logistic-regression gate. Features the model does not know are ignored;
 *  features the model expects but the vector lacks are treated as average (z = 0). */
export function gateProbability(g: GateModel, x: GateFeatures): number {
  let z = g.bias;
  const xs = x as Record<string, number>;
  g.features.forEach((name, i) => {
    const v = xs[name];
    if (typeof v !== 'number' || !Number.isFinite(v)) return;
    const sd = g.std[i] > 1e-9 ? g.std[i] : 1;
    z += g.weights[i] * ((v - g.mean[i]) / sd);
  });
  return sigmoid(z);
}

/** The highest-ranked style for this card type, or 'standard' when there is no style model. */
export function bestStyle(s: StyleModel | undefined, type: TriggerType): CardStyleId {
  if (!s) return 'standard';
  const scores = { standard: 0, ...s.scores, ...(s.byType?.[type] ?? {}) };
  let best: CardStyleId = 'standard';
  for (const id of CARD_STYLE_IDS) if ((scores[id] ?? -Infinity) > (scores[best] ?? 0)) best = id;
  return best;
}

export function describeModel(m: ToffeeModel): string {
  const parts: string[] = [];
  if (m.gate) {
    const auc = m.gate.metrics?.auc;
    parts.push(
      `gate trained on ${m.gate.n ?? '?'} rated cards${typeof auc === 'number' ? `, cross-validated AUC ${auc.toFixed(2)}` : ''}, threshold ${m.gate.threshold.toFixed(2)}`,
    );
  }
  if (m.styles) {
    const sc: StyleScores = { standard: 0, ...m.styles.scores };
    const order = CARD_STYLE_IDS.filter((id) => sc[id] !== undefined).sort((a, b) => sc[b]! - sc[a]!);
    parts.push(`style ranking from ${m.styles.n ?? '?'} comparisons: ${order.join(' > ')}`);
  }
  return parts.join('; ');
}
