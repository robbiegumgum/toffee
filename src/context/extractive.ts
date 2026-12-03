// Local, deterministic text tools: sentence splitting, TF-IDF retrieval, key sentences, jargon candidates.
// Used for retrieval, for the rolling summary when the LLM is unavailable, and by the extractive card tier.

const STOP = new Set(
  `a about above after again against all am an and any are as at be because been before being below between both but by
can could did do does doing down during each few for from further had has have having he her here hers herself him himself
his how i if in into is it its itself just let me more most my myself no nor not now of off on once only or other our ours
ourselves out over own same she should so some such than that the their theirs them themselves then there these they this
those through to too under until up very was we were what when where which while who whom why will with would you your yours
yourself yourselves okay ok yeah um uh like really actually basically right so well also get got going gonna wanna kind sort
thing things way lot lots one two first second next mean know think see say said thats it's that's we're you're i'm there's
let's don't can't won't isn't aren't`.split(/\s+/),
);

export const tokenize = (s: string): string[] =>
  (s.toLowerCase().match(/[a-z][a-z0-9'-]*/g) ?? []).filter((w) => w.length > 2 && !STOP.has(w));

export function splitSentences(text: string): string[] {
  return (text.replace(/\s+/g, ' ').match(/[^.!?]+[.!?]+|[^.!?]+$/g) ?? [])
    .map((s) => s.trim())
    .filter((s) => s.split(/\s+/).length >= 3);
}

/** Chunk text into ~n-word passages (for retrieval when STT gives no sentence punctuation). */
export function chunkWords(text: string, n: number): string[] {
  const w = text.trim().split(/\s+/).filter(Boolean);
  const out: string[] = [];
  for (let i = 0; i < w.length; i += n) out.push(w.slice(i, i + n).join(' '));
  return out;
}

type Vec = Map<string, number>;

export class TfIdf {
  private df = new Map<string, number>();
  private n = 0;
  constructor(docs: string[]) {
    for (const d of docs) this.addDoc(d);
  }
  addDoc(d: string): void {
    this.n++;
    for (const t of new Set(tokenize(d))) this.df.set(t, (this.df.get(t) ?? 0) + 1);
  }
  idf(t: string): number {
    return Math.log((1 + this.n) / (1 + (this.df.get(t) ?? 0))) + 1;
  }
  vector(text: string): Vec {
    const tf = new Map<string, number>();
    for (const t of tokenize(text)) tf.set(t, (tf.get(t) ?? 0) + 1);
    const v: Vec = new Map();
    for (const [t, c] of tf) v.set(t, (1 + Math.log(c)) * this.idf(t));
    return v;
  }
}

export function cosine(a: Vec, b: Vec): number {
  let dot = 0, na = 0, nb = 0;
  for (const [, x] of a) na += x * x;
  for (const [, y] of b) nb += y * y;
  for (const [t, x] of a) dot += x * (b.get(t) ?? 0);
  return na && nb ? dot / Math.sqrt(na * nb) : 0;
}

/** Top-k passages most similar to the query. */
export function retrieve(query: string, passages: string[], k: number, minScore = 0.08): string[] {
  if (!passages.length || !query.trim()) return [];
  const tf = new TfIdf([...passages, query]);
  const q = tf.vector(query);
  return passages
    .map((p, i) => ({ p, i, s: cosine(q, tf.vector(p)) }))
    .filter((x) => x.s >= minScore)
    .sort((a, b) => b.s - a.s)
    .slice(0, k)
    .sort((a, b) => a.i - b.i)
    .map((x) => x.p);
}

/**
 * Key sentences by centrality (sum of TF-IDF weights normalised by length, plus a small recency bonus),
 * returned in original order.
 */
export function keySentences(text: string, k: number, recencyBonus = 0.15): string[] {
  const sents = splitSentences(text);
  const pool = sents.length >= 2 ? sents : chunkWords(text, 18);
  if (pool.length <= k) return pool;
  const tf = new TfIdf(pool);
  const all = tf.vector(pool.join(' '));
  const scored = pool.map((s, i) => {
    const v = tf.vector(s);
    let sc = 0;
    for (const [t, w] of v) sc += w * (all.get(t) ?? 0);
    sc /= Math.sqrt(tokenize(s).length + 1);
    sc *= 1 + recencyBonus * (i / Math.max(1, pool.length - 1));
    return { s, i, sc };
  });
  return scored
    .sort((a, b) => b.sc - a.sc)
    .slice(0, k)
    .sort((a, b) => a.i - b.i)
    .map((x) => x.s);
}

/** Candidate jargon: rare, long or capitalised/acronym tokens and frequent bigrams in the slice. */
export function jargonCandidates(slice: string, background: string, k: number): string[] {
  const tf = new TfIdf(splitSentences(background).concat(splitSentences(slice)));
  const words = slice.match(/[A-Za-z][A-Za-z0-9-]+/g) ?? [];
  const score = new Map<string, number>();
  for (const w of words) {
    const lw = w.toLowerCase();
    if (STOP.has(lw) || lw.length < 4) continue;
    const acronym = /^[A-Z]{2,6}s?$/.test(w);
    const key = acronym ? w : lw.replace(/(?<=\w{3})s$/, ''); // merge simple plurals
    const s = tf.idf(lw) * (lw.length >= 9 ? 1.4 : 1) * (acronym ? 1.6 : 1);
    score.set(key, Math.max(score.get(key) ?? 0, s));
  }
  return [...score.entries()].sort((a, b) => b[1] - a[1]).slice(0, k).map(([w]) => w);
}

/** The sentence in `text` that best explains `term` (contains it, prefers definitional cues). */
export function definitionalSentence(term: string, text: string, requireCue = false): string | null {
  const re = new RegExp(`\\b${term.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\b`, 'i');
  const cues = /\b(is|are|means|refers to|called|defined as|known as|which is|i\.e\.)\b/i;
  const hits = splitSentences(text).filter((s) => re.test(s));
  if (!hits.length) return null;
  return hits.find((s) => cues.test(s)) ?? (requireCue ? null : hits[0]);
}
