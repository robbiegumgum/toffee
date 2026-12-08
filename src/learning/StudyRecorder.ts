// Records one study session: every trigger with its feature vector, the card shown, live and
// review ratings, and wording comparisons. Exported as JSON for training/train_toffee.py.
// Stored only in this browser (localStorage) until the user downloads it.
import { ATTENTION, CALIBRATION, CONFUSION, DRIFT, SENSING, TRIGGERS } from '../config';
import type {
  Baseline,
  CardRating,
  CardStyleId,
  DismissHow,
  HelpCard,
  InterventionPayload,
  StudyMode,
  TermDefinition,
  TriggerDecision,
  TriggerType,
} from '../types';
import type { GateFeatures } from './features';

export const SESSION_SCHEMA = 'toffee-session/1';
const STORAGE_KEY = 'toffee.study.session';

export interface StyleComparison {
  alternative: CardStyleId;
  altTitle: string;
  altBullets: string[];
  altTerms?: TermDefinition[];
  altProvider: string;
  /** Whether the card that was shown live appeared on the left in the blind comparison. */
  shownOnLeft: boolean;
  winner: 'shown' | 'alternative' | 'tie';
  decidedAt: string;
}

export interface StudyCard {
  triggerId: string;
  cardId: string | null;
  type: TriggerType;
  manual: boolean;
  firedAt: number;
  /** Study mode when the trigger fired. Training uses 'collect' cards; 'gate' cards were pre-filtered. */
  mode: StudyMode;
  features: GateFeatures;
  /** Gate probability that the card is useful (null when no gate model was loaded or the trigger was manual). */
  gateP: number | null;
  /** False when the learned gate hid this trigger. */
  shown: boolean;
  style: CardStyleId;
  title?: string;
  bullets?: string[];
  terms?: TermDefinition[];
  provider?: string;
  degraded?: boolean;
  shownAt?: number;
  dismissed?: DismissHow;
  visibleMs?: number;
  rating?: CardRating;
  ratingSource?: 'live' | 'review';
  comparison?: StyleComparison;
  /** Context the card was written from, so an alternative wording can be generated during review. */
  payload: InterventionPayload;
}

export interface StudySession {
  schema: typeof SESSION_SCHEMA;
  sessionId: string;
  participant: string;
  startedAt: string;
  /** Session clock (ms) when this session began. */
  startedAtMs: number;
  mode: StudyMode;
  configFingerprint: string;
  baseline: Baseline | null;
  cards: StudyCard[];
}

/** FNV-1a hash of the sensing and trigger settings, so sessions recorded with different thresholds can be told apart. */
export function configFingerprint(): string {
  const s = JSON.stringify({ SENSING, CALIBRATION, ATTENTION, CONFUSION, DRIFT, TRIGGERS });
  let h = 0x811c9dc5;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h.toString(16).padStart(8, '0');
}

const randomId = () => Math.random().toString(36).slice(2, 10);

export class StudyRecorder {
  session: StudySession;
  private listeners = new Set<() => void>();

  constructor(
    participant: string,
    mode: StudyMode,
    private readonly now: () => number,
    private readonly storage: Pick<Storage, 'getItem' | 'setItem' | 'removeItem'> | null = safeStorage(),
  ) {
    this.session = this.fresh(participant, mode);
  }

  /** The session saved in this browser by an earlier visit, if any. */
  static loadSaved(storage: Pick<Storage, 'getItem'> | null = safeStorage()): StudySession | null {
    try {
      const raw = storage?.getItem(STORAGE_KEY);
      if (!raw) return null;
      const s = JSON.parse(raw) as StudySession;
      return s && s.schema === SESSION_SCHEMA && Array.isArray(s.cards) ? s : null;
    } catch {
      return null;
    }
  }

  onChange(l: () => void): () => void {
    this.listeners.add(l);
    return () => this.listeners.delete(l);
  }

  newSession(participant: string, mode: StudyMode): void {
    this.session = this.fresh(participant, mode);
    this.changed();
  }

  setParticipant(p: string): void {
    this.session.participant = p;
    this.changed();
  }

  setMode(m: StudyMode): void {
    this.session.mode = m;
    this.changed();
  }

  setBaseline(b: Baseline): void {
    this.session.baseline = b;
    this.changed();
  }

  addTrigger(d: TriggerDecision, payload: InterventionPayload, features: GateFeatures, gateP: number | null, shown: boolean, style: CardStyleId): StudyCard {
    const c: StudyCard = {
      triggerId: payload.triggerId,
      cardId: null,
      type: d.type,
      manual: d.manual,
      firedAt: d.firedAt,
      mode: this.session.mode,
      features,
      gateP,
      shown,
      style,
      payload,
    };
    this.session.cards.push(c);
    this.changed();
    return c;
  }

  /** Attach the generated card to its trigger. For a regenerated recap, `replaces` names the card it supersedes. */
  attachCard(card: HelpCard, replaces?: string): void {
    const c = replaces ? this.byCard(replaces) : this.session.cards.find((x) => x.triggerId === card.triggerId);
    if (!c) return;
    c.cardId = card.cardId;
    c.title = card.title;
    c.bullets = card.bullets;
    c.terms = card.terms;
    c.provider = card.provider;
    c.degraded = card.degraded;
    this.changed();
  }

  markShown(cardId: string, t: number): void {
    const c = this.byCard(cardId);
    if (!c || c.shownAt !== undefined) return;
    c.shownAt = t;
    this.changed();
  }

  dismissed(cardId: string, how: DismissHow, t: number): void {
    const c = this.byCard(cardId);
    if (!c || c.dismissed) return;
    c.dismissed = how;
    if (c.shownAt !== undefined) c.visibleMs = Math.round(t - c.shownAt);
    this.changed();
  }

  rate(cardId: string, rating: CardRating, source: 'live' | 'review'): boolean {
    const c = this.byCard(cardId);
    if (!c) return false;
    c.rating = rating;
    c.ratingSource = source;
    this.changed();
    return true;
  }

  compare(cardId: string, comparison: StyleComparison): void {
    const c = this.byCard(cardId);
    if (!c) return;
    c.comparison = comparison;
    this.changed();
  }

  byCard(cardId: string): StudyCard | undefined {
    return this.session.cards.find((x) => x.cardId === cardId);
  }

  /** Cards that were actually shown, in order: the ones to review. */
  shownCards(): StudyCard[] {
    return this.session.cards.filter((c) => c.shown && c.cardId);
  }

  stats(): { triggers: number; shown: number; hidden: number; rated: number; up: number; down: number; compared: number } {
    const cs = this.session.cards;
    return {
      triggers: cs.length,
      shown: cs.filter((c) => c.shown).length,
      hidden: cs.filter((c) => !c.shown).length,
      rated: cs.filter((c) => c.rating).length,
      up: cs.filter((c) => c.rating === 'up').length,
      down: cs.filter((c) => c.rating === 'down').length,
      compared: cs.filter((c) => c.comparison).length,
    };
  }

  toJSON(): string {
    return JSON.stringify(this.session, null, 1);
  }

  fileName(): string {
    const d = new Date(this.session.startedAt);
    const pad = (n: number) => String(n).padStart(2, '0');
    const stamp = `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-${pad(d.getHours())}${pad(d.getMinutes())}`;
    const who = (this.session.participant || 'anon').replace(/[^A-Za-z0-9_-]/g, '');
    return `toffee-${who}-${stamp}.json`;
  }

  private fresh(participant: string, mode: StudyMode): StudySession {
    return {
      schema: SESSION_SCHEMA,
      sessionId: randomId(),
      participant,
      startedAt: new Date().toISOString(),
      startedAtMs: this.now(),
      mode,
      configFingerprint: configFingerprint(),
      baseline: null,
      cards: [],
    };
  }

  private changed(): void {
    try {
      this.storage?.setItem(STORAGE_KEY, JSON.stringify(this.session));
    } catch {
      /* storage full or unavailable: the in-memory copy still works */
    }
    this.listeners.forEach((l) => l());
  }
}

function safeStorage(): Storage | null {
  try {
    return typeof localStorage === 'undefined' ? null : localStorage;
  } catch {
    return null;
  }
}

/** Trigger a browser download of a text file. */
export function downloadText(name: string, text: string, doc: Document = document): void {
  const a = doc.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], { type: 'application/json' }));
  a.download = name;
  doc.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 5_000);
}
