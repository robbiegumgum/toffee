// Minimal, dismissible help-card UI. Renders into the main page or the always-on-top PiP window.
import { CARD_LIMITS } from '../config';
import type { CardRating, DismissHow, HelpCard } from '../types';

const CARD_CSS = `
.toffee-cards { position: fixed; right: 12px; bottom: 12px; display: flex; flex-direction: column; gap: 8px; width: min(360px, calc(100vw - 24px)); z-index: 9999; font-family: system-ui, sans-serif; }
.toffee-pip .toffee-cards { position: static; width: auto; padding: 8px; }
.tcard { background: var(--card-bg, #fffdf8); color: var(--fg, #1d1b18); border: 1px solid var(--card-line, #e8dcc6); border-left: 4px solid var(--conf, #c2410c); border-radius: 10px; padding: 10px 12px; box-shadow: 0 4px 16px rgba(0,0,0,.12); transition: opacity .4s; font-size: 14px; line-height: 1.35; }
.tcard.recap { border-left-color: var(--drift, #1d4ed8); }
.tcard.fading { opacity: 0; }
.tcard header { display: flex; justify-content: space-between; gap: 8px; align-items: baseline; }
.tcard .kind { font-size: 11px; letter-spacing: .04em; text-transform: uppercase; color: var(--muted, #6b665e); }
.tcard h4 { margin: 2px 0 6px; font-size: 15px; }
.tcard ul { margin: 0; padding-left: 18px; }
.tcard dl { margin: 6px 0 0; font-size: 13px; }
.tcard dt { font-weight: 600; display: inline; }
.tcard dd { display: inline; margin: 0; }
.tcard dd::after { content: ''; display: block; }
.tcard .meta { margin-top: 6px; font-size: 11px; color: var(--muted, #6b665e); }
.tcard button { font: inherit; font-size: 12px; padding: 2px 8px; border-radius: 6px; border: 1px solid var(--card-line, #ccc); background: transparent; color: inherit; cursor: pointer; }
.tcard .actions { display: flex; gap: 4px; }
.tcard button.fb[aria-pressed='true'] { background: var(--card-line, #e8dcc6); }
`;

export class CardView {
  private doc: Document = document;
  private container!: HTMLElement;
  private timers = new Map<string, { remaining: number; started: number; handle: number | null }>();
  onDismiss?: (cardId: string, how: DismissHow) => void;
  onRendered?: (cardId: string) => void;
  /** Thumbs up / down on a card ("was this a useful moment for a card?"). */
  onFeedback?: (cardId: string, rating: CardRating) => void;

  constructor() {
    this.mount(document);
  }

  /** Move the card stack into another document (e.g. Document PiP), keeping visible cards. */
  mount(doc: Document): void {
    const old = this.container;
    this.doc = doc;
    if (!doc.getElementById('toffee-card-css')) {
      const st = doc.createElement('style');
      st.id = 'toffee-card-css';
      st.textContent = CARD_CSS;
      doc.head.append(st);
    }
    this.container = doc.createElement('div');
    this.container.className = 'toffee-cards';
    this.container.setAttribute('aria-live', 'polite');
    doc.body.append(this.container);
    if (old) {
      while (old.firstChild) this.container.append(old.firstChild);
      old.remove();
    }
  }

  show(card: HelpCard): void {
    const d = this.doc;
    const el = d.createElement('article');
    el.className = `tcard ${card.type.toLowerCase()}`;
    el.dataset.id = card.cardId;
    const header = d.createElement('header');
    const kind = d.createElement('span');
    kind.className = 'kind';
    kind.textContent = card.type === 'CLARIFY' ? 'Clarify' : 'Recap';
    const actions = d.createElement('div');
    actions.className = 'actions';
    const fb = (rating: CardRating, label: string, title: string) => {
      const b = d.createElement('button');
      b.type = 'button';
      b.className = 'fb';
      b.dataset.rating = rating;
      b.textContent = label;
      b.title = title;
      b.setAttribute('aria-label', title);
      b.setAttribute('aria-pressed', 'false');
      b.onclick = () => this.feedback(card.cardId, rating);
      return b;
    };
    const btn = d.createElement('button');
    btn.type = 'button';
    btn.textContent = 'Dismiss';
    btn.onclick = () => this.remove(card.cardId, 'button');
    actions.append(fb('up', '👍', 'Useful moment for a card (Y)'), fb('down', '👎', 'Not useful: hide it (N)'), btn);
    header.append(kind, actions);
    const h = d.createElement('h4');
    h.textContent = card.title;
    const ul = d.createElement('ul');
    for (const b of card.bullets) {
      const li = d.createElement('li');
      li.textContent = b;
      ul.append(li);
    }
    el.append(header, h, ul);
    if (card.terms?.length) {
      const dl = d.createElement('dl');
      for (const t of card.terms) {
        const dt = d.createElement('dt');
        dt.textContent = `${t.term}: `;
        const dd = d.createElement('dd');
        dd.textContent = t.definition;
        dl.append(dt, dd);
      }
      el.append(dl);
    }
    const meta = d.createElement('div');
    meta.className = 'meta';
    meta.textContent = `${card.degraded ? 'offline summary' : card.provider} · ${Math.round(card.latency.triggerToRequestMs + card.latency.requestToResponseMs)} ms`;
    el.append(meta);

    el.addEventListener('mouseenter', () => this.pause(card.cardId));
    el.addEventListener('mouseleave', () => this.resume(card.cardId));
    this.container.prepend(el);
    // Keep at most two visible cards; older ones are dismissed (fading cards don't count).
    const live = [...this.container.querySelectorAll<HTMLElement>('.tcard:not(.fading)')];
    for (const old of live.slice(2)) this.remove(old.dataset.id!, 'timeout');
    this.timers.set(card.cardId, { remaining: CARD_LIMITS.fadeMs, started: performance.now(), handle: null });
    this.resume(card.cardId);
    this.onRendered?.(card.cardId);
  }

  private pause(id: string): void {
    const t = this.timers.get(id);
    if (!t || t.handle === null) return;
    clearTimeout(t.handle);
    t.handle = null;
    t.remaining -= performance.now() - t.started;
  }

  private resume(id: string): void {
    const t = this.timers.get(id);
    if (!t || t.handle !== null) return;
    t.started = performance.now();
    t.handle = window.setTimeout(() => this.remove(id, 'timeout'), Math.max(0, t.remaining));
  }

  /** Record a rating for a visible card. Thumbs down also removes it. */
  feedback(id: string, rating: CardRating): boolean {
    const el = this.container.querySelector<HTMLElement>(`[data-id="${id}"]:not(.fading)`);
    if (!el) return false;
    el.querySelectorAll<HTMLElement>('button.fb').forEach((b) => b.setAttribute('aria-pressed', String(b.dataset.rating === rating)));
    this.onFeedback?.(id, rating);
    if (rating === 'down') this.remove(id, 'feedback');
    return true;
  }

  /** The most recently shown card that is still visible. */
  newestId(): string | null {
    return this.container.querySelector<HTMLElement>('.tcard:not(.fading)')?.dataset.id ?? null;
  }

  remove(id: string, how: DismissHow): void {
    const t = this.timers.get(id);
    if (t?.handle) clearTimeout(t.handle);
    this.timers.delete(id);
    const el = this.container.querySelector<HTMLElement>(`[data-id="${id}"]`);
    if (!el) return;
    el.classList.add('fading');
    setTimeout(() => el.remove(), 400);
    this.onDismiss?.(id, how);
  }
}
