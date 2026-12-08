// Study mode panel: participant and mode, trained-model loading, session download, and the
// post-session review (good-moment rating plus a blind A/B wording comparison per card).
import { configFingerprint, downloadText, type StudyCard, type StudyRecorder, type StudySession } from '../learning/StudyRecorder';
import { describeModel, parseModel, type ToffeeModel } from '../learning/CardGate';
import { alternativeStyle } from '../learning/styles';
import type { CardDraft, CardRating, CardStyleId, InterventionPayload, StudyMode } from '../types';

export interface AlternativeCard extends CardDraft {
  provider: string;
  degraded: boolean;
}

export interface StudyPanelDeps {
  recorder: StudyRecorder;
  previous: StudySession | null;
  store: { get(k: string): string | undefined; set(k: string, v: string): void };
  getModel(): ToffeeModel | null;
  setModel(m: ToffeeModel | null): void;
  generateAlternative(payload: InterventionPayload, style: CardStyleId): Promise<AlternativeCard>;
  /** Called when a rating or comparison is made during review (for the event log). */
  onReviewRating(cardId: string, rating: CardRating): void;
  onComparison(card: StudyCard): void;
}

interface AltState {
  status: 'loading' | 'ready' | 'skipped' | 'error';
  alt?: AlternativeCard;
  style: CardStyleId;
  shownOnLeft: boolean;
  message?: string;
}

const esc = (s: string) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]!);

function cardHtml(d: { title?: string; bullets?: string[]; terms?: { term: string; definition: string }[] }): string {
  const bullets = (d.bullets ?? []).map((b) => `<li>${esc(b)}</li>`).join('');
  const terms = d.terms?.length ? `<dl>${d.terms.map((t) => `<dt>${esc(t.term)}:</dt> <dd>${esc(t.definition)}</dd>`).join('')}</dl>` : '';
  return `<h4>${esc(d.title ?? '')}</h4><ul>${bullets}</ul>${terms}`;
}

export class StudyPanel {
  readonly root: HTMLElement;
  private reviewIndex = 0;
  private alts = new Map<string, AltState>();
  private downloadedCount = -1;
  private discardArmedUntil = 0;

  constructor(private readonly deps: StudyPanelDeps) {
    const t = document.createElement('template');
    t.innerHTML = `<section class="box study">
  <h2>4. Study mode (feedback data and learned card gate)</h2>
  <p class="muted">Rate each card with 👍 or 👎 while you watch (or press Y / N). After the talk, press <b>Review cards</b> to confirm each rating and compare two wordings, then download the session file for training. The file holds numbers and card text only, never video or face landmarks.</p>
  <div class="row">
    <label>Participant ID <input type="text" id="participant" placeholder="P01" style="width:90px" /></label>
    <label>Mode <select id="mode">
      <option value="collect">Collect: show every card and rate it</option>
      <option value="gate">Learned gate: hide cards predicted unhelpful</option>
    </select></label>
  </div>
  <div class="row">
    <button type="button" id="loadModel">Load trained model</button>
    <input type="file" id="modelFile" accept=".json,application/json" hidden />
    <button type="button" id="clearModel">Remove model</button>
    <span class="muted" id="modelStatus"></span>
  </div>
  <div class="row"><span class="muted" id="stats"></span></div>
  <div class="row">
    <button type="button" class="primary" id="reviewBtn">Review cards</button>
    <button type="button" id="downloadBtn">Download session data</button>
    <button type="button" id="newBtn">New session</button>
    <button type="button" id="prevBtn" hidden></button>
  </div>
  <div class="muted" id="studyMsg"></div>
  <div class="review" id="review" hidden></div>
</section>`;
    this.root = t.content.firstElementChild as HTMLElement;
    const { recorder, store, previous } = deps;

    const participant = this.q<HTMLInputElement>('#participant');
    participant.value = recorder.session.participant;
    participant.onchange = () => {
      const v = participant.value.trim();
      store.set('participant', v);
      recorder.setParticipant(v);
    };
    const mode = this.q<HTMLSelectElement>('#mode');
    mode.value = recorder.session.mode;
    mode.onchange = () => {
      store.set('studyMode', mode.value);
      recorder.setMode(mode.value as StudyMode);
      this.refresh();
    };

    const file = this.q<HTMLInputElement>('#modelFile');
    this.q<HTMLButtonElement>('#loadModel').onclick = () => file.click();
    file.onchange = async () => {
      const f = file.files?.[0];
      file.value = '';
      if (!f) return;
      try {
        const m = parseModel(JSON.parse(await f.text()));
        deps.setModel(m);
        this.msg(`Loaded ${f.name}.`);
      } catch (e) {
        this.msg(`Could not load ${f.name}: ${(e as Error).message}.`);
      }
      this.refresh();
    };
    this.q<HTMLButtonElement>('#clearModel').onclick = () => {
      deps.setModel(null);
      this.refresh();
    };

    this.q<HTMLButtonElement>('#downloadBtn').onclick = () => {
      downloadText(recorder.fileName(), recorder.toJSON());
      this.downloadedCount = recorder.session.cards.length;
      this.msg(`Saved ${recorder.fileName()} to your Downloads folder.`);
    };
    this.q<HTMLButtonElement>('#newBtn').onclick = () => {
      const unsaved = recorder.session.cards.length > 0 && this.downloadedCount !== recorder.session.cards.length;
      if (unsaved && Date.now() > this.discardArmedUntil) {
        this.discardArmedUntil = Date.now() + 6_000;
        this.msg(`This session has ${recorder.session.cards.length} trigger(s) that haven't been downloaded. Press New session again within 6 s to discard them.`);
        return;
      }
      recorder.newSession(participant.value.trim(), mode.value as StudyMode);
      this.alts.clear();
      this.reviewIndex = 0;
      this.downloadedCount = -1;
      this.q('#review').hidden = true;
      this.msg('Started a new session.');
    };
    const prev = this.q<HTMLButtonElement>('#prevBtn');
    if (previous && previous.cards.length) {
      prev.hidden = false;
      prev.textContent = `Download previous session (${previous.cards.length} triggers, ${new Date(previous.startedAt).toLocaleString()})`;
      prev.onclick = () => {
        const name = `toffee-${(previous.participant || 'anon').replace(/[^A-Za-z0-9_-]/g, '')}-previous-${previous.sessionId}.json`;
        downloadText(name, JSON.stringify(previous, null, 1));
        prev.hidden = true;
      };
    }
    this.q<HTMLButtonElement>('#reviewBtn').onclick = () => {
      const r = this.q('#review');
      r.hidden = !r.hidden;
      if (!r.hidden) this.renderReview();
    };

    recorder.onChange(() => this.refresh());
    this.refresh();
  }

  refresh(): void {
    const { recorder } = this.deps;
    const s = recorder.stats();
    this.q('#stats').textContent =
      `This session: ${s.triggers} trigger(s), ${s.shown} card(s) shown${s.hidden ? `, ${s.hidden} hidden by the gate` : ''}; ` +
      `rated ${s.rated} (👍 ${s.up} / 👎 ${s.down}); wordings compared ${s.compared}.`;
    const m = this.deps.getModel();
    const parts: string[] = [];
    if (m) {
      parts.push(`Model: ${describeModel(m)}.`);
      if (m.configFingerprints?.length && !m.configFingerprints.includes(configFingerprint())) {
        parts.push('Warning: it was trained with different sensing settings than the current ones.');
      }
    } else parts.push('No model loaded.');
    if (recorder.session.mode === 'gate' && !m?.gate) parts.push('Learned gate mode needs a model with a gate, so every card is shown for now.');
    this.q('#modelStatus').textContent = parts.join(' ');
  }

  // ---------- review ----------

  private renderReview(): void {
    const box = this.q('#review');
    const cards = this.deps.recorder.shownCards();
    if (!cards.length) {
      box.innerHTML = '<p class="muted">No cards were shown in this session yet.</p>';
      return;
    }
    this.reviewIndex = Math.max(0, Math.min(this.reviewIndex, cards.length - 1));
    const c = cards[this.reviewIndex];
    const at = this.fmt(c.firedAt - this.deps.recorder.session.startedAtMs);
    const kind = c.type === 'CLARIFY' ? 'Clarify' : 'Recap';
    const momentQ = c.manual
      ? '<p class="muted">You asked for this card yourself, so there is no timing question.</p>'
      : `<div class="row"><span>Was this a good moment for a card?</span>
           <button type="button" class="choice" data-rate="up" aria-pressed="${c.rating === 'up'}">Yes</button>
           <button type="button" class="choice" data-rate="down" aria-pressed="${c.rating === 'down'}">No</button></div>`;
    box.innerHTML = `<div class="row"><strong>Card ${this.reviewIndex + 1} of ${cards.length}</strong>
        <span class="muted">${kind} at ${at}${c.manual ? ' (asked for)' : ''}</span></div>
      ${momentQ}
      <div class="row"><span>Which wording would help you more?</span>
        <span class="muted">(order is random and the styles are hidden)</span></div>
      <div id="ab"></div>
      <div class="row">
        <button type="button" id="prevCard">Previous</button>
        <button type="button" id="nextCard">Next</button>
        <button type="button" id="closeReview">Close review</button>
      </div>`;
    box.querySelectorAll<HTMLButtonElement>('button[data-rate]').forEach((b) => {
      b.onclick = () => {
        const rating = b.dataset.rate as CardRating;
        this.deps.recorder.rate(c.cardId!, rating, 'review');
        this.deps.onReviewRating(c.cardId!, rating);
        this.renderReview();
        this.maybeAdvance(c);
      };
    });
    this.q<HTMLButtonElement>('#prevCard').onclick = () => {
      this.reviewIndex--;
      this.renderReview();
    };
    this.q<HTMLButtonElement>('#nextCard').onclick = () => {
      this.reviewIndex++;
      this.renderReview();
    };
    this.q<HTMLButtonElement>('#closeReview').onclick = () => (box.hidden = true);
    this.q<HTMLButtonElement>('#prevCard').disabled = this.reviewIndex === 0;
    this.q<HTMLButtonElement>('#nextCard').disabled = this.reviewIndex >= cards.length - 1;
    this.renderAB(c);
  }

  private renderAB(c: StudyCard): void {
    const ab = this.q('#ab');
    const shown = { title: c.title, bullets: c.bullets, terms: c.terms };
    if (c.comparison) {
      const cmp = c.comparison;
      const alt = { title: cmp.altTitle, bullets: cmp.altBullets, terms: cmp.altTerms };
      const [l, r] = cmp.shownOnLeft ? [shown, alt] : [alt, shown];
      const pick = cmp.winner === 'tie' ? 'tie' : (cmp.winner === 'shown') === cmp.shownOnLeft ? 'left' : 'right';
      ab.innerHTML = this.abHtml(cardHtml(l), cardHtml(r), pick);
      this.wireAB(c, cmp.alternative, cmp.shownOnLeft, { title: cmp.altTitle, bullets: cmp.altBullets, terms: cmp.altTerms, provider: cmp.altProvider, degraded: false });
      return;
    }
    if (c.degraded) {
      ab.innerHTML = '<p class="muted">Skipped: this card came from the offline fallback, so there is no LLM wording to compare.</p>';
      return;
    }
    let st = this.alts.get(c.cardId!);
    if (!st || st.status === 'error') {
      st = { status: 'loading', style: alternativeStyle(c.style), shownOnLeft: Math.random() < 0.5 };
      this.alts.set(c.cardId!, st);
      const mine = st;
      this.deps
        .generateAlternative(c.payload, st.style)
        .then((alt) => {
          mine.alt = alt;
          mine.status = alt.degraded ? 'skipped' : 'ready';
          if (alt.degraded) mine.message = 'Skipped: the LLM was unavailable, so the alternative came from the offline fallback.';
        })
        .catch((e: Error) => {
          mine.status = 'error';
          mine.message = `Could not write an alternative: ${e.message}`;
        })
        .finally(() => {
          const cur = this.deps.recorder.shownCards()[this.reviewIndex];
          if (cur?.cardId === c.cardId && !this.q('#review').hidden) this.renderAB(c);
        });
    }
    if (st.status === 'loading') {
      ab.innerHTML = '<p class="muted">Writing an alternative version…</p>';
      return;
    }
    if (st.status !== 'ready' || !st.alt) {
      ab.innerHTML = `<p class="muted">${esc(st.message ?? 'Skipped.')}</p>${st.status === 'error' ? '<button type="button" id="retryAlt">Try again</button>' : ''}`;
      const retry = ab.querySelector<HTMLButtonElement>('#retryAlt');
      if (retry) retry.onclick = () => this.renderAB(c);
      return;
    }
    const [l, r] = st.shownOnLeft ? [shown, st.alt] : [st.alt, shown];
    ab.innerHTML = this.abHtml(cardHtml(l), cardHtml(r), null);
    this.wireAB(c, st.style, st.shownOnLeft, st.alt);
  }

  private abHtml(left: string, right: string, pick: 'left' | 'right' | 'tie' | null): string {
    return `<div class="ab"><div class="opt ${pick === 'left' ? 'picked' : ''}">${left}</div><div class="opt ${pick === 'right' ? 'picked' : ''}">${right}</div></div>
      <div class="row">
        <button type="button" class="choice" data-pick="left" aria-pressed="${pick === 'left'}">Left is better</button>
        <button type="button" class="choice" data-pick="tie" aria-pressed="${pick === 'tie'}">About the same</button>
        <button type="button" class="choice" data-pick="right" aria-pressed="${pick === 'right'}">Right is better</button>
      </div>`;
  }

  private wireAB(c: StudyCard, style: CardStyleId, shownOnLeft: boolean, alt: AlternativeCard): void {
    this.q('#ab')
      .querySelectorAll<HTMLButtonElement>('button[data-pick]')
      .forEach((b) => {
        b.onclick = () => {
          const pick = b.dataset.pick as 'left' | 'right' | 'tie';
          const winner = pick === 'tie' ? 'tie' : (pick === 'left') === shownOnLeft ? 'shown' : 'alternative';
          this.deps.recorder.compare(c.cardId!, {
            alternative: style,
            altTitle: alt.title,
            altBullets: alt.bullets,
            altTerms: alt.terms,
            altProvider: alt.provider,
            shownOnLeft,
            winner,
            decidedAt: new Date().toISOString(),
          });
          this.deps.onComparison(c);
          this.renderReview();
          this.maybeAdvance(c);
        };
      });
  }

  /** Move on once both questions for this card are answered. */
  private maybeAdvance(c: StudyCard): void {
    const done = (c.manual || c.rating) && (c.comparison || c.degraded);
    const cards = this.deps.recorder.shownCards();
    if (done && this.reviewIndex < cards.length - 1) {
      this.reviewIndex++;
      setTimeout(() => this.renderReview(), 250);
    } else if (done) this.msg('All cards reviewed. Press Download session data to save the file.');
  }

  private fmt(ms: number): string {
    const s = Math.max(0, Math.round(ms / 1000));
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
  }

  private msg(text: string): void {
    this.q('#studyMsg').textContent = text;
  }

  private q<T extends HTMLElement = HTMLElement>(sel: string): T {
    return this.root.querySelector(sel) as T;
  }
}
