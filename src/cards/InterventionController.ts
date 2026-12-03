// Trigger → context payload → LLM chain → validated card → display, with latency metrics and logging.
import { TRIGGERS } from '../config';
import type { ProviderChain } from '../llm/providers';
import type { EventLog } from '../log/EventLog';
import type { ContextStrategy, HelpCard, SensingTelemetryFrame, TriggerDecision } from '../types';
import { newId } from '../util/math';
import type { CardView } from './CardView';

export class InterventionController {
  private pending: { card: HelpCard; decision: TriggerDecision }[] = [];
  private renderStart = new Map<string, number>();

  constructor(
    private readonly context: ContextStrategy,
    private readonly chain: ProviderChain,
    private readonly view: CardView,
    private readonly log: EventLog,
    private readonly now: () => number,
  ) {
    view.onDismiss = (cardId, how) => this.log.push({ kind: 'card_dismissed', t: this.now(), cardId, how });
    view.onRendered = (cardId) => {
      const t0 = this.renderStart.get(cardId);
      const card = this.log.ofKind('card').find((e) => e.card.cardId === cardId)?.card;
      if (card && t0 !== undefined) card.latency.triggerToRenderMs = this.now() - t0;
      this.renderStart.delete(cardId);
    };
  }

  async handle(d: TriggerDecision, replaces?: string): Promise<HelpCard> {
    const triggerId = newId('trg');
    const payload = this.context.buildPayload(d, triggerId);
    this.log.push({ kind: 'trigger', t: this.now(), payload });
    const tReq = this.now();
    const out = await this.chain.generate({ kind: 'card', payload });
    const tRes = this.now();
    const draft = out.result.card!;
    const card: HelpCard = {
      cardId: newId('card'),
      triggerId,
      type: d.type,
      title: draft.title,
      bullets: draft.bullets,
      terms: draft.terms?.length ? draft.terms : undefined,
      sourceSnippet: payload.transcriptSlice.slice(-280),
      provider: out.result.provider,
      degraded: out.degraded,
      latency: { triggerToRequestMs: tReq - d.firedAt, requestToResponseMs: tRes - tReq },
      createdAt: tRes,
    };
    this.log.push({ kind: 'card', t: tRes, card });
    this.renderStart.set(card.cardId, d.firedAt);
    if (d.holdUntilReturn) this.pending.push({ card, decision: d });
    else {
      if (replaces) this.view.remove(replaces, 'timeout');
      this.view.show(card);
    }
    return card;
  }

  /** Release held RECAP cards once the user is back (attending and drift low). */
  onFrame(f: SensingTelemetryFrame): void {
    if (!this.pending.length) return;
    if (f.attentionOnScreen && f.driftScore < TRIGGERS.driftOnset) {
      for (const { card, decision } of this.pending.splice(0)) {
        // Show the pre-generated card instantly; if much more was missed since it was made,
        // regenerate over the full absence and replace it when ready.
        this.view.show(card);
        const now = this.now();
        if (now - decision.windowEnd > 20_000) {
          void this.handle(
            { ...decision, holdUntilReturn: false, firedAt: now, windowEnd: now, driftDurationMs: now - decision.windowStart },
            card.cardId,
          );
        }
      }
    }
  }
}
