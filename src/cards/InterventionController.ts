// Trigger → context payload → (learned gate) → LLM chain → validated card → display, with latency metrics and logging.
import { TRIGGERS } from '../config';
import type { ProviderChain } from '../llm/providers';
import type { EventLog } from '../log/EventLog';
import type { CardStyleId, ContextStrategy, HelpCard, InterventionPayload, SensingTelemetryFrame, TriggerDecision } from '../types';
import { newId } from '../util/math';
import type { CardView } from './CardView';

/** Optional study hooks (src/learning). Without them the controller shows every card in the standard style. */
export interface InterventionHooks {
  /** Decide whether this trigger gets a card, and in which writing style. Not called for regenerated recaps. */
  beforeGenerate?(d: TriggerDecision, payload: InterventionPayload): { show: boolean; style: CardStyleId };
  /** A card was generated. `replaces` is set when a held recap was regenerated over a longer absence. */
  onCard?(card: HelpCard, payload: InterventionPayload, replaces?: string): void;
  /** A card became visible. */
  onShown?(cardId: string, t: number): void;
}

export class InterventionController {
  private pending: { card: HelpCard; decision: TriggerDecision; style: CardStyleId }[] = [];
  private renderStart = new Map<string, number>();

  constructor(
    private readonly context: ContextStrategy,
    private readonly chain: ProviderChain,
    private readonly view: CardView,
    private readonly log: EventLog,
    private readonly now: () => number,
    private readonly hooks: InterventionHooks = {},
  ) {
    view.onDismiss = (cardId, how) => this.log.push({ kind: 'card_dismissed', t: this.now(), cardId, how });
    view.onRendered = (cardId) => {
      const t0 = this.renderStart.get(cardId);
      const card = this.log.ofKind('card').find((e) => e.card.cardId === cardId)?.card;
      if (card && t0 !== undefined) card.latency.triggerToRenderMs = this.now() - t0;
      this.renderStart.delete(cardId);
      this.hooks.onShown?.(cardId, this.now());
    };
  }

  /** Returns the card, or null when the learned gate decided not to show one. */
  async handle(d: TriggerDecision, replaces?: string, replaceStyle?: CardStyleId): Promise<HelpCard | null> {
    const triggerId = newId('trg');
    const payload = this.context.buildPayload(d, triggerId);
    this.log.push({ kind: 'trigger', t: this.now(), payload });
    let style: CardStyleId = replaceStyle ?? 'standard';
    if (!replaces && this.hooks.beforeGenerate) {
      const g = this.hooks.beforeGenerate(d, payload);
      style = g.style;
      if (!g.show) return null; // hidden by the gate: no LLM call is made
    }
    payload.style = style;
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
    this.hooks.onCard?.(card, payload, replaces);
    this.renderStart.set(card.cardId, d.firedAt);
    if (d.holdUntilReturn) this.pending.push({ card, decision: d, style });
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
      for (const { card, decision, style } of this.pending.splice(0)) {
        // Show the pre-generated card instantly; if much more was missed since it was made,
        // regenerate over the full absence and replace it when ready.
        this.view.show(card);
        const now = this.now();
        if (now - decision.windowEnd > 20_000) {
          void this.handle(
            { ...decision, holdUntilReturn: false, firedAt: now, windowEnd: now, driftDurationMs: now - decision.windowStart },
            card.cardId,
            style,
          );
        }
      }
    }
  }
}
