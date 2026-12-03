// Engine state machine and trigger rules (ARCHITECTURE.md §6.6). Pure and timestamp-driven.
import { TRIGGERS } from '../config';
import type { EngineState, TriggerDecision, TriggerType } from '../types';

export interface PolicyInput {
  t: number;
  confusion: number;
  drift: number;
  attending: boolean;
  /** Words available in the CLARIFY context window; supplied by the context manager. */
  clarifyWords: number;
}

interface DriftEpisode {
  onset: number;
  highSince: number | null;
  confirmed: boolean;
  earlyFired: boolean;
  attendSince: number | null;
}

export class TriggerPolicy {
  state: EngineState = 'CALIBRATING';
  private cooldownUntil = 0;
  private lastFired: Record<TriggerType, number> = { CLARIFY: -Infinity, RECAP: -Infinity };
  private lastManual: Record<TriggerType, number> = { CLARIFY: -Infinity, RECAP: -Infinity };
  private clarifyArmed = true;
  private confHistory: { t: number; high: boolean }[] = [];
  private episode: DriftEpisode | null = null;

  beginCalibration(): void {
    this.state = 'CALIBRATING';
  }

  activate(): void {
    this.state = 'ACTIVE';
  }

  /** Evaluate automatic rules for one frame. Returns at most one decision. */
  step(i: PolicyInput): TriggerDecision | null {
    if (this.state === 'CALIBRATING') return null;
    if (this.state === 'COOLDOWN' && i.t >= this.cooldownUntil) this.state = 'ACTIVE';

    // Track sustained confusion over the last clarifySustainMs.
    this.confHistory.push({ t: i.t, high: i.confusion >= TRIGGERS.clarifyHigh && i.attending });
    const w0 = i.t - TRIGGERS.clarifySustainMs;
    while (this.confHistory.length && this.confHistory[0].t < w0) this.confHistory.shift();
    if (i.confusion < TRIGGERS.clarifyRearm) this.clarifyArmed = true;

    const recap = this.stepDrift(i);
    if (recap) return recap;

    if (this.state !== 'ACTIVE' || !this.clarifyArmed) return null;
    if (i.t - this.lastFired.CLARIFY < TRIGGERS.clarifyCooldownMs) return null;
    if (!this.confHistory.length || i.t - this.confHistory[0].t < TRIGGERS.clarifySustainMs * 0.95) return null;
    const frac = this.sustainedFraction(i.t);
    if (frac >= TRIGGERS.clarifySustainFraction && i.attending && i.clarifyWords >= TRIGGERS.clarifyMinWords) {
      this.clarifyArmed = false;
      return this.fire('CLARIFY', i.t, false, {
        windowStart: i.t,
        windowEnd: i.t,
        scores: { confusion: i.confusion, drift: i.drift },
      });
    }
    return null;
  }

  private sustainedFraction(t: number): number {
    // Time-weighted fraction of the window spent "high", robust to uneven sample rates.
    const h = this.confHistory;
    let high = 0;
    let total = 0;
    for (let k = 0; k < h.length; k++) {
      const next = k + 1 < h.length ? h[k + 1].t : t;
      const dt = Math.max(0, next - h[k].t);
      total += dt;
      if (h[k].high) high += dt;
    }
    return total > 0 ? high / total : 0;
  }

  private stepDrift(i: PolicyInput): TriggerDecision | null {
    const ep = this.episode;
    if (!ep) {
      if (i.drift > TRIGGERS.driftOnset) {
        this.episode = { onset: i.t, highSince: null, confirmed: false, earlyFired: false, attendSince: null };
      }
      return null;
    }
    if (i.drift >= TRIGGERS.driftHigh) {
      ep.highSince ??= i.t;
      if (i.t - ep.highSince >= TRIGGERS.driftConfirmMs) ep.confirmed = true;
    } else {
      ep.highSince = null;
    }

    const returned = i.attending && i.drift < TRIGGERS.driftOnset;
    if (returned) ep.attendSince ??= i.t;
    else ep.attendSince = null;

    const duration = i.t - ep.onset;
    const cooldownOk = this.state === 'ACTIVE' && i.t - this.lastFired.RECAP >= TRIGGERS.recapCooldownMs;

    // Early generation during a long episode so the card is ready on return.
    if (ep.confirmed && !ep.earlyFired && duration >= TRIGGERS.driftEarlyCardMs && cooldownOk) {
      ep.earlyFired = true;
      return this.fire('RECAP', i.t, false, {
        windowStart: Math.max(0, ep.onset - TRIGGERS.recapLeadMs),
        windowEnd: i.t,
        driftDurationMs: duration,
        holdUntilReturn: true,
        scores: { confusion: i.confusion, drift: i.drift },
      }, false);
    }

    if (ep.attendSince !== null && i.t - ep.attendSince >= TRIGGERS.returnAttendMs) {
      // Wait out a global cooldown rather than dropping the episode.
      if (this.state !== 'ACTIVE' && ep.confirmed && !ep.earlyFired) return null;
      const episode = ep;
      this.episode = null;
      const end = episode.attendSince ?? i.t;
      const epDuration = end - episode.onset;
      if (!episode.confirmed || epDuration < TRIGGERS.driftMinEpisodeMs) return null;
      if (episode.earlyFired) return null; // the pending early card is released on return
      if (!cooldownOk) return null;
      return this.fire('RECAP', i.t, false, {
        windowStart: Math.max(0, episode.onset - TRIGGERS.recapLeadMs),
        windowEnd: end,
        driftDurationMs: epDuration,
        scores: { confusion: i.confusion, drift: i.drift },
      });
    }
    // Episode fizzled without confirmation and drift is back to low.
    if (!ep.confirmed && i.drift < TRIGGERS.driftOnset && ep.highSince === null && i.t - ep.onset > TRIGGERS.driftConfirmMs) {
      this.episode = null;
    }
    return null;
  }

  /** Manual request: bypasses score conditions and the global cooldown, rate-limited per type. */
  manual(type: TriggerType, t: number, scores: { confusion: number; drift: number }, recapSinceMs = 60_000): TriggerDecision | null {
    if (t - this.lastManual[type] < TRIGGERS.manualMinIntervalMs) return null;
    this.lastManual[type] = t;
    return this.fire(type, t, true, {
      windowStart: type === 'RECAP' ? Math.max(0, t - recapSinceMs) : t,
      windowEnd: t,
      driftDurationMs: type === 'RECAP' ? recapSinceMs : undefined,
      scores,
    });
  }

  private fire(
    type: TriggerType,
    t: number,
    manual: boolean,
    d: Omit<TriggerDecision, 'type' | 'manual' | 'firedAt'>,
    enterCooldown = true,
  ): TriggerDecision {
    this.lastFired[type] = t;
    if (enterCooldown && !manual) {
      this.state = 'COOLDOWN';
      this.cooldownUntil = t + TRIGGERS.globalCooldownMs;
    }
    return { type, manual, firedAt: t, ...d };
  }

  get driftEpisodeOnset(): number | null {
    return this.episode?.onset ?? null;
  }
}
