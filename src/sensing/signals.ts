// confusionScore / driftScore computation (ARCHITECTURE.md §6.3–6.5). Pure, timestamp-driven.
import { ATTENTION, CONFUSION, DRIFT, SENSING } from '../config';
import type { Baseline, NormalizedFeatures, RawFeatures } from '../types';
import { clamp, sigmoid, TimeEma } from '../util/math';
import { normalize } from './calibrator';

export interface SignalOutput {
  normalized: NormalizedFeatures;
  gazeYawDeg: number;
  gazePitchDeg: number;
  attentionOnScreen: boolean;
  eyesClosed: boolean;
  channels: { confusionInstant: number; aversion: number; perclos: number; longClosure: number };
  confusionScore: number;
  driftScore: number;
}

/** Gaze direction relative to baseline (degrees). Yaw is head + eye-in-head; pitch is checked per component. */
export function gazeAngles(f: RawFeatures, b: Baseline): { yaw: number; pitch: number; headPitch: number; eyePitch: number } {
  const headYaw = f.headYaw - b.median.headYaw;
  const eyeYaw = ATTENTION.irisYawGainDeg * (f.irisX - b.median.irisX);
  const headPitch = f.headPitch - b.median.headPitch;
  const eyePitch = ATTENTION.irisPitchGainDeg * (f.irisY - b.median.irisY);
  // Pitch sign conventions of the head matrix and iris ratio are not guaranteed to agree,
  // so the pitch gate uses the larger magnitude instead of a signed sum.
  const pitch = Math.abs(headPitch) >= Math.abs(eyePitch) ? headPitch : eyePitch;
  return { yaw: headYaw + eyeYaw, pitch, headPitch, eyePitch };
}

export function onScreenInstant(f: RawFeatures, b: Baseline): boolean {
  if (!f.facePresent) return false;
  const g = gazeAngles(f, b);
  return Math.abs(g.yaw) <= ATTENTION.yawGateDeg && Math.abs(g.pitch) <= ATTENTION.pitchGateDeg;
}

export function confusionEvidence(z: NormalizedFeatures): number {
  return (
    CONFUSION.wBrowDown * Math.max(0, z.browDown) +
    CONFUSION.wSquint * Math.max(0, z.eyeSquint) +
    CONFUSION.wNoSmile * Math.max(0, -z.smile) -
    CONFUSION.wSmilePenalty * Math.max(0, z.smile)
  );
}

export const confusionInstant = (z: NormalizedFeatures): number =>
  sigmoid((confusionEvidence(z) - CONFUSION.offset) / CONFUSION.slope);

export function isEyeClosed(f: RawFeatures, b: Baseline): boolean {
  if (!f.facePresent) return false;
  return f.ear < DRIFT.closedEarRatio * b.median.ear || f.eyeBlink > DRIFT.closedBlinkScore;
}

/** Stateful scorer: feed one frame at a time with a monotonic timestamp in ms. */
export class SignalEngine {
  private confEma = new TimeEma(CONFUSION.tauMs, 0);
  private driftEma = new TimeEma(DRIFT.tauMs, 0);
  private lastConfInstant = 0;
  // Debounced attention gate
  private gateState = true;
  private gatePending: { state: boolean; since: number } | null = null;
  // Off-screen runs and eye closures (start/end timestamps)
  private offRuns: { start: number; end: number | null }[] = [];
  private closures: { start: number; end: number | null }[] = [];
  private firstT: number | null = null;

  constructor(public baseline: Baseline) {}

  setBaseline(b: Baseline): void {
    this.baseline = b;
  }

  reset(): void {
    this.confEma.reset();
    this.driftEma.reset();
    this.lastConfInstant = 0;
    this.gateState = true;
    this.gatePending = null;
    this.offRuns = [];
    this.closures = [];
    this.firstT = null;
  }

  update(f: RawFeatures, t: number): SignalOutput {
    const b = this.baseline;
    const z = normalize(f, b);
    const g = gazeAngles(f, b);
    const onNow = onScreenInstant(f, b);
    const attending = this.debounceGate(onNow, t);
    const closed = isEyeClosed(f, b);

    this.trackRun(this.offRuns, !attending, t);
    this.trackRun(this.closures, closed, t);
    this.prune(t);

    // --- confusion ---
    let ci: number;
    if (!attending || !f.facePresent) ci = 0;
    else if (f.eyeBlink > SENSING.blinkGate) ci = this.lastConfInstant; // hold through blinks
    else ci = confusionInstant(z);
    this.lastConfInstant = ci;
    const confusionScore = clamp(this.confEma.update(ci, t));

    // --- drift ---
    const aversion = clamp(this.aversionFraction(t) / DRIFT.aversionSaturation);
    const perclos = clamp(this.perclos(t) / DRIFT.perclosThreshold);
    const longClosure = this.hasLongClosure(t) ? 1 : 0;
    const di = 1 - (1 - aversion) * (1 - DRIFT.perclosWeight * perclos) * (1 - longClosure);
    const driftScore = clamp(this.driftEma.update(di, t));

    return {
      normalized: z,
      gazeYawDeg: g.yaw,
      gazePitchDeg: g.pitch,
      attentionOnScreen: attending,
      eyesClosed: closed,
      channels: { confusionInstant: ci, aversion, perclos, longClosure },
      confusionScore,
      driftScore,
    };
  }

  private debounceGate(onNow: boolean, t: number): boolean {
    if (onNow === this.gateState) {
      this.gatePending = null;
    } else if (!this.gatePending || this.gatePending.state !== onNow) {
      this.gatePending = { state: onNow, since: t };
    } else if (t - this.gatePending.since >= ATTENTION.debounceMs) {
      this.gateState = onNow;
      this.gatePending = null;
    }
    return this.gateState;
  }

  private trackRun(runs: { start: number; end: number | null }[], active: boolean, t: number): void {
    const last = runs[runs.length - 1];
    if (active) {
      if (!last || last.end !== null) runs.push({ start: t, end: null });
    } else if (last && last.end === null) {
      last.end = t;
    }
  }

  private prune(t: number): void {
    const horizon = t - Math.max(DRIFT.perclosWindowMs, DRIFT.aversionWindowMs) - 1000;
    const keep = (r: { start: number; end: number | null }) => r.end === null || r.end >= horizon;
    this.offRuns = this.offRuns.filter(keep);
    this.closures = this.closures.filter(keep);
  }

  /** Overlap of qualifying runs with [t − window, t], divided by the window. */
  private overlapFraction(runs: { start: number; end: number | null }[], t: number, windowMs: number, minRunMs: number): number {
    const w0 = t - windowMs;
    let total = 0;
    for (const r of runs) {
      const end = r.end ?? t;
      if (end - r.start < minRunMs) continue; // brief glances / normal blinks excluded
      total += Math.max(0, Math.min(end, t) - Math.max(r.start, w0));
    }
    const elapsed = this.firstT === null ? windowMs : Math.min(windowMs, Math.max(t - this.firstT, 1));
    return clamp(total / elapsed);
  }

  private aversionFraction(t: number): number {
    if (this.firstT === null) this.firstT = t;
    return this.overlapFraction(this.offRuns, t, DRIFT.aversionWindowMs, DRIFT.minAversionRunMs);
  }

  private perclos(t: number): number {
    // Use the full window as the denominator once available, so a single early closure is not over-weighted.
    const w0 = t - DRIFT.perclosWindowMs;
    let total = 0;
    for (const r of this.closures) {
      const end = r.end ?? t;
      if (end - r.start < DRIFT.minClosureMs) continue;
      total += Math.max(0, Math.min(end, t) - Math.max(r.start, w0));
    }
    const elapsed = this.firstT === null ? DRIFT.perclosWindowMs : Math.min(DRIFT.perclosWindowMs, Math.max(t - this.firstT, 10_000));
    return clamp(total / elapsed);
  }

  private hasLongClosure(t: number): boolean {
    const w0 = t - DRIFT.longClosureLookbackMs;
    return this.closures.some((r) => {
      const end = r.end ?? t;
      return end >= w0 && end - r.start >= DRIFT.longClosureMs;
    });
  }
}

