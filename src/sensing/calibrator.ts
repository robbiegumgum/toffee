// Personal baseline calibration (ARCHITECTURE.md §6.2). Pure and deterministic.
import { CALIBRATION, DEFAULT_BASELINE, SENSING } from '../config';
import { FEATURE_NAMES, type Baseline, type FeatureName, type NormalizedFeatures, type RawFeatures } from '../types';
import { clamp, mad, median } from '../util/math';

export class Calibrator {
  private frames: RawFeatures[] = [];
  private total = 0;
  private startedAt: number | null = null;

  constructor(public readonly durationMs: number = CALIBRATION.fullDurationMs) {}

  start(t: number): void {
    this.frames = [];
    this.total = 0;
    this.startedAt = t;
  }

  /** Adds a frame; returns progress 0..1. */
  add(f: RawFeatures, t: number): number {
    if (this.startedAt === null) this.start(t);
    this.total++;
    // Transient filter 1: no face, or blinking (AU45) frames are not resting-state samples.
    if (f.facePresent && f.eyeBlink <= SENSING.blinkGate) this.frames.push(f);
    return this.progress(t);
  }

  progress(t: number): number {
    if (this.startedAt === null) return 0;
    return clamp((t - this.startedAt) / this.durationMs);
  }

  isDone(t: number): boolean {
    return this.progress(t) >= 1;
  }

  finalize(): Baseline {
    if (this.frames.length < 10) {
      return { ...structuredCloneBaseline(DEFAULT_BASELINE), framesTotal: this.total, quality: 'default' };
    }
    // Transient filter 2: posture shifts — drop frames whose head pose is a robust outlier.
    const kept = this.frames.filter((f) =>
      (['headYaw', 'headPitch'] as FeatureName[]).every((k) => {
        const vals = this.frames.map((x) => x[k]);
        const m = median(vals);
        const s = Math.max(1.4826 * mad(vals, m), CALIBRATION.sigmaFloor[k]);
        return Math.abs(f[k] - m) <= CALIBRATION.outlierSigma * s;
      }),
    );
    const use = kept.length >= 10 ? kept : this.frames;
    const med = {} as Record<FeatureName, number>;
    const sig = {} as Record<FeatureName, number>;
    for (const k of FEATURE_NAMES) {
      const vals = use.map((f) => f[k]);
      med[k] = median(vals);
      sig[k] = Math.max(1.4826 * mad(vals, med[k]), CALIBRATION.sigmaFloor[k]);
    }
    const keepFrac = this.total ? use.length / this.total : 0;
    return {
      median: med,
      sigma: sig,
      source: 'calibrated',
      framesUsed: use.length,
      framesTotal: this.total,
      quality: keepFrac >= CALIBRATION.minKeepFraction ? 'good' : 'low',
    };
  }
}

export function structuredCloneBaseline(b: Baseline): Baseline {
  return { ...b, median: { ...b.median }, sigma: { ...b.sigma } };
}

/** Robust z-score, clipped to ±zClip. */
export function normalize(f: RawFeatures, b: Baseline): NormalizedFeatures {
  const out = {} as NormalizedFeatures;
  for (const k of FEATURE_NAMES) {
    const z = (f[k] - b.median[k]) / b.sigma[k];
    out[k] = Math.max(-SENSING.zClip, Math.min(SENSING.zClip, Number.isFinite(z) ? z : 0));
  }
  return out;
}
