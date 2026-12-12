// Orchestrates source → calibration → signals → trigger policy, and emits local telemetry.
import { CALIBRATION, DEFAULT_BASELINE, SENSING } from '../config';
import type { Baseline, FaceFeatureSource, SensingTelemetryFrame, TriggerDecision, TriggerType } from '../types';
import { Calibrator, structuredCloneBaseline } from './calibrator';
import { VisibleWindowScheduler } from './scheduler';
import { SignalEngine } from './signals';
import { TriggerPolicy } from './triggerPolicy';

export interface ScoreOverride {
  confusion?: number;
  drift?: number;
  attending?: boolean;
}

export interface SensingEngineOptions {
  /** Words currently available for a CLARIFY context slice. */
  clarifyWords: () => number;
  onFrame?: (f: SensingTelemetryFrame) => void;
  onTrigger?: (d: TriggerDecision) => void;
  onCalibration?: (progress: number, baseline?: Baseline) => void;
}

export class SensingEngine {
  readonly policy = new TriggerPolicy();
  readonly signals = new SignalEngine(structuredCloneBaseline(DEFAULT_BASELINE));
  readonly scheduler: VisibleWindowScheduler;
  private calibrator: Calibrator | null = null;
  private t0 = performance.now();
  source: FaceFeatureSource;
  scoreOverride: ScoreOverride | null = null;
  latest: SensingTelemetryFrame | null = null;

  constructor(source: FaceFeatureSource, private readonly opts: SensingEngineOptions) {
    this.source = source;
    this.scheduler = new VisibleWindowScheduler(SENSING.targetHz, (now) => this.tick(now));
  }

  /** Session clock in ms (shared with the transcript buffer). */
  now(): number {
    return performance.now() - this.t0;
  }

  setSessionOrigin(t0: number): void {
    this.t0 = t0;
  }

  async setSource(src: FaceFeatureSource): Promise<void> {
    const wasCalibrating = this.calibrator !== null;
    this.calibrator = null;
    this.source.stop();
    this.source = src;
    try {
      await src.start();
    } catch (e) {
      src.stop();
      throw e;
    }
    if (wasCalibrating) this.policy.activate();
  }

  start(): void {
    this.scheduler.start();
  }

  stop(): void {
    this.scheduler.stop();
    this.source.stop();
  }

  calibrate(durationMs: number = CALIBRATION.fullDurationMs): boolean {
    if (this.source.kind !== 'camera') {
      this.calibrator = null;
      return false;
    }
    this.calibrator = new Calibrator(durationMs);
    this.calibrator.start(this.now());
    this.policy.beginCalibration();
    this.opts.onCalibration?.(0);
    return true;
  }

  useDefaultBaseline(): void {
    this.calibrator = null;
    this.applyBaseline(structuredCloneBaseline(DEFAULT_BASELINE));
  }

  get baseline(): Baseline {
    return this.signals.baseline;
  }

  requestManual(type: TriggerType, recapSinceMs?: number): TriggerDecision | null {
    const l = this.latest;
    const d = this.policy.manual(type, this.now(), { confusion: l?.confusionScore ?? 0, drift: l?.driftScore ?? 0 }, recapSinceMs);
    if (d) this.opts.onTrigger?.(d);
    return d;
  }

  private applyBaseline(b: Baseline): void {
    this.signals.setBaseline(b);
    this.signals.reset();
    this.policy.activate();
    this.opts.onCalibration?.(1, b);
  }

  private tick(_now: number): void {
    const t = this.now();
    const raw = this.source.sample(t);
    if (!raw) return;

    if (this.calibrator) {
      const p = this.calibrator.add(raw, t);
      this.opts.onCalibration?.(p);
      if (this.calibrator.isDone(t)) {
        const b = this.calibrator.finalize();
        this.calibrator = null;
        this.applyBaseline(b);
      }
    }

    const s = this.signals.update(raw, t);
    const o = this.scoreOverride;
    const confusion = o?.confusion ?? s.confusionScore;
    const drift = o?.drift ?? s.driftScore;
    const attending = o?.attending ?? s.attentionOnScreen;

    const decision = this.policy.step({ t, confusion, drift, attending, clarifyWords: this.opts.clarifyWords() });

    const frame: SensingTelemetryFrame = {
      t,
      raw,
      normalized: s.normalized,
      gazeYawDeg: s.gazeYawDeg,
      gazePitchDeg: s.gazePitchDeg,
      attentionOnScreen: attending,
      eyesClosed: s.eyesClosed,
      channels: s.channels,
      confusionScore: confusion,
      driftScore: drift,
      engineState: this.policy.state,
      sampleRateHz: this.scheduler.rateHz,
      source: this.source.kind,
    };
    this.latest = frame;
    this.opts.onFrame?.(frame);
    if (decision) this.opts.onTrigger?.(decision);
  }
}
