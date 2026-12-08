// Per-trigger feature vector for the learned card gate (ARCHITECTURE.md §10).
// Built from local telemetry only: numbers summarising the last few seconds, never video or landmarks.
import { STUDY } from '../config';
import type { SensingTelemetryFrame, TriggerDecision } from '../types';

/** Feature order is part of the model file format; append new features at the end. */
export const GATE_FEATURES = [
  'isRecap', // 1 for a Recap trigger, 0 for Clarify
  'confusion', // confusionScore at the trigger
  'drift', // driftScore at the trigger
  'confPeak8s', // highest confusionScore in the last 8 s
  'browZ8s', // mean brow-lowering z-score in the last 8 s (attending frames only)
  'squintZ8s', // mean eye-squint z-score in the last 8 s (attending frames only)
  'smileZ8s', // mean smile z-score in the last 8 s (attending frames only)
  'attendFrac30s', // share of the last 30 s spent looking at the screen
  'driftDurationS', // length of the drift episode for a Recap (0 for Clarify)
  'sinceLastCardS', // seconds since the previous card was shown (capped at 600)
  'wordsPerMin', // transcript words in the last 60 s (speech rate)
  'sessionMin', // minutes since the session started
] as const;
export type GateFeatureName = (typeof GATE_FEATURES)[number];
export type GateFeatures = Record<GateFeatureName, number>;

interface SlimFrame {
  t: number;
  conf: number;
  att: boolean;
  brow: number;
  squint: number;
  smile: number;
}

/** Ring buffer of the last minute of telemetry, reduced to what the gate features need. */
export class FrameHistory {
  private frames: SlimFrame[] = [];
  constructor(private readonly keepMs = STUDY.historyMs) {}

  push(f: SensingTelemetryFrame): void {
    this.frames.push({
      t: f.t,
      conf: f.confusionScore,
      att: f.attentionOnScreen,
      brow: f.normalized.browDown,
      squint: f.normalized.eyeSquint,
      smile: f.normalized.smile,
    });
    const cut = f.t - this.keepMs;
    let i = 0;
    while (i < this.frames.length && this.frames[i].t < cut) i++;
    if (i) this.frames.splice(0, i);
  }

  since(t: number): SlimFrame[] {
    return this.frames.filter((f) => f.t >= t);
  }

  get size(): number {
    return this.frames.length;
  }
}

export interface GateContext {
  now: number;
  sessionStart: number;
  /** Session time when the previous card was shown, or null for the first card. */
  lastCardAt: number | null;
  wordsLast60s: number;
}

const mean = (xs: number[]): number => (xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : 0);
const r3 = (x: number): number => Math.round(x * 1000) / 1000;

export function extractGateFeatures(h: FrameHistory, d: TriggerDecision, c: GateContext): GateFeatures {
  const w8 = h.since(c.now - 8_000);
  const att8 = w8.filter((f) => f.att);
  const w30 = h.since(c.now - 30_000);
  let peak = d.scores.confusion;
  for (const f of w8) if (f.conf > peak) peak = f.conf;
  return {
    isRecap: d.type === 'RECAP' ? 1 : 0,
    confusion: r3(d.scores.confusion),
    drift: r3(d.scores.drift),
    confPeak8s: r3(peak),
    browZ8s: r3(mean(att8.map((f) => f.brow))),
    squintZ8s: r3(mean(att8.map((f) => f.squint))),
    smileZ8s: r3(mean(att8.map((f) => f.smile))),
    attendFrac30s: r3(w30.length ? w30.filter((f) => f.att).length / w30.length : 1),
    driftDurationS: r3((d.driftDurationMs ?? 0) / 1000),
    sinceLastCardS: r3(c.lastCardAt === null ? 600 : Math.min(600, Math.max(0, c.now - c.lastCardAt) / 1000)),
    wordsPerMin: c.wordsLast60s,
    sessionMin: r3(Math.max(0, c.now - c.sessionStart) / 60_000),
  };
}
