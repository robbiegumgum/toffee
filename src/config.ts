// Every tunable number in the engine. Values and justifications are in ARCHITECTURE.md §5–6.
import type { Baseline, FeatureName } from './types';

export const SENSING = {
  targetHz: 15,
  minHealthyHz: 5,
  /** Blink gate: frames with eyeBlink above this hold confusion and are dropped from calibration. */
  blinkGate: 0.4,
  zClip: 5,
};

export const CALIBRATION = {
  fullDurationMs: 30_000,
  quickDurationMs: 5_000,
  outlierSigma: 3,
  minKeepFraction: 0.4,
  sigmaFloor: {
    browDown: 0.05, eyeSquint: 0.02, browInnerUp: 0.02, smile: 0.02, eyeBlink: 0.02,
    ear: 0.01, headYaw: 1.5, headPitch: 1.5, headRoll: 1.5, irisX: 0.02, irisY: 0.02,
  } as Record<FeatureName, number>,
};

export const ATTENTION = {
  yawGateDeg: 19,
  pitchGateDeg: 13,
  irisYawGainDeg: 60,
  irisPitchGainDeg: 45,
  debounceMs: 300,
};

export const CONFUSION = {
  wBrowDown: 0.45,
  wSquint: 0.35,
  wNoSmile: 0.2,
  wSmilePenalty: 0.5,
  offset: 1.2,
  slope: 0.35,
  tauMs: 4_000,
};

export const DRIFT = {
  aversionWindowMs: 15_000,
  minAversionRunMs: 2_000,
  aversionSaturation: 0.5,
  closedEarRatio: 0.2,
  closedBlinkScore: 0.6,
  minClosureMs: 500,
  perclosWindowMs: 60_000,
  perclosThreshold: 0.15,
  perclosWeight: 0.9,
  longClosureMs: 1_500,
  longClosureLookbackMs: 5_000,
  tauMs: 3_000,
};

export const TRIGGERS = {
  clarifyHigh: 0.6,
  clarifyRearm: 0.4,
  clarifySustainMs: 8_000,
  clarifySustainFraction: 0.8,
  clarifyMinWords: 25,
  driftOnset: 0.4,
  driftHigh: 0.6,
  driftConfirmMs: 6_000,
  driftMinEpisodeMs: 8_000,
  returnAttendMs: 1_500,
  driftEarlyCardMs: 45_000,
  recapLeadMs: 5_000,
  globalCooldownMs: 30_000,
  clarifyCooldownMs: 90_000,
  recapCooldownMs: 60_000,
  manualMinIntervalMs: 5_000,
};

export const CONTEXT = {
  clarifyWindowMs: 45_000,
  clarifyMaxWindowMs: 90_000,
  clarifyMinWords: 40,
  recapMaxWindowMs: 5 * 60_000,
  retrievedSegments: 3,
  retrievalChunkWords: 60,
  summaryMaxWords: 120,
  summaryMinIntervalMs: 180_000,
  summaryMinNewWords: 250,
  maxPromptChars: 4_800, // ≈1,200 tokens
};

export const CARD_LIMITS = {
  titleWords: 8,
  CLARIFY: { bullets: 3, bulletWords: 18, terms: 3, termDefWords: 15 },
  RECAP: { bullets: 4, bulletWords: 16, terms: 0, termDefWords: 0 },
  fadeMs: 45_000,
};

export const LLM = {
  timeoutMs: 6_000,
  defaultBackoffMs: 60_000,
  groq: { baseUrl: 'https://api.groq.com/openai/v1', model: 'openai/gpt-oss-20b' },
  gemini: { baseUrl: 'https://generativelanguage.googleapis.com/v1beta/openai', model: 'gemini-3.5-flash-lite' },
};

export const STT = {
  restartBaseMs: 250,
  restartMaxMs: 8_000,
  watchdogSilentMs: 20_000,
  speechRms: 0.02,
  whisperChunkMs: 5_000,
  whisperModel: 'Xenova/whisper-base.en',
};

/** Study mode: feedback-trained card gate and wording comparison (ARCHITECTURE.md §10). */
export const STUDY = {
  historyMs: 60_000, // per-frame history kept for the per-trigger feature vector
  defaultGateThreshold: 0.5, // used when a trained model file does not set its own
};

/** Population defaults used by Skip / Use Default. Head angles assume the camera above the screen. */
export const DEFAULT_BASELINE: Baseline = {
  median: {
    browDown: 0.05, eyeSquint: 0.08, browInnerUp: 0.05, smile: 0.03, eyeBlink: 0.08, ear: 0.28,
    headYaw: 0, headPitch: -8, headRoll: 0, irisX: 0.5, irisY: 0.5,
  },
  sigma: {
    browDown: 0.06, eyeSquint: 0.06, browInnerUp: 0.05, smile: 0.04, eyeBlink: 0.06, ear: 0.03,
    headYaw: 4, headPitch: 4, headRoll: 3, irisX: 0.04, irisY: 0.04,
  },
  source: 'default',
  framesUsed: 0,
  framesTotal: 0,
  quality: 'default',
};
