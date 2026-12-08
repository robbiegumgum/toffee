// Data contracts and module interfaces. See ARCHITECTURE.md §7–8.

export type EngineState = 'CALIBRATING' | 'ACTIVE' | 'COOLDOWN';

/** Per-frame features extracted locally from the face model. Never leaves the device. */
export interface RawFeatures {
  facePresent: boolean;
  browDown: number;
  eyeSquint: number;
  browInnerUp: number;
  smile: number;
  eyeBlink: number;
  ear: number;
  headYaw: number;
  headPitch: number;
  headRoll: number;
  irisX: number;
  irisY: number;
}

export type FeatureName = Exclude<keyof RawFeatures, 'facePresent'>;
export const FEATURE_NAMES: FeatureName[] = [
  'browDown', 'eyeSquint', 'browInnerUp', 'smile', 'eyeBlink', 'ear',
  'headYaw', 'headPitch', 'headRoll', 'irisX', 'irisY',
];

/** Robust z-scores against the personal baseline. */
export type NormalizedFeatures = Record<FeatureName, number>;

export interface Baseline {
  median: Record<FeatureName, number>;
  sigma: Record<FeatureName, number>;
  source: 'calibrated' | 'default';
  framesUsed: number;
  framesTotal: number;
  quality: 'good' | 'low' | 'default';
}

/** Local only: never serialised to the network. */
export interface SensingTelemetryFrame {
  t: number;
  raw: RawFeatures;
  normalized: NormalizedFeatures;
  gazeYawDeg: number;
  gazePitchDeg: number;
  attentionOnScreen: boolean;
  eyesClosed: boolean;
  channels: { confusionInstant: number; aversion: number; perclos: number; longClosure: number };
  confusionScore: number;
  driftScore: number;
  engineState: EngineState;
  sampleRateHz: number;
  source: 'camera' | 'override';
}

export type TriggerType = 'CLARIFY' | 'RECAP';

/** Card writing styles compared in the preference study (src/learning/styles.ts). */
export type CardStyleId = 'standard' | 'concise' | 'detailed' | 'example';

/** Study mode: show every card and collect ratings, or let the learned gate hide predicted-unhelpful cards. */
export type StudyMode = 'collect' | 'gate';

export type CardRating = 'up' | 'down';
export type DismissHow = 'button' | 'timeout' | 'feedback';

export interface TranscriptSegment {
  id: string;
  tStart: number;
  tEnd: number;
  text: string;
  final: boolean;
  source: string;
}

export interface InterventionPayload {
  triggerId: string;
  type: TriggerType;
  manual: boolean;
  firedAt: number;
  windowStart: number;
  windowEnd: number;
  transcriptSlice: string;
  rollingSummary: string;
  retrievedContext: string[];
  driftDurationMs?: number;
  scoresAtTrigger: { confusion: number; drift: number };
  /** Writing style requested from the LLM (default 'standard'). */
  style?: CardStyleId;
}

export interface TermDefinition {
  term: string;
  definition: string;
}

export interface HelpCard {
  cardId: string;
  triggerId: string;
  type: TriggerType;
  title: string;
  bullets: string[];
  terms?: TermDefinition[];
  sourceSnippet: string;
  provider: string;
  degraded: boolean;
  latency: { triggerToRequestMs: number; requestToResponseMs: number; triggerToRenderMs?: number };
  createdAt: number;
}

export type LogEvent =
  | { kind: 'transcript'; t: number; segment: TranscriptSegment }
  | { kind: 'trigger'; t: number; payload: InterventionPayload }
  | { kind: 'card'; t: number; card: HelpCard }
  | { kind: 'card_dismissed'; t: number; cardId: string; how: DismissHow }
  | { kind: 'card_feedback'; t: number; cardId: string; rating: CardRating; source: 'live' | 'review' }
  | { kind: 'gate'; t: number; triggerId: string; mode: StudyMode; p: number | null; show: boolean; style: CardStyleId }
  | { kind: 'style_comparison'; t: number; cardId: string; shown: CardStyleId; alternative: CardStyleId; winner: 'shown' | 'alternative' | 'tie' }
  | { kind: 'stt_status'; t: number; status: string; detail?: string }
  | { kind: 'llm_error'; t: number; provider: string; error: string }
  | { kind: 'summary'; t: number; summary: string; provider: string };

/** A trigger decided by the policy, before context is attached. */
export interface TriggerDecision {
  type: TriggerType;
  manual: boolean;
  firedAt: number;
  windowStart: number;
  windowEnd: number;
  driftDurationMs?: number;
  /** RECAP generated early during a long drift: show it only once the user is back. */
  holdUntilReturn?: boolean;
  scores: { confusion: number; drift: number };
}

// ---------- Module interfaces ----------

export interface FaceFeatureSource {
  readonly kind: 'camera' | 'override';
  /** Returns the latest features, or null if no frame is available yet. */
  sample(nowMs: number): RawFeatures | null;
  start(): Promise<void>;
  stop(): void;
}

export type SttStatus = 'idle' | 'starting' | 'listening' | 'restarting' | 'error' | 'stopped';

export interface TranscriptionEvents {
  onSegment(segment: TranscriptSegment): void;
  onStatus(status: SttStatus, detail?: string): void;
}

export interface TranscriptionProvider {
  readonly name: string;
  start(events: TranscriptionEvents, audioTrack?: MediaStreamTrack): Promise<void>;
  stop(): void;
}

export interface LLMRequest {
  kind: 'card' | 'summary';
  payload?: InterventionPayload;
  /** For summaries: previous summary and new transcript text. */
  summaryInput?: { previous: string; newText: string };
  signal?: AbortSignal;
}

export interface CardDraft {
  title: string;
  bullets: string[];
  terms?: TermDefinition[];
}

export interface LLMResult {
  card?: CardDraft;
  summary?: string;
  provider: string;
}

export interface LLMProvider {
  readonly name: string;
  readonly local: boolean;
  isAvailable(): Promise<boolean> | boolean;
  generate(req: LLMRequest): Promise<LLMResult>;
}

export interface ContextStrategy {
  readonly name: string;
  buildPayload(decision: TriggerDecision, triggerId: string): InterventionPayload;
}
