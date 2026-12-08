# Toffee Engine — Architecture

This document records the research behind the Toffee core engine, the decisions taken for each layer, the exact signal math and thresholds, and the data contracts that the code implements. Every number in this file is also a named constant in `src/config.ts`, so a value can be tuned in one place and benchmarked without touching core logic.

Research was carried out on 2026-12-03. Sources are listed at the end with the claim each one supports. Where a source could not be read in full (paywall or fetch failure), that is stated, and the corresponding design choice is marked as a heuristic rather than a literature value.

## 0. Product decisions confirmed with the owner

The owner confirmed the following on 2026-12-03, and the engine is scoped to them. Talks and cards are English only for now. Sending short transcript text slices to free-tier cloud LLMs is acceptable, while raw video, frames and landmarks never leave the device. The owner will create a free API key that needs no credit card. The evaluation setup is a laptop running Chrome, with the talk on the main laptop screen and the built-in webcam above it; second monitors are out of scope. Cards fade after 45 seconds unless hovered, and Dismiss always works. A manual Clarify / Recap button and hotkey exist and are logged as manual. Calibration lasts 30 seconds for a full session and 5 seconds in quick mode, both configurable, with a Skip / Use Default option.

## 1. Delivery form factor and runtime

**Decision: a standalone web app (Vite + TypeScript, static files, run on `localhost`), with help cards shown in an always-on-top Document Picture-in-Picture window.**

Four options were compared. A browser extension gives a side panel (Chrome 114+) and `chrome.tabCapture` for lecture audio, but publishing on the Chrome Web Store requires a paid one-time developer registration fee, which breaks the $0 constraint; side-loading an unpacked extension is free but adds onboarding friction, and `tabCapture` also stops the captured tab's audio from playing unless the extension re-routes it through an `AudioContext`. A desktop app (Electron or Tauri) has the best local compute access, but unsigned binaries trigger OS security warnings, and code signing is not free. A plain web tab has zero-friction onboarding, but it is hidden while the user watches the talk in another tab, and Chrome then pauses `requestAnimationFrame` and throttles timers to roughly once per second (or once per minute after five hidden minutes when silent). The hybrid chosen here keeps the zero-install web app and solves visibility with the Document Picture-in-Picture API (Chrome 116+), which opens an always-on-top window that can hold arbitrary HTML and floats over the talk.

The PiP window also solves throttling. Because it is a visible document, its `requestAnimationFrame` and timers run at full rate, so the sensing scheduler (`src/sensing/scheduler.ts`) ticks from the PiP window whenever it is open and from the main window otherwise. The scheduler measures the achieved sampling rate every second, and the diagnostic panel shows a warning when it falls below the minimum the signal math needs (5 Hz), so throttling can never silently corrupt scores.

GitHub Pages is not used for hosting, because on GitHub Free it is only available for public repositories and this repository is private. Any free static host can serve `dist/` later; `getUserMedia`, `getDisplayMedia` and Document PiP all work on `http://localhost`, which is a secure context.

## 2. Client-side sensing and feature extraction

**Decision: MediaPipe Face Landmarker (Tasks Vision, Apache-2.0, WASM + GPU delegate) in `VIDEO` mode, producing 478 landmarks, 52 ARKit-style blendshapes and a facial transformation matrix per frame, all processed in-browser.**

The alternatives were OpenFace 2.x (gold-standard FACS action-unit intensities, but a native C++ binary that cannot run in a browser tab), Py-Feat (Python, server or desktop only), and TensorFlow.js FaceMesh (landmarks only, no blendshapes). MediaPipe is the only free option that gives action-unit-like coefficients, head pose and iris landmarks locally in a browser at real-time rates. The model and WASM files are bundled or fetched as static assets; no frame is ever uploaded.

Blendshapes are not FACS action units, so the engine relies on the expert mapping published by Turrisi et al. (2026), in which ten clinical psychologists mapped the 52 MediaPipe blendshapes to FACS action units with 88% unanimous agreement and Fleiss' κ = 1.00 for the brow region. In that mapping `eyeSquintLeft/Right` correspond to AU7 (lid tightener, unanimous) and `eyeBlinkLeft/Right` to AU45/AU43. `browDownLeft/Right` is the ARKit brow-lowering coefficient, which this project treats as the AU4 proxy; the paper's mapping table for AU4 was not readable in the fetched pre-proof, so this specific correspondence rests on the ARKit definition rather than on the paper. The authors note the mapping has not yet been validated against FACS-coded video, which is a further reason for per-user baseline normalisation.

Features extracted per frame (`src/sensing/features.ts`):

| Feature | Source | Construct |
|---|---|---|
| `browDown` | mean of `browDownLeft/Right` | AU4 proxy (confusion) |
| `eyeSquint` | mean of `eyeSquintLeft/Right` | AU7 (confusion, concentration) |
| `browInnerUp` | blendshape | AU1 proxy (logged, not scored) |
| `smile` | mean of `mouthSmileLeft/Right` | AU12 proxy (absence supports confusion) |
| `eyeBlink` | mean of `eyeBlinkLeft/Right` | AU45 (blink gate) |
| `ear` | Eye Aspect Ratio from 6 landmarks per eye | eyelid aperture (PERCLOS, blinks) |
| `headYaw`, `headPitch`, `headRoll` | facial transformation matrix (degrees) | head orientation |
| `irisX`, `irisY` | iris centre relative to eye corners and lids | eye-in-head gaze |
| `facePresent` | detector output | presence |

The Eye Aspect Ratio follows Soukupová and Čech (2016): `EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2‖p1−p4‖)`, averaged over both eyes, using MediaPipe indices 33/160/158/133/153/144 (right eye) and 362/385/387/263/373/380 (left eye). Their paper uses a fixed threshold of 0.2 as a baseline and notes that a single threshold across subjects is a limitation, so this engine expresses eye closure relative to each user's calibrated open-eye EAR instead.

## 3. Continuous speech-to-text

**Decision: the Web Speech API (`SpeechRecognition`) in Chrome as the default provider, with a supervisor that keeps it alive, plus a swappable fully-local Whisper provider (Transformers.js, WebGPU/WASM) and a mock provider for deterministic tests.**

The Web Speech API is free, needs no key, has very low latency and gives interim results. MDN documents that on some browsers it uses a server-based engine by default, so audio may be sent to the browser vendor; the owner accepted transcript text going to the cloud, and an opt-in setting makes the provider use `processLocally = true` when the browser reports an installed on-device English pack through `SpeechRecognition.available()`. The probe is opt-in because, during testing on 2026-12-03, calling `available({ processLocally: true })` crashed a headless Chromium build that lacks the on-device service. MDN also documents that `start()` accepts an audio track as well as the microphone, which lets the engine transcribe lecture audio captured from a tab with `getDisplayMedia({ audio: true })`; when the browser does not support a track argument, the engine falls back to the microphone and says so in the diagnostics.

The API is known to end sessions on its own (silence, network hiccups, the service's session limit). Uptime is guaranteed by a supervisor (`src/transcription/WebSpeechProvider.ts`) that restarts on every `end` and recoverable `error` event with exponential back-off (250 ms doubling to 8 s), and by a watchdog that force-restarts the recogniser if no result has arrived for 20 seconds while the input level meter shows speech energy. Every restart is logged with a timestamp so uptime can be measured.

The local alternative runs Whisper (`Xenova/whisper-base.en` by default) through Transformers.js on 5-second voice-activity-gated chunks. It costs nothing and keeps audio on-device, but on a laptop without a capable GPU it is slower than real time for larger models, so it is offered as a provider to benchmark rather than as the default. Moonshine (MIT, streaming-oriented, JS/WASM builds) is a promising drop-in for the same interface.

## 4. LLM generation engine

**Decision: a provider chain behind one `LLMProvider` interface. The primary is Groq (`openai/gpt-oss-20b`, OpenAI-compatible, strict JSON-schema structured outputs); the secondary is Google Gemini through its OpenAI-compatible endpoint; an optional local tier uses Chrome's built-in Prompt API (Gemini Nano) when the device supports it; and the final tier is a deterministic local extractive generator that cannot fail.**

Groq's documentation lists `openai/gpt-oss-20b` at 30 requests per minute, 1,000 requests per day, 8,000 tokens per minute and 200,000 tokens per day on its base plan (the page notes per-organisation limits may differ and are shown in the console). It supports strict structured outputs (constrained decoding to a JSON schema) for that model, returns HTTP 429 with a `retry-after` header in seconds on rate limits, and exposes `x-ratelimit-remaining-*` headers that the engine reads to back off before hitting the wall. Gemini's free-tier limits are only published inside AI Studio and are described as not guaranteed, so Gemini is used as the secondary rather than the primary. Chrome's built-in Prompt API needs more than 4 GB of VRAM (or 16 GB RAM and 4 cores) and 22 GB of free disk, so it cannot be assumed on a student laptop, and it is enabled only when `LanguageModel.availability()` reports it is available. WebLLM (Apache-2.0, WebGPU) was considered as a local tier, but its multi-gigabyte model download and WebGPU requirement made it a poor default; it fits the same interface if wanted later.

Keys are entered in the app's settings panel, kept in `localStorage` on the user's own machine (or in a local `.env.local` read by Vite during development), never logged, and never committed; `.env*` is in `.gitignore`. Because requests go from the user's own browser to the provider with the user's own key, there is no server that could leak them.

**Structured JSON, not token streaming.** Cards are short (under about 90 words), Groq does not support streaming together with strict structured outputs, and a schema-validated JSON object can be checked for word limits and rendered atomically. The latency budget is therefore met by keeping prompts small (Section 5), keeping output short, and asking `gpt-oss-20b` for `reasoning_effort: "low"` so few hidden reasoning tokens are spent, not by streaming. If a provider rejects an optional parameter with HTTP 400, the provider retries once in a simpler mode (`json_object` with the schema in the prompt and no reasoning parameter) and stays in that mode. The chain applies a 6-second timeout per provider; on timeout, 429, 5xx, network failure or schema failure it moves to the next tier, and a per-provider circuit breaker skips a provider for the `retry-after` period (or 60 s) after a 429. The extractive tier always answers within a few milliseconds, so a card always appears.

## 5. Context and latency engineering

**Decision: a hybrid of a rolling compressed summary, an on-demand raw transcript slice and lexical retrieval of earlier segments.**

Three strategies were compared. Slicing raw transcript windows on demand is cheap but loses the thread of the talk. Summarising the whole transcript at trigger time is accurate but slow and expensive. Running a background summariser continuously gives good context but can burn the free-tier budget. The hybrid keeps a rolling summary of at most 120 words that is refreshed by the LLM at most every 180 seconds and only when at least 250 new words have arrived since the last refresh; for a 60-minute talk that is at most 20 summary calls (2% of Groq's 1,000 daily requests, and well under its 8,000 tokens per minute). If the LLM is unavailable, the summary is refreshed with the local extractive summariser instead, so the summary never goes stale.

At trigger time the payload contains the rolling summary, the raw slice for the trigger window, and, for Clarify, up to three earlier transcript segments retrieved by TF-IDF cosine similarity to the current slice, so a term defined twenty minutes earlier can be reused. The prompt is capped at about 1,200 input tokens, which keeps time-to-first-token low and fits many cards inside 8,000 tokens per minute.

Context bounds (`src/config.ts`):

| Trigger | Raw slice | Extra context |
|---|---|---|
| CLARIFY | last 45 s of transcript before the trigger (minimum 40 words, extended back up to 90 s if fewer) | rolling summary + up to 3 retrieved earlier segments |
| RECAP | from 5 s before drift onset to the trigger time, capped at the last 5 min | rolling summary (covers anything older than the cap) |

Card output limits: a Clarify card has a title of at most 8 words, at most 3 bullets of at most 18 words each, and at most 3 term definitions of at most 15 words each. A Recap card has a title of at most 8 words and at most 4 bullets of at most 16 words each. The validator trims anything over these limits before rendering.

## 6. Behavioural detection and signal math

### 6.1 Sampling

The sensing loop targets 15 Hz and never runs above the camera frame rate. Fifteen hertz resolves normal blinks, which last roughly 100 to 400 ms (Soukupová and Čech, 2016), with at least two samples per blink, while leaving CPU headroom on a laptop. The PERCLOS literature reports sampling rates from 2 Hz to 120 Hz (Abe, 2023). The engine tolerates down to 5 Hz, uses real timestamps for every time constant (never frame counts), and flags the diagnostics when the rate drops lower.

### 6.2 Personal baseline calibration

Calibration is justified by Sale et al. (2026), who found that facial workload classifiers generalised poorly across people (43% against 33% chance) but improved with brief participant-specific calibration, and by Soukupová and Čech's note that a fixed blink threshold across subjects is a limitation.

During calibration (30 s full, 5 s quick, configurable) the user watches the talk area naturally. Frames are discarded when no face is present, when the eyes are blinking (`eyeBlink > 0.4`), or when they are outliers. Outliers are removed in two passes: first a provisional median and median absolute deviation (MAD) are computed per feature, then frames where head yaw or pitch deviates by more than 3 robust standard deviations (posture shifts) are dropped. For each feature the baseline is the median, and the spread is `σ = max(1.4826 × MAD, σ_floor)`, where `σ_floor` prevents division by tiny spreads (0.02 for blendshapes, 0.01 for EAR, 1.5° for head angles, 0.02 for iris ratios). The brow-lowering floor is 0.05: in the first real session (2026-12-08) the user's resting `browDown` was 0.023 with almost no spread, so a floor of 0.02 let a brow movement of about 0.08 fire Clarify cards (four in eleven minutes); at 0.05 roughly 0.17, a visible frown, is needed. If fewer than 40% of frames survive, calibration is reported as low-quality and the user can retry or continue. Skip / Use Default loads population defaults (`DEFAULT_BASELINE` in `src/config.ts`).

Normalisation is a robust z-score, `z = (x − median) / σ`, clipped to [−5, 5].

### 6.3 Attention gate

The gate decides whether the user is looking at the presentation. On a 13–14 inch laptop viewed from about 50 cm, the screen spans roughly ±16° horizontally (`atan(14.5/50)`) and ±10° vertically (`atan(9/50)`). Adding about 3° for head-pose estimation noise gives the default gate of ±19° yaw and ±13° pitch around the calibrated baseline. Horizontal gaze is estimated as head angle plus an eye-in-head term, `gazeYaw = (headYaw − base) + 60° × (irisX − baseIrisX)`, where head yaw is re-signed from the nose-tip position so that both terms are positive toward the image's right edge. Vertically, the sign conventions of the head matrix and the iris-to-lid ratio cannot be aligned as reliably, so the gate uses whichever of `headPitch − base` and `45° × (irisY − baseIrisY)` has the larger magnitude. These gains are heuristics (an iris shift of a tenth of the eye width corresponds to about 6°) and are exposed in the config. A frame is *on-screen* when both gaze angles are inside the gate. To avoid flicker, the gate state changes only after the new state has held for 300 ms. A missing face counts as off-screen.

### 6.4 `confusionScore`

McDaniel et al. (2007) coded the faces of learners using AutoTutor and found that "confusion was manifested by a lowered brow (AU 4), the tightening of the eye lids (AU 7), and a notable lack of a lip corner puller (AU 12)". D'Mello and Graesser (2012) report that confusion arises and decays on a timescale of a few seconds and oscillates with engagement. Expressions themselves typically last about 3 seconds (Ekman, as cited in McDaniel et al., 2007).

Per frame, with baseline z-scores:

```
evidence = 0.45·max(0, z_browDown) + 0.35·max(0, z_eyeSquint) + 0.20·max(0, −z_smile) − 0.50·max(0, z_smile)
instant  = sigmoid((evidence − 1.2) / 0.35)
```

The weights follow the ordering of the McDaniel et al. finding (brow lowering first, lid tightening second, absence of smiling third); a visible smile actively suppresses the score (weight 0.5, enough to cancel a strong frown) because AU12 was negatively associated with confusion and is the clearest marker of delight in the same study. The 1.2 offset means roughly one baseline standard deviation of combined brow and lid activity is needed before the score rises, which suppresses resting-face noise. Frames with `eyeBlink > 0.4` hold the previous instant value, because lid closure during a blink inflates the squint coefficient.

**Attention gate:** if the user is not on-screen, `instant = 0`. **Smoothing:** an exponential moving average with time constant τ = 4 s, implemented time-correctly as `α = 1 − exp(−Δt/τ)`. With τ = 4 s, a 300 ms twitch at full intensity moves the smoothed score by only about 7%, while a sustained 3-second expression reaches about 53% of its level, matching the expression timescale.

### 6.5 `driftScore`

Drift combines three disengagement channels, each mapped to [0, 1]:

1. **Sustained gaze aversion.** Over a sliding 15-second window, the fraction of time spent in off-screen runs that have lasted at least 2 s. Runs shorter than 2 s (note-taking glances, checking the keyboard) are ignored. `aversion = clamp(fraction / 0.5)`, so being away for half the window saturates the channel. The 2-second boundary is a design choice in the spirit of glance-duration limits used in distraction research; the specific source could not be retrieved and it is configurable.
2. **PERCLOS (fatigue).** PERCLOS is the proportion of time the eyes are more than 80% closed (Abe, 2023; Dasgupta et al., 2015). Here an eye is "closed" when `EAR < 0.2 × baseline EAR` (that is, at least 80% closed relative to the user's own open eye) or `eyeBlink > 0.6`. Closures shorter than 500 ms are excluded as normal blinks, because studies in Abe's review define fast closures as under 250 to 500 ms and treat closures over 500 ms as behavioural microsleeps. PERCLOS is computed over a 60-second sliding window (Abe's review describes per-minute measures; Dasgupta et al. use a 3-minute window, which reacts too slowly for a lecture), and `perclos = clamp(P / 0.15)` uses the 15% drowsiness threshold of Dasgupta et al.
3. **Long closure.** Any single closure longer than 1.5 s within the last 5 s sets this channel to 1, catching dozing faster than the 60-second PERCLOS window can.

A missing face counts as off-screen for channel 1. The channels are combined with a probabilistic OR, `instant = 1 − (1 − aversion)(1 − 0.9·perclos)(1 − longClosure)`, so any one strong channel is enough, and then smoothed with an EMA of τ = 3 s.

### 6.6 Trigger rules, context windows and anti-spam

The engine state machine has three states. `CALIBRATING` collects baseline frames and never fires. `ACTIVE` evaluates triggers. `COOLDOWN` is entered after any card fires and blocks automatic triggers for 30 s (global), while per-type cooldowns of 90 s for CLARIFY and 60 s for RECAP continue to apply after returning to `ACTIVE`.

**CLARIFY** fires when `confusionScore ≥ 0.6` for at least 80% of the last 8 seconds while the attention gate is on, and requires at least 25 transcript words in the context slice (no card about silence). It re-arms only after the score falls below 0.4 (hysteresis). The 8-second requirement is deliberately longer than the ~3-second expression timescale so that a single frown does not fire.

**RECAP** tracks drift episodes. An episode starts when `driftScore` first rises above 0.4 and is confirmed when it stays at or above 0.6 for 6 seconds. The recap fires when the user *returns*, meaning the attention gate has been on for 1.5 s and drift has fallen below 0.4, because a card shown while the user is looking away would be missed. If the episode lasts longer than 45 seconds the card is generated early and kept pending, so it is ready the moment the user returns. Episodes confirmed for less than 8 seconds produce no recap. The recap window starts 5 seconds before the episode onset.

Manual requests bypass the score conditions and the global cooldown but are still rate limited to one every 5 seconds per type; they are logged with `manual: true`.

## 7. Modularity

Each layer sits behind an interface in `src/types.ts`:

| Interface | Implementations |
|---|---|
| `FaceFeatureSource` | `MediaPipeFaceSource` (webcam), `OverrideFeatureSource` (diagnostic sliders) |
| `TranscriptionProvider` | `WebSpeechProvider`, `LocalWhisperProvider`, `MockTranscriptionProvider` |
| `ContextStrategy` | `HybridContextStrategy` (summary + slice + retrieval), `RawSliceContextStrategy` |
| `LLMProvider` | `OpenAICompatibleProvider` (Groq, Gemini), `ChromeBuiltInProvider`, `ExtractiveProvider` |

The pure signal modules (`features.ts`, `calibrator.ts`, `signals.ts`, `triggerPolicy.ts`) take plain numbers and timestamps, have no DOM or network imports, and are covered by unit tests with synthetic streams.

**Privacy boundary.** Only `src/llm/*` performs network requests, and it only ever receives `InterventionPayload` objects, which contain transcript text and timestamps and no sensing data. A Content-Security-Policy in `index.html` restricts `connect-src` to the LLM hosts and the model asset hosts, so even a bug elsewhere could not upload frames. During testing this policy also blocked a usage-logging request that the MediaPipe Tasks Vision 1.2.3 bundle makes to `odml.pa.googleapis.com/v1/log`; its payload is not documented, so it is deliberately left blocked, and sensing works without it.

## 8. Data contracts

These are the exact interfaces in `src/types.ts`.

```ts
export type EngineState = 'CALIBRATING' | 'ACTIVE' | 'COOLDOWN';

export interface RawFeatures {
  facePresent: boolean;
  browDown: number; eyeSquint: number; browInnerUp: number; smile: number; eyeBlink: number;
  ear: number; headYaw: number; headPitch: number; headRoll: number; irisX: number; irisY: number;
}
export type FeatureName = Exclude<keyof RawFeatures, 'facePresent'>;
export type NormalizedFeatures = Record<FeatureName, number>; // robust z-scores

/** Local only: never serialised to the network. */
export interface SensingTelemetryFrame {
  t: number;                       // ms, performance.now()-based session clock
  raw: RawFeatures;
  normalized: NormalizedFeatures;
  gazeYawDeg: number; gazePitchDeg: number;
  attentionOnScreen: boolean;
  eyesClosed: boolean;
  channels: { confusionInstant: number; aversion: number; perclos: number; longClosure: number };
  confusionScore: number;          // 0..1
  driftScore: number;              // 0..1
  engineState: EngineState;
  sampleRateHz: number;
  source: 'camera' | 'override';
}

export type TriggerType = 'CLARIFY' | 'RECAP';

export interface TranscriptSegment { id: string; tStart: number; tEnd: number; text: string; final: boolean; source: string }

export interface InterventionPayload {
  triggerId: string;
  type: TriggerType;
  manual: boolean;
  firedAt: number;
  windowStart: number; windowEnd: number;
  transcriptSlice: string;
  rollingSummary: string;
  retrievedContext: string[];
  driftDurationMs?: number;
  scoresAtTrigger: { confusion: number; drift: number };
}

export interface HelpCard {
  cardId: string;
  triggerId: string;
  type: TriggerType;
  title: string;
  bullets: string[];
  terms?: { term: string; definition: string }[];
  sourceSnippet: string;
  provider: string;              // e.g. 'groq:openai/gpt-oss-20b' or 'extractive'
  degraded: boolean;             // true when produced by a fallback tier
  latency: { triggerToRequestMs: number; requestToResponseMs: number; triggerToRenderMs?: number };
  createdAt: number;
}

export type LogEvent =
  | { kind: 'transcript'; t: number; segment: TranscriptSegment }
  | { kind: 'trigger'; t: number; payload: InterventionPayload }
  | { kind: 'card'; t: number; card: HelpCard }
  | { kind: 'card_dismissed'; t: number; cardId: string; how: 'button' | 'timeout' }
  | { kind: 'stt_status'; t: number; status: string; detail?: string }
  | { kind: 'llm_error'; t: number; provider: string; error: string };
```

## 9. Sources

1. McDaniel, B., D'Mello, S., King, B., Chipman, P., Tapp, K., and Graesser, A. (2007). Facial features for affective state detection in learning environments. *Proceedings of the 29th Annual Meeting of the Cognitive Science Society.* https://escholarship.org/content/qt9w00945d/qt9w00945d.pdf (confusion = AU4 + AU7 + absence of AU12; expression duration ~3 s).
2. D'Mello, S., and Graesser, A. (2012). Dynamics of affective states during complex learning. *Learning and Instruction, 22*(2), 145–157. https://doi.org/10.1016/j.learninstruc.2011.10.001 (abstract and preview read; confusion–engagement oscillations; confusion arises and decays within seconds).
3. Turrisi, R., et al. (2026). Blendshape features meet action units: a clinical mapping for enhancing facial expression analysis. *Computers in Human Behavior Reports* (pre-proof). https://doi.org/10.1016/j.chbr.2026.101125 (blendshape-to-AU expert mapping).
4. Sale, C., et al. (2026). Facial movement dynamics reveal workload during complex multitasking. arXiv:2603.17767. https://arxiv.org/abs/2603.17767 (poor cross-person generalisation; brief personal calibration helps).
5. Soukupová, T., and Čech, J. (2016). Real-time eye blink detection using facial landmarks. *21st Computer Vision Winter Workshop.* https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf (EAR formula, 0.2 baseline threshold, blink 100–400 ms).
6. Abe, T. (2023). PERCLOS-based technologies for detecting drowsiness: current evidence and future directions. *Sleep Advances, 4*(1), zpad006. https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/ (PERCLOS definition; fast-closure cut-offs 250–500 ms; microsleep > 500 ms).
7. Dasgupta, A., George, A., Happy, S. L., and Routray, A. A vision based system for monitoring the loss of attention in automotive drivers. arXiv:1505.03352. https://arxiv.org/abs/1505.03352 (PERCLOS P80, 15% drowsiness threshold, 3-min window).
8. Ortubay, A. S., Parra, L. C., and Madsen, J. (2024). Real-time estimation of overt attention from dynamic features of the face using deep-learning. arXiv:2409.13084. https://arxiv.org/abs/2409.13084 (eye, brow and head movements predict attention to educational video in 10-s windows).
9. Gupta, A., D'Cunha, A., Awasthi, K., and Balasubramanian, V. DAiSEE: Towards user engagement recognition in the wild. arXiv:1609.01885. https://arxiv.org/abs/1609.01885 (benchmark dataset for boredom, confusion, engagement, frustration; suggested for future offline evaluation).
10. MediaPipe Face Landmarker for Web. https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker/web_js (478 landmarks, 52 blendshapes, transformation matrix, VIDEO mode).
11. MDN, SpeechRecognition. https://developer.mozilla.org/en-US/docs/Web/API/SpeechRecognition (server-based by default on some browsers, `processLocally`, `start()` with an audio track).
12. MDN, `getDisplayMedia`. https://developer.mozilla.org/en-US/docs/Web/API/MediaDevices/getDisplayMedia (tab/system audio capture).
13. Chrome for Developers, Timer throttling in Chrome 88. https://developer.chrome.com/blog/timer-throttling-in-chrome-88 and MDN `requestAnimationFrame` (background throttling).
14. Chrome for Developers, Document Picture-in-Picture. https://developer.chrome.com/docs/web-platform/document-picture-in-picture (always-on-top HTML window, Chrome 116+).
15. Chrome for Developers, `chrome.sidePanel` and `chrome.tabCapture` references, and Chrome Web Store registration. https://developer.chrome.com/docs/extensions/reference/api/sidePanel, https://developer.chrome.com/docs/extensions/reference/api/tabCapture, https://developer.chrome.com/docs/webstore/register (extension trade-offs; registration fee).
16. GitHub Docs, What is GitHub Pages. https://docs.github.com/en/pages/getting-started-with-github-pages/about-github-pages (Pages on private repos needs a paid plan).
17. Groq, Rate limits; OpenAI compatibility; Structured outputs. https://console.groq.com/docs/rate-limits, https://console.groq.com/docs/openai, https://console.groq.com/docs/structured-outputs.
18. Google, Gemini API rate limits and OpenAI compatibility. https://ai.google.dev/gemini-api/docs/rate-limits, https://ai.google.dev/gemini-api/docs/openai.
19. Chrome for Developers, Prompt API and Summarizer API. https://developer.chrome.com/docs/ai/prompt-api, https://developer.chrome.com/docs/ai/summarizer-api (built-in Gemini Nano, hardware requirements).
20. Hugging Face Transformers.js docs (https://huggingface.co/docs/transformers.js/index), WebLLM (https://github.com/mlc-ai/web-llm) and Moonshine (https://github.com/moonshine-ai/moonshine) for local inference options.

21. Bradley, R. A., and Terry, M. E. (1952). Rank analysis of incomplete block designs: I. The method of paired comparisons. *Biometrika, 39*(3/4), 324–345. https://bibbase.org/network/publication/bradley-terry-rankanalysisofincompleteblockdesignsithemethodofpairedcomparisons-1952 (paired-comparison model used for the wording ranking).
22. Peduzzi, P., Concato, J., Kemper, E., Holford, T. R., and Feinstein, A. R. (1996). A simulation study of the number of events per variable in logistic regression analysis. *Journal of Clinical Epidemiology, 49*(12), 1373–1379. https://pubmed.ncbi.nlm.nih.gov/8970487/ (the "10 events per variable" rule of thumb).
23. van Smeden, M., et al. (2016). No rationale for 1 variable per 10 events criterion for binary logistic regression analysis. *BMC Medical Research Methodology, 16*, 163. https://pmc.ncbi.nlm.nih.gov/articles/PMC5122171 (the rule's evidence is weak; total sample size and covariate structure also matter).

## 10. Known limitations and evaluation plan

The score weights and offsets are literature-ordered heuristics, not fitted parameters. No public dataset pairs MediaPipe blendshapes with lecture-time confusion labels, so the engine logs every telemetry summary and card locally for later fitting, and the diagnostic panel's override sliders allow deterministic tests of the trigger logic without a camera. DAiSEE is the most suitable public dataset for an offline replay benchmark, since it labels confusion and engagement in webcam video of people watching educational content. The gaze gain constants assume a laptop webcam directly above the screen.

## 11. Learning from feedback (study mode)

The project requires collecting data and training a model, so the engine adds two small supervised models on top of the pre-trained ones instead of retraining MediaPipe, Whisper or the LLM. MediaPipe's face model ships without its training data and has no fine-tuning path in its documentation, and the Gemini API currently offers no fine-tuning, so the learnable part is the decision layer: whether a card should appear at all, and how it should be worded.

**Card gate.** Every trigger records a 12-number feature vector (`src/learning/features.ts`): the trigger type, the confusion and drift scores, the peak confusion and the mean brow, squint and smile z-scores over the last 8 s (attending frames only), the share of the last 30 s spent attending, the drift episode length, the time since the previous card, the speech rate and the time into the session. The listener rates each card live with thumbs up or down (or Y / N), and can confirm or correct the rating after the talk. A logistic regression on standardised features (`training/train_toffee.py`, scikit-learn, class-balanced, L2) predicts P(useful). In *Learned gate* mode the engine computes the same probability in the browser (`src/learning/CardGate.ts`) and hides the card, without calling the LLM, when it falls below the threshold (0.5 by default). Manual requests are never gated. Cards rated while a gate was active are excluded from training by default, because they are a pre-filtered sample.

**Wording preference.** Four styles change only the prompt instruction and the length limits (`src/learning/styles.ts`): standard, concise (2 bullets of 12 words), detailed (one extra, longer bullet) and example-first. During collection every live card uses the standard style, so ratings measure timing rather than wording. In the post-session review, each card is shown next to an alternative written in a randomly chosen other style; the two are placed left and right at random and the styles are not named, so the choice is blind. A Bradley–Terry model (a logistic regression on the difference of style indicators, with ties counted as half a win each) ranks the styles, overall and per card type when there are at least ten comparisons of that type. The training report checks for position bias (left chosen about half the time) and for a familiarity bias towards the version seen live.

**Data and evaluation.** Session files contain only numbers, card text and the transcript slice the card was written from; video and landmarks never leave the device. Each file records a fingerprint of the sensing and trigger settings, so sessions recorded with different thresholds can be told apart, and the sensing settings should be frozen before collection starts. The script evaluates the gate with leave-one-participant-out cross-validation (or stratified k-fold within one person) and reports AUC, the share of useful cards kept, the share of unhelpful cards removed and the precision of shown cards against the current show-everything behaviour. It refuses to fit a gate with fewer than five ratings in either class, and warns below the common rule of thumb of about ten cases in the smaller class per weight (Peduzzi et al., 1996), whose evidence base is itself debated (van Smeden et al., 2016).
