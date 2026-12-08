// App shell: consent + calibration, sensing loop, live transcription, context + LLM card loop,
// always-on-top card window, settings, and the Live Diagnostic Panel.
import './style.css';
import { CardView } from './cards/CardView';
import { InterventionController, type InterventionHooks } from './cards/InterventionController';
import { CALIBRATION, CONTEXT } from './config';
import { HybridContextStrategy, RawSliceContextStrategy, RollingSummary } from './context/ContextManager';
import { ChromeBuiltInProvider, defaultCloudProviders, ProviderChain } from './llm/providers';
import { bestStyle, gateProbability, parseModel, type ToffeeModel } from './learning/CardGate';
import { extractGateFeatures, FrameHistory } from './learning/features';
import { StudyRecorder } from './learning/StudyRecorder';
import { EventLog } from './log/EventLog';
import { SensingEngine } from './sensing/SensingEngine';
import { MediaPipeFaceSource, OverrideFeatureSource } from './sensing/sources';
import { captureLectureAudio } from './transcription/audio';
import { LocalWhisperProvider } from './transcription/LocalWhisperProvider';
import { MockTranscriptionProvider } from './transcription/MockTranscriptionProvider';
import { TranscriptBuffer } from './transcription/TranscriptBuffer';
import { WebSpeechProvider } from './transcription/WebSpeechProvider';
import type { ContextStrategy, LLMProvider, StudyMode, SttStatus, TranscriptionProvider, TriggerDecision } from './types';
import { DiagnosticsPanel } from './ui/DiagnosticsPanel';
import { StudyPanel } from './ui/StudyPanel';

const app = document.getElementById('app')!;
const h = (html: string) => {
  const t = document.createElement('template');
  t.innerHTML = html.trim();
  return t.content.firstElementChild as HTMLElement;
};

// ---------- settings (stored only in this browser) ----------
const store = {
  get: (k: string) => {
    try {
      return localStorage.getItem(`toffee.${k}`) ?? undefined;
    } catch {
      return undefined;
    }
  },
  set: (k: string, v: string) => {
    try {
      localStorage.setItem(`toffee.${k}`, v);
    } catch {
      /* storage unavailable */
    }
  },
};
const env = import.meta.env as Record<string, string | undefined>;
const groqKey = () => store.get('groqKey') || env.VITE_GROQ_API_KEY || undefined;
const geminiKey = () => store.get('geminiKey') || env.VITE_GEMINI_API_KEY || undefined;

// ---------- core objects ----------
const log = new EventLog();
const transcript = new TranscriptBuffer();
const history = new FrameHistory(); // last minute of telemetry, for the per-trigger feature vector
const override = new OverrideFeatureSource();
const video = document.createElement('video');
video.className = 'preview';
const camera = new MediaPipeFaceSource(video);
let sttStatus: SttStatus = 'idle';
let sttDetail = '';

const builtIn = new ChromeBuiltInProvider();
const cloud = defaultCloudProviders({ groq: groqKey, gemini: geminiKey });
const chain = new ProviderChain([], (provider, error) => log.push({ kind: 'llm_error', t: engine.now(), provider, error }));
function configureChain(): void {
  const order: LLMProvider[] = [...cloud];
  if (store.get('useBuiltIn') === '1') order.push(builtIn);
  chain.providers = order;
}
configureChain();

const summary = new RollingSummary(transcript, async (previous, newText) => {
  const out = await chain.generate({ kind: 'summary', summaryInput: { previous, newText } });
  return { summary: out.result.summary!, provider: out.result.provider };
});
const strategies: Record<string, ContextStrategy> = {
  hybrid: new HybridContextStrategy(transcript, summary),
  'raw-slice': new RawSliceContextStrategy(transcript),
};
const cardView = new CardView();
let controller: InterventionController;
function configureController(): void {
  const strat = strategies[store.get('contextStrategy') ?? 'hybrid'] ?? strategies.hybrid;
  controller = new InterventionController(strat, chain, cardView, log, () => engine.now(), studyHooks);
}

const engine: SensingEngine = new SensingEngine(override, {
  clarifyWords: (): number => {
    const t = engine.now();
    return transcript.wordsBetween(t - CONTEXT.clarifyMaxWindowMs, t);
  },
  onFrame: (f) => {
    history.push(f);
    panel.update(f, `${sttStatus}${sttDetail ? ` (${sttDetail})` : ''}`);
    controller.onFrame(f);
  },
  onTrigger: (d) => void handleTrigger(d),
  onCalibration: (p, b) => {
    calBar.style.width = `${Math.round(p * 100)}%`;
    if (b) {
      panel.setBaseline(b);
      recorder.setBaseline(b);
      calText.textContent =
        b.source === 'default'
          ? b.framesTotal > 0
            ? 'No usable face frames during calibration, so the default baseline is in use. Check lighting and framing, then recalibrate.'
            : 'Using default baseline.'
          : `Calibrated (${b.quality}, ${b.framesUsed}/${b.framesTotal} frames kept).`;
    }
  },
});

// ---------- study mode: feedback recording, learned card gate, wording style ----------
const previousSession = StudyRecorder.loadSaved(); // read before this session overwrites it
const recorder = new StudyRecorder(store.get('participant') ?? '', (store.get('studyMode') as StudyMode) ?? 'collect', () => engine.now());
function loadModel(): ToffeeModel | null {
  try {
    const raw = store.get('model');
    return raw ? parseModel(JSON.parse(raw)) : null;
  } catch {
    return null;
  }
}
let model: ToffeeModel | null = loadModel();
let lastCardAt: number | null = null;
const studyHooks: InterventionHooks = {
  beforeGenerate: (d, payload) => {
    const t = engine.now();
    const features = extractGateFeatures(history, d, {
      now: t,
      sessionStart: recorder.session.startedAtMs,
      lastCardAt,
      wordsLast60s: transcript.wordsBetween(t - 60_000, t),
    });
    const mode = recorder.session.mode;
    // Manual requests are never gated: the user asked for them.
    const p = !d.manual && model?.gate ? gateProbability(model.gate, features) : null;
    const show = mode !== 'gate' || p === null || p >= model!.gate!.threshold;
    // Collect mode always uses the standard wording so the ratings are about timing, not style.
    const style = mode === 'gate' ? bestStyle(model?.styles, d.type) : 'standard';
    recorder.addTrigger(d, payload, features, p, show, style);
    log.push({ kind: 'gate', t, triggerId: payload.triggerId, mode, p, show, style });
    return { show, style };
  },
  onCard: (card, _payload, replaces) => recorder.attachCard(card, replaces),
  onShown: (cardId, t) => {
    lastCardAt = t;
    recorder.markShown(cardId, t);
  },
};
log.onEvent((e) => {
  if (e.kind === 'card_dismissed') recorder.dismissed(e.cardId, e.how, e.t);
});
cardView.onFeedback = (cardId, rating) => {
  if (recorder.rate(cardId, rating, 'live')) log.push({ kind: 'card_feedback', t: engine.now(), cardId, rating, source: 'live' });
};
configureController();

const mock = new MockTranscriptionProvider(() => engine.now());
let stt: TranscriptionProvider | null = null;
const sttEvents = {
  onSegment: (s: Parameters<TranscriptBuffer['add']>[0]) => transcript.add(s),
  onStatus: (s: SttStatus, detail?: string) => {
    sttStatus = s;
    sttDetail = detail ?? '';
    log.push({ kind: 'stt_status', t: engine.now(), status: s, detail });
    sttStatusEl.textContent = `Transcription: ${s}${detail ? ` (${detail})` : ''}`;
  },
};

transcript.onChange((s) => {
  if (s.final) log.push({ kind: 'transcript', t: s.tEnd, segment: s });
  renderTranscript();
});
// Rolling summary budget check every 15 s (it only calls the LLM every ≥180 s with ≥250 new words).
setInterval(() => {
  void summary.maybeRefresh(engine.now()).then((ran) => {
    if (ran) log.push({ kind: 'summary', t: engine.now(), summary: summary.text, provider: summary.provider });
  });
}, 15_000);

const panel = new DiagnosticsPanel(
  {
    onUseOverrideSource: async (on) => {
      await engine.setSource(on ? override : camera).catch((e: Error) => alertBox(`Camera error: ${e.message}`));
    },
    onScoreOverride: (o) => (engine.scoreOverride = o),
    onMockTranscript: (text) => {
      if (!stt) void mock.start(sttEvents);
      mock.inject(text);
    },
    onManual: (type) => engine.requestManual(type),
  },
  override,
);

async function handleTrigger(d: TriggerDecision): Promise<void> {
  const secs = (ms: number) => (ms / 1000).toFixed(1);
  panel.addTrigger(
    `${secs(d.firedAt)} s ${d.type}${d.manual ? ' (manual)' : ''} window ${secs(d.windowStart)}–${secs(d.windowEnd)} s, conf ${d.scores.confusion.toFixed(2)}, drift ${d.scores.drift.toFixed(2)}${d.holdUntilReturn ? ', held until return' : ''}`,
  );
  const card = await controller.handle(d);
  if (!card) {
    const p = recorder.session.cards.at(-1)?.gateP;
    panel.addTrigger(`   → hidden by the learned gate (p = ${p?.toFixed(2) ?? '?'})`);
    return;
  }
  panel.addTrigger(
    `   → card "${card.title}" via ${card.provider}${card.degraded ? ' (fallback)' : ''} in ${Math.round(card.latency.requestToResponseMs)} ms`,
  );
}

// ---------- layout ----------
const header = h(`<header class="row" style="justify-content:space-between">
  <h1>Toffee Engine</h1>
  <div class="row">
    <button id="pipBtn" type="button" title="Always-on-top window for cards; keeps sensing at full rate while you watch the talk">Open card window</button>
    <button id="toggleDiag" type="button">Diagnostics (D)</button>
  </div>
</header>`);
const onboarding = h(`<section class="box">
  <h2>1. Start sensing</h2>
  <p class="muted">Toffee watches facial cues locally to notice confusion or drifting attention. Video frames and face landmarks are processed on this device and never leave it.</p>
  <label class="row"><input type="checkbox" id="consent" /> I agree to local webcam analysis for this session.</label>
  <div class="row">
    <button class="primary" id="startFull" type="button" disabled>Start + calibrate (${CALIBRATION.fullDurationMs / 1000} s)</button>
    <button id="startQuick" type="button" disabled>Quick calibrate (${CALIBRATION.quickDurationMs / 1000} s)</button>
    <button id="startSkip" type="button" disabled>Skip / Use default</button>
    <button id="startNoCam" type="button">No camera (synthetic features)</button>
    <button id="recal" type="button" hidden>Recalibrate</button>
  </div>
  <div class="video-wrap" style="margin-top:10px">
    <div id="videoSlot"></div>
    <div>
      <div class="muted" id="calText">During calibration, look at the talk as you normally would.</div>
      <div class="progress"><div id="calBar"></div></div>
    </div>
  </div>
</section>`);
const sttBox = h(`<section class="box">
  <h2>2. Transcribe the talk</h2>
  <div class="row">
    <select id="sttProvider">
      <option value="web-speech">Chrome speech recognition (fast)</option>
      <option value="local-whisper">Local Whisper (private, slower)</option>
    </select>
    <select id="audioSource">
      <option value="tab">Lecture tab / system audio</option>
      <option value="mic">Microphone</option>
    </select>
    <button class="primary" id="sttStart" type="button">Start transcription</button>
    <button id="sttStop" type="button">Stop</button>
  </div>
  <div class="muted" id="sttStatus">Transcription: idle</div>
  <div class="transcript" id="transcript"></div>
</section>`);
const settings = h(`<section class="box">
  <details>
    <summary>3. Card generation settings (free API keys stay in this browser)</summary>
    <div class="row"><label style="flex:1">Groq API key <input type="password" id="groqKey" autocomplete="off" /></label></div>
    <div class="row"><label style="flex:1">Gemini API key (fallback) <input type="password" id="geminiKey" autocomplete="off" /></label></div>
    <label class="row"><input type="checkbox" id="useBuiltIn" /> Also try Chrome's built-in on-device model when available</label>
    <label class="row"><input type="checkbox" id="sttOnDevice" /> Prefer on-device Chrome speech recognition when a language pack is installed (experimental)</label>
    <div class="row">
      <label>Context strategy
        <select id="contextStrategy"><option value="hybrid">Hybrid (summary + slice + retrieval)</option><option value="raw-slice">Raw slice only (benchmark)</option></select>
      </label>
      <button id="saveSettings" type="button">Save</button>
      <span class="muted" id="providerStatus"></span>
    </div>
    <p class="muted">Without a key, cards are produced by the offline extractive summariser.</p>
  </details>
</section>`);

const study = new StudyPanel({
  recorder,
  previous: previousSession,
  store,
  getModel: () => model,
  setModel: (m) => {
    model = m;
    store.set('model', m ? JSON.stringify(m) : '');
  },
  generateAlternative: async (payload, style) => {
    const out = await chain.generate({ kind: 'card', payload: { ...payload, style } });
    const c = out.result.card!;
    return { title: c.title, bullets: c.bullets, terms: c.terms, provider: out.result.provider, degraded: out.degraded };
  },
  onReviewRating: (cardId, rating) => log.push({ kind: 'card_feedback', t: engine.now(), cardId, rating, source: 'review' }),
  onComparison: (c) =>
    c.comparison &&
    log.push({ kind: 'style_comparison', t: engine.now(), cardId: c.cardId!, shown: c.style, alternative: c.comparison.alternative, winner: c.comparison.winner }),
});

app.append(header, onboarding, sttBox, settings, study.root, panel.root);
onboarding.querySelector('#videoSlot')!.append(video);
const $ = <T extends HTMLElement>(root: HTMLElement, sel: string) => root.querySelector(sel) as T;
const calBar = $<HTMLElement>(onboarding, '#calBar');
const calText = $<HTMLElement>(onboarding, '#calText');
const sttStatusEl = $<HTMLElement>(sttBox, '#sttStatus');
const consent = $<HTMLInputElement>(onboarding, '#consent');
const startBtns = ['#startFull', '#startQuick', '#startSkip'].map((s) => $<HTMLButtonElement>(onboarding, s));
consent.onchange = () => startBtns.forEach((b) => (b.disabled = !consent.checked));

function alertBox(msg: string): void {
  calText.textContent = msg;
}

let started = false;
async function startSession(mode: 'full' | 'quick' | 'skip' | 'nocam'): Promise<void> {
  try {
    await engine.setSource(mode === 'nocam' ? override : camera);
  } catch (e) {
    alertBox(`Camera unavailable (${(e as Error).message}). Using synthetic features instead.`);
    await engine.setSource(override);
  }
  if (!started) engine.start();
  started = true;
  $<HTMLButtonElement>(onboarding, '#recal').hidden = false;
  if (mode === 'full') engine.calibrate(CALIBRATION.fullDurationMs);
  else if (mode === 'quick') engine.calibrate(CALIBRATION.quickDurationMs);
  else engine.useDefaultBaseline();
}

$<HTMLButtonElement>(onboarding, '#startFull').onclick = () => startSession('full');
$<HTMLButtonElement>(onboarding, '#startQuick').onclick = () => startSession('quick');
$<HTMLButtonElement>(onboarding, '#startSkip').onclick = () => startSession('skip');
$<HTMLButtonElement>(onboarding, '#startNoCam').onclick = () => startSession('nocam');
$<HTMLButtonElement>(onboarding, '#recal').onclick = () => engine.calibrate(CALIBRATION.fullDurationMs);
$<HTMLButtonElement>(header, '#toggleDiag').onclick = () => panel.toggle();

// ---------- transcription ----------
$<HTMLButtonElement>(sttBox, '#sttStart').onclick = async () => {
  stt?.stop();
  const which = $<HTMLSelectElement>(sttBox, '#sttProvider').value;
  const src = $<HTMLSelectElement>(sttBox, '#audioSource').value;
  let track: MediaStreamTrack | undefined;
  if (src === 'tab') {
    try {
      track = await captureLectureAudio();
      track.addEventListener('ended', () => sttEvents.onStatus('error', 'audio sharing stopped'));
    } catch (e) {
      sttEvents.onStatus('error', `${(e as Error).message}; falling back to microphone`);
    }
  }
  stt =
    which === 'local-whisper'
      ? new LocalWhisperProvider(() => engine.now())
      : new WebSpeechProvider(() => engine.now(), 'en-US', store.get('sttOnDevice') === '1');
  try {
    await stt.start(sttEvents, track);
  } catch (e) {
    sttEvents.onStatus('error', (e as Error).message);
  }
};
$<HTMLButtonElement>(sttBox, '#sttStop').onclick = () => {
  stt?.stop();
  stt = null;
};

function renderTranscript(): void {
  const box = $<HTMLElement>(sttBox, '#transcript');
  const segs = transcript.segments().slice(-40);
  box.innerHTML = '';
  for (const s of segs) {
    const span = document.createElement('span');
    span.className = s.final ? '' : 'interim';
    span.textContent = s.text + ' ';
    box.append(span);
  }
  box.scrollTop = box.scrollHeight;
}

// ---------- settings ----------
const groqInput = $<HTMLInputElement>(settings, '#groqKey');
const geminiInput = $<HTMLInputElement>(settings, '#geminiKey');
const builtInCb = $<HTMLInputElement>(settings, '#useBuiltIn');
const ctxSel = $<HTMLSelectElement>(settings, '#contextStrategy');
groqInput.value = store.get('groqKey') ?? '';
geminiInput.value = store.get('geminiKey') ?? '';
builtInCb.checked = store.get('useBuiltIn') === '1';
const sttOnDeviceCb = $<HTMLInputElement>(settings, '#sttOnDevice');
sttOnDeviceCb.checked = store.get('sttOnDevice') === '1';
ctxSel.value = store.get('contextStrategy') ?? 'hybrid';
async function refreshProviderStatus(): Promise<void> {
  const st = await chain.status();
  $<HTMLElement>(settings, '#providerStatus').textContent =
    st.map((s) => `${s.name}: ${s.available ? (s.backoffMs ? `backing off ${Math.ceil(s.backoffMs / 1000)} s` : 'ready') : 'off'}`).join(' · ') +
    ' · extractive: ready';
}
$<HTMLButtonElement>(settings, '#saveSettings').onclick = () => {
  store.set('groqKey', groqInput.value.trim());
  store.set('geminiKey', geminiInput.value.trim());
  store.set('useBuiltIn', builtInCb.checked ? '1' : '0');
  store.set('sttOnDevice', sttOnDeviceCb.checked ? '1' : '0');
  store.set('contextStrategy', ctxSel.value);
  configureChain();
  configureController();
  void refreshProviderStatus();
};
void refreshProviderStatus();
setInterval(() => void refreshProviderStatus(), 5_000);

// ---------- always-on-top card window (Document Picture-in-Picture) ----------
interface DocPiP {
  requestWindow(opts: { width: number; height: number }): Promise<Window>;
}
$<HTMLButtonElement>(header, '#pipBtn').onclick = async () => {
  const dpip = (window as unknown as { documentPictureInPicture?: DocPiP }).documentPictureInPicture;
  if (!dpip) {
    alertBox('This browser has no Document Picture-in-Picture (Chrome 116+). Cards stay in this tab.');
    return;
  }
  const pip = await dpip.requestWindow({ width: 380, height: 320 });
  for (const sheet of [...document.styleSheets]) {
    try {
      const st = pip.document.createElement('style');
      st.textContent = [...sheet.cssRules].map((r) => r.cssText).join('\n');
      pip.document.head.append(st);
    } catch {
      /* cross-origin sheet */
    }
  }
  pip.document.body.classList.add('toffee-pip');
  pip.document.title = 'Toffee cards';
  cardView.mount(pip.document);
  pip.addEventListener('keydown', onKey);
  engine.scheduler.setHost(pip); // the PiP window stays visible, so sensing is not throttled
  pip.addEventListener('pagehide', () => {
    cardView.mount(document);
    engine.scheduler.setHost(null);
  });
};

function onKey(e: KeyboardEvent): void {
  const tag = (e.target as HTMLElement).tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === 'd' || e.key === 'D') panel.toggle();
  if (e.key === 'c' || e.key === 'C') engine.requestManual('CLARIFY');
  if (e.key === 'r' || e.key === 'R') engine.requestManual('RECAP');
  if (e.key === 'y' || e.key === 'Y' || e.key === 'n' || e.key === 'N') {
    const id = cardView.newestId(); // rate the newest visible card
    if (id) cardView.feedback(id, e.key.toLowerCase() === 'y' ? 'up' : 'down');
  }
}
window.addEventListener('keydown', onKey);

// Local console access for evaluation (e.g. toffee.log.events). Nothing here is sent anywhere.
Object.assign(window, { toffee: { engine, transcript, log, chain, summary, recorder, history } });
