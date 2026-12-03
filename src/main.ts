// App shell: onboarding/consent, calibration, sensing loop and the Live Diagnostic Panel.
import './style.css';
import { CALIBRATION } from './config';
import { EventLog } from './log/EventLog';
import { SensingEngine } from './sensing/SensingEngine';
import { MediaPipeFaceSource, OverrideFeatureSource } from './sensing/sources';
import { MockTranscriptionProvider } from './transcription/MockTranscriptionProvider';
import { TranscriptBuffer } from './transcription/TranscriptBuffer';
import type { SttStatus, TriggerDecision } from './types';
import { DiagnosticsPanel } from './ui/DiagnosticsPanel';
import { CONTEXT } from './config';

const app = document.getElementById('app')!;
const h = (html: string) => {
  const t = document.createElement('template');
  t.innerHTML = html.trim();
  return t.content.firstElementChild as HTMLElement;
};

// ---------- core objects ----------
const log = new EventLog();
const transcript = new TranscriptBuffer();
const override = new OverrideFeatureSource();
const video = document.createElement('video');
video.className = 'preview';
const camera = new MediaPipeFaceSource(video);
let sttStatus: SttStatus = 'idle';

const engine: SensingEngine = new SensingEngine(override, {
  clarifyWords: (): number => {
    const t = engine.now();
    return transcript.wordsBetween(t - CONTEXT.clarifyMaxWindowMs, t);
  },
  onFrame: (f) => panel.update(f, sttStatus),
  onTrigger: (d) => handleTrigger(d),
  onCalibration: (p, b) => {
    calBar.style.width = `${Math.round(p * 100)}%`;
    if (b) {
      panel.setBaseline(b);
      calText.textContent =
        b.source === 'default'
          ? b.framesTotal > 0
            ? 'No usable face frames during calibration, so the default baseline is in use. Check lighting and framing, then recalibrate.'
            : 'Using default baseline.'
          : `Calibrated (${b.quality}, ${b.framesUsed}/${b.framesTotal} frames kept).`;
    }
  },
});

const mock = new MockTranscriptionProvider(() => engine.now());
transcript.onChange((s) => {
  if (s.final) log.push({ kind: 'transcript', t: s.tEnd, segment: s });
  renderTranscript();
});

const panel = new DiagnosticsPanel(
  {
    onUseOverrideSource: async (on) => {
      await engine.setSource(on ? override : camera).catch((e: Error) => alertBox(`Camera error: ${e.message}`));
    },
    onScoreOverride: (o) => (engine.scoreOverride = o),
    onMockTranscript: (text) => mock.inject(text),
    onManual: (type) => engine.requestManual(type),
  },
  override,
);

function handleTrigger(d: TriggerDecision): void {
  const secs = (ms: number) => (ms / 1000).toFixed(1);
  panel.addTrigger(
    `${secs(d.firedAt)} s ${d.type}${d.manual ? ' (manual)' : ''} window ${secs(d.windowStart)}–${secs(d.windowEnd)} s, conf ${d.scores.confusion.toFixed(2)}, drift ${d.scores.drift.toFixed(2)}${d.holdUntilReturn ? ', held until return' : ''}`,
  );
}

// ---------- layout ----------
const header = h(`<header class="row" style="justify-content:space-between">
  <h1>Toffee Engine</h1>
  <div class="row"><button id="toggleDiag" type="button">Diagnostics (D)</button></div>
</header>`);
const onboarding = h(`<section class="box">
  <h2>Start a session</h2>
  <p class="muted">Toffee watches facial cues locally to notice confusion or drifting attention. Video frames and face landmarks are processed on this device and never leave it.</p>
  <label class="row"><input type="checkbox" id="consent" /> I agree to local webcam analysis for this session.</label>
  <div class="row">
    <button class="primary" id="startFull" type="button" disabled>Start + calibrate (${CALIBRATION.fullDurationMs / 1000} s)</button>
    <button id="startQuick" type="button" disabled>Quick calibrate (${CALIBRATION.quickDurationMs / 1000} s)</button>
    <button id="startSkip" type="button" disabled>Skip / Use default</button>
    <button id="startNoCam" type="button">No camera (synthetic features)</button>
  </div>
  <div class="video-wrap" style="margin-top:10px">
    <div id="videoSlot"></div>
    <div>
      <div class="muted" id="calText">During calibration, look at the talk as you normally would.</div>
      <div class="progress"><div id="calBar"></div></div>
    </div>
  </div>
</section>`);
const transcriptBox = h(`<section class="box"><h2>Transcript</h2><div class="transcript" id="transcript"></div></section>`);

app.append(header, onboarding, transcriptBox, panel.root);
onboarding.querySelector('#videoSlot')!.append(video);
const calBar = onboarding.querySelector('#calBar') as HTMLElement;
const calText = onboarding.querySelector('#calText') as HTMLElement;
const consent = onboarding.querySelector('#consent') as HTMLInputElement;
const startBtns = ['#startFull', '#startQuick', '#startSkip'].map((s) => onboarding.querySelector(s) as HTMLButtonElement);
consent.onchange = () => startBtns.forEach((b) => (b.disabled = !consent.checked));

function alertBox(msg: string): void {
  calText.textContent = msg;
}

async function startSession(mode: 'full' | 'quick' | 'skip' | 'nocam'): Promise<void> {
  try {
    await engine.setSource(mode === 'nocam' ? override : camera);
  } catch (e) {
    alertBox(`Camera unavailable (${(e as Error).message}). Using synthetic features instead.`);
    await engine.setSource(override);
  }
  engine.start();
  await mock.start({
    onSegment: (s) => transcript.add(s),
    onStatus: (s) => (sttStatus = s),
  });
  if (mode === 'full') engine.calibrate(CALIBRATION.fullDurationMs);
  else if (mode === 'quick') engine.calibrate(CALIBRATION.quickDurationMs);
  else engine.useDefaultBaseline();
}

(onboarding.querySelector('#startFull') as HTMLButtonElement).onclick = () => startSession('full');
(onboarding.querySelector('#startQuick') as HTMLButtonElement).onclick = () => startSession('quick');
(onboarding.querySelector('#startSkip') as HTMLButtonElement).onclick = () => startSession('skip');
(onboarding.querySelector('#startNoCam') as HTMLButtonElement).onclick = () => startSession('nocam');
(header.querySelector('#toggleDiag') as HTMLButtonElement).onclick = () => panel.toggle();

function renderTranscript(): void {
  const box = transcriptBox.querySelector('#transcript')!;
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

window.addEventListener('keydown', (e) => {
  const tag = (e.target as HTMLElement).tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA' || e.metaKey || e.ctrlKey || e.altKey) return;
  if (e.key === 'd' || e.key === 'D') panel.toggle();
  if (e.key === 'c' || e.key === 'C') engine.requestManual('CLARIFY');
  if (e.key === 'r' || e.key === 'R') engine.requestManual('RECAP');
});

// Expose for console inspection during evaluation (local only).
Object.assign(window, { toffee: { engine, transcript, log } });
