// Toggleable Live Diagnostic Panel: gauges, sparklines, features, overrides, mock transcript input.
import { DEFAULT_BASELINE, SENSING } from '../config';
import type { OverrideFeatureSource } from '../sensing/sources';
import type { ScoreOverride } from '../sensing/SensingEngine';
import { FEATURE_NAMES, type Baseline, type RawFeatures, type SensingTelemetryFrame } from '../types';

export interface DiagnosticsHandlers {
  onUseOverrideSource(on: boolean): void;
  onScoreOverride(o: ScoreOverride | null): void;
  onMockTranscript(text: string): void;
  onManual(type: 'CLARIFY' | 'RECAP'): void;
}

const el = <K extends keyof HTMLElementTagNameMap>(tag: K, attrs: Record<string, string> = {}, text?: string) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;
  return e;
};

const SLIDERS: { key: keyof RawFeatures; min: number; max: number; step: number }[] = [
  { key: 'browDown', min: 0, max: 1, step: 0.01 },
  { key: 'eyeSquint', min: 0, max: 1, step: 0.01 },
  { key: 'smile', min: 0, max: 1, step: 0.01 },
  { key: 'eyeBlink', min: 0, max: 1, step: 0.01 },
  { key: 'ear', min: 0, max: 0.45, step: 0.005 },
  { key: 'headYaw', min: -60, max: 60, step: 1 },
  { key: 'headPitch', min: -60, max: 60, step: 1 },
  { key: 'irisX', min: 0.2, max: 0.8, step: 0.01 },
];

export class DiagnosticsPanel {
  readonly root = el('section', { class: 'diag', 'aria-label': 'Live diagnostic panel' });
  private history: { t: number; c: number; d: number; att: boolean }[] = [];
  private canvas = el('canvas', { width: '560', height: '120', class: 'spark' }) as HTMLCanvasElement;
  private gauges = el('div', { class: 'gauges' });
  private featTable = el('table', { class: 'feats' });
  private status = el('div', { class: 'diag-status' });
  private triggerList = el('ol', { class: 'trigger-list', reversed: '' });
  private baselineInfo = el('div', { class: 'muted' });

  constructor(private readonly h: DiagnosticsHandlers, private readonly override: OverrideFeatureSource) {
    this.build();
  }

  toggle(force?: boolean): void {
    this.root.hidden = force === undefined ? !this.root.hidden : !force;
  }

  private build(): void {
    const r = this.root;
    r.append(el('h2', {}, 'Live diagnostics'), this.status, this.gauges, this.canvas);
    const legend = el('div', { class: 'legend' });
    legend.innerHTML =
      '<span class="k c">confusion</span> <span class="k d">drift</span> <span class="k a">attention gate off</span> (last 60 s)';
    r.append(legend);

    // Features
    const fd = el('details', { open: '' });
    fd.append(el('summary', {}, 'Extracted features (raw / baseline z)'), this.baselineInfo, this.featTable);
    r.append(fd);

    // Overrides
    const od = el('details');
    od.append(el('summary', {}, 'Manual overrides'));
    const scoreBox = el('div', { class: 'ovr' });
    const mkScore = (label: string, key: 'confusion' | 'drift') => {
      const wrap = el('label');
      const cb = el('input', { type: 'checkbox' }) as HTMLInputElement;
      const sl = el('input', { type: 'range', min: '0', max: '1', step: '0.01', value: '0' }) as HTMLInputElement;
      const out = el('output', {}, '0.00');
      const apply = () => {
        out.textContent = Number(sl.value).toFixed(2);
        this.scoreOverride[key] = cb.checked ? Number(sl.value) : undefined;
        this.emitScoreOverride();
      };
      cb.onchange = apply;
      sl.oninput = apply;
      wrap.append(cb, ` force ${label} `, sl, out);
      return wrap;
    };
    const attWrap = el('label');
    const attSel = el('select') as HTMLSelectElement;
    for (const [v, t] of [['', 'attention: computed'], ['1', 'attention: force ON'], ['0', 'attention: force OFF']]) attSel.append(el('option', { value: v }, t));
    attSel.onchange = () => {
      this.scoreOverride.attending = attSel.value === '' ? undefined : attSel.value === '1';
      this.emitScoreOverride();
    };
    attWrap.append(attSel);
    scoreBox.append(mkScore('confusionScore', 'confusion'), mkScore('driftScore', 'drift'), attWrap);

    const featBox = el('div', { class: 'ovr' });
    const useOv = el('label');
    const useCb = el('input', { type: 'checkbox' }) as HTMLInputElement;
    useCb.onchange = () => this.h.onUseOverrideSource(useCb.checked);
    useOv.append(useCb, ' Use synthetic face features instead of the camera');
    featBox.append(useOv);
    const face = el('label');
    const faceCb = el('input', { type: 'checkbox', checked: '' }) as HTMLInputElement;
    faceCb.onchange = () => (this.override.values.facePresent = faceCb.checked);
    face.append(faceCb, ' face present');
    featBox.append(face);
    for (const s of SLIDERS) {
      const wrap = el('label');
      const v = this.override.values[s.key] as number;
      const sl = el('input', { type: 'range', min: String(s.min), max: String(s.max), step: String(s.step), value: String(v) }) as HTMLInputElement;
      const out = el('output', {}, v.toFixed(2));
      sl.oninput = () => {
        (this.override.values[s.key] as number) = Number(sl.value);
        out.textContent = Number(sl.value).toFixed(2);
      };
      wrap.append(`${s.key} `, sl, out);
      featBox.append(wrap);
    }
    od.append(el('h3', {}, 'Score overrides'), scoreBox, el('h3', {}, 'Synthetic features'), featBox);
    r.append(od);

    // Mock transcript
    const td = el('details', { open: '' });
    td.append(el('summary', {}, 'Mock transcript input'));
    const ta = el('textarea', { rows: '4', placeholder: 'Paste or type lecture text, then Inject. It is timestamped as if spoken over the last few seconds.' }) as HTMLTextAreaElement;
    const inj = el('button', { type: 'button' }, 'Inject');
    inj.onclick = () => {
      if (ta.value.trim()) this.h.onMockTranscript(ta.value.trim());
      ta.value = '';
    };
    const mc = el('button', { type: 'button' }, 'Manual Clarify (C)');
    mc.onclick = () => this.h.onManual('CLARIFY');
    const mr = el('button', { type: 'button' }, 'Manual Recap (R)');
    mr.onclick = () => this.h.onManual('RECAP');
    td.append(ta, el('div', { class: 'row' }));
    (td.lastChild as HTMLElement).append(inj, mc, mr);
    r.append(td);

    const lg = el('details', { open: '' });
    lg.append(el('summary', {}, 'Triggers'), this.triggerList);
    r.append(lg);
  }

  private scoreOverride: ScoreOverride = {};
  private emitScoreOverride(): void {
    const o = this.scoreOverride;
    const any = o.confusion !== undefined || o.drift !== undefined || o.attending !== undefined;
    this.h.onScoreOverride(any ? { ...o } : null);
  }

  setBaseline(b: Baseline): void {
    this.baselineInfo.textContent =
      b.source === 'default'
        ? 'Baseline: population defaults (calibration skipped)'
        : `Baseline: calibrated, ${b.framesUsed}/${b.framesTotal} frames kept (${b.quality})`;
  }

  addTrigger(text: string): void {
    const li = el('li', {}, text);
    this.triggerList.prepend(li);
    while (this.triggerList.children.length > 30) this.triggerList.lastChild?.remove();
  }

  update(f: SensingTelemetryFrame, sttStatus: string): void {
    this.history.push({ t: f.t, c: f.confusionScore, d: f.driftScore, att: f.attentionOnScreen });
    while (this.history.length && f.t - this.history[0].t > 60_000) this.history.shift();
    if (this.root.hidden) return;

    const lowRate = f.sampleRateHz < SENSING.minHealthyHz;
    this.status.innerHTML = '';
    this.status.append(
      el('span', { class: `pill ${f.engineState.toLowerCase()}` }, f.engineState),
      el('span', { class: `pill ${f.attentionOnScreen ? 'on' : 'off'}` }, f.attentionOnScreen ? 'attending' : 'not attending'),
      el('span', { class: `pill ${lowRate ? 'warn' : ''}` }, `${f.sampleRateHz} Hz${lowRate ? ' (throttled! open the card window)' : ''}`),
      el('span', { class: 'pill' }, `source: ${f.source}`),
      el('span', { class: 'pill' }, `STT: ${sttStatus}`),
    );

    this.gauges.innerHTML = '';
    const gauge = (label: string, v: number, cls: string) => {
      const g = el('div', { class: 'gauge' });
      const bar = el('div', { class: `bar ${cls}` });
      bar.style.width = `${Math.round(v * 100)}%`;
      const track = el('div', { class: 'track' });
      track.append(bar);
      g.append(el('span', {}, `${label} ${v.toFixed(2)}`), track);
      return g;
    };
    this.gauges.append(
      gauge('confusionScore', f.confusionScore, 'c'),
      gauge('driftScore', f.driftScore, 'd'),
      gauge('· confusion instant', f.channels.confusionInstant, 'c'),
      gauge('· gaze aversion', f.channels.aversion, 'd'),
      gauge('· PERCLOS / 15%', f.channels.perclos, 'd'),
      gauge('· long closure', f.channels.longClosure, 'd'),
    );

    this.featTable.innerHTML = '<tr><th>feature</th><th>raw</th><th>z</th></tr>';
    for (const k of FEATURE_NAMES) {
      const tr = el('tr');
      tr.append(el('td', {}, k), el('td', {}, f.raw[k].toFixed(3)), el('td', {}, f.normalized[k].toFixed(2)));
      this.featTable.append(tr);
    }
    const tr = el('tr');
    tr.append(el('td', {}, 'gaze yaw / pitch (°)'), el('td', {}, `${f.gazeYawDeg.toFixed(1)} / ${f.gazePitchDeg.toFixed(1)}`), el('td', {}, f.eyesClosed ? 'eyes closed' : ''));
    this.featTable.append(tr);

    this.drawSpark(f.t);
  }

  private drawSpark(now: number): void {
    const c = this.canvas;
    const ctx = c.getContext('2d');
    if (!ctx) return;
    const W = c.width, H = c.height;
    const css = getComputedStyle(this.root);
    ctx.clearRect(0, 0, W, H);
    const x = (t: number) => W - ((now - t) / 60_000) * W;
    ctx.fillStyle = css.getPropertyValue('--gate-off') || 'rgba(200,0,0,.12)';
    for (const p of this.history) if (!p.att) ctx.fillRect(x(p.t), 0, 2, H);
    ctx.strokeStyle = css.getPropertyValue('--muted') || '#888';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(0, H * 0.4);
    ctx.lineTo(W, H * 0.4);
    ctx.stroke();
    ctx.setLineDash([]);
    const line = (key: 'c' | 'd', color: string) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      this.history.forEach((p, i) => (i ? ctx.lineTo(x(p.t), H - p[key] * H) : ctx.moveTo(x(p.t), H - p[key] * H)));
      ctx.stroke();
    };
    line('c', css.getPropertyValue('--conf').trim() || '#d97706');
    line('d', css.getPropertyValue('--drift').trim() || '#2563eb');
  }
}

export const DEFAULT_OVERRIDE_VALUES: RawFeatures = { facePresent: true, ...DEFAULT_BASELINE.median };
