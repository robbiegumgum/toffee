// Chrome Web Speech API with an uptime supervisor (auto-restart + watchdog). ARCHITECTURE.md §3.
import { STT } from '../config';
import type { TranscriptionEvents, TranscriptionProvider } from '../types';
import { newId } from '../util/math';
import { AudioLevelMeter } from './audio';

/* Minimal typings for the Web Speech API (not in lib.dom for all TS versions). */
interface SRAlternative { transcript: string }
interface SRResult { isFinal: boolean; 0: SRAlternative; length: number }
interface SREvent { resultIndex: number; results: { length: number; [i: number]: SRResult } }
interface SRErrorEvent { error: string; message?: string }
interface SR {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  processLocally?: boolean;
  onresult: ((e: SREvent) => void) | null;
  onerror: ((e: SRErrorEvent) => void) | null;
  onend: (() => void) | null;
  onstart: (() => void) | null;
  start(track?: MediaStreamTrack): void;
  stop(): void;
  abort(): void;
}
interface SRStatic {
  new (): SR;
  available?: (opts: { langs: string[]; processLocally: boolean }) => Promise<string>;
}

export function speechRecognitionCtor(): SRStatic | undefined {
  const w = globalThis as unknown as { SpeechRecognition?: SRStatic; webkitSpeechRecognition?: SRStatic };
  return w.SpeechRecognition ?? w.webkitSpeechRecognition;
}

const FATAL = new Set(['not-allowed', 'service-not-allowed', 'language-not-supported']);

export class WebSpeechProvider implements TranscriptionProvider {
  readonly name = 'web-speech';
  private rec: SR | null = null;
  private events: TranscriptionEvents | null = null;
  private running = false;
  private backoff = STT.restartBaseMs;
  private lastResultAt = 0;
  private segStart: number | null = null;
  private interimId = newId('seg');
  private watchdog: number | null = null;
  private meter: AudioLevelMeter | null = null;
  private track?: MediaStreamTrack;
  private usingTrack = false;
  restarts = 0;
  onDevice = false;

  /**
   * @param preferOnDevice probe for an installed on-device language pack and use it. Off by default:
   * in testing, `SpeechRecognition.available({ processLocally: true })` crashed a headless Chromium
   * build without the on-device service, so the probe is opt-in.
   */
  constructor(private readonly now: () => number, private readonly lang = 'en-US', private readonly preferOnDevice = false) {}

  async start(events: TranscriptionEvents, audioTrack?: MediaStreamTrack): Promise<void> {
    const Ctor = speechRecognitionCtor();
    if (!Ctor) {
      events.onStatus('error', 'Web Speech API not supported in this browser');
      return;
    }
    this.events = events;
    this.track = audioTrack;
    this.running = true;
    this.onDevice = false;
    if (this.preferOnDevice && Ctor.available) {
      try {
        this.onDevice = (await Ctor.available({ langs: [this.lang], processLocally: true })) === 'available';
      } catch {
        this.onDevice = false;
      }
    }
    if (audioTrack) this.meter = new AudioLevelMeter(new MediaStream([audioTrack]));
    else {
      try {
        const mic = await navigator.mediaDevices.getUserMedia({ audio: true });
        this.meter = new AudioLevelMeter(mic, true);
      } catch {
        /* meter is optional; recognition requests the mic itself */
      }
    }
    this.lastResultAt = this.now();
    this.spawn();
    this.watchdog = window.setInterval(() => this.checkWatchdog(), 2_000);
  }

  stop(): void {
    this.running = false;
    if (this.watchdog !== null) clearInterval(this.watchdog);
    this.watchdog = null;
    this.rec?.abort();
    this.rec = null;
    this.meter?.close();
    this.meter = null;
    this.events?.onStatus('stopped');
  }

  private spawn(): void {
    const Ctor = speechRecognitionCtor()!;
    const rec = new Ctor();
    rec.lang = this.lang;
    rec.continuous = true;
    rec.interimResults = true;
    if (this.onDevice && 'processLocally' in rec) rec.processLocally = true;
    rec.onstart = () => {
      // Back-off is reset only when results arrive, so a start→end loop cannot spin fast.
      this.events?.onStatus('listening', `${this.usingTrack ? 'tab/system audio' : 'microphone'}${this.onDevice ? ', on-device' : ''}`);
    };
    rec.onresult = (e) => this.handleResult(e);
    rec.onerror = (e) => {
      if (FATAL.has(e.error)) {
        this.running = false;
        this.events?.onStatus('error', `${e.error}${e.message ? `: ${e.message}` : ''}`);
      } else if (e.error !== 'no-speech' && e.error !== 'aborted') {
        this.events?.onStatus('restarting', e.error);
      }
    };
    rec.onend = () => {
      if (this.rec !== rec) return;
      this.flushInterim();
      if (!this.running) return;
      this.restarts++;
      this.events?.onStatus('restarting', `session ended, restart #${this.restarts} in ${this.backoff} ms`);
      const wait = this.backoff;
      this.backoff = Math.min(this.backoff * 2, STT.restartMaxMs);
      setTimeout(() => this.running && this.spawn(), wait);
    };
    this.rec = rec;
    this.events?.onStatus('starting');
    try {
      if (this.track) {
        try {
          rec.start(this.track);
          this.usingTrack = true;
        } catch {
          // Browser does not accept a track: fall back to the default microphone.
          this.usingTrack = false;
          rec.start();
          this.events?.onStatus('starting', 'audio-track input unsupported; using microphone');
        }
      } else {
        rec.start();
      }
    } catch (err) {
      this.events?.onStatus('restarting', (err as Error).message);
    }
  }

  private handleResult(e: SREvent): void {
    const t = this.now();
    this.lastResultAt = t;
    this.backoff = STT.restartBaseMs;
    for (let i = e.resultIndex; i < e.results.length; i++) {
      const r = e.results[i];
      const text = r[0]?.transcript ?? '';
      this.segStart ??= t - Math.max(500, (text.split(/\s+/).length / 2.5) * 1000);
      this.events?.onSegment({ id: this.interimId, tStart: this.segStart, tEnd: t, text, final: r.isFinal, source: this.name });
      if (r.isFinal) {
        this.segStart = null;
        this.interimId = newId('seg');
      }
    }
  }

  private flushInterim(): void {
    this.segStart = null;
    this.interimId = newId('seg');
  }

  /** Force a restart if no results arrive for a while although there is speech energy. */
  private checkWatchdog(): void {
    if (!this.running || !this.rec) return;
    const silentFor = this.now() - this.lastResultAt;
    const speaking = this.meter ? this.meter.recentlyAbove(STT.speechRms, 3_000) : true;
    if (silentFor > STT.watchdogSilentMs && speaking) {
      this.lastResultAt = this.now();
      this.events?.onStatus('restarting', `watchdog: no results for ${Math.round(silentFor / 1000)} s with speech present`);
      this.rec.abort(); // onend will respawn
    }
  }
}
