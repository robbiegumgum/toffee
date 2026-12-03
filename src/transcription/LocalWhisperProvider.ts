// Fully local speech-to-text with Whisper via Transformers.js (WebGPU when available, else WASM).
// Loaded lazily from the jsDelivr CDN so the default install stays small; audio never leaves the device.
import { STT } from '../config';
import type { TranscriptionEvents, TranscriptionProvider } from '../types';
import { newId } from '../util/math';
import { PcmChunker } from './audio';

const TRANSFORMERS_URL = 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

type AsrPipeline = (audio: Float32Array, opts?: object) => Promise<{ text: string }>;

export class LocalWhisperProvider implements TranscriptionProvider {
  readonly name = 'local-whisper';
  private chunker: PcmChunker | null = null;
  private asr: AsrPipeline | null = null;
  private busy = false;
  private stream: MediaStream | null = null;
  private ownsStream = false;
  dropped = 0;

  constructor(private readonly now: () => number, private readonly model = STT.whisperModel) {}

  async start(events: TranscriptionEvents, audioTrack?: MediaStreamTrack): Promise<void> {
    events.onStatus('starting', `loading ${this.model} (first run downloads the model)`);
    const tf = await import(/* @vite-ignore */ TRANSFORMERS_URL);
    const device = 'gpu' in navigator ? 'webgpu' : 'wasm';
    this.asr = (await tf.pipeline('automatic-speech-recognition', this.model, { device })) as AsrPipeline;
    this.ownsStream = !audioTrack;
    this.stream = audioTrack ? new MediaStream([audioTrack]) : await navigator.mediaDevices.getUserMedia({ audio: true });
    this.chunker = new PcmChunker(this.stream, STT.whisperChunkMs, (pcm, rms) => void this.transcribe(pcm, rms, events));
    events.onStatus('listening', `local ${device}`);
  }

  private async transcribe(pcm: Float32Array, rms: number, events: TranscriptionEvents): Promise<void> {
    const tEnd = this.now();
    if (rms < STT.speechRms / 2) return; // energy VAD: skip silent chunks
    if (this.busy || !this.asr) {
      this.dropped++; // slower than real time: drop rather than build an unbounded backlog
      events.onStatus('listening', `local model behind real time, dropped ${this.dropped} chunk(s)`);
      return;
    }
    this.busy = true;
    try {
      const out = await this.asr(pcm);
      const text = out.text.trim();
      if (text && !/^\[.*\]$/.test(text)) {
        events.onSegment({ id: newId('seg'), tStart: tEnd - STT.whisperChunkMs, tEnd, text, final: true, source: this.name });
      }
    } catch (e) {
      events.onStatus('error', (e as Error).message);
    } finally {
      this.busy = false;
    }
  }

  stop(): void {
    this.chunker?.close();
    this.chunker = null;
    if (this.ownsStream) this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
  }
}
