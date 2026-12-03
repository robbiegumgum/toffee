// Audio helpers: input level metering, lecture-audio capture, and 16 kHz PCM chunking for local STT.

export class AudioLevelMeter {
  private ctx: AudioContext;
  private analyser: AnalyserNode;
  private buf: Float32Array<ArrayBuffer>;
  private history: { t: number; rms: number }[] = [];
  private timer: number;

  constructor(private readonly stream: MediaStream, private readonly ownsStream = false) {
    this.ctx = new AudioContext();
    const src = this.ctx.createMediaStreamSource(stream);
    this.analyser = this.ctx.createAnalyser();
    this.analyser.fftSize = 1024;
    this.buf = new Float32Array(this.analyser.fftSize);
    src.connect(this.analyser);
    this.timer = window.setInterval(() => this.poll(), 250);
  }

  rms = 0;

  private poll(): void {
    this.analyser.getFloatTimeDomainData(this.buf);
    let s = 0;
    for (const x of this.buf) s += x * x;
    this.rms = Math.sqrt(s / this.buf.length);
    const now = performance.now();
    this.history.push({ t: now, rms: this.rms });
    while (this.history.length && now - this.history[0].t > 10_000) this.history.shift();
  }

  recentlyAbove(threshold: number, withinMs: number): boolean {
    const now = performance.now();
    return this.history.some((h) => now - h.t <= withinMs && h.rms > threshold);
  }

  close(): void {
    clearInterval(this.timer);
    void this.ctx.close();
    if (this.ownsStream) this.stream.getTracks().forEach((t) => t.stop());
  }
}

/**
 * Ask the user to share the lecture tab (or screen) with audio. Video is required by the API,
 * so the video track is stopped immediately; only the audio track is kept.
 */
export async function captureLectureAudio(): Promise<MediaStreamTrack> {
  const stream = await navigator.mediaDevices.getDisplayMedia({
    video: true,
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false },
    // Chrome-specific hints; ignored elsewhere.
    ...({ systemAudio: 'include', preferCurrentTab: false } as object),
  } as DisplayMediaStreamOptions);
  stream.getVideoTracks().forEach((t) => t.stop());
  const track = stream.getAudioTracks()[0];
  if (!track) throw new Error('No audio was shared. Choose a Chrome tab and tick "Share tab audio".');
  return track;
}

/** Collects mono 16 kHz PCM from a stream and emits fixed-length chunks. */
export class PcmChunker {
  private ctx: AudioContext;
  private node: ScriptProcessorNode;
  private parts: Float32Array[] = [];
  private samples = 0;

  constructor(stream: MediaStream, private readonly chunkMs: number, private readonly onChunk: (pcm: Float32Array, rms: number) => void) {
    this.ctx = new AudioContext({ sampleRate: 16_000 });
    const src = this.ctx.createMediaStreamSource(stream);
    // ScriptProcessor is deprecated but universally available and adequate for 16 kHz mono capture.
    this.node = this.ctx.createScriptProcessor(4096, 1, 1);
    this.node.onaudioprocess = (e) => this.push(e.inputBuffer.getChannelData(0));
    src.connect(this.node);
    this.node.connect(this.ctx.destination);
  }

  private push(data: Float32Array): void {
    this.parts.push(new Float32Array(data));
    this.samples += data.length;
    if (this.samples >= (this.ctx.sampleRate * this.chunkMs) / 1000) {
      const pcm = new Float32Array(this.samples);
      let o = 0;
      for (const p of this.parts) {
        pcm.set(p, o);
        o += p.length;
      }
      this.parts = [];
      this.samples = 0;
      let s = 0;
      for (const x of pcm) s += x * x;
      this.onChunk(pcm, Math.sqrt(s / pcm.length));
    }
  }

  close(): void {
    this.node.disconnect();
    void this.ctx.close();
  }
}
