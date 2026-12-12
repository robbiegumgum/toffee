// Feature sources behind the FaceFeatureSource interface. Frames are processed here and discarded;
// nothing in this file performs network I/O except loading the static model/WASM assets.
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import type { FaceFeatureSource, RawFeatures } from '../types';
import { absentFeatures, extractFeatures } from './features';
import { DEFAULT_BASELINE } from '../config';

const LOCAL_MODEL = '/models/face_landmarker.task';
const REMOTE_MODEL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

async function readPrefixBytes(r: Response, count: number): Promise<Uint8Array> {
  if (r.body) {
    const reader = r.body.getReader();
    const out = new Uint8Array(count);
    let offset = 0;
    try {
      while (offset < count) {
        const { done, value } = await reader.read();
        if (done || !value) break;
        const take = Math.min(value.length, count - offset);
        out.set(value.subarray(0, take), offset);
        offset += take;
      }
    } finally {
      await reader.cancel().catch(() => {});
    }
    return out.subarray(0, offset);
  }
  return new Uint8Array(await r.arrayBuffer()).subarray(0, count);
}

/**
 * Resolves the Face Landmarker .task URL, falling back to the CDN when no local
 * ZIP model bundle exists (e.g. Vite's SPA fallback serving index.html with 200 OK).
 */
export async function resolveModelPath(
  fetchImpl: typeof fetch = fetch,
  localUrl: string = LOCAL_MODEL,
  remoteUrl: string = REMOTE_MODEL,
): Promise<string> {
  try {
    const r = await fetchImpl(localUrl, {
      method: 'GET',
      headers: { Accept: 'application/octet-stream', Range: 'bytes=0-3' },
    });
    if (!r.ok) {
      await r.body?.cancel().catch(() => {});
      return remoteUrl;
    }
    const ct = (r.headers.get('content-type') ?? '').toLowerCase();
    if (ct.includes('text/html') || ct.startsWith('text/') || r.headers.get('content-length') === '0') {
      await r.body?.cancel().catch(() => {});
      return remoteUrl;
    }
    // MediaPipe .task bundles are ZIP archives starting with "PK\x03\x04".
    const head = await readPrefixBytes(r, 4);
    if (head.length >= 4 && head[0] === 0x50 && head[1] === 0x4b && head[2] === 0x03 && head[3] === 0x04) {
      return localUrl;
    }
  } catch {
    /* fall through */
  }
  return remoteUrl;
}

export class MediaPipeFaceSource implements FaceFeatureSource {
  readonly kind = 'camera' as const;
  readonly video: HTMLVideoElement;
  private landmarker: FaceLandmarker | null = null;
  private stream: MediaStream | null = null;
  private lastVideoTime = -1;
  private lastFeatures: RawFeatures | null = null;
  private lastTs = 0;
  delegate: 'GPU' | 'CPU' = 'GPU';

  constructor(video?: HTMLVideoElement) {
    this.video = video ?? document.createElement('video');
    this.video.muted = true;
    this.video.playsInline = true;
  }

  async start(): Promise<void> {
    try {
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 }, facingMode: 'user' },
        audio: false,
      });
      this.video.srcObject = this.stream;
      await this.video.play();
      const fileset = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
      const path = await resolveModelPath();
      const make = (delegate: 'GPU' | 'CPU') =>
        FaceLandmarker.createFromOptions(fileset, {
          baseOptions: { modelAssetPath: path, delegate },
          runningMode: 'VIDEO',
          numFaces: 1,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
        });
      this.delegate = 'GPU';
      try {
        this.landmarker = await make('GPU');
      } catch {
        this.delegate = 'CPU';
        this.landmarker = await make('CPU');
      }
    } catch (e) {
      this.stop();
      throw e;
    }
  }

  sample(nowMs: number): RawFeatures | null {
    const v = this.video;
    const track = this.stream?.getVideoTracks()[0];
    if (!this.landmarker || !track || track.readyState !== 'live' || v.readyState < 2) return null;
    if (v.currentTime === this.lastVideoTime) return this.lastFeatures; // no new camera frame
    this.lastVideoTime = v.currentTime;
    const ts = Math.max(nowMs, this.lastTs + 1); // detectForVideo needs strictly increasing timestamps
    this.lastTs = ts;
    const r = this.landmarker.detectForVideo(v, ts);
    this.lastFeatures = extractFeatures(
      r.faceLandmarks[0],
      r.faceBlendshapes[0]?.categories,
      r.facialTransformationMatrixes?.[0]?.data,
      v.videoWidth,
      v.videoHeight,
    );
    return this.lastFeatures;
  }

  stop(): void {
    this.stream?.getTracks().forEach((t) => t.stop());
    this.stream = null;
    this.video.srcObject = null;
    this.lastVideoTime = -1;
    this.lastFeatures = null;
    this.landmarker?.close();
    this.landmarker = null;
  }
}

/** Deterministic source driven by the diagnostic panel's sliders (no camera needed). */
export class OverrideFeatureSource implements FaceFeatureSource {
  readonly kind = 'override' as const;
  values: RawFeatures = { facePresent: true, ...DEFAULT_BASELINE.median };
  async start(): Promise<void> {}
  stop(): void {}
  sample(): RawFeatures {
    return this.values.facePresent ? { ...this.values } : absentFeatures();
  }
}
