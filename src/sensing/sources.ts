// Feature sources behind the FaceFeatureSource interface. Frames are processed here and discarded;
// nothing in this file performs network I/O except loading the static model/WASM assets.
import { FaceLandmarker, FilesetResolver } from '@mediapipe/tasks-vision';
import type { FaceFeatureSource, RawFeatures } from '../types';
import { absentFeatures, extractFeatures } from './features';
import { DEFAULT_BASELINE } from '../config';

const LOCAL_MODEL = '/models/face_landmarker.task';
const REMOTE_MODEL =
  'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';

async function modelPath(): Promise<string> {
  try {
    const r = await fetch(LOCAL_MODEL, { method: 'HEAD' });
    if (r.ok && (r.headers.get('content-length') ?? '1') !== '0') return LOCAL_MODEL;
  } catch {
    /* fall through */
  }
  return REMOTE_MODEL;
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
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, frameRate: { ideal: 30 }, facingMode: 'user' },
      audio: false,
    });
    this.video.srcObject = this.stream;
    await this.video.play();
    const fileset = await FilesetResolver.forVisionTasks('/mediapipe/wasm');
    const path = await modelPath();
    const make = (delegate: 'GPU' | 'CPU') =>
      FaceLandmarker.createFromOptions(fileset, {
        baseOptions: { modelAssetPath: path, delegate },
        runningMode: 'VIDEO',
        numFaces: 1,
        outputFaceBlendshapes: true,
        outputFacialTransformationMatrixes: true,
      });
    try {
      this.landmarker = await make('GPU');
    } catch {
      this.delegate = 'CPU';
      this.landmarker = await make('CPU');
    }
  }

  sample(nowMs: number): RawFeatures | null {
    const v = this.video;
    if (!this.landmarker || v.readyState < 2) return null;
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
