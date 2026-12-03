// Pure feature extraction from MediaPipe Face Landmarker output. No DOM, no network.
import type { RawFeatures } from '../types';

export interface Pt {
  x: number;
  y: number;
  z?: number;
}

/** MediaPipe 478-point mesh indices (Soukupová & Čech 6-point EAR layout). */
export const IDX = {
  rightEye: [33, 160, 158, 133, 153, 144],
  leftEye: [362, 385, 387, 263, 373, 380],
  rightIris: 468,
  leftIris: 473,
  rightUpperLid: 159,
  rightLowerLid: 145,
  leftUpperLid: 386,
  leftLowerLid: 374,
  noseTip: 1,
  rightCheek: 234,
  leftCheek: 454,
};

const dist = (a: Pt, b: Pt) => Math.hypot(a.x - b.x, a.y - b.y);

/** Landmarks are normalised to [0,1] per axis; scale to pixels so distances are isotropic. */
export function toPixels(lm: Pt[], width: number, height: number): Pt[] {
  return lm.map((p) => ({ x: p.x * width, y: p.y * height, z: p.z }));
}

/** EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2‖p1−p4‖). */
export function eyeAspectRatio(lm: Pt[], idx: number[]): number {
  const [p1, p2, p3, p4, p5, p6] = idx.map((i) => lm[i]);
  const h = dist(p1, p4);
  if (h <= 1e-6) return 0;
  return (dist(p2, p6) + dist(p3, p5)) / (2 * h);
}

/** Iris position in the eye opening: x in image direction (0 = left corner, 1 = right corner), y 0 = upper lid. */
export function irisRatios(lm: Pt[]): { x: number; y: number } {
  const eye = (corners: [number, number], iris: number, up: number, low: number) => {
    const a = lm[corners[0]];
    const b = lm[corners[1]];
    const minX = Math.min(a.x, b.x);
    const w = Math.abs(a.x - b.x) || 1e-6;
    const hgt = lm[low].y - lm[up].y || 1e-6;
    return { x: (lm[iris].x - minX) / w, y: (lm[iris].y - lm[up].y) / hgt };
  };
  const r = eye([33, 133], IDX.rightIris, IDX.rightUpperLid, IDX.rightLowerLid);
  const l = eye([362, 263], IDX.leftIris, IDX.leftUpperLid, IDX.leftLowerLid);
  return { x: (r.x + l.x) / 2, y: (r.y + l.y) / 2 };
}

const RAD2DEG = 180 / Math.PI;

/**
 * Euler angles (degrees) from MediaPipe's 4x4 facial transformation matrix (column-major).
 * Returns yaw/pitch/roll magnitudes; yaw sign is re-aligned to image direction by `alignYawSign`.
 */
export function eulerFromMatrix(data: number[]): { yaw: number; pitch: number; roll: number } {
  const r00 = data[0], r10 = data[1], r20 = data[2];
  const r21 = data[6], r22 = data[10];
  const yaw = Math.asin(Math.max(-1, Math.min(1, -r20))) * RAD2DEG;
  const pitch = Math.atan2(r21, r22) * RAD2DEG;
  const roll = Math.atan2(r10, r00) * RAD2DEG;
  return { yaw, pitch, roll };
}

/**
 * Make yaw positive when the nose points toward the image's right edge, so head yaw and
 * iris x (also image-right positive) can be added without an unknown sign convention.
 */
export function alignYawSign(yaw: number, lm: Pt[]): number {
  const nose = lm[IDX.noseTip];
  const mid = (lm[IDX.rightCheek].x + lm[IDX.leftCheek].x) / 2;
  const width = Math.abs(lm[IDX.leftCheek].x - lm[IDX.rightCheek].x) || 1;
  const offset = (nose.x - mid) / width;
  if (Math.abs(offset) < 0.02) return yaw; // too close to frontal to judge; keep model sign
  return Math.sign(offset) * Math.abs(yaw);
}

export interface BlendshapeCategory {
  categoryName: string;
  score: number;
}

export function blendshapeMap(categories: BlendshapeCategory[]): Record<string, number> {
  const m: Record<string, number> = {};
  for (const c of categories) m[c.categoryName] = c.score;
  return m;
}

const avg2 = (m: Record<string, number>, a: string, b: string) => ((m[a] ?? 0) + (m[b] ?? 0)) / 2;

export function extractFeatures(
  landmarksNorm: Pt[] | undefined,
  blendshapes: BlendshapeCategory[] | undefined,
  matrix: number[] | undefined,
  width: number,
  height: number,
): RawFeatures {
  if (!landmarksNorm || landmarksNorm.length < 478) return absentFeatures();
  const lm = toPixels(landmarksNorm, width, height);
  const bs = blendshapeMap(blendshapes ?? []);
  const ear = (eyeAspectRatio(lm, IDX.rightEye) + eyeAspectRatio(lm, IDX.leftEye)) / 2;
  const iris = irisRatios(lm);
  const e = matrix && matrix.length >= 16 ? eulerFromMatrix(matrix) : { yaw: 0, pitch: 0, roll: 0 };
  return {
    facePresent: true,
    browDown: avg2(bs, 'browDownLeft', 'browDownRight'),
    eyeSquint: avg2(bs, 'eyeSquintLeft', 'eyeSquintRight'),
    browInnerUp: bs.browInnerUp ?? 0,
    smile: avg2(bs, 'mouthSmileLeft', 'mouthSmileRight'),
    eyeBlink: avg2(bs, 'eyeBlinkLeft', 'eyeBlinkRight'),
    ear,
    headYaw: alignYawSign(e.yaw, lm),
    headPitch: e.pitch,
    headRoll: e.roll,
    irisX: iris.x,
    irisY: iris.y,
  };
}

export function absentFeatures(): RawFeatures {
  return {
    facePresent: false, browDown: 0, eyeSquint: 0, browInnerUp: 0, smile: 0, eyeBlink: 0,
    ear: 0, headYaw: 0, headPitch: 0, headRoll: 0, irisX: 0.5, irisY: 0.5,
  };
}
