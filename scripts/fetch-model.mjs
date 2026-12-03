// Downloads the Face Landmarker model (Apache-2.0) into public/models for fully offline sensing.
import { writeFileSync, mkdirSync } from 'node:fs';
const url = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
mkdirSync('public/models', { recursive: true });
const res = await fetch(url);
if (!res.ok) throw new Error(`download failed: ${res.status}`);
writeFileSync('public/models/face_landmarker.task', Buffer.from(await res.arrayBuffer()));
console.log('[toffee] saved public/models/face_landmarker.task');
