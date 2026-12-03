// Copies the MediaPipe WASM runtime into public/ so the app never depends on a CDN at runtime.
import { cpSync, existsSync, mkdirSync } from 'node:fs';
const src = 'node_modules/@mediapipe/tasks-vision/wasm';
const dst = 'public/mediapipe/wasm';
if (existsSync(src)) {
  mkdirSync(dst, { recursive: true });
  cpSync(src, dst, { recursive: true });
  console.log(`[toffee] copied MediaPipe WASM to ${dst}`);
}
