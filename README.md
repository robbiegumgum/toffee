# Toffee Engine

Core sensing, transcription and intervention engine for a real-time comprehension and attention assistant for live one-way talks. Design, research and signal math are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

## Run locally

Requirements: Node 20+ and desktop Chrome 116 or newer.

```bash
npm install          # also copies the MediaPipe WASM runtime into public/
npm run fetch-model  # optional: saves the face model locally (otherwise loaded from Google's CDN)
npm run dev          # http://localhost:5173
npm test             # unit tests for the signal math, triggers, context and LLM fallback
```

Open the page, tick the consent box and choose a calibration mode. Press **D** to toggle the Live Diagnostic Panel, **C** for a manual Clarify card and **R** for a manual Recap card.

Raw video frames and facial landmarks never leave the browser. A Content-Security-Policy in `index.html` limits network access to the LLM providers and model asset hosts.
