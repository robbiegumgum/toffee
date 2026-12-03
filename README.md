# Toffee Engine

Core sensing, transcription and intervention engine for a real-time comprehension and attention assistant for live one-way talks (lectures, webinars, town halls). Research, design decisions, signal math, thresholds and data contracts are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

## Run locally ($0, no account needed)

Requirements: Node 20+ and desktop Chrome 116 or newer.

```bash
npm install          # also copies the MediaPipe WASM runtime into public/
npm run fetch-model  # optional: saves the face model locally (otherwise fetched from Google's model CDN)
npm run dev          # open http://localhost:5173 in Chrome
npm test             # unit tests: signal math, calibration, triggers, context, LLM fallback chain
```

## Using it

1. **Start sensing.** Tick the consent box, then choose *Start + calibrate (30 s)*, *Quick calibrate (5 s)* or *Skip / Use default*. During calibration, watch the talk as you normally would. *No camera* runs the engine on synthetic features from the diagnostic sliders.
2. **Transcribe the talk.** Choose *Lecture tab / system audio* (Chrome asks which tab to share; tick *Share tab audio*) or *Microphone*, then *Start transcription*. *Local Whisper* keeps audio on the device but is slower on laptops without a good GPU.
3. **Card generation.** Paste a free Groq API key (https://console.groq.com/keys) and optionally a free Gemini key (https://aistudio.google.com/apikey) under *Card generation settings*. Keys are stored only in this browser's `localStorage`. With no key, or when a provider fails or is rate limited, cards come from the offline extractive summariser.
4. Click **Open card window** to get an always-on-top card window that floats over the talk. It also keeps sensing at full rate while the Toffee tab is in the background.

Keyboard: **D** toggles the Live Diagnostic Panel, **C** asks for a Clarify card, **R** asks for a Recap of the last minute.

The panel shows live gauges and a 60-second sparkline for `confusionScore` and `driftScore`, the attention gate, every extracted feature (raw and baseline z-score), the sampling rate, manual score and feature overrides, a mock transcript box for deterministic testing, and a trigger/card log with latencies. The full structured session log is available in the browser console as `toffee.log.events`.

## Privacy

Raw video frames and facial landmarks never leave the browser. Only short transcript text slices are sent to the LLM provider you configure. A Content-Security-Policy in `index.html` restricts network access to the LLM providers and the model asset hosts.

## Layout

```
src/
  types.ts, config.ts         data contracts and every tunable threshold
  sensing/                    features, calibrator, signals, trigger policy, sources, scheduler, engine
  transcription/              Web Speech (supervised), local Whisper, mock provider, transcript buffer, audio capture
  context/                    rolling summary, hybrid / raw-slice strategies, extractive tools
  llm/                        prompts, validation, Groq/Gemini/Chrome built-in/extractive providers, fallback chain
  cards/                      card view (main page or PiP) and intervention controller
  ui/DiagnosticsPanel.ts      live diagnostic panel
tests/                        vitest unit tests
```
