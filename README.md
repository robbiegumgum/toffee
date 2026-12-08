# Toffee Engine

Core sensing, transcription and intervention engine for a real-time comprehension and attention assistant for live one-way talks (lectures, webinars, town halls). The engine watches for signs of confusion or drifting attention on the device, keeps a live transcript of the talk, and shows short Clarify and Recap cards at the right moment. Research, design decisions, signal math, thresholds and data contracts are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

## Requirements

You need Node 20 or newer and desktop Chrome or Microsoft Edge, version 135 or newer. The floating card window uses Document Picture-in-Picture (version 116 and later), and feeding shared tab audio into the browser's speech recognizer needs version 135 or later. Everything runs at $0. No account is needed, and the only optional sign-up is a free LLM API key.

## Run locally

```bash
npm install          # also copies the MediaPipe WASM runtime into public/
npm run fetch-model  # optional: saves the face model locally (otherwise fetched from Google's model CDN)
npm run dev          # open http://localhost:5173 in Chrome or Edge
npm test             # unit tests: signal math, calibration, triggers, context, LLM fallback chain
```

**On Windows (PowerShell):** PowerShell blocks `npm.ps1` by default and shows "running scripts is disabled on this system". You can type `npm.cmd` instead of `npm` (for example `npm.cmd install` and `npm.cmd run dev`). Alternatively, allow local scripts once with `Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned`, and then use `npm` as normal.

## Using it

1. **Start sensing.** Tick the consent box, then choose *Start + calibrate (30 s)*, *Quick calibrate (5 s)* or *Skip / Use default*. During calibration, watch the talk as you normally would. *No camera* runs the engine on synthetic features from the diagnostic sliders.
2. **Transcribe the talk.** Choose a recognizer and an audio source, then press *Start transcription*. For a lecture playing in another tab, choose *Lecture tab / system audio*. The browser then asks which tab to share, and the *Also share tab audio* toggle in that dialog must be on. If no audio is shared, the app falls back to the microphone and says so in the status line.
   - *Local Whisper (private, slower)* runs Whisper base.en on the device through Transformers.js, using WebGPU when available and WASM otherwise. It reads the shared tab audio directly, and it is the recommended choice in Edge. The first start downloads the model once, and later starts load it from the browser cache. Wait until the status line reads "listening (local webgpu)" or "listening (local wasm)". Text arrives in 5-second chunks.
   - *Chrome speech recognition (fast)* uses the browser's built-in Web Speech recognizer. It has lower latency, but the browser usually sends the audio to its vendor's speech service. In Edge with shared tab audio it produced garbled transcripts in testing, so use Local Whisper there.
3. **Card generation.** Paste a free Gemini API key (https://aistudio.google.com/apikey) and, if you like, a free Groq key (https://console.groq.com/keys) under *Card generation settings*. Keys are stored only in this browser's `localStorage`. You can also put them in an untracked `.env.local` file as `VITE_GEMINI_API_KEY` and `VITE_GROQ_API_KEY` (see `.env.example`). Providers are tried in this order: Groq, then Gemini, then Chrome's built-in model if ticked, then the offline extractive summariser. The offline summariser is also used when there is no key or every provider fails or is rate limited, and those cards are labelled as offline.
4. **Open the card window.** Click **Open card window** to get an always-on-top card window that floats over the talk. It also keeps sensing at full rate while the Toffee tab is in the background.

Keyboard: **D** toggles the Live Diagnostic Panel, **C** asks for a Clarify card, **R** asks for a Recap of the last minute, and **Y** / **N** rate the newest card as useful or not useful.

The panel shows live gauges and a 60-second sparkline for `confusionScore` and `driftScore`, the attention gate, every extracted feature (raw and baseline z-score), the sampling rate, manual score and feature overrides, a mock transcript box for deterministic testing, and a trigger/card log with latencies.

## Study mode: collecting feedback and training the card gate

Study mode collects the data for two small models trained on top of the pre-trained ones. The first is a **card gate**, a logistic regression that learns from your thumbs-up and thumbs-down ratings whether a moment was right for a card. It then hides cards it predicts would be unhelpful. The second is a **wording-style ranking**, a Bradley–Terry model that learns which of four card styles (standard, concise, detailed, example-first) people prefer, from blind A/B choices. ARCHITECTURE.md §11 explains both.

**Before collecting**, settle the sensing thresholds in `src/config.ts` and then leave them alone. The gate learns from the cards the current thresholds produce. Every session file records a fingerprint of these settings, and the training script warns if sessions were recorded with different ones.

**Each session (about 10 to 15 minutes of a lecture):**

1. Under *4. Study mode*, enter a participant ID such as `P01` (no names), and keep *Mode* on **Collect**.
2. Start sensing and transcription as usual, and watch the talk. Rate each card with 👍 or 👎, or press **Y** or **N**. 👎 also hides the card. Only rate whether this was a good moment for help, not the wording.
3. After the talk, press **Review cards**. For each card, confirm or change the timing rating. Then choose which of two wordings would help you more. The order is random and the styles are hidden.
4. Press **Download session data**. The file (for example `toffee-P01-20261210-1430.json`) goes to your Downloads folder. It holds numbers and card text only. If you close the tab before downloading, the next visit offers *Download previous session*.

**Training** needs Python 3.10 or newer. On Windows, use `py` in place of `python`:

```bash
python -m pip install -r training/requirements.txt
python training/train_toffee.py --demo                        # optional: check that everything runs on synthetic data
python training/train_toffee.py path/to/sessions/*.json       # your downloaded files
```

The script prints an evaluation and writes the results to `toffee-training-output/`. The evaluation uses leave-one-participant-out cross-validation and compares the gate with the current show-every-card behaviour. It also includes the style ranking and position and familiarity bias checks. The output folder contains `toffee-model.json`, plus `cards.csv` and `comparisons.csv` for your own analysis, for example in R, SPSS or Excel. In the app, press **Load trained model**, choose `toffee-model.json`, and switch *Mode* to **Learned gate**. Cards predicted unhelpful are then hidden without calling the LLM, and cards are written in the preferred style. Manual C and R requests are never hidden. To test the gate on new data, record more sessions in **Collect** mode with the model loaded. Each card then also stores the gate's prediction, so you can compare predictions with ratings in `cards.csv`.

Session files are research data about your participants, so keep them out of git. The `.gitignore` already ignores `sessions/`, `toffee-training-output/` and downloaded `toffee-*.json` files. You can also train in Google Colab without installing Python. Upload `train_toffee.py` and your session files, then run `!python train_toffee.py *.json`.

## Models

| Part | Model | Where it runs |
| --- | --- | --- |
| Face sensing | MediaPipe Face Landmarker (Tasks Vision 1.2.3) | On the device (WASM, GPU when available) |
| Transcription | Whisper base.en (`Xenova/whisper-base.en`, Transformers.js 3.8.1) or the browser's Web Speech recognizer | On the device for Whisper; usually the browser vendor's cloud for Web Speech |
| Cards | `gemini-3.5-flash-lite` (Google AI Studio, OpenAI-compatible endpoint) and `openai/gpt-oss-20b` (Groq) | Free-tier cloud API, with an offline fallback |
| Card gate and style ranking | Logistic regression and Bradley–Terry, trained by `training/train_toffee.py` on your own study sessions | Trained on your computer; applied in the browser |

Every model id and threshold lives in `src/config.ts`. Hosted models get retired. If the console shows an `llm_error` with HTTP 404 saying a model is "no longer available", change the model id in the `LLM` section of `src/config.ts` to the one the error message suggests.

## Checking a session from the console

The full structured session log is available in the browser console as `toffee.log.events`. These one-liners are useful after a test run:

```js
// every card: type, provider, latency, title
toffee.log.events.filter(e => e.kind === 'card').map(e => [e.card.type, e.card.provider, Math.round(e.card.latency.requestToResponseMs) + ' ms', e.card.title])
// transcription status history (shows a fall-back to the microphone)
toffee.log.events.filter(e => e.kind === 'stt_status').map(e => e.status + ' ' + (e.detail ?? ''))
// LLM errors (wrong key, retired model, rate limit)
toffee.log.events.filter(e => e.kind === 'llm_error')
```

## Troubleshooting

If every card is an offline summary, the LLM providers are failing. Run the `llm_error` line above: HTTP 401 or 403 means the key is wrong, HTTP 404 means the model was retired, and HTTP 429 means the free-tier rate limit was hit, in which case the chain pauses that provider for a while and retries later.

If the transcript is nonsense, run the `stt_status` line. If it mentions the microphone, the tab audio was not shared, so share the tab again with *Also share tab audio* turned on. If it does not, switch to Local Whisper.

If the camera does not start, check that no other app is using the webcam and that the site has camera permission in the browser's address bar.

## Status (December 2026)

On Windows with Microsoft Edge, the full card loop works with Gemini, and Local Whisper transcribes a lecture shared from another tab. After the first real session, the brow-lowering sensitivity was reduced (`sigmaFloor.browDown` 0.02 → 0.05), because Clarify cards fired about four times in eleven minutes. Study mode and the training script were tested on synthetic data and in a headless browser, but not yet with real participants. The thresholds are in `src/config.ts`, and ARCHITECTURE.md explains each one.

## Privacy

Raw video frames and facial landmarks never leave the browser. With Local Whisper, audio also stays on the device. With the Web Speech recognizer, the browser may send audio to its vendor's speech service. Only short transcript text slices are sent to the LLM provider you configure. A Content-Security-Policy in `index.html` restricts network access to the LLM providers and the model asset hosts. API keys are never committed, because `.env.*` and `*.local` files are ignored by git.

## Layout

```
src/
  types.ts, config.ts         data contracts and every tunable threshold
  sensing/                    features, calibrator, signals, trigger policy, sources, scheduler, engine
  transcription/              Web Speech (supervised), local Whisper, mock provider, transcript buffer, audio capture
  context/                    rolling summary, hybrid / raw-slice strategies, extractive tools
  llm/                        prompts, validation, Groq/Gemini/Chrome built-in/extractive providers, fallback chain
  cards/                      card view (main page or PiP) and intervention controller
  learning/                   study mode: gate features, card styles, session recorder, trained-model loader
  ui/DiagnosticsPanel.ts      live diagnostic panel
  ui/StudyPanel.ts            study mode panel and post-session review
training/train_toffee.py      trains the card gate and style ranking from session files (Python, scikit-learn)
tests/                        vitest unit tests
```
