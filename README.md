# SeeVia Voice Server

Real-time voice and vision backend for **SeeVia**, AI-assisted glasses for visually impaired people. The glasses stream speech and camera frames over a WebSocket; this server understands the request, answers out loud in Vietnamese, warns about obstacles, reads text and money, and — when the request is an action on the phone (call, text, music, navigation, SOS) — hands it to the [app server](https://github.com/hohoangluan/seevia-app-platform) and speaks the real result back.

The wearer only listens. Glasses are the ears and eyes, the phone is the hands: every reply is speech or a short audio cue, never "look at the screen".

> Python 3.11 · FastAPI · WebSocket · ONNX Runtime (CUDA) · sherpa-onnx · 2,700+ automated tests

## System

```mermaid
flowchart LR
  G["Glasses<br/>ESP32-S3 firmware"] <-->|"WSS /v2/session<br/>JPEG + ADPCM audio"| VH["<b>Voice server</b><br/>(this repo)"]
  VH -->|"phone actions<br/>HTTP, idempotent"| AB["App server<br/>FastAPI + PostgreSQL"]
  AB -->|FCM| P["Android app"]
  P -->|"real result"| AB
  AB -->|callback| VH
  VH <--> LLM["LLM / VLM<br/>OpenAI-compatible router"]
```

| Repository | Role |
|---|---|
| [`seevia-voice-server`](https://github.com/hohoangluan/seevia-voice-server) | **This repo** — speech, vision, intent, answers |
| [`seevia-app-platform`](https://github.com/hohoangluan/seevia-app-platform) | Command server (FastAPI + PostgreSQL) and Android app |
| [`your-eyes-esp32-firmware`](https://github.com/pngochuong/your-eyes-esp32-firmware) | Glasses firmware (ESP32-S3, camera, microphone, speaker) |

## What it does

One spoken turn is routed to one of four lanes:

| Lane | Handles | How |
|---|---|---|
| **A — conversation & scene** | chat, "what is in front of me", find an object | LLM with the turn photo or the newest live frame; web search when needed |
| **B — reading** | text, banknotes | aligns the camera on live frames, takes a sharp still or a burst, the model reads and rates its own confidence |
| **C — obstacle warning** | "warn me about obstacles" | live frames → YOLO11n (ONNX) → level rules → audio clip that cuts in over speech |
| **D — phone actions** | call, text, read messages, SOS, music, walking directions, location | extract parameters by tool calling → read back + cancel window → app server → wait for the real result |

## Engineering highlights

- **Speculative execution.** While the user is still talking, partial transcripts feed an early intent guess and warm up the likely lane. The answer is only played if the final intent confirms it ([`pipeline/intent_early.py`](src/pipeline/intent_early.py), [`pipeline/final_router.py`](src/pipeline/final_router.py)).
- **Streaming everything.** Audio arrives as ADPCM while the button is held, STT is pseudo-streaming with VAD, and TTS output goes back in chunks as sentences complete ([`pipeline/turn.py`](src/pipeline/turn.py), [`pipeline/speech.py`](src/pipeline/speech.py)).
- **Honest phone actions.** The app server answers `202` meaning *recorded*, not *done*. The server speaks success only after the phone reports it, and never claims a song is playing before the phone confirms the track ([`handlers/action_flow.py`](src/handlers/action_flow.py)).
- **Obstacle logic that does not depend on frame rate.** Approach and confirmation are measured in milliseconds with tolerance, so changing fps does not add false alarms ([`live/hazard_area.py`](src/live/hazard_area.py)).
- **Speech-recognition repair.** Mis-heard commands are rescued by phonetic matching without diacritics and confirmed back to the user ([`pipeline/hearfix.py`](src/pipeline/hearfix.py)).
- **Device security.** Per-device hashed tokens, one live session per device, size caps and rate limits on every glasses endpoint ([`pipeline/guard.py`](src/pipeline/guard.py)).
- **Replayable turns.** Every turn stores audio, images, events and logs; `python -m tools.turn_audit <turn-id>` re-runs VAD/STT on the recording ([`pipeline/turn_audit.py`](src/pipeline/turn_audit.py)).
- **Measured, not guessed.** Benchmarks for STT, intent, hazard detection, OCR and money reading live in [`evaluations/`](evaluations/) and [`docs/benchmarks/`](docs/benchmarks/); the model and threshold choices in the docs cite those runs.

## Models

| Task | Model | Runs on |
|---|---|---|
| Speech recognition | Zipformer-vi 30M int8 via sherpa-onnx, beam search with hotwords | CPU |
| Voice activity | Silero VAD | CPU |
| Speech synthesis | VieNeu-TTS | GPU |
| Obstacle detection | YOLO11n, ONNX Runtime | GPU |
| Text-region detection | PP-OCR detector | GPU |
| Intent, answers, image understanding, parameter extraction | Configurable LLM/VLM through an OpenAI-compatible router, with a second provider as fallback | remote |

Provider choice, routing per task and fallback order are environment settings; see [`docs/reference/LLM_PROVIDER.md`](docs/reference/LLM_PROVIDER.md).

## Getting started

Requirements: Linux, Python 3.11, an NVIDIA GPU with about 2.5 GB free for the full pipeline, and the model weights (`models/` is not in git; see [`docs/guides/SERVER_GUIDE.md`](docs/guides/SERVER_GUIDE.md) for where each one goes).

```bash
python -m venv ~/.venvs/seevia && source ~/.venvs/seevia/bin/activate
pip install -r requirements.txt

cp .env.example .env          # fill in provider keys and device tokens; config.py is the full list of settings

./run.sh                      # sets PYTHONPATH=src and starts on :18888 in the background (and the browser demo on :18443)
./run.sh log                  # follow the log
./run.sh stop
```

Run the tests (no GPU needed):

```bash
CUDA_VISIBLE_DEVICES= python -m pytest -q      # pyproject.toml puts src/ on the path
```

Scripts in `tools/` and `evaluations/` add `src/` themselves; for a Python shell use `PYTHONPATH=src python`.

A browser page that plays the part of the glasses (microphone, camera, live monitor) is in [`demo-web/`](demo-web/). Do not point it at a device id that real glasses are using: a new session replaces the old one.

## Interfaces

| Interface | Purpose |
|---|---|
| `WS /v2/session` | Main glasses session: turns, live frames, replies, cues |
| `POST /v2/turn`, `POST /v2/image`, `POST /process` | Single-shot HTTP for older firmware and tools |
| `WS /v2/observe` | Read-only view used by the demo monitor |
| `POST /internal/action-results` | Callback from the app server (network- and token-restricted) |
| `GET /health`, `GET /device/status` | Liveness; whether a device has a session |

The wire format is specified in [`docs/reference/GLASSES_PROTOCOL.md`](docs/reference/GLASSES_PROTOCOL.md).

## Repository layout

```
src/                            all server code (flat modules, put on PYTHONPATH by run.sh and pytest)
  app.py, config.py, schemas.py   FastAPI app, every setting (environment), shared constants
  pipeline/                     turn flow, STT, VAD, intent, routing, TTS, device guard, audit
  lanes/                        the four lanes (general, reading, obstacle, phone)
  handlers/                     one handler per user intent (ocr, money, music, navigation, calls…)
  live/                         live-frame work: hazard detection, text alignment, object finding, sessions
  models/                       clients and wrappers for LLM, VLM, search, ONNX sessions
  services/                     app-server client, callback registry, POI lookup, usage events
models/                         model weights (not in git); put sherpa/ONNX files here
assets/, data/                  audio cues and phrases; lexicons, intent data, test fixtures
demo-web/                       browser stand-in for the glasses, live monitor
tools/                          benchmarks, dataset builders, load tests, turn audit
evaluations/                    evaluation harness, training scripts and reports
tests/                          unit and integration tests
docs/                           see below
```

## Documentation

Start at [`docs/README.md`](docs/README.md). The short version:

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — components, one turn end to end, lanes, security
- [`docs/reference/GLASSES_PROTOCOL.md`](docs/reference/GLASSES_PROTOCOL.md) — glasses ↔ server contract
- [`docs/guides/`](docs/guides/) — running, end-to-end testing
- [`docs/benchmarks/`](docs/benchmarks/) — measurements
- [`docs/design/`](docs/design/) — design specs and plans written before each feature

Most deep-dive documents are written in Vietnamese, the language of the product and the team.

## Status

A working research prototype, run against real glasses and a real phone. It is not a production service: there is a single-node deployment, no horizontal scaling, and the phone side is Android only.

## License

Original project source code and project-authored documentation are licensed under the [Apache License 2.0](LICENSE) to the extent the respective copyright holders have granted those rights and unless separately specified. Copyright and attribution notices must be preserved as required by the license; see [NOTICE](NOTICE).

Third-party dependencies, model weights, external datasets, audio assets and provider services remain subject to their respective terms; this license does not grant rights to those materials.
