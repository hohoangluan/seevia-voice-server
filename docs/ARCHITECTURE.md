# Architecture

The voice server is the brain of the SeeVia glasses. It owns everything between "the wearer pressed the button" and "the wearer heard the answer".

## 1. Context

```mermaid
flowchart LR
  subgraph G["Glasses (ESP32-S3)"]
    BTN[Push-to-talk button] --- CAM[Camera] --- MIC[Microphone] --- SPK[Speaker]
  end
  subgraph VH["Voice server (this repo)"]
    STT[STT + VAD] --> INT[Intent]
    INT --> LANES{Four lanes}
    LANES --> TTS[TTS]
  end
  subgraph AB["App server"]
    OPS[Commands, queue, leases]
  end
  P[Android app]
  LLM[LLM / VLM router]
  G <-->|"WSS /v2/session"| VH
  VH -->|"lane D commands"| AB
  AB -->|FCM| P
  P -->|"result report"| AB
  AB -->|"callback"| VH
  LANES <--> LLM
```

| Part | Repository | Notes |
|---|---|---|
| Glasses firmware | [`your-eyes-esp32-firmware`](https://github.com/pngochuong/your-eyes-esp32-firmware) | Sends JPEG and ADPCM audio, plays the reply and warning clips |
| Voice server | this repo | FastAPI, one process, GPU for TTS and detectors |
| App server and Android app | [`seevia-app-platform`](https://github.com/hohoangluan/seevia-app-platform) | Turns a command into an action on the phone and reports the real outcome |

## 2. One spoken turn

```mermaid
sequenceDiagram
  participant K as Glasses
  participant V as Voice server
  participant L as LLM
  K->>V: turn_start
  K->>V: 0x01 photo (JPEG)
  K->>V: 0x03 audio (ADPCM, streamed while the button is held)
  Note over V: pseudo-streaming STT + VAD<br/>partial text → early intent guess, warm-up
  K->>V: turn_end (button released)
  V->>V: final text → keyword rules → intent model → lane
  V->>L: generate the answer (streamed)
  V-->>K: reply + 0x02 audio chunks + reply_end
  K-->>V: played
```

The latency that matters is **time to first audio**: from `turn_end` to the first `0x02` chunk. Fixed phrases are pre-rendered at startup so common replies skip TTS entirely.

## 3. Intent and routing

1. **Keyword rules** ([`pipeline/intent_early.py`](../src/pipeline/intent_early.py)) catch unambiguous commands in a few milliseconds. More specific rules run before general ones.
2. Otherwise an **intent model** classifies the text into six base labels (`ask`, `read`, `go`, `contact`, `music`, `find`) and flags whether it continues the previous turn.
3. **Speech-recognition repair** ([`pipeline/hearfix.py`](../src/pipeline/hearfix.py)) rescues commands that were heard slightly wrong, and asks back ("I heard …") when unsure.
4. [`pipeline/final_router.py`](../src/pipeline/final_router.py) maps the final intent to a lane. Work started speculatively for a different lane is dropped.

Harmless commands run immediately; only calls, texts, SOS and ride confirmation ask the user to confirm.

## 4. The four lanes

| Lane | Intents | What happens | Main files |
|---|---|---|---|
| **A** conversation and scene | chat, ask, describe space, find | LLM with the turn photo or the newest live frame, optional web search, then TTS | [`lanes/general.py`](../src/lanes/general.py), [`lanes/find_live.py`](../src/lanes/find_live.py) |
| **B** reading | text, money | align the camera on live frames, request a sharp still or a burst, the model reads and rates its confidence; repeated empty frames → "no text found" | [`lanes/ocr_live.py`](../src/lanes/ocr_live.py), [`handlers/read_money.py`](../src/handlers/read_money.py) |
| **C** obstacle warning | alert on / off | low-resolution live frames → YOLO11n → level rules → warning clip; self-disables after 30 minutes | [`lanes/nav_live.py`](../src/lanes/nav_live.py), [`live/hazard.py`](../src/live/hazard.py) |
| **D** phone actions | call, text, read messages, SOS, music, walking directions, location | extract parameters → read back with a cancel window → app server → wait for the real result → speak it | [`lanes/phone.py`](../src/lanes/phone.py), [`handlers/`](../src/handlers/) |

### Lane D: acting on the phone

```mermaid
sequenceDiagram
  participant V as Voice server
  participant A as App server
  participant P as Android app
  V->>A: command (request id, idempotent)
  A-->>V: 202 recorded — not yet done
  A->>P: FCM wake-up, app claims the command (lease)
  P->>P: SIM call/text · Spotify · maps
  P->>A: report the real result
  A->>V: callback /internal/action-results
  V-->>V: speak the result (handlers/result_speech.py)
```

- Calls, texts and emergency go through the phone's SIM. In an emergency the app server calls relatives in turn, up to three rounds, and texts a location link.
- Pressing the glasses button three times quickly triggers the emergency call; the server counts presses, so the firmware needs no change.
- Incoming notifications (SMS and messaging apps) flow phone → app server → voice server. The wearer hears how many arrived and is asked whether to read them.
- The server never claims success the phone did not confirm.

## 5. Obstacle warnings

Detection runs on frames the glasses stream continuously. Rules look at how fast a detected box grows and where it is, measured in **milliseconds rather than frames**, so changing the frame rate does not change how often the wearer is warned. A second model checks the label of what was detected: if it is confirmed, the warning names it; if not, it says "obstacle" but still warns. Warnings are audio only (a clip played over speech), never a message the client has to interpret.

## 6. Glasses protocol (summary)

| Direction | Frame | Meaning |
|---|---|---|
| glasses → server | `hello`, `ping` | open the session with a per-device token; keep-alive |
| glasses → server | `turn_start`, `0x01`, `0x03`, `turn_end` | one spoken turn: photo, audio |
| glasses → server | `0x04`, `played`, `cancel` | live JPEG, playback receipt, cancel |
| server → glasses | `reply`, `0x02`, `reply_end` | the answer as ADPCM audio |
| server → glasses | `cam`, `capture`, `end`, `cue`, `0x05` | camera control; short audio clips and warnings |

One session per device: a new session replaces the old one (close code 4000). The full contract is in [`reference/GLASSES_PROTOCOL.md`](reference/GLASSES_PROTOCOL.md).

## 7. Security and operations

- Every glasses endpoint requires a token (`Bearer` or `X-Device-Token`). Tokens are per device and stored hashed; size caps and rate limits return `401 / 413 / 429 / 503`.
- The app server's callbacks are accepted only from allowed networks and with their own token.
- A WebSocket silent for 60 seconds is closed. GPU sessions run sequentially so several glasses cannot trigger CUDA faults.
- Secrets live in `.env` (git-ignored). Provider keys, device tokens and the callback token are separate.
- Each turn writes its audio, images, events and log to `storage/turns/`; [`tools/turn_audit.py`](../tools/turn_audit.py) looks a turn up by id and replays VAD and STT on the recording.

## 8. Testing and measurement

- `tests/` — unit and integration tests (2,700+), including a simulated glasses session over WebSocket.
- `evaluations/` — benchmarks for hazard detection, money reading, OCR, VQA and LLM routing, with saved reports.
- `tools/` — STT and load benchmarks, dataset builders, end-to-end scripts.
- `demo-web/` — browser stand-in for the glasses plus a live monitor; Playwright scenarios in `demo-web/e2e/`.
