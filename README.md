<p align="center">
  <img src="assets/memory-bank-brain.gif" width="480" alt="Animated Memory Bank brain logo">
</p>

<h1 align="center">Memory Bank</h1>

<p align="center">
  A private, offline conversation recorder that turns room audio into a searchable knowledge base.
</p>

<p align="center">
  <a href="assets/memory-bank-demo.mp4"><strong>▶ Watch the Memory Bank demo</strong></a>
</p>

Memory Bank captures conversations from a custom ESP32 microphone array, transcribes
them locally, and indexes each recording with a local language model. The archive is
plain Markdown: there is no cloud service, database, embedding index, or vector store.

> Firmware: [RakiDelmoro/conversation-recorder](https://github.com/RakiDelmoro/conversation-recorder)

## How it works

```mermaid
flowchart LR
  M["XIAO ESP32-S3 + XVF3800<br/>4-mic array"] -->|USB serial| R["receiver"]
  R -->|WAV + .done| D["data/recordings/YYYY-MM-DD/"]
  D --> W["worker"]
  W -->|local GPU| A["Qwen3-ASR 1.7B<br/>speech → transcript"]
  W -->|local GPU| L["Qwen3-4B-Instruct<br/>title + gist + keys"]
  W --> T["data/transcripts/YYYY-MM-DD/"]
  W --> K["knowledge-base/YYYY-MM-DD/<id>.md"]
  K --> U["web UI + /api/ask<br/>tree-walk retrieval"]
```

1. **Capture** — the receiver owns the serial device and writes 16 kHz mono WAVs. The
   firmware only records while the receiver is running and sending its beacon.
2. **Transcribe** — Qwen3-ASR runs locally on the GPU. Audio is chunked at silence,
   decoded in bounded jobs, and retained only when the detected language is English.
3. **Index** — Qwen3-4B writes a title, gist, topics, entities, decisions, questions,
   summary, and search keys into each Markdown note.
4. **Browse / ask** — the web UI walks the knowledge-base tree and answers questions
   from verified transcripts. Summaries are signposts; transcripts are ground truth.

## Features

- Fully local: two local models, no API keys, no outbound service.
- Plain Markdown archive: inspectable and editable with ordinary tools.
- English-only speech gate; non-English chunks are logged and omitted.
- Two independently cached stages: transcript → knowledge-base entry.
- Brain graph UI with clusters, search-key overlap, and hover inspection.
- `/api/ask` answers questions by walking the tree, not by vector similarity.

## Requirements

- Linux or WSL2 with Docker Desktop, or a native Linux host.
- NVIDIA GPU with at least 8 GB VRAM for the two model workloads.
- XIAO ESP32-S3 Plus on the Seeed reSpeaker XVF3800 4-mic carrier, flashed with
  the **I2S** firmware (not USB-audio firmware).
- Bun 1.4+ and the model files described below.

The two models do not fit on an 8 GB card simultaneously. The worker unloads one
before loading the other. The LLM stays warm while idle; a user query preempts
background indexing and ASR, and background indexing preempts ASR. Set
`REPARTEE_PRELOAD_LLM=0` to skip idle warming, or
`REPARTEE_ASR_QUIET_SECONDS=0` to swap to ASR immediately after a query.

## Quick start

### 1. Attach the board to WSL

Windows PowerShell as Administrator:

```powershell
usbipd list
usbipd bind --busid <BUSID>
usbipd attach --wsl docker-desktop --busid <BUSID> --auto-attach
```

Use `docker-desktop`, not your default WSL distribution. Close any Windows serial
monitor first. The BUSID changes when the board moves to another USB port.

### 2. Open the devcontainer

In VS Code: **Dev Containers: Reopen in Container**.

The container image includes the CUDA runtimes and the ASR host. `postCreateCommand`
runs `bun install` and downloads the model weights into `models/` (about 4.5 GB on
the first run).

### 3. Run

```bash
bun run dev
```

This starts the worker, receiver, and web UI. Open <http://127.0.0.1:3000>.
The receiver waits for `/dev/ttyACM0`; it creates the node from sysfs when the board
is attached and keeps retrying while it is absent.

A normal start includes:

```text
[worker] model server on http://127.0.0.1:8080
[worker] watching .../data/recordings, writing .../knowledge-base
[receiver] serial: /dev/ttyACM0 open
[web] listening on http://127.0.0.1:3000
[dev] ready — Ctrl-C stops everything
```

## Commands

| Command | Purpose |
|---|---|
| `bun run dev` | Start worker, receiver, and web UI |
| `bun run dev:no-capture` | Start worker and web UI without the receiver |
| `bun run process <wav>` | Transcribe and index one recording |
| `bun run process <wav> --asr-only` | Transcribe only |
| `bun run reindex` | Rebuild metadata for existing notes from stored transcripts |
| `bun run check` | Typecheck and run the test suite |
| `bun run tree` / `show` | Inspect the knowledge-base tree |

Set `REPARTEE_SERIAL=/dev/ttyUSB0` if the board uses a USB-serial bridge instead of
native CDC (`/dev/ttyACM0`).

## Data layout

```text
data/
  recordings/YYYY-MM-DD/<id>.wav      original audio
  recordings/YYYY-MM-DD/<id>.wav.done capture complete
  transcripts/YYYY-MM-DD/<id>.json    text + metadata
knowledge-base/
  YYYY-MM-DD/<id>.md                  title, gist, summary, keys, transcript refs
```

`data/` and `knowledge-base/` are intentionally git-ignored. Back up the WAVs and
the knowledge-base directory together.

## Models

| Role | Model | Approx. size |
|---|---|---:|
| Speech-to-text | Qwen3-ASR 1.7B, Q8_0 GGUF | 2.19 GB |
| Index cards and answers | Qwen3-4B-Instruct-2507, Q4_K_M | 2.33 GB |

Weights are downloaded into `models/` by `.devcontainer/setup-models.sh`; they are
not baked into the container image.

## Web UI

The brain visualization is served at `:3000`. At default zoom it shows conversations
and shared keys; hover reveals related nodes and full labels. The floating brain at
bottom-right opens the query panel. `/api/ask` returns the answer plus the
conversations and tree routes it considered.

At larger archives the UI applies fixed scale budgets; see [SCALING.md](SCALING.md)
for the current limits and the Playwright stress harness in `scripts/stress-brain.mjs`.

## Tests

```bash
bun run check
```

The suite covers receiver framing, audio chunking, ASR error handling, KB
serialization, tree retrieval, titles, and the neural graph.

## Status

Development only. There is no production deployment path yet; everything runs from
the VS Code devcontainer. The archive currently holds the recordings and
knowledge-base entries under `data/` and `knowledge-base/`.

## Troubleshooting

- **`/dev/ttyACM0` missing** — attach the board with `usbipd`; `bun run dev` creates
  the device node from sysfs.
- **XVF3800 not detected on I2S** — reflash the I2S firmware; USB-audio firmware
  exposes ALSA devices instead.
- **ASR host not found** — rebuild it with
  `bash native/asr-host/build.sh /opt/transcribe.cpp/build`.
- **`model down`** — the worker has not loaded the requested model or the GPU is
  unavailable; inspect the `[worker]` lines and retry.
