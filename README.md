<p align="center">
  <img src="assets/memory-bank-brain-neurons.gif" width="360" alt="Animated Memory Bank brain with firing neurons">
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
plain Markdown; the retrieval cache is a disposable local SQLite index that can be
rebuilt from the Markdown notes at any time. There is no cloud service or vector database.

> Firmware: [RakiDelmoro/conversation-recorder](https://github.com/RakiDelmoro/conversation-recorder)

## How it works

```mermaid
flowchart LR
  M["XIAO ESP32-S3 + XVF3800<br/>4-mic array"] -->|USB serial| R["receiver"]
  R -->|WAV + .done| D["data/recordings/YYYY-MM-DD/"]
  D --> W["worker"]
  W -->|local GPU| A["Qwen3-ASR 1.7B<br/>speech → transcript"]
  W -->|local GPU| L["Qwen3-4B-Instruct<br/>Conversation Book sections"]
  W --> T["data/transcripts/YYYY-MM-DD/"]
  W --> K["memories/YYYY-MM-DD/<id>.md"]
  K --> U["web UI + /api/ask<br/>hybrid retrieval"]
```

1. **Capture** — the receiver owns the serial device and writes 16 kHz mono WAVs. The
   firmware only records while the receiver is running and sending its beacon.
2. **Transcribe** — Qwen3-ASR runs locally on the GPU. Audio is chunked at silence,
   decoded in bounded jobs, and retained only when the detected language is English.
3. **Index** — Qwen3-4B writes a Conversation Book Markdown note: a summary,
   conversation map, key index, decision/question registers, verified reflection
   questions/answers, and self-contained sections with their keys, evidence quotes,
   and transcript spans.
4. **Browse / ask** — the web UI searches section cards and transcript spans with SQLite
   FTS5 plus local embeddings, then verifies the passages before answering.
   Summaries are signposts; transcripts are ground truth.

## Features

- Fully local: three local models, no API keys, no outbound service.
- Plain Markdown archive: inspectable and editable with ordinary tools.
- Disposable hybrid retrieval cache: FTS5 + local embeddings, rebuildable from Markdown.
- English-only speech gate; non-English chunks are logged and omitted.
- Two independently cached stages: transcript → memory entry.
- Verified reflection questions in Markdown and SQLite improve query recall while
  answers remain grounded in transcript quotes.
- Brain graph UI with clusters, search-key overlap, and hover inspection.
- `/api/ask` distinguishes direct answers, related context, and not found with citations.

## Requirements

- Linux or WSL2 with Docker Desktop, or a native Linux host.
- NVIDIA GPU with at least 8 GB VRAM for the two model workloads.
- XIAO ESP32-S3 Plus on the Seeed reSpeaker XVF3800 4-mic carrier, flashed with
  the **I2S** firmware (not USB-audio firmware).
- Bun 1.4+ and the model files described below.

The ASR and generation models do not fit on an 8 GB card simultaneously. The worker
unloads one before loading the other. The LLM stays warm while idle; a user query
preempts background indexing and ASR, and background indexing preempts ASR. The
embedding model runs on CPU so it does not compete for GPU memory; the 4B model
performs listwise memory verification instead of a separate small reranker. Set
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
runs `bun install` and downloads the model weights into `models/` (about 5.3 GB on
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
[worker] watching .../data/recordings, writing .../memories
[receiver] serial: /dev/ttyACM0 open
[web] listening on http://127.0.0.1:3000
[dev] ready — Ctrl-C stops everything
```

## Commands

| Command | Purpose |
|---|---|
| `bun run dev` | Start worker, receiver, and web UI |
| `bun run process <wav>` | Transcribe and index one recording |
| `bun run process <wav> --asr-only` | Transcribe only |
| `bun run reindex` | Rebuild metadata and reflections for existing notes from stored transcripts |
| `bun run check` | Typecheck and run the test suite |
| `bun run ask <query>` | Query the archive with hybrid retrieval |
| `bun run show` | List or print memory conversations |

Set `REPARTEE_SERIAL=/dev/ttyUSB0` if the board uses a USB-serial bridge instead of
native CDC (`/dev/ttyACM0`).

## Data layout

```text
data/
  recordings/YYYY-MM-DD/<id>.wav      original audio
  recordings/YYYY-MM-DD/<id>.wav.done capture complete
  transcripts/YYYY-MM-DD/<id>.json    text + metadata
  index/retrieval.sqlite              derived FTS5 + embedding cache (rebuildable)
memories/
  YYYY-MM-DD/<id>.md                  Conversation Book: map, key index, sections, reflections, transcript
```

`data/` and `memories/` are intentionally git-ignored. Back up the WAVs and
the memories directory together. Set `REPARTEE_MEMORIES` to override the archive
path.

Each schema-v4 Markdown note is a Conversation Book: frontmatter holds identity,
display themes, and reflection count, while the body contains a Conversation Map,
a Key Index, decision/question registers, and `S01`, `S02`, … sections. Every
section has its own keys/topics/evidence, verified reflection questions with
grounded quotes, and the exact transcript span, so retrieval reads the real words
beside the navigation keys. Legacy v1-v3 notes still load; `bun run reindex`
upgrades them.

## Models

| Role | Model | Device | Approx. size |
|---|---|---|---:|
| Speech-to-text | Qwen3-ASR 1.7B, Q8_0 GGUF | GPU | 2.19 GB |
| Index cards and answers | Qwen3-4B-Instruct-2507, Q4_K_M | GPU | 2.33 GB |
| Chunk embeddings | Qwen3-Embedding-0.6B, Q8_0 GGUF | CPU | 0.61 GB |

Weights are downloaded into `models/` by `.devcontainer/setup-models.sh`; they are
not baked into the container image.

## Web UI

The brain visualization is served at `:3000`. At default zoom it shows conversations
and shared keys; hover reveals related nodes and full labels. The floating brain at
bottom-right opens the query panel. `/api/ask` expands the question, fuses FTS5 and
embedding hits, reranks transcript chunks, and returns a direct/related/unrelated
verdict plus cited conversations. If the first pass finds no supporting passage,
one bounded evidence-guided retry expands search terms from the closest memories.
The SQLite cache is refreshed from the Markdown notes automatically.

At larger archives the UI applies fixed scale budgets; see [SCALING.md](SCALING.md)
for the current limits and the Playwright stress harness in `scripts/stress-brain.mjs`.

## Tests

```bash
bun run check
```

The suite covers receiver framing, audio chunking, ASR error handling, KB
serialization, hybrid retrieval, titles, and the neural graph.

## Status

Development only. There is no production deployment path yet; everything runs from
the VS Code devcontainer. The archive currently holds the recordings and
memory entries under `data/` and `memories/`.

## Troubleshooting

- **`/dev/ttyACM0` missing** — attach the board with `usbipd`; `bun run dev` creates
  the device node from sysfs.
- **XVF3800 not detected on I2S** — reflash the I2S firmware; USB-audio firmware
  exposes ALSA devices instead.
- **ASR host not found** — rebuild it with
  `bash native/asr-host/build.sh /opt/transcribe.cpp/build`.
- **`model down`** — the worker has not loaded the requested model or the GPU is
  unavailable; inspect the `[worker]` lines and retry.
