import { existsSync, mkdirSync } from "node:fs";
import { basename, join, resolve } from "node:path";

const DEFAULT_ASR_BINARY = "/opt/asr-host/repartee-asr-host";

function env(name: string, fallback: string): string {
  const value = process.env[name];
  return value === undefined || value === "" ? fallback : value;
}

/**
 * `transcribe-cli` is the one-shot command, not the resident stdin host. It is
 * easy to inherit from a shell or an old build command, and the worker then
 * sends host-protocol args that make it exit with “missing audio.wav or
 * --batch”. Prefer the built resident host whenever that mistake is detected.
 */
function residentAsrBinary(configured: string): string {
  if (
    /^transcribe-cli(?:\.exe)?$/i.test(basename(configured)) &&
    existsSync(DEFAULT_ASR_BINARY)
  ) {
    console.warn(
      `[config] REPARTEE_ASR_BINARY points at ${configured}; using ${DEFAULT_ASR_BINARY}`,
    );
    return DEFAULT_ASR_BINARY;
  }
  return configured;
}

function numberEnv(name: string, fallback: number): number {
  const value = Number(process.env[name]);
  return Number.isFinite(value) ? value : fallback;
}

function boolEnv(name: string, fallback: boolean): boolean {
  const value = process.env[name];
  if (value === undefined || value === "") return fallback;
  return !["0", "false", "no", "off"].includes(value.toLowerCase());
}

const HOME = resolve(env("REPARTEE_HOME", process.cwd()));
const DATA_DIR = resolve(env("REPARTEE_DATA", join(HOME, "data")));

/**
 * The worker owns the GPU. It exposes the model lifecycle and an
 * OpenAI-compatible proxy on `modelPort`, and runs llama-server itself on
 * `llamaPort`. Clients keep using the usual `:8080/v1` inference URL.
 */
const MODEL_PORT = numberEnv("REPARTEE_MODEL_PORT", 8080);
const LLAMA_PORT = numberEnv("REPARTEE_LLAMA_PORT", 8081);

export const config = {
  home: HOME,
  dataDir: DATA_DIR,
  recordingsDir: resolve(
    env("REPARTEE_RECORDINGS", join(DATA_DIR, "recordings")),
  ),
  knowledgeBaseDir: resolve(
    env("REPARTEE_KNOWLEDGE_BASE", join(HOME, "knowledge-base")),
  ),
  serialDevice: env("REPARTEE_SERIAL", "/dev/ttyACM0"),

  /** OpenAI-compatible worker proxy; the worker owns llama-server. */
  inferenceUrl: env("REPARTEE_INFERENCE_URL", `http://127.0.0.1:${MODEL_PORT}/v1`),
  inferenceModel: env("REPARTEE_INFERENCE_MODEL", "Qwen3-4B-Instruct-2507"),
  /** Where the worker exposes model control, health, and /v1. */
  modelHost: env("REPARTEE_MODEL_HOST", "127.0.0.1"),
  modelPort: MODEL_PORT,
  /** Where the worker runs its own llama-server. */
  llamaPort: LLAMA_PORT,
  /** Warm the language model while idle so the next query answers immediately. */
  preloadLlm: boolEnv("REPARTEE_PRELOAD_LLM", true),
  /** How long llama-server may take to load before a query gives up. */
  llmLoadTimeoutMs: numberEnv("REPARTEE_LLM_LOAD_TIMEOUT_MS", 300_000),
  /** End-to-end budget for one foreground query request, including model load. */
  queryTimeoutMs: numberEnv("REPARTEE_QUERY_TIMEOUT_MS", 480_000),
  /** Wait this long after the last query before swapping the LLM out for ASR. */
  asrQuietSeconds: numberEnv("REPARTEE_ASR_QUIET_SECONDS", 30),
  /** transcribe.cpp build tree; the resident host binary is built from it. */
  asrBinary: residentAsrBinary(
    env("REPARTEE_ASR_BINARY", DEFAULT_ASR_BINARY),
  ),
  asrModel: resolve(
    env(
      "REPARTEE_ASR_GGUF",
      join(HOME, "models", "Qwen3-ASR-1.7B", "Qwen3-ASR-1.7B-Q8_0.gguf"),
    ),
  ),
  /**
   * Longest piece sent to the speech model, in seconds. 0, the default, uses
   * the project's 35 s chunk length. Qwen3-ASR has no model-stated clip limit
   * (it accepts up to ~87 minutes); the chunks exist to cut in silence, keep
   * language detection fine-grained, and bound a looping decode to one piece.
   */
  asrChunkSeconds: numberEnv("REPARTEE_ASR_CHUNK_SECONDS", 0),
  asrTimeoutMs: numberEnv("REPARTEE_ASR_TIMEOUT_MS", 3_600_000),
  /** CPU threads for the ASR host; 0 lets the library pick. */
  asrThreads: numberEnv("REPARTEE_ASR_THREADS", 0),
  /**
   * cuda only. CUDA measured ~10x faster on encode+decode than CPU, and a CPU
   * fallback would silently make a long recording take minutes instead of
   * seconds. Set REPARTEE_ASR_BACKEND=cpu to override deliberately; there is
   * no automatic fallback.
   */
  asrBackend: env("REPARTEE_ASR_BACKEND", "cuda"),
  /**
   * "auto" lets Qwen3-ASR detect the language of every chunk. An ISO code
   * forces that language instead, which also disables detection: the host then
   * has nothing to filter on and the English gate cannot run.
   */
  asrLanguage: env("REPARTEE_ASR_LANGUAGE", "auto"),
  /**
   * BCP-47 code a chunk must be detected as to be transcribed. Only chunks the
   * model tags with this code enter the archive; the rest are recorded as
   * ignored spans. A recording with no accepted speech is skipped. Empty
   * disables the gate.
   */
  asrRequireLanguage: env("REPARTEE_ASR_REQUIRE_LANGUAGE", "en"),
  /**
   * Seconds to drop from the end of a recording before transcribing it.
   *
   * The firmware records every block while a session is open and closes it only
   * after 60 s of continuous non-speech, so every recording ends with about a
   * minute of room tone. Measured on a real session: speech sits at -33 to
   * -37 dB and the tail at -39 to -43 dB, stable for the full minute.
   *
   * The WAV on disk is never touched; only what reaches the ASR model is
   * shortened, which saves roughly two chunks of wasted transcription per
   * recording. 0 disables the trim.
   */
  asrTrimTailSeconds: numberEnv("REPARTEE_ASR_TRIM_TAIL_SECONDS", 57),
  summaryEnabled: boolEnv("REPARTEE_SUMMARY", true),
  summaryMaxChars: 24_000,
  summaryMaxTokens: 900,
  inferenceTimeoutMs: numberEnv("REPARTEE_INFERENCE_TIMEOUT_MS", 600_000),

  /** Written answers for /api/ask; the language model is always required. */
  answerMaxTokens: numberEnv("REPARTEE_ANSWER_MAX_TOKENS", 512),
  answerContextChars: numberEnv("REPARTEE_ANSWER_CONTEXT_CHARS", 18_000),

  /**
   * Derived retrieval cache. Markdown and transcripts remain canonical; this
   * file can be deleted and rebuilt from the notes at any time.
   */
  retrievalIndexPath: resolve(
    env(
      "REPARTEE_RETRIEVAL_INDEX",
      join(DATA_DIR, "index", "retrieval.sqlite"),
    ),
  ),
  embeddingModel: resolve(
    env(
      "REPARTEE_EMBEDDING_GGUF",
      join(
        HOME,
        "models",
        "Qwen3-Embedding-0.6B-GGUF",
        "Qwen3-Embedding-0.6B-Q8_0.gguf",
      ),
    ),
  ),
  embeddingPort: numberEnv("REPARTEE_EMBEDDING_PORT", 8084),
  retrievalCtxSize: numberEnv("REPARTEE_RETRIEVAL_CTX", 8_192),
  retrievalThreads: numberEnv("REPARTEE_RETRIEVAL_THREADS", 0),
  retrievalLoadTimeoutMs: numberEnv("REPARTEE_RETRIEVAL_LOAD_TIMEOUT_MS", 180_000),
  retrievalRequestTimeoutMs: numberEnv(
    "REPARTEE_RETRIEVAL_REQUEST_TIMEOUT_MS",
    120_000,
  ),

  workerPollSeconds: numberEnv("REPARTEE_WORKER_POLL", 2),

  webHost: env("REPARTEE_WEB_HOST", "127.0.0.1"),
  webPort: numberEnv("REPARTEE_WEB_PORT", 3000),
  production: process.env.NODE_ENV === "production",
} as const;

export function ensureDirs(): void {
  mkdirSync(config.recordingsDir, { recursive: true });
  mkdirSync(config.knowledgeBaseDir, { recursive: true });
}
