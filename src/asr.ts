import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { FileSink } from "bun";

import {
  cleanText,
  loadAudioFile,
  planChunks,
  sliceSamples,
  splitAtPause,
} from "./audio.ts";
import { config } from "./config.ts";
import { readLines } from "./lines.ts";
import { logger } from "./log.ts";
import type { AudioChunk, Transcript } from "./types.ts";

const log = logger("asr");

/**
 * The host stops a decode when its output starts looping and reports this for
 * that utterance. Whatever the audio said after the loop was never decoded, so
 * the chunk is split and decoded again rather than stored as it is.
 */
const REPETITION_ERROR = "output repetition";

/** Matches what the host writes for an utterance whose decode was cut short. */
const TRUNCATED_ERROR = "output truncated";

/**
 * Shortest piece a failed chunk is split into. Qwen3-ASR has a repetition
 * guard, but a decode can still run to the context budget; halving the chunk
 * gives the decoder less to say, and bounds what a piece that still fails can
 * cost: a marked gap of at most this many seconds instead of the recording.
 */
const MIN_RETRY_CHUNK_SECONDS = 5;

/**
 * Most utterances sent to the host in one job. One job is a single batched
 * decode whose graph grows with the number of utterances; 48 keeps the graph
 * and its activation memory bounded. A 44-minute recording is about 76 chunks
 * at the default length, so it runs as two jobs.
 */
const MAX_JOB_UTTERANCES = 48;

/**
 * Longest piece the planner produces unless `REPARTEE_ASR_CHUNK_SECONDS`
 * overrides it. Qwen3-ASR accepts much longer input; 35 s keeps cuts in
 * pauses, keeps language detection fine-grained, and limits what one looping
 * decode can lose.
 */
const DEFAULT_CLIP_SECONDS = 35;

interface HostLine {
  event?: "ready" | "done" | "error";
  load_ms?: number;
  file?: string;
  text?: string;
  error?: string | null;
  /**
   * BCP-47 code the model detected for this utterance. Empty when a language
   * hint was supplied or the family reports no detection.
   */
  language?: string;
}

/** One span of the recording, or the halves it was split into. */
interface Piece {
  span: AudioChunk;
  text?: string;
  /** The model decoded the span, but its language was not accepted. */
  ignored?: boolean;
  parts?: Piece[];
}

function spanLabel(span: AudioChunk): string {
  return `${span.startS.toFixed(1)}–${span.endS.toFixed(1)} s`;
}

export class AsrUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "AsrUnavailableError";
  }
}

/** The speech model was stopped on purpose so a query can use the GPU. */
export class AsrPreemptedError extends Error {
  constructor(message = "ASR was cancelled for a language-model query") {
    super(message);
    this.name = "AsrPreemptedError";
  }
}

/**
 * A recording whose speech is not in the required language. The worker discards
 * the recording files rather than admitting it to the archive: nothing failed
 * and non-English audio is not wanted.
 */
export class NonEnglishError extends Error {
  readonly detected: string[];

  constructor(recording: string, detected: string[]) {
    const seen = [...new Set(detected)].sort();
    super(
      `${recording}: no speech in the required language` +
        (seen.length ? ` (detected ${seen.join(", ")})` : ""),
    );
    this.name = "NonEnglishError";
    this.detected = seen;
  }
}

/**
 * Resident speech-to-text process.
 *
 * transcribe-cli loads the model, transcribes, and exits, so every recording
 * pays the model load. This keeps one long-lived process with the model loaded
 * and feeds it jobs over stdin, so the load happens once per process.
 *
 * The backend is the caller's choice: CUDA is fast, but on a small card the
 * caller may unload the language model first or run the ASR host on the CPU.
 */
class AsrHost {
  private process: Bun.Subprocess | null = null;
  private ready: Promise<void> | null = null;
  private lines: string[] = [];
  private waiter: (() => void) | null = null;
  /** True once the current host is gone; the next job starts a fresh one. */
  private dead = false;
  /** True when a query cancelled this host; do not reuse it. */
  private cancelled = false;
  /** True after shutdown(): no further job may start a host. */
  private stopped = false;
  /** Serializes jobs: the host serves one batch at a time. */
  private queue: Promise<unknown> = Promise.resolve();

  constructor(
    private readonly binary: string,
    private readonly model: string,
    private readonly language: string,
    private readonly threads: number,
    private readonly timeoutMs: number,
    private readonly backend: string,
  ) {}

  private async ensureStarted(): Promise<void> {
    if (this.cancelled) throw new AsrPreemptedError();
    if (this.stopped) {
      throw new AsrUnavailableError("ASR host was shut down");
    }
    if (this.ready) return this.ready;
    if (!existsSync(this.binary)) {
      throw new AsrUnavailableError(`ASR host not found at ${this.binary}`);
    }
    if (!existsSync(this.model)) {
      throw new AsrUnavailableError(`ASR model not found at ${this.model}`);
    }

    this.ready = (async () => {
      const args = [
        this.binary,
        "--model",
        this.model,
        "--language",
        this.language,
      ];
      if (this.backend) args.push("--backend", this.backend);
      if (this.threads > 0) args.push("--threads", String(this.threads));

      const started = performance.now();
      const child = Bun.spawn(args, { stdin: "pipe", stdout: "pipe", stderr: "pipe" });
      this.process = child;
      this.dead = false;

      void child.exited.then((code) => {
        this.dead = true;
        this.ready = null;
        this.process = null;
        // A crash must not look like a finished job; wake any waiter so the
        // pending job fails instead of hanging.
        this.waiter?.();
        this.waiter = null;
        if (!this.stopped) {
          log.error(`ASR host exited (${code}); the next job will restart it`);
        }
      });

      void readLines(child.stderr, (line) => log.warn(`host: ${line}`));
      void readLines(child.stdout, (line) => {
        this.lines.push(line);
        this.waiter?.();
        this.waiter = null;
      });

      const first = await this.nextLine();
      const event = JSON.parse(first) as HostLine;
      if (event.event !== "ready") {
        throw new AsrUnavailableError(
          `ASR host did not report ready: ${first}`,
        );
      }
      const loadS = (performance.now() - started) / 1000;
      log.info(
        `ASR host ready in ${loadS.toFixed(1)} s (model load ${(
          (event.load_ms ?? 0) / 1000
        ).toFixed(1)} s)`,
      );
    })().catch((error) => {
      // A failed start must not poison later attempts.
      this.ready = null;
      this.process?.kill();
      this.process = null;
      throw error;
    });

    return this.ready;
  }

  private async nextLine(): Promise<string> {
    for (;;) {
      if (this.cancelled) throw new AsrPreemptedError();
      const line = this.lines.shift();
      if (line !== undefined) return line;
      if (this.dead) {
        throw new AsrUnavailableError("ASR host exited while a job was running");
      }
      const { promise, resolve } = Promise.withResolvers<void>();
      this.waiter = resolve;
      await promise;
    }
  }

  /**
   * Transcribe raw float32 mono 16 kHz PCM files in one batch. `pcm` holds one
   * path per utterance; the host decodes them all in a single run.
   */
  async transcribeFiles(files: string[], counts: number[]): Promise<HostLine[]> {
    const job = this.queue.then(() => this.runJob(files, counts));
    // Keep the chain alive even when a job rejects, so later jobs still run.
    this.queue = job.catch(() => {});
    return job;
  }

  private async runJob(files: string[], counts: number[]): Promise<HostLine[]> {
    await this.ensureStarted();
    if (this.cancelled) throw new AsrPreemptedError();
    const child = this.process;
    if (!child) {
      throw new AsrUnavailableError("ASR host is not running");
    }

    const dir = mkdtempSync(join(tmpdir(), "repartee-asr-"));
    const listFile = join(dir, "list.txt");
    try {
      writeFileSync(
        listFile,
        `${files.map((file, index) => `${file} ${counts[index]}`).join("\n")}\n`,
      );

      // `stdin: "pipe"` yields a FileSink, which has no getWriter().
      const stdin = child.stdin as FileSink;
      stdin.write(`${listFile}\n`);
      await stdin.flush();

      // One cancellable timer per job. Racing each read against a fresh sleep
      // would leave the losing timer pending and keep the event loop alive for
      // the whole timeout after the job is done.
      const { promise: expired, resolve: expire } = Promise.withResolvers<void>();
      const timer = setTimeout(() => {
        // A wedged decode must not take the process down with it: restart the
        // host so the next recording gets a clean model.
        this.kill();
        expire();
      }, this.timeoutMs);

      const rows: HostLine[] = [];
      try {
        for (;;) {
          const line = await Promise.race([
            this.nextLine(),
            expired.then(() => {
              throw new Error(
                `ASR host timed out after ${Math.round(this.timeoutMs / 1000)} s`,
              );
            }),
          ]);

          const parsed = JSON.parse(line) as HostLine;
          if (parsed.event === "done") return rows;
          if (parsed.event === "error") {
            // A job-level fault (out of memory, backend error) leaves the model
            // loaded, so the host keeps serving.
            throw new Error(`ASR host: ${parsed.error ?? "unknown error"}`);
          }
          rows.push(parsed);
        }
      } finally {
        clearTimeout(timer);
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }

  /** Kill the current host and drop its state; the next job starts a fresh one. */
  private kill(): void {
    this.dead = true;
    this.ready = null;
    this.process?.kill();
    this.process = null;
    this.lines = [];
    this.waiter?.();
    this.waiter = null;
  }

  /** Stop immediately so a foreground language-model query can take the GPU. */
  cancel(): Promise<void> {
    this.cancelled = true;
    const child = this.process;
    this.kill();
    if (!child) return Promise.resolve();
    return Promise.race([
      child.exited.then(
        () => undefined,
        () => undefined,
      ),
      Bun.sleep(3_000),
    ]);
  }

  wasCancelled(): boolean {
    return this.cancelled;
  }

  /** Stop the host. Safe to call when it was never started. */
  async shutdown(): Promise<void> {
    const child = this.process;
    this.stopped = true;
    this.ready = null;
    this.process = null;
    if (!child) return;
    try {
      (child.stdin as FileSink).end();
    } catch {
      // Already gone.
    }
    const { promise: exited, resolve: markExited } = Promise.withResolvers<void>();
    const timer = setTimeout(() => {
      child.kill();
      markExited();
    }, 3_000);
    void child.exited.then(() => markExited());
    try {
      await exited;
    } finally {
      clearTimeout(timer);
    }
  }
}

/**
 * Drop the last `seconds` of a recording, defaulting to the configured value.
 *
 * The firmware keeps a session open for 60 s of continuous non-speech before
 * closing it, so every recording ends with about a minute of room tone. The
 * caller must guarantee the recording came from that firmware: a recording
 * made before it closed after 2 s, and cutting 57 s from one of those would
 * delete real speech.
 *
 * A recording shorter than the trim is emptied, not skipped. That is
 * deliberate: a session only opens after speech, so a file this short holds
 * nothing worth transcribing, and keeping the guard would only preserve noise.
 */
export function trimTail(
  samples: Float32Array,
  sampleRate: number,
  seconds: number = config.asrTrimTailSeconds,
): Float32Array {
  const drop = Math.floor(seconds * sampleRate);
  if (drop <= 0) return samples;
  return samples.subarray(0, Math.max(0, samples.length - drop));
}

/**
 * Speech-to-text through the resident ASR host.
 *
 * Audio is cut into pause-aligned chunks and every chunk of a recording is
 * decoded by one batch run, so the model is loaded once per process instead of
 * once per recording. When auto-detection is active and a required language is
 * set, only chunks the model tags with that language are kept; the others are
 * reported as ignored spans.
 */
export class AsrTranscriber {
  readonly binary: string;
  readonly model: string;
  readonly language: string;
  readonly requireLanguage: string;
  /** Set only to override the default chunk length; 0 means "use the default". */
  readonly chunkSecondsOverride: number;
  readonly chunkSeconds: number;
  /** True when the model is asked to detect the language of each chunk. */
  private readonly autoDetect: boolean;
  readonly timeoutMs: number;
  readonly threads: number;
  readonly backend: string;
  readonly trimSeconds: number;
  private readonly host: AsrHost;

  constructor(
    options: {
      binary?: string;
      model?: string;
      language?: string;
      requireLanguage?: string;
      chunkSeconds?: number;
      timeoutMs?: number;
      threads?: number;
      backend?: string;
      trimSeconds?: number;
    } = {},
  ) {
    this.binary = options.binary ?? config.asrBinary;
    this.model = options.model ?? config.asrModel;
    this.language = (options.language ?? config.asrLanguage).trim().toLowerCase();
    this.requireLanguage = (
      options.requireLanguage ?? config.asrRequireLanguage
    )
      .trim()
      .toLowerCase();
    this.chunkSecondsOverride = options.chunkSeconds ?? config.asrChunkSeconds;
    this.chunkSeconds =
      this.chunkSecondsOverride > 0
        ? this.chunkSecondsOverride
        : DEFAULT_CLIP_SECONDS;
    this.autoDetect = this.language === "" || this.language === "auto";
    this.timeoutMs = options.timeoutMs ?? config.asrTimeoutMs;
    this.threads = options.threads ?? config.asrThreads;
    this.backend = options.backend ?? config.asrBackend;
    this.trimSeconds = options.trimSeconds ?? config.asrTrimTailSeconds;
    this.host = new AsrHost(
      this.binary,
      this.model,
      this.language,
      this.threads,
      this.timeoutMs,
      this.backend,
    );
  }

  /** Release the resident model. Used by one-shot commands and tests. */
  async close(): Promise<void> {
    await this.host.shutdown();
  }

  /** Abort an in-flight job and kill the host; the recording stays queued. */
  cancel(): Promise<void> {
    return this.host.cancel();
  }

  async transcribe(path: string): Promise<Transcript> {
    if (this.host.wasCancelled()) throw new AsrPreemptedError();
    if (!existsSync(this.binary)) {
      throw new AsrUnavailableError(`ASR host not found at ${this.binary}`);
    }
    if (!existsSync(this.model)) {
      throw new AsrUnavailableError(`ASR model not found at ${this.model}`);
    }

    const started = performance.now();
    const loaded = await loadAudioFile(path);
    const durationS = loaded.samples.length / loaded.sampleRate;
    // Drop the firmware's closing minute of room tone before chunking. The WAV
    // on disk keeps the full recording; only this copy is shortened.
    const samples = trimTail(loaded.samples, loaded.sampleRate, this.trimSeconds);
    const keptS = samples.length / loaded.sampleRate;
    const sampleRate = loaded.sampleRate;
    const clipSeconds = this.chunkSeconds;
    const chunks = planChunks(samples, sampleRate, clipSeconds);
    log.info(
      `${path}: ${durationS.toFixed(2)} s` +
        (keptS < durationS ? `, transcribing ${keptS.toFixed(2)} s` : "") +
        `, ${chunks.length} chunk(s) of <=${clipSeconds} s`,
    );

    const dir = mkdtempSync(join(tmpdir(), "repartee-asr-"));
    try {
      const roots: Piece[] = chunks.map((span) => ({ span }));
      // The host serves one batch at a time, so a failed span's halves are
      // decoded in their own job rather than spliced into a later one. A long
      // recording is sent as several jobs, because the batched decode's graph
      // grows with the number of utterances.
      let pending = roots;
      let batch = 0;
      let acceptedLanguage = "";
      const detectedLanguages: string[] = [];

      while (pending.length) {
        const retry: Piece[] = [];
        for (let start = 0; start < pending.length; start += MAX_JOB_UTTERANCES) {
          const group = pending.slice(start, start + MAX_JOB_UTTERANCES);
          const files: string[] = [];
          const counts: number[] = [];
          for (const [index, piece] of group.entries()) {
            const pcm = sliceSamples(samples, piece.span, sampleRate);
            const file = join(dir, `${batch}-${String(index).padStart(4, "0")}.f32`);
            // The host reads raw float32; no WAV header to parse per utterance.
            writeFileSync(file, new Float32Array(pcm));
            files.push(file);
            counts.push(pcm.length);
          }
          batch += 1;

          const rows = await this.host.transcribeFiles(files, counts);
          if (rows.length !== group.length) {
            throw new Error(
              `${path}: ASR host returned ${rows.length} rows for ${group.length} chunks`,
            );
          }

          for (const [index, row] of rows.entries()) {
            const piece = group[index]!;
            if (!row.error) {
              const text = cleanText(row.text ?? "");
              const detected = (row.language ?? "").trim().toLowerCase();
              if (detected) detectedLanguages.push(detected);

              if (text && this.requireLanguage && this.autoDetect) {
                if (detected !== this.requireLanguage) {
                  log.warn(
                    `${path}: ${spanLabel(piece.span)} detected ` +
                      `${detected || "no language"}, not ${this.requireLanguage}; ` +
                      "ignoring this span",
                  );
                  piece.ignored = true;
                  continue;
                }
              }

              piece.text = text;
              if (text && !acceptedLanguage) {
                acceptedLanguage = this.autoDetect ? detected : this.language;
              }
              continue;
            }
            const split =
              row.error.includes(REPETITION_ERROR) ||
              row.error.includes(TRUNCATED_ERROR);
            const lengthS = piece.span.endS - piece.span.startS;
            if (!split) {
              throw new Error(
                `${path}: chunk ${spanLabel(piece.span)} failed: ${row.error}`,
              );
            }
            if (lengthS <= MIN_RETRY_CHUNK_SECONDS) {
              // Smallest piece the split allows. Its text is missing whatever
              // followed the loop, so it is dropped rather than stored, and the
              // gap is reported — a recording is never lost to one bad span.
              log.warn(
                `${path}: ${spanLabel(piece.span)} still ${row.error.split(":")[0]} at ` +
                  `${lengthS.toFixed(1)} s; leaving this span out of the transcript`,
              );
              piece.parts = [];
              continue;
            }
            log.warn(
              `${path}: ${spanLabel(piece.span)} ${row.error.split(":")[0]}; ` +
                `retrying as two shorter spans`,
            );
            piece.parts = splitAtPause(samples, sampleRate, piece.span).map((span) => ({
              span,
            }));
            retry.push(...piece.parts);
          }
        }
        pending = retry;
      }

      const pieces: string[] = [];
      const gaps: AudioChunk[] = [];
      const ignored: AudioChunk[] = [];
      const collect = (piece: Piece): void => {
        if (piece.ignored) {
          ignored.push(piece.span);
          return;
        }
        if (piece.parts) {
          if (!piece.parts.length) gaps.push(piece.span);
          for (const part of piece.parts) collect(part);
          return;
        }
        if (piece.text) pieces.push(piece.text);
      };
      for (const root of roots) collect(root);

      if (gaps.length) {
        log.warn(
          `${path}: transcript has ${gaps.length} untranscribed span(s): ` +
            gaps.map(spanLabel).join(", "),
        );
      }
      if (ignored.length) {
        log.info(
          `${path}: ignored ${ignored.length} span(s) not in ${this.requireLanguage}: ` +
            ignored.map(spanLabel).join(", "),
        );
      }

      // Every span decoded without a failure and every one was in another
      // language: this is a non-English recording, not a transcription failure.
      if (
        this.requireLanguage &&
        this.autoDetect &&
        !pieces.length &&
        ignored.length &&
        !gaps.length
      ) {
        throw new NonEnglishError(path, detectedLanguages);
      }

      return {
        text: pieces.join(" ").trim(),
        language:
          acceptedLanguage ||
          (this.autoDetect ? this.requireLanguage || "unknown" : this.language),
        durationS,
        chunks,
        words: [],
        gaps,
        ignored,
        model: this.model,
        elapsedS: (performance.now() - started) / 1000,
      };
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }
}

/* ---------- worker-owned model server client ---------- */

function modelBase(): string {
  return `http://${config.modelHost}:${config.modelPort}`;
}

export async function modelServerHealthy(): Promise<boolean> {
  try {
    const response = await fetch(`${modelBase()}/health`, {
      signal: AbortSignal.timeout(1_000),
    });
    return response.ok;
  } catch {
    return false;
  }
}

/** Transcribe through the resident worker instead of starting a second model. */
export class RemoteTranscriber {
  async transcribe(path: string): Promise<Transcript> {
    let response: Response;
    try {
      response = await fetch(`${modelBase()}/asr/transcribe`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ path }),
        signal: AbortSignal.timeout(config.asrTimeoutMs),
      });
    } catch (error) {
      throw new AsrUnavailableError(
        `${modelBase()}/asr/transcribe: ${
          error instanceof Error ? error.message : String(error)
        }`,
      );
    }

    if (response.status === 422) {
      const payload = (await response.json().catch(() => ({}))) as {
        detected?: unknown;
      };
      const detected = Array.isArray(payload.detected)
        ? payload.detected.filter((code): code is string => typeof code === "string")
        : [];
      throw new NonEnglishError(path, detected);
    }
    if (response.status === 409) {
      throw new AsrPreemptedError(
        (await response.text().catch(() => "")) || "preempted",
      );
    }
    if (response.status === 503) {
      throw new AsrUnavailableError(
        (await response.text().catch(() => "")) || "model unavailable",
      );
    }
    if (!response.ok) {
      throw new Error(
        `${modelBase()}/asr/transcribe: HTTP ${response.status} ` +
          (await response.text().catch(() => "")),
      );
    }
    return (await response.json()) as Transcript;
  }
}
