/**
 * One owner for the GPU.
 *
 * Qwen3-4B (~5.9 GB) and Qwen3-ASR 1.7B (2.19 GB) do not fit on an 8 GB card
 * together. This manager serializes them:
 *
 *   idle -> ASR (while recordings are being transcribed)
 *        -> LLM (summaries, keys, titles, and user queries)
 *        -> idle after a grace period
 *
 * A user query preempts ASR: the in-flight transcription is aborted, its
 * partial output is discarded by the caller, and the recording stays queued.
 * ASR never preempts a query in flight; the worker waits for the query to
 * finish before swapping back.
 */

import { existsSync } from "node:fs";
import { join } from "node:path";

import { AsrTranscriber, AsrUnavailableError } from "./asr.ts";
import { config } from "./config.ts";
import { InferenceUnavailableError } from "./inference.ts";
import { readLines } from "./lines.ts";
import { logger } from "./log.ts";
import type { Transcript } from "./types.ts";

const log = logger("models");

/** The GPU is serving a query; ASR must wait rather than swap it out. */
export class ModelsBusyError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ModelsBusyError";
  }
}

function findLlamaServer(): string | null {
  const configured = process.env.REPARTEE_LLAMA_SERVER;
  if (configured) {
    return Bun.which(configured) ?? (existsSync(configured) ? configured : null);
  }
  const local = join(config.home, "vendor", "llama.cpp", "bin", "llama-server");
  return Bun.which("llama-server") ?? (existsSync(local) ? local : null);
}

function findLlmModel(): string | null {
  return [
    process.env.REPARTEE_LLM_GGUF ?? "",
    join(
      config.home,
      "models",
      "Qwen3-4B-Instruct-2507-GGUF",
      "Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
    ),
  ].find((path) => existsSync(path)) ?? null;
}

class LlamaServer {
  private child: Bun.Subprocess | null = null;

  constructor(
    private readonly binary: string,
    private readonly model: string,
    private readonly port: number,
    private readonly ngl: string,
  ) {}

  private get origin(): string {
    return `http://127.0.0.1:${this.port}`;
  }

  async healthy(): Promise<boolean> {
    try {
      const response = await fetch(`${this.origin}/health`, {
        signal: AbortSignal.timeout(1_000),
      });
      return response.ok;
    } catch {
      return false;
    }
  }

  async start(): Promise<void> {
    if (this.child && (await this.healthy())) return;
    await this.stop();

    const started = performance.now();
    log.info("loading language model (cold reads can take a few minutes)");
    const child = Bun.spawn(
      [
        this.binary,
        "-m",
        this.model,
        "-c",
        "8192",
        "--host",
        "127.0.0.1",
        "--port",
        String(this.port),
        "-ngl",
        this.ngl,
      ],
      { stdin: "ignore", stdout: "pipe", stderr: "pipe" },
    );
    this.child = child;
    void child.exited.then((code) => {
      if (this.child !== child) return;
      this.child = null;
      log.warn(`llama-server exited (${code}); the next LLM request restarts it`);
    });
    if (child.stdout instanceof ReadableStream) {
      void readLines(child.stdout, (line) => log.debug(`llama: ${line}`));
    }
    if (child.stderr instanceof ReadableStream) {
      void readLines(child.stderr, (line) => log.debug(`llama: ${line}`));
    }

    const deadline = Date.now() + 300_000;
    while (Date.now() < deadline) {
      if (this.child !== child) {
        throw new InferenceUnavailableError(
          "llama-server exited while loading the language model",
        );
      }
      if (await this.healthy()) {
        log.info(
          `language model ready in ${((performance.now() - started) / 1000).toFixed(1)} s`,
        );
        return;
      }
      await Bun.sleep(500);
    }

    await this.stop();
    throw new InferenceUnavailableError(
      "llama-server did not become healthy within 300 s",
    );
  }

  async stop(): Promise<void> {
    const child = this.child;
    this.child = null;
    if (!child) return;
    child.kill("SIGTERM");
    const timer = setTimeout(() => child.kill("SIGKILL"), 5_000);
    try {
      await child.exited;
    } catch {
      // Already gone.
    } finally {
      clearTimeout(timer);
    }
  }
}

export class ModelManager {
  private asr: AsrTranscriber | null = null;
  private llama: LlamaServer | null = null;
  /** Serializes swaps, not the model work itself. */
  private lock: Promise<unknown> = Promise.resolve();
  private activeLlm = 0;
  private activeAsr = 0;
  private lastUse = 0;
  /** After a failed load, do not spawn llama-server again immediately. */
  private llmRetryAt = 0;
  private stopped = false;
  private state: "idle" | "asr" | "llm" = "idle";
  private readonly llamaBinary: string | null;
  private readonly llamaModel: string | null;

  constructor() {
    this.llamaBinary = findLlamaServer();
    this.llamaModel = findLlmModel();
  }

  asrAvailable(): boolean {
    return existsSync(config.asrBinary) && existsSync(config.asrModel);
  }

  llmAvailable(): boolean {
    return this.llamaBinary !== null && this.llamaModel !== null;
  }

  health(): Record<string, unknown> {
    return {
      ok: true,
      state: this.state,
      asr: this.asrAvailable(),
      llm: this.llmAvailable(),
      activeAsr: this.activeAsr,
      activeLlm: this.activeLlm,
    };
  }

  /** Load the language model, aborting ASR if it is resident. */
  async ensureLlm(force = false): Promise<void> {
    await this.serial(async () => {
      if (this.stopped) {
        throw new InferenceUnavailableError("model manager is shutting down");
      }
      if (!this.llamaBinary || !this.llamaModel) {
        throw new InferenceUnavailableError(
          "llama-server or Qwen3-4B GGUF not found; set REPARTEE_LLAMA_SERVER and REPARTEE_LLM_GGUF",
        );
      }
      if (!force && Date.now() < this.llmRetryAt) {
        throw new InferenceUnavailableError(
          "language model is backing off after a failed load; retry shortly",
        );
      }
      if (this.asr) {
        log.info("unloading speech model for the language model");
        await this.asr.close();
        this.asr = null;
      }
      if (!this.llama) {
        this.llama = new LlamaServer(
          this.llamaBinary,
          this.llamaModel,
          config.llamaPort,
          process.env.REPARTEE_NGL ?? "99",
        );
      }
      if (this.stopped) {
        throw new InferenceUnavailableError("model manager is shutting down");
      }
      try {
        await this.llama.start();
      } catch (error) {
        this.state = "idle";
        this.llmRetryAt = Date.now() + 30_000;
        throw error;
      }
      this.llmRetryAt = 0;
      this.state = "llm";
      this.lastUse = Date.now();
    });
  }

  /**
   * Load the speech model, aborting an idle language model. A query in flight
   * is never preempted: the caller leaves the recording queued and retries.
   */
  async ensureAsr(): Promise<AsrTranscriber> {
    return this.serial(async () => {
      if (this.stopped) {
        throw new AsrUnavailableError("model manager is shutting down");
      }
      if (this.activeLlm > 0) {
        throw new ModelsBusyError("a query is using the language model");
      }
      if (!this.asrAvailable()) {
        throw new AsrUnavailableError(
          `ASR not ready: need ${config.asrBinary} and ${config.asrModel}`,
        );
      }
      if (this.llama) {
        log.info("unloading language model for the speech model");
        await this.llama.stop();
        this.llama = null;
      }
      if (!this.asr) this.asr = new AsrTranscriber();
      this.state = "asr";
      this.lastUse = Date.now();
      return this.asr;
    });
  }

  /** Transcribe one recording, ensuring the speech model is resident. */
  async transcribe(path: string): Promise<Transcript> {
    this.activeAsr += 1;
    try {
      const asr = await this.ensureAsr();
      if (this.stopped) {
        throw new AsrUnavailableError("model manager is shutting down");
      }
      return await asr.transcribe(path);
    } finally {
      this.activeAsr -= 1;
      this.lastUse = Date.now();
    }
  }

  /** Run one LLM request against the resident language model. */
  async withLlm<T>(work: () => Promise<T>): Promise<T> {
    this.activeLlm += 1;
    try {
      await this.ensureLlm();
      return await work();
    } finally {
      this.activeLlm -= 1;
      this.lastUse = Date.now();
    }
  }

  /** Free both models. An explicit unload forces it; idle unload does not. */
  async release(force = false): Promise<void> {
    await this.serial(async () => {
      if (!force && (this.activeLlm > 0 || this.activeAsr > 0)) return;
      if (this.asr) {
        await this.asr.close();
        this.asr = null;
      }
      if (this.llama) {
        await this.llama.stop();
        this.llama = null;
      }
      this.state = "idle";
    });
  }

  /** Unload after the configured grace period with no work and no queries. */
  async idle(): Promise<void> {
    if (this.activeLlm > 0 || this.activeAsr > 0 || this.state === "idle") {
      return;
    }
    if (Date.now() - this.lastUse < config.modelIdleSeconds * 1000) return;
    await this.release();
  }

  async shutdown(): Promise<void> {
    this.stopped = true;
    const asr = this.asr;
    this.asr = null;
    if (asr) await asr.close();
    const llama = this.llama;
    this.llama = null;
    if (llama) await llama.stop();
    this.state = "idle";
  }

  private serial<T>(work: () => Promise<T>): Promise<T> {
    const run = this.lock.then(work);
    this.lock = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  }
}
