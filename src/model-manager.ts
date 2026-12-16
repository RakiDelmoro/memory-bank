/**
 * One owner for the GPU.
 *
 * Qwen3-4B (~5.9 GB) and Qwen3-ASR 1.7B (2.19 GB) do not fit on an 8 GB card
 * together, so one model is resident at a time and one LLM job runs at a time.
 *
 *   Priority 1  user query (foreground, non-preemptible once running)
 *   Priority 2  background LLM (summaries, keys, titles, index cards)
 *   Priority 3  ASR backlog (only .done recordings, only while quiet)
 *   Priority 4  idle LLM warm-up
 *
 * The LLM is the default resident model. A query aborts background LLM work
 * and ASR immediately; background LLM yields to queries and never interrupts
 * ASR. Background work is retryable, so its recordings stay queued.
 */

import { existsSync } from "node:fs";
import { join } from "node:path";

import { AsrTranscriber, AsrUnavailableError } from "./asr.ts";
import { config } from "./config.ts";
import {
  BackgroundPreemptedError,
  InferenceUnavailableError,
  type LlmPriority,
} from "./inference.ts";
import { readLines } from "./lines.ts";
import { logger } from "./log.ts";
import type { Transcript } from "./types.ts";

const log = logger("models");

export type ModelState = "unloaded" | "loading_asr" | "asr" | "loading_llm" | "llm";
export type LlmReason = LlmPriority | "warm" | "manual";

/** The GPU is serving a query; lower-priority work waits rather than swaps. */
export class ModelsBusyError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ModelsBusyError";
  }
}

export function findLlamaServer(): string | null {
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

    const timeoutS = Math.max(1, Math.round(config.llmLoadTimeoutMs / 1000));
    const deadline = Date.now() + config.llmLoadTimeoutMs;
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
      `llama-server did not become healthy within ${timeoutS} s`,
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
  /** Serializes model swaps, not the model work itself. */
  private swapLock: Promise<unknown> = Promise.resolve();
  /** One LLM request at a time: either a query or one background job. */
  private workLock: Promise<unknown> = Promise.resolve();
  private queryPending = 0;
  private queryActive = 0;
  private backgroundActive = 0;
  private backgroundControllers = new Set<AbortController>();
  private asrStop: Promise<void> = Promise.resolve();
  private activeAsr = 0;
  private lastQueryAt = 0;
  private llmRetryAt = 0;
  private stopped = false;
  private state: ModelState = "unloaded";
  private loadingReason: LlmReason | null = null;
  private preempted: "asr" | "background-llm" | null = null;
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

  status(): Record<string, unknown> {
    return {
      ok: true,
      state: this.state,
      resident: this.state === "llm" ? "llm" : this.state === "asr" ? "asr" : "none",
      loadingReason: this.loadingReason,
      preempted: this.preempted,
      queryPending: this.queryPending,
      queryActive: this.queryActive,
      backgroundLlmActive: this.backgroundActive,
      activeLlm: this.queryPending + this.queryActive + this.backgroundActive,
      activeAsr: this.activeAsr,
      asr: this.asrAvailable(),
      llm: this.llmAvailable(),
      llmLoaded: this.state === "llm",
      asrLoaded: this.state === "asr",
    };
  }

  health(): Record<string, unknown> {
    return this.status();
  }

  private hasForeground(): boolean {
    return this.queryPending + this.queryActive > 0;
  }

  private preemptBackgroundLlm(): void {
    if (!this.backgroundActive && !this.backgroundControllers.size) return;
    this.preempted = "background-llm";
    for (const controller of this.backgroundControllers) controller.abort();
  }

  private preemptAsr(): void {
    if (!this.asr && this.state !== "asr") return;
    this.preempted = "asr";
    const asr = this.asr;
    this.asr = null;
    if (this.state === "asr") this.state = "unloaded";
    if (asr) {
      const stopped = asr.cancel();
      this.asrStop = this.asrStop.then(() => stopped).catch(() => undefined);
    }
  }

  /** Load the language model, preempting ASR only for a foreground query. */
  async ensureLlm(reason: LlmReason = "query"): Promise<void> {
    if (reason === "query" || reason === "manual") this.preemptAsr();
    await this.swap(async () => {
      if (this.stopped) {
        throw new InferenceUnavailableError("model manager is shutting down");
      }
      if (!this.llamaBinary || !this.llamaModel) {
        throw new InferenceUnavailableError(
          "llama-server or Qwen3-4B GGUF not found; set REPARTEE_LLAMA_SERVER and REPARTEE_LLM_GGUF",
        );
      }
      if (reason !== "query" && reason !== "manual" && Date.now() < this.llmRetryAt) {
        throw new InferenceUnavailableError(
          "language model is backing off after a failed load; retry shortly",
        );
      }
      if (reason === "background" || reason === "warm") {
        if (
          this.hasForeground() ||
          this.activeAsr > 0 ||
          this.state === "loading_asr"
        ) {
          throw new ModelsBusyError(
            "background language-model work is waiting for an idle language model",
          );
        }
      }
      if (this.asr) {
        if (reason === "query" || reason === "manual") {
          this.preemptAsr();
        } else {
          // Idle resident ASR yields the GPU to indexing/warm-up; an active
          // transcription (activeAsr > 0) was already rejected above.
          const asr = this.asr;
          this.asr = null;
          if (this.state === "asr") this.state = "unloaded";
          const stopped = asr.cancel();
          this.asrStop = this.asrStop.then(() => stopped).catch(() => undefined);
        }
      }
      await this.asrStop;
      if (this.state === "llm" && this.llama) {
        
        return;
      }
      if (!this.llama) {
        this.llama = new LlamaServer(
          this.llamaBinary,
          this.llamaModel,
          config.llamaPort,
          process.env.REPARTEE_NGL ?? "99",
        );
      }
      this.state = "loading_llm";
      this.loadingReason = reason;
      if (reason === "query") {
        log.info(
          this.preempted
            ? "loading language model for query after pausing background work"
            : "loading language model for query",
        );
      }
      try {
        await this.llama.start();
      } catch (error) {
        this.state = "unloaded";
        this.loadingReason = null;
        this.llmRetryAt = Date.now() + 30_000;
        throw error;
      }
      this.llmRetryAt = 0;
      this.state = "llm";
      this.loadingReason = null;
      
    });
  }

  /**
   * Load ASR for a `.done` recording. It never preempts a query or background
   * LLM work, and it waits out the quiet window after the latest query.
   */
  async ensureAsr(): Promise<AsrTranscriber> {
    return this.swap(async () => {
      if (this.stopped) {
        throw new AsrUnavailableError("model manager is shutting down");
      }
      if (this.hasForeground()) {
        throw new ModelsBusyError("a query is using the language model");
      }
      if (this.backgroundActive > 0 || this.backgroundControllers.size > 0) {
        throw new ModelsBusyError("background indexing is using the language model");
      }
      if (
        config.asrQuietSeconds > 0 &&
        this.lastQueryAt > 0 &&
        Date.now() - this.lastQueryAt < config.asrQuietSeconds * 1000
      ) {
        throw new ModelsBusyError("waiting for the query quiet window");
      }
      if (this.state === "loading_llm") {
        throw new ModelsBusyError("language model is loading");
      }
      if (!this.asrAvailable()) {
        throw new AsrUnavailableError(
          `ASR not ready: need ${config.asrBinary} and ${config.asrModel}`,
        );
      }
      if (this.state === "asr" && this.asr) {
        
        return this.asr;
      }
      this.state = "loading_asr";
      if (this.llama) {
        log.info("unloading language model for the speech model");
        await this.llama.stop();
        this.llama = null;
      }
      if (this.hasForeground()) {
        this.state = "unloaded";
        throw new ModelsBusyError("a query arrived while switching to the speech model");
      }
      this.asr = new AsrTranscriber();
      this.state = "asr";
      
      return this.asr;
    });
  }

  /** Transcribe one recording; cancellation leaves it queued by the caller. */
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
      
    }
  }

  /**
   * Run one LLM request. Queries take the work slot first, aborting a running
   * background job; background jobs never start while a query or ASR works.
   */
  async withLlm<T>(
    priority: LlmPriority,
    work: (signal: AbortSignal) => Promise<T>,
  ): Promise<T> {
    if (this.stopped) {
      throw new InferenceUnavailableError("model manager is shutting down");
    }
    if (priority === "query") {
      this.queryPending += 1;
      this.lastQueryAt = Date.now();
      this.preemptBackgroundLlm();
      this.preemptAsr();
      let consumed = false;
      try {
        return await this.exclusive(async () => {
          this.queryPending -= 1;
          consumed = true;
          this.queryActive += 1;
          try {
            await this.ensureLlm("query");
            this.preempted = null;
            return await work(new AbortController().signal);
          } finally {
            this.queryActive -= 1;
            
            this.lastQueryAt = Date.now();
            if (!this.hasForeground()) this.preempted = null;
          }
        });
      } finally {
        if (!consumed) this.queryPending = Math.max(0, this.queryPending - 1);
      }
    }

    if (
      this.hasForeground() ||
      this.backgroundActive > 0 ||
      this.backgroundControllers.size > 0 ||
      this.activeAsr > 0 ||
      this.state === "loading_asr"
    ) {
      throw new ModelsBusyError(
        "background language-model work is waiting for an idle language model",
      );
    }

    const controller = new AbortController();
    this.backgroundControllers.add(controller);
    try {
      return await this.exclusive(async () => {
        if (
          controller.signal.aborted ||
          this.hasForeground() ||
          this.activeAsr > 0 ||
          this.state === "loading_asr"
        ) {
          throw new BackgroundPreemptedError(
            this.hasForeground()
              ? "a query took priority over background indexing"
              : "speech transcription is still loading the GPU",
          );
        }
        this.backgroundActive += 1;
        try {
          await this.ensureLlm("background");
          if (controller.signal.aborted || this.hasForeground()) {
            throw new BackgroundPreemptedError(
              "a query took priority over background indexing",
            );
          }
          try {
            return await work(controller.signal);
          } catch (error) {
            if (controller.signal.aborted) {
              throw new BackgroundPreemptedError(
                "a query took priority over background indexing",
              );
            }
            throw error;
          }
        } finally {
          this.backgroundActive -= 1;
          
        }
      });
    } finally {
      this.backgroundControllers.delete(controller);
    }
  }

  /** Warm the LLM while idle; never interrupt a query, background LLM, or ASR. */
  async warmLlm(): Promise<void> {
    if (!config.preloadLlm || this.stopped) return;
    if (
      this.hasForeground() ||
      this.backgroundActive > 0 ||
      this.backgroundControllers.size > 0 ||
      this.activeAsr > 0 ||
      this.state === "loading_asr" ||
      this.state === "loading_llm" ||
      this.state === "llm"
    ) {
      return;
    }
    try {
      await this.ensureLlm("warm");
    } catch (error) {
      log.debug(
        `idle warm skipped: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
  }

  /** Free both models. An explicit unload forces it; idle never unloads. */
  async release(force = false): Promise<void> {
    await this.swap(async () => {
      if (!force && (this.queryActive > 0 || this.backgroundActive > 0 || this.activeAsr > 0)) {
        return;
      }
      for (const controller of this.backgroundControllers) controller.abort();
      this.backgroundControllers.clear();
      if (this.asr) {
        const asr = this.asr;
        this.asr = null;
        const stopped = asr.cancel();
        this.asrStop = this.asrStop.then(() => stopped).catch(() => undefined);
      }
      await this.asrStop;
      if (this.llama) {
        const llama = this.llama;
        this.llama = null;
        await llama.stop();
      }
      this.state = "unloaded";
      this.loadingReason = null;
    });
  }

  async shutdown(): Promise<void> {
    this.stopped = true;
    for (const controller of this.backgroundControllers) controller.abort();
    this.backgroundControllers.clear();
    const asr = this.asr;
    this.asr = null;
    if (asr) {
      const stopped = asr.cancel();
      this.asrStop = this.asrStop.then(() => stopped).catch(() => undefined);
    }
    await this.asrStop;
    const llama = this.llama;
    this.llama = null;
    if (llama) await llama.stop();
    this.state = "unloaded";
    this.loadingReason = null;
  }

  private swap<T>(work: () => Promise<T>): Promise<T> {
    const run = this.swapLock.then(work);
    this.swapLock = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  }

  private exclusive<T>(work: () => Promise<T>): Promise<T> {
    const run = this.workLock.then(work);
    this.workLock = run.then(
      () => undefined,
      () => undefined,
    );
    return run;
  }
}
