import { unlinkSync } from "node:fs";
import { basename, resolve } from "node:path";
import { parseArgs } from "node:util";

import { config, ensureDirs } from "./config.ts";
import {
  AsrTranscriber,
  RemoteTranscriber,
  modelServerHealthy,
} from "./asr.ts";
import { InferenceClient } from "./inference.ts";
import { ModelManager } from "./model-manager.ts";
import { startModelServer } from "./model-server.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import { logger } from "./log.ts";
import { runSerial } from "./receiver.ts";
import { HybridRetriever, LlmRetrievalClient } from "./retrieval.ts";
import {
  LocalEmbeddingModels,
  embeddingModelAvailable,
} from "./retrieval-index.ts";
import { createMetadataExtractor } from "./metadata.ts";
import { reindexNotes } from "./reindex.ts";
import { startServer, SearchService } from "./api.ts";
import {
  errorPath,
  indexTranscript,
  runWorker,
  skipPath,
  transcribeRecording,
  type Transcriber,
} from "./worker.ts";

const log = logger("cli");

function text(value: unknown, fallback: string): string {
  return typeof value === "string" ? value : fallback;
}

function numberValue(value: unknown, fallback: number): number {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function flag(value: unknown): boolean {
  return value === true || value === "true";
}

function valuesOf(args: string[], options: Record<string, { type: "string" | "boolean" }>) {
  return parseArgs({ args, options, allowPositionals: true, strict: true });
}

function print(value: unknown): void {
  console.log(JSON.stringify(value, null, 2));
}

async function receiver(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    serial: { type: "string" },
    out: { type: "string" },
  });
  ensureDirs();
  await runSerial(
    text(parsed.values.serial, config.serialDevice),
    resolve(text(parsed.values.out, config.recordingsDir)),
  );
}

async function worker(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    "knowledge-base": { type: "string" },
    recordings: { type: "string" },
    poll: { type: "string" },
    once: { type: "boolean" },
  });
  const root = resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir));
  const recordings = resolve(text(parsed.values.recordings, config.recordingsDir));
  const manager = new ModelManager();
  const server = startModelServer(manager);
  const inference = new InferenceClient({ priority: "background" });
  const metadata = createMetadataExtractor(root, inference);
  const transcriber: Transcriber = {
    transcribe: (path) => manager.transcribe(path),
  };

  let stopping = false;
  const stop = async (): Promise<void> => {
    if (stopping) return;
    stopping = true;
    server.stop();
    await manager.shutdown();
  };
  process.once("SIGINT", () => void stop().then(() => process.exit(0)));
  process.once("SIGTERM", () => void stop().then(() => process.exit(0)));

  try {
    await runWorker({
      root,
      recordings,
      pollSeconds: numberValue(parsed.values.poll, config.workerPollSeconds),
      transcriber,
      summarizer: inference,
      once: flag(parsed.values.once),
      metadata,
      warm: () => manager.warmLlm(),
    });
  } finally {
    await stop();
  }
}

async function reindex(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    "knowledge-base": { type: "string" },
    start: { type: "string" },
    limit: { type: "string" },
    "dry-run": { type: "boolean" },
    "no-backup": { type: "boolean" },
    json: { type: "boolean" },
  });
  const root = resolve(
    text(parsed.values["knowledge-base"], config.knowledgeBaseDir),
  );
  if (!(await modelServerHealthy())) {
    throw new Error("the worker owns the models; start `bun run dev` first");
  }
  const inference = new InferenceClient({ priority: "background" });
  const limit = parsed.values.limit
    ? numberValue(parsed.values.limit, 0)
    : undefined;
  const start = parsed.values.start
    ? numberValue(parsed.values.start, 1)
    : undefined;
  const result = await reindexNotes({
    root,
    extractor: createMetadataExtractor(root, inference),
    start,
    limit,
    dryRun: flag(parsed.values["dry-run"]),
    backup: !flag(parsed.values["no-backup"]),
    onProgress: (progress) => {
      const base = `[reindex ${progress.index}/${progress.total}] ${progress.id}`;
      if (progress.stage === "chunk") {
        console.error(`${base} · chunk ${progress.chunk}/${progress.chunks}`);
      } else if (progress.stage === "reduce") {
        console.error(`${base} · writing metadata`);
      } else if (progress.stage === "repair") {
        console.error(`${base} · repairing ungrounded numbers`);
      } else {
        console.error(base);
      }
    },
  });
  if (flag(parsed.values.json)) {
    print(result);
  } else {
    console.log(
      `reindexed ${result.processed}/${result.total}: ${result.updated} updated, ` +
        `${result.unchanged} unchanged, ${result.failed.length} failed` +
        (result.paused ? " (paused)" : ""),
    );
    if (result.backup) console.log(`backup: ${result.backup}`);
    if (result.failed.length) console.log(`failed: ${result.failed.join(", ")}`);
  }
  if (result.failed.length || result.paused) process.exitCode = 1;
}

async function serve(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    "knowledge-base": { type: "string" },
    "no-ask": { type: "boolean" },
  });
  const root = resolve(text(parsed.values["knowledge-base"], config.knowledgeBaseDir));
  // The graph needs no model, so `web` starts whether or not one is running.
  // Question answering is attached only when the LLM answers, and `/health`
  // reports which of the two you have.
  let retriever: HybridRetriever | null = null;
  if (!flag(parsed.values["no-ask"])) {
    const client = new InferenceClient();
    if (await client.health()) {
      const models = embeddingModelAvailable()
        ? new LocalEmbeddingModels()
        : null;
      if (!models) {
        log.warn(
          "embedding model is missing; using lexical retrieval only. " +
            "Run `.devcontainer/setup-models.sh` for hybrid retrieval.",
        );
      }
      retriever = new HybridRetriever({
        root,
        llm: new LlmRetrievalClient(client),
        embedder: models?.embedder ?? null,
        onWarm: models ? () => models.warm() : undefined,
        onClose: models ? () => models.close() : undefined,
      });
    } else {
      log.warn(
        `no language model at ${client.url}; serving the graph only. ` +
          "Run `bun run dev` for question answering.",
      );
    }
  }
  const service = new SearchService({ knowledgeBaseDir: root, retriever });
  await service.initialize();
  const web = startServer(service);
  let stopping = false;
  const stop = async (): Promise<void> => {
    if (stopping) return;
    stopping = true;
    web.stop(true);
    await service.close();
    process.exit(0);
  };
  process.once("SIGINT", () => void stop());
  process.once("SIGTERM", () => void stop());
}

async function askCommand(args: string[]): Promise<void> {
  const parsed = valuesOf(args, {
    "knowledge-base": { type: "string" },
    json: { type: "boolean" },
  });
  const query = parsed.positionals.join(" ").trim();
  if (!query) throw new Error("ask needs a query");
  const root = resolve(
    text(parsed.values["knowledge-base"], config.knowledgeBaseDir),
  );
  const client = new InferenceClient();
  const models = embeddingModelAvailable()
    ? new LocalEmbeddingModels()
    : null;
  const retriever = new HybridRetriever({
    root,
    llm: new LlmRetrievalClient(client),
    embedder: models?.embedder ?? null,
    onWarm: models ? () => models.warm() : undefined,
    onClose: models ? () => models.close() : undefined,
  });
  try {
    const result = await retriever.ask(query);
    if (flag(parsed.values.json)) {
      print(result);
      return;
    }
    console.log(result.answer);
    if (result.sessions.length) {
      console.log("");
      console.log("sources:");
      for (const id of result.sessions) console.log(`  ${id}`);
    }
  } finally {
    await retriever.closeAsync();
  }
}

async function main(): Promise<void> {
  const [command, ...rest] = process.argv.slice(2);
  if (!command || command === "help" || command === "--help" || command === "-h") {
    console.log(
      [
        "usage: bun run <command> [options]",
        "",
        "  dev              start worker, receiver, and web UI",
        "  check            typecheck and run tests",
        "  process <wav>    transcribe and store one recording",
        "                   --asr-only   stop after the transcript",
        "                   --json       print the transcript JSON with --asr-only",
        "  ask <query>      answer a question with hybrid retrieval",
        "  reindex          rebuild note metadata from stored transcripts",
        "                   --start N --limit N --dry-run --no-backup --json",
        "  show [id]        list recent conversations, or print one",
      ].join("\n"),
    );
    return;
  }

  if (command === "receiver") return receiver(rest);
  if (command === "worker") return worker(rest);
  if (command === "serve") return serve(rest);
  if (command === "ask") return askCommand(rest);
  if (command === "reindex") return reindex(rest);

  if (command === "show") {
    const parsed = valuesOf(rest, {
      "knowledge-base": { type: "string" },
      limit: { type: "string" },
    });
    const root = resolve(
      text(parsed.values["knowledge-base"], config.knowledgeBaseDir),
    );
    const id = parsed.positionals[0];
    if (!id) {
      print(knowledgeBase.recent(root, numberValue(parsed.values.limit, 20)));
      return;
    }
    print(knowledgeBase.get(root, id) ?? { error: "not found", id });
    return;
  }

  if (command === "process") {
    const parsed = valuesOf(rest, {
      "knowledge-base": { type: "string" },
      force: { type: "boolean" },
      "retranscribe": { type: "boolean" },
      "asr-only": { type: "boolean" },
      json: { type: "boolean" },
      language: { type: "string" },
    });
    const audio = parsed.positionals[0];
    if (!audio) throw new Error("process needs a WAV path");
    const audioPath = resolve(audio);
    const root = resolve(
      text(parsed.values["knowledge-base"], config.knowledgeBaseDir),
    );
    const force = flag(parsed.values.force);
    ensureDirs();

    if (flag(parsed.values["asr-only"])) {
      const language = text(parsed.values.language, config.asrLanguage);
      const remote = await modelServerHealthy();
      if (remote && parsed.values.language) {
        log.warn(
          "the running worker uses REPARTEE_ASR_LANGUAGE; --language is ignored",
        );
      }
      const client: Transcriber = remote
        ? new RemoteTranscriber()
        : new AsrTranscriber({ language });
      try {
        const stored = await transcribeRecording(audioPath, client, { force });
        console.log(
          flag(parsed.values.json)
            ? JSON.stringify(stored, null, 2)
            : stored.transcript.text,
        );
      } finally {
        if (!remote) await (client as AsrTranscriber).close();
      }
      return;
    }

    // The id is the filename, so the same recording always maps to the same
    // entry. Skip before touching a model: re-reading a stored conversation
    // must not cost a transcription or a summary.
    const sessionId = basename(audioPath).replace(/\.[^.]+$/, "");
    if (!force && knowledgeBase.exists(root, sessionId)) {
      const stored = knowledgeBase.get(root, sessionId);
      log.info(`${sessionId} is already in the knowledge base; skipping`);
      print({ skipped: "already stored", id: sessionId, ...stored });
      return;
    }

    // --force redoes this stage only; --retranscribe also redoes speech-to-text.
    // Without the distinction, changing a summary prompt would cost a full
    // transcription.
    if (!(await modelServerHealthy())) {
      throw new Error("the worker owns the models; start `bun run dev` first");
    }
    const asr = new RemoteTranscriber();
    const inference = new InferenceClient();
    const stored = await transcribeRecording(audioPath, asr, {
      force: force && flag(parsed.values.retranscribe),
    });
    // Summary, keys, and index card are staged in memory; the Markdown note
    // is written once so an interruption cannot leave a half-indexed entry.
    const row = await indexTranscript(stored, inference, root, {
      force,
      metadata: createMetadataExtractor(root, inference),
    });
    for (const marker of [errorPath(audioPath), skipPath(audioPath)]) {
      try {
        unlinkSync(marker);
      } catch {
        // No marker to clear.
      }
    }
    print(row);
    return;
  }

  throw new Error(`unknown command: ${command}`);
}

main().catch((error) => {
  log.error("command failed", error);
  process.exitCode = 1;
});
