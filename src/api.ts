import { existsSync } from "node:fs";
import { join, resolve } from "node:path";

import { config } from "./config.ts";
import { InferenceUnavailableError } from "./inference.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import { logger } from "./log.ts";
import { neuralMap } from "./neural.ts";
import { askTree, type Navigator, type QueryProgress } from "./tree.ts";
import type { AskResult, NeuralData } from "./types.ts";

const log = logger("api");
const ROOT = resolve(import.meta.dir, "..");

/** No model, no answer: the request fails instead of degrading. */
class ModelUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ModelUnavailableError";
  }
}

function stringField(payload: Record<string, unknown>, key: string): string {
  const value = payload[key];
  return typeof value === "string" ? value : "";
}

/**
 * Serves the knowledge graph and, when a navigator is present, answers
 * questions. The graph needs no model at all — it is key overlap — so `web`
 * starts without one and reports `answer: false` until an LLM is reachable.
 */
export class SearchService {
  readonly knowledgeBaseDir: string;
  readonly navigator: Navigator | null;

  constructor(options: {
    knowledgeBaseDir: string;
    navigator?: Navigator | null;
  }) {
    this.knowledgeBaseDir = options.knowledgeBaseDir;
    this.navigator = options.navigator ?? null;
  }

  /** Nothing to build: the archive is the index. */
  async initialize(): Promise<void> {}

  health(): Record<string, unknown> {
    return {
      ok: true,
      retrieval: "tree",
      conversations: knowledgeBase.count(this.knowledgeBaseDir),
      answer: this.navigator !== null,
    };
  }

  /** Live worker model state for the ask panel's progress message. */
  async modelStatus(): Promise<Record<string, unknown>> {
    try {
      const response = await fetch(
        `http://${config.modelHost}:${config.modelPort}/models/status`,
        { signal: AbortSignal.timeout(1_000) },
      );
      if (response.ok) return (await response.json()) as Record<string, unknown>;
    } catch {
      // The worker may be down; the UI treats this as unavailable.
    }
    return { ok: false, state: "unavailable" };
  }

  async answer(
    payload: Record<string, unknown>,
    onProgress?: (event: QueryProgress) => void,
  ): Promise<AskResult> {
    const query = stringField(payload, "query").trim();
    if (!query) {
      return {
        answer: "Ask a question about your conversations.",
        sessions: [],
        routes: [],
        considered: [],
        rejected: [],
        backtracks: 0,
        exhausted: true,
      };
    }
    if (!this.navigator) {
      throw new ModelUnavailableError(
        "this server was started without a language model; run `bun run dev` to ask questions",
      );
    }
    const result = await askTree(query, {
      root: this.knowledgeBaseDir,
      navigator: this.navigator,
      onProgress,
    });
    return {
      answer: result.answer,
      sessions: result.hits.map((hit) => hit.id),
      routes: result.hits.map((hit) => ({
        id: hit.id,
        path: hit.route.path,
        reasons: hit.route.reasons,
      })),
      considered: result.considered,
      rejected: result.rejected,
      backtracks: result.backtracks,
      exhausted: result.exhausted,
    };
  }

  neural(): NeuralData {
    return neuralMap(this.knowledgeBaseDir);
  }
}

function json(body: unknown, status = 200): Response {
  return Response.json(body, {
    status,
    headers: { "cache-control": "no-store" },
  });
}

function parseBody(request: Request): Promise<Record<string, unknown>> {
  return request
    .json()
    .then((value) => {
      if (
        typeof value !== "object" ||
        value === null ||
        Array.isArray(value)
      ) {
        return {};
      }
      return Object.fromEntries(Object.entries(value));
    })
    .catch(() => ({}));
}

let cachedBundle: { at: number; code: string } | null = null;

async function appBundle(): Promise<string> {
  if (config.production) {
    const dist = join(ROOT, "web", "dist", "app.js");
    if (existsSync(dist)) return Bun.file(dist).text();
  }
  const entry = join(ROOT, "web", "src", "main.ts");
  const mtime = Bun.file(entry).lastModified;
  if (cachedBundle && cachedBundle.at >= mtime) return cachedBundle.code;
  const result = await Bun.build({
    entrypoints: [entry],
    target: "browser",
    format: "esm",
    minify: false,
    sourcemap: "inline",
  });
  if (!result.success) {
    const message = result.logs.map((line) => String(line)).join("\n");
    return `document.body.innerHTML = ${JSON.stringify(
      `<pre style="padding:24px;color:#ff6b8b">Build failed\n\n${message}</pre>`,
    )};`;
  }
  const output = result.outputs[0];
  if (!output) return "console.error('no web bundle output');";
  const code = await output.text();
  cachedBundle = { at: mtime, code };
  return code;
}

function staticFile(path: string, type: string): Response | null {
  if (!existsSync(path)) return null;
  return new Response(Bun.file(path), {
    headers: { "content-type": type },
  });
}

export interface WebServer {
  readonly hostname: string;
  readonly port: number;
  stop(closeActiveConnections?: boolean): void;
}

export function startServer(service: SearchService): WebServer {
  const server = Bun.serve({
    port: config.webPort,
    hostname: config.webHost,
    development: !config.production,
    async fetch(request) {
      const url = new URL(request.url);
      try {
        if (request.method === "OPTIONS") {
          return new Response(null, {
            status: 204,
            headers: {
              "access-control-allow-origin": "*",
              "access-control-allow-headers": "content-type",
              "access-control-allow-methods": "GET, POST, OPTIONS",
            },
          });
        }
        if (url.pathname === "/health" || url.pathname === "/api/health") {
          return json(service.health());
        }
        if (url.pathname === "/api/neural" && request.method === "GET") {
          return json(service.neural());
        }
        if (
          url.pathname.startsWith("/api/conversation/") &&
          request.method === "GET"
        ) {
          const sessionId = decodeURIComponent(url.pathname.split("/").pop() ?? "");
          const row = knowledgeBase.get(service.knowledgeBaseDir, sessionId);
          return row
            ? json(row)
            : json({ error: "not found", id: sessionId }, 404);
        }
        if (url.pathname === "/api/ask" && request.method === "POST") {
          return json(await service.answer(await parseBody(request)));
        }
        if (url.pathname === "/api/ask/stream" && request.method === "POST") {
          const payload = await parseBody(request);
          const encoder = new TextEncoder();
          const stream = new ReadableStream<Uint8Array>({
            async start(controller) {
              const send = (value: unknown): void => {
                controller.enqueue(encoder.encode(`${JSON.stringify(value)}\n`));
              };
              try {
                const result = await service.answer(payload, (event) => {
                  send({ type: "progress", event });
                });
                send({ type: "result", result });
              } catch (error) {
                log.error("ask stream failed", error);
                send({
                  type: "error",
                  detail: error instanceof Error ? error.message : String(error),
                });
              } finally {
                controller.close();
              }
            },
          });
          return new Response(stream, {
            headers: {
              "content-type": "application/x-ndjson; charset=utf-8",
              "cache-control": "no-store",
            },
          });
        }
        if (url.pathname === "/api/model-status" && request.method === "GET") {
          return json(await service.modelStatus());
        }
        if (url.pathname === "/" || url.pathname === "/index.html") {
          return (
            staticFile(
              join(ROOT, "web", "index.html"),
              "text/html; charset=utf-8",
            ) ?? new Response("not found", { status: 404 })
          );
        }
        if (url.pathname === "/style.css") {
          return (
            staticFile(join(ROOT, "web", "style.css"), "text/css; charset=utf-8") ??
            new Response("not found", { status: 404 })
          );
        }
        if (url.pathname === "/brain.png") {
          return (
            staticFile(join(ROOT, "web", "brain-cc0.png"), "image/png") ??
            new Response("not found", { status: 404 })
          );
        }
        if (url.pathname === "/app.js") {
          return new Response(await appBundle(), {
            headers: {
              "content-type": "text/javascript; charset=utf-8",
              "cache-control": "no-store",
            },
          });
        }
        return new Response("not found", { status: 404 });
      } catch (error) {
        log.error(`${request.method} ${url.pathname} failed`, error);
        // A missing or failing model is a service condition the caller can act
        // on, not an internal bug: say so instead of hiding it behind a 500.
        if (
          error instanceof ModelUnavailableError ||
          error instanceof InferenceUnavailableError
        ) {
          return json(
            { error: "model unavailable", detail: error.message },
            503,
          );
        }
        return json({ error: "internal error" }, 500);
      }
    },
  });
  log.info(`web on http://${server.hostname}:${server.port}`);
  return {
    hostname: server.hostname ?? config.webHost,
    port: server.port ?? config.webPort,
    stop: (closeActiveConnections?: boolean) =>
      server.stop(closeActiveConnections),
  };
}
