import { existsSync } from "node:fs";
import { resolve } from "node:path";

import { AsrPreemptedError, AsrUnavailableError, NonEnglishError } from "./asr.ts";
import { config } from "./config.ts";
import {
  BackgroundPreemptedError,
  InferenceUnavailableError,
} from "./inference.ts";
import { logger } from "./log.ts";
import { ModelsBusyError, type ModelManager } from "./model-manager.ts";
import type { Transcript } from "./types.ts";

const log = logger("models");

function json(body: unknown, status = 200): Response {
  return Response.json(body, {
    status,
    headers: { "cache-control": "no-store" },
  });
}

/**
 * Local control plane for the worker-owned models.
 *
 *   GET  /health                 worker and model availability
 *   GET  /v1/*                   OpenAI-compatible proxy; loads the LLM on demand
 *   POST /models/load            load the LLM now
 *   POST /models/unload          unload both models now
 *   POST /asr/transcribe         {"path": "..."} -> Transcript
 *
 * The proxy is the only path the web and CLI use for inference, so a query
 * preempts ASR through the same manager the worker's ASR phase uses.
 */
export function startModelServer(manager: ModelManager): { stop: () => void } {
  const server = Bun.serve({
    hostname: config.modelHost,
    port: config.modelPort,
    async fetch(request) {
      const url = new URL(request.url);
      try {
        if (url.pathname === "/health" || url.pathname === "/models/status") {
          return json(manager.status());
        }

        if (url.pathname === "/models/load" && request.method === "POST") {
          await manager.ensureLlm("manual");
          return json(manager.status());
        }

        if (url.pathname === "/models/unload" && request.method === "POST") {
          await manager.release(true);
          return json(manager.status());
        }

        if (url.pathname === "/asr/transcribe" && request.method === "POST") {
          const payload = (await request.json().catch(() => ({}))) as {
            path?: unknown;
          };
          if (typeof payload.path !== "string" || !payload.path.trim()) {
            return json({ error: "path is required" }, 400);
          }
          const path = resolve(payload.path);
          if (!existsSync(path)) {
            return json({ error: `recording not found: ${path}` }, 404);
          }
          const transcript: Transcript = await manager.transcribe(path);
          return json(transcript);
        }

        if (url.pathname.startsWith("/v1/")) {
          const body =
            request.method === "GET" || request.method === "HEAD"
              ? undefined
              : await request.arrayBuffer();
          const priority =
            request.headers.get("x-repartee-priority") === "background"
              ? "background"
              : "query";
          return await manager.withLlm(priority, async (signal) => {
            const headers = new Headers(request.headers);
            headers.delete("host");
            headers.delete("content-length");
            headers.delete("connection");
            headers.delete("x-repartee-priority");
            try {
              const upstream = await fetch(
                `http://127.0.0.1:${config.llamaPort}${url.pathname}${url.search}`,
                { method: request.method, headers, body, signal },
              );
              // Buffer so `withLlm` keeps the job counted until the body is
              // complete; the clients use non-streaming JSON.
              const payload = await upstream.arrayBuffer();
              const responseHeaders = new Headers(upstream.headers);
              responseHeaders.delete("content-encoding");
              responseHeaders.delete("content-length");
              responseHeaders.delete("transfer-encoding");
              return new Response(payload, {
                status: upstream.status,
                headers: responseHeaders,
              });
            } catch (error) {
              if (signal.aborted) {
                throw new BackgroundPreemptedError(
                  "a query took priority over background indexing",
                );
              }
              throw error;
            }
          });
        }

        return json({ error: "not found" }, 404);
      } catch (error) {
        if (error instanceof NonEnglishError) {
          return json(
            {
              error: "non-english",
              detail: error.message,
              detected: error.detected,
            },
            422,
          );
        }
        if (
          error instanceof ModelsBusyError ||
          error instanceof BackgroundPreemptedError ||
          error instanceof AsrPreemptedError
        ) {
          log.debug(`${request.method} ${url.pathname} paused: ${error.message}`);
          return json({ error: "preempted", detail: error.message }, 409);
        }
        if (
          error instanceof InferenceUnavailableError ||
          error instanceof AsrUnavailableError
        ) {
          log.warn(`${request.method} ${url.pathname}: ${error.message}`);
          return json(
            { error: "model unavailable", detail: error.message },
            503,
          );
        }
        log.error(`${request.method} ${url.pathname} failed`, error);
        return json({ error: "internal error" }, 500);
      }
    },
  });

  log.info(`model server on http://${server.hostname}:${server.port}`);
  return { stop: () => server.stop(true) };
}
