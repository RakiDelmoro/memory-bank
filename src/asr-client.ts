/**
 * Client for the worker-owned model server. The worker is the only process
 * that loads a model, so one-shot CLI commands talk to it instead of starting
 * a second copy on the GPU.
 */

import { AsrUnavailableError, NonEnglishError } from "./asr.ts";
import { config } from "./config.ts";
import type { Transcript } from "./types.ts";

function base(): string {
  return `http://${config.modelHost}:${config.modelPort}`;
}

export async function modelServerHealthy(): Promise<boolean> {
  try {
    const response = await fetch(`${base()}/health`, {
      signal: AbortSignal.timeout(1_000),
    });
    return response.ok;
  } catch {
    return false;
  }
}

export class RemoteTranscriber {
  async transcribe(path: string): Promise<Transcript> {
    let response: Response;
    try {
      response = await fetch(`${base()}/asr/transcribe`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ path }),
        signal: AbortSignal.timeout(config.asrTimeoutMs),
      });
    } catch (error) {
      throw new AsrUnavailableError(
        `${base()}/asr/transcribe: ${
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
    if (response.status === 503) {
      throw new AsrUnavailableError(
        (await response.text().catch(() => "")) || "model unavailable",
      );
    }
    if (!response.ok) {
      throw new Error(
        `${base()}/asr/transcribe: HTTP ${response.status} ` +
          (await response.text().catch(() => "")),
      );
    }
    return (await response.json()) as Transcript;
  }
}
