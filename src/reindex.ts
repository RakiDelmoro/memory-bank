/**
 * Re-extract grounded metadata for existing Markdown notes from their stored
 * transcripts. No ASR and no re-recording: this is the migration path for the
 * metadata pipeline. Each note is written atomically; optional timestamped
 * backup is made first.
 */

import { cpSync, existsSync, mkdirSync } from "node:fs";
import { dirname, join } from "node:path";

import { config } from "./config.ts";
import { isPreemption } from "./inference.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import { logger } from "./log.ts";
import type { ExtractProgress, MetadataExtractor } from "./metadata.ts";
import type { Entry } from "./types.ts";

const log = logger("reindex");

export interface ReindexProgress {
  id: string;
  index: number;
  total: number;
  stage?: ExtractProgress["stage"];
  chunk?: number;
  chunks?: number;
}

export interface ReindexOptions {
  root: string;
  extractor: MetadataExtractor;
  start?: number;
  limit?: number;
  dryRun?: boolean;
  backup?: boolean;
  backupDir?: string;
  summaryEnabled?: boolean;
  onProgress?: (progress: ReindexProgress) => void;
}

export interface ReindexResult {
  total: number;
  processed: number;
  updated: number;
  unchanged: number;
  failed: string[];
  paused: boolean;
  backup: string | null;
}

function sameMetadata(left: Entry, right: Entry): boolean {
  return (
    left.summary === right.summary &&
    left.title === right.title &&
    left.gist === right.gist &&
    JSON.stringify(left.topics) === JSON.stringify(right.topics) &&
    JSON.stringify(left.entities) === JSON.stringify(right.entities) &&
    JSON.stringify(left.decisions) === JSON.stringify(right.decisions) &&
    JSON.stringify(left.questions) === JSON.stringify(right.questions) &&
    JSON.stringify(left.keys) === JSON.stringify(right.keys) &&
    JSON.stringify(left.themes ?? []) === JSON.stringify(right.themes ?? []) &&
    JSON.stringify(left.sections ?? []) === JSON.stringify(right.sections ?? []) &&
    left.status === right.status
  );
}

function timestamp(): string {
  return new Date()
    .toISOString()
    .replace(/[-:]/g, "")
    .replace(/\..+$/, "")
    .replace("T", "-");
}

function retryable(error: unknown): boolean {
  return (
    isPreemption(error) ||
    (error instanceof Error &&
      (error.name === "ModelsBusyError" ||
        error.name === "InferenceUnavailableError"))
  );
}

export async function reindexNotes(
  options: ReindexOptions,
): Promise<ReindexResult> {
  const entries = knowledgeBase.walk(options.root);
  const startIndex = Math.max(0, (options.start ?? 1) - 1);
  const remaining = entries.slice(startIndex);
  const selected =
    options.limit && options.limit > 0
      ? remaining.slice(0, options.limit)
      : remaining;
  const result: ReindexResult = {
    total: selected.length,
    processed: 0,
    updated: 0,
    unchanged: 0,
    failed: [],
    paused: false,
    backup: null,
  };
  if (!selected.length) return result;

  if (options.backup !== false && !options.dryRun) {
    const destination =
      options.backupDir ??
      join(config.dataDir, `backup-reindex-${timestamp()}`);
    if (existsSync(options.root)) {
      mkdirSync(dirname(destination), { recursive: true });
      cpSync(options.root, destination, { recursive: true });
      result.backup = destination;
      log.info(`backup written to ${destination}`);
    }
  }

  for (const [index, { entry }] of selected.entries()) {
    const progressBase = {
      id: entry.id,
      index: index + 1,
      total: selected.length,
    };
    options.onProgress?.(progressBase);
    try {
      const metadata = await options.extractor.extract(entry.transcript, {
        summaryEnabled: options.summaryEnabled,
        onProgress: (progress) =>
          options.onProgress?.({
            ...progressBase,
            stage: progress.stage,
            chunk: progress.index,
            chunks: progress.total,
          }),
      });
      const updated: Entry = {
        ...entry,
        summary: metadata.summary,
        title: metadata.title,
        gist: metadata.gist,
        topics: metadata.topics,
        entities: metadata.entities,
        decisions: metadata.decisions,
        questions: metadata.questions,
        keys: metadata.keys,
        themes: metadata.themes ?? (metadata.title ? [metadata.title] : []),
        sections: metadata.sections ?? [],
        status:
          entry.status === "partial" || entry.status === "short"
            ? entry.status
            : metadata.summary
              ? "summarized"
              : "transcribed",
      };
      result.processed += 1;
      if (sameMetadata(entry, updated) && !options.dryRun) {
        result.unchanged += 1;
        continue;
      }
      if (!options.dryRun) {
        knowledgeBase.write(options.root, updated, true);
      }
      result.updated += 1;
      log.info(
        `${entry.id}: ${updated.title ?? "(untitled)"} · ${updated.keys.length} keys`,
      );
    } catch (error) {
      if (retryable(error)) {
        result.paused = true;
        log.warn(
          `paused at ${entry.id}: ${error instanceof Error ? error.message : String(error)}`,
        );
        break;
      }
      result.failed.push(entry.id);
      log.error(`failed to reindex ${entry.id}`, error);
    }
  }
  return result;
}
