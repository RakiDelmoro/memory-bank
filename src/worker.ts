import { existsSync, readFileSync, readdirSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { basename, join, relative, resolve } from "node:path";

import { config } from "./config.ts";
import {
  AsrPreemptedError,
  AsrUnavailableError,
  NonEnglishError,
} from "./asr.ts";
import {
  BackgroundPreemptedError,
  InferenceUnavailableError,
} from "./inference.ts";
import { ModelsBusyError } from "./model-manager.ts";
import type { MetadataExtractor, NoteMetadata } from "./metadata.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import * as transcripts from "./transcripts.ts";
import { logger } from "./log.ts";
import type { Entry, EntryRow, Transcript } from "./types.ts";
import type { StoredTranscript } from "./transcripts.ts";

const log = logger("worker");

const SAFE_STEM_RE = /[^A-Za-z0-9_-]/g;
const MIN_TRANSCRIPT_WORDS = 3;
const DONE_SUFFIX = ".done";
const ERROR_SUFFIX = ".error";
/** Deliberately not admitted to the archive; not a retryable failure. */
const SKIP_SUFFIX = ".skip";

const FILENAME_RE_FIXED =
  /^(\d{8})-(\d{6})-([A-Za-z0-9]{1,32})\.(wav|flac|ogg|opus|mp3|m4a)$/;

/** Stage 1: audio to text. */
export interface Transcriber {
  transcribe(path: string): Promise<Transcript>;
}

/** Stage 2: text to summary. */
export interface Summarizer {
  summarize(text: string): Promise<string>;
}

export function parseFilename(name: string): {
  device: string;
  startedAt: string | null;
} {
  const match = FILENAME_RE_FIXED.exec(name);
  if (!match) {
    const stem = name.replace(/\.[^.]+$/, "");
    return {
      device: stem.replace(SAFE_STEM_RE, "").slice(0, 32) || "unknown",
      startedAt: null,
    };
  }
  const [, date, clock, device] = match;
  return {
    device: device!,
    startedAt:
      `${date!.slice(0, 4)}-${date!.slice(4, 6)}-${date!.slice(6, 8)}` +
      `T${clock!.slice(0, 2)}:${clock!.slice(2, 4)}:${clock!.slice(4, 6)}`,
  };
}

export function donePath(path: string): string {
  return `${path}${DONE_SUFFIX}`;
}

export function errorPath(path: string): string {
  return `${path}${ERROR_SUFFIX}`;
}

export function skipPath(path: string): string {
  return `${path}${SKIP_SUFFIX}`;
}

/**
 * Remove a recording and every worker marker that belongs to it. A non-English
 * recording is not useful to this archive, so it is deleted rather than kept
 * with a terminal `.skip` marker.
 */
function discardRecording(path: string): void {
  for (const artifact of [path, donePath(path), skipPath(path)]) {
    try {
      unlinkSync(artifact);
    } catch {
      // Already absent.
    }
  }
}

const NON_ENGLISH_SKIP = "no speech in the required language";

function localIso(date: Date): string {
  const pad = (value: number) => String(value).padStart(2, "0");
  return (
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}` +
    `T${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
  );
}

function startedAt(path: string, parsed: string | null): string {
  if (parsed) return parsed;
  return localIso(new Date(statSync(path).mtime));
}

function endedAt(started: string, durationS: number | null): string | null {
  if (durationS === null) return null;
  const date = new Date(started);
  if (Number.isNaN(date.getTime())) return null;
  date.setSeconds(date.getSeconds() + durationS);
  return localIso(date);
}

function audioRef(path: string): string {
  const absolute = resolve(path);
  const rel = relative(config.home, absolute);
  return rel.startsWith("..") ? absolute : rel;
}

/**
 * Stage 1: audio to text, persisted under `data/transcripts/`.
 *
 * Skips when a transcript already exists unless `force` is set, so the
 * expensive stage never runs twice for the same recording.
 */
export async function transcribeRecording(
  path: string,
  transcriber: Transcriber,
  options: { force?: boolean } = {},
): Promise<StoredTranscript> {
  const force = options.force ?? false;
  const sessionId = basename(path).replace(/\.[^.]+$/, "");
  const { device, startedAt: parsedStart } = parseFilename(basename(path));
  const start = startedAt(path, parsedStart);

  const existing = transcripts.find(sessionId);
  if (existing && !force) {
    log.info(`${sessionId} already transcribed; skipping`);
    return transcripts.read(existing);
  }

  const transcript = await transcriber.transcribe(path);
  if (!transcript.text.trim()) {
    throw new Error(`empty transcript for ${basename(path)}`);
  }
  const stored: StoredTranscript = {
    schema: 1,
    id: sessionId,
    audio: audioRef(path),
    audioBytes: statSync(path).size,
    device,
    startedAt: start,
    transcript,
  };
  const written = transcripts.write(stored);
  const wordCount = transcript.text.split(/\s+/).filter(Boolean).length;
  log.info(
    `${basename(path)}: ${transcript.durationS.toFixed(1)} s audio, ` +
      `${transcript.text.length} chars, ${wordCount} words, wrote ${written}`,
  );
  return stored;
}

export type EnrichEntry = (
  entry: Entry,
  stored: StoredTranscript,
) => Promise<Entry>;

export interface IndexOptions {
  force?: boolean;
  summaryEnabled?: boolean;
  /** Legacy hook used by tests/tools that enrich after summary. */
  enrich?: EnrichEntry;
  /** Grounded extraction pipeline for the production worker. */
  metadata?: MetadataExtractor;
}

function entryFromMetadata(
  stored: StoredTranscript,
  metadata: NoteMetadata,
): Entry {
  const text = stored.transcript.text.trim();
  const wordCount = text.split(/\s+/).filter(Boolean).length;
  const summary = metadata.summary.trim();
  const start = stored.startedAt;
  return {
    id: stored.id,
    device: stored.device,
    startedAt: start,
    endedAt: start ? endedAt(start, stored.transcript.durationS) : null,
    durationS: stored.transcript.durationS,
    language: stored.transcript.language,
    model: stored.transcript.model,
    audio: stored.audio,
    audioBytes: stored.audioBytes,
    status:
      wordCount < MIN_TRANSCRIPT_WORDS
        ? "short"
        : stored.transcript.gaps?.length
          ? "partial"
          : summary
            ? "summarized"
            : "transcribed",
    createdAt: new Date().toISOString().slice(0, 19),
    summary,
    transcript: text,
    title: metadata.title,
    gist: metadata.gist,
    topics: metadata.topics,
    entities: metadata.entities,
    decisions: metadata.decisions,
    questions: metadata.questions,
    keys: metadata.keys,
    themes: metadata.themes ?? (metadata.title ? [metadata.title] : []),
    sections: metadata.sections ?? [],
  };
}

/**
 * Build the entry in memory. No file is written, so a preemption or model
 * failure cannot strand a half-indexed Markdown note.
 */
async function draftEntry(
  stored: StoredTranscript,
  summarizer: Summarizer,
  options: { summaryEnabled?: boolean } = {},
): Promise<Entry> {
  const summaryEnabled = options.summaryEnabled ?? config.summaryEnabled;
  const sessionId = stored.id;
  const text = stored.transcript.text.trim();
  if (!text) throw new Error(`empty transcript for ${sessionId}`);

  const wordCount = text.split(/\s+/).filter(Boolean).length;
  let summary = "";
  // A stored conversation is either complete or quarantined. Dropping the
  // summary would leave a half-processed entry that looks finished. A
  // transcript with spans the model could not decode is still stored, marked
  // `partial` below.
  if (summaryEnabled && wordCount >= MIN_TRANSCRIPT_WORDS) {
    summary = (await summarizer.summarize(text)).trim();
  }

  const start = stored.startedAt;
  return {
    id: sessionId,
    device: stored.device,
    startedAt: start,
    endedAt: start ? endedAt(start, stored.transcript.durationS) : null,
    durationS: stored.transcript.durationS,
    language: stored.transcript.language,
    model: stored.transcript.model,
    audio: stored.audio,
    audioBytes: stored.audioBytes,
    status:
      wordCount < MIN_TRANSCRIPT_WORDS
        ? "short"
        : stored.transcript.gaps?.length
          ? "partial"
          : summary
            ? "summarized"
            : "transcribed",
    createdAt: new Date().toISOString().slice(0, 19),
    summary,
    transcript: text,
    title: null,
    gist: "",
    topics: [],
    entities: [],
    decisions: [],
    questions: [],
    keys: [],
  };
}

/**
 * Stage 2: stage summary + keys + index card, then write the Markdown once.
 * A preemption or ordinary failure leaves no partial entry behind.
 */
export async function indexTranscript(
  stored: StoredTranscript,
  summarizer: Summarizer,
  root: string,
  options: IndexOptions = {},
): Promise<EntryRow> {
  const force = options.force ?? false;
  const sessionId = stored.id;
  const existing = knowledgeBase.find(root, sessionId);
  if (existing && !force) {
    log.info(`${sessionId} already stored; skipping`);
    const row = knowledgeBase.get(root, sessionId);
    if (!row) throw new Error(`could not read stored entry ${sessionId}`);
    return row;
  }

  const draft = options.metadata
    ? entryFromMetadata(
        stored,
        await options.metadata.extract(stored.transcript.text.trim(), {
          summaryEnabled: options.summaryEnabled,
        }),
      )
    : await draftEntry(stored, summarizer, options);
  const entry = !options.metadata && options.enrich
    ? await options.enrich(draft, stored)
    : draft;
  const written = knowledgeBase.write(root, entry, force);
  log.info(`${sessionId}: ${entry.status}, wrote ${written}`);
  const row = knowledgeBase.get(root, sessionId);
  if (!row) throw new Error(`could not read stored entry ${sessionId}`);
  return row;
}

/** Compatibility wrapper for callers that only need the summary stage. */
export async function buildEntry(
  stored: StoredTranscript,
  summarizer: Summarizer,
  root: string,
  options: IndexOptions = {},
): Promise<EntryRow> {
  return indexTranscript(stored, summarizer, root, options);
}

function recordingFiles(root: string): string[] {
  if (!existsSync(root)) return [];
  const files: string[] = [];
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    if (entry.isFile() && entry.name.endsWith(".wav")) {
      files.push(join(root, entry.name));
      continue;
    }
    if (!entry.isDirectory() || !/^\d{4}-\d{2}-\d{2}$/.test(entry.name)) {
      continue;
    }
    const day = join(root, entry.name);
    for (const child of readdirSync(day, { withFileTypes: true })) {
      if (child.isFile() && child.name.endsWith(".wav")) {
        files.push(join(day, child.name));
      }
    }
  }
  return files.sort();
}

export async function transcribePending(
  root: string,
  recordings: string,
  transcriber: Transcriber,
  options: { requireDone?: boolean } = {},
): Promise<number> {
  const requireDone = options.requireDone ?? true;
  let processed = 0;
  for (const path of recordingFiles(recordings)) {
    const id = basename(path, ".wav");
    if (existsSync(errorPath(path))) continue;
    if (existsSync(skipPath(path))) {
      let reason = "";
      try {
        reason = readFileSync(skipPath(path), "utf8");
      } catch {
        // Treat an unreadable marker as terminal; the recording is still skipped.
      }
      if (reason.includes(NON_ENGLISH_SKIP)) {
        discardRecording(path);
        log.info(`removed non-English recording ${basename(path)}`);
      }
      continue;
    }
    if (requireDone && !existsSync(donePath(path))) continue;
    if (knowledgeBase.exists(root, id)) continue;
    if (transcripts.find(id)) continue;
    try {
      await transcribeRecording(path, transcriber);
      processed += 1;
    } catch (error) {
      if (error instanceof NonEnglishError) {
        discardRecording(path);
        log.info(`discarding ${basename(path)}: ${error.message}`);
        continue;
      }
      if (error instanceof AsrPreemptedError) {
        log.info(`preempted ${basename(path)} for a query; leaving queued`);
        return processed;
      }
      if (error instanceof ModelsBusyError) {
        log.debug(
          `leaving ${basename(path)} queued for higher-priority work: ${error.message}`,
        );
        return processed;
      }
      if (error instanceof AsrUnavailableError) {
        log.warn(
          `speech model unavailable; leaving ${basename(path)} queued: ${error.message}`,
        );
        return processed;
      }
      log.error(`failed to transcribe ${basename(path)}`, error);
      writeFileSync(
        errorPath(path),
        error instanceof Error ? (error.stack ?? error.message) : String(error),
        "utf8",
      );
    }
  }
  return processed;
}

/**
 * Stage 2: turn stored transcripts into knowledge-base entries. This is the
 * only phase that needs the language model, so the worker can batch it after
 * the ASR backlog instead of swapping models for every recording.
 */
export async function storePending(
  root: string,
  recordings: string,
  summarizer: Summarizer,
  options: { enrich?: EnrichEntry; metadata?: MetadataExtractor } = {},
): Promise<number> {
  let processed = 0;
  for (const path of recordingFiles(recordings)) {
    const id = basename(path, ".wav");
    if (existsSync(errorPath(path))) continue;
    if (existsSync(skipPath(path))) continue;
    if (knowledgeBase.exists(root, id)) continue;
    const transcriptPath = transcripts.find(id);
    if (!transcriptPath) continue;
    try {
      const stored = transcripts.read(transcriptPath);
      await indexTranscript(stored, summarizer, root, {
        enrich: options.enrich,
        metadata: options.metadata,
      });
      try {
        unlinkSync(errorPath(path));
      } catch {
        // No stale error marker.
      }
      try {
        unlinkSync(skipPath(path));
      } catch {
        // No stale skip marker.
      }
      processed += 1;
    } catch (error) {
      if (
        error instanceof BackgroundPreemptedError ||
        error instanceof ModelsBusyError
      ) {
        log.debug(
          `pausing background indexing for ${basename(path)}: ${error.message}`,
        );
        return processed;
      }
      if (error instanceof InferenceUnavailableError) {
        log.warn(
          `language model unavailable; leaving ${basename(path)} queued: ${error.message}`,
        );
        return processed;
      }
      log.error(`failed to store ${basename(path)}`, error);
      writeFileSync(
        errorPath(path),
        error instanceof Error ? (error.stack ?? error.message) : String(error),
        "utf8",
      );
    }
  }
  return processed;
}

export async function runWorker(options: {
  root: string;
  recordings: string;
  pollSeconds: number;
  transcriber: Transcriber;
  summarizer: Summarizer;
  once?: boolean;
  enrich?: EnrichEntry;
  metadata?: MetadataExtractor;
  /** Warm the language model when there is no pending work. */
  warm?: () => Promise<void>;
}): Promise<void> {
  log.info(`watching ${options.recordings}, writing ${options.root}`);
  for (;;) {
    // Background indexing outranks new ASR: index what is already transcribed
    // before swapping the resident LLM out for another recording.
    const stored = await storePending(
      options.root,
      options.recordings,
      options.summarizer,
      { enrich: options.enrich, metadata: options.metadata },
    );
    const transcribed =
      stored > 0
        ? 0
        : await transcribePending(
            options.root,
            options.recordings,
            options.transcriber,
          );
    if (options.once) return;
    if (!transcribed && !stored) await options.warm?.();
    await Bun.sleep(Math.max(0.1, options.pollSeconds) * 1000);
  }
}
