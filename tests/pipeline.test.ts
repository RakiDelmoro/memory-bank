import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";

import * as knowledgeBase from "../src/knowledge-base.ts";
import {
  buildEntry,
  donePath,
  errorPath,
  parseFilename,
  skipPath,
  storePending,
  transcribePending,
  transcribeRecording,
  type Transcriber,
} from "../src/worker.ts";
import { AsrPreemptedError, NonEnglishError } from "../src/asr.ts";
import { BackgroundPreemptedError } from "../src/inference.ts";
import { ModelsBusyError } from "../src/model-manager.ts";
import type { AudioChunk, Transcript } from "../src/types.ts";

const roots: string[] = [];

function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-pipeline-"));
  roots.push(root);
  // The transcript store is process-global, so each test needs its own or a
  // transcript written by one test makes the next one skip transcription.
  process.env.REPARTEE_TRANSCRIPTS = join(root, "transcripts");
  return root;
}

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
  delete process.env.REPARTEE_TRANSCRIPTS;
});

class FakeTranscriber implements Transcriber {
  calls = 0;
  summaryCalls = 0;

  constructor(
    readonly text = "We discussed the visa paperwork.",
    readonly summary = "Visa paperwork.",
    readonly gaps: AudioChunk[] = [],
  ) {}

  async transcribe(): Promise<Transcript> {
    this.calls += 1;
    return {
      text: this.text,
      language: "en",
      durationS: 12.5,
      chunks: [{ startS: 0, endS: 12.5 }],
      words: this.text
        .split(/\s+/)
        .filter(Boolean)
        .map((word, index) => ({
          startS: index * 0.5,
          endS: index * 0.5 + 0.4,
          text: word,
        })),
      gaps: this.gaps,
      model: "fake",
      elapsedS: 0.1,
    };
  }

  async summarize(): Promise<string> {
    this.summaryCalls += 1;
    return this.summary;
  }
}

class FailingSummary extends FakeTranscriber {
  async summarize(): Promise<string> {
    this.summaryCalls += 1;
    throw new Error("summary model unavailable");
  }
}

class NonEnglish implements Transcriber {
  calls = 0;

  async transcribe(): Promise<Transcript> {
    this.calls += 1;
    throw new NonEnglishError("recording.wav", ["es"]);
  }
}

class Busy implements Transcriber {
  calls = 0;

  async transcribe(): Promise<Transcript> {
    this.calls += 1;
    throw new ModelsBusyError("a query is using the language model");
  }
}

class PreemptedAsr implements Transcriber {
  calls = 0;

  async transcribe(): Promise<Transcript> {
    this.calls += 1;
    throw new AsrPreemptedError();
  }
}

function recording(root: string, name = "20261128-120000-rep01.wav"): string {
  const path = join(root, name);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, "not real pcm; the fake transcriber never decodes it");
  return path;
}

async function runPhases(
  kb: string,
  recordings: string,
  transcriber: FakeTranscriber,
): Promise<void> {
  expect(await transcribePending(kb, recordings, transcriber)).toBe(1);
  expect(await storePending(kb, recordings, transcriber)).toBe(1);
}

describe("pipeline", () => {
  test("parses receiver filenames and falls back for foreign names", () => {
    expect(parseFilename("20261128-120000-rep01.wav")).toEqual({
      device: "rep01",
      startedAt: "2026-11-28T12:00:00",
    });
    expect(parseFilename("conv_d4005da6db98-60s.wav")).toEqual({
      device: "conv_d4005da6db98-60s",
      startedAt: null,
    });
  });

  test("writes one Markdown entry from a done recording", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const fake = new FakeTranscriber();
    const kb = join(root, "knowledge-base");

    await runPhases(kb, recordings, fake);

    const entry = knowledgeBase.get(kb, "20261128-120000-rep01");
    expect(entry?.device).toBe("rep01");
    expect(entry?.started_at).toBe("2026-11-28T12:00:00");
    expect(entry?.transcript).toBe("We discussed the visa paperwork.");
    expect(entry?.summary).toBe("Visa paperwork.");
    expect(entry?.status).toBe("summarized");
    expect(entry?.audio).toBe(path);
  });

  test("stores an entry whose transcript has untranscribed spans as partial", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const fake = new FakeTranscriber(
      "We discussed the visa paperwork.",
      "Visa paperwork.",
      [{ startS: 10, endS: 12.5 }],
    );
    const kb = join(root, "knowledge-base");

    await runPhases(kb, recordings, fake);

    // The conversation is kept: only the span the model could not decode is
    // missing, and the entry says so instead of claiming to be complete.
    const entry = knowledgeBase.get(kb, "20261128-120000-rep01");
    expect(entry?.status).toBe("partial");
    expect(entry?.transcript).toBe("We discussed the visa paperwork.");
    expect(entry?.summary).toBe("Visa paperwork.");
  });

  test("requires a done marker and skips error markers", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    const fake = new FakeTranscriber();
    const kb = join(root, "kb");
    expect(await transcribePending(kb, recordings, fake)).toBe(0);
    expect(fake.calls).toBe(0);

    writeFileSync(donePath(path), "done\n");
    writeFileSync(errorPath(path), "boom\n");
    expect(await transcribePending(kb, recordings, fake)).toBe(0);
    expect(fake.calls).toBe(0);
  });

  test("is idempotent and force rewrites", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const fake = new FakeTranscriber();
    const kb = join(root, "kb");

    await runPhases(kb, recordings, fake);
    expect(await transcribePending(kb, recordings, fake)).toBe(0);
    expect(await storePending(kb, recordings, fake)).toBe(0);
    expect(fake.calls).toBe(1);

    const stored = await transcribeRecording(path, fake, { force: true });
    const row = await buildEntry(stored, fake, kb, { force: true });
    expect(row.summary).toBe("Visa paperwork.");
  });

  test("transcribes the backlog before storing any entry", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const fake = new FakeTranscriber();
    const kb = join(root, "kb");

    expect(await transcribePending(kb, recordings, fake)).toBe(1);
    expect(fake.calls).toBe(1);
    expect(fake.summaryCalls).toBe(0);
    expect(knowledgeBase.get(kb, "20261128-120000-rep01")).toBeNull();

    expect(await storePending(kb, recordings, fake)).toBe(1);
    expect(fake.summaryCalls).toBe(1);
    expect(
      knowledgeBase.get(kb, "20261128-120000-rep01")?.transcript,
    ).toBe("We discussed the visa paperwork.");
  });

  test("stores grounded metadata from the production extractor", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const fake = new FakeTranscriber();
    const kb = join(root, "kb");
    expect(await transcribePending(kb, recordings, fake)).toBe(1);

    let seen = "";
    const metadata = {
      extract: async (transcript: string) => {
        seen = transcript;
        return {
          summary: "- Grounded summary.",
          title: "Grounded title",
          gist: "Grounded gist.",
          topics: ["visa"],
          entities: ["paperwork"],
          decisions: ["Submit the visa forms."],
          questions: ["Is the paperwork complete?"],
          keys: ["visa paperwork"],
        };
      },
    };
    expect(await storePending(kb, recordings, fake, { metadata })).toBe(1);
    expect(seen).toContain("visa paperwork");
    const entry = knowledgeBase.get(kb, "20261128-120000-rep01");
    expect(entry?.summary).toBe("- Grounded summary.");
    expect(entry?.title).toBe("Grounded title");
    expect(entry?.keys).toEqual(["visa paperwork"]);
    expect(entry?.entities).toEqual(["paperwork"]);
  });

  test("leaves a preempted recording queued without an error marker", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const busy = new Busy();

    expect(await transcribePending(join(root, "kb"), recordings, busy)).toBe(0);
    expect(busy.calls).toBe(1);
    expect(() => readFileSync(errorPath(path))).toThrow();
    expect(() => readFileSync(skipPath(path))).toThrow();
    expect(knowledgeBase.get(join(root, "kb"), "20261128-120000-rep01")).toBeNull();
  });

  test("leaves a preempted ASR job queued and retryable", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const kb = join(root, "kb");
    const preempted = new PreemptedAsr();

    expect(await transcribePending(kb, recordings, preempted)).toBe(0);
    expect(() => readFileSync(errorPath(path))).toThrow();
    expect(() => readFileSync(path)).not.toThrow();

    const fake = new FakeTranscriber();
    expect(await transcribePending(kb, recordings, fake)).toBe(1);
    expect(fake.calls).toBe(1);
  });

  test("leaves preempted background indexing uncommitted and retryable", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const fake = new FakeTranscriber();
    const kb = join(root, "kb");

    expect(await transcribePending(kb, recordings, fake)).toBe(1);
    expect(
      await storePending(kb, recordings, fake, {
        enrich: async () => {
          throw new BackgroundPreemptedError();
        },
      }),
    ).toBe(0);
    expect(knowledgeBase.get(kb, "20261128-120000-rep01")).toBeNull();
    expect(() => readFileSync(errorPath(path))).toThrow();

    expect(await storePending(kb, recordings, fake)).toBe(1);
    expect(knowledgeBase.get(kb, "20261128-120000-rep01")?.summary).toBe(
      "Visa paperwork.",
    );
  });

  test("discards a non-English recording and its markers", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const nonEnglish = new NonEnglish();
    const kb = join(root, "kb");

    expect(await transcribePending(kb, recordings, nonEnglish)).toBe(0);
    expect(nonEnglish.calls).toBe(1);
    expect(() => readFileSync(path)).toThrow();
    expect(() => readFileSync(donePath(path))).toThrow();
    expect(() => readFileSync(skipPath(path))).toThrow();
    expect(() => readFileSync(errorPath(path))).toThrow();
    expect(knowledgeBase.get(kb, "20261128-120000-rep01")).toBeNull();

    // The recording is gone, so a later poll cannot pay for the same detection.
    const english = new FakeTranscriber();
    expect(await transcribePending(kb, recordings, english)).toBe(0);
    expect(english.calls).toBe(0);
  });

  test("quarantines the recording when summarization fails", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const failing = new FailingSummary();
    const kb = join(root, "kb");

    expect(await transcribePending(kb, recordings, failing)).toBe(1);
    expect(await storePending(kb, recordings, failing)).toBe(0);

    // A conversation is stored complete or not at all: half an entry that
    // looks finished is the state this pipeline must not produce.
    expect(knowledgeBase.get(kb, "20261128-120000-rep01")).toBeNull();
    expect(() => readFileSync(errorPath(path))).not.toThrow();
  });

  test("flags short transcripts and quarantines empty ones", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const short = new FakeTranscriber("Thank you.");
    const kb = join(root, "kb");

    await runPhases(kb, recordings, short);
    const entry = knowledgeBase.get(kb, "20261128-120000-rep01");
    expect(entry?.status).toBe("short");
    expect(entry?.summary).toBe("");
    expect(short.summaryCalls).toBe(0);

    const emptyRecordings = join(root, "empty-recordings");
    const other = recording(emptyRecordings, "20261128-120001-rep01.wav");
    writeFileSync(donePath(other), "done\n");
    const empty = new FakeTranscriber("   ");
    expect(
      await transcribePending(join(root, "kb2"), emptyRecordings, empty),
    ).toBe(0);
    expect(() => readFileSync(errorPath(other))).not.toThrow();
  });
});
