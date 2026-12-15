import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";

import { BackgroundPreemptedError } from "../src/inference.ts";
import * as knowledgeBase from "../src/knowledge-base.ts";
import type { MetadataExtractor, NoteMetadata } from "../src/metadata.ts";
import { reindexNotes } from "../src/reindex.ts";
import type { Entry } from "../src/types.ts";

const roots: string[] = [];

function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-reindex-"));
  roots.push(root);
  return root;
}

afterEach(() => {
  for (const root of roots.splice(0)) {
    rmSync(root, { recursive: true, force: true });
  }
});

function entry(overrides: Partial<Entry> = {}): Entry {
  return {
    id: "20261212-055739-rep01",
    device: "rep01",
    startedAt: "2026-12-12T05:57:39",
    endedAt: "2026-12-12T06:03:31",
    durationS: 352,
    language: "en",
    model: "fake",
    audio: "/tmp/rec.wav",
    audioBytes: 1234,
    status: "summarized",
    createdAt: "2026-12-12T06:04:00",
    summary: "- Old summary.",
    transcript: "We raised the septic tank above the water table.",
    title: "Old title",
    gist: "Old gist.",
    topics: ["old topic"],
    entities: ["old entity"],
    decisions: ["old decision"],
    questions: ["old question"],
    keys: ["old key"],
    ...overrides,
  };
}

function metadata(overrides: Partial<NoteMetadata> = {}): NoteMetadata {
  return {
    summary: "- New grounded summary.",
    title: "Septic tank above water table",
    gist: "Raised tank above water table.",
    topics: ["septic tank"],
    entities: ["water table"],
    decisions: ["Raise the tank."],
    questions: ["Is the slab thick enough?"],
    keys: ["septic tank", "water table"],
    ...overrides,
  };
}

describe("reindex", () => {
  test("rewrites metadata while preserving transcript and audio fields", async () => {
    const root = tempRoot();
    const kb = join(root, "knowledge-base");
    knowledgeBase.write(kb, entry());
    const backupDir = join(root, "backup");
    let seen = "";
    const extractor: MetadataExtractor = {
      extract: async (transcript) => {
        seen = transcript;
        return metadata();
      },
    };
    const result = await reindexNotes({
      root: kb,
      extractor,
      backup: true,
      backupDir,
    });
    expect(result).toMatchObject({
      total: 1,
      processed: 1,
      updated: 1,
      unchanged: 0,
      paused: false,
    });
    expect(result.backup).toBe(backupDir);
    expect(existsSync(join(backupDir, "2026-12-12", "20261212-055739-rep01.md"))).toBe(true);
    expect(seen).toBe("We raised the septic tank above the water table.");
    const updated = knowledgeBase.get(kb, "20261212-055739-rep01");
    expect(updated?.title).toBe("Septic tank above water table");
    expect(updated?.keys).toEqual(["septic tank", "water table"]);
    expect(updated?.audio).toBe("/tmp/rec.wav");
    const file = knowledgeBase.find(kb, "20261212-055739-rep01");
    expect(file).not.toBeNull();
    expect(knowledgeBase.read(file!).transcript).toBe(
      "We raised the septic tank above the water table.",
    );
  });

  test("dry run reports changes without rewriting", async () => {
    const root = tempRoot();
    const kb = join(root, "kb");
    knowledgeBase.write(kb, entry());
    const before = readFileSync(knowledgeBase.find(kb, "20261212-055739-rep01")!, "utf8");
    const result = await reindexNotes({
      root: kb,
      extractor: { extract: async () => metadata() },
      dryRun: true,
    });
    expect(result.updated).toBe(1);
    expect(result.backup).toBeNull();
    const after = readFileSync(knowledgeBase.find(kb, "20261212-055739-rep01")!, "utf8");
    expect(after).toBe(before);
  });

  test("stops after a preemption and leaves unprocessed notes untouched", async () => {
    const root = tempRoot();
    const kb = join(root, "kb");
    knowledgeBase.write(kb, entry({ id: "20261212-055739-rep01" }));
    knowledgeBase.write(kb, entry({ id: "20261212-084716-rep01" }));
    let calls = 0;
    const extractor: MetadataExtractor = {
      extract: async () => {
        calls += 1;
        throw new BackgroundPreemptedError();
      },
    };
    const result = await reindexNotes({ root: kb, extractor, backup: false });
    expect(result.paused).toBe(true);
    expect(result.processed).toBe(0);
    expect(calls).toBe(1);
    expect(knowledgeBase.get(kb, "20261212-055739-rep01")?.title).toBe("Old title");
  });
});
