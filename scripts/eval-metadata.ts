/**
 * Evaluate grounded metadata extraction against the stored archive.
 *
 * Usage:
 *   bun scripts/eval-metadata.ts [--root <kb>] [--gold <json>] [--limit N] [--json]
 *
 * Config is optional; without it, prints deterministic quality metrics for
 * stored metadata vs freshly extracted metadata (requires the worker LLM).
 * Gold format: { "<sessionId>": { "keys": ["..."], "summaryContains": ["..."] } }
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { parseArgs } from "node:util";

import { config } from "../src/config.ts";
import {
  chunkTranscript,
  numbersIn,
  ungroundedNumbers,
  valueGroundedInQuote,
} from "../src/grounding.ts";
import { InferenceClient } from "../src/inference.ts";
import * as knowledgeBase from "../src/knowledge-base.ts";
import {
  createMetadataExtractor,
  type NoteMetadata,
} from "../src/metadata.ts";
import type { Entry } from "../src/types.ts";

interface GoldEntry {
  keys?: string[];
  summaryContains?: string[];
}

interface Metrics {
  keyCount: number;
  groundedKeys: number;
  keyCoverage: number;
  numberRecall: number;
  summaryViolations: number;
  entityCount: number;
  decisionCount: number;
  questionCount: number;
}

function normalize(value: string): string {
  return value.toLowerCase().replace(/\s+/g, " ").trim();
}

function measure(transcript: string, meta: NoteMetadata): Metrics {
  const chunks = chunkTranscript(transcript);
  const groundedKeys = meta.keys.filter((key) =>
    valueGroundedInQuote(key, transcript),
  ).length;
  const keyCoverage = chunks.filter((chunk) =>
    meta.keys.some((key) => valueGroundedInQuote(key, chunk.text)),
  ).length;
  const transcriptNumbers = new Set(numbersIn(transcript));
  const providedNumbers = new Set(
    numbersIn(
      [
        ...meta.keys,
        ...meta.entities,
        ...meta.topics,
        ...meta.decisions,
        ...meta.questions,
      ].join(" "),
    ),
  );
  const numberRecall =
    transcriptNumbers.size === 0
      ? 1
      : [...transcriptNumbers].filter((number) => providedNumbers.has(number))
          .length / transcriptNumbers.size;
  return {
    keyCount: meta.keys.length,
    groundedKeys,
    keyCoverage: chunks.length ? keyCoverage / chunks.length : 0,
    numberRecall,
    summaryViolations: ungroundedNumbers(
      [meta.summary, meta.gist].join("\n"),
      transcript,
    ).length,
    entityCount: meta.entities.length,
    decisionCount: meta.decisions.length,
    questionCount: meta.questions.length,
  };
}

function keyF1(keys: string[], gold: string[] | undefined): number | null {
  if (!gold?.length) return null;
  const actual = new Set(keys.map(normalize));
  const expected = new Set(gold.map(normalize));
  let hits = 0;
  for (const key of expected) if (actual.has(key)) hits += 1;
  if (!hits) return 0;
  const precision = hits / actual.size;
  const recall = hits / expected.size;
  return (2 * precision * recall) / (precision + recall);
}

function metadataFromEntry(entry: Entry): NoteMetadata {
  return {
    summary: entry.summary,
    title: entry.title,
    gist: entry.gist,
    topics: entry.topics,
    entities: entry.entities,
    decisions: entry.decisions,
    questions: entry.questions,
    keys: entry.keys,
  };
}

console.log(`root: ${resolve(config.knowledgeBaseDir)}`);
const parsed = parseArgs({
  args: process.argv.slice(2),
  options: {
    root: { type: "string" },
    gold: { type: "string" },
    limit: { type: "string" },
    json: { type: "boolean" },
  },
  allowPositionals: false,
});
const root = resolve(parsed.values.root ?? config.knowledgeBaseDir);
const gold = parsed.values.gold
  ? (JSON.parse(readFileSync(resolve(parsed.values.gold), "utf8")) as Record<
      string,
      GoldEntry
    >)
  : {};
const limit = parsed.values.limit
  ? Math.max(1, Number(parsed.values.limit))
  : Infinity;
const entries = knowledgeBase
  .walk(root)
  .slice(0, Number.isFinite(limit) ? limit : undefined);
if (!entries.length) {
  console.error(`no entries under ${root}`);
  process.exit(1);
}

const client = new InferenceClient({ priority: "background" });
const extractor = createMetadataExtractor(root, client);
const rows: Array<{
  id: string;
  old: Metrics;
  new: Metrics;
  goldKeyF1: number | null;
  goldSummaryMissing: string[];
}> = [];

for (const [index, { entry }] of entries.entries()) {
  console.error(`[${index + 1}/${entries.length}] ${entry.id}`);
  const next = await extractor.extract(entry.transcript, {
    summaryEnabled: true,
  });
  const goldEntry = gold[entry.id];
  rows.push({
    id: entry.id,
    old: measure(entry.transcript, metadataFromEntry(entry)),
    new: measure(entry.transcript, next),
    goldKeyF1: keyF1(next.keys, goldEntry?.keys),
    goldSummaryMissing: (goldEntry?.summaryContains ?? []).filter(
      (needle) => !normalize(next.summary).includes(normalize(needle)),
    ),
  });
}

if (parsed.values.json) {
  console.log(JSON.stringify(rows, null, 2));
  process.exit(0);
}

const average = (values: number[]): number =>
  values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0;
console.log(
  [
    "id | old keys grounded coverage numRecall summaryBad | new keys grounded coverage numRecall summaryBad | goldKeyF1",
    ...rows.map((row) => {
      const old = row.old;
      const next = row.new;
      return (
        `${row.id} | ` +
        `${old.keyCount} ${old.groundedKeys} ${old.keyCoverage.toFixed(2)} ` +
        `${old.numberRecall.toFixed(2)} ${old.summaryViolations} | ` +
        `${next.keyCount} ${next.groundedKeys} ${next.keyCoverage.toFixed(2)} ` +
        `${next.numberRecall.toFixed(2)} ${next.summaryViolations} | ` +
        `${row.goldKeyF1 === null ? "-" : row.goldKeyF1.toFixed(2)}`
      );
    }),
    `avg | ` +
      `${average(rows.map((r) => r.old.keyCount)).toFixed(1)} ` +
      `${average(rows.map((r) => r.old.groundedKeys)).toFixed(1)} ` +
      `${average(rows.map((r) => r.old.keyCoverage)).toFixed(2)} ` +
      `${average(rows.map((r) => r.old.numberRecall)).toFixed(2)} ` +
      `${average(rows.map((r) => r.old.summaryViolations)).toFixed(1)} | ` +
      `${average(rows.map((r) => r.new.keyCount)).toFixed(1)} ` +
      `${average(rows.map((r) => r.new.groundedKeys)).toFixed(1)} ` +
      `${average(rows.map((r) => r.new.keyCoverage)).toFixed(2)} ` +
      `${average(rows.map((r) => r.new.numberRecall)).toFixed(2)} ` +
      `${average(rows.map((r) => r.new.summaryViolations)).toFixed(1)} | ` +
      `${
        rows.some((row) => row.goldKeyF1 !== null)
          ? average(
              rows.flatMap((row) =>
                row.goldKeyF1 === null ? [] : [row.goldKeyF1],
              ),
            ).toFixed(2)
          : "-"
      }`,
  ].join("\n"),
);

const badNew = rows.filter(
  (row) =>
    row.new.groundedKeys !== row.new.keyCount ||
    row.new.summaryViolations > 0 ||
    row.goldSummaryMissing.length > 0,
);
if (badNew.length) {
  console.error(
    `grounding failures: ${badNew
      .map((row) => `${row.id}${row.goldSummaryMissing.length ? ` missing:${row.goldSummaryMissing.join(",")}` : ""}`)
      .join("; ")}`,
  );
  process.exit(1);
}
