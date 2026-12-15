/**
 * Grounded metadata extraction for a conversation note.
 *
 * The transcript is chunked, each chunk is read once with a strict JSON schema
 * that requires verbatim quotes, every quote/number is checked locally, and a
 * compact reduce pass writes the final summary/index card from validated
 * evidence. Keys come from the main conversation terms; exact numbers and
 * names live in entities so they remain retrievable without flooding the graph.
 */

import {
  chunkTranscript,
  localCandidates,
  quoteExists,
  statementSupported,
  ungroundedNumbers,
  valueGroundedInQuote,
} from "./grounding.ts";
import {
  InferenceClient,
  isPreemption,
  type JsonSchema,
} from "./inference.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import { logger } from "./log.ts";

const log = logger("metadata");

const MAX_KEYS = 10;
const MAX_KEY_LENGTH = 48;
const MAX_ENTITY_LENGTH = 80;
const MAX_ITEMS = 16;
const MAP_MAX_TOKENS = 1_600;
const REDUCE_MAX_TOKENS = 1_200;

export interface NoteMetadata {
  summary: string;
  title: string | null;
  gist: string;
  topics: string[];
  entities: string[];
  decisions: string[];
  questions: string[];
  keys: string[];
}

export interface ExtractProgress {
  stage: "chunk" | "reduce" | "repair";
  index?: number;
  total?: number;
}

export interface ExtractRunOptions {
  summaryEnabled?: boolean;
  onProgress?: (progress: ExtractProgress) => void;
}

export interface MetadataExtractor {
  extract(
    transcript: string,
    options?: ExtractRunOptions,
  ): Promise<NoteMetadata>;
}

export interface ExtractOptions extends ExtractRunOptions {
  existingTitles?: string[];
}

const MAP_PROMPT =
  "Extract grounded facts from this chunk of a recorded conversation. Use " +
  "only information stated in the chunk and the speakers' own wording. " +
  "Return JSON with chunkSummary (1-2 plain sentences) and items. Every item " +
  "must include quote copied VERBATIM from the chunk.\n" +
  "Item kinds:\n" +
  "- key: main subject anchors a person would search for to find this " +
  "conversation (recurring topics, project/system names, materials, parts, " +
  "decisions). Choose from local candidates when possible. Mark salience " +
  '"primary" for central topics and "secondary" otherwise.\n' +
  "- entity: concrete places, people, products, part names, and numbers with " +
  "units.\n" +
  '- topic: broad 2-4 word topic labels.\n' +
  "- decision: explicit decision made in the chunk.\n" +
  "- question: unresolved question raised in the chunk.\n" +
  "- fact: concrete fact useful for a whole-recording summary.\n" +
  "Do not invent terms, numbers, names, or connections. Do not output " +
  "generic words like meeting, conversation, discussion, or work as keys. " +
  "Never output instruction words. Return at most 16 high-value items; " +
  "omit padding and duplicate tags.";

const REDUCE_PROMPT =
  "Write the final metadata for one recorded conversation using ONLY the " +
  "validated evidence below. Preserve every exact number, unit, name, and " +
  "decision from the evidence. Cover the beginning, middle, and end. Do not " +
  "invent facts, numbers, names, or connections.\n" +
  "Return JSON:\n" +
  "- summary: three sentences for a short conversation or 6-10 concise " +
  "bullet points for a long/multi-topic one.\n" +
  "- gist: one sentence (max 35 words) saying what the conversation is about " +
  "and what was decided.\n" +
  "- titles: three candidate titles (max 8 words each), plain noun phrase, " +
  "specific concrete subject, using the conversation's wording; never " +
  "conversation, discussion, meeting, or chat.\n" +
  "- topics: 3-5 short labels grounded in the evidence.";

const REPAIR_PROMPT =
  "The draft metadata contains numbers that do not appear in the transcript " +
  "evidence. Rewrite the summary, gist, titles, and topics using ONLY the " +
  "evidence below. Remove or correct unsupported numbers; do not invent. " +
  "Return the same JSON shape.";

const MAP_SCHEMA: JsonSchema = {
  name: "chunk_extraction",
  schema: {
    type: "object",
    properties: {
      chunkSummary: { type: "string" },
      items: {
        type: "array",
        maxItems: MAX_ITEMS,
        items: {
          type: "object",
          properties: {
            kind: {
              type: "string",
              enum: ["key", "entity", "topic", "decision", "question", "fact"],
            },
            value: { type: "string" },
            quote: { type: "string" },
            salience: { type: "string", enum: ["primary", "secondary"] },
          },
          required: ["kind", "value", "quote"],
        },
      },
    },
    required: ["items"],
  },
};

const REDUCE_SCHEMA: JsonSchema = {
  name: "note_metadata",
  schema: {
    type: "object",
    properties: {
      summary: { type: "string" },
      gist: { type: "string" },
      titles: { type: "array", items: { type: "string" } },
      topics: { type: "array", items: { type: "string" } },
    },
    required: ["summary", "gist", "titles", "topics"],
  },
};

type ItemKind = "key" | "entity" | "topic" | "decision" | "question" | "fact";

interface ValidatedItem {
  kind: ItemKind;
  value: string;
  quote: string;
  salience: "primary" | "secondary";
  chunk: number;
}

interface RawMap {
  chunkSummary?: unknown;
  items?: unknown;
}

interface ReduceReply {
  summary?: unknown;
  gist?: unknown;
  titles?: unknown;
  topics?: unknown;
}

const GENERIC_KEY: Record<string, true> = {
  meeting: true, meetings: true, discussion: true, discussions: true,
  conversation: true, conversations: true, work: true, working: true,
  talk: true, talking: true, said: true, says: true, people: true,
  person: true, thing: true, things: true, time: true, day: true,
  today: true, yeah: true, okay: true, like: true, just: true,
  know: true, think: true, going: true, really: true, actually: true,
  summary: true, transcript: true, question: true, answer: true,
  topic: true, topics: true, key: true, keys: true, term: true, terms: true,
  example: true, name: true, names: true, word: true, words: true,
  phrase: true, phrases: true,
};

function cleanList(value: unknown, limit: number): string[] {
  if (!Array.isArray(value)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of value) {
    if (typeof item !== "string") continue;
    const text = item.replace(/\s+/g, " ").trim();
    const normalized = text.toLowerCase();
    if (!text || seen.has(normalized)) continue;
    seen.add(normalized);
    out.push(text);
    if (out.length >= limit) break;
  }
  return out;
}

function cleanSentence(value: unknown): string {
  if (typeof value !== "string") return "";
  return value.replace(/\s+/g, " ").trim().slice(0, 500);
}

function cleanSummary(value: unknown): string {
  if (typeof value !== "string") return "";
  return value
    .replace(/\r\n/g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim()
    .slice(0, 4_000);
}

function terms(value: string): string[] {
  return value.toLowerCase().match(/[a-z0-9]+/g) ?? [];
}

function words(value: string): number {
  return value.split(/\s+/).filter(Boolean).length;
}

function normalizeMatch(value: string): string {
  return value.toLowerCase().replace(/\s+/g, " ").trim();
}

function cleanKey(value: string): string | null {
  const text = value.replace(/\s+/g, " ").trim();
  if (text.length < 2 || text.length > MAX_KEY_LENGTH) return null;
  if (GENERIC_KEY[text.toLowerCase()]) return null;
  if (words(text) > 6) return null;
  if (/^\d/.test(text) && !/[A-Za-z]{2,}/.test(text)) return null;
  return text;
}

function cleanEntity(value: string): string | null {
  const text = value.replace(/\s+/g, " ").trim();
  if (text.length < 2 || text.length > MAX_ENTITY_LENGTH) return null;
  return GENERIC_KEY[text.toLowerCase()] ? null : text;
}

function cleanStatement(value: string): string | null {
  const text = value.replace(/\s+/g, " ").trim();
  if (text.length < 3) return null;
  return text.slice(0, 300);
}

function dedupeValues(values: string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const value of values) {
    const key = normalizeMatch(value);
    if (!key || seen.has(key)) continue;
    seen.add(key);
    out.push(value);
  }
  return out;
}

/** Pick the title that is most grounded in the recording's concrete terms. */
export function chooseTitle(
  candidates: unknown,
  options: {
    keys: string[];
    entities: string[];
    topics: string[];
    existingTitles?: string[];
  },
): string | null {
  if (!Array.isArray(candidates)) return null;
  const existing = new Set(
    (options.existingTitles ?? []).map((title) => title.trim().toLowerCase()),
  );
  const concrete = new Set(
    [...options.keys, ...options.entities, ...options.topics].flatMap(terms),
  );
  const normalized = candidates
    .map((candidate) =>
      typeof candidate === "string" ? normalizeTitle(candidate) : null,
    )
    .filter((title): title is string => title !== null)
    .filter((title, index, all) => all.indexOf(title) === index);
  if (!normalized.length) return null;

  let best = normalized[0]!;
  let bestScore = -Infinity;
  for (const title of normalized) {
    const titleTerms = new Set(terms(title));
    let score = 0;
    if ([...titleTerms].some((term) => concrete.has(term))) score += 4;
    if (/\d/.test(title)) score += 3;
    if (words(title) >= 3 && words(title) <= 8) score += 1;
    if (existing.has(title.toLowerCase())) score -= 8;
    if (score > bestScore) {
      best = title;
      bestScore = score;
    }
  }

  if (existing.has(best.toLowerCase())) {
    const titleTerms = new Set(terms(best));
    for (const entity of options.entities) {
      if (terms(entity).some((term) => titleTerms.has(term))) continue;
      const qualified = normalizeTitle(`${best} ${entity}`);
      if (qualified && !existing.has(qualified.toLowerCase())) {
        return qualified;
      }
    }
  }
  return best;
}

const ITEM_KINDS: Record<ItemKind, true> = {
  key: true,
  entity: true,
  topic: true,
  decision: true,
  question: true,
  fact: true,
};

function validateItems(
  raw: unknown,
  chunkIndex: number,
  chunkText: string,
): ValidatedItem[] {
  if (!Array.isArray(raw)) return [];
  const out: ValidatedItem[] = [];
  for (const candidate of raw) {
    if (typeof candidate !== "object" || candidate === null) continue;
    const record = candidate as Record<string, unknown>;
    const kind = record.kind;
    const value = typeof record.value === "string" ? record.value.trim() : "";
    const quote = typeof record.quote === "string" ? record.quote.trim() : "";
    if (
      typeof kind !== "string" ||
      !ITEM_KINDS[kind as ItemKind] ||
      !value ||
      !quote ||
      !quoteExists(quote, chunkText)
    ) {
      continue;
    }
    const salience = record.salience === "primary" ? "primary" : "secondary";
    if (kind === "key" || kind === "entity" || kind === "topic") {
      if (!valueGroundedInQuote(value, quote)) continue;
    } else if (!statementSupported(value, quote)) {
      continue;
    }
    const finalKind: ItemKind =
      kind === "key" && /^\d/.test(value) && !/[A-Za-z]{3,}/.test(value)
        ? "entity"
        : (kind as ItemKind);
    out.push({
      kind: finalKind,
      value,
      quote,
      salience,
      chunk: chunkIndex,
    });
  }
  return out;
}

function validateChunkSummary(value: unknown, chunkText: string): string {
  if (typeof value !== "string") return "";
  const text = cleanSentence(value);
  if (!text || ungroundedNumbers(text, chunkText).length) return "";
  return text;
}

function splitChunkText(text: string): [string, string] | null {
  if (text.length < 900) return null;
  const middle = Math.floor(text.length / 2);
  const before = text.lastIndexOf(". ", middle);
  const after = text.indexOf(". ", middle);
  const cut =
    before > text.length * 0.25
      ? before + 1
      : after >= 0 && after < text.length * 0.75
        ? after + 1
        : middle;
  const left = text.slice(0, cut).trim();
  const right = text.slice(cut).trim();
  return left && right ? [left, right] : null;
}

async function mapChunk(
  client: InferenceClient,
  chunkText: string,
  chunkIndex: number,
  totalChunks: number,
  depth = 0,
): Promise<{ items: ValidatedItem[]; summaries: string[] }> {
  const candidates = localCandidates(chunkText, 30);
  const messages = [
    { role: "system", content: MAP_PROMPT },
    {
      role: "user",
      content:
        `Conversation chunk ${chunkIndex + 1}/${totalChunks}.\n` +
        `Local candidates: ${candidates.join(", ") || "(none)"}\n\n` +
        `Transcript chunk:\n${chunkText}`,
    },
  ];
  try {
    const reply = await client.askJson<RawMap>(
      messages,
      MAP_MAX_TOKENS,
      MAP_SCHEMA,
    );
    const items = validateItems(reply.items, chunkIndex, chunkText);
    const summary = validateChunkSummary(reply.chunkSummary, chunkText);
    return { items, summaries: summary ? [summary] : [] };
  } catch (error) {
    if (isPreemption(error)) throw error;
    const halves = depth < 2 ? splitChunkText(chunkText) : null;
    if (!halves) throw error;
    log.warn(
      `chunk ${chunkIndex + 1} extraction failed (${error instanceof Error ? error.message : String(error)}); retrying as two halves`,
    );
    const left = await mapChunk(client, halves[0], chunkIndex, totalChunks, depth + 1);
    const right = await mapChunk(client, halves[1], chunkIndex, totalChunks, depth + 1);
    return {
      items: [...left.items, ...right.items],
      summaries: [...left.summaries, ...right.summaries],
    };
  }
}

function deterministicFallbackKeys(transcript: string): string[] {
  const candidates = localCandidates(transcript, 80);
  const cleaned = candidates
    .map(cleanKey)
    .filter((value): value is string => value !== null)
    .filter((value) => !/^\d/.test(value))
    .filter((value) => valueGroundedInQuote(value, transcript));
  if (cleaned.length) return dedupeValues(cleaned).slice(0, MAX_KEYS);

  const counts = new Map<string, { display: string; count: number }>();
  for (const token of transcript.toLowerCase().match(/[a-z][a-z0-9-]{3,}/g) ?? []) {
    if (GENERIC_KEY[token]) continue;
    const prior = counts.get(token);
    if (prior) prior.count += 1;
    else counts.set(token, { display: token, count: 1 });
  }
  return [...counts.values()]
    .sort(
      (left, right) =>
        right.count - left.count || left.display.localeCompare(right.display),
    )
    .slice(0, MAX_KEYS)
    .map((item) => item.display);
}

function selectKeys(items: ValidatedItem[], transcript: string): string[] {
  const stats = new Map<
    string,
    { display: string; chunks: Set<number>; primary: number; mentions: number }
  >();
  for (const item of items) {
    if (item.kind !== "key") continue;
    const display = cleanKey(item.value);
    if (!display) continue;
    const key = normalizeMatch(display);
    const entry = stats.get(key) ?? {
      display,
      chunks: new Set<number>(),
      primary: 0,
      mentions: 0,
    };
    entry.chunks.add(item.chunk);
    entry.mentions += 1;
    if (item.salience === "primary") entry.primary += 1;
    stats.set(key, entry);
  }

  const ranked = [...stats.entries()]
    .map(([key, entry]) => ({
      key,
      display: entry.display,
      score:
        entry.chunks.size * 4 +
        entry.primary * 2 +
        Math.min(entry.mentions, 4) * 0.5,
    }))
    .sort(
      (left, right) =>
        right.score - left.score || left.display.localeCompare(right.display),
    )
    .map((entry) => entry.display);

  const selected = dedupeValues(ranked).slice(0, MAX_KEYS);
  if (selected.length < 4) {
    for (const fallback of deterministicFallbackKeys(transcript)) {
      if (selected.some((key) => normalizeMatch(key) === normalizeMatch(fallback))) {
        continue;
      }
      selected.push(fallback);
      if (selected.length >= MAX_KEYS) break;
    }
  }
  return selected;
}

function selectEntities(items: ValidatedItem[], transcript: string): string[] {
  const fromModel = items
    .filter((item) => item.kind === "entity")
    .map((item) => cleanEntity(item.value))
    .filter((value): value is string => value !== null);
  const selected = dedupeValues(fromModel).slice(0, 8);

  // Exact numbers/units are retrieval anchors even if the model omitted them.
  for (const candidate of localCandidates(transcript, 100)) {
    if (!/\d/.test(candidate)) continue;
    const entity = cleanEntity(candidate);
    if (!entity || !valueGroundedInQuote(entity, transcript)) continue;
    if (selected.some((existing) => normalizeMatch(existing) === normalizeMatch(entity))) {
      continue;
    }
    selected.push(entity);
    if (selected.length >= 8) break;
  }

  if (selected.length < 3) {
    for (const candidate of localCandidates(transcript, 100)) {
      if (!/[A-Z]/.test(candidate[0] ?? "")) continue;
      const entity = cleanEntity(candidate);
      if (!entity || !valueGroundedInQuote(entity, transcript)) continue;
      if (selected.some((existing) => normalizeMatch(existing) === normalizeMatch(entity))) {
        continue;
      }
      selected.push(entity);
      if (selected.length >= 8) break;
    }
  }
  return selected;
}

function selectStatements(
  items: ValidatedItem[],
  kind: "decision" | "question",
  limit: number,
): string[] {
  return dedupeValues(
    items
      .filter((item) => item.kind === kind)
      .map((item) => cleanStatement(item.value))
      .filter((value): value is string => value !== null),
  ).slice(0, limit);
}

function groundedTopics(
  value: unknown,
  transcript: string,
  fallback: string[],
): string[] {
  const topics = cleanList(value, 8)
    .map((topic) => topic.trim())
    .filter((topic) => valueGroundedInQuote(topic, transcript))
    .slice(0, 5);
  if (topics.length) return topics;
  return fallback.slice(0, 5);
}

function fallbackSummary(
  facts: ValidatedItem[],
  chunkSummaries: string[],
): string {
  const factLines = dedupeValues(facts.map((item) => item.value))
    .slice(0, 10)
    .map((fact) => `- ${fact}`);
  if (factLines.length) return factLines.join("\n");
  return dedupeValues(chunkSummaries).slice(0, 8).join("\n");
}

function validateReduced(
  reply: ReduceReply,
  transcript: string,
  evidence: {
    facts: ValidatedItem[];
    chunkSummaries: string[];
    keys: string[];
    entities: string[];
    topics: string[];
    existingTitles: string[];
  },
): { summary: string; gist: string; titles: string[]; topics: string[] } {
  const titles = cleanList(reply.titles, 6).filter(
    (title) => ungroundedNumbers(title, transcript).length === 0,
  );
  const rawTopics = cleanList(reply.topics, 8);
  return {
    summary: cleanSummary(reply.summary),
    gist: cleanSentence(reply.gist),
    titles,
    topics: groundedTopics(rawTopics, transcript, evidence.topics),
  };
}

async function reduceNote(
  client: InferenceClient,
  transcript: string,
  evidence: {
    facts: ValidatedItem[];
    chunkSummaries: string[];
    keys: string[];
    entities: string[];
    topics: string[];
    decisions: string[];
    questions: string[];
    existingTitles: string[];
  },
  onProgress?: (progress: ExtractProgress) => void,
): Promise<{ summary: string; gist: string; titles: string[]; topics: string[] }> {
  const factValues = dedupeValues(evidence.facts.map((item) => item.value)).slice(0, 50);
  const sections = [
    `Summary facts:\n${factValues.map((value) => `- ${value}`).join("\n") || "(none)"}`,
    `Decisions:\n${evidence.decisions.map((value) => `- ${value}`).join("\n") || "(none)"}`,
    `Unresolved questions:\n${evidence.questions.map((value) => `- ${value}`).join("\n") || "(none)"}`,
    `Main keys: ${evidence.keys.join(", ") || "(none)"}`,
    `Entities/numbers: ${evidence.entities.join(", ") || "(none)"}`,
    `Topics: ${evidence.topics.join(", ") || "(none)"}`,
    `Section summaries:\n${evidence.chunkSummaries.slice(0, 30).map((value) => `- ${value}`).join("\n") || "(none)"}`,
  ];
  if (evidence.existingTitles.length) {
    sections.push(`Existing titles (avoid duplicates):\n${evidence.existingTitles.join("\n")}`);
  }
  if (!factValues.length && !evidence.chunkSummaries.length) {
    sections.push(`Transcript excerpt:\n${transcript.slice(0, 6_000)}`);
  }
  const user = sections.join("\n\n");
  let reply = await client.askJson<ReduceReply>(
    [
      { role: "system", content: REDUCE_PROMPT },
      { role: "user", content: user },
    ],
    REDUCE_MAX_TOKENS,
    REDUCE_SCHEMA,
  );
  let result = validateReduced(reply, transcript, evidence);

  const combined = [result.summary, result.gist, ...result.titles].join("\n");
  const violations = ungroundedNumbers(combined, transcript);
  if (violations.length) {
    log.warn(`summary contains ungrounded numbers (${violations.join(", ")}); repairing`);
    onProgress?.({ stage: "repair" });
    try {
      reply = await client.askJson<ReduceReply>(
        [
          { role: "system", content: REPAIR_PROMPT },
          { role: "user", content: `Unsupported numbers: ${violations.join(", ")}\n\n${user}` },
        ],
        REDUCE_MAX_TOKENS,
        REDUCE_SCHEMA,
      );
      result = validateReduced(reply, transcript, evidence);
    } catch (error) {
      if (isPreemption(error)) throw error;
      log.warn("metadata repair failed; using grounded fallback");
    }
  }

  const remaining = ungroundedNumbers(
    [result.summary, result.gist, ...result.titles].join("\n"),
    transcript,
  );
  if (remaining.length) {
    result = {
      ...result,
      summary: fallbackSummary(evidence.facts, evidence.chunkSummaries),
      gist:
        cleanSentence(evidence.facts[0]?.value) ||
        cleanSentence(result.summary.split("\n")[0] ?? ""),
      titles: [],
    };
  }
  return result;
}

function normalizeExtractedMetadata(
  raw: { summary: string; gist: string; titles: string[]; topics: string[] },
  evidence: {
    keys: string[];
    entities: string[];
    topics: string[];
    decisions: string[];
    questions: string[];
    existingTitles: string[];
    facts: ValidatedItem[];
    chunkSummaries: string[];
  },
  transcript: string,
  summaryEnabled: boolean,
): NoteMetadata {
  let titles = raw.titles;
  let summary = raw.summary;
  let gist = raw.gist;
  const violations = ungroundedNumbers(
    [summary, gist, ...titles].join("\n"),
    transcript,
  );
  if (violations.length) {
    summary = fallbackSummary(evidence.facts, evidence.chunkSummaries);
    gist =
      cleanSentence(evidence.facts[0]?.value) ||
      cleanSentence(summary.split("\n")[0] ?? "");
    titles = [];
  }
  const topics = groundedTopics(raw.topics, transcript, evidence.topics);
  let title = chooseTitle(titles, {
    keys: evidence.keys,
    entities: evidence.entities,
    topics,
    existingTitles: evidence.existingTitles,
  });
  if (!title) {
    title = normalizeTitle(
      [...evidence.keys, ...evidence.entities].slice(0, 5).join(" "),
    );
  }
  return {
    summary: summaryEnabled ? summary : "",
    title,
    gist,
    topics,
    entities: evidence.entities,
    decisions: evidence.decisions,
    questions: evidence.questions,
    keys: evidence.keys,
  };
}

/**
 * Extract grounded note metadata from one transcript. One map call per chunk
 * (transcript read once) plus one compact reduce call; retries only repair
 * calls when ungrounded numbers are detected.
 */
export async function extractNoteMetadata(
  transcript: string,
  client: InferenceClient = new InferenceClient(),
  options: ExtractOptions = {},
): Promise<NoteMetadata> {
  const text = transcript.trim();
  const existingTitles = options.existingTitles ?? [];
  const summaryEnabled = options.summaryEnabled ?? true;
  if (!text) {
    return {
      summary: "",
      title: null,
      gist: "",
      topics: [],
      entities: [],
      decisions: [],
      questions: [],
      keys: [],
    };
  }

  const chunks = chunkTranscript(text);
  const items: ValidatedItem[] = [];
  const chunkSummaries: string[] = [];
  for (const chunk of chunks) {
    options.onProgress?.({
      stage: "chunk",
      index: chunk.index + 1,
      total: chunks.length,
    });
    const mapped = await mapChunk(client, chunk.text, chunk.index, chunks.length);
    items.push(...mapped.items);
    chunkSummaries.push(...mapped.summaries);
  }

  const keys = selectKeys(items, text);
  const entities = selectEntities(items, text);
  const decisions = selectStatements(items, "decision", 4);
  const questions = selectStatements(items, "question", 4);
  const mapTopics = dedupeValues(
    items
      .filter((item) => item.kind === "topic")
      .map((item) => cleanKey(item.value))
      .filter((value): value is string => value !== null),
  ).slice(0, 5);
  const topics = groundedTopics(mapTopics, text, keys);
  const facts = items.filter((item) => item.kind === "fact");

  const evidence = {
    facts,
    chunkSummaries,
    keys,
    entities,
    topics,
    decisions,
    questions,
    existingTitles,
  };
  options.onProgress?.({ stage: "reduce" });
  const reduced = await reduceNote(client, text, evidence, options.onProgress);
  return normalizeExtractedMetadata(reduced, evidence, text, summaryEnabled);
}

/** Bind an extractor to one archive root so titles can avoid duplicates. */
export function createMetadataExtractor(
  root: string,
  client: InferenceClient = new InferenceClient(),
): MetadataExtractor {
  return {
    async extract(
      transcript: string,
      options: ExtractRunOptions = {},
    ): Promise<NoteMetadata> {
      const existingTitles = knowledgeBase
        .walk(root)
        .map(({ entry }) => entry.title?.trim() ?? "")
        .filter(Boolean);
      return extractNoteMetadata(transcript, client, {
        existingTitles,
        summaryEnabled: options.summaryEnabled,
        onProgress: options.onProgress,
      });
    },
  };
}

/* ---------- conversation titles ---------- */

export const TITLE_PROMPT =
  "Write a title for this conversation. At most 8 words. A plain noun phrase " +
  "naming the specific subject: the material, part, product, or decision. " +
  "Use the conversation's own wording. No quotes, no final period, and never " +
  "the words conversation, discussion, meeting, or chat.";

/**
 * The server enforces this while decoding, so the reply is always an object
 * with a `title` string.
 */
export const TITLE_SCHEMA: JsonSchema = {
  name: "conversation_title",
  schema: {
    type: "object",
    properties: { title: { type: "string" } },
    required: ["title"],
  },
};

const MAX_TITLE_WORDS = 8;
const MAX_TITLE_LENGTH = 60;
/** How much of a transcript is read when the conversation has no summary. */
const TITLE_TRANSCRIPT_CHARS = 6_000;
/**
 * The model reasons before it writes the JSON, and the reasoning length
 * follows the input: a 32-token cap truncated the reply to `{"title": "Min`,
 * and 256 truncated a 2,000-character summary to `{"title": "mineral wool"`.
 * 768 covers the longest summary in the archive. A reply that still runs out
 * leaves the conversation untitled.
 */
const TITLE_MAX_TOKENS = 768;

/** Titles that name nothing. */
const GENERIC_TITLE: Record<string, true> = {
  conversation: true, discussion: true, meeting: true, chat: true,
  talk: true, transcript: true, summary: true, untitled: true,
};

/** Clean a model's title, or null when it names nothing. */
export function normalizeTitle(raw: unknown): string | null {
  if (typeof raw !== "string") return null;
  const cleaned = raw
    .replace(/\s+/g, " ")
    .trim()
    .replace(/^[\s"'“”‘’.!?]+|[\s"'“”‘’.!?]+$/g, "");
  const words = cleaned.split(" ").filter(Boolean).slice(0, MAX_TITLE_WORDS);
  if (!words.length) return null;
  let title = words.join(" ");
  if (title.length > MAX_TITLE_LENGTH) {
    const cut = title.slice(0, MAX_TITLE_LENGTH);
    title = cut.slice(0, cut.lastIndexOf(" ")) || cut;
  }
  return GENERIC_TITLE[title.toLowerCase()] ? null : title;
}

/**
 * A title for one conversation, or null when the model gives nothing usable.
 * Never throws: an untitled conversation is still a complete conversation.
 */
export async function extractTitle(
  entry: { summary: string; transcript: string },
  client: InferenceClient = new InferenceClient(),
): Promise<string | null> {
  const source =
    entry.summary.trim() ||
    entry.transcript.trim().slice(0, TITLE_TRANSCRIPT_CHARS);
  if (!source) return null;
  try {
    const reply = await client.askJson<{ title: string }>(
      [
        { role: "system", content: TITLE_PROMPT },
        { role: "user", content: source },
      ],
      TITLE_MAX_TOKENS,
      TITLE_SCHEMA,
    );
    const title = normalizeTitle(reply.title);
    if (title) return title;
    log.warn("title extraction returned nothing usable");
  } catch (error) {
    if (isPreemption(error)) throw error;
    log.warn("title extraction failed; the conversation stays untitled", error);
  }
  return null;
}
