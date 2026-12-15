/**
 * LLM-derived metadata for a conversation note: index card, search keys, and
 * title. All three are staged before the Markdown note is written, and a
 * preemption propagates instead of falling back to degraded metadata.
 */

import {
  InferenceClient,
  isPreemption,
  type JsonSchema,
} from "./inference.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import { logger } from "./log.ts";
import type { Entry } from "./types.ts";

const log = logger("index-card");

const CHUNK_CHARS = 12_000;
const MAX_TOKENS = 1_200;
const CHUNK_TOKENS = 512;

const PART_PROMPT =
  "Read this part of a recorded conversation. Extract only concrete index " +
  "facts. Use the speakers' own wording. Do not summarize, speculate, or add " +
  "facts. Return JSON with topics (3-5 short labels), entities (3-8 concrete " +
  "parts, materials, products, places, numbers, or names), decisions (0-3 " +
  "one-line decisions), and questions (0-3 unresolved questions).";

const INDEX_PROMPT =
  "Build the index card for one recorded conversation. The whole-recording " +
  "summary and per-part notes cover the beginning, middle, and end. Return:\n" +
  "- titles: three candidate titles, at most 8 words each. A plain noun " +
  "phrase naming the specific subject: the material, part, place, product, " +
  "or decision. Use the conversation's own wording. Include at least one " +
  "concrete noun, name, number, or decision. Prefer specific over generic. " +
  "No quotes, no final period, and never the words conversation, discussion, " +
  "meeting, or chat. If the recording covers several topics, title the " +
  "shared goal or the main decision.\n" +
  "- gist: one sentence, at most 35 words, saying what the conversation is " +
  "about and what was decided.\n" +
  "- topics: 3-5 short labels.\n" +
  "- entities: 3-8 concrete parts, materials, products, places, numbers, or " +
  "names.\n" +
  "- decisions: 0-3 one-line decisions.\n" +
  "- questions: 0-3 unresolved questions.\n" +
  "Do not invent. Do not repeat the summary verbatim.";

interface PartNotes {
  topics?: unknown;
  entities?: unknown;
  decisions?: unknown;
  questions?: unknown;
}

interface RawIndexCard extends PartNotes {
  titles?: unknown;
  gist?: unknown;
}

export interface IndexCard {
  title: string | null;
  gist: string;
  topics: string[];
  entities: string[];
  decisions: string[];
  questions: string[];
}

export interface IndexSource {
  transcript: string;
  summary: string;
  keys: string[];
  /** Titles of other conversations, used to avoid duplicate graph labels. */
  existingTitles?: string[];
}

const PART_SCHEMA: JsonSchema = {
  name: "conversation_part",
  schema: {
    type: "object",
    properties: {
      topics: { type: "array", items: { type: "string" } },
      entities: { type: "array", items: { type: "string" } },
      decisions: { type: "array", items: { type: "string" } },
      questions: { type: "array", items: { type: "string" } },
    },
    required: ["topics", "entities"],
  },
};

const INDEX_SCHEMA: JsonSchema = {
  name: "conversation_index_card",
  schema: {
    type: "object",
    properties: {
      titles: { type: "array", items: { type: "string" } },
      gist: { type: "string" },
      topics: { type: "array", items: { type: "string" } },
      entities: { type: "array", items: { type: "string" } },
      decisions: { type: "array", items: { type: "string" } },
      questions: { type: "array", items: { type: "string" } },
    },
    required: ["titles", "gist", "topics", "entities"],
  },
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

function terms(value: string): string[] {
  return value.toLowerCase().match(/[a-z0-9]+/g) ?? [];
}

function words(value: string): number {
  return value.split(/\s+/).filter(Boolean).length;
}

/**
 * Pick the title that is most grounded in the recording's concrete terms.
 * Duplicate labels lose to an equally specific candidate.
 */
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
    .map((candidate) => (typeof candidate === "string" ? normalizeTitle(candidate) : null))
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

  // Two recordings can legitimately share a subject. Qualify the label with a
  // concrete entity rather than returning two identical graph nodes.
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

function chunkText(text: string): string[] {
  if (!text) return [];
  const parts: string[] = [];
  let buffer = "";
  for (const sentence of text.split(/(?<=[.!?])\s+/)) {
    if (buffer.length + sentence.length + 1 > CHUNK_CHARS && buffer) {
      parts.push(buffer);
      buffer = "";
    }
    buffer = `${buffer} ${sentence}`.trim();
  }
  if (buffer) parts.push(buffer);
  return parts;
}

/**
 * Build an index card from the whole transcript. Long recordings keep coverage
 * through per-part notes; the final pass sees every part plus the whole-
 * recording summary.
 */
export async function buildIndexCard(
  source: IndexSource,
  client: InferenceClient = new InferenceClient(),
): Promise<IndexCard | null> {
  const transcript = source.transcript.trim();
  const summary = source.summary.trim();
  if (!transcript && !summary) return null;

  const parts = chunkText(transcript);
  const notes: PartNotes[] = [];
  if (parts.length > 1) {
    for (const part of parts) {
      notes.push(
        await client.askJson<PartNotes>(
          [
            { role: "system", content: PART_PROMPT },
            { role: "user", content: part },
          ],
          CHUNK_TOKENS,
          PART_SCHEMA,
        ),
      );
    }
  }

  const sections: string[] = [];
  if (summary) sections.push(`Whole-recording summary:\n${summary}`);
  if (parts.length > 1) {
    sections.push(`Per-part notes:\n${JSON.stringify(notes)}`);
  } else if (transcript) {
    sections.push(`Transcript:\n${transcript}`);
  }
  if (source.keys.length) sections.push(`Search keys:\n${source.keys.join(", ")}`);
  if (source.existingTitles?.length) {
    sections.push(`Existing titles (avoid duplicates):\n${source.existingTitles.join("\n")}`);
  }

  const raw = await client.askJson<RawIndexCard>(
    [
      { role: "system", content: INDEX_PROMPT },
      { role: "user", content: sections.join("\n\n") },
    ],
    MAX_TOKENS,
    INDEX_SCHEMA,
  );

  const entities = cleanList(raw.entities, 8);
  const topics = cleanList(raw.topics, 5);
  return {
    title: chooseTitle(raw.titles, {
      keys: source.keys,
      entities,
      topics,
      existingTitles: source.existingTitles,
    }),
    gist: cleanSentence(raw.gist),
    topics,
    entities,
    decisions: cleanList(raw.decisions, 4),
    questions: cleanList(raw.questions, 4),
  };
}

/**
 * Apply the index card without failing the stored conversation. A model that
 * cannot write a card leaves the existing metadata in place; a missing title
 * still falls back to the older summary-only title pass.
 */
export async function applyIndexCard(
  entry: Entry,
  root: string,
  keys: string[],
  client: InferenceClient = new InferenceClient(),
): Promise<Entry> {
  const existingTitles = knowledgeBase
    .walk(root)
    .filter(({ entry: other }) => other.id !== entry.id)
    .map(({ entry: other }) => other.title?.trim() ?? "")
    .filter(Boolean);

  let card: IndexCard | null = null;
  try {
    card = await buildIndexCard(
      {
        transcript: entry.transcript,
        summary: entry.summary,
        keys,
        existingTitles,
      },
      client,
    );
  } catch (error) {
    if (isPreemption(error)) throw error;
    log.warn(`index card failed for ${entry.id}; keeping existing metadata`, error);
  }

  const title = card?.title ?? entry.title ?? (await extractTitle(entry, client));
  return {
    ...entry,
    title,
    gist: card?.gist || entry.gist,
    topics: card?.topics.length ? card.topics : entry.topics,
    entities: card?.entities.length ? card.entities : entry.entities,
    decisions: card?.decisions.length ? card.decisions : entry.decisions,
    questions: card?.questions.length ? card.questions : entry.questions,
  };
}

/* ---------- search keys ---------- */

export const KEY_PROMPT =
  "Extract search keys from a conversation transcript. Keys are the specific " +
  "words someone would use to find this conversation later: people's names, " +
  "places, products, technical terms, project names, and distinctive numbers " +
  "with their units. Use the transcript's own wording. Do not add generic " +
  "words like meeting, discussion, conversation, or work, and never output " +
  "the words from this instruction as keys. " +
  'Example for a transcript about anchoring steel: {"keys":["I-beam","U-channel",' +
  '"flat bar","4mm","weld","Angela"]}. ' +
  "Reply with JSON only: {\"keys\":[\"term\",\"term\"]}. Give 8 to 20 keys, " +
  "most distinctive first.";

/** Words that carry no retrieval value, so a sloppy model cannot add them. */
const GENERIC_KEY: Record<string, true> = {
  meeting: true, meetings: true, discussion: true, discussions: true,
  conversation: true, conversations: true, work: true, working: true,
  talk: true, talking: true, said: true, says: true, people: true,
  person: true, thing: true, things: true, time: true, day: true,
  today: true, yeah: true, okay: true, like: true, just: true,
  know: true, think: true, going: true, really: true, actually: true,
  summary: true, transcript: true, question: true, answer: true,
  topic: true, topics: true,
  // A small model sometimes echoes the instruction's own vocabulary back as
  // keys; these are never in a transcript, so they are safe to drop.
  "search keys": true, key: true, keys: true, term: true, terms: true,
  "technical term": true, "project name": true, "number with unit": true,
  product: true, place: true, name: true, names: true, word: true,
  words: true, phrase: true, phrases: true, example: true,
};

const MAX_KEYS = 24;
const MAX_KEY_LENGTH = 48;

export function normalizeKeys(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  for (const item of raw) {
    if (typeof item !== "string") continue;
    const key = item.trim().replace(/\s+/g, " ");
    if (!key || key.length > MAX_KEY_LENGTH) continue;
    if (GENERIC_KEY[key.toLowerCase()]) continue;
    if (out.some((existing) => existing.toLowerCase() === key.toLowerCase())) continue;
    out.push(key);
    if (out.length >= MAX_KEYS) break;
  }
  return out;
}

export const KEY_SCHEMA: JsonSchema = {
  name: "search_keys",
  schema: {
    type: "object",
    properties: {
      keys: { type: "array", items: { type: "string" }, maxItems: MAX_KEYS },
    },
    required: ["keys"],
  },
};

interface KeysReply {
  keys: string[];
}

/**
 * Keys for one transcript. A model that returns nothing usable falls back to
 * the transcript's own distinctive terms so the conversation stays searchable.
 */
export async function extractKeys(
  transcript: string,
  client: InferenceClient = new InferenceClient(),
): Promise<string[]> {
  const text = transcript.trim();
  if (!text) return [];
  try {
    const reply = await client.askJson<KeysReply>(
      [
        { role: "system", content: KEY_PROMPT },
        { role: "user", content: text.slice(0, 12_000) },
      ],
      384,
      KEY_SCHEMA,
    );
    const keys = normalizeKeys(reply.keys);
    if (keys.length) return keys;
    log.warn("key extraction returned nothing usable; falling back to transcript terms");
  } catch (error) {
    if (isPreemption(error)) throw error;
    log.warn("key extraction failed; falling back to transcript terms", error);
  }
  return fallbackKeys(text);
}

/** Capitalized terms and numbers, most frequent first. */
export function fallbackKeys(transcript: string): string[] {
  const counts = new Map<string, number>();
  const midSentence = new Set<string>();
  const pattern = /\b(?:[A-Z][a-zA-Z0-9-]{2,}|\d[\d,.]*\s?(?:m|mm|kg|GB|MB|%|PHP|USD)?)\b/g;
  const sentenceStart = /(?:^|[.!?]\s+|\n)\s*$/;
  for (const match of transcript.matchAll(pattern)) {
    const term = match[0].trim();
    if (GENERIC_KEY[term.toLowerCase()]) continue;
    counts.set(term, (counts.get(term) ?? 0) + 1);
    const before = transcript.slice(Math.max(0, match.index - 2), match.index);
    if (!sentenceStart.test(before)) midSentence.add(term);
  }
  return [...counts.entries()]
    .filter(([term, count]) => count > 1 || midSentence.has(term))
    .sort((left, right) => right[1] - left[1] || (left[0] < right[0] ? -1 : 1))
    .slice(0, MAX_KEYS)
    .map(([term]) => term);
}

/* ---------- conversation titles ---------- */

export const TITLE_PROMPT =
  "Write a title for this conversation. At most 8 words. A plain noun phrase " +
  "naming the specific subject: the material, part, product, or decision. " +
  "Use the conversation's own wording. No quotes, no final period, and never " +
  "the words conversation, discussion, meeting, or chat.";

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
const TITLE_TRANSCRIPT_CHARS = 6_000;
const TITLE_MAX_TOKENS = 768;

const GENERIC_TITLE: Record<string, true> = {
  conversation: true, discussion: true, meeting: true, chat: true,
  talk: true, transcript: true, summary: true, untitled: true,
};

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
