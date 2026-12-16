import { Database } from "bun:sqlite";
import { existsSync, mkdirSync, statSync } from "node:fs";
import { dirname } from "node:path";

import { config } from "./config.ts";
import { chunkTranscript } from "./grounding.ts";
import { InferenceUnavailableError } from "./inference.ts";
import { readLines } from "./lines.ts";
import { logger } from "./log.ts";
import { findLlamaServer } from "./model-manager.ts";
import type { Entry } from "./types.ts";

const log = logger("retrieval-models");

/** Target transcript chunk size for retrieval. */
const RETRIEVAL_CHUNK_CHARS = 1_200;
const RETRIEVAL_CHUNK_OVERLAP = 160;

export interface Embedder {
  readonly name: string;
  embed(texts: string[]): Promise<number[][]>;
}

export interface IndexedChunk {
  id: number;
  conversationId: string;
  ordinal: number;
  start: number;
  end: number;
  text: string;
  context: string;
  title: string | null;
  startedAt: string | null;
}

interface LexicalHit {
  id: number;
  score: number;
}

interface VectorHit {
  id: number;
  score: number;
}

interface SyncStats {
  indexed: number;
  removed: number;
  unchanged: number;
  embedded: number;
  chunks: number;
  reflections: number;
}

interface DocumentRow {
  id: string;
  mtime_ms: number;
  size: number;
}

interface ChunkRow {
  id: number;
  conversation_id: string;
  ordinal: number;
  start_char: number;
  end_char: number;
  text: string;
  context: string;
  title: string | null;
  started_at: string | null;
}

interface ChunkForEmbeddingRow {
  id: number;
  context: string;
  text: string;
}

interface ReflectionForEmbeddingRow {
  id: number;
  question: string;
  answer: string;
}

interface VectorRow {
  id: number;
  embedding: Uint8Array;
}

interface ReflectionVectorRow {
  chunk_id: number;
  embedding: Uint8Array;
}

interface IndexedReflection {
  conversationId: string;
  sectionOrdinal: number;
  ordinal: number;
  reflectionId: string;
  kind: string;
  question: string;
  answer: string;
}

function encodeVector(vector: number[]): Uint8Array {
  const floats = new Float32Array(vector);
  return new Uint8Array(floats.buffer, floats.byteOffset, floats.byteLength);
}

function decodeVector(blob: Uint8Array): Float32Array {
  const copy = new Uint8Array(blob.byteLength);
  copy.set(blob);
  return new Float32Array(copy.buffer);
}

function vectorNorm(vector: ArrayLike<number>): number {
  let sum = 0;
  for (let index = 0; index < vector.length; index += 1) {
    const value = vector[index]!;
    sum += value * value;
  }
  return Math.sqrt(sum);
}

export function cosineSimilarity(left: ArrayLike<number>, right: ArrayLike<number>): number {
  if (left.length !== right.length || left.length === 0) return 0;
  let dot = 0;
  let leftNorm = 0;
  let rightNorm = 0;
  for (let index = 0; index < left.length; index += 1) {
    const l = left[index]!;
    const r = right[index]!;
    dot += l * r;
    leftNorm += l * l;
    rightNorm += r * r;
  }
  if (leftNorm === 0 || rightNorm === 0) return 0;
  return dot / Math.sqrt(leftNorm * rightNorm);
}

/**
 * The metadata that travels with every legacy chunk. New Conversation Book
 * notes use contextForSection instead, so each section carries its own keys
 * and transcript context.
 */
function contextForEntry(entry: Entry): string {
  const title = entry.title?.trim() || entry.themes?.[0] || entry.id;
  const date = entry.startedAt?.slice(0, 10) ?? "unknown date";
  const lines = [`Conversation: ${title} (${date})`];
  if (entry.gist.trim()) lines.push(`Gist: ${entry.gist.trim()}`);
  if (entry.topics.length) lines.push(`Topics: ${entry.topics.join(", ")}`);
  return lines.join("\n");
}

function contextForSection(
  entry: Entry,
  section: NonNullable<Entry["sections"]>[number],
): string {
  const title = entry.title?.trim() || entry.themes?.[0] || entry.id;
  const date = entry.startedAt?.slice(0, 10) ?? "unknown date";
  const lines = [
    `Conversation: ${title} (${date})`,
    `Section: ${section.id} — ${section.summary || "(no summary)"}`,
  ];
  if (section.topics.length) {
    lines.push(`Topics: ${section.topics.join(", ")}`);
  }
  if (section.keys.length) lines.push(`Keys: ${section.keys.join(", ")}`);
  if (section.aliases.length) {
    lines.push(`Aliases: ${section.aliases.join(", ")}`);
  }
  if (section.decisions.length) {
    lines.push(
      `Decisions: ${section.decisions
        .slice(0, 6)
        .map((item) => item.text)
        .join(" | ")}`,
    );
  }
  if (section.questions.length) {
    lines.push(
      `Questions: ${section.questions
        .slice(0, 6)
        .map((item) => item.text)
        .join(" | ")}`,
    );
  }
  return lines.join("\n");
}

function chunksForEntry(entry: Entry): IndexedChunk[] {
  if (entry.sections?.length) {
    return entry.sections
      .filter((section) => section.transcript.trim())
      .map((section, index) => ({
        id: 0,
        conversationId: entry.id,
        ordinal: index,
        start: section.startChar,
        end: section.endChar,
        text: section.transcript,
        context: contextForSection(entry, section),
        title: entry.title,
        startedAt: entry.startedAt,
      }));
  }
  const context = contextForEntry(entry);
  return chunkTranscript(
    entry.transcript,
    RETRIEVAL_CHUNK_CHARS,
    RETRIEVAL_CHUNK_OVERLAP,
  ).map((chunk, index) => ({
    id: 0,
    conversationId: entry.id,
    ordinal: chunk.index ?? index,
    start: chunk.start,
    end: chunk.end,
    text: chunk.text,
    context,
    title: entry.title,
    startedAt: entry.startedAt,
  }));
}

function reflectionsForEntry(entry: Entry): IndexedReflection[] {
  if (!entry.sections?.length) return [];
  const out: IndexedReflection[] = [];
  let sectionOrdinal = 0;
  for (const section of entry.sections) {
    if (!section.transcript.trim()) continue;
    let ordinal = 0;
    for (const reflection of section.reflections ?? []) {
      if (!reflection.question.trim() || !reflection.answer.trim()) continue;
      out.push({
        conversationId: entry.id,
        sectionOrdinal,
        ordinal,
        reflectionId: reflection.id,
        kind: reflection.kind,
        question: reflection.question,
        answer: reflection.answer,
      });
      ordinal += 1;
    }
    sectionOrdinal += 1;
  }
  return out;
}

const SCHEMA = `
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
PRAGMA synchronous = NORMAL;

CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY,
  path TEXT NOT NULL,
  mtime_ms REAL NOT NULL,
  size INTEGER NOT NULL,
  title TEXT,
  started_at TEXT
);

CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  conversation_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ordinal INTEGER NOT NULL,
  start_char INTEGER NOT NULL,
  end_char INTEGER NOT NULL,
  text TEXT NOT NULL,
  context TEXT NOT NULL,
  embedding BLOB,
  embedding_model TEXT NOT NULL DEFAULT '',
  UNIQUE(conversation_id, ordinal)
);

CREATE INDEX IF NOT EXISTS chunks_conversation_idx
  ON chunks(conversation_id);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  context,
  text,
  content='chunks',
  content_rowid='id',
  tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, context, text)
  VALUES (new.id, new.context, new.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, context, text)
  VALUES ('delete', old.id, old.context, old.text);
END;

CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, context, text)
  VALUES ('delete', old.id, old.context, old.text);
  INSERT INTO chunks_fts(rowid, context, text)
  VALUES (new.id, new.context, new.text);
END;

CREATE TABLE IF NOT EXISTS reflections (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
  conversation_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ordinal INTEGER NOT NULL,
  reflection_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  question TEXT NOT NULL,
  answer TEXT NOT NULL,
  embedding BLOB,
  embedding_model TEXT NOT NULL DEFAULT '',
  UNIQUE(chunk_id, ordinal)
);

CREATE INDEX IF NOT EXISTS reflections_chunk_idx
  ON reflections(chunk_id);

CREATE INDEX IF NOT EXISTS reflections_conversation_idx
  ON reflections(conversation_id);

CREATE VIRTUAL TABLE IF NOT EXISTS reflections_fts USING fts5(
  question,
  answer,
  content='reflections',
  content_rowid='id',
  tokenize='porter unicode61'
);

CREATE TRIGGER IF NOT EXISTS reflections_ai AFTER INSERT ON reflections BEGIN
  INSERT INTO reflections_fts(rowid, question, answer)
  VALUES (new.id, new.question, new.answer);
END;

CREATE TRIGGER IF NOT EXISTS reflections_ad AFTER DELETE ON reflections BEGIN
  INSERT INTO reflections_fts(reflections_fts, rowid, question, answer)
  VALUES ('delete', old.id, old.question, old.answer);
END;

CREATE TRIGGER IF NOT EXISTS reflections_au
AFTER UPDATE OF question, answer ON reflections BEGIN
  INSERT INTO reflections_fts(reflections_fts, rowid, question, answer)
  VALUES ('delete', old.id, old.question, old.answer);
  INSERT INTO reflections_fts(rowid, question, answer)
  VALUES (new.id, new.question, new.answer);
END;
`;

const FTS_STOPWORDS: Record<string, true> = {
  the: true, and: true, for: true, that: true, this: true, with: true,
  what: true, when: true, where: true, which: true, who: true, how: true,
  did: true, does: true, was: true, were: true, are: true, is: true,
  you: true, your: true, our: true, about: true, into: true, over: true,
  from: true, can: true, could: true, would: true, should: true, have: true,
  has: true, had: true, not: true, but: true, all: true, any: true, say: true,
  said: true, tell: true, me: true, there: true, been: true, also: true,
  they: true, them: true, their: true, then: true, than: true, will: true,
  just: true, like: true, know: true, think: true, going: true, really: true,
  actually: true, okay: true, yeah: true, people: true, person: true,
  thing: true, things: true, time: true, day: true, today: true, we: true,
  on: true, in: true, to: true, of: true, a: true, an: true, it: true,
  be: true, as: true, at: true, by: true, or: true, if: true, do: true,
  my: true, i: true, he: true, she: true, his: true, her: true, its: true,
  us: true, use: true, used: true,
  discuss: true, discussed: true, discussing: true, talk: true, talked: true,
  talking: true, mention: true, mentioned: true, mentioning: true,
  conversation: true, conversations: true,
};

function normalizeFtsTokens(value: string): string[] {
  return (value.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []).filter(
    (token) => token.length > 1 && !FTS_STOPWORDS[token],
  );
}

function editDistance(left: string, right: string, limit: number): number {
  if (Math.abs(left.length - right.length) > limit) return limit + 1;
  let previous = Array.from({ length: right.length + 1 }, (_, index) => index);
  for (let leftIndex = 1; leftIndex <= left.length; leftIndex += 1) {
    const current = [leftIndex];
    let rowMinimum = leftIndex;
    for (let rightIndex = 1; rightIndex <= right.length; rightIndex += 1) {
      const value = Math.min(
        previous[rightIndex]! + 1,
        current[rightIndex - 1]! + 1,
        previous[rightIndex - 1]! + (left[leftIndex - 1] === right[rightIndex - 1] ? 0 : 1),
      );
      current.push(value);
      if (value < rowMinimum) rowMinimum = value;
    }
    if (rowMinimum > limit) return limit + 1;
    previous = current;
  }
  return previous[right.length]!;
}

/**
 * Build a safe FTS5 query from plain search terms. Each term is quoted so a
 * user cannot inject FTS operators, and multi-word terms are searched both as
 * a phrase and as individual tokens. Common question words are omitted so the
 * ranked candidates reflect content rather than the word "we".
 */
export function buildFtsQuery(terms: string[]): string {
  const pieces: string[] = [];
  const seen = new Set<string>();
  const add = (piece: string): void => {
    if (seen.has(piece)) return;
    seen.add(piece);
    pieces.push(piece);
  };
  for (const term of terms) {
    const tokens = normalizeFtsTokens(term);
    if (!tokens.length) continue;
    if (tokens.length > 1) add(`"${tokens.join(" ")}"`);
    for (const token of tokens) add(`"${token}"`);
    if (pieces.length >= 32) break;
  }
  return pieces.slice(0, 32).join(" OR ");
}

export class RetrievalIndex {
  private readonly db: Database;
  private closed = false;
  private vocabulary: Map<string, number> | null = null;

  constructor(path: string) {
    mkdirSync(dirname(path), { recursive: true });
    this.db = new Database(path);
    this.db.exec(SCHEMA);
  }

  close(): void {
    if (this.closed) return;
    this.closed = true;
    this.db.close();
  }

  private deleteConversation(id: string): void {
    this.db.query("DELETE FROM reflections WHERE conversation_id = ?").run(id);
    this.db.query("DELETE FROM chunks WHERE conversation_id = ?").run(id);
    this.db.query("DELETE FROM documents WHERE id = ?").run(id);
  }

  private chunkCountFor(id: string): number {
    const row = this.db
      .query("SELECT COUNT(*) AS count FROM chunks WHERE conversation_id = ?")
      .get(id) as { count: number } | null;
    return row?.count ?? 0;
  }

  async sync(
    entries: Array<{ path: string; entry: Entry }>,
    embedder: Embedder | null,
  ): Promise<SyncStats> {
    const existing = new Map(
      (
        this.db
          .query("SELECT id, mtime_ms, size FROM documents")
          .all() as DocumentRow[]
      ).map((row) => [row.id, row]),
    );
    const seen = new Set<string>();
    let indexed = 0;
    let removed = 0;
    let unchanged = 0;

    const upsertDocument = this.db.query(
      `INSERT INTO documents (id, path, mtime_ms, size, title, started_at)
       VALUES (?, ?, ?, ?, ?, ?)
       ON CONFLICT(id) DO UPDATE SET
         path = excluded.path,
         mtime_ms = excluded.mtime_ms,
         size = excluded.size,
         title = excluded.title,
         started_at = excluded.started_at`,
    );
    const insertChunk = this.db.query(
      `INSERT INTO chunks
         (conversation_id, ordinal, start_char, end_char, text, context)
       VALUES (?, ?, ?, ?, ?, ?)`,
    );
    const insertReflection = this.db.query(
      `INSERT INTO reflections
         (chunk_id, conversation_id, ordinal, reflection_id, kind, question, answer)
       VALUES (?, ?, ?, ?, ?, ?, ?)`,
    );

    for (const { path, entry } of entries) {
      seen.add(entry.id);
      const stat = statSync(path);
      const previous = existing.get(entry.id);
      if (
        previous &&
        previous.mtime_ms === stat.mtimeMs &&
        previous.size === stat.size &&
        this.chunkCountFor(entry.id) > 0
      ) {
        unchanged += 1;
        continue;
      }

      const chunks = chunksForEntry(entry);
      const reflections = reflectionsForEntry(entry);
      this.db.transaction(() => {
        this.deleteConversation(entry.id);
        upsertDocument.run(
          entry.id,
          path,
          stat.mtimeMs,
          stat.size,
          entry.title,
          entry.startedAt,
        );
        const chunkIds = new Map<number, number>();
        for (const chunk of chunks) {
          const result = insertChunk.run(
            chunk.conversationId,
            chunk.ordinal,
            chunk.start,
            chunk.end,
            chunk.text,
            chunk.context,
          );
          chunkIds.set(chunk.ordinal, Number(result.lastInsertRowid));
        }
        for (const reflection of reflections) {
          const chunkId = chunkIds.get(reflection.sectionOrdinal);
          if (!chunkId) continue;
          insertReflection.run(
            chunkId,
            reflection.conversationId,
            reflection.ordinal,
            reflection.reflectionId,
            reflection.kind,
            reflection.question,
            reflection.answer,
          );
        }
      })();
      indexed += 1;
    }

    for (const id of existing.keys()) {
      if (seen.has(id)) continue;
      this.db.transaction(() => this.deleteConversation(id))();
      removed += 1;
    }

    let embedded = 0;
    if (embedder) {
      const missing = this.db
        .query(
          `SELECT id, context, text
           FROM chunks
           WHERE embedding IS NULL OR embedding_model != ?
           ORDER BY id`,
        )
        .all(embedder.name) as ChunkForEmbeddingRow[];
      const batchSize = 16;
      const update = this.db.query(
        "UPDATE chunks SET embedding = ?, embedding_model = ? WHERE id = ?",
      );
      for (let offset = 0; offset < missing.length; offset += batchSize) {
        const batch = missing.slice(offset, offset + batchSize);
        const vectors = await embedder.embed(
          batch.map((chunk) => `${chunk.context}\n\n${chunk.text}`),
        );
        if (vectors.length !== batch.length) {
          throw new Error(
            `embedder returned ${vectors.length} vectors for ${batch.length} chunks`,
          );
        }
        this.db.transaction(() => {
          for (let index = 0; index < batch.length; index += 1) {
            const vector = vectors[index];
            if (!vector || !vector.length) {
              throw new Error("embedder returned an empty vector");
            }
            update.run(
              encodeVector(vector),
              embedder.name,
              batch[index]!.id,
            );
          }
        })();
        embedded += batch.length;
      }

      const missingReflections = this.db
        .query(
          `SELECT id, question, answer
           FROM reflections
           WHERE embedding IS NULL OR embedding_model != ?
           ORDER BY id`,
        )
        .all(embedder.name) as ReflectionForEmbeddingRow[];
      const updateReflection = this.db.query(
        "UPDATE reflections SET embedding = ?, embedding_model = ? WHERE id = ?",
      );
      for (
        let offset = 0;
        offset < missingReflections.length;
        offset += batchSize
      ) {
        const batch = missingReflections.slice(offset, offset + batchSize);
        const vectors = await embedder.embed(
          batch.map((reflection) => `${reflection.question}\n\n${reflection.answer}`),
        );
        if (vectors.length !== batch.length) {
          throw new Error(
            `embedder returned ${vectors.length} vectors for ${batch.length} reflections`,
          );
        }
        this.db.transaction(() => {
          for (let index = 0; index < batch.length; index += 1) {
            const vector = vectors[index];
            if (!vector || !vector.length) {
              throw new Error("embedder returned an empty vector");
            }
            updateReflection.run(
              encodeVector(vector),
              embedder.name,
              batch[index]!.id,
            );
          }
        })();
        embedded += batch.length;
      }
    }

    if (indexed || removed) this.vocabulary = null;

    return {
      indexed,
      removed,
      unchanged,
      embedded,
      chunks: this.chunkCount(),
      reflections: this.reflectionCount(),
    };
  }

  /**
   * Correct unknown question words against the indexed text. This catches
   * speech-to-text near-misses ("revits" -> "rivets") that lexical FTS cannot
   * match and small models often reinterpret as invented names.
   */
  suggestCorrections(question: string): string[] {
    if (!this.vocabulary) {
      const counts = new Map<string, number>();
      const rows = this.db
        .query("SELECT text, context FROM chunks")
        .all() as Array<{ text: string; context: string }>;
      for (const row of rows) {
        for (const token of (row.text + " " + row.context).toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []) {
          if (token.length > 2) counts.set(token, (counts.get(token) ?? 0) + 1);
        }
      }
      const reflectionRows = this.db
        .query("SELECT question, answer FROM reflections")
        .all() as Array<{ question: string; answer: string }>;
      for (const row of reflectionRows) {
        for (const token of `${row.question} ${row.answer}`
          .toLowerCase()
          .match(/[\p{L}\p{N}]+/gu) ?? []) {
          if (token.length > 2) counts.set(token, (counts.get(token) ?? 0) + 1);
        }
      }
      this.vocabulary = counts;
    }
    const suggestions = new Set<string>();
    for (const token of question.toLowerCase().match(/[\p{L}\p{N}]+/gu) ?? []) {
      if (token.length < 4 || FTS_STOPWORDS[token] || this.vocabulary.has(token)) {
        continue;
      }
      const limit = token.length >= 6 ? 2 : 1;
      let best: { word: string; count: number; distance: number } | null = null;
      for (const [word, count] of this.vocabulary) {
        if (Math.abs(word.length - token.length) > limit) continue;
        const distance = editDistance(token, word, limit);
        if (distance > limit) continue;
        if (
          !best ||
          distance < best.distance ||
          (distance === best.distance && count > best.count) ||
          (distance === best.distance && count === best.count && word < best.word)
        ) {
          best = { word, count, distance };
        }
      }
      if (best && (best.distance <= 1 || best.count >= 2)) {
        suggestions.add(best.word);
      }
    }
    return [...suggestions];
  }

  chunkCount(): number {
    const row = this.db
      .query("SELECT COUNT(*) AS count FROM chunks")
      .get() as { count: number } | null;
    return row?.count ?? 0;
  }

  documentCount(): number {
    const row = this.db
      .query("SELECT COUNT(*) AS count FROM documents")
      .get() as { count: number } | null;
    return row?.count ?? 0;
  }

  reflectionCount(): number {
    const row = this.db
      .query("SELECT COUNT(*) AS count FROM reflections")
      .get() as { count: number } | null;
    return row?.count ?? 0;
  }

  searchLexical(terms: string[], limit = 50): LexicalHit[] {
    const ftsQuery = buildFtsQuery(terms);
    if (!ftsQuery) return [];
    try {
      return this.db
        .query(
          `SELECT rowid AS id, bm25(chunks_fts, 2.0, 1.0) AS score
           FROM chunks_fts
           WHERE chunks_fts MATCH ?
           ORDER BY score
           LIMIT ?`,
        )
        .all(ftsQuery, limit) as LexicalHit[];
    } catch {
      // Malformed query after sanitisation should not break the whole answer.
      return [];
    }
  }

  searchVector(query: number[], limit = 50): VectorHit[] {
    if (!query.length) return [];
    const queryNorm = vectorNorm(query);
    if (queryNorm === 0) return [];
    const rows = this.db
      .query("SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL")
      .all() as VectorRow[];
    const hits: VectorHit[] = [];
    for (const row of rows) {
      const vector = decodeVector(row.embedding);
      if (vector.length !== query.length) continue;
      hits.push({ id: row.id, score: cosineSimilarity(query, vector) });
    }
    hits.sort((left, right) => right.score - left.score || left.id - right.id);
    return hits.slice(0, limit);
  }

  searchReflectionLexical(terms: string[], limit = 50): LexicalHit[] {
    const ftsQuery = buildFtsQuery(terms);
    if (!ftsQuery) return [];
    try {
      return this.db
        .query(
          `SELECT r.chunk_id AS id, bm25(reflections_fts, 2.0, 1.0) AS score
           FROM reflections_fts
           JOIN reflections r ON r.id = reflections_fts.rowid
           WHERE reflections_fts MATCH ?
           ORDER BY score
           LIMIT ?`,
        )
        .all(ftsQuery, limit) as LexicalHit[];
    } catch {
      return [];
    }
  }

  searchReflectionVector(query: number[], limit = 50): VectorHit[] {
    if (!query.length) return [];
    const queryNorm = vectorNorm(query);
    if (queryNorm === 0) return [];
    const rows = this.db
      .query(
        `SELECT chunk_id, embedding
         FROM reflections
         WHERE embedding IS NOT NULL`,
      )
      .all() as ReflectionVectorRow[];
    const hits: VectorHit[] = [];
    for (const row of rows) {
      const vector = decodeVector(row.embedding);
      if (vector.length !== query.length) continue;
      hits.push({
        id: row.chunk_id,
        score: cosineSimilarity(query, vector),
      });
    }
    hits.sort((left, right) => right.score - left.score || left.id - right.id);
    return hits.slice(0, limit);
  }

  private static mapChunk(row: ChunkRow): IndexedChunk {
    return {
      id: row.id,
      conversationId: row.conversation_id,
      ordinal: row.ordinal,
      start: row.start_char,
      end: row.end_char,
      text: row.text,
      context: row.context,
      title: row.title,
      startedAt: row.started_at,
    };
  }

  getChunks(ids: number[]): IndexedChunk[] {
    if (!ids.length) return [];
    const placeholders = ids.map(() => "?").join(",");
    const rows = this.db
      .query(
        `SELECT c.id, c.conversation_id, c.ordinal, c.start_char, c.end_char,
                c.text, c.context, d.title, d.started_at
         FROM chunks c
         JOIN documents d ON d.id = c.conversation_id
         WHERE c.id IN (${placeholders})`,
      )
      .all(...ids) as ChunkRow[];
    const byId = new Map(
      rows.map((row) => [row.id, RetrievalIndex.mapChunk(row)]),
    );
    return ids
      .map((id) => byId.get(id))
      .filter((chunk): chunk is IndexedChunk => chunk !== undefined);
  }

  chunksForConversation(conversationId: string): IndexedChunk[] {
    const rows = this.db
      .query(
        `SELECT c.id, c.conversation_id, c.ordinal, c.start_char, c.end_char,
                c.text, c.context, d.title, d.started_at
         FROM chunks c
         JOIN documents d ON d.id = c.conversation_id
         WHERE c.conversation_id = ?
         ORDER BY c.ordinal`,
      )
      .all(conversationId) as ChunkRow[];
    return rows.map((row) => RetrievalIndex.mapChunk(row));
  }
}

interface EmbeddingsPayload {
  data?: Array<{ index?: number; embedding?: number[] }>;
}

/** CPU-only llama-server child for the Qwen3 embedding model. */
class EmbeddingServer {
  private child: Bun.Subprocess | null = null;
  private starting: Promise<void> | null = null;

  constructor(
    private readonly binary: string,
    private readonly model: string,
    private readonly port: number,
  ) {}

  private get origin(): string {
    return `http://127.0.0.1:${this.port}`;
  }

  private async healthy(): Promise<boolean> {
    try {
      const response = await fetch(`${this.origin}/health`, {
        signal: AbortSignal.timeout(1_000),
      });
      return response.ok;
    } catch {
      return false;
    }
  }

  private args(): string[] {
    const args = [
      this.binary,
      "-m",
      this.model,
      "-c",
      String(config.retrievalCtxSize),
      "--host",
      "127.0.0.1",
      "--port",
      String(this.port),
      "-ngl",
      "0",
    ];
    if (config.retrievalThreads > 0) {
      args.push("-t", String(config.retrievalThreads));
    }
    // Qwen3-Embedding uses the last token's hidden state, and its model card
    // recommends a larger physical batch for long chunks.
    args.push("--embeddings", "--pooling", "last", "-ub", "8192");
    return args;
  }

  async ensureStarted(): Promise<void> {
    if (await this.healthy()) return;
    if (this.starting) return this.starting;
    this.starting = this.start().finally(() => {
      this.starting = null;
    });
    return this.starting;
  }

  private async start(): Promise<void> {
    if (!existsSync(this.model)) {
      throw new InferenceUnavailableError(
        `embedding model not found: ${this.model}`,
      );
    }
    await this.stop();
    const started = performance.now();
    log.info("loading embedding model on CPU");
    const child = Bun.spawn(this.args(), {
      stdin: "ignore",
      stdout: "pipe",
      stderr: "pipe",
    });
    this.child = child;
    void child.exited.then((code) => {
      if (this.child !== child) return;
      this.child = null;
      log.warn(
        `embedding server exited (${code}); the next request restarts it`,
      );
    });
    if (child.stdout instanceof ReadableStream) {
      void readLines(child.stdout, (line) => log.debug(`llama: ${line}`));
    }
    if (child.stderr instanceof ReadableStream) {
      void readLines(child.stderr, (line) => log.debug(`llama: ${line}`));
    }

    const deadline = Date.now() + config.retrievalLoadTimeoutMs;
    while (Date.now() < deadline) {
      if (this.child !== child) {
        throw new InferenceUnavailableError(
          "embedding server exited while loading",
        );
      }
      if (await this.healthy()) {
        log.info(
          `embedding model ready in ${((performance.now() - started) / 1000).toFixed(1)} s`,
        );
        return;
      }
      await Bun.sleep(500);
    }
    await this.stop();
    throw new InferenceUnavailableError(
      `embedding server did not become healthy within ` +
        `${Math.round(config.retrievalLoadTimeoutMs / 1000)} s`,
    );
  }

  async stop(): Promise<void> {
    const child = this.child;
    this.child = null;
    if (!child) return;
    child.kill("SIGTERM");
    const timer = setTimeout(() => child.kill("SIGKILL"), 5_000);
    try {
      await child.exited;
    } catch {
      // Already gone.
    } finally {
      clearTimeout(timer);
    }
  }

  async post(path: string, body: unknown): Promise<unknown> {
    await this.ensureStarted();
    let response: Response;
    try {
      response = await fetch(`${this.origin}${path}`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
        signal: AbortSignal.timeout(config.retrievalRequestTimeoutMs),
      });
    } catch (error) {
      throw new InferenceUnavailableError(
        `${this.origin}${path}: ${error instanceof Error ? error.message : String(error)}`,
      );
    }
    if (!response.ok) {
      const detail = await response.text().catch(() => "");
      throw new InferenceUnavailableError(
        `${this.origin}${path}: HTTP ${response.status} ${detail.slice(0, 300)}`,
      );
    }
    return response.json();
  }
}

class LocalEmbeddingClient implements Embedder {
  readonly name = "Qwen3-Embedding-0.6B-Q8_0-last-v1";

  constructor(private readonly server: EmbeddingServer) {}

  async embed(texts: string[]): Promise<number[][]> {
    if (!texts.length) return [];
    const payload = (await this.server.post("/v1/embeddings", {
      model: "embedding",
      input: texts,
    })) as EmbeddingsPayload;
    const rows = payload.data ?? [];
    if (rows.length !== texts.length) {
      throw new InferenceUnavailableError(
        `embedding server returned ${rows.length} results for ${texts.length} inputs`,
      );
    }
    const sorted = [...rows].sort(
      (left, right) => (left.index ?? 0) - (right.index ?? 0),
    );
    return sorted.map((row) => {
      if (!Array.isArray(row.embedding) || !row.embedding.length) {
        throw new InferenceUnavailableError(
          "embedding server returned an empty vector",
        );
      }
      return row.embedding;
    });
  }
}

/** Owns the CPU embedding server used beside the GPU worker. */
export class LocalEmbeddingModels {
  private readonly embeddingServer: EmbeddingServer;
  readonly embedder: Embedder;

  constructor(
    binary = findLlamaServer(),
    embeddingModel = config.embeddingModel,
  ) {
    if (!binary) {
      throw new InferenceUnavailableError(
        "llama-server not found; set REPARTEE_LLAMA_SERVER",
      );
    }
    this.embeddingServer = new EmbeddingServer(
      binary,
      embeddingModel,
      config.embeddingPort,
    );
    this.embedder = new LocalEmbeddingClient(this.embeddingServer);
  }

  async warm(): Promise<void> {
    await this.embeddingServer.ensureStarted();
  }

  async close(): Promise<void> {
    await this.embeddingServer.stop();
  }
}

export function embeddingModelAvailable(): boolean {
  return findLlamaServer() !== null && existsSync(config.embeddingModel);
}


