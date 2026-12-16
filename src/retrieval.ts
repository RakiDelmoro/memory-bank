import { config } from "./config.ts";
import {
  InferenceClient,
  InferenceUnavailableError,
  type JsonSchema,
} from "./inference.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import { logger } from "./log.ts";
import {
  RetrievalIndex,
  type Embedder,
  type IndexedChunk,
} from "./retrieval-index.ts";
import type { AskResult } from "./types.ts";

const log = logger("retrieval");

type RetrievalVerdict = "direct" | "related" | "unrelated";

export type QueryProgress =
  | { kind: "checking"; ids: string[] }
  | { kind: "verifying"; id: string }
  | { kind: "rejected"; id: string }
  | { kind: "sources"; ids: string[] };

export interface QueryExpansion {
  interpretation: string;
  terms: string[];
}

export interface RetrievalVerification {
  verdict: RetrievalVerdict;
  reason: string;
  /** 1-based excerpt numbers supporting the verdict. */
  evidence: number[];
}

export interface RetrievedExcerpt {
  /** 1-based citation number in the model prompt. */
  index: number;
  conversationId: string;
  title: string | null;
  startedAt: string | null;
  context: string;
  text: string;
}

export interface RetrievalLlm {
  expand(question: string): Promise<QueryExpansion>;
  /** Expand from the wording clues in first-pass excerpts after a miss. */
  refine(
    question: string,
    excerpts: RetrievedExcerpt[],
  ): Promise<string[]>;
  verify(
    question: string,
    expansion: QueryExpansion,
    excerpts: RetrievedExcerpt[],
  ): Promise<RetrievalVerification>;
  answer(
    question: string,
    expansion: QueryExpansion,
    verdict: RetrievalVerification,
    excerpts: RetrievedExcerpt[],
  ): Promise<string>;
}

const QUERY_EXPANSION_PROMPT =
  "Rewrite a question for searching a personal archive of recorded conversations. " +
  "Do not answer the question. Correct likely spelling or speech-to-text mistakes in " +
  "ordinary words (for example fixature -> fixture), expand abbreviations and synonyms, " +
  "and preserve important names, numbers, and dates. Speech-to-text often swaps vowels " +
  "or drops letters in tool and material names; include the likely corrected spelling " +
  "alongside the original wording. Do not assume a medical, clinical, or highly technical " +
  "domain unless the question names one, and prefer everyday physical-object readings " +
  "over invented person names for unclear words. Return JSON with a one-sentence " +
  "interpretation and 4-12 concise search terms or phrases, including the original " +
  "wording and likely variants. Do not invent facts, names, or decisions.";

/**
 * Qwen3-Embedding is instruction-aware; the model card recommends an
 * instruction on the query side while documents are embedded as-is.
 */
const EMBEDDING_QUERY_INSTRUCTION =
  "Instruct: Given a question about a personal archive of recorded conversations, " +
  "retrieve transcript passages that answer the question.\nQuery: ";

const REFINE_PROMPT =
  "You are helping search a personal archive of recorded conversations. The question " +
  "may use an unclear word, and the first-pass memories may not answer it. Use the " +
  "question and any wording clues in the memories to list 5-12 concise search terms " +
  "for finding the actual answer elsewhere in the archive. Keep the question's subject " +
  "and topic fixed: do not replace it with a different topic mentioned in a memory. " +
  "Ignore memories that merely discuss the assistant, the knowledge base, searching, " +
  "queries, or testing the system. If the question's word is a spelling or " +
  "speech-to-text near-miss for a word that appears in the memories, treat the memory " +
  "word as the intended subject and return its spelling and synonyms. Include synonyms, " +
  "broader category words, and topic phrases for the original subject. Do not answer " +
  "the question. Return JSON with terms only.";

const VERIFY_PROMPT =
  "You classify numbered transcript memories against a question. Use the question " +
  "interpretation and search terms to understand intent, but treat the memories as the " +
  "only evidence. The original question is authoritative: interpretation and search " +
  "terms may be imperfect, so reject any memory about a different subject than the " +
  "question asks.\n" +
  "- direct: a memory states the requested answer or decision.\n" +
  "- related: a memory substantively discusses an adjacent topic or decision, but no " +
  "memory states the requested answer.\n" +
  "- unrelated: no substantive evidence.\n" +
  "A decision question is direct only when a memory states WHAT was decided. A memory " +
  "that asks the question, repeats it, discusses how to answer or test it, or " +
  "says someone asked it is meta-discussion: never direct. Memories that discuss the " +
  "assistant, the knowledge base graph, querying, or testing the system are also " +
  "meta-discussion: never direct evidence for the user's subject. The absence of a " +
  "decision is not itself a decision unless a memory explicitly states that none was " +
  "made. Treat a memory as related when it discusses options or decisions in the same " +
  "broad topic, even if it does not use the exact object name from the question or the " +
  "question has a misspelled/approximate term. A spelling or speech-to-text near-miss " +
  "for an ordinary object, tool, or material in a memory is the same subject; do not " +
  "dismiss it as a different word or name. For related, cite every memory with " +
  "substantive adjacent content, not only the closest wording. Return evidence as " +
  "1-based memory numbers; use an empty list for unrelated. Give one short reason.";

const ANSWER_PROMPT =
  "You answer questions about the user's recorded conversations using only the numbered " +
  "memories. Cite the memories you rely on as [1], [2]. When referring to a source, " +
  "write 'In memory [1]'. Do not invent details, " +
  "names, numbers, or decisions. If the question asks what was decided, distinguish an " +
  "actual decision from a topic that was merely mentioned.";

const RELATED_ANSWER_PROMPT =
  "You answer questions about the user's recorded conversations using only the numbered " +
  "memories. The verifier found that the memories discuss a related topic but do not " +
  "directly answer the question. Start by saying clearly that no direct answer or " +
  "decision was found for the question. Then list the closest related decisions or " +
  "concrete options that DO appear in the memories, even when they concern a related " +
  "topic or use different wording. Include concrete choices, components, quantities, " +
  "and tradeoffs. Do not focus only on memories that restate the question; prefer " +
  "passages containing actual decisions. Cite memories as [1], [2] or 'In memory [1]'. " +
  "Never imply the question itself was decided, and do not invent details, numbers, " +
  "or decisions.";

export const NOT_FOUND_ANSWER =
  "I could not find that in the knowledge base.";

const EXPANSION_SCHEMA: JsonSchema = {
  name: "query_expansion",
  schema: {
    type: "object",
    properties: {
      interpretation: { type: "string", maxLength: 300 },
      terms: {
        type: "array",
        maxItems: 16,
        items: { type: "string", maxLength: 80 },
      },
    },
    required: ["interpretation", "terms"],
  },
};

const REFINE_SCHEMA: JsonSchema = {
  name: "refined_query_terms",
  schema: {
    type: "object",
    properties: {
      terms: {
        type: "array",
        maxItems: 16,
        items: { type: "string", maxLength: 80 },
      },
    },
    required: ["terms"],
  },
};

const VERDICT_SCHEMA: JsonSchema = {
  name: "retrieval_verdict",
  schema: {
    type: "object",
    properties: {
      verdict: {
        type: "string",
        enum: ["direct", "related", "unrelated"],
      },
      evidence: {
        type: "array",
        maxItems: 8,
        items: { type: "integer" },
      },
      reason: { type: "string", maxLength: 240 },
    },
    required: ["verdict", "evidence", "reason"],
  },
};

interface ExpansionReply {
  interpretation?: unknown;
  terms?: unknown;
}

interface VerdictReply {
  verdict?: unknown;
  evidence?: unknown;
  reason?: unknown;
}

interface RefineReply {
  terms?: unknown;
}

function cleanString(value: unknown, maxLength: number): string {
  if (typeof value !== "string") return "";
  return value.replace(/\s+/g, " ").trim().slice(0, maxLength);
}

function cleanTerms(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of value) {
    const term = cleanString(item, 80);
    if (!term) continue;
    const key = term.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(term);
    if (out.length >= 16) break;
  }
  return out;
}

function cleanVerdict(value: unknown): RetrievalVerdict {
  return value === "direct" || value === "related" || value === "unrelated"
    ? value
    : "unrelated";
}

function cleanEvidence(value: unknown): number[] {
  if (!Array.isArray(value)) return [];
  const out: number[] = [];
  for (const item of value) {
    if (typeof item !== "number" || !Number.isInteger(item) || item < 1) continue;
    if (!out.includes(item)) out.push(item);
    if (out.length >= 8) break;
  }
  return out;
}

export function formatRetrievedExcerpts(excerpts: RetrievedExcerpt[]): string {
  return excerpts
    .map((excerpt) => {
      const when = (excerpt.startedAt ?? "").slice(0, 16).replace("T", " ");
      const header = [
        `[${excerpt.index}]`,
        when,
        excerpt.title ? `${excerpt.title}` : excerpt.conversationId,
      ]
        .filter(Boolean)
        .join(" · ");
      return `${header}\n${excerpt.context}\nTranscript:\n${excerpt.text}`;
    })
    .join("\n\n");
}

export class LlmRetrievalClient implements RetrievalLlm {
  constructor(private readonly client: InferenceClient = new InferenceClient()) {}

  async expand(question: string): Promise<QueryExpansion> {
    const reply = await this.client.askJson<ExpansionReply>(
      [
        { role: "system", content: QUERY_EXPANSION_PROMPT },
        { role: "user", content: `Question: ${question}` },
      ],
      300,
      EXPANSION_SCHEMA,
    );
    return {
      interpretation: cleanString(reply.interpretation, 300) || question,
      terms: cleanTerms(reply.terms),
    };
  }

  async refine(
    question: string,
    excerpts: RetrievedExcerpt[],
  ): Promise<string[]> {
    if (!excerpts.length) return [];
    const reply = await this.client.askJson<RefineReply>(
      [
        { role: "system", content: REFINE_PROMPT },
        {
          role: "user",
          content:
            `Question: ${question}\n\n` +
            `First-pass memories:\n${formatRetrievedExcerpts(excerpts)}`,
        },
      ],
      240,
      REFINE_SCHEMA,
    );
    return cleanTerms(reply.terms);
  }

  async verify(
    question: string,
    expansion: QueryExpansion,
    excerpts: RetrievedExcerpt[],
  ): Promise<RetrievalVerification> {
    const reply = await this.client.askJson<VerdictReply>(
      [
        { role: "system", content: VERIFY_PROMPT },
        {
          role: "user",
          content:
            `Question: ${question}\n` +
            `Interpretation: ${expansion.interpretation}\n` +
            `Search terms: ${expansion.terms.join(", ") || "(none)"}\n\n` +
            `Memories:\n${formatRetrievedExcerpts(excerpts)}`,
        },
      ],
      300,
      VERDICT_SCHEMA,
    );
    let verdict = cleanVerdict(reply.verdict);
    const reason = cleanString(reply.reason, 240);
    const evidence = cleanEvidence(reply.evidence).filter(
      (number) => number <= excerpts.length,
    );
    if (verdict === "unrelated") evidence.length = 0;
    if (verdict !== "unrelated" && !evidence.length) {
      // The schema guarantees a string, not a coherent verdict; if the model
      // forgot to cite evidence, keep the best excerpt rather than losing the
      // candidate entirely.
      verdict = excerpts.length ? verdict : "unrelated";
      if (excerpts.length) evidence.push(1);
    }
    if (!excerpts.length) verdict = "unrelated";
    return { verdict, reason, evidence };
  }

  async answer(
    question: string,
    expansion: QueryExpansion,
    verdict: RetrievalVerification,
    excerpts: RetrievedExcerpt[],
  ): Promise<string> {
    const prompt =
      verdict.verdict === "related" ? RELATED_ANSWER_PROMPT : ANSWER_PROMPT;
    const answer = await this.client.askRaw(
      [
        { role: "system", content: prompt },
        {
          role: "user",
          content:
            `Question: ${question}\n` +
            `Interpretation: ${expansion.interpretation}\n` +
            `Verifier: ${verdict.verdict} — ${verdict.reason}\n\n` +
            `Memories:\n${formatRetrievedExcerpts(excerpts)}`,
        },
      ],
      config.answerMaxTokens,
    );
    return normalizeMemoryWording(answer);
  }
}

function normalizeMemoryWording(text: string): string {
  return text
    .replace(/\bIn excerpt (\d+)/gi, "In memory $1")
    .replace(/\bexcerpts?\b/gi, (word) => {
      const plural = word.toLowerCase().endsWith("s");
      const capitalized = word[0] === word[0]?.toUpperCase();
      if (capitalized) return plural ? "Memories" : "Memory";
      return plural ? "memories" : "memory";
    });
}

function dedupeTerms(values: string[]): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const value of values) {
    const term = value.replace(/\s+/g, " ").trim();
    if (!term) continue;
    const key = term.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(term);
    if (out.length >= 24) break;
  }
  return out;
}

const MAX_EXCERPT_SOURCES = 5;
const MAX_WINDOW_CHUNKS = 3;

function buildChunkWindow(
  chunks: IndexedChunk[],
  startIndex: number,
  maxChars: number,
): string {
  let remaining = maxChars;
  let out = "";
  let previous: IndexedChunk | null = null;
  for (
    let index = startIndex;
    index < chunks.length && index < startIndex + MAX_WINDOW_CHUNKS;
    index += 1
  ) {
    const chunk = chunks[index]!;
    let piece = chunk.text.trim();
    if (!piece) continue;
    if (previous) {
      const overlap = Math.max(0, previous.end - chunk.start);
      if (overlap > 0 && overlap < piece.length) {
        piece = piece.slice(overlap).trimStart();
      }
    }
    if (!piece) continue;
    if (piece.length > remaining) {
      piece = `${piece.slice(0, Math.max(0, remaining)).trimEnd()}…`;
    }
    if (!piece) break;
    out = out ? `${out}\n${piece}` : piece;
    remaining -= piece.length + 1;
    previous = chunk;
    if (remaining <= 80) break;
  }
  return out;
}

interface HybridRetrieverOptions {
  root?: string;
  index?: RetrievalIndex;
  embedder?: Embedder | null;
  llm: RetrievalLlm;
  onWarm?: () => Promise<void>;
  onClose?: () => Promise<void>;
}

export class HybridRetriever {
  readonly root: string;
  private readonly index: RetrievalIndex;
  private readonly embedder: Embedder | null;
  private readonly llm: RetrievalLlm;
  private readonly onWarm?: () => Promise<void>;
  private readonly onClose?: () => Promise<void>;
  private syncing: Promise<void> | null = null;

  constructor(options: HybridRetrieverOptions) {
    this.root = options.root ?? config.knowledgeBaseDir;
    this.index = options.index ?? new RetrievalIndex(config.retrievalIndexPath);
    this.embedder = options.embedder ?? null;
    this.llm = options.llm;
    this.onWarm = options.onWarm;
    this.onClose = options.onClose;
  }

  close(): void {
    this.index.close();
  }

  async closeAsync(): Promise<void> {
    this.close();
    await this.onClose?.();
  }

  async ensureIndex(): Promise<void> {
    if (this.syncing) return this.syncing;
    const work = this.syncIndex().finally(() => {
      this.syncing = null;
    });
    this.syncing = work;
    return work;
  }

  private async syncIndex(): Promise<void> {
    const entries = knowledgeBase.walk(this.root);
    try {
      await this.index.sync(entries, this.embedder);
    } catch (error) {
      if (!this.embedder || !(error instanceof InferenceUnavailableError)) {
        throw error;
      }
      log.warn(
        `embedding model unavailable; continuing with lexical retrieval: ${error.message}`,
      );
      await this.index.sync(entries, null);
    }
  }

  async warm(): Promise<void> {
    await Promise.all([
      this.ensureIndex(),
      this.onWarm?.() ?? Promise.resolve(),
    ]);
  }

  private async embedQuery(text: string): Promise<number[] | null> {
    if (!this.embedder) return null;
    try {
      const vectors = await this.embedder.embed([
        `${EMBEDDING_QUERY_INSTRUCTION}${text}`,
      ]);
      return vectors[0] ?? null;
    } catch (error) {
      if (error instanceof InferenceUnavailableError) {
        log.warn(
          `query embedding unavailable; continuing with lexical retrieval: ${error.message}`,
        );
        return null;
      }
      throw error;
    }
  }

  private selectExcerpts(
    terms: string[],
    queryVector: number[] | null,
  ): RetrievedExcerpt[] {
    const lexicalHits = this.index.searchLexical(terms, 120);
    const vectorHits = queryVector
      ? this.index.searchVector(queryVector, 120)
      : [];
    const lexicalChunks = this.index.getChunks(lexicalHits.map((hit) => hit.id));
    const vectorChunks = this.index.getChunks(vectorHits.map((hit) => hit.id));
    const reflectionLexicalHits = this.index.searchReflectionLexical(terms, 120);
    const reflectionVectorHits = queryVector
      ? this.index.searchReflectionVector(queryVector, 120)
      : [];

    interface ChunkStat {
      score: number;
      firstRank: number;
      chunk: IndexedChunk;
    }
    interface ConversationStat {
      score: number;
      firstRank: number;
    }
    const chunkStats = new Map<number, ChunkStat>();
    const legacyConversationStats = new Map<string, ConversationStat>();
    const isSectionChunk = (chunk: IndexedChunk): boolean =>
      chunk.context.includes("\nSection: ");
    const add = (chunk: IndexedChunk, rank: number, weight = 1): void => {
      const increment = weight / (60 + rank + 1);
      let chunkStat = chunkStats.get(chunk.id);
      if (!chunkStat) {
        chunkStat = { score: 0, firstRank: rank, chunk };
        chunkStats.set(chunk.id, chunkStat);
      }
      chunkStat.score += increment;

      if (isSectionChunk(chunk)) return;
      let conversation = legacyConversationStats.get(chunk.conversationId);
      if (!conversation) {
        conversation = { score: 0, firstRank: rank };
        legacyConversationStats.set(chunk.conversationId, conversation);
      }
      conversation.score += increment;
    };
    for (let rank = 0; rank < lexicalChunks.length; rank += 1) {
      add(lexicalChunks[rank]!, rank);
    }
    for (let rank = 0; rank < vectorChunks.length; rank += 1) {
      add(vectorChunks[rank]!, rank);
    }
    // Reflections are pre-written questions in the user's query language.
    // One strong reflection match should be able to lift its parent section,
    // but still counts once per channel so duplicate reflections cannot stack.
    const addReflectionHits = (hits: Array<{ id: number }>): void => {
      const seen = new Set<number>();
      const ids: number[] = [];
      for (const hit of hits) {
        if (seen.has(hit.id)) continue;
        seen.add(hit.id);
        ids.push(hit.id);
      }
      const chunks = this.index.getChunks(ids);
      for (let rank = 0; rank < chunks.length; rank += 1) {
        add(chunks[rank]!, rank, 1.5);
      }
    };
    addReflectionHits(reflectionLexicalHits);
    addReflectionHits(reflectionVectorHits);

    const perExcerptBudget = Math.max(
      800,
      Math.floor(config.answerContextChars / MAX_EXCERPT_SOURCES),
    );
    const excerpts: RetrievedExcerpt[] = [];
    const pushExcerpt = (
      chunk: IndexedChunk,
      text: string,
      context = chunk.context,
    ): void => {
      excerpts.push({
        index: excerpts.length + 1,
        conversationId: chunk.conversationId,
        title: chunk.title,
        startedAt: chunk.startedAt,
        context,
        text,
      });
    };

    // Conversation Book sections are already complete, self-contained
    // retrieval units. Rank sections globally, keeping at most two sections
    // from one conversation so one long recording cannot crowd out another.
    const sectionStats = [...chunkStats.values()].filter((stat) =>
      isSectionChunk(stat.chunk),
    );
    if (sectionStats.length) {
      const conversations = new Set(
        sectionStats.map((stat) => stat.chunk.conversationId),
      );
      const perConversationCap =
        conversations.size === 1 ? MAX_EXCERPT_SOURCES : 2;
      const selectedSections = new Map<string, IndexedChunk[]>();
      let selectedCount = 0;
      const rankedSections = [...sectionStats].sort(
        (left, right) =>
          right.score - left.score ||
          left.chunk.ordinal - right.chunk.ordinal,
      );
      for (const stat of rankedSections) {
        if (selectedCount >= MAX_EXCERPT_SOURCES) break;
        const conversationId = stat.chunk.conversationId;
        const chunks = selectedSections.get(conversationId) ?? [];
        if (chunks.length >= perConversationCap) continue;
        chunks.push(stat.chunk);
        selectedSections.set(conversationId, chunks);
        selectedCount += 1;
      }

      const perConversationBudget = Math.max(
        1_200,
        Math.floor(config.answerContextChars / Math.max(1, selectedSections.size)),
      );
      for (const chunks of selectedSections.values()) {
        const first = chunks[0]!;
        const context = chunks
          .map((chunk) => chunk.context)
          .join("\n---\n");
        const remaining = perConversationBudget - context.length - 24;
        if (remaining < 160) continue;
        const raw = chunks
          .map((chunk) => chunk.text.trim())
          .join("\n\n");
        const text =
          raw.length > remaining
            ? `${raw.slice(0, remaining).trimEnd()}…`
            : raw;
        if (!text) continue;
        pushExcerpt(first, text, context);
      }
    }

    // Legacy schema-v1 chunks are 1,200 characters, so include the adjacent
    // window around the best hit to finish a decision crossed by a boundary.
    if (excerpts.length < MAX_EXCERPT_SOURCES) {
      const ordered = [...legacyConversationStats.entries()]
        .sort(
          (left, right) =>
            right[1].score - left[1].score ||
            left[1].firstRank - right[1].firstRank,
        )
        .slice(0, MAX_EXCERPT_SOURCES);
      for (const [conversationId] of ordered) {
        if (excerpts.length >= MAX_EXCERPT_SOURCES) break;
        const all = this.index
          .chunksForConversation(conversationId)
          .filter((chunk) => !isSectionChunk(chunk));
        if (!all.length) continue;
        const best = [...all].sort(
          (left, right) =>
            (chunkStats.get(right.id)?.score ?? 0) -
              (chunkStats.get(left.id)?.score ?? 0) ||
            left.ordinal - right.ordinal,
        )[0]!;
        const bestIndex = Math.max(
          0,
          all.findIndex((chunk) => chunk.id === best.id),
        );
        const startIndex =
          bestIndex === all.length - 1 && bestIndex > 0
            ? bestIndex - 1
            : bestIndex;
        const chunk = all[startIndex]!;
        const remaining = perExcerptBudget - chunk.context.length - 24;
        if (remaining < 160) continue;
        const text = buildChunkWindow(all, startIndex, remaining);
        if (!text) continue;
        pushExcerpt(chunk, text);
      }
    }

    log.debug(
      `memories: ${excerpts
        .map((excerpt) => `${excerpt.conversationId}#${excerpt.index}`)
        .join(", ")}`,
    );
    return excerpts;
  }

  async ask(
    question: string,
    onProgress?: (event: QueryProgress) => void,
  ): Promise<AskResult> {
    const trimmed = question.trim();
    if (!trimmed) {
      return {
        answer: "Ask a question about your conversations.",
        sessions: [],
        routes: [],
        considered: [],
        rejected: [],
        backtracks: 0,
        exhausted: true,
        verdict: "unrelated",
        interpretation: "",
      };
    }

    onProgress?.({ kind: "checking", ids: [] });
    await this.ensureIndex();

    let expansion: QueryExpansion;
    try {
      expansion = await this.llm.expand(trimmed);
    } catch (error) {
      if (error instanceof InferenceUnavailableError) throw error;
      log.warn("query expansion failed; continuing with the original wording");
      expansion = { interpretation: trimmed, terms: [] };
    }
    const corrections = this.index.suggestCorrections(trimmed);
    const expansionTerms = dedupeTerms([...expansion.terms, ...corrections]);
    const terms = dedupeTerms([trimmed, ...expansionTerms]);
    const correctionNote = corrections.length
      ? ` Archive spelling correction: ${corrections.join(", ")}.`
      : "";
    log.debug(
      `expanded "${trimmed}" -> "${expansion.interpretation}" terms=[${terms.join(", ")}]`,
    );

    // Embed the original question with the model's recommended query
    // instruction. A model-generated interpretation must not overwrite the
    // user's words before semantic recall.
    let activeExpansion: QueryExpansion = {
      interpretation: `${expansion.interpretation}${correctionNote}`,
      terms: expansionTerms,
    };
    let excerpts = this.selectExcerpts(
      terms,
      await this.embedQuery(trimmed),
    );
    if (!excerpts.length) {
      return {
        answer: NOT_FOUND_ANSWER,
        sessions: [],
        routes: [],
        considered: [],
        rejected: [],
        backtracks: 0,
        exhausted: true,
        verdict: "unrelated",
        interpretation: activeExpansion.interpretation,
      };
    }

    const consideredAll: string[] = [];
    const remember = (items: RetrievedExcerpt[]): string[] => {
      const ids = [...new Set(items.map((excerpt) => excerpt.conversationId))];
      for (const id of ids) {
        if (!consideredAll.includes(id)) consideredAll.push(id);
      }
      return ids;
    };

    let considered = remember(excerpts);
    onProgress?.({ kind: "checking", ids: considered });
    onProgress?.({ kind: "verifying", id: considered[0]! });

    let verification = await this.llm.verify(trimmed, activeExpansion, excerpts);
    log.info(
      `verdict=${verification.verdict} sources=${considered.join(",")} reason=${verification.reason}`,
    );

    // First-pass recall can miss an unusual word or paraphrase entirely, or
    // surface a meta-discussion that mentions the wording without answering it.
    // Use the wording clues in those excerpts to run one bounded second
    // retrieval pass, then rerank the union and verify the final excerpts.
    if (verification.verdict !== "direct") {
      let refinedTerms: string[] = [];
      try {
        refinedTerms = await this.llm.refine(trimmed, excerpts);
      } catch (error) {
        if (error instanceof InferenceUnavailableError) throw error;
        log.warn("query refinement failed; keeping the first-pass result");
      }
      if (refinedTerms.length) {
        log.debug(
          `refined miss "${trimmed}" with terms=[${refinedTerms.join(", ")}]`,
        );
        activeExpansion = {
          interpretation:
            `${activeExpansion.interpretation || trimmed} — also search: ` +
            refinedTerms.join(", "),
          terms: dedupeTerms([...expansionTerms, ...refinedTerms]),
        };
        const retryTerms = dedupeTerms([
          trimmed,
          ...expansionTerms,
          ...refinedTerms,
        ]);
        const retryExcerpts = this.selectExcerpts(
          retryTerms,
          await this.embedQuery(`${trimmed}\n${refinedTerms.join(" ")}`),
        );
        if (retryExcerpts.length) {
          const retryVerification = await this.llm.verify(
            trimmed,
            activeExpansion,
            retryExcerpts,
          );
          log.debug(
            `retry verdict=${retryVerification.verdict} sources=${retryExcerpts
              .map((excerpt) => excerpt.conversationId)
              .join(",")} reason=${retryVerification.reason}`,
          );
          if (
            retryVerification.verdict !== "unrelated" ||
            verification.verdict === "unrelated"
          ) {
            excerpts = retryExcerpts;
            considered = remember(excerpts);
            verification = retryVerification;
            onProgress?.({ kind: "checking", ids: considered });
            onProgress?.({ kind: "verifying", id: considered[0]! });
            log.info(
              `verdict=${verification.verdict} sources=${considered.join(",")} reason=${verification.reason}`,
            );
          }
        }
      }
    }

    if (verification.verdict === "unrelated") {
      onProgress?.({ kind: "rejected", id: considered[0]! });
      return {
        answer: NOT_FOUND_ANSWER,
        sessions: [],
        routes: [],
        considered: consideredAll,
        rejected: consideredAll.map((id) => ({
          id,
          reason: verification.reason || "no supporting memory",
        })),
        backtracks: 0,
        exhausted: true,
        verdict: "unrelated",
        interpretation: activeExpansion.interpretation,
      };
    }

    const evidence = verification.evidence
      .filter((number) => number >= 1 && number <= excerpts.length)
      .sort((left, right) => left - right);
    // A related answer benefits from every top window because the verifier can
    // under-cite relevant adjacent decisions. Direct answers stay tightly
    // scoped to the verifier's evidence.
    const finalExcerpts =
      verification.verdict === "related"
        ? excerpts
        : (evidence.length ? evidence : excerpts.map((e) => e.index))
            .map((number) => excerpts[number - 1]!)
            .filter((excerpt): excerpt is RetrievedExcerpt => excerpt !== undefined)
            .map((excerpt, index) => ({ ...excerpt, index: index + 1 }));
    const sessions = [
      ...new Set(finalExcerpts.map((excerpt) => excerpt.conversationId)),
    ];
    onProgress?.({ kind: "sources", ids: sessions });

    const answer = await this.llm.answer(
      trimmed,
      activeExpansion,
      {
        verdict: verification.verdict,
        reason: verification.reason,
        evidence: finalExcerpts.map((excerpt) => excerpt.index),
      },
      finalExcerpts,
    );

    return {
      answer: answer.trim() || NOT_FOUND_ANSWER,
      sessions,
      routes: sessions.map((id) => ({
        id,
        path: [id],
        reasons: [verification.reason],
      })),
      considered: consideredAll,
      rejected: consideredAll
        .filter((id) => !sessions.includes(id))
        .map((id) => ({ id, reason: verification.reason })),
      backtracks: 0,
      exhausted: false,
      verdict: verification.verdict,
      interpretation: activeExpansion.interpretation,
    };
  }
}
