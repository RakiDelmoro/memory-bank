import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";

import * as knowledgeBase from "../src/knowledge-base.ts";
import {
  buildFtsQuery,
  cosineSimilarity,
  RetrievalIndex,
  type Embedder,
} from "../src/retrieval-index.ts";
import {
  HybridRetriever,
  NOT_FOUND_ANSWER,
  formatRetrievedExcerpts,
  type QueryExpansion,
  type RetrievalLlm,
  type RetrievalVerification,
  type RetrievedExcerpt,
} from "../src/retrieval.ts";
import type { Entry } from "../src/types.ts";

const roots: string[] = [];

function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-retrieval-"));
  roots.push(root);
  return root;
}

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

const LIGHTING_PASSAGE =
  "All lights we're finding are too high lumens. We chose programmable LED strips " +
  "with a microcontroller, one switch per room, and two DC-DC modules.";

/** A long transcript whose useful passage is deliberately after character 6000. */
function lightingEntry(overrides: Partial<Entry> = {}): Entry {
  const transcript =
    "The septic tank pipe slope and concrete work continue. ".repeat(160) +
    LIGHTING_PASSAGE;
  return {
    id: "20261214-055213-rep01",
    device: "rep01",
    startedAt: "2026-12-14T05:52:13",
    endedAt: "2026-12-14T06:35:13",
    durationS: 2580,
    language: "en",
    model: "fake",
    audio: null,
    audioBytes: null,
    status: "summarized",
    createdAt: "2026-12-14T06:41:39",
    summary: "- Septic system decisions.\n- Programmable LED strips for lighting.",
    transcript,
    title: "11 Meter Pipe Above Ground Level",
    gist:
      "A septic system with a one percent slope, while lighting uses programmable LEDs " +
      "with one switch per room and battery storage.",
    topics: ["tank inlet depth", "LED strip programmability"],
    entities: ["11 meters"],
    decisions: [
      "Set slab directly on steel structure",
      "one switch per room for lighting",
      "Consider programmable LED strips with a microcontroller",
    ],
    questions: ["How deep can the tank be?"],
    keys: ["ground level", "11 meters", "batteries"],
    ...overrides,
  };
}

function writeEntry(root: string, entry: Entry, force = false): void {
  knowledgeBase.write(root, entry, force);
}

class FakeEmbedder implements Embedder {
  readonly name = "fake-embedder";

  async embed(texts: string[]): Promise<number[][]> {
    return texts.map((text) => {
      const lowered = text.toLowerCase();
      if (lowered.includes("lighting") || lowered.includes("led")) {
        return [1, 0, 0, 0];
      }
      return [0, 1, 0, 0];
    });
  }
}

class FakeLlm implements RetrievalLlm {
  expansion: QueryExpansion = {
    interpretation: "decision about a diffuse lighting fixture",
    terms: ["diffuser", "fixture", "lighting", "LED", "lumens"],
  };
  refinedTerms: string[] = [];
  verdict: RetrievalVerification = {
    verdict: "related",
    reason: "The excerpts discuss lighting but not a diffuse fixture decision.",
    evidence: [1],
  };
  /** If set, return firstVerdict (or unrelated) on the first verify, then this verdict. */
  retryVerdict: RetrievalVerification | null = null;
  firstVerdict: RetrievalVerification | null = null;
  answerText = "No direct decision about a diffuse fixture was found. [1]";
  verifyCalls = 0;
  refineCalls = 0;
  answerCalls = 0;
  verifyExcerpts: RetrievedExcerpt[] = [];
  answeredExcerpts: RetrievedExcerpt[] = [];

  async expand(): Promise<QueryExpansion> {
    return this.expansion;
  }

  async refine(): Promise<string[]> {
    this.refineCalls += 1;
    return this.refinedTerms;
  }

  async verify(
    _question: string,
    _expansion: QueryExpansion,
    excerpts: RetrievedExcerpt[],
  ): Promise<RetrievalVerification> {
    this.verifyCalls += 1;
    this.verifyExcerpts = excerpts;
    if (this.retryVerdict) {
      if (!this.firstPassRejected) {
        this.firstPassRejected = true;
        return (
          this.firstVerdict ?? {
            verdict: "unrelated",
            reason: "First pass missed.",
            evidence: [],
          }
        );
      }
      return this.retryVerdict;
    }
    return this.verdict;
  }

  private firstPassRejected = false;

  async answer(
    _question: string,
    _expansion: QueryExpansion,
    _verdict: RetrievalVerification,
    excerpts: RetrievedExcerpt[],
  ): Promise<string> {
    this.answerCalls += 1;
    this.answeredExcerpts = excerpts;
    return this.answerText;
  }
}

function makeRetriever(
  root: string,
  llm: FakeLlm,
  options: { embedder?: Embedder | null; index?: RetrievalIndex } = {},
): HybridRetriever {
  return new HybridRetriever({
    root,
    index: options.index ?? new RetrievalIndex(join(root, "retrieval.sqlite")),
    embedder: options.embedder === undefined ? new FakeEmbedder() : options.embedder,
    llm,
  });
}

describe("retrieval index", () => {
  test("chunks the whole transcript and retrieves a passage past 6,000 chars", async () => {
    const root = tempRoot();
    const entry = lightingEntry();
    writeEntry(root, entry);
    const index = new RetrievalIndex(join(root, "retrieval.sqlite"));
    try {
      const stats = await index.sync(knowledgeBase.walk(root), new FakeEmbedder());
      expect(stats.indexed).toBe(1);
      expect(stats.chunks).toBeGreaterThan(1);

      const lexical = index.searchLexical(
        ["lighting", "LED", "diffuse"],
        20,
      );
      const vector = index.searchVector([1, 0, 0, 0], 20);
      expect(lexical.length).toBeGreaterThan(0);
      expect(vector.length).toBeGreaterThan(0);

      const ids = [...new Set([...lexical.map((h) => h.id), ...vector.map((h) => h.id)])];
      const chunks = index.getChunks(ids);
      const passage = chunks.find((chunk) => chunk.text.includes("LED strips"));
      expect(passage).toBeDefined();
      expect(passage!.start).toBeGreaterThan(6_000);
      expect(passage!.context).toContain("LED strip programmability");
      expect(passage!.title).toBe("11 Meter Pipe Above Ground Level");

      const again = await index.sync(knowledgeBase.walk(root), new FakeEmbedder());
      expect(again.unchanged).toBe(1);
      expect(again.indexed).toBe(0);

      const changed = { ...entry, transcript: `${entry.transcript}\nA new closing note.` };
      writeEntry(root, changed, true);
      const updated = await index.sync(knowledgeBase.walk(root), new FakeEmbedder());
      expect(updated.indexed).toBe(1);
    } finally {
      index.close();
    }
  });

  test("removes conversations that vanished from the knowledge base", async () => {
    const root = tempRoot();
    const entry = lightingEntry();
    writeEntry(root, entry);
    const index = new RetrievalIndex(join(root, "retrieval.sqlite"));
    try {
      await index.sync(knowledgeBase.walk(root), new FakeEmbedder());
      expect(index.documentCount()).toBe(1);
      rmSync(knowledgeBase.find(root, entry.id)!);
      const stats = await index.sync(knowledgeBase.walk(root), new FakeEmbedder());
      expect(stats.removed).toBe(1);
      expect(index.documentCount()).toBe(0);
      expect(index.chunkCount()).toBe(0);
    } finally {
      index.close();
    }
  });

  test("indexes reflections and removes them with their conversation", async () => {
    const root = tempRoot();
    const entry = lightingEntry({
      sections: [
        {
          id: "S01",
          startChar: 0,
          endChar: 37,
          summary: "The team chose a central bolt and washer.",
          topics: ["fastening"],
          entities: ["central bolt", "washer"],
          decisions: [],
          questions: [],
          reflections: [
            {
              id: "R01-01",
              kind: "direct",
              question: "Which fastener was selected for the wall?",
              answer: "A central bolt and washer.",
              evidence: [
                {
                  quote: "The team chose a central bolt and washer.",
                  startChar: 0,
                  endChar: 45,
                },
              ],
            },
          ],
          keys: ["central bolt"],
          aliases: ["fastener"],
          transcript: "The team chose a central bolt and washer.",
        },
      ],
    });
    writeEntry(root, entry);
    const index = new RetrievalIndex(join(root, "retrieval.sqlite"));
    try {
      const stats = await index.sync(
        knowledgeBase.walk(root),
        new FakeEmbedder(),
      );
      expect(stats.reflections).toBe(1);
      expect(index.reflectionCount()).toBe(1);
      const lexical = index.searchReflectionLexical(["fastener"], 10);
      expect(lexical.length).toBeGreaterThan(0);
      const vector = index.searchReflectionVector([0, 1, 0, 0], 10);
      expect(vector.length).toBeGreaterThan(0);

      rmSync(knowledgeBase.find(root, entry.id)!);
      const removed = await index.sync(
        knowledgeBase.walk(root),
        new FakeEmbedder(),
      );
      expect(removed.reflections).toBe(0);
      expect(index.reflectionCount()).toBe(0);
    } finally {
      index.close();
    }
  });

  test("uses a reflection match to retrieve its parent section", async () => {
    const root = tempRoot();
    const entry = lightingEntry({
      sections: [
        {
          id: "S01",
          startChar: 0,
          endChar: 45,
          summary: "The team chose a central bolt and washer.",
          topics: ["fastening"],
          entities: ["central bolt", "washer"],
          decisions: [],
          questions: [],
          reflections: [
            {
              id: "R01-01",
              kind: "entity",
              question: "Which fastener was selected for the wall?",
              answer: "A central bolt and washer.",
              evidence: [
                {
                  quote: "We chose a central bolt and washer.",
                  startChar: 0,
                  endChar: 37,
                },
              ],
            },
          ],
          keys: ["central bolt"],
          aliases: [],
          transcript: "We chose a central bolt and washer.",
        },
      ],
    });
    writeEntry(root, entry);
    const llm = new FakeLlm();
    llm.verdict = {
      verdict: "direct",
      reason: "The section states the chosen fastener.",
      evidence: [1],
    };
    const retriever = makeRetriever(root, llm, { embedder: null });
    try {
      const result = await retriever.ask("Which fastener was selected for the wall?");
      expect(
        llm.verifyExcerpts.some((excerpt) =>
          excerpt.text.includes("central bolt"),
        ),
      ).toBe(true);
      expect(result.sessions).toContain(entry.id);
    } finally {
      retriever.close();
    }
  });

  test("corrects speech-to-text near-misses against indexed vocabulary", async () => {
    const root = tempRoot();
    writeEntry(
      root,
      lightingEntry({
        transcript: "We chose blind rivets for the I beam. Blind rivets replaced the screws.",
        summary: "",
        gist: "",
        topics: [],
        entities: [],
        decisions: [],
        questions: [],
        keys: [],
      }),
    );
    const index = new RetrievalIndex(join(root, "retrieval.sqlite"));
    try {
      await index.sync(knowledgeBase.walk(root), null);
      expect(index.suggestCorrections("What we talk about the revits?")).toContain("rivets");
    } finally {
      index.close();
    }
  });

  test("quotes FTS terms and computes cosine similarity", () => {
    expect(buildFtsQuery(["lighting", "diffuse fixture", 'OR "'])).toContain(
      '"lighting"',
    );
    expect(buildFtsQuery(["lighting", "diffuse fixture"])).toContain(
      '"diffuse fixture"',
    );
    expect(buildFtsQuery(["what we discuss on slab?"])).toBe('"slab"');
    expect(buildFtsQuery(["or", "(*)"])).not.toContain("OR OR");
    expect(cosineSimilarity([1, 0], [1, 0])).toBeCloseTo(1);
    expect(cosineSimilarity([1, 0], [0, 1])).toBeCloseTo(0);
  });
});

describe("hybrid retrieval", () => {
  test("sends the post-6,000-char passage to the verifier and preserves a related verdict", async () => {
    const root = tempRoot();
    writeEntry(root, lightingEntry());
    const llm = new FakeLlm();
    const retriever = makeRetriever(root, llm);
    try {
      const result = await retriever.ask("what did we decide on diffuse fixature?");
      expect(llm.verifyCalls).toBe(1);
      expect(llm.verifyExcerpts.length).toBeGreaterThan(0);
      expect(
        llm.verifyExcerpts.some((excerpt) => excerpt.text.includes("LED strips")),
      ).toBe(true);
      expect(result.verdict).toBe("related");
      expect(result.exhausted).toBe(false);
      expect(result.sessions).toContain("20261214-055213-rep01");
      expect(llm.answerCalls).toBe(1);
      expect(result.answer).toContain("No direct decision");
    } finally {
      retriever.close();
    }
  });

  test("does not call the answer model for an unrelated query", async () => {
    const root = tempRoot();
    writeEntry(root, lightingEntry());
    const llm = new FakeLlm();
    llm.verdict = { verdict: "unrelated", reason: "No matching topic.", evidence: [] };
    const retriever = makeRetriever(root, llm);
    try {
      const result = await retriever.ask("what did we decide about mars?");
      expect(result.verdict).toBe("unrelated");
      expect(result.exhausted).toBe(true);
      expect(result.sessions).toEqual([]);
      expect(result.answer).toBe(NOT_FOUND_ANSWER);
      expect(llm.answerCalls).toBe(0);
    } finally {
      retriever.close();
    }
  });

  test("returns direct answers with citations when the verifier finds evidence", async () => {
    const root = tempRoot();
    writeEntry(root, lightingEntry());
    const llm = new FakeLlm();
    llm.verdict = {
      verdict: "direct",
      reason: "The transcript states the lighting decision.",
      evidence: [1],
    };
    llm.answerText = "They chose one switch per room. [1]";
    const retriever = makeRetriever(root, llm);
    try {
      const result = await retriever.ask("what lighting did we choose?");
      expect(result.verdict).toBe("direct");
      expect(result.answer).toContain("[1]");
      expect(result.sessions).toEqual(["20261214-055213-rep01"]);
      expect(llm.answerCalls).toBe(1);
    } finally {
      retriever.close();
    }
  });

  test("falls back to lexical retrieval when embeddings are unavailable", async () => {
    const root = tempRoot();
    writeEntry(root, lightingEntry());
    const llm = new FakeLlm();
    const retriever = makeRetriever(root, llm, { embedder: null });
    try {
      const result = await retriever.ask("lighting decision");
      expect(llm.verifyCalls).toBe(1);
      expect(
        llm.verifyExcerpts.some((excerpt) => excerpt.text.includes("LED strips")),
      ).toBe(true);
      expect(result.sessions).toContain("20261214-055213-rep01");
    } finally {
      retriever.close();
    }
  });

  test("runs one evidence-guided retry when first-pass wording misses", async () => {
    const root = tempRoot();
    writeEntry(root, lightingEntry());
    const llm = new FakeLlm();
    // Wrong first-pass expansion: only medical-looking wording, no lighting.
    llm.expansion = {
      interpretation: "medical diffuse fixation",
      terms: ["diffuse fixation", "fibrosis"],
    };
    llm.refinedTerms = [
      "diffuse light fixtures",
      "lighting fixture decision",
      "LED",
    ];
    llm.retryVerdict = {
      verdict: "related",
      reason: "Lighting is discussed, but not a diffuse fixture decision.",
      evidence: [1],
    };
    const retriever = makeRetriever(root, llm);
    try {
      const result = await retriever.ask("what did we decide on diffuse fixature?");
      expect(llm.verifyCalls).toBe(2);
      expect(llm.refineCalls).toBe(1);
      expect(
        llm.verifyExcerpts.some((excerpt) => excerpt.text.includes("LED strips")),
      ).toBe(true);
      expect(result.verdict).toBe("related");
      expect(result.sessions).toContain("20261214-055213-rep01");
      expect(result.interpretation).toContain("lighting fixture decision");
    } finally {
      retriever.close();
    }
  });

  test("retries a related first pass and uses the verified merged excerpts", async () => {
    const root = tempRoot();
    writeEntry(root, lightingEntry());
    const llm = new FakeLlm();
    llm.firstVerdict = {
      verdict: "related",
      reason: "The first pass only found the topic mentioned in passing.",
      evidence: [1],
    };
    llm.refinedTerms = ["lighting fixture decision", "LED"];
    llm.retryVerdict = {
      verdict: "related",
      reason: "The lighting decision is related but not a diffuse fixture decision.",
      evidence: [1],
    };
    const retriever = makeRetriever(root, llm);
    try {
      const result = await retriever.ask("what did we decide on diffuse fixature?");
      expect(llm.refineCalls).toBe(1);
      expect(llm.verifyCalls).toBe(2);
      expect(result.verdict).toBe("related");
      expect(result.sessions).toContain("20261214-055213-rep01");
      expect(llm.answeredExcerpts.length).toBeGreaterThan(0);
      expect(
        llm.answeredExcerpts.some((excerpt) => excerpt.text.includes("LED strips")),
      ).toBe(true);
    } finally {
      retriever.close();
    }
  });

  test("formats numbered excerpts with conversation context", () => {
    const rendered = formatRetrievedExcerpts([
      {
        index: 1,
        conversationId: "20261214-055213-rep01",
        title: "11 Meter Pipe Above Ground Level",
        startedAt: "2026-12-14T05:52:13",
        context: "Conversation: 11 Meter Pipe Above Ground Level (2026-12-14)",
        text: "one switch per room",
      },
    ]);
    expect(rendered).toContain("[1]");
    expect(rendered).toContain("2026-12-14 05:52");
    expect(rendered).toContain("one switch per room");
  });
});
