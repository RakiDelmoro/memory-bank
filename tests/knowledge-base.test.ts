import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";

import * as knowledgeBase from "../src/knowledge-base.ts";
import type { Entry } from "../src/types.ts";

const roots: string[] = [];

function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-kb-"));
  roots.push(root);
  return root;
}

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

function entry(overrides: Partial<Entry> = {}): Entry {
  return {
    id: "20261128-120000-rep01",
    device: "rep01",
    startedAt: "2026-11-28T12:00:00",
    endedAt: "2026-11-28T12:00:12",
    durationS: 12.5,
    language: "English",
    model: "fake",
    audio: "data/recordings/20261128-120000-rep01.wav",
    audioBytes: 1234,
    status: "summarized",
    createdAt: "2026-11-28T12:00:13",
    summary: "Visa paperwork.",
    transcript: "We discussed the visa paperwork.",
    title: null,
    gist: "",
    topics: [],
    entities: [],
    decisions: [],
    questions: [],
    keys: [],
    ...overrides,
  };
}

describe("knowledge base", () => {
  test("write and read round trip", () => {
    const root = tempRoot();
    const path = knowledgeBase.write(
      root,
      entry({
        title: "Visa paperwork",
        gist: "The speakers discuss the visa paperwork.",
        topics: ["visa", "paperwork"],
        entities: ["passport"],
        decisions: ["Submit the form."],
        questions: ["Is the photo required?"],
      }),
    );
    const read = knowledgeBase.read(path);
    expect(path).toBe(join(root, "2026-11-28", "20261128-120000-rep01.md"));
    expect(read.id).toBe("20261128-120000-rep01");
    expect(read.summary).toBe("Visa paperwork.");
    expect(read.transcript).toBe("We discussed the visa paperwork.");
    expect(read.audio).toBe("data/recordings/20261128-120000-rep01.wav");
    expect(read.title).toBe("Visa paperwork");
    expect(read.gist).toBe("The speakers discuss the visa paperwork.");
    expect(read.topics).toEqual(["visa", "paperwork"]);
    expect(read.entities).toEqual(["passport"]);
    expect(read.decisions).toEqual(["Submit the form."]);
    expect(read.questions).toEqual(["Is the photo required?"]);
  });

  test("writes and reads Conversation Book sections and navigation views", () => {
    const root = tempRoot();
    const path = knowledgeBase.write(
      root,
      entry({
        title: "Visa paperwork",
        themes: ["Visa paperwork", "Passport photo"],
        sections: [
          {
            id: "S01",
            startChar: 0,
            endChar: 27,
            summary: "The speakers discuss visa paperwork.",
            topics: ["visa", "paperwork"],
            entities: ["passport"],
            decisions: [
              {
                id: "D01",
                text: "Submit the form.",
                quote: "We submit the form.",
                startChar: 0,
                endChar: 19,
              },
            ],
            questions: [
              {
                id: "Q01",
                text: "Is the photo required?",
                quote: "Is the photo required?",
                startChar: 20,
                endChar: 27,
              },
            ],
            reflections: [
              {
                id: "R01-01",
                kind: "direct",
                question: "What must be submitted for the visa paperwork?",
                answer: "Submit the form.",
                evidence: [
                  {
                    quote: "We submit the form.",
                    startChar: 0,
                    endChar: 19,
                  },
                ],
              },
            ],
            keys: ["visa", "paperwork"],
            aliases: ["passport photo"],
            transcript: "We discussed the visa paperwork.",
          },
        ],
      }),
    );
    const raw = readFileSync(path, "utf8");
    expect(raw).toContain("schema: 4");
    expect(raw).toContain("reflection_count: 1");
    expect(raw).toContain("### Reflections");
    expect(raw).toContain("R01-01 · direct");
    expect(raw).toContain("# Conversation Map");
    expect(raw).toContain("# Key Index");
    expect(raw).toContain("# Decision Register");
    expect(raw).toContain("# Open Questions");
    expect(raw).toContain("# Sections");
    expect(raw).toContain("## S01");
    expect(raw).toContain("```text");
    expect(raw).not.toMatch(/^# Transcript$/m);

    const read = knowledgeBase.read(path);
    expect(read.title).toBe("Visa paperwork");
    expect(read.themes).toEqual(["Visa paperwork", "Passport photo"]);
    expect(read.transcript).toBe("We discussed the visa paperwork.");
    expect(read.sections).toHaveLength(1);
    expect(read.sections?.[0]?.aliases).toEqual(["passport photo"]);
    expect(read.sections?.[0]?.decisions[0]?.text).toBe("Submit the form.");
    expect(read.sections?.[0]?.decisions[0]?.startChar).toBe(0);
    expect(read.sections?.[0]?.reflections?.[0]).toEqual({
      id: "R01-01",
      kind: "direct",
      question: "What must be submitted for the visa paperwork?",
      answer: "Submit the form.",
      evidence: [
        { quote: "We submit the form.", startChar: 0, endChar: 19 },
      ],
    });
    expect(read.decisions).toEqual(["Submit the form."]);
    expect(read.questions).toEqual(["Is the photo required?"]);

    const row = knowledgeBase.get(root, "20261128-120000-rep01");
    expect(row?.themes).toEqual(["Visa paperwork", "Passport photo"]);
    expect(row?.sections).toHaveLength(1);
    expect(row?.sections?.[0]?.id).toBe("S01");
    expect(
      (row?.sections?.[0] as unknown as { transcript?: string } | undefined)
        ?.transcript,
    ).toBeUndefined();
  });

  test("reads an entry written before titles existed as untitled", () => {
    const root = tempRoot();
    const path = join(root, "2026-11-28", "20261128-120000-rep01.md");
    knowledgeBase.writeRaw(
      path,
      [
        "---",
        "id: 20261128-120000-rep01",
        "device: rep01",
        "status: summarized",
        "keys: []",
        "---",
        "",
        "# Summary",
        "",
        "Visa paperwork.",
        "",
        "# Transcript",
        "",
        "We discussed the visa paperwork.",
        "",
      ].join("\n"),
    );
    const read = knowledgeBase.read(path);
    expect(read.title).toBeNull();
    expect(read.gist).toBe("");
    expect(read.topics).toEqual([]);
    expect(read.entities).toEqual([]);
    expect(read.decisions).toEqual([]);
    expect(read.questions).toEqual([]);
  });

  test("keeps an existing file unless forced", () => {
    const root = tempRoot();
    knowledgeBase.write(root, entry({ summary: "Old summary." }));
    knowledgeBase.write(root, entry({ summary: "New summary." }));
    const kept = knowledgeBase.read(
      knowledgeBase.find(root, "20261128-120000-rep01")!,
    );
    knowledgeBase.write(root, entry({ summary: "New summary." }), true);
    const replaced = knowledgeBase.read(
      knowledgeBase.find(root, "20261128-120000-rep01")!,
    );
    expect(kept.summary).toBe("Old summary.");
    expect(replaced.summary).toBe("New summary.");
  });

  test("recent orders by start time and respects the limit", () => {
    const root = tempRoot();
    knowledgeBase.write(root, entry());
    knowledgeBase.write(
      root,
      entry({
        id: "20261129-090000-rep01",
        startedAt: "2026-11-29T09:00:00",
      }),
    );
    expect(knowledgeBase.recent(root, 1).map((row) => row.id)).toEqual([
      "20261129-090000-rep01",
    ]);
  });

  test("get returns the transcript and rejects duplicate ids", () => {
    const root = tempRoot();
    knowledgeBase.write(root, entry());
    expect(
      knowledgeBase.get(root, "20261128-120000-rep01")?.transcript,
    ).toBe("We discussed the visa paperwork.");
    expect(knowledgeBase.get(root, "missing")).toBeNull();
    expect(knowledgeBase.count(root)).toBe(1);

    const other = join(root, "2026-11-29", "20261128-120000-rep01.md");
    knowledgeBase.writeRaw(other, "not read");
    expect(() => knowledgeBase.find(root, "20261128-120000-rep01")).toThrow(
      "duplicate conversation id",
    );
  });
});
