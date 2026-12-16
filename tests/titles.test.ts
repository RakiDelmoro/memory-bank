import { describe, expect, test } from "bun:test";

import type { InferenceClient } from "../src/inference.ts";
import {
  chooseTitle,
  extractNoteMetadata,
  extractTitle,
  normalizeTitle,
} from "../src/metadata.ts";

/** A model that answers with one reply, or fails. */
function client(reply: { title: string } | Error): InferenceClient {
  return {
    askJson: async () => {
      if (reply instanceof Error) throw reply;
      return reply;
    },
  } as unknown as InferenceClient;
}

describe("titles", () => {
  test("cleans a model's title", () => {
    expect(normalizeTitle('  "Mineral wool."  ')).toBe("Mineral wool");
    expect(normalizeTitle("Zinc   vs   aluminium")).toBe("Zinc vs aluminium");
    // Eight words at most.
    expect(normalizeTitle("edge formwork with C panel and a very long tail")).toBe(
      "edge formwork with C panel and a very",
    );
    // And sixty characters, cut at a word boundary.
    expect(
      normalizeTitle("electrochemical galvanization process optimization parameters"),
    ).toBe("electrochemical galvanization process optimization");
  });

  test("rejects a title that names nothing", () => {
    expect(normalizeTitle("")).toBeNull();
    expect(normalizeTitle("   ")).toBeNull();
    expect(normalizeTitle('"."')).toBeNull();
    expect(normalizeTitle("Conversation")).toBeNull();
    expect(normalizeTitle(undefined)).toBeNull();
  });

  test("prefers a title grounded in concrete recording terms", () => {
    expect(
      chooseTitle(
        ["Foundation stability", "West-wall foundation uplift under wind load"],
        {
          keys: ["wind"],
          entities: ["west wall"],
          topics: ["uplift"],
        },
      ),
    ).toBe("West-wall foundation uplift under wind load");
  });

  test("qualifies a duplicate title with an unused entity", () => {
    expect(
      chooseTitle(["Foundation stability"], {
        keys: [],
        entities: ["west wall"],
        topics: [],
        existingTitles: ["Foundation stability"],
      }),
    ).toBe("Foundation stability west wall");
  });
  test("titles a conversation from its summary", async () => {
    const title = await extractTitle(
      { summary: "- Shipping costs for rock wool.", transcript: "…" },
      client({ title: '"Rock wool shipping cost."' }),
    );
    expect(title).toBe("Rock wool shipping cost");
  });

  test("extracts grounded metadata and drops invented keys or quotes", async () => {
    const transcript =
      "We discussed wind uplift on the west wall and a washer. " +
      "The team decided to use a central bolt and washer. " +
      "Can the washer resist the full load?";
    const mock = {
      askJson: async (_messages: unknown[], _max: number, schema: { name: string }) => {
        if (schema.name === "chunk_extraction") {
          return {
            chunkSummary:
              "The team discussed wind uplift on the west wall and anchoring hardware.",
            items: [
              { kind: "key", value: "wind uplift", quote: "wind uplift on the west wall", salience: "primary" },
              { kind: "key", value: "west wall", quote: "west wall", salience: "primary" },
              { kind: "key", value: "foundation", quote: "not in the transcript", salience: "primary" },
              { kind: "key", value: "imaginary bolt", quote: "west wall", salience: "primary" },
              { kind: "entity", value: "west wall", quote: "west wall" },
              { kind: "entity", value: "central bolt", quote: "central bolt" },
              { kind: "entity", value: "washer", quote: "washer" },
              { kind: "topic", value: "uplift", quote: "wind uplift" },
              {
                kind: "decision",
                value: "Use a central bolt and washer.",
                quote: "decided to use a central bolt and washer",
              },
              {
                kind: "question",
                value: "Can the washer resist the full load?",
                quote: "Can the washer resist the full load?",
              },
              {
                kind: "fact",
                value: "Wind uplift on the west wall uses a central bolt and washer.",
                quote: "wind uplift on the west wall and a washer",
              },
            ],
          };
        }
        return {
          summary:
            "Wind uplift on the west wall was discussed; the team decided to use a central bolt and washer. " +
            "One open question is whether the washer can resist the full load.",
          gist: "The team decides how to anchor the west wall against wind uplift.",
          titles: ["Foundation stability", "West-wall wind uplift anchoring"],
          topics: ["uplift", "anchoring"],
        };
      },
    } as unknown as InferenceClient;
    const meta = await extractNoteMetadata(transcript, mock);
    expect(meta.title).toBe("West-wall wind uplift anchoring");
    expect(meta.topics).toEqual(["uplift"]);
    expect(meta.entities).toEqual(
      expect.arrayContaining(["west wall", "central bolt", "washer"]),
    );
    expect(meta.decisions).toEqual(["Use a central bolt and washer."]);
    expect(meta.questions).toEqual(["Can the washer resist the full load?"]);
    expect(meta.keys).toEqual(expect.arrayContaining(["wind uplift", "west wall"]));
    expect(meta.keys).not.toContain("foundation");
    expect(meta.keys).not.toContain("imaginary bolt");
  });

  test("retains per-section evidence, aliases, and themes", async () => {
    const transcript =
      "We discussed wind uplift on the west wall and a washer. " +
      "The team decided to use a central bolt and washer. " +
      "Can the washer resist the full load?";
    const mock = {
      askJson: async (_messages: unknown[], _max: number, schema: { name: string }) => {
        if (schema.name === "chunk_extraction") {
          return {
            chunkSummary: "Wind uplift, anchoring, and a washer are discussed.",
            aliases: ["wind uplift", "west wall anchoring"],
            items: [
              { kind: "key", value: "wind uplift", quote: "wind uplift on the west wall", salience: "primary" },
              { kind: "topic", value: "uplift", quote: "wind uplift" },
              {
                kind: "decision",
                value: "Use a central bolt and washer.",
                quote: "decided to use a central bolt and washer",
              },
              {
                kind: "question",
                value: "Can the washer resist the full load?",
                quote: "Can the washer resist the full load?",
              },
            ],
          };
        }
        return {
          summary: "Wind uplift on the west wall was discussed.",
          gist: "The team decides how to anchor the west wall.",
          titles: ["West-wall wind uplift anchoring"],
          topics: ["uplift"],
        };
      },
    } as unknown as InferenceClient;
    const meta = await extractNoteMetadata(transcript, mock);
    expect(meta.sections).toHaveLength(1);
    expect(meta.sections?.[0]?.aliases).toEqual([
      "wind uplift",
      "west wall anchoring",
    ]);
    expect(meta.sections?.[0]?.decisions[0]?.quote).toBe(
      "decided to use a central bolt and washer",
    );
    expect(meta.sections?.[0]?.decisions[0]?.startChar).toBeGreaterThanOrEqual(0);
    expect(meta.themes?.[0]).toBe("West-wall wind uplift anchoring");
    expect(meta.themes).toContain("uplift");
  });

  test("keeps grounded self-contained reflections and drops bad ones", async () => {
    const transcript =
      "We discussed wind uplift on the west wall and a washer. " +
      "The team decided to use a central bolt and washer. " +
      "Can the washer resist the full load?";
    const mock = {
      askJson: async (_messages: unknown[], _max: number, schema: { name: string }) => {
        if (schema.name === "chunk_extraction") {
          return {
            chunkSummary: "Wind uplift and anchoring are discussed.",
            aliases: ["west wall anchoring"],
            items: [],
            reflections: [
              {
                kind: "direct",
                question: "What did the team decide about anchoring the west wall?",
                answer:
                  'Use a central bolt and washer. "decided to use a central bolt and washer"',
                quotes: ["decided to use a central bolt and washer"],
              },
              {
                kind: "consolidated",
                question: "Which hardware anchors the west wall against wind uplift?",
                answer: "A central bolt and washer.",
                quotes: [
                  "wind uplift on the west wall and a washer",
                  "decided to use a central bolt and washer",
                ],
              },
              {
                kind: "direct",
                question: "What did they decide?",
                answer: "Use a central bolt and washer.",
                quotes: ["decided to use a central bolt and washer"],
              },
              {
                kind: "direct",
                question: "How many bolts were decided for the west wall?",
                answer: "Use 42 bolts and a washer.",
                quotes: ["decided to use a central bolt and washer"],
              },
              {
                kind: "entity",
                question: "What fastener holds the washer on the west wall?",
                answer:
                  "The team decided to use a central bolt and washer, not something else.",
                quotes: ["decided to use a central bolt and washer."],
              },
            ],
          };
        }
        return {
          summary: "Wind uplift on the west wall was discussed.",
          gist: "The team decides how to anchor the west wall.",
          titles: ["West-wall wind uplift anchoring"],
          topics: ["uplift"],
        };
      },
    } as unknown as InferenceClient;
    const meta = await extractNoteMetadata(transcript, mock);
    const reflections = meta.sections?.[0]?.reflections ?? [];
    expect(reflections).toHaveLength(2);
    expect(reflections[0]).toMatchObject({
      id: "R01-01",
      kind: "direct",
      question: "What did the team decide about anchoring the west wall?",
      answer: "Use a central bolt and washer.",
    });
    expect(reflections[0]?.evidence[0]?.quote).toBe(
      "decided to use a central bolt and washer",
    );
    expect(reflections[0]?.evidence[0]?.startChar).toBeGreaterThanOrEqual(0);
    expect(reflections[1]?.kind).toBe("consolidated");
    expect(reflections[1]?.evidence).toHaveLength(2);
    expect(reflections.every((item) => !/\bthey\b/i.test(item.question))).toBe(true);
  });

  test("drops pronoun noise and keyword-list summaries", async () => {
    const transcript =
      "We talk about the flat bar. It is not good. So we need an angle bar for the beam.";
    const mock = {
      askJson: async (_messages: unknown[], _max: number, schema: { name: string }) => {
        if (schema.name === "chunk_extraction") {
          return {
            chunkSummary: "flat bar, angle bar, beam",
            aliases: ["angle bar"],
            items: [
              { kind: "key", value: "We", quote: "We talk" },
              { kind: "key", value: "So", quote: "So we" },
              { kind: "key", value: "bar is", quote: "bar. It is" },
              { kind: "key", value: "angle bar", quote: "angle bar" },
              { kind: "topic", value: "We", quote: "We talk" },
              { kind: "topic", value: "beam", quote: "beam" },
              { kind: "entity", value: "We", quote: "We talk" },
              { kind: "entity", value: "angle bar", quote: "angle bar" },
            ],
          };
        }
        return {
          summary: "The flat bar is rejected for an angle bar.",
          gist: "The team chooses an angle bar for the beam.",
          titles: ["Angle bar for the beam"],
          topics: ["angle bar"],
        };
      },
    } as unknown as InferenceClient;
    const meta = await extractNoteMetadata(transcript, mock);
    expect(meta.sections?.[0]?.keys).not.toContain("We");
    expect(meta.sections?.[0]?.keys).not.toContain("So");
    expect(meta.sections?.[0]?.keys).not.toContain("bar is");
    expect(meta.sections?.[0]?.keys).toContain("angle bar");
    expect(meta.sections?.[0]?.topics).not.toContain("We");
    expect(meta.sections?.[0]?.entities).not.toContain("We");
    expect(meta.sections?.[0]?.summary).not.toBe("flat bar, angle bar, beam");
    expect(meta.sections?.[0]?.summary.length).toBeGreaterThan(10);
  });

  test("repairs or falls back when the summary invents a number", async () => {
    const transcript = "We discussed wind uplift on the west wall and a washer.";
    let reduceCalls = 0;
    const mock = {
      askJson: async (_messages: unknown[], _max: number, schema: { name: string }) => {
        if (schema.name === "chunk_extraction") {
          return {
            items: [
              { kind: "key", value: "wind uplift", quote: "wind uplift", salience: "primary" },
              { kind: "fact", value: "Wind uplift on the west wall.", quote: "wind uplift on the west wall" },
            ],
          };
        }
        reduceCalls += 1;
        return {
          summary:
            reduceCalls === 1
              ? "Wind uplift is 999 mm on the west wall."
              : "Wind uplift on the west wall was discussed.",
          gist: "Wind uplift on the west wall.",
          titles: ["West-wall wind uplift"],
          topics: ["uplift"],
        };
      },
    } as unknown as InferenceClient;
    const meta = await extractNoteMetadata(transcript, mock);
    expect(reduceCalls).toBe(2);
    expect(meta.summary).not.toContain("999");
    expect(meta.summary).toContain("west wall");
  });

  test("falls back to the transcript when there is no summary", async () => {
    let shown = "";
    const seen = {
      askJson: async (messages: Array<{ role: string; content: string }>) => {
        shown = messages.at(-1)?.content ?? "";
        return { title: "Rubber padding strip" };
      },
    } as unknown as InferenceClient;

    const title = await extractTitle(
      { summary: "  ", transcript: "The speaker looks for padding." },
      seen,
    );
    expect(title).toBe("Rubber padding strip");
    expect(shown).toBe("The speaker looks for padding.");
  });

  test("leaves a conversation untitled instead of failing when the model does", async () => {
    const entry = { summary: "Something.", transcript: "Something." };
    expect(await extractTitle(entry, client(new Error("model down")))).toBeNull();
    expect(await extractTitle(entry, client({ title: "  " }))).toBeNull();
    expect(
      await extractTitle({ summary: "", transcript: "" }, client({ title: "x" })),
    ).toBeNull();
  });
});
