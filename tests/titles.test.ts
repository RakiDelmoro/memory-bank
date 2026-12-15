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
