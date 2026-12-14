import { describe, expect, test } from "bun:test";

import type { InferenceClient } from "../src/inference.ts";
import { buildIndexCard, chooseTitle } from "../src/index-card.ts";
import { extractTitle, normalizeTitle } from "../src/titles.ts";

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

  test("builds a structured index card from the recording", async () => {
    const mock = {
      askJson: async () => ({
        titles: ["Foundation stability", "West-wall foundation uplift under wind load"],
        gist: "The team decides how to anchor the west wall against wind uplift.",
        topics: ["uplift"],
        entities: ["west wall"],
        decisions: ["Use a central bolt and washer."],
        questions: ["Can the washer resist the full load?"],
      }),
    } as unknown as InferenceClient;
    const card = await buildIndexCard(
      {
        transcript: "We discussed wind uplift on the west wall and a washer.",
        summary: "- Wind uplift\n- Washer",
        keys: ["wind"],
      },
      mock,
    );
    expect(card?.title).toBe("West-wall foundation uplift under wind load");
    expect(card?.topics).toEqual(["uplift"]);
    expect(card?.entities).toEqual(["west wall"]);
    expect(card?.decisions).toEqual(["Use a central bolt and washer."]);
    expect(card?.questions).toEqual(["Can the washer resist the full load?"]);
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
