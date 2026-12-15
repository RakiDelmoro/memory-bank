import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";

import * as knowledgeBase from "../src/knowledge-base.ts";
import {
  askTree,
  buildTree,
  formatNodes,
  type Navigator,
  type QueryProgress,
} from "../src/tree.ts";
import type { Entry } from "../src/types.ts";

const roots: string[] = [];

function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-tree-"));
  roots.push(root);
  return root;
}

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

function entry(overrides: Partial<Entry> = {}): Entry {
  return {
    id: "20261212-055739-rep01",
    device: "rep01",
    startedAt: "2026-12-12T05:57:39",
    endedAt: "2026-12-12T06:03:31",
    durationS: 352,
    language: "en",
    model: "fake",
    audio: null,
    audioBytes: null,
    status: "summarized",
    createdAt: "2026-12-12T06:04:00",
    summary: "- The septic tank is raised above the water table.\n- The slab is discussed.",
    transcript: "We raised the septic tank above the water table.",
    title: "Septic tank at 1.8m above water table",
    gist: "The tank is raised above the water table on a concrete slab.",
    topics: ["water table level", "septic tank design"],
    entities: ["1.8m", "water table", "concrete slab"],
    decisions: ["Raise the tank above the water table."],
    questions: ["Is the slab thick enough?"],
    keys: ["septic tank", "water table"],
    ...overrides,
  };
}

describe("tree index cards", () => {
  test("feeds the conversation card to the navigator instead of the summary", () => {
    const root = tempRoot();
    knowledgeBase.write(root, entry());
    const tree = buildTree(root);
    const leaf = tree.get("20261212-055739-rep01");
    expect(leaf).toBeDefined();
    expect(leaf?.label).toContain("Septic tank at 1.8m above water table");
    expect(leaf?.gist).toContain("raised above the water table");
    expect(leaf?.topics).toEqual(["water table level", "septic tank design"]);
    expect(leaf?.entities).toContain("1.8m");

    const prompt = formatNodes([leaf!]);
    expect(prompt).toContain("gist: The tank is raised");
    expect(prompt).toContain("entities: 1.8m, water table, concrete slab");
    expect(prompt).toContain("decisions: Raise the tank above the water table.");
    expect(prompt).not.toContain("The septic tank is raised above the water table.");
  });

  test("shows conversation titles on the day node", () => {
    const root = tempRoot();
    knowledgeBase.write(root, entry());
    const day = buildTree(root).get("2026-12-12")!;
    expect(day.summary).toContain("Septic tank at 1.8m above water table");
    expect(formatNodes([day])).toContain(
      "summary: Septic tank at 1.8m above water table",
    );
  });

  test("emits checking, verifying, and source progress events", async () => {
    const root = tempRoot();
    knowledgeBase.write(root, entry());
    const events: QueryProgress[] = [];
    const navigator: Navigator = {
      choose: async (_question, nodes, limit) =>
        nodes.slice(0, limit).map((node) => ({ id: node.id, reason: "test" })),
      verify: async () => ({ answers: true, reason: "test" }),
      answer: async () => "answer",
    };
    const result = await askTree("septic tank", {
      root,
      navigator,
      onProgress: (event) => events.push(event),
    });
    expect(result.hits).toHaveLength(1);
    expect(
      events.some(
        (event) =>
          event.kind === "checking" &&
          event.ids.includes("20261212-055739-rep01"),
      ),
    ).toBe(true);
    expect(
      events.some(
        (event) =>
          event.kind === "verifying" && event.id === "20261212-055739-rep01",
      ),
    ).toBe(true);
    expect(
      events.some(
        (event) =>
          event.kind === "sources" && event.ids.includes("20261212-055739-rep01"),
      ),
    ).toBe(true);
  });

  test("falls back to the summary for entries without an index card", () => {
    const root = tempRoot();
    knowledgeBase.write(
      root,
      entry({
        title: null,
        gist: "",
        topics: [],
        entities: [],
        decisions: [],
        questions: [],
        summary: "- An older entry with no card.",
      }),
    );
    const leaf = buildTree(root).get("20261212-055739-rep01")!;
    expect(leaf.label).toContain("20261212-055739-rep01");
    const prompt = formatNodes([leaf]);
    expect(prompt).toContain("summary: - An older entry with no card.");
    expect(prompt).not.toContain("gist:");
  });
});
