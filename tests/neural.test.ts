import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";

import * as knowledgeBase from "../src/knowledge-base.ts";
import { neuralMap } from "../src/neural.ts";
import type { Entry } from "../src/types.ts";

const roots: string[] = [];

function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-graph-"));
  roots.push(root);
  return root;
}

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

/** One stored conversation. Ids sort into start order, so they set the order too. */
function entry(
  id: string,
  keys: string[],
  overrides: Partial<Entry> = {},
): Entry {
  return {
    id,
    device: "rep01",
    startedAt: `2026-11-28T${id.slice(9, 11)}:${id.slice(11, 13)}:00`,
    endedAt: null,
    durationS: 60,
    language: "English",
    model: "fake",
    audio: null,
    audioBytes: null,
    status: "summarized",
    createdAt: "2026-11-28T13:00:00",
    summary: "",
    transcript: "",
    title: null,
    gist: "",
    topics: [],
    entities: [],
    decisions: [],
    questions: [],
    keys,
    ...overrides,
  };
}

function store(root: string, entries: Entry[]): void {
  for (const item of entries) knowledgeBase.write(root, item);
}

describe("knowledge graph", () => {
  test("is one node per conversation and per distinct key", () => {
    const root = tempRoot();
    store(root, [
      entry("20261128-120000-a", ["Bolt", "concrete"]),
      entry("20261128-120100-b", ["Bolt", "bolt", "rebar"], { title: "Rebar" }),
    ]);

    const graph = neuralMap(root);
    const byId = new Map(graph.nodes.map((node) => [node.id, node]));

    expect([...byId.keys()].sort()).toEqual([
      "c:20261128-120000-a",
      "c:20261128-120100-b",
      "k:bolt",
      "k:concrete",
      "k:rebar",
    ]);
    // "Bolt" and "bolt" are one node, labelled with the commonest spelling.
    expect(byId.get("k:bolt")?.refs).toEqual([
      "20261128-120000-a",
      "20261128-120100-b",
    ]);
    expect(byId.get("k:bolt")?.label).toBe("Bolt");
    expect(byId.get("c:20261128-120100-b")?.label).toBe("Rebar");
    // A conversation without a title is named by when it was recorded.
    expect(byId.get("c:20261128-120000-a")?.label).toBe("2026-11-28 12:00");

    expect(graph.links).toHaveLength(4);
    for (const link of graph.links) {
      const kinds = [byId.get(link.source)?.kind, byId.get(link.target)?.kind].sort();
      expect(kinds).toEqual(["conversation", "key"]);
    }
  });

  test("clusters conversations that share enough keys and leaves the rest unfiled", () => {
    const root = tempRoot();
    store(root, [
      entry("20261128-120000-a", ["bolt", "concrete", "rebar"]),
      entry("20261128-120100-b", ["bolt", "concrete"]),
      // One shared key with each cluster is not enough, so this one stands
      // alone. Its keys are then in three clusters, which keeps "bolt" and
      // "timber" from counting as terms that describe the whole archive.
      entry("20261128-120200-c", ["bolt", "timber"]),
      entry("20261128-120300-d", ["timber", "beam"]),
      entry("20261128-120400-e", ["timber", "beam"]),
    ]);

    const graph = neuralMap(root);
    const byId = new Map(graph.nodes.map((node) => [node.id, node]));

    // Equal counts, so the clusters are listed by name and each name's terms
    // are alphabetical.
    expect(graph.clusters).toEqual([
      { label: "beam / timber", count: 2 },
      { label: "bolt / concrete", count: 2 },
    ]);
    expect(byId.get("c:20261128-120000-a")?.cluster).toBe("bolt / concrete");
    expect(byId.get("c:20261128-120100-b")?.cluster).toBe("bolt / concrete");
    expect(byId.get("c:20261128-120300-d")?.cluster).toBe("beam / timber");
    expect(byId.get("c:20261128-120200-c")?.cluster).toBeNull();
  });

  test("does not tie two long key lists on two incidental terms", () => {
    const root = tempRoot();
    const left = Array.from({ length: 24 }, (_, index) => `left-${index}`);
    const twoShared = [...left.slice(0, 2), ...Array.from({ length: 22 }, (_, i) => `right-${i}`)];
    const threeShared = [...left.slice(0, 3), ...Array.from({ length: 21 }, (_, i) => `other-${i}`)];
    store(root, [
      entry("20261128-120000-a", left),
      // 2 of 46 is a Jaccard of 0.043, below the floor.
      entry("20261128-120100-b", twoShared),
      // 3 of 45 is 0.067, above it.
      entry("20261128-120200-c", threeShared),
    ]);

    const graph = neuralMap(root);
    const byId = new Map(graph.nodes.map((node) => [node.id, node]));

    expect(byId.get("c:20261128-120100-b")?.cluster).toBeNull();
    expect(byId.get("c:20261128-120000-a")?.cluster).toBe(
      byId.get("c:20261128-120200-c")?.cluster,
    );
    expect(byId.get("c:20261128-120000-a")?.cluster).not.toBeNull();
  });

  test("lays the graph out inside the unit square, the same way every time", () => {
    const root = tempRoot();
    const keys = Array.from({ length: 20 }, (_, index) => `key-${index}`);
    store(root, [
      entry("20261128-120000-a", keys),
      entry("20261128-120100-b", [...keys.slice(0, 5), "only-b"]),
      entry("20261128-120200-c", ["only-c"]),
    ]);

    const first = neuralMap(root);
    const second = neuralMap(root);

    expect(first.nodes.length).toBeGreaterThan(20);
    for (const node of first.nodes) {
      expect(Number.isFinite(node.x)).toBe(true);
      expect(Number.isFinite(node.y)).toBe(true);
      expect(node.x).toBeGreaterThanOrEqual(0);
      expect(node.x).toBeLessThanOrEqual(1);
      expect(node.y).toBeGreaterThanOrEqual(0);
      expect(node.y).toBeLessThanOrEqual(1);
    }
    // A layout that moved between requests would make the graph jump on reload.
    expect(second.nodes.map((node) => [node.x, node.y])).toEqual(
      first.nodes.map((node) => [node.x, node.y]),
    );
  });

  test("caps graph keys derived from many Conversation Book sections", () => {
    const root = tempRoot();
    const sections = Array.from({ length: 3 }, (_, sectionIndex) => ({
      id: `S0${sectionIndex + 1}`,
      startChar: 0,
      endChar: 10,
      summary: `Section ${sectionIndex + 1}`,
      topics: [],
      entities: [],
      decisions: [],
      questions: [],
      keys: Array.from(
        { length: 20 },
        (_, keyIndex) => `section-${sectionIndex}-key-${keyIndex}`,
      ),
      aliases: [],
      transcript: "transcript",
    }));
    store(root, [
      entry("20261128-120000-a", [], { sections }),
    ]);
    const graph = neuralMap(root);
    const keyNodes = graph.nodes.filter((node) => node.kind === "key");
    expect(keyNodes.length).toBeGreaterThan(0);
    expect(keyNodes.length).toBeLessThanOrEqual(24);
  });

  test("is empty for an empty archive", () => {
    expect(neuralMap(tempRoot())).toEqual({ nodes: [], links: [], clusters: [] });
  });
});
