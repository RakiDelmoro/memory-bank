/**
 * The knowledge graph: every conversation, and every search key it mentions.
 *
 * A conversation sits at the centre of a fan of its keys, and a key that
 * several conversations mention sits between them. That is what lets the graph
 * show why two conversations are related, not only that they are.
 *
 * Colour is the topic cluster: conversations that mention enough of the same
 * terms. Clusters are "shared vocabulary", not "similar meaning", but the
 * signal needs no model and stays inspectable.
 */

import * as knowledgeBase from "./knowledge-base.ts";
import { layoutBrain } from "./brain-layout.ts";
import type { Entry, NeuralData, NeuralLink, NeuralNode, TopicCluster } from "./types.ts";

/** Shared keys needed before two conversations are considered related. */
const MIN_SHARED_KEYS = 2;
/**
 * Jaccard floor. Key lists run to 24 entries and phrase the same idea
 * differently ("flat bar" vs "flat bar thickness"), so the ratio is diluted:
 * measured on the archive, the clearly-related pairs scored 0.07–0.20 and the
 * unrelated ones 0.00–0.04. Shared count separates them far better, so this
 * only exists to stop two very long lists linking on two incidental terms.
 */
const MIN_JACCARD = 0.05;
/** Links per conversation, so one hub conversation cannot dominate. */
const MAX_DEGREE = 3;
/** Maximum representative keys per conversation drawn onto the graph. */
const MAX_GRAPH_KEYS = 24;
/** How many terms name a cluster. */
const CLUSTER_TERMS = 2;

function normalizeKey(key: string): string {
  return key.trim().toLowerCase();
}

/**
 * Conversation Book sections can contain hundreds of keys across 100 KB of
 * transcript. The graph needs a small, representative vocabulary: rank keys by
 * how many sections mention them, then cap each conversation.
 */
function graphKeys(entry: Entry): string[] {
  if (!entry.sections?.length) {
    return entry.keys.slice(0, MAX_GRAPH_KEYS);
  }
  const stats = new Map<
    string,
    { display: string; sections: number; first: number }
  >();
  let order = 0;
  for (const section of entry.sections) {
    const seen = new Set<string>();
    for (const key of section.keys) {
      const normalized = normalizeKey(key);
      if (!normalized || seen.has(normalized)) continue;
      seen.add(normalized);
      let item = stats.get(normalized);
      if (!item) {
        item = { display: key, sections: 0, first: order };
        order += 1;
        stats.set(normalized, item);
      }
      item.sections += 1;
    }
  }
  return [...stats.values()]
    .sort(
      (left, right) =>
        right.sections - left.sections || left.first - right.first,
    )
    .slice(0, MAX_GRAPH_KEYS)
    .map((item) => item.display);
}

/** How many normalised keys two conversations have in common. */
function sharedKeyCount(left: Set<string>, right: Set<string>): number {
  const [smaller, larger] = left.size <= right.size ? [left, right] : [right, left];
  let shared = 0;
  for (const key of smaller) if (larger.has(key)) shared += 1;
  return shared;
}

/**
 * Connected components over the conversation links. A cheap stand-in for
 * k-means: no centroid to compute, and a conversation that shares nothing with
 * any other becomes its own cluster rather than being forced into one.
 */
function components(
  ids: string[],
  links: Array<{ source: string; target: string }>,
): Map<string, number> {
  const parent = new Map<string, string>();
  for (const id of ids) parent.set(id, id);
  const find = (id: string): string => {
    let at = id;
    while (parent.get(at) !== at) at = parent.get(at)!;
    return at;
  };
  for (const { source, target } of links) {
    const left = find(source);
    const right = find(target);
    if (left !== right) parent.set(left, right);
  }
  const clusterOf = new Map<string, number>();
  const roots = new Map<string, number>();
  for (const id of ids) {
    const root = find(id);
    if (!roots.has(root)) roots.set(root, roots.size);
    clusterOf.set(id, roots.get(root)!);
  }
  return clusterOf;
}

/** What a conversation is called until it has a title: when it was recorded. */
function fallbackLabel(entry: { id: string; startedAt: string | null }): string {
  return entry.startedAt
    ? entry.startedAt.slice(0, 16).replace("T", " ")
    : entry.id;
}

/** The whole archive as a conversation–key graph, laid out once. */
export function neuralMap(root: string): NeuralData {
  const entries = knowledgeBase
    .walk(root)
    .map(({ entry }) => entry)
    .sort(
      (left, right) =>
        (left.startedAt ?? "").localeCompare(right.startedAt ?? "") ||
        left.id.localeCompare(right.id),
    );
  const keysByEntry = new Map(entries.map((entry) => [entry.id, graphKeys(entry)]));

  // One key node per normalised key, labelled with its most common spelling,
  // so "Galvolum" and "galvolum" are the same node.
  const keyIds: string[] = [];
  const keySlot = new Map<string, number>();
  const keyRefs: string[][] = [];
  const spellings = new Map<string, Map<string, number>>();
  const links: NeuralLink[] = [];
  for (const entry of entries) {
    const seen = new Set<string>();
    for (const key of keysByEntry.get(entry.id) ?? []) {
      const normalized = normalizeKey(key);
      if (!normalized || seen.has(normalized)) continue;
      seen.add(normalized);
      const forms = spellings.get(normalized) ?? new Map<string, number>();
      forms.set(key, (forms.get(key) ?? 0) + 1);
      spellings.set(normalized, forms);
      let slot = keySlot.get(normalized);
      if (slot === undefined) {
        slot = keyIds.length;
        keySlot.set(normalized, slot);
        keyIds.push(normalized);
        keyRefs.push([]);
      }
      keyRefs[slot]!.push(entry.id);
      links.push({ source: `c:${entry.id}`, target: `k:${normalized}` });
    }
  }

  // Topic clusters. A cluster of one conversation shares nothing with
  // anything, so it gets no colour.
  const keySets = entries.map(
    (entry) =>
      new Set(
        (keysByEntry.get(entry.id) ?? [])
          .map(normalizeKey)
          .filter(Boolean),
      ),
  );
  const candidates: Array<{ score: number; source: string; target: string }> = [];
  for (let i = 0; i < entries.length; i += 1) {
    for (let j = i + 1; j < entries.length; j += 1) {
      const shared = sharedKeyCount(keySets[i]!, keySets[j]!);
      if (shared < MIN_SHARED_KEYS) continue;
      const score = shared / (keySets[i]!.size + keySets[j]!.size - shared);
      if (score < MIN_JACCARD) continue;
      candidates.push({ score, source: entries[i]!.id, target: entries[j]!.id });
    }
  }
  candidates.sort((a, b) => b.score - a.score);

  const degree = new Map<string, number>();
  const ties: Array<{ source: string; target: string }> = [];
  for (const { source, target } of candidates) {
    if ((degree.get(source) ?? 0) >= MAX_DEGREE) continue;
    if ((degree.get(target) ?? 0) >= MAX_DEGREE) continue;
    ties.push({ source, target });
    degree.set(source, (degree.get(source) ?? 0) + 1);
    degree.set(target, (degree.get(target) ?? 0) + 1);
  }
  const clusterOf = components(
    entries.map((entry) => entry.id),
    ties,
  );

  const clusterKeys = new Map<number, Map<string, number>>();
  const pointCounts = new Map<number, number>();
  entries.forEach((entry, index) => {
    const cluster = clusterOf.get(entry.id) ?? 0;
    pointCounts.set(cluster, (pointCounts.get(cluster) ?? 0) + 1);
    const counter = clusterKeys.get(cluster) ?? new Map<string, number>();
    for (const key of keySets[index]!) {
      counter.set(key, (counter.get(key) ?? 0) + 1);
    }
    clusterKeys.set(cluster, counter);
  });

  // Name each cluster by the keys its members share, skipping terms that appear
  // in most clusters: those describe the archive, not the cluster.
  const documentFrequency = new Map<string, number>();
  for (const counter of clusterKeys.values()) {
    for (const key of counter.keys()) {
      documentFrequency.set(key, (documentFrequency.get(key) ?? 0) + 1);
    }
  }
  const clusterCount = Math.max(1, clusterKeys.size);
  const named = [...clusterKeys.entries()]
    .filter(([id]) => (pointCounts.get(id) ?? 0) >= 2)
    .map(([id, counter]) => {
      const terms = [...counter.entries()]
        .filter(([, occurrences]) => occurrences >= 2)
        .filter(([term]) => (documentFrequency.get(term) ?? 0) < clusterCount)
        // Most frequent first; equal counts alphabetical, so the name is stable.
        .sort((left, right) => right[1] - left[1] || (left[0] < right[0] ? -1 : 1))
        .slice(0, CLUSTER_TERMS)
        .map(([term]) => term);
      return {
        id,
        label: terms.length ? terms.join(" / ") : "misc",
        count: pointCounts.get(id) ?? 0,
      };
    })
    .sort((left, right) => right.count - left.count || left.label.localeCompare(right.label));
  const clusters: TopicCluster[] = named.map(({ label, count }) => ({ label, count }));
  const clusterLabel = new Map(named.map((cluster) => [cluster.id, cluster.label]));

  const nodes: NeuralNode[] = entries.map((entry) => ({
    id: `c:${entry.id}`,
    kind: "conversation",
    label: entry.title?.trim() || fallbackLabel(entry),
    refs: [entry.id],
    cluster: clusterLabel.get(clusterOf.get(entry.id) ?? -1) ?? null,
    started_at: entry.startedAt,
    duration_s: entry.durationS,
    x: 0,
    y: 0,
  }));
  keyIds.forEach((normalized, slot) => {
    const forms = spellings.get(normalized)!;
    // Ties keep the first spelling seen.
    const label = [...forms.entries()].sort((a, b) => b[1] - a[1])[0]![0];
    nodes.push({
      id: `k:${normalized}`,
      kind: "key",
      label,
      refs: keyRefs[slot]!,
      cluster: null,
      started_at: null,
      duration_s: null,
      x: 0,
      y: 0,
    });
  });

  const positions = layoutBrain(nodes);
  for (const node of nodes) {
    const point = positions.get(node.id);
    if (!point) continue;
    node.x = point.x;
    node.y = point.y;
  }

  return { nodes, links, clusters };
}
