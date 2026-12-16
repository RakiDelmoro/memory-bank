/**
 * Deterministic brain packing.
 *
 * Each conversation group owns an angular slice whose area is proportional to
 * its node count. Keys are seeded inside that slice with deterministic
 * blue-noise-like dart throwing, the conversation sits at the centroid of its
 * keys, and a short relaxation pass separates every node while keeping the
 * group local. No lattice is used, so the archive does not read as graph paper.
 *
 * The final pass is a hard separation pass: node pairs are pushed apart until
 * every collision radius is clear, then nodes that drifted outside the
 * silhouette are pulled back toward their home point. All randomness comes
 * from stable hashes, so a reload produces the same positions.
 */

import { nearestBrainPoint, pointInBrain } from "./brain.ts";
import type { NeuralNode } from "./types.ts";

/** Scale budgets. Any change here must be visible in a diff and in SCALING.md. */
export const MAX_NODES_DRAWN = 3000;
export const MAX_LABELS = 10;
export const MAX_LINKS_DRAWN = 900;
export const MIN_NODE_RADIUS = 3;
export const MIN_GAP = 2;
export const LAYOUT_TIME_BUDGET_MS = 1200;
export const FRAME_BUDGET_MS = 16;

/** Base collision radii in normalised brain coordinates. */
const CONVERSATION_RADIUS = 0.014;
const KEY_RADIUS = 0.006;
/** Increased padding between node edges. */
const NODE_GAP = 0.004;
/** Weak attraction; links must not collapse the graph into a pile. */
const LINK_PULL = 0.0014;
const HOME_PULL = 0.0012;
const RELAX_ITERATIONS = 110;
const FINAL_PASSES = 260;
/** Seed spacing used while dart-throwing; overlaps are still resolved later. */
const SEED_SEPARATION = 0.015;

/**
 * Interior candidates for groups whose angular slice points outside the
 * silhouette (the central fissure, or a narrow lobe). Module-load cost is one
 * pass over a 50x50 grid against the hemisphere outlines.
 */
const FALLBACK_GRID: ReadonlyArray<{ x: number; y: number }> = (() => {
  const points: Array<{ x: number; y: number }> = [];
  const step = 0.02;
  for (let y = step / 2; y < 1; y += step) {
    for (let x = step / 2; x < 1; x += step) {
      if (pointInBrain(x, y)) points.push({ x, y });
    }
  }
  return points;
})();

interface Group {
  conversation: NeuralNode;
  keys: NeuralNode[];
  cluster: string;
  angleStart: number;
  angleEnd: number;
}

interface NodeState {
  node: NeuralNode;
  group: Group;
  homeX: number;
  homeY: number;
  x: number;
  y: number;
  radius: number;
}

function hashString(value: string): number {
  let hash = 2166136261;
  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return hash >>> 0;
}

/** Mulberry32: tiny deterministic PRNG, seeded per group and node. */
function randomFor(seed: string): () => number {
  let state = hashString(seed) || 1;
  return () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let value = Math.imul(state ^ (state >>> 15), 1 | state);
    value = (value + Math.imul(value ^ (value >>> 7), 61 | value)) ^ value;
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function radiusFor(node: NeuralNode, group: Group): number {
  if (node.kind === "conversation") {
    return CONVERSATION_RADIUS + Math.min(0.004, group.keys.length * 0.00015);
  }
  return KEY_RADIUS + Math.min(0.0055, Math.max(0, node.refs.length - 1) * 0.00065);
}

function groupNodes(nodes: NeuralNode[]): Group[] {
  const groups = new Map<string, Group>();
  for (const node of nodes) {
    if (node.kind !== "conversation") continue;
    groups.set(node.id, {
      conversation: node,
      keys: [],
      cluster: node.cluster ?? node.id,
      angleStart: 0,
      angleEnd: 0,
    });
  }
  const first = groups.values().next().value as Group | undefined;
  for (const node of nodes) {
    if (node.kind !== "key") continue;
    const ref = node.refs[0] ?? "";
    const group = groups.get(`c:${ref}`) ?? first;
    if (group) group.keys.push(node);
  }
  return [...groups.values()].sort(
    (left, right) =>
      left.cluster.localeCompare(right.cluster) ||
      left.conversation.id.localeCompare(right.conversation.id),
  );
}

/** Seed points in an annular slice; the slice angle is the group's area share. */
function seedPoint(
  group: Group,
  index: number,
  existing: Array<{ x: number; y: number }>,
): { x: number; y: number } {
  const random = randomFor(`${group.cluster}\0${group.conversation.id}\0${index}`);
  let fallback: { x: number; y: number } | null = null;
  for (let attempt = 0; attempt < 70; attempt += 1) {
    const angle =
      group.angleStart +
      (group.angleEnd - group.angleStart) * (0.035 + 0.93 * random());
    const radius = 0.085 + 0.30 * Math.sqrt(random());
    const x = 0.5 + Math.cos(angle) * radius;
    const y = 0.5 + Math.sin(angle) * radius;
    if (!pointInBrain(x, y)) continue;
    fallback ??= { x, y };
    if (
      existing.every(
        (point) => Math.hypot(point.x - x, point.y - y) >= SEED_SEPARATION,
      )
    ) {
      return { x, y };
    }
  }
  // The slice may point entirely at the fissure or outside a lobe. Pick the
  // nearest interior grid point that still keeps its distance from the seeds.
  const midAngle = (group.angleStart + group.angleEnd) / 2;
  const desiredX = 0.5 + Math.cos(midAngle) * 0.22;
  const desiredY = 0.5 + Math.sin(midAngle) * 0.22;
  const candidates = FALLBACK_GRID.map((point) => ({
    point,
    distance: Math.hypot(point.x - desiredX, point.y - desiredY),
  })).sort(
    (left, right) =>
      left.distance - right.distance ||
      left.point.x - right.point.x ||
      left.point.y - right.point.y,
  );
  for (const candidate of candidates) {
    if (
      existing.every(
        (other) =>
          Math.hypot(other.x - candidate.point.x, other.y - candidate.point.y) >=
          SEED_SEPARATION,
      )
    ) {
      return candidate.point;
    }
  }
  if (fallback) return fallback;
  return nearestBrainPoint(desiredX, desiredY);
}

function inside(node: NodeState): boolean {
  return pointInBrain(node.x, node.y);
}

function pushToward(node: NodeState, x: number, y: number, amount: number): void {
  node.x += (x - node.x) * amount;
  node.y += (y - node.y) * amount;
}

/** One hard separation pass over every pair. Returns true if anything moved. */
function separate(states: NodeState[]): boolean {
  let moved = false;
  for (let leftIndex = 0; leftIndex < states.length; leftIndex += 1) {
    const left = states[leftIndex]!;
    for (let rightIndex = leftIndex + 1; rightIndex < states.length; rightIndex += 1) {
      const right = states[rightIndex]!;
      const dx = right.x - left.x;
      const dy = right.y - left.y;
      const distance = Math.hypot(dx, dy);
      const minimum = left.radius + right.radius + NODE_GAP;
      if (distance >= minimum) continue;
      const unitX = distance > 1e-9 ? dx / distance : Math.cos(hashString(left.node.id) % 628) ;
      const unitY = distance > 1e-9 ? dy / distance : Math.sin(hashString(left.node.id) % 628);
      const correction = (minimum - distance) * 0.5 + 1e-5;
      left.x -= unitX * correction;
      left.y -= unitY * correction;
      right.x += unitX * correction;
      right.y += unitY * correction;
      moved = true;
    }
  }
  for (const node of states) {
    if (inside(node)) continue;
    pushToward(node, node.homeX, node.homeY, 0.08);
    moved = true;
  }
  return moved;
}

/**
 * Pack every node inside the cortical polygon. Returns normalised positions.
 * Conversation groups get angular area proportional to their node count.
 */
export function layoutBrain(nodes: NeuralNode[]): Map<string, { x: number; y: number }> {
  const positions = new Map<string, { x: number; y: number }>();
  if (!nodes.length) return positions;

  const groups = groupNodes(nodes);
  const weights = groups.map((group) => 1 + group.keys.length);
  const totalWeight = weights.reduce((sum, value) => sum + value, 0);
  let angle = -Math.PI / 2;
  groups.forEach((group, index) => {
    const share = (weights[index]! / totalWeight) * Math.PI * 2;
    group.angleStart = angle;
    group.angleEnd = angle + share;
    angle += share;
  });

  const states: NodeState[] = [];
  const byId = new Map<string, NodeState>();
  const seeded: Array<{ x: number; y: number }> = [];

  // Seed every key in its group's slice. Dart-throwing with a stable seed
  // gives an irregular blue-noise-like start instead of a lattice.
  for (const group of groups) {
    for (const [index, key] of group.keys.entries()) {
      const point = seedPoint(group, index, seeded) ?? {
        x: 0.5 + Math.cos((group.angleStart + group.angleEnd) / 2) * 0.22,
        y: 0.5 + Math.sin((group.angleStart + group.angleEnd) / 2) * 0.22,
      };
      seeded.push({ x: point.x, y: point.y });
      const state: NodeState = {
        node: key,
        group,
        homeX: point.x,
        homeY: point.y,
        x: point.x,
        y: point.y,
        radius: radiusFor(key, group),
      };
      states.push(state);
      byId.set(key.id, state);
    }
  }

  // The conversation sits at the centroid of its keys, so the cluster has a
  // visible centre rather than a second order point.
  for (const group of groups) {
    const keyStates = group.keys
      .map((key) => byId.get(key.id))
      .filter((state): state is NodeState => Boolean(state));
    const fallbackAngle = (group.angleStart + group.angleEnd) / 2;
    const fallback = nearestBrainPoint(
      0.5 + Math.cos(fallbackAngle) * 0.21,
      0.5 + Math.sin(fallbackAngle) * 0.21,
    );
    const center = keyStates.length
      ? {
          x: keyStates.reduce((sum, state) => sum + state.x, 0) / keyStates.length,
          y: keyStates.reduce((sum, state) => sum + state.y, 0) / keyStates.length,
        }
      : fallback;
    if (!pointInBrain(center.x, center.y)) {
      const snapped = nearestBrainPoint(center.x, center.y);
      center.x = snapped.x;
      center.y = snapped.y;
    }
    const state: NodeState = {
      node: group.conversation,
      group,
      homeX: center.x,
      homeY: center.y,
      x: center.x,
      y: center.y,
      radius: radiusFor(group.conversation, group),
    };
    states.push(state);
    byId.set(group.conversation.id, state);
  }

  const conversationState = new Map<string, NodeState>();
  for (const group of groups) {
    const state = byId.get(group.conversation.id);
    if (state) conversationState.set(group.conversation.id, state);
  }

  // Gentle relaxation. Attraction is deliberately weak: the sector seeding
  // already supplies the area share, and links must not pull the base into a
  // single pile.
  for (let iteration = 0; iteration < RELAX_ITERATIONS; iteration += 1) {
    separate(states);
    for (const node of states) {
      if (node.node.kind === "key") {
        const center = conversationState.get(node.group.conversation.id);
        if (center) {
          node.x += (center.x - node.x) * LINK_PULL;
          node.y += (center.y - node.y) * LINK_PULL;
        }
      }
      node.x += (node.homeX - node.x) * HOME_PULL;
      node.y += (node.homeY - node.y) * HOME_PULL;
      if (!inside(node)) pushToward(node, node.homeX, node.homeY, 0.2);
    }
  }

  // Final hard pass. It has no attraction term, so it cannot erase the
  // separation it establishes.
  for (let pass = 0; pass < FINAL_PASSES; pass += 1) {
    if (!separate(states)) break;
  }

  for (const state of states) {
    if (!inside(state)) {
      state.x = state.homeX;
      state.y = state.homeY;
    }
  }
  // A home point can itself be inside another node; one last deterministic
  // pass restores clearance without moving anything outside the boundary.
  for (let pass = 0; pass < FINAL_PASSES; pass += 1) {
    if (!separate(states)) break;
  }
  // The last separation pass can push a node past the outline. Homes are
  // guaranteed interior points, so clamp once more before publishing.
  for (const state of states) {
    if (!inside(state)) {
      state.x = state.homeX;
      state.y = state.homeY;
    }
    state.node.x = state.x;
    state.node.y = state.y;
    positions.set(state.node.id, { x: state.x, y: state.y });
  }
  return positions;
}
