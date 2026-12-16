/**
 * Knowledge-graph view.
 *
 * The graph is bipartite: a conversation, and one node per distinct search key
 * it mentions. A key that several conversations mention sits between them, so
 * the graph shows why two conversations are related, not only that they are.
 *
 * Three properties matter, because the archive grows without bound:
 *
 *   - Layout is computed once on the server, not simulated per frame.
 *   - Only nodes inside the viewport are drawn, and only names that fit.
 *   - Nothing is fetched per frame. The whole graph is one request.
 */

import type { NeuralData, NeuralNode, TopicCluster } from "../../src/types.ts";
import {
  MAX_LINKS_DRAWN,
  MAX_NODES_DRAWN,
  MIN_NODE_RADIUS,
} from "../../src/brain-layout.ts";
import {
  HEMISPHERE_OUTLINES,
  nearestBrainPoint,
  pointInBrain,
  VIEW_BRAIN_OUTLINE,
} from "../../src/brain.ts";

type ConversationEvidence = {
  id: string;
  text: string;
  quote: string;
  startChar: number | null;
  endChar: number | null;
};

type ConversationSection = {
  id: string;
  startChar: number;
  endChar: number;
  summary: string;
  topics: string[];
  entities: string[];
  decisions: ConversationEvidence[];
  questions: ConversationEvidence[];
  keys: string[];
  aliases: string[];
};

type Conversation = {
  id: string;
  device: string | null;
  started_at: string | null;
  ended_at: string | null;
  duration_s: number | null;
  language: string | null;
  model: string | null;
  audio: string | null;
  status: string;
  summary: string;
  title: string | null;
  gist: string;
  topics: string[];
  entities: string[];
  decisions: string[];
  questions: string[];
  transcript?: string;
  keys?: string[];
  themes?: string[];
  sections?: ConversationSection[];
};

type GraphNode = NeuralNode & {
  /** World-space position, in graph units. */
  wx: number;
  wy: number;
  /** World-space radius; grows with the number of links. */
  radius: number;
  /** Screen-space, recomputed each frame. */
  sx: number;
  sy: number;
  sr: number;
  visible: boolean;
  /** Fixed phase so each star twinkles on its own rhythm. */
  phase: number;
};

type GraphLink = {
  a: GraphNode;
  b: GraphNode;
  phase: number;
  weight: number;
  defaultVisible: boolean;
};

type AskResult = {
  answer: string;
  sessions: string[];
  routes: Array<{ id: string; path: string[]; reasons: string[] }>;
  considered: string[];
  rejected: Array<{ id: string; reason: string }>;
  backtracks: number;
  exhausted: boolean;
  verdict?: "direct" | "related" | "unrelated";
  interpretation?: string;
};

const WORLD = 2000;
const MIN_SCALE = 0.08;
const MAX_SCALE = 8;
/**
 * A node's size follows its links: radius is base * links^exponent in world
 * units, with one on-screen floor so a key used by a single conversation still
 * shows at fit.
 */
const NODE_SIZE_BASE = 9.5;
const NODE_SIZE_EXPONENT = 0.3;
/** Names are invisible at fit and fade in as you zoom, as in Obsidian. */
const LABEL_FADE_START = 0.55;
const LABEL_FADE_END = 1.1;
/** Viewport kept clear for the brand above and the controls below. */
const PAD_X = 90;
const PAD_TOP = 104;
const PAD_BOTTOM = 96;

// Colour marks a topic cluster and nothing else. Everything unclustered is
// neutral grey: an unfiled conversation a little lighter than a key used by
// one conversation, so the two kinds still tell apart by tone.
const CLUSTER_COLORS = ["#55e7ff", "#a78bfa", "#6ef2b5", "#ff6b9d", "#ffd166", "#9bb7ff"];
const UNFILED = "#8b929b";
const KEY_SHARED = "#f2c46d";
const KEY_SINGLE = "#4a5058";
// Whatever is not lit collapses to one near-black grey.
const DIM_NODE = "#1b2129";
const DIM_LINK = "#131920";
const LINK = "rgba(150, 160, 172, 0.11)";
const LINK_RELATED = "rgba(170, 180, 192, 0.13)";
const LINK_LIT = "rgba(224, 236, 248, 0.15)";
/** Default graph shows only the strongest fifth of the links by weight. */
const LINK_DEFAULT_FRACTION = 0.2;
/** A label farther than this from its node gets a leader line. */
const LABEL_LEADER_DISTANCE = 24;
/** Brain occupies about this share of the free viewport height. */
const BRAIN_VIEW_SHARE = 0.87;
const SERIF = '"Iowan Old Style", "Palatino Linotype", Palatino, Georgia, "Times New Roman", serif';
const MONO = 'ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace';
const REDUCED_MOTION =
  typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
const startedAt = performance.now();

const $ = <T extends HTMLElement>(id: string): T =>
  document.getElementById(id) as T;

const canvas = $<HTMLCanvasElement>("graph");
const ctx = canvas.getContext("2d")!;
/**
 * Brain (#2), freesvg.org / publicdomainvectors.org, CC0 1.0.
 * The source is a top-view brain line drawing (two hemispheres and folds).
 * It is tinted into the graph's cyan line language at runtime.
 */
const brainArt = new Image();
let brainTint: HTMLCanvasElement | null = null;
let brainGlow: HTMLCanvasElement | null = null;
brainArt.onload = () => {
  const layer = document.createElement("canvas");
  layer.width = brainArt.naturalWidth;
  layer.height = brainArt.naturalHeight;
  const target = layer.getContext("2d")!;
  target.drawImage(brainArt, 0, 0);
  const image = target.getImageData(0, 0, layer.width, layer.height);
  const data = image.data;
  for (let index = 0; index < data.length; index += 4) {
    const alpha = data[index + 3]! / 255;
    const luminance = (data[index]! + data[index + 1]! + data[index + 2]!) / 3;
    const ink = Math.max(0, 1 - luminance / 255);
    data[index] = 95;
    data[index + 1] = 230;
    data[index + 2] = 255;
    data[index + 3] = Math.round(255 * alpha * ink * 0.95);
  }
  target.putImageData(image, 0, 0);
  const glow = document.createElement("canvas");
  glow.width = layer.width;
  glow.height = layer.height;
  const glowCtx = glow.getContext("2d")!;
  glowCtx.filter = "blur(9px)";
  glowCtx.drawImage(layer, 0, 0);
  glowCtx.filter = "none";
  brainTint = layer;
  brainGlow = glow;
  scheduleRender();
};
brainArt.src = "/brain.png";
const count = $<HTMLSpanElement>("count");
const statusDot = $<HTMLSpanElement>("status");
const statusText = $<HTMLSpanElement>("status-text");
const tip = $<HTMLDivElement>("tip");
const panel = $<HTMLElement>("panel");
const panelBody = $<HTMLDivElement>("panel-body");
const backdrop = $<HTMLDivElement>("backdrop");
const askScrim = $<HTMLDivElement>("ask-scrim");
const askLaunch = $<HTMLButtonElement>("ask-launch");
const askPanel = $<HTMLElement>("ask-panel");
const askClose = $<HTMLButtonElement>("ask-close");
const askLog = $<HTMLDivElement>("ask-log");
const askForm = $<HTMLFormElement>("ask-form");
const askInput = $<HTMLTextAreaElement>("ask-input");
const askSend = $<HTMLButtonElement>("ask-send");
const askStatus = $<HTMLDivElement>("ask-status");
const queryHud = $<HTMLDivElement>("query-hud");

let nodes: GraphNode[] = [];
let nodeById = new Map<string, GraphNode>();
let adjacency = new Map<string, Set<string>>();
let links: GraphLink[] = [];
let clusters: TopicCluster[] = [];
let conversationCount = 0;
let totalConversations = 0;
let totalKeys = 0;
let totalLinks = 0;
let drawBudget = new Set<string>();
let hubIds = new Set<string>();

const state = {
  focused: null as GraphNode | null,
  hovered: null as GraphNode | null,
};
/** The MD note whose keys and related notes are expanded on hover/focus. */
let expansionId: string | null = null;

type QueryProgressEvent =
  | { kind: "checking"; ids: string[] }
  | { kind: "verifying"; id: string }
  | { kind: "rejected"; id: string }
  | { kind: "sources"; ids: string[] };

const queryState = {
  active: false,
  phase: "idle" as "idle" | "checking" | "verifying" | "answering" | "done",
  current: new Set<string>(),
  considered: new Set<string>(),
  visited: new Set<string>(),
  trail: [] as string[],
  sources: new Set<string>(),
  sourceIndex: new Map<string, number>(),
  hasSources: false,
};

let askOpen = false;
let askBusy = false;

const view = { width: 0, height: 0, dpr: 1, scale: 1, ox: 0, oy: 0 };
let drag: { x: number; y: number; ox: number; oy: number; moved: boolean } | null = null;

function el(tag: string, props?: Record<string, unknown>, ...children: unknown[]): HTMLElement {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props ?? {})) {
    if (value === null || value === undefined || value === false) continue;
    if (key === "class") node.className = String(value);
    else if (key === "text") node.textContent = String(value);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value as EventListener);
    else node.setAttribute(key, value === true ? "" : String(value));
  }
  for (const child of children.flat()) {
    if (child === null || child === undefined || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

function fmtDuration(seconds: number | null): string {
  const s = Math.round(seconds ?? 0);
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.round(s / 60)} min`;
  return `${Math.floor(s / 3600)} h ${String(Math.round((s % 3600) / 60)).padStart(2, "0")} min`;
}

const MONTHS = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
];

/** "28 November 2026", with the full month name. */
function fmtDate(date: string): string {
  const [year, month, day] = date.split("-");
  return `${Number(day)} ${MONTHS[Number(month) - 1] ?? month} ${year}`;
}

/** "28 November 2026 · 05:27:50 → 05:28", with 24-hour times. */
function fmtWhen(start: string | null, end: string | null): string | null {
  if (!start) return null;
  const [date, time] = start.split("T");
  if (!date || !time) return start.replace("T", " ");
  const from = time.slice(0, 8);
  const endDate = end?.slice(0, 10);
  const endTime = end?.slice(11, 16);
  const endLabel = endDate && endDate !== date ? `${fmtDate(endDate)} ` : "";
  const to = endTime ? ` → ${endLabel}${endTime}` : "";
  return `${fmtDate(date)} · ${from}${to}`;
}

/** A few lines of transcript with a button to reveal the rest. */
function transcriptBlock(text: string): HTMLElement {
  const body = el("div", { class: "transcript" }, el("p", { text }));
  const button = el("button", {
    type: "button",
    class: "transcript-toggle",
    text: "Expand transcript",
  });
  button.addEventListener("click", () => {
    const expanded = body.classList.toggle("expanded");
    button.textContent = expanded ? "Collapse transcript" : "Expand transcript";
  });
  return el("div", { class: "transcript-wrap" }, body, el("div", { class: "transcript-actions" }, button));
}

/** Render the summary's Markdown without dropping any of the model's words. */
function summaryBlock(text: string, promoteFirst = true): HTMLElement {
  type Block = { kind: "p" | "li"; text: string };
  const blocks: Block[] = [];
  for (const raw of text.replace(/\r\n/g, "\n").split("\n")) {
    const line = raw.trim();
    if (!line) continue;
    const bullet = line.match(/^[-*•]\s+(.*)$/);
    if (bullet) blocks.push({ kind: "li", text: bullet[1]!.trim() });
    else blocks.push({ kind: "p", text: line });
  }

  const root = el("div", { class: "summary" });
  const paragraphs = blocks.filter((block) => block.kind === "p");
  const bullets = blocks.filter((block) => block.kind === "li");

  // A real paragraph is already a lead. Otherwise the first bullet is the
  // model's opening point; keep it visible and let the remaining bullets form
  // the paced list. When the frontmatter already has a gist, it is the lead
  // and the summary starts directly with its points.
  let lead: string | null = promoteFirst
    ? paragraphs[0]?.text ?? (bullets.length > 3 ? bullets[0]?.text ?? null : null)
    : null;
  const leadIsBullet = promoteFirst && !paragraphs.length && lead !== null;

  if (lead) root.append(el("p", { class: "summary-lead" }, ...inlineNodes(lead)));
  for (const paragraph of paragraphs.slice(lead && !leadIsBullet ? 1 : 0)) {
    root.append(el("p", { class: "summary-copy" }, ...inlineNodes(paragraph.text)));
  }

  const points = leadIsBullet ? bullets.slice(1) : bullets;
  if (points.length) {
    const visible = 3;
    const hidden = points.length - visible;
    const list = el("ul", { class: `summary-list${hidden > 0 ? " collapsed" : ""}` });
    points.forEach((point, index) => {
      list.append(
        el(
          "li",
          { class: index >= visible ? "summary-extra" : "" },
          ...inlineNodes(point.text),
        ),
      );
    });
    root.append(list);

    if (hidden > 0) {
      const button = el("button", {
        type: "button",
        class: "transcript-toggle summary-toggle",
        text: `Show full summary (${hidden} more)`,
        "aria-expanded": "false",
      });
      button.addEventListener("click", () => {
        const expanded = !list.classList.toggle("collapsed");
        button.textContent = expanded ? "Collapse summary" : `Show full summary (${hidden} more)`;
        button.setAttribute("aria-expanded", String(expanded));
      });
      root.append(el("div", { class: "summary-actions" }, button));
    }
  }

  return root;
}

/** Split **bold** runs without letting model text become HTML. */
function inlineNodes(text: string): Array<Node | string> {
  return text
    .split(/(\*\*[^*]+\*\*)/g)
    .filter(Boolean)
    .map((part) =>
      part.startsWith("**") && part.endsWith("**")
        ? el("strong", { text: part.slice(2, -2) })
        : part,
    );
}

function clusterColor(label: string | null): string {
  if (!label) return UNFILED;
  const index = clusters.findIndex((cluster) => cluster.label === label);
  return CLUSTER_COLORS[Math.max(0, index) % CLUSTER_COLORS.length]!;
}

/* ---------- build ---------- */

const BRAIN_BOUNDS = (() => {
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const polygon of HEMISPHERE_OUTLINES) {
    for (const point of polygon) {
      minX = Math.min(minX, point.x);
      maxX = Math.max(maxX, point.x);
      minY = Math.min(minY, point.y);
      maxY = Math.max(maxY, point.y);
    }
  }
  return { minX, maxX, minY, maxY };
})();

const BRAIN_AREA = HEMISPHERE_OUTLINES.reduce((total, polygon) => {
  let doubled = 0;
  for (let index = 0; index < polygon.length; index += 1) {
    const left = polygon[index]!;
    const right = polygon[(index + 1) % polygon.length]!;
    doubled += left.x * right.y - right.x * left.y;
  }
  return total + Math.abs(doubled) / 2;
}, 0);

/**
 * Display-side density pass.
 *
 * The server packing is left untouched. Visible nodes are separated toward
 * sqrt(brain area / visible nodes); pairs in different conversation groups
 * move their whole group, while pairs inside one group spread only those two
 * nodes. This keeps groups together without allowing a dense clump to survive.
 */
function spreadVisibleNodeDensity(): void {
  const visible = nodes.filter(
    (node) =>
      drawBudget.has(node.id) &&
      (node.kind === "conversation" || node.refs.length >= 2),
  );
  if (visible.length < 2) return;
  if (visible.length > 500) return; // budgeted banks are rendered without an O(n^2) visible pass

  const target = Math.sqrt(BRAIN_AREA / visible.length) * WORLD * 0.85;
  const groups = new Map<string, GraphNode[]>();
  for (const node of visible) {
    const id = node.kind === "conversation" ? node.id : `c:${node.refs[0]}`;
    const group = groups.get(id) ?? [];
    group.push(node);
    groups.set(id, group);
  }
  const groupOf = new Map<string, string>();
  for (const [id, group] of groups) for (const node of group) groupOf.set(node.id, id);
  const homes = new Map(visible.map((node) => [node.id, { x: node.wx, y: node.wy }]));

  const shift = (group: GraphNode[], dx: number, dy: number): void => {
    for (const node of group) {
      node.wx += dx;
      node.wy += dy;
    }
  };

  // Server homes are inside the hemisphere outlines. If spreading pushes a
  // group out, pull it back toward those homes instead of the brain's centre,
  // which sits in the fissure.
  const pullGroupHome = (group: GraphNode[]): void => {
    let dx = 0;
    let dy = 0;
    let count = 0;
    for (const node of group) {
      if (pointInBrain(node.wx / WORLD, node.wy / WORLD)) continue;
      const home = homes.get(node.id)!;
      dx += home.x - node.wx;
      dy += home.y - node.wy;
      count += 1;
    }
    if (count) shift(group, (dx / count) * 0.2, (dy / count) * 0.2);
  };

  for (let iteration = 0; iteration < 420; iteration += 1) {
    for (let leftIndex = 0; leftIndex < visible.length; leftIndex += 1) {
      const left = visible[leftIndex]!;
      for (let rightIndex = leftIndex + 1; rightIndex < visible.length; rightIndex += 1) {
        const right = visible[rightIndex]!;
        const dx = right.wx - left.wx;
        const dy = right.wy - left.wy;
        const distance = Math.hypot(dx, dy);
        if (distance >= target) continue;
        const unitX = distance > 1e-6 ? dx / distance : Math.cos(leftIndex + rightIndex);
        const unitY = distance > 1e-6 ? dy / distance : Math.sin(leftIndex + rightIndex);
        const correction = (target - distance) * 0.5 + 0.01;
        if (groupOf.get(left.id) === groupOf.get(right.id)) {
          left.wx -= unitX * correction;
          left.wy -= unitY * correction;
          right.wx += unitX * correction;
          right.wy += unitY * correction;
        } else {
          const leftGroup = groups.get(groupOf.get(left.id)!)!;
          const rightGroup = groups.get(groupOf.get(right.id)!)!;
          shift(leftGroup, -unitX * correction, -unitY * correction);
          shift(rightGroup, unitX * correction, unitY * correction);
        }
      }
    }
    for (const group of groups.values()) pullGroupHome(group);
  }

  for (let pass = 0; pass < 80; pass += 1) {
    let moved = false;
    for (let leftIndex = 0; leftIndex < visible.length; leftIndex += 1) {
      const left = visible[leftIndex]!;
      for (let rightIndex = leftIndex + 1; rightIndex < visible.length; rightIndex += 1) {
        const right = visible[rightIndex]!;
        const dx = right.wx - left.wx;
        const dy = right.wy - left.wy;
        const distance = Math.hypot(dx, dy);
        const minimum = Math.max(left.radius + right.radius + 8, target * 0.95);
        if (distance >= minimum) continue;
        const unitX = distance > 1e-6 ? dx / distance : 0.7;
        const unitY = distance > 1e-6 ? dy / distance : 0.7;
        const correction = (minimum - distance) * 0.5 + 0.01;
        left.wx -= unitX * correction;
        left.wy -= unitY * correction;
        right.wx += unitX * correction;
        right.wy += unitY * correction;
        moved = true;
      }
    }
    for (const node of visible) {
      if (pointInBrain(node.wx / WORLD, node.wy / WORLD)) continue;
      const home = homes.get(node.id)!;
      node.wx += (home.x - node.wx) * 0.25;
      node.wy += (home.y - node.wy) * 0.25;
      moved = true;
    }
    if (!moved) break;
  }

  for (const node of visible) {
    if (!pointInBrain(node.wx / WORLD, node.wy / WORLD)) {
      const snapped = nearestBrainPoint(node.wx / WORLD, node.wy / WORLD);
      node.wx = snapped.x * WORLD;
      node.wy = snapped.y * WORLD;
    }
    node.x = node.wx / WORLD;
    node.y = node.wy / WORLD;
  }
}

function build(data: NeuralData): void {
  expansionId = null;
  const linkCount = new Map<string, number>();
  for (const link of data.links) {
    linkCount.set(link.source, (linkCount.get(link.source) ?? 0) + 1);
    linkCount.set(link.target, (linkCount.get(link.target) ?? 0) + 1);
  }
  const nodeShrink = Math.min(1, Math.sqrt(MAX_NODES_DRAWN / Math.max(MAX_NODES_DRAWN, data.nodes.length)));
  nodes = data.nodes.map((node) => ({
    ...node,
    radius: NODE_SIZE_BASE * Math.pow(linkCount.get(node.id) ?? 1, NODE_SIZE_EXPONENT) * nodeShrink,
    wx: node.x * WORLD,
    wy: node.y * WORLD,
    sx: 0,
    sy: 0,
    sr: 0,
    visible: false,
    phase: ((node.x * 91.7 + node.y * 37.3) % 1) * Math.PI * 2,
  }));
  nodeById = new Map(nodes.map((node) => [node.id, node]));
  adjacency = new Map(nodes.map((node) => [node.id, new Set<string>()]));
  // A link whose endpoint is missing would throw mid-frame; drop it instead.
  links = [];
  for (const link of data.links) {
    const a = nodeById.get(link.source);
    const b = nodeById.get(link.target);
    if (!a || !b) continue;
    let hash = 2166136261;
    const seed = `${a.id}\0${b.id}`;
    for (let index = 0; index < seed.length; index += 1) {
      hash ^= seed.charCodeAt(index);
      hash = Math.imul(hash, 16777619);
    }
    const unsigned = hash >>> 0;
    const key = a.kind === "key" ? a : b;
    links.push({
      a,
      b,
      phase: (unsigned % 997) / 997,
      weight: Math.max(1, key.refs.length),
      defaultVisible: false,
    });
    adjacency.get(a.id)!.add(b.id);
    adjacency.get(b.id)!.add(a.id);
  }
  // Deterministic weight ranking: shared keys carry more weight than keys
  // mentioned by one conversation. Keep the strongest fifth at default.
  const ranked = [...links].sort(
    (left, right) =>
      right.weight - left.weight ||
      left.a.id.localeCompare(right.a.id) ||
      left.b.id.localeCompare(right.b.id),
  );
  const cutoff = Math.min(
    MAX_LINKS_DRAWN,
    Math.max(1, Math.ceil(ranked.length * LINK_DEFAULT_FRACTION)),
  );
  ranked.forEach((link, index) => {
    link.defaultVisible = index < cutoff;
  });
  clusters = data.clusters;
  conversationCount = nodes.filter((node) => node.kind === "conversation").length;
  totalConversations = conversationCount;
  totalKeys = nodes.length - conversationCount;
  totalLinks = data.links.length;
  drawBudget = new Set(
    [...nodes]
      .sort((left, right) =>
        (right.kind === "conversation" ? 1 : 0) - (left.kind === "conversation" ? 1 : 0) ||
        (adjacency.get(right.id)?.size ?? 0) - (adjacency.get(left.id)?.size ?? 0) ||
        left.id.localeCompare(right.id),
      )
      .slice(0, MAX_NODES_DRAWN)
      .map((node) => node.id),
  );
  hubIds = new Set(
    [...nodes]
      .sort(
        (left, right) =>
          (adjacency.get(right.id)?.size ?? 0) - (adjacency.get(left.id)?.size ?? 0) ||
          left.id.localeCompare(right.id),
      )
      .slice(0, 10)
      .map((node) => node.id),
  );
  spreadVisibleNodeDensity();
}

/**
 * Each node on the default view is one Markdown note in the knowledge base.
 * Hovering or focusing a note expands its search keys and the notes connected
 * through those keys; everything else stays collapsed to notes only.
 */
function expansionAnchor(): GraphNode | null {
  if (!expansionId) return null;
  const node = nodeById.get(expansionId);
  if (!node || node.kind !== "conversation" || !drawBudget.has(node.id)) return null;
  return node;
}

function expansionKeys(anchor: GraphNode): Set<string> {
  const keys = new Set<string>();
  for (const id of adjacency.get(anchor.id) ?? []) {
    if (drawBudget.has(id)) keys.add(id);
  }
  return keys;
}

function expansionCore(anchor: GraphNode): Set<string> {
  const core = new Set<string>([anchor.id]);
  for (const keyId of expansionKeys(anchor)) {
    core.add(keyId);
    for (const otherId of adjacency.get(keyId) ?? []) {
      if (nodeById.get(otherId)?.kind === "conversation") core.add(otherId);
    }
  }
  return core;
}

/* ---------- view ---------- */

function resize(): void {
  const rect = canvas.getBoundingClientRect();
  view.dpr = Math.min(window.devicePixelRatio || 1, 2);
  view.width = Math.max(1, rect.width);
  view.height = Math.max(1, rect.height);
  canvas.width = Math.floor(view.width * view.dpr);
  canvas.height = Math.floor(view.height * view.dpr);
  ctx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
  scheduleRender();
}

/**
 * Centre the whole graph in the area the chrome leaves free: below the brand,
 * above the controls, and left of the panel when it is open.
 */
function fit(): void {
  if (!nodes.length) return;
  let minX = Infinity;
  let maxX = -Infinity;
  let minY = Infinity;
  let maxY = -Infinity;
  for (const node of nodes) {
    minX = Math.min(minX, node.wx);
    maxX = Math.max(maxX, node.wx);
    minY = Math.min(minY, node.wy);
    maxY = Math.max(maxY, node.wy);
  }
  // Fit the lateral silhouette and brainstem too, so the organ is never clipped.
  for (const point of VIEW_BRAIN_OUTLINE) {
    minX = Math.min(minX, point.x * WORLD);
    maxX = Math.max(maxX, point.x * WORLD);
    minY = Math.min(minY, point.y * WORLD);
    maxY = Math.max(maxY, point.y * WORLD);
  }
  maxY = Math.max(maxY, 0.93 * WORLD);
  const spanX = Math.max(1, maxX - minX);
  const spanY = Math.max(1, maxY - minY);
  const freeWidth = Math.max(1, view.width - PAD_X * 2);
  const freeHeight = Math.max(1, view.height - PAD_TOP - PAD_BOTTOM);
  const targetWidth = freeWidth * 0.9;
  const targetHeight = view.height * BRAIN_VIEW_SHARE;
  view.scale = Math.max(
    MIN_SCALE,
    Math.min(targetWidth / spanX, targetHeight / spanY),
  );
  view.ox = PAD_X + freeWidth / 2 - ((minX + maxX) / 2) * view.scale;
  view.oy = PAD_TOP + freeHeight / 2 - ((minY + maxY) / 2) * view.scale;
  scheduleRender();
}

function zoomAt(px: number, py: number, factor: number): void {
  const next = Math.max(MIN_SCALE, Math.min(MAX_SCALE, view.scale * factor));
  const ratio = next / view.scale;
  view.ox = px - (px - view.ox) * ratio;
  view.oy = py - (py - view.oy) * ratio;
  view.scale = next;
  scheduleRender();
}

function isDisplayed(node: GraphNode, expandedKeys: Set<string> | null): boolean {
  if (!drawBudget.has(node.id)) return false;
  if (node.kind === "conversation") return true;
  return Boolean(expandedKeys?.has(node.id));
}

function project(): void {
  const anchor = expansionAnchor();
  const expandedKeys = anchor ? expansionKeys(anchor) : null;
  for (const node of nodes) {
    node.sx = node.wx * view.scale + view.ox;
    node.sy = node.wy * view.scale + view.oy;
    node.sr = Math.max(MIN_NODE_RADIUS, node.radius * view.scale);
    node.visible =
      isDisplayed(node, expandedKeys) &&
      node.sx + node.sr > 0 &&
      node.sx - node.sr < view.width &&
      node.sy + node.sr > 0 &&
      node.sy - node.sr < view.height;
  }
}

/* ---------- glow ---------- */

const glowCache = new Map<string, HTMLCanvasElement>();

function glowFor(color: string): HTMLCanvasElement {
  const cached = glowCache.get(color);
  if (cached) return cached;
  const sprite = document.createElement("canvas");
  sprite.width = 64;
  sprite.height = 64;
  const g = sprite.getContext("2d")!;
  const gradient = g.createRadialGradient(32, 32, 0, 32, 32, 32);
  gradient.addColorStop(0, color);
  gradient.addColorStop(0.18, color);
  gradient.addColorStop(0.45, "rgba(0, 0, 0, 0)");
  gradient.addColorStop(1, "rgba(0, 0, 0, 0)");
  g.fillStyle = gradient;
  g.fillRect(0, 0, 64, 64);
  glowCache.set(color, sprite);
  return sprite;
}

function starColor(node: GraphNode): string {
  if (node.kind === "key") return node.refs.length >= 2 ? KEY_SHARED : KEY_SINGLE;
  return clusterColor(node.cluster);
}

function linkColor(link: GraphLink): string {
  const node = link.a.kind === "conversation" ? link.a : link.b;
  return starColor(node);
}

function bundleAnchors(): Map<string, { x: number; y: number }> {
  const anchors = new Map<string, { x: number; y: number }>();
  for (const node of nodes) {
    let sumX = 0;
    let sumY = 0;
    let count = 0;
    for (const id of adjacency.get(node.id) ?? []) {
      const other = nodeById.get(id);
      if (!other) continue;
      sumX += other.sx;
      sumY += other.sy;
      count += 1;
    }
    anchors.set(
      node.id,
      count ? { x: sumX / count, y: sumY / count } : { x: node.sx, y: node.sy },
    );
  }
  return anchors;
}

function linkCurve(
  link: GraphLink,
  anchors: Map<string, { x: number; y: number }>,
): { c1x: number; c1y: number; c2x: number; c2y: number } {
  const conversation = link.a.kind === "conversation" ? link.a : link.b;
  const key = link.a.kind === "key" ? link.a : link.b;
  const conversationAnchor = anchors.get(conversation.id) ?? {
    x: (conversation.sx + key.sx) / 2,
    y: (conversation.sy + key.sy) / 2,
  };
  const keyAnchor = anchors.get(key.id) ?? {
    x: (conversation.sx + key.sx) / 2,
    y: (conversation.sy + key.sy) / 2,
  };
  // Every link leaving a conversation shares its first control point, and
  // every link entering a key shares its second. The curves therefore leave
  // and arrive as a bundle instead of fanning across the whole brain.
  return {
    c1x: conversation.sx + (conversationAnchor.x - conversation.sx) * 0.58,
    c1y: conversation.sy + (conversationAnchor.y - conversation.sy) * 0.58,
    c2x: key.sx + (keyAnchor.x - key.sx) * 0.38,
    c2y: key.sy + (keyAnchor.y - key.sy) * 0.38,
  };
}

function linkPoint(
  link: GraphLink,
  curve: { c1x: number; c1y: number; c2x: number; c2y: number },
  t: number,
): { x: number; y: number } {
  const inverse = 1 - t;
  const a = inverse * inverse * inverse;
  const b = 3 * inverse * inverse * t;
  const c = 3 * inverse * t * t;
  const d = t * t * t;
  return {
    x: a * link.a.sx + b * curve.c1x + c * curve.c2x + d * link.b.sx,
    y: a * link.a.sy + b * curve.c1y + c * curve.c2y + d * link.b.sy,
  };
}

function drawBrain(dimmed: boolean): void {
  if (brainTint) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const point of VIEW_BRAIN_OUTLINE) {
      minX = Math.min(minX, point.x * WORLD);
      maxX = Math.max(maxX, point.x * WORLD);
      minY = Math.min(minY, point.y * WORLD);
      maxY = Math.max(maxY, point.y * WORLD);
    }
    const x = minX * view.scale + view.ox;
    const y = minY * view.scale + view.oy;
    const width = (maxX - minX) * view.scale;
    const height = (maxY - minY) * view.scale;
    const drawX = x - width * 0.035;
    const drawY = y - height * 0.035;
    const drawW = width * 1.07;
    const drawH = height * 1.07;
    ctx.save();
    const centerX = drawX + drawW / 2;
    const centerY = drawY + drawH / 2;
    const radius = Math.min(drawW, drawH) * 0.52;
    const wash = ctx.createRadialGradient(centerX, centerY, radius * 0.08, centerX, centerY, radius);
    wash.addColorStop(0, "rgba(18, 38, 62, 0.24)");
    wash.addColorStop(0.68, "rgba(10, 20, 34, 0.1)");
    wash.addColorStop(1, "rgba(4, 10, 18, 0)");
    ctx.globalAlpha = dimmed ? 0.5 : 1;
    ctx.fillStyle = wash;
    ctx.fillRect(drawX, drawY, drawW, drawH);
    if (brainGlow) {
      ctx.globalCompositeOperation = "lighter";
      ctx.globalAlpha = dimmed ? 0.07 : 0.14;
      ctx.drawImage(brainGlow, drawX, drawY, drawW, drawH);
      ctx.globalCompositeOperation = "source-over";
    }
    ctx.globalAlpha = dimmed ? 0.18 : 0.28;
    ctx.drawImage(brainTint, drawX, drawY, drawW, drawH);
    ctx.restore();
    return;
  }
  const sx = (x: number): number => x * WORLD * view.scale + view.ox;
  const sy = (y: number): number => y * WORLD * view.scale + view.oy;
  const contour = (scale: number): void => {
    const points = VIEW_BRAIN_OUTLINE.map((point) => ({
      x: sx(0.5 + (point.x - 0.5) * scale),
      y: sy(0.5 + (point.y - 0.5) * scale),
    }));
    const count = points.length;
    const midpoint = (left: { x: number; y: number }, right: { x: number; y: number }) => ({
      x: (left.x + right.x) / 2,
      y: (left.y + right.y) / 2,
    });
    const start = midpoint(points[count - 1]!, points[0]!);
    ctx.beginPath();
    ctx.moveTo(start.x, start.y);
    for (let index = 0; index < count; index += 1) {
      const point = points[index]!;
      const next = points[(index + 1) % count]!;
      const end = midpoint(point, next);
      ctx.quadraticCurveTo(point.x, point.y, end.x, end.y);
    }
    ctx.closePath();
  };

  ctx.save();
  ctx.globalAlpha = dimmed ? 0.5 : 1;
  ctx.lineJoin = "round";
  ctx.lineCap = "round";

  ctx.save();
  contour(1);
  ctx.clip();
  const centerX = sx(0.5);
  const centerY = sy(0.47);
  const wash = ctx.createRadialGradient(
    centerX,
    centerY,
    0,
    centerX,
    centerY,
    Math.max(1, 0.44 * WORLD * view.scale),
  );
  wash.addColorStop(0, "rgba(18, 38, 62, 0.58)");
  wash.addColorStop(0.66, "rgba(10, 20, 34, 0.42)");
  wash.addColorStop(1, "rgba(4, 10, 18, 0.12)");
  ctx.fillStyle = wash;
  ctx.fillRect(0, 0, view.width, view.height);

  // Split the wash into two very low-contrast hemispheres. The dark fissure
  // below is the structural separator; this only keeps the two halves from
  // reading as one uniform disc.
  const hemispheres = ctx.createLinearGradient(sx(0.08), 0, sx(0.93), 0);
  hemispheres.addColorStop(0, "rgba(95, 230, 255, 0.026)");
  hemispheres.addColorStop(0.46, "rgba(0, 0, 0, 0)");
  hemispheres.addColorStop(0.54, "rgba(0, 0, 0, 0)");
  hemispheres.addColorStop(1, "rgba(167, 139, 250, 0.026)");
  ctx.fillStyle = hemispheres;
  ctx.fillRect(0, 0, view.width, view.height);
  ctx.restore();

  ctx.strokeStyle = "rgba(95, 230, 255, 0.36)";
  ctx.lineWidth = 1.7;
  contour(1.005);
  ctx.stroke();

  // Forty-eight deterministic, meandering sulci clipped to the brain. They
  // are deliberately not parallel rings; each has its own control points.
  ctx.save();
  contour(1);
  ctx.clip();
  let seed = 0x9e3779b9;
  const random = (): number => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return seed / 4294967296;
  };
  ctx.strokeStyle = "rgba(167, 139, 250, 0.1)";
  ctx.lineWidth = 0.7;
  for (let index = 0; index < 48; index += 1) {
    const startX = 0.1 + random() * 0.8;
    const startY = 0.1 + random() * 0.7;
    const angle = random() * Math.PI * 2;
    const length = 0.05 + random() * 0.12;
    const endX = Math.min(0.94, Math.max(0.06, startX + Math.cos(angle) * length));
    const endY = Math.min(0.84, Math.max(0.06, startY + Math.sin(angle) * length));
    const c1x = startX + Math.cos(angle + 0.55) * length * 0.55;
    const c1y = startY + Math.sin(angle + 0.55) * length * 0.55;
    const c2x = endX - Math.cos(angle + 0.55) * length * 0.4;
    const c2y = endY - Math.sin(angle + 0.55) * length * 0.4;
    ctx.beginPath();
    ctx.moveTo(sx(startX), sy(startY));
    ctx.bezierCurveTo(sx(c1x), sy(c1y), sx(c2x), sy(c2y), sx(endX), sy(endY));
    ctx.stroke();
  }
  ctx.restore();

  // The Sylvian fissure separates the temporal lobe from the frontal and
  // parietal operculum in a lateral view.
  ctx.strokeStyle = "rgba(95, 230, 255, 0.2)";
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.moveTo(sx(0.1), sy(0.57));
  ctx.bezierCurveTo(sx(0.24), sy(0.54), sx(0.4), sy(0.56), sx(0.53), sy(0.62));
  ctx.stroke();

  // Lobe-defining sulci: central, parieto-occipital, and temporal.
  ctx.strokeStyle = "rgba(95, 230, 255, 0.12)";
  ctx.lineWidth = 0.8;
  ctx.beginPath();
  ctx.moveTo(sx(0.53), sy(0.09));
  ctx.bezierCurveTo(sx(0.5), sy(0.25), sx(0.46), sy(0.42), sx(0.42), sy(0.58));
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(sx(0.76), sy(0.1));
  ctx.bezierCurveTo(sx(0.8), sy(0.25), sx(0.84), sy(0.4), sx(0.88), sy(0.57));
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(sx(0.08), sy(0.66));
  ctx.bezierCurveTo(sx(0.18), sy(0.64), sx(0.28), sy(0.68), sx(0.37), sy(0.75));
  ctx.stroke();

  // Cerebellum: a filled posterior lobe entirely inside the silhouette, with
  // fine horizontal folia.
  const cerebellum = (): void => {
    ctx.beginPath();
    ctx.moveTo(sx(0.58), sy(0.73));
    ctx.bezierCurveTo(sx(0.61), sy(0.8), sx(0.7), sy(0.84), sx(0.78), sy(0.83));
    ctx.bezierCurveTo(sx(0.84), sy(0.82), sx(0.87), sy(0.77), sx(0.87), sy(0.7));
    ctx.bezierCurveTo(sx(0.8), sy(0.72), sx(0.68), sy(0.73), sx(0.58), sy(0.73));
    ctx.closePath();
  };
  cerebellum();
  ctx.fillStyle = "rgba(95, 230, 255, 0.065)";
  ctx.fill();
  ctx.strokeStyle = "rgba(95, 230, 255, 0.3)";
  ctx.lineWidth = 0.9;
  ctx.stroke();
  ctx.strokeStyle = "rgba(95, 230, 255, 0.2)";
  ctx.lineWidth = 0.6;
  ctx.save();
  cerebellum();
  ctx.clip();
  for (let index = 0; index < 6; index += 1) {
    const y = 0.735 + index * 0.011;
    ctx.beginPath();
    ctx.moveTo(sx(0.6), sy(y));
    ctx.bezierCurveTo(
      sx(0.65),
      sy(y + 0.027),
      sx(0.79),
      sy(y + 0.027),
      sx(0.855),
      sy(y - 0.002),
    );
    ctx.stroke();
  }
  ctx.restore();

  // Short, narrow brainstem below the temporal/occipital mass.
  ctx.strokeStyle = "rgba(95, 230, 255, 0.27)";
  ctx.lineWidth = 0.8;
  ctx.beginPath();
  ctx.moveTo(sx(0.47), sy(0.84));
  ctx.bezierCurveTo(sx(0.47), sy(0.88), sx(0.48), sy(0.9), sx(0.49), sy(0.93));
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(sx(0.53), sy(0.84));
  ctx.bezierCurveTo(sx(0.53), sy(0.88), sx(0.52), sy(0.9), sx(0.51), sy(0.93));
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(sx(0.49), sy(0.93));
  ctx.quadraticCurveTo(sx(0.5), sy(0.94), sx(0.51), sy(0.93));
  ctx.stroke();

  ctx.restore();
}

/* ---------- query signals ---------- */

type QuerySignal = {
  from: GraphNode;
  to: GraphNode;
  via: GraphNode | null;
  phase: number;
  color: string;
};

function sharedKeyNode(left: GraphNode, right: GraphNode): GraphNode | null {
  const keys = adjacency.get(left.id);
  if (!keys) return null;
  let best: GraphNode | null = null;
  for (const keyId of keys) {
    if (!adjacency.get(keyId)?.has(right.id)) continue;
    const key = nodeById.get(keyId);
    if (!key) continue;
    if (!best || key.refs.length > best.refs.length) best = key;
  }
  return best;
}

function relatedConversations(node: GraphNode): GraphNode[] {
  const keys = adjacency.get(node.id);
  if (!keys) return [];
  const found = new Map<string, GraphNode>();
  for (const keyId of keys) {
    for (const peerId of adjacency.get(keyId) ?? []) {
      if (peerId === node.id) continue;
      const peer = nodeById.get(peerId);
      if (peer?.kind === "conversation") found.set(peer.id, peer);
    }
  }
  return [...found.values()].sort((left, right) => left.id.localeCompare(right.id));
}

function buildQuerySignals(): QuerySignal[] {
  const pairs: Array<{ from: GraphNode; to: GraphNode; phase: number }> = [];
  const seen = new Set<string>();
  const add = (from: GraphNode | undefined, to: GraphNode | undefined): void => {
    if (!from?.visible || !to?.visible || from.id === to.id) return;
    if (pairs.length >= 14) return;
    const key = from.id < to.id ? `${from.id}\0${to.id}` : `${to.id}\0${from.id}`;
    if (seen.has(key)) return;
    seen.add(key);
    let hash = 2166136261;
    for (let index = 0; index < key.length; index += 1) {
      hash ^= key.charCodeAt(index);
      hash = Math.imul(hash, 16777619);
    }
    pairs.push({ from, to, phase: ((hash >>> 0) % 997) / 997 });
  };

  const current = [...queryState.current]
    .map((id) => nodeById.get(id))
    .filter((node): node is GraphNode => Boolean(node?.visible));

  if (queryState.phase === "answering") {
    const ordered = current.sort(
      (left, right) =>
        (queryState.sourceIndex.get(left.id) ?? 0) -
          (queryState.sourceIndex.get(right.id) ?? 0) ||
        left.id.localeCompare(right.id),
    );
    for (let left = 0; left < ordered.length; left += 1) {
      for (let right = left + 1; right < ordered.length; right += 1) {
        add(ordered[left], ordered[right]);
      }
    }
  } else {
    const considered = [...queryState.considered]
      .map((id) => nodeById.get(id))
      .filter((node): node is GraphNode => Boolean(node?.visible))
      .sort((left, right) => left.id.localeCompare(right.id));
    for (const node of current) {
      const peers = new Map<string, GraphNode>();
      for (const peer of relatedConversations(node)) {
        if (peer.visible) peers.set(peer.id, peer);
      }
      for (const peer of considered) {
        if (peer.id !== node.id) peers.set(peer.id, peer);
      }
      const previous = queryState.trail.at(-1);
      if (previous) {
        const peer = nodeById.get(previous);
        if (peer?.visible && peer.id !== node.id) peers.set(peer.id, peer);
      }
      for (const peer of [...peers.values()].slice(0, 5)) add(node, peer);
    }
    const trail = queryState.trail
      .map((id) => nodeById.get(id))
      .filter((node): node is GraphNode => Boolean(node?.visible));
    for (let index = 1; index < trail.length; index += 1) {
      add(trail[index - 1], trail[index]);
    }
  }

  return pairs.map(({ from, to, phase }) => ({
    from,
    to,
    via: sharedKeyNode(from, to),
    phase,
    color: starColor(to),
  }));
}

type SignalCurve = { c1x: number; c1y: number; c2x: number; c2y: number };

function signalCurve(signal: QuerySignal): SignalCurve {
  if (signal.via) {
    return {
      c1x: signal.via.sx,
      c1y: signal.via.sy,
      c2x: signal.via.sx,
      c2y: signal.via.sy,
    };
  }
  const dx = signal.to.sx - signal.from.sx;
  const dy = signal.to.sy - signal.from.sy;
  const length = Math.hypot(dx, dy) || 1;
  const bend = (signal.phase < 0.5 ? 1 : -1) * Math.min(24, length * 0.12);
  const midX = (signal.from.sx + signal.to.sx) / 2 + (-dy / length) * bend;
  const midY = (signal.from.sy + signal.to.sy) / 2 + (dx / length) * bend;
  return { c1x: midX, c1y: midY, c2x: midX, c2y: midY };
}

function signalPoint(
  signal: QuerySignal,
  curve: SignalCurve,
  t: number,
): { x: number; y: number } {
  const inverse = 1 - t;
  const a = inverse * inverse * inverse;
  const b = 3 * inverse * inverse * t;
  const c = 3 * inverse * t * t;
  const d = t * t * t;
  return {
    x:
      a * signal.from.sx +
      b * curve.c1x +
      c * curve.c2x +
      d * signal.to.sx,
    y:
      a * signal.from.sy +
      b * curve.c1y +
      c * curve.c2y +
      d * signal.to.sy,
  };
}

function drawQuerySignals(signals: readonly QuerySignal[], time: number): void {
  if (!signals.length) return;
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const signal of signals) {
    const curve = signalCurve(signal);
    ctx.globalAlpha = 1;
    ctx.strokeStyle = "rgba(150, 225, 255, 0.16)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(signal.from.sx, signal.from.sy);
    ctx.bezierCurveTo(
      curve.c1x,
      curve.c1y,
      curve.c2x,
      curve.c2y,
      signal.to.sx,
      signal.to.sy,
    );
    ctx.stroke();
    if (REDUCED_MOTION) continue;
    for (let pulse = 0; pulse < 2; pulse += 1) {
      const t = (((time * 0.62 + signal.phase + pulse * 0.5) % 1) + 1) % 1;
      const alpha = Math.sin(Math.PI * t);
      if (alpha <= 0.02) continue;
      const tailT = Math.max(0, t - 0.14);
      ctx.globalAlpha = 0.55 * alpha;
      ctx.strokeStyle = signal.color;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let step = 0; step <= 4; step += 1) {
        const point = signalPoint(signal, curve, tailT + ((t - tailT) * step) / 4);
        if (step === 0) ctx.moveTo(point.x, point.y);
        else ctx.lineTo(point.x, point.y);
      }
      ctx.stroke();

      const head = signalPoint(signal, curve, t);
      const glow = glowFor(signal.color);
      const radius = 15;
      ctx.globalAlpha = 0.62 * alpha;
      ctx.drawImage(
        glow,
        head.x - radius,
        head.y - radius,
        radius * 2,
        radius * 2,
      );
      ctx.globalAlpha = alpha;
      ctx.fillStyle = "#f2fbff";
      ctx.beginPath();
      ctx.arc(head.x, head.y, 1.9, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();
}

/* ---------- draw ---------- */

function draw(): void {
  const drawStarted = performance.now();
  const time = (performance.now() - startedAt) / 1000;
  ctx.clearRect(0, 0, view.width, view.height);
  project();

  const anchor = expansionAnchor();
  const queryLive = queryState.active;
  const querySourcesLit = !queryLive && queryState.hasSources;
  const light = queryLive
    ? { core: queryState.current }
    : querySourcesLit
      ? { core: queryState.sources }
      : anchor
        ? { core: expansionCore(anchor) }
        : null;
  drawBrain(Boolean(light));
  const querySignals = queryLive ? buildQuerySignals() : [];
  const relatedIds = new Set<string>();
  for (const signal of querySignals) {
    relatedIds.add(signal.from.id);
    relatedIds.add(signal.to.id);
  }
  // Query progress and answer sources light only the relevant notes; during a
  // hover expansion unrelated notes dim to grey.
  const tierOf = (node: GraphNode): number => {
    if (!light) return 1;
    if (light.core.has(node.id)) return 1;
    if (queryLive && queryState.visited.has(node.id)) return 0.55;
    if (queryLive && queryState.considered.has(node.id)) return 0.5;
    if (queryLive && relatedIds.has(node.id)) return 0.35;
    return 0;
  };

  if (queryLive && queryState.trail.length > 1) {
    ctx.save();
    ctx.strokeStyle = "rgba(95, 230, 255, 0.34)";
    ctx.lineWidth = 1.1;
    ctx.setLineDash([4, 7]);
    ctx.lineDashOffset = REDUCED_MOTION ? 0 : -time * 22;
    ctx.beginPath();
    let started = false;
    for (const id of queryState.trail) {
      const node = nodeById.get(id);
      if (!node?.visible) continue;
      if (!started) {
        ctx.moveTo(node.sx, node.sy);
        started = true;
      } else {
        ctx.lineTo(node.sx, node.sy);
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  const anchors = currentBundleAnchors();
  // Curved links first. At rest only the strongest fifth by weight is drawn;
  // hovering any node reveals the rest. Curves leave and enter through shared
  // endpoint anchors, so they stay bundled rather than fanning across the brain.
  ctx.globalAlpha = 1;
  ctx.lineCap = "round";
  for (const link of links) {
    const { a, b } = link;
    if (!a.visible || !b.visible) continue;
    if (!light && !link.defaultVisible) continue;
    const ta = tierOf(a);
    const tb = tierOf(b);
    const curve = linkCurve(link, anchors);
    const lit = Boolean(light) && ta > 0 && tb > 0;
    ctx.strokeStyle =
      ta === 0 || tb === 0 ? DIM_LINK : !light ? LINK : lit ? LINK_LIT : LINK_RELATED;
    ctx.lineWidth = 0.8;
    ctx.beginPath();
    ctx.moveTo(a.sx, a.sy);
    ctx.bezierCurveTo(curve.c1x, curve.c1y, curve.c2x, curve.c2y, b.sx, b.sy);
    ctx.stroke();

    if (!REDUCED_MOTION) {
      const tint = linkColor(link);
      ctx.globalAlpha = lit ? 0.14 : 0.07;
      ctx.fillStyle = lit ? "#e8f4ff" : tint;
      for (const t of [0.36, 0.68]) {
        const point = linkPoint(link, curve, t);
        ctx.beginPath();
        ctx.arc(point.x, point.y, 0.55, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.globalAlpha = 1;
    }
  }

  drawQuerySignals(querySignals, time);

  ctx.globalAlpha = 1;
  for (const node of nodes) {
    if (!node.visible) continue;
    const tier = tierOf(node);
    const color = tier === 0 ? DIM_NODE : starColor(node);
    const privateKey = node.kind === "key" && node.refs.length < 2;
    const inCore = light?.core.has(node.id) ?? false;
    const degree = adjacency.get(node.id)?.size ?? 0;
    const isHub = hubIds.has(node.id);
    const beatSpeed = REDUCED_MOTION ? 0 : state.hovered && inCore ? 4.4 : 1.35;
    const twinkle = REDUCED_MOTION
      ? 1
      : 0.84 + 0.16 * Math.sin(time * beatSpeed + node.phase);

    // Only the top ten hubs get a soft halo. Everything else stays a clean,
    // quiet ring, so the old noisy starburst does not return.
    if (tier > 0 && isHub) {
      const glow = glowFor(color);
      const glowRadius = Math.max(22, node.sr * 4);
      ctx.globalAlpha = (0.4 + 0.08 * tier) * twinkle;
      ctx.drawImage(glow, node.sx - glowRadius, node.sy - glowRadius, glowRadius * 2, glowRadius * 2);
    }

    // Hub dendrites are 12–20px long and clearly visible at default zoom.
    if (tier > 0 && isHub) {
      const branches = 3 + (degree % 3);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.fillStyle = color;
      ctx.lineWidth = 0.8;
      ctx.globalAlpha = 0.65 * tier;
      for (let index = 0; index < branches; index += 1) {
        const angle =
          node.phase + (index * Math.PI * 2) / branches + (node.kind === "key" ? 0.35 : 0);
        const length = 16 + (index % 3) * 2;
        const endX = node.sx + Math.cos(angle) * length;
        const endY = node.sy + Math.sin(angle) * length;
        const midX =
          node.sx +
          Math.cos(angle) * length * 0.5 +
          Math.cos(angle + Math.PI / 2) * length * 0.09;
        const midY =
          node.sy +
          Math.sin(angle) * length * 0.5 +
          Math.sin(angle + Math.PI / 2) * length * 0.09;
        ctx.beginPath();
        ctx.moveTo(
          node.sx + Math.cos(angle) * node.sr * 0.78,
          node.sy + Math.sin(angle) * node.sr * 0.78,
        );
        ctx.quadraticCurveTo(midX, midY, endX, endY);
        ctx.stroke();
        ctx.beginPath();
        ctx.arc(endX, endY, 0.45, 0, Math.PI * 2);
        ctx.fill();
        for (const fork of [-0.5, 0.5]) {
          ctx.beginPath();
          ctx.moveTo(endX, endY);
          ctx.lineTo(
            endX + Math.cos(angle + fork) * 4,
            endY + Math.sin(angle + fork) * 4,
          );
          ctx.stroke();
        }
      }
      ctx.restore();
    }
    if (tier > 0 && !isHub) {
      ctx.globalAlpha = 0.3 * tier;
      ctx.strokeStyle = color;
      ctx.lineWidth = 0.55;
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, node.sr + 1.7, 0, Math.PI * 2);
      ctx.stroke();
    }

    ctx.globalAlpha =
      tier === 0 ? (privateKey ? 0.25 : 0.75) : privateKey ? 0.55 : Math.min(1, 0.75 + 0.25 * tier);
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(node.sx, node.sy, privateKey ? Math.max(1.1, node.sr * 0.68) : node.sr, 0, Math.PI * 2);
    ctx.fill();

    if (tier > 0 && node.kind === "conversation") {
      ctx.fillStyle = "rgba(248, 252, 255, 0.94)";
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, Math.max(1.4, node.sr * 0.34), 0, Math.PI * 2);
      ctx.fill();
    }

    if (tier > 0 && node.kind === "key" && node.refs.length >= 2) {
      ctx.strokeStyle = KEY_SHARED;
      ctx.globalAlpha = 0.5 * tier;
      ctx.lineWidth = 0.7;
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, node.sr + 2.6, 0, Math.PI * 2);
      ctx.stroke();
    }

    if (light && tier > 0 && node.kind === "conversation" && node !== anchor) {
      ctx.strokeStyle = "rgba(232, 244, 255, 0.55)";
      ctx.globalAlpha = 0.55;
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, node.sr + 2.6, 0, Math.PI * 2);
      ctx.stroke();
    }

    const queryCurrent = queryLive && queryState.current.has(node.id);
    const queryVisited =
      queryLive && !queryCurrent && queryState.visited.has(node.id);
    const querySource = querySourcesLit && queryState.sources.has(node.id);
    const pulse = REDUCED_MOTION
      ? 1
      : 0.72 + 0.28 * Math.sin(time * 5.2 + node.phase);
    if (queryCurrent || querySource) {
      if (queryCurrent) {
        for (const offset of [0, 0.5]) {
          const wave = REDUCED_MOTION ? 0.35 : (time * 0.9 + node.phase + offset) % 1;
          ctx.strokeStyle = starColor(node);
          ctx.globalAlpha = (1 - wave) * 0.55;
          ctx.lineWidth = 1.1;
          ctx.beginPath();
          ctx.arc(node.sx, node.sy, node.sr + 6 + wave * 21, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.globalAlpha = 1;
      }
      const glow = glowFor(starColor(node));
      const glowRadius = Math.max(28, node.sr * 6) * (0.9 + 0.2 * pulse);
      ctx.globalAlpha = querySource ? 0.5 : 0.34 + 0.2 * pulse;
      ctx.drawImage(
        glow,
        node.sx - glowRadius,
        node.sy - glowRadius,
        glowRadius * 2,
        glowRadius * 2,
      );
      ctx.globalAlpha = 1;
      ctx.strokeStyle = "#e8f4ff";
      ctx.lineWidth = querySource ? 1.8 : 1.3 + 0.5 * pulse;
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, node.sr + 7 + (queryCurrent ? pulse * 1.8 : 0), 0, Math.PI * 2);
      ctx.stroke();
      if (queryCurrent && queryState.phase === "verifying") {
        // Focus reticle around the note currently being verified.
        ctx.strokeStyle = "#f2c46d";
        ctx.lineWidth = 1.1;
        ctx.save();
        ctx.setLineDash([3, 5]);
        ctx.lineDashOffset = REDUCED_MOTION ? 0 : -time * 18;
        ctx.beginPath();
        ctx.arc(node.sx, node.sy, node.sr + 12 + pulse * 2, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
        const reach = node.sr + 16 + pulse * 2;
        ctx.beginPath();
        for (const angle of [0, Math.PI / 2, Math.PI, (3 * Math.PI) / 2]) {
          const cx = Math.cos(angle);
          const cy = Math.sin(angle);
          ctx.moveTo(node.sx + cx * reach, node.sy + cy * reach);
          ctx.lineTo(node.sx + cx * (reach + 5), node.sy + cy * (reach + 5));
        }
        ctx.stroke();
      } else if (queryCurrent) {
        ctx.strokeStyle = "rgba(95, 230, 255, 0.55)";
        ctx.lineWidth = 1;
        ctx.save();
        ctx.setLineDash([2, 5]);
        ctx.lineDashOffset = REDUCED_MOTION ? 0 : -time * 16;
        ctx.beginPath();
        ctx.arc(node.sx, node.sy, node.sr + 12 + pulse * 2, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
      if (querySource) {
        const index = queryState.sourceIndex.get(node.id);
        if (index !== undefined) {
          const bx = node.sx + node.sr + 10;
          const by = node.sy - node.sr - 10;
          ctx.save();
          ctx.globalAlpha = 1;
          ctx.fillStyle = "#04060b";
          ctx.strokeStyle = "#5fe6ff";
          ctx.lineWidth = 1;
          ctx.beginPath();
          ctx.arc(bx, by, 7, 0, Math.PI * 2);
          ctx.fill();
          ctx.stroke();
          ctx.fillStyle = "#e8f4ff";
          ctx.font = `10px ${MONO}`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(String(index + 1), bx, by + 0.5);
          ctx.restore();
        }
      }
    } else if (queryVisited) {
      ctx.strokeStyle = "#5fe6ff";
      ctx.globalAlpha = 0.42 + 0.16 * pulse;
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, node.sr + 4 + pulse, 0, Math.PI * 2);
      ctx.stroke();
    } else if (queryLive && relatedIds.has(node.id)) {
      ctx.strokeStyle = "rgba(95, 230, 255, 0.65)";
      ctx.globalAlpha = 0.28 + 0.2 * pulse;
      ctx.lineWidth = 0.8;
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, node.sr + 3.5 + pulse * 1.6, 0, Math.PI * 2);
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    if (node === state.hovered) {
      ctx.globalAlpha = 1;
      ctx.strokeStyle = "#e8f4ff";
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, node.sr + 5, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  // The clicked star last, with an orbit ring.
  if (state.focused?.visible) {
    const node = state.focused;
    const color = starColor(node);
    ctx.globalAlpha = 1;
    ctx.fillStyle = color;
    ctx.beginPath();
    ctx.arc(node.sx, node.sy, node.sr, 0, Math.PI * 2);
    ctx.fill();
    if (node.kind === "conversation") {
      ctx.fillStyle = "rgba(248, 252, 255, 0.94)";
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, Math.max(1.4, node.sr * 0.34), 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.strokeStyle = "#e8f4ff";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.arc(node.sx, node.sy, node.sr + 7, 0, Math.PI * 2);
    ctx.stroke();
    if (!REDUCED_MOTION) {
      ctx.save();
      ctx.strokeStyle = color;
      ctx.globalAlpha = 0.75;
      ctx.lineWidth = 1;
      ctx.setLineDash([2, 6]);
      ctx.lineDashOffset = -time * 14;
      ctx.beginPath();
      ctx.arc(node.sx, node.sy, node.sr + 11, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
    }
  }
  ctx.globalAlpha = 1;

  if (light) {
    drawLabels(tierOf, anchors, light.core);
  } else {
    lastLabels = [];
    labelCache = null;
  }
  const perf = window.__brainPerf;
  if (perf) {
    perf.lastDrawAt = performance.now();
    perf.lastDrawMs = perf.lastDrawAt - drawStarted;
    perf.draws.push(perf.lastDrawMs);
    if (perf.draws.length > 200) perf.draws.shift();
  }
}

function truncateLabel(text: string, maxWidth: number): string {
  if (ctx.measureText(text).width <= maxWidth) return text;
  let low = 0;
  let high = text.length;
  while (low < high) {
    const middle = Math.ceil((low + high) / 2);
    const candidate = `${text.slice(0, middle).trimEnd()}…`;
    if (ctx.measureText(candidate).width <= maxWidth) low = middle;
    else high = middle - 1;
  }
  return `${text.slice(0, Math.max(1, low)).trimEnd()}…`;
}

type LabelBox = { x: number; y: number; w: number; h: number };

function wrapLabel(text: string, maxWidth: number, kind: string): string[] {
  if (kind === "key") return [truncateLabel(text, maxWidth)];
  const words = text.split(/\\s+/).filter(Boolean);
  const lines: string[] = [];
  let line = "";
  for (const word of words) {
    const candidate = line ? `${line} ${word}` : word;
    if (ctx.measureText(candidate).width <= maxWidth || !line) {
      line = candidate;
      continue;
    }
    lines.push(line);
    line = word;
    if (lines.length >= 2) break;
  }
  if (line && lines.length < 2) lines.push(line);
  if (!lines.length) lines.push(truncateLabel(text, maxWidth));
  if (lines.length > 1) lines[1] = truncateLabel(lines[1]!, maxWidth);
  return lines;
}

type LabelPlacement = {
  node: GraphNode;
  text: string;
  box: LabelBox;
  lines: string[];
  align: CanvasTextAlign;
  textX: number;
  textY: number;
  alpha: number;
  font: string;
  distance: number;
  leader: boolean;
};

let lastLabels: LabelPlacement[] = [];

type LabelCache = {
  key: string;
  labels: LabelPlacement[];
  layer: HTMLCanvasElement;
};
type AnchorCache = {
  key: string;
  anchors: Map<string, { x: number; y: number }>;
};
let labelCache: LabelCache | null = null;
let anchorCache: AnchorCache | null = null;

function graphViewKey(): string {
  return [
    view.width,
    view.height,
    view.scale,
    view.ox,
    view.oy,
  ].join("|");
}

function labelCacheKey(): string {
  return [
    graphViewKey(),
    state.hovered?.id ?? "",
    state.focused?.id ?? "",
  ].join("|");
}

function currentBundleAnchors(): Map<string, { x: number; y: number }> {
  const key = graphViewKey();
  if (anchorCache?.key === key) return anchorCache.anchors;
  const anchors = bundleAnchors();
  anchorCache = { key, anchors };
  return anchors;
}

function overlapBox(left: LabelBox, right: LabelBox): boolean {
  return (
    left.x < right.x + right.w &&
    left.x + left.w > right.x &&
    left.y < right.y + right.h &&
    left.y + left.h > right.y
  );
}

/** A label has to sit wholly inside a hemisphere's safe interior. */
function labelInsideBrain(box: LabelBox): boolean {
  if (view.scale <= 0) return false;
  const points = [
    { x: box.x, y: box.y },
    { x: box.x + box.w, y: box.y },
    { x: box.x, y: box.y + box.h },
    { x: box.x + box.w, y: box.y + box.h },
    { x: box.x + box.w / 2, y: box.y },
    { x: box.x + box.w, y: box.y + box.h / 2 },
    { x: box.x + box.w / 2, y: box.y + box.h },
    { x: box.x, y: box.y + box.h / 2 },
  ];
  for (const point of points) {
    const wx = (point.x - view.ox) / (WORLD * view.scale);
    const wy = (point.y - view.oy) / (WORLD * view.scale);
    if (!pointInBrain(wx, wy)) return false;
  }
  return true;
}

function labelHitsLink(
  box: LabelBox,
  anchors: Map<string, { x: number; y: number }>,
): boolean {
  for (const link of links) {
    if (!link.a.visible || !link.b.visible) continue;
    const curve = linkCurve(link, anchors);
    for (let step = 0; step <= 20; step += 1) {
      const point = linkPoint(link, curve, step / 20);
      if (
        point.x >= box.x &&
        point.x <= box.x + box.w &&
        point.y >= box.y &&
        point.y <= box.y + box.h
      ) {
        return true;
      }
    }
  }
  return false;
}

function leaderEnd(node: GraphNode, box: LabelBox): { x: number; y: number } {
  const centerX = box.x + box.w / 2;
  const centerY = box.y + box.h / 2;
  const dx = centerX - node.sx;
  const dy = centerY - node.sy;
  if (Math.abs(dx) < 1e-6 && Math.abs(dy) < 1e-6) {
    return { x: centerX, y: centerY };
  }
  const tx = Math.abs(dx) < 1e-6 ? Infinity : box.w / 2 / Math.abs(dx);
  const ty = Math.abs(dy) < 1e-6 ? Infinity : box.h / 2 / Math.abs(dy);
  const scale = Math.min(tx, ty);
  return { x: centerX - dx * scale, y: centerY - dy * scale };
}

function drawLabels(
  tierOf: (node: GraphNode) => number,
  anchors: Map<string, { x: number; y: number }>,
  core?: Set<string>,
): void {
  ctx.textBaseline = "top";
  const cacheKey = labelCacheKey();
  if (labelCache?.key === cacheKey) {
    lastLabels = labelCache.labels;
    ctx.drawImage(labelCache.layer, 0, 0, view.width, view.height);
    return;
  }
  const zoomFade = Math.max(
    0,
    Math.min(1, (view.scale - LABEL_FADE_START) / (LABEL_FADE_END - LABEL_FADE_START)),
  );
  const priority = (node: GraphNode): number => {
    if (node === state.focused || node === state.hovered) return 10000;
    if (core?.has(node.id)) return 9000;
    const tier = tierOf(node);
    if (tier === 0) return 0;
    const degree = adjacency.get(node.id)?.size ?? 0;
    return (node.kind === "conversation" ? 2000 : 1000) + degree * 10 + node.sr;
  };

  const placed: LabelBox[] = [];
  // Reserve every visible node so a label can never sit on a circle.
  for (const node of nodes) {
    if (!node.visible) continue;
    const reach = node.sr + 3;
    placed.push({ x: node.sx - reach, y: node.sy - reach, w: reach * 2, h: reach * 2 });
  }

  const eligible = nodes
    .filter((node) => node.visible && tierOf(node) >= 1)
    .filter(
      (node) =>
        node.kind === "conversation" ||
        node === state.focused ||
        node === state.hovered ||
        Boolean(core?.has(node.id) && node.kind === "key") ||
        node.kind === "key",
    );

  const named = eligible
    .map((node) => {
      const forced =
        node === state.focused ||
        node === state.hovered ||
        Boolean(core?.has(node.id));
      const alpha = forced
        ? 1
        : node.kind === "conversation"
          ? Math.max(0.82, zoomFade)
          : Math.max(0.72, zoomFade) * (node.refs.length >= 2 ? 1 : 0.86);
      return { node, alpha };
    })
    .filter((item) => item.alpha > 0.02)
    .sort((left, right) => priority(right.node) - priority(left.node));

  const selected: LabelPlacement[] = [];
  for (const { node, alpha } of named) {
    const fontSize = node.kind === "conversation" ? 13 : 10;
    ctx.font = node.kind === "conversation" ? `${fontSize}px ${SERIF}` : `${fontSize}px ${MONO}`;
    const widths = node.kind === "conversation" ? [280, 240, 200] : [300, 250, 200];
    let chosen: {
      text: string;
      lines: string[];
      box: LabelBox;
      align: CanvasTextAlign;
      textX: number;
      distance: number;
    } | null = null;

    for (const maxWidth of widths) {
      const source =
        node.label.length > 40
          ? `${node.label.slice(0, 40).trimEnd()}…`
          : node.label;
      const lines = wrapLabel(source, maxWidth, node.kind);
      const text = lines.join(" ");
      const width = Math.max(...lines.map((line) => ctx.measureText(line).width));
      const boxW = width + 6;
      const boxH = lines.length * fontSize + (lines.length - 1) * 2 + 6;
      const candidates: Array<{
        text: string;
        lines: string[];
        box: LabelBox;
        align: CanvasTextAlign;
        textX: number;
        distance: number;
      }> = [];
      // Nearest first. A wider free ring is searched only after the close
      // spots have failed; the final leader makes distant placements explicit.
      for (const distance of [3, 7, 12, 18, 26, 36, 48, 62, 78, 96, 120, 150]) {
        const offset = node.sr + distance;
        const centerY = node.sy - boxH / 2;
        const right: LabelBox = {
          x: node.sx + offset,
          y: centerY,
          w: boxW,
          h: boxH,
        };
        const left: LabelBox = {
          x: node.sx - offset - boxW,
          y: centerY,
          w: boxW,
          h: boxH,
        };
        const above: LabelBox = {
          x: node.sx - boxW / 2,
          y: node.sy - offset - boxH,
          w: boxW,
          h: boxH,
        };
        const below: LabelBox = {
          x: node.sx - boxW / 2,
          y: node.sy + offset,
          w: boxW,
          h: boxH,
        };
        for (const [box, align, textX] of [
          [right, "left", right.x + 3],
          [left, "right", left.x + left.w - 3],
          [above, "center", above.x + above.w / 2],
          [below, "center", below.x + below.w / 2],
        ] as const) {
          if (!labelInsideBrain(box)) continue;
          if (placed.some((other) => overlapBox(box, other))) continue;
          if (labelHitsLink(box, anchors)) continue;
          candidates.push({
            text,
            lines,
            box,
            align: align as CanvasTextAlign,
            textX,
            distance,
          });
        }
      }
      if (candidates.length) {
        candidates.sort((left, right) => left.distance - right.distance);
        chosen = candidates[0]!;
        break;
      }
    }
    if (!chosen && node.kind === "conversation") {
      const maxWidth = widths[0]!;
      const source =
        node.label.length > 40
          ? `${node.label.slice(0, 40).trimEnd()}…`
          : node.label;
      const lines = wrapLabel(source, maxWidth, node.kind);
      const boxW = Math.max(...lines.map((line) => ctx.measureText(line).width)) + 6;
      const boxH = lines.length * fontSize + (lines.length - 1) * 2 + 6;
      const minX = BRAIN_BOUNDS.minX * WORLD * view.scale + view.ox;
      const maxX = BRAIN_BOUNDS.maxX * WORLD * view.scale + view.ox;
      const minY = BRAIN_BOUNDS.minY * WORLD * view.scale + view.oy;
      const maxY = BRAIN_BOUNDS.maxY * WORLD * view.scale + view.oy;
      let best: { box: LabelBox; distance: number } | null = null;
      for (let y = minY + 8; y <= maxY - boxH - 8; y += 8) {
        for (let x = minX + 8; x <= maxX - boxW - 8; x += 12) {
          const box = { x, y, w: boxW, h: boxH };
          if (!labelInsideBrain(box)) continue;
          if (placed.some((other) => overlapBox(box, other))) continue;
          if (labelHitsLink(box, anchors)) continue;
          const distance = Math.hypot(x + boxW / 2 - node.sx, y + boxH / 2 - node.sy);
          if (!best || distance < best.distance) best = { box, distance };
        }
      }
      if (best) {
        chosen = {
          text: lines.join(" "),
          lines,
          box: best.box,
          align: "left",
          textX: best.box.x + 3,
          distance: best.distance,
        };
      }
    }
    if (!chosen) continue;

    placed.push(chosen.box);
    selected.push({
      node,
      text: chosen.text,
      lines: chosen.lines,
      box: chosen.box,
      align: chosen.align,
      textX: chosen.textX,
      textY: chosen.box.y + 2,
      alpha,
      font:
        node.kind === "conversation"
          ? `${fontSize}px ${SERIF}`
          : `${fontSize}px ${MONO}`,
      distance: chosen.distance,
      leader: chosen.distance > LABEL_LEADER_DISTANCE,
    });
  }
  const layer = document.createElement("canvas");
  layer.width = Math.max(1, Math.ceil(view.width * view.dpr));
  layer.height = Math.max(1, Math.ceil(view.height * view.dpr));
  const layerCtx = layer.getContext("2d")!;
  layerCtx.setTransform(view.dpr, 0, 0, view.dpr, 0, 0);
  layerCtx.textBaseline = "top";
  renderLabelPlacements(selected, layerCtx);
  labelCache = { key: cacheKey, labels: selected, layer };
  lastLabels = selected;
  ctx.drawImage(layer, 0, 0, view.width, view.height);
}

function renderLabelPlacements(
  selected: LabelPlacement[],
  target: CanvasRenderingContext2D = ctx,
): void {
  target.save();
  // Leaders are drawn before the label backgrounds so text stays crisp.
  target.strokeStyle = "rgba(190, 208, 224, 0.6)";
  target.lineWidth = 1;
  for (const item of selected) {
    if (!item.leader) continue;
    const end = leaderEnd(item.node, item.box);
    const dx = end.x - item.node.sx;
    const dy = end.y - item.node.sy;
    const length = Math.hypot(dx, dy) || 1;
    const startX = item.node.sx + (dx / length) * (item.node.sr + 1);
    const startY = item.node.sy + (dy / length) * (item.node.sr + 1);
    target.beginPath();
    target.moveTo(startX, startY);
    target.lineTo(end.x, end.y);
    target.stroke();
  }

  for (const item of selected) {
    const { node, box } = item;
    target.shadowBlur = 0;
    target.globalAlpha = 0.72;
    target.fillStyle = "#04060b";
    target.fillRect(box.x - 1, box.y - 1, box.w + 2, box.h + 2);
    target.font = item.font;
    target.shadowBlur = 0;
    target.globalAlpha = item.alpha;
    target.textAlign = item.align;
    target.fillStyle =
      node.kind === "conversation"
        ? "#e8f4ff"
        : node.refs.length >= 2
          ? KEY_SHARED
          : "#9aa9b8";
    const lineHeight = Number.parseFloat(item.font);
    item.lines.forEach((line, index) => {
      target.fillText(line, item.textX, item.textY + index * (lineHeight + 2));
    });
    target.globalAlpha = 1;
  }
  target.restore();
  target.globalAlpha = 1;
}

type DebugSnapshot = {
  width: number;
  height: number;
  scale: number;
  nodes: Array<{ id: string; kind: string; x: number; y: number; r: number }>;
  labels: Array<{
    id: string;
    text: string;
    x: number;
    y: number;
    w: number;
    h: number;
    distance: number;
    leader: boolean;
    inside: boolean;
  }>;
  links: Array<{
    a: string;
    b: string;
    defaultVisible: boolean;
    points: Array<{ x: number; y: number }>;
  }>;
  query: {
    active: boolean;
    phase: string;
    current: string[];
    visited: string[];
    sources: string[];
  };
};

function brainDebug(): DebugSnapshot {
  const anchors = currentBundleAnchors();
  const visibleLinks = links.filter((link) =>
    link.a.visible || link.b.visible,
  );
  return {
    width: view.width,
    height: view.height,
    scale: view.scale,
    query: {
      active: queryState.active,
      phase: queryState.phase,
      current: [...queryState.current],
      visited: [...queryState.visited],
      sources: [...queryState.sources],
    },
    nodes: nodes
      .filter((node) => node.visible)
      .map((node) => ({
        id: node.id,
        kind: node.kind,
        x: node.sx,
        y: node.sy,
        r: node.sr,
      })),
    labels: lastLabels.map((item) => ({
      id: item.node.id,
      text: item.text,
      x: item.box.x,
      y: item.box.y,
      w: item.box.w,
      h: item.box.h,
      distance: item.distance,
      leader: item.leader,
      inside: labelInsideBrain(item.box),
    })),
    links: visibleLinks.map((link) => {
      const curve = linkCurve(link, anchors);
      return {
        a: link.a.id,
        b: link.b.id,
        defaultVisible: link.defaultVisible,
        points: Array.from({ length: 21 }, (_, index) => linkPoint(link, curve, index / 20)),
      };
    }),
  };
}

type BrainPerf = {
  draws: number[];
  lastDrawAt: number;
  lastDrawMs: number;
};

declare global {
  interface Window {
    __brainDebug?: () => DebugSnapshot;
    __brainPerf?: BrainPerf;
  }
}
window.__brainDebug = brainDebug;
window.__brainPerf = { draws: [], lastDrawAt: 0, lastDrawMs: 0 };

let renderQueued = false;
let queryAnimFrame = 0;
let queryAnimLast = 0;

/** Repaint only when something changed; the graph is otherwise idle. */
function scheduleRender(): void {
  if (renderQueued) return;
  renderQueued = true;
  requestAnimationFrame(() => {
    renderQueued = false;
    draw();
  });
}

function startQueryAnimation(): void {
  if (REDUCED_MOTION || queryAnimFrame) return;
  const tick = (now: number): void => {
    if (!queryState.active) {
      queryAnimFrame = 0;
      return;
    }
    if (now - queryAnimLast >= 40) {
      queryAnimLast = now;
      draw();
    }
    queryAnimFrame = requestAnimationFrame(tick);
  };
  queryAnimFrame = requestAnimationFrame(tick);
}

function stopQueryAnimation(): void {
  if (queryAnimFrame) cancelAnimationFrame(queryAnimFrame);
  queryAnimFrame = 0;
}

function nodeAt(px: number, py: number): GraphNode | null {
  let best: GraphNode | null = null;
  let bestDistance = Infinity;
  for (const node of nodes) {
    if (!node.visible) continue;
    const distance = Math.hypot(node.sx - px, node.sy - py);
    // A 12px target keeps a tiny node reachable; conversations win ties.
    const reach = Math.max(node.sr + 4, 12);
    const score = distance - (node.kind === "conversation" ? 4 : 0);
    if (distance <= reach && score < bestDistance) {
      best = node;
      bestDistance = score;
    }
  }
  return best;
}

/* ---------- tooltip ---------- */

function showTip(node: GraphNode, x: number, y: number): void {
  tip.replaceChildren();
  if (node.kind === "conversation") {
    tip.append(
      el("div", { class: "name", text: node.label }),
      el("div", {
        class: "meta",
        text:
          `${node.cluster ?? "unfiled"} · ` +
          `${node.started_at ? node.started_at.slice(0, 16).replace("T", " ") : "?"} · ` +
          `${fmtDuration(node.duration_s)} · ${adjacency.get(node.id)?.size ?? 0} keys`,
      }),
    );
  } else {
    tip.append(
      el("div", { class: "name", text: node.label }),
      el("div", {
        class: "meta",
        text:
          `search key · ${node.refs.length} conversation${node.refs.length === 1 ? "" : "s"}` +
          (node.refs.length >= 2 ? " · shared" : ""),
      }),
    );
  }
  tip.classList.add("show");
  const rect = tip.getBoundingClientRect();
  tip.style.left = `${Math.max(8, Math.min(x + 14, view.width - rect.width - 10))}px`;
  tip.style.top = `${Math.max(8, Math.min(y + 14, view.height - rect.height - 10))}px`;
}

function hideTip(): void {
  tip.classList.remove("show");
}

/* ---------- panel ---------- */

function openPanel(node: GraphNode): void {
  panel.classList.remove("answer-mode");
  backdrop.classList.remove("answer-mode");
  panel.style.setProperty(
    "--panel-accent",
    node.kind === "key" ? (node.refs.length >= 2 ? KEY_SHARED : "#8294a8") : clusterColor(node.cluster),
  );
  const section = (heading: string, ...content: unknown[]): HTMLElement =>
    el("section", { class: "panel-section" }, el("h3", { text: heading }), ...content);

  if (node.kind === "key") {
    const mentions = node.refs
      .map((id) => nodeById.get(`c:${id}`))
      .filter((other): other is GraphNode => Boolean(other))
      .sort((left, right) => (right.started_at ?? "").localeCompare(left.started_at ?? ""));
    panelBody.replaceChildren(
      el(
        "div",
        {},
        el("div", {
          class: "eyebrow",
          text: `search key · ${mentions.length} conversation${mentions.length === 1 ? "" : "s"}`,
        }),
        el("h2", { text: node.label }),
      ),
      section(
        "Mentioned in",
        el(
          "ul",
          { class: "related" },
          mentions.map((other) =>
            el(
              "li",
              {},
              el(
                "button",
                { type: "button", onclick: () => setFocus(other) },
                el("span", { text: other.label }),
                el("span", {
                  class: "shares",
                  text:
                    `${other.started_at ? other.started_at.slice(0, 16).replace("T", " ") : "?"} · ` +
                    fmtDuration(other.duration_s),
                }),
              ),
            ),
          ),
        ),
      ),
    );
  } else {
    const id = node.refs[0]!;
    panelBody.replaceChildren(
      el(
        "div",
        {},
        el("div", { class: "eyebrow", text: node.cluster ?? "unfiled" }),
        el("h2", { text: node.label }),
      ),
      el("div", { class: "panel-loading", text: "loading…" }),
    );
    void loadConversation(id, node);
  }
  panel.classList.add("open");
  backdrop.classList.add("open");
  backdrop.setAttribute("aria-hidden", "false");
  document.body.classList.add("panel-open");
  panel.setAttribute("aria-hidden", "false");
  panel.scrollTop = 0;
}

/** Fill the open panel for a conversation. A late reply for a closed panel is dropped. */
async function loadConversation(id: string, node: GraphNode): Promise<void> {
  try {
    const response = await fetch(`/api/conversation/${encodeURIComponent(id)}`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const row = (await response.json()) as Conversation;
    if (state.focused !== node) return;
    renderConversation(row, node);
  } catch (error) {
    if (state.focused !== node) return;
    panelBody.replaceChildren(
      el(
        "div",
        {},
        el("div", { class: "eyebrow", text: node.cluster ?? "unfiled" }),
        el("h2", { text: node.label }),
      ),
      el("div", { class: "panel-error", text: `Could not load that conversation: ${String(error)}` }),
    );
  }
}

function renderConversation(row: Conversation, node: GraphNode): void {
  const section = (heading: string, ...content: unknown[]): HTMLElement =>
    el("section", { class: "panel-section" }, el("h3", { text: heading }), ...content);

  const facts = el("dl", { class: "panel-facts" });
  const fact = (label: string, value: string | null | undefined): void => {
    if (!value) return;
    facts.append(el("dt", { text: label }), el("dd", { text: value }));
  };
  fact("when", fmtWhen(row.started_at, row.ended_at));
  fact("duration", fmtDuration(row.duration_s));

  // Related conversations, ranked by how many keys they share, with the keys
  // named. Read from the graph, so it needs nothing the panel has not fetched.
  const keys = row.keys ?? [];
  const shared = new Set<string>();
  const ties = new Map<string, { other: GraphNode; keys: string[] }>();
  for (const keyId of adjacency.get(node.id) ?? []) {
    const keyNode = nodeById.get(keyId)!;
    if ((adjacency.get(keyId)?.size ?? 0) < 2) continue;
    shared.add(keyNode.label.toLowerCase());
    for (const otherId of adjacency.get(keyId)!) {
      if (otherId === node.id) continue;
      const tie = ties.get(otherId) ?? { other: nodeById.get(otherId)!, keys: [] };
      tie.keys.push(keyNode.label);
      ties.set(otherId, tie);
    }
  }
  const related = [...ties.values()].sort((left, right) => right.keys.length - left.keys.length);

  const topics = row.topics ?? [];
  const entities = row.entities ?? [];
  const decisions = row.decisions ?? [];
  const questions = row.questions ?? [];
  const themes = row.themes ?? [];
  const bookSections = row.sections ?? [];
  const isBook = bookSections.length > 0;
  const chipRow = (values: string[]): HTMLElement =>
    el(
      "div",
      { class: "chips" },
      values.map((value) => el("span", { class: "chip", text: value })),
    );
  const briefGroup = (label: string, values: string[]): HTMLElement | null =>
    values.length
      ? el(
          "div",
          { class: "brief-group" },
          el("span", { class: "brief-label", text: label }),
          chipRow(values),
        )
      : null;
  const hasBrief = Boolean(
    row.gist || (isBook ? themes.length : topics.length || entities.length),
  );
  const brief = hasBrief
    ? el(
        "div",
        { class: "brief" },
        row.gist ? el("p", { class: "summary-lead brief-gist", text: row.gist }) : null,
        isBook ? briefGroup("Themes", themes) : briefGroup("Topics", topics),
        isBook ? null : briefGroup("Entities", entities),
      )
    : null;
  const briefList = (values: string[]): HTMLElement =>
    el(
      "ul",
      { class: "brief-list" },
      values.map((value) => el("li", { text: value })),
    );
  const keyChips =
    isBook || topics.length || entities.length
      ? null
      : el(
          "div",
          { class: "chips" },
          keys.map((key) =>
            el("span", {
              class: `chip${shared.has(key.toLowerCase()) ? " shared" : ""}`,
              text: key,
            }),
          ),
        );

  const evidenceList = (items: ConversationEvidence[]): HTMLElement =>
    el(
      "ul",
      { class: "brief-list book-evidence" },
      items.map((item) =>
        el(
          "li",
          {},
          el("span", { class: "book-evidence-id", text: item.id }),
          el("span", { text: item.text }),
          item.quote
            ? el("blockquote", {
                class: "book-quote",
                text: `“${item.quote}”`,
              })
            : null,
        ),
      ),
    );

  const renderBookSection = (book: ConversationSection): HTMLElement => {
    const label =
      book.topics.slice(0, 2).join(" · ") ||
      book.keys.slice(0, 2).join(" · ") ||
      book.id;
    const transcriptText =
      row.transcript?.slice(book.startChar, book.endChar) ?? "";
    const details = el("details", { class: "book-section" });
    details.append(
      el(
        "summary",
        { class: "book-section-summary" },
        el("span", { class: "book-section-id", text: book.id }),
        el("span", { class: "book-section-title", text: label }),
        el("span", {
          class: "book-section-count",
          text: `${book.decisions.length} decisions · ${book.questions.length} questions`,
        }),
      ),
    );
    const body = el("div", { class: "book-section-body" });
    if (book.summary) {
      body.append(el("p", { class: "summary-copy", text: book.summary }));
    }
    const appendGroup = (labelText: string, values: string[]): void => {
      const group = briefGroup(labelText, values);
      if (group) body.append(group);
    };
    appendGroup("Keys", book.keys);
    appendGroup("Aliases", book.aliases);
    if (book.decisions.length) {
      body.append(
        el(
          "div",
          { class: "book-group" },
          el("span", { class: "brief-label", text: "Decisions" }),
          evidenceList(book.decisions),
        ),
      );
    }
    if (book.questions.length) {
      body.append(
        el(
          "div",
          { class: "book-group" },
          el("span", { class: "brief-label", text: "Open questions" }),
          evidenceList(book.questions),
        ),
      );
    }
    if (transcriptText) {
      body.append(
        el(
          "div",
          { class: "book-group" },
          el("span", { class: "brief-label", text: "Transcript" }),
          transcriptBlock(transcriptText),
        ),
      );
    }
    details.append(body);
    return details;
  };

  const header = el(
    "div",
    {},
    el("div", { class: "eyebrow", text: `${node.cluster ?? "unfiled"} · ${row.status}` }),
    el("h2", { text: node.label }),
  );
  const summarySection = row.summary
    ? section("Summary", summaryBlock(row.summary, !row.gist))
    : null;
  const relatedSection = section(
    "Related — by shared search keys",
    related.length
      ? el(
          "ul",
          { class: "related" },
          related.map((tie) =>
            el(
              "li",
              {},
              el(
                "button",
                { type: "button", onclick: () => setFocus(tie.other) },
                el("span", { text: tie.other.label }),
                el("span", {
                  class: "shares",
                  text:
                    `${tie.other.started_at ? tie.other.started_at.slice(0, 16).replace("T", " ") : "?"} · ` +
                    `${fmtDuration(tie.other.duration_s)} · shares: ${tie.keys.join(", ")}`,
                }),
              ),
            ),
          ),
        )
      : el("p", {
          class: "cut",
          text: "No other conversation shares a search key with this one.",
        }),
  );

  const parts: Array<HTMLElement | null> = isBook
    ? [
        header,
        facts,
        brief,
        summarySection,
        section(
          `Conversation sections · ${bookSections.length}`,
          el("div", { class: "book-sections" }, ...bookSections.map(renderBookSection)),
        ),
        relatedSection,
      ]
    : [
        header,
        facts,
        brief,
        decisions.length ? section("Decisions", briefList(decisions)) : null,
        questions.length ? section("Open questions", briefList(questions)) : null,
        keyChips,
        summarySection,
        row.transcript ? section("Transcript", transcriptBlock(row.transcript)) : null,
        relatedSection,
      ];
  panelBody.replaceChildren(...parts.filter((part): part is HTMLElement => part !== null));
}

function closePanel(): void {
  panel.classList.remove("open", "answer-mode");
  backdrop.classList.remove("open", "answer-mode");
  backdrop.setAttribute("aria-hidden", "true");
  document.body.classList.remove("panel-open");
  panel.setAttribute("aria-hidden", "true");
  if (!queryState.active) clearQueryHighlight();
}

function clearQueryHighlight(): void {
  stopQueryAnimation();
  queryState.current.clear();
  queryState.considered.clear();
  queryState.visited.clear();
  queryState.trail.length = 0;
  queryState.sources.clear();
  queryState.sourceIndex.clear();
  queryState.hasSources = false;
  queryState.phase = "idle";
  labelCache = null;
  scheduleRender();
}

function setFocus(node: GraphNode | null): void {
  if (!queryState.active) clearQueryHighlight();
  state.focused = node;
  if (node?.kind === "conversation") {
    expansionId = node.id;
  } else if (node?.kind === "key") {
    // A key is revealed by one note; keep that note expanded, or fall back to
    // the first note that mentions the key.
    if (!expansionAnchor()) {
      const ref = node.refs.find((id) => drawBudget.has(`c:${id}`));
      expansionId = ref ? `c:${ref}` : null;
    }
  } else if (state.hovered?.kind === "conversation") {
    expansionId = state.hovered.id;
  } else if (state.hovered?.kind !== "key") {
    expansionId = null;
  }
  // The panel says everything the tooltip would, and the tooltip would sit on
  // top of the ring that marks the clicked node.
  hideTip();
  if (node) {
    openPanel(node);
  } else {
    closePanel();
  }
  scheduleRender();
}

/* ---------- ask memory bank ---------- */

function openAsk(): void {
  askOpen = true;
  askPanel.classList.add("open");
  askPanel.setAttribute("aria-hidden", "false");
  askScrim.classList.add("open");
  askScrim.setAttribute("aria-hidden", "false");
  askLaunch.classList.add("open");
  askLaunch.setAttribute("aria-expanded", "true");
  askLog.scrollTop = askLog.scrollHeight;
  window.setTimeout(() => {
    if (askOpen && !askBusy) askInput.focus({ preventScroll: true });
  }, 180);
}

function closeAsk(restoreFocus = true): void {
  if (!askOpen) return;
  askOpen = false;
  askPanel.classList.remove("open");
  askPanel.setAttribute("aria-hidden", "true");
  askScrim.classList.remove("open");
  askScrim.setAttribute("aria-hidden", "true");
  askLaunch.classList.remove("open");
  askLaunch.setAttribute("aria-expanded", "false");
  if (restoreFocus) askLaunch.focus({ preventScroll: true });
}

function showQueryHud(message: string, error = false): void {
  queryHud.textContent = message;
  queryHud.classList.toggle("error", error);
  queryHud.classList.add("show");
  askStatus.textContent = message;
}

function hideQueryHud(): void {
  queryHud.classList.remove("show", "error");
}

function beginQueryState(): void {
  stopQueryAnimation();
  queryState.active = true;
  queryState.phase = "checking";
  queryState.current.clear();
  queryState.considered.clear();
  queryState.visited.clear();
  queryState.trail.length = 0;
  queryState.sources.clear();
  queryState.sourceIndex.clear();
  queryState.hasSources = false;
  labelCache = null;
  scheduleRender();
}

function applyQueryProgress(event: QueryProgressEvent): void {
  if (!queryState.active) return;
  startQueryAnimation();
  const toId = (id: string): string => (id.startsWith("c:") ? id : `c:${id}`);
  const titleOf = (id: string): string => nodeById.get(toId(id))?.label ?? id;
  if (event.kind === "checking") {
    queryState.phase = "checking";
    queryState.current = new Set(
      event.ids
        .map(toId)
        .filter((id) => nodeById.get(id)?.kind === "conversation"),
    );
    queryState.considered = new Set(queryState.current);
    const names = [...queryState.current].map(
      (id) => nodeById.get(id)?.label ?? id,
    );
    const preview = names.slice(0, 2).join(" · ");
    showQueryHud(
      names.length === 1
        ? `Checking “${names[0]}”…`
        : names.length > 1
          ? `Checking ${names.length} notes · ${preview}${names.length > 2 ? " …" : ""}`
          : "Searching recorded conversations…",
    );
  } else if (event.kind === "verifying") {
    queryState.phase = "verifying";
    const id = toId(event.id);
    queryState.current = new Set([id]);
    queryState.considered.add(id);
    queryState.visited.add(id);
    if (queryState.trail.at(-1) !== id) queryState.trail.push(id);
    showQueryHud(`Verifying “${titleOf(event.id)}”…`);
  } else if (event.kind === "rejected") {
    queryState.current.delete(toId(event.id));
    showQueryHud(`Rejected “${titleOf(event.id)}” · stepping back…`);
  } else if (event.kind === "sources") {
    queryState.phase = "answering";
    queryState.current = new Set(
      event.ids.map(toId).filter((id) => nodeById.has(id)),
    );
    for (const id of queryState.current) {
      queryState.considered.add(id);
      queryState.visited.add(id);
    }
    const count = queryState.current.size;
    showQueryHud(
      count
        ? `Writing answer from ${count} source${count === 1 ? "" : "s"}…`
        : "Writing answer…",
    );
  }
  labelCache = null;
  scheduleRender();
}

function applyQueryResult(result: AskResult): void {
  stopQueryAnimation();
  queryState.active = false;
  queryState.phase = "done";
  queryState.current.clear();
  queryState.considered.clear();
  queryState.visited.clear();
  queryState.trail.length = 0;
  queryState.sources.clear();
  queryState.sourceIndex.clear();
  result.sessions.forEach((id, index) => {
    const nodeId = id.startsWith("c:") ? id : `c:${id}`;
    if (!nodeById.has(nodeId)) return;
    queryState.sources.add(nodeId);
    queryState.sourceIndex.set(nodeId, index);
  });
  queryState.hasSources = queryState.sources.size > 0;
  labelCache = null;
  scheduleRender();
}

function openAnswerPanel(
  question: string,
  body: string,
  sessions: string[],
  failed = false,
  verdict?: AskResult["verdict"],
): void {
  state.focused = null;
  expansionId = null;
  panel.classList.add("answer-mode");
  backdrop.classList.add("answer-mode");
  const sourceButtons = sessions.map((id, index) => {
    const node = nodeById.get(`c:${id}`);
    const title = node?.label ?? id;
    const meta = node
      ? `${node.started_at ? node.started_at.slice(0, 16).replace("T", " ") : "?"} · ${fmtDuration(node.duration_s)}`
      : "source conversation";
    const content = [
      el("span", { class: "answer-source-index", text: `[${index + 1}]` }),
      el(
        "span",
        { class: "answer-source-copy" },
        el("span", { class: "answer-source-title", text: title }),
        el("span", { class: "answer-source-meta", text: meta }),
      ),
    ];
    if (!node) return el("div", { class: "answer-source" }, ...content);
    return el(
      "button",
      {
        type: "button",
        class: "answer-source",
        onclick: () => setFocus(node),
      },
      ...content,
    );
  });
  const parts: Array<HTMLElement | null> = [
    el(
      "div",
      {},
      el("div", {
        class: "eyebrow",
        text: failed
          ? "query failed"
          : verdict === "related"
            ? `memory bank · related context · ${question}`
            : `memory bank answer · ${question}`,
      }),
      el("h2", { text: question }),
    ),
    el("div", {
      class: failed ? "answer-body ask-error" : "answer-body",
      text: body || "No answer returned.",
    }),
    sourceButtons.length
      ? el(
          "div",
          { class: "answer-sources" },
          el("div", {
            class: "answer-sources-label",
            text: `sources · ${sourceButtons.length}`,
          }),
          el("div", { class: "answer-sources-list" }, ...sourceButtons),
        )
      : null,
  ];
  panelBody.replaceChildren(
    ...parts.filter((part): part is HTMLElement => part !== null),
  );
  panel.classList.add("open");
  backdrop.classList.add("open");
  backdrop.setAttribute("aria-hidden", "false");
  document.body.classList.add("panel-open");
  panel.setAttribute("aria-hidden", "false");
  panel.scrollTop = 0;
  scheduleRender();
}

async function sendAsk(query: string): Promise<void> {
  const text = query.trim();
  if (!text || askBusy) return;
  askBusy = true;
  askInput.disabled = true;
  askSend.disabled = true;
  closeAsk(false);
  setFocus(null);
  state.hovered = null;
  expansionId = null;
  hideTip();
  beginQueryState();
  showQueryHud("Searching recorded conversations…");

  let settled = false;
  let hasProgress = false;
  let pollTimer = 0;
  const applyModelStatus = (status: {
    state?: string;
    preempted?: string | null;
  }): void => {
    if (settled) return;
    if (status.preempted === "asr") {
      showQueryHud("Pausing transcription — loading language model first…");
    } else if (status.preempted === "background-llm") {
      showQueryHud("Pausing background indexing — loading language model first…");
    } else if (status.state === "loading_llm") {
      showQueryHud("Loading language model (first query can take a few minutes)…");
    } else if (status.state === "llm" && !hasProgress) {
      showQueryHud("Searching recorded conversations…");
    }
  };
  const pollModelStatus = async (): Promise<void> => {
    if (settled) return;
    try {
      const response = await fetch("/api/model-status");
      if (response.ok) applyModelStatus(await response.json());
    } catch {
      // Status polling is informational only.
    }
    if (!settled) pollTimer = window.setTimeout(() => void pollModelStatus(), 500);
  };
  void pollModelStatus();

  try {
    const response = await fetch("/api/ask/stream", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ query: text }),
    });
    if (!response.ok || !response.body) {
      const payload = (await response.json().catch(() => ({}))) as {
        error?: string;
        detail?: string;
      };
      throw new Error(payload.detail ?? payload.error ?? `HTTP ${response.status}`);
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    const outcome: { result: AskResult | null; error: string } = {
      result: null,
      error: "",
    };
    const handleLine = (line: string): void => {
      if (!line) return;
      let message: {
        type?: string;
        event?: QueryProgressEvent;
        result?: AskResult;
        detail?: string;
      };
      try {
        message = JSON.parse(line) as typeof message;
      } catch {
        return;
      }
      if (message.type === "progress" && message.event) {
        hasProgress = true;
        applyQueryProgress(message.event);
      } else if (message.type === "result" && message.result) {
        outcome.result = message.result;
      } else if (message.type === "error") {
        outcome.error = message.detail ?? "ask failed";
      }
    };
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline = buffer.indexOf("\n");
      while (newline >= 0) {
        handleLine(buffer.slice(0, newline).trim());
        buffer = buffer.slice(newline + 1);
        newline = buffer.indexOf("\n");
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) handleLine(buffer.trim());
    if (outcome.error) throw new Error(outcome.error);
    const result = outcome.result;
    if (!result) throw new Error("query ended without an answer");
    applyQueryResult(result);
    hideQueryHud();
    openAnswerPanel(
      text,
      result.answer || "No answer returned.",
      result.sessions,
      false,
      result.verdict,
    );
  } catch (error) {
    stopQueryAnimation();
    queryState.active = false;
    queryState.phase = "idle";
    queryState.current.clear();
    queryState.considered.clear();
    queryState.visited.clear();
    queryState.trail.length = 0;
    queryState.sources.clear();
    queryState.sourceIndex.clear();
    queryState.hasSources = false;
    labelCache = null;
    scheduleRender();
    hideQueryHud();
    openAnswerPanel(
      text,
      `I couldn’t reach the memory tree: ${error instanceof Error ? error.message : String(error)}`,
      [],
      true,
    );
  } finally {
    settled = true;
    clearTimeout(pollTimer);
    askBusy = false;
    askInput.disabled = false;
    askSend.disabled = false;
    askInput.style.height = "";
  }
}

function resizeAskInput(): void {
  askInput.style.height = "auto";
  askInput.style.height = `${Math.min(askInput.scrollHeight, 120)}px`;
}

/* ---------- health ---------- */

async function checkHealth(): Promise<void> {
  try {
    const response = await fetch("/health");
    if (!response.ok) throw new Error(`health ${response.status}`);
    const body = (await response.json()) as { answer?: boolean };
    statusDot.classList.remove("bad");
    statusDot.classList.add("ok");
    statusText.textContent = body.answer ? "archive online" : "graph only";
    askLaunch.classList.toggle("unavailable", !body.answer);
    askLaunch.title = body.answer
      ? "Query your memory bank"
      : "Language model unavailable; start bun run dev with the model";
  } catch {
    statusDot.classList.remove("ok");
    statusDot.classList.add("bad");
    statusText.textContent = "offline";
    askLaunch.classList.add("unavailable");
  }
}

async function load(): Promise<void> {
  try {
    const response = await fetch("/api/neural");
    if (!response.ok) throw new Error(`neural ${response.status}`);
    build((await response.json()) as NeuralData);
    labelCache = null;
    anchorCache = null;
  } catch (error) {
    count.textContent = "graph unavailable";
    statusDot.classList.remove("ok");
    statusDot.classList.add("bad");
    statusText.textContent = "offline";
    console.error(error);
    return;
  }
  fit();
  count.textContent =
    `${totalConversations} conversations · ${totalKeys} keys · ` +
    `${totalLinks} links`;
}

/* ---------- input ---------- */

canvas.addEventListener("mousedown", (event) => {
  drag = { x: event.offsetX, y: event.offsetY, ox: view.ox, oy: view.oy, moved: false };
});

window.addEventListener("mousemove", (event) => {
  const rect = canvas.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  if (drag) {
    const dx = x - drag.x;
    const dy = y - drag.y;
    if (Math.hypot(dx, dy) > 4) drag.moved = true;
    view.ox = drag.ox + dx;
    view.oy = drag.oy + dy;
    hideTip();
    scheduleRender();
    return;
  }
  if (event.target !== canvas) {
    if (state.hovered) {
      state.hovered = null;
      if (state.focused?.kind === "conversation") expansionId = state.focused.id;
      else if (state.focused?.kind !== "key") expansionId = null;
      scheduleRender();
    }
    hideTip();
    return;
  }
  const node = nodeAt(x, y);
  if (node !== state.hovered) {
    state.hovered = node;
    if (node?.kind === "conversation") {
      expansionId = node.id;
    } else if (!node) {
      if (state.focused?.kind === "conversation") expansionId = state.focused.id;
      else if (state.focused?.kind !== "key") expansionId = null;
    }
    canvas.style.cursor = node ? "pointer" : "grab";
    scheduleRender();
  }
  if (node) showTip(node, x, y);
  else hideTip();
});

window.addEventListener("mouseup", (event) => {
  if (!drag) return;
  const moved = drag.moved;
  drag = null;
  if (moved || event.target !== canvas) return;
  const node = nodeAt(event.offsetX, event.offsetY);
  setFocus(node && node !== state.focused ? node : null);
});

canvas.addEventListener(
  "wheel",
  (event) => {
    event.preventDefault();
    zoomAt(event.offsetX, event.offsetY, event.deltaY < 0 ? 1.15 : 1 / 1.15);
    hideTip();
  },
  { passive: false },
);

$("zoom-in").addEventListener("click", () => zoomAt(view.width / 2, view.height / 2, 1.3));
$("zoom-out").addEventListener("click", () => zoomAt(view.width / 2, view.height / 2, 1 / 1.3));
$("zoom-fit").addEventListener("click", fit);
$("panel-close").addEventListener("click", () => setFocus(null));
backdrop.addEventListener("click", () => setFocus(null));

askLaunch.addEventListener("click", () => {
  if (askBusy) return;
  if (askOpen) closeAsk();
  else openAsk();
});
askClose.addEventListener("click", () => closeAsk());
askScrim.addEventListener("click", () => closeAsk());
askForm.addEventListener("submit", (event) => {
  event.preventDefault();
  if (askBusy) return;
  const query = askInput.value.trim();
  if (!query) return;
  askInput.value = "";
  askInput.style.height = "";
  void sendAsk(query);
});
askInput.addEventListener("keydown", (event) => {
  if (event.key !== "Enter" || event.shiftKey || event.isComposing) return;
  event.preventDefault();
  askForm.requestSubmit();
});
askInput.addEventListener("input", resizeAskInput);
for (const button of document.querySelectorAll<HTMLButtonElement>(
  ".ask-suggestions button",
)) {
  button.addEventListener("click", () => {
    if (askBusy) return;
    askInput.value = button.dataset.question ?? "";
    askForm.requestSubmit();
  });
}

window.addEventListener("keydown", (event) => {
  if (event.key !== "Escape") return;
  if (state.focused || (panel.classList.contains("open") && panel.classList.contains("answer-mode"))) {
    setFocus(null);
    return;
  }
  if (askOpen) closeAsk();
});

window.addEventListener("resize", resize);

resize();
void load();
void checkHealth();
setInterval(() => void checkHealth(), 15_000);
scheduleRender();
