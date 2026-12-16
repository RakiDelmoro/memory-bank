/**
 * Render the README hero GIF: the web UI brain silhouette (web/brain-cc0.png)
 * tinted into the graph's cyan language, with a slow-firing neuron network on
 * top. GitHub does not run CSS/SMIL animations in README SVGs, but it does play
 * animated GIFs.
 *
 * Run: bun scripts/make-readme-gif.mjs
 * Requires Playwright Chromium and ImageMagick (`convert`).
 */
import { chromium } from "playwright";
import { mkdirSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { spawnSync } from "node:child_process";

const ROOT = process.cwd();
const FRAME_DIR = join(ROOT, ".tmp-readme-frames");
const SIZE = 480;
const LOGICAL = 600;
const FRAMES = 36;
const FRAME_DELAY_MS = 130;
const LOOP_MS = FRAMES * FRAME_DELAY_MS;

const brainData = readFileSync(join(ROOT, "web", "brain-cc0.png")).toString("base64");

rmSync(FRAME_DIR, { recursive: true, force: true });
mkdirSync(FRAME_DIR, { recursive: true });

const html = `<!doctype html>
<html>
<head>
<style>
  html, body { margin: 0; width: ${SIZE}px; height: ${SIZE}px; overflow: hidden; background: transparent; }
  canvas { display: block; width: ${SIZE}px; height: ${SIZE}px; }
</style>
</head>
<body>
<canvas id="c" width="${SIZE}" height="${SIZE}"></canvas>
<script>
const SIZE = ${SIZE};
const W = ${LOGICAL};
const LOOP = ${LOOP_MS};
const TAU = Math.PI * 2;
const ICE = [226, 251, 255];
const PALETTE = [[94, 230, 168], [255, 107, 122], [245, 215, 110]];

const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");

// Same top-view brain as the web UI graph, tinted exactly like web/src/main.ts.
const brainArt = new Image();
brainArt.src = "data:image/png;base64,${brainData}";
let brainTint = null;
let brainGlow = null;

function buildBrain() {
  const layer = document.createElement("canvas");
  layer.width = brainArt.naturalWidth;
  layer.height = brainArt.naturalHeight;
  const target = layer.getContext("2d");
  target.drawImage(brainArt, 0, 0);
  const image = target.getImageData(0, 0, layer.width, layer.height);
  const data = image.data;
  for (let i = 0; i < data.length; i += 4) {
    const alpha = data[i + 3] / 255;
    const luminance = (data[i] + data[i + 1] + data[i + 2]) / 3;
    const ink = Math.max(0, 1 - luminance / 255);
    data[i] = 95;
    data[i + 1] = 230;
    data[i + 2] = 255;
    data[i + 3] = Math.round(255 * alpha * ink * 0.95);
  }
  target.putImageData(image, 0, 0);
  const glow = document.createElement("canvas");
  glow.width = layer.width;
  glow.height = layer.height;
  const glowCtx = glow.getContext("2d");
  glowCtx.filter = "blur(9px)";
  glowCtx.drawImage(layer, 0, 0);
  glowCtx.filter = "none";
  brainTint = layer;
  brainGlow = glow;
}

// Neuron positions across both hemispheres, in the 600x600 brain art space.
const nodes = [
  ["L1", 175, 122], ["L2", 230, 168], ["L3", 132, 198], ["L4", 214, 250],
  ["L5", 118, 282], ["L6", 184, 326], ["L7", 244, 360], ["L8", 136, 400],
  ["L9", 198, 450], ["L10", 152, 500], ["L11", 234, 520],
  ["R1", 426, 132], ["R2", 482, 190], ["R3", 366, 210], ["R4", 456, 270],
  ["R5", 350, 300], ["R6", 416, 336], ["R7", 474, 362], ["R8", 370, 410],
  ["R9", 438, 458], ["R10", 354, 490], ["R11", 408, 534],
].map(([id, x, y], index) => ({ id, x, y, index }));

const edges = [
  ["L1", "L2"], ["L1", "L3"], ["L2", "L4"], ["L3", "L5"], ["L4", "L5"],
  ["L4", "L6"], ["L4", "L7"], ["L5", "L6"], ["L5", "L8"], ["L6", "L7"],
  ["L6", "L8"], ["L6", "L9"], ["L7", "L11"], ["L8", "L10"], ["L9", "L10"],
  ["L9", "L11"],
  ["R1", "R2"], ["R1", "R3"], ["R2", "R4"], ["R3", "R5"], ["R4", "R5"],
  ["R5", "R6"], ["R4", "R6"], ["R4", "R7"], ["R5", "R8"], ["R6", "R8"],
  ["R6", "R9"], ["R7", "R9"], ["R8", "R10"], ["R8", "R9"], ["R9", "R11"],
  ["R10", "R11"],
];

const byId = new Map(nodes.map((node) => [node.id, node]));
const neighbours = new Map(nodes.map((node) => [node.id, []]));
for (const [a, b] of edges) {
  neighbours.get(a).push(b);
  neighbours.get(b).push(a);
}

// Firing wave: BFS depth from the top of each hemisphere, spread across the
// loop so a slow pulse sweeps down both hemispheres and then rests.
const depth = new Map();
const queue = [];
for (const seed of ["L1", "R1"]) {
  depth.set(seed, 0);
  queue.push(seed);
}
while (queue.length) {
  const id = queue.shift();
  for (const next of neighbours.get(id)) {
    if (depth.has(next)) continue;
    depth.set(next, depth.get(id) + 1);
    queue.push(next);
  }
}
const maxDepth = Math.max(...depth.values());
const SWEEP_MS = LOOP - 1700;
for (const node of nodes) {
  const side = node.id.startsWith("L") ? 0 : 210;
  const jitter = ((node.index * 97) % 17 - 8) * 8;
  const phase =
    side + (depth.get(node.id) / maxDepth) * (SWEEP_MS - side) + jitter;
  node.depth = depth.get(node.id);
  node.phase = ((phase % LOOP) + LOOP) % LOOP;
  node.radius = 5.4 + ((node.index * 53) % 13) / 8;
  node.color = PALETTE[node.index % PALETTE.length];
}

const links = [];
for (const [a, b] of edges) {
  const na = byId.get(a);
  const nb = byId.get(b);
  const dx = nb.x - na.x;
  const dy = nb.y - na.y;
  const length = Math.hypot(dx, dy);
  const bend = ((((na.index * 31 + nb.index * 17) % 21) - 10) / 10) * 0.16;
  const edge = {
    a: na,
    b: nb,
    cx: (na.x + nb.x) / 2 - dy * bend,
    cy: (na.y + nb.y) / 2 + dx * bend,
    length,
  };
  if (na.depth !== nb.depth) {
    // Pulse runs from the shallower neuron to the deeper one.
    edge.from = na.depth < nb.depth ? na : nb;
    edge.to = na.depth < nb.depth ? nb : na;
  } else {
    edge.from = na.index < nb.index ? na : nb;
    edge.to = na.index < nb.index ? nb : na;
  }
  const span = Math.max(420, edge.to.phase - edge.from.phase);
  edge.start = (edge.from.phase + 170) % LOOP;
  edge.travel = edge.from.depth === edge.to.depth ? 420 : Math.min(span * 0.78, 820);
  links.push(edge);
}
function pointOn(edge, p) {
  const q = 1 - p;
  return {
    x: q * q * edge.a.x + 2 * q * p * edge.cx + p * p * edge.b.x,
    y: q * q * edge.a.y + 2 * q * p * edge.cy + p * p * edge.b.y,
  };
}
function rgba(rgb, a) {
  return "rgba(" + rgb[0] + "," + rgb[1] + "," + rgb[2] + "," + a.toFixed(3) + ")";
}
function mix(a, b, t) {
  return [
    Math.round(a[0] + (b[0] - a[0]) * t),
    Math.round(a[1] + (b[1] - a[1]) * t),
    Math.round(a[2] + (b[2] - a[2]) * t),
  ];
}
function mod(x, m) {
  return ((x % m) + m) % m;
}
/** 0..1 envelope for a neuron firing, cycled over the loop. */
function fireAmount(phase, t) {
  const dt = mod(t - phase, LOOP);
  const rise = 0.26;
  const fall = 0.74;
  if (dt < rise) return Math.sin((dt / rise) * Math.PI * 0.5) ** 2;
  const tail = dt - rise;
  if (tail > 1150) return 0;
  return Math.max(0, 1 - tail / 1150) ** 2.2;
}

function drawBackground() {
  ctx.save();
  ctx.beginPath();
  ctx.roundRect(0, 0, W, W, 34);
  ctx.clip();
  ctx.fillStyle = "#07111c";
  ctx.fillRect(0, 0, W, W);
  ctx.restore();
}

function drawBrain() {
  ctx.save();
  ctx.globalCompositeOperation = "lighter";
  ctx.globalAlpha = 0.35;
  ctx.drawImage(brainGlow, 0, 0, W, W);
  ctx.restore();
  ctx.save();
  ctx.globalAlpha = 0.56;
  ctx.drawImage(brainTint, 0, 0, W, W);
  ctx.restore();
}

function drawEdges(t) {
  ctx.lineCap = "round";
  for (const edge of links) {
    ctx.beginPath();
    ctx.moveTo(edge.a.x, edge.a.y);
    ctx.quadraticCurveTo(edge.cx, edge.cy, edge.b.x, edge.b.y);
    const progress = mod(t - edge.start, LOOP) / edge.travel;
    const active = progress >= 0 && progress <= 1;
    const glow = active ? Math.sin(progress * Math.PI) : 0;
    const edgeColor = mix(edge.from.color, edge.to.color, 0.5);
    ctx.strokeStyle = rgba(edgeColor, 0.3 + glow * 0.28);
    ctx.lineWidth = 1.6 + glow * 0.55;
    ctx.stroke();

    if (!active) continue;
    // Colored comet along the dendrite, leaving the source and arriving at the target.
    const p = progress;
    const travelAlpha = Math.sin(p * Math.PI);
    const trail = 0.24;
    const p0 = Math.max(0, p - trail);
    const a0 = pointOn(edge, p0);
    const a1 = pointOn(edge, p);
    const headColor = mix(edge.to.color, ICE, 0.55);
    const grad = ctx.createLinearGradient(a0.x, a0.y, a1.x, a1.y);
    grad.addColorStop(0, rgba(edge.from.color, 0));
    grad.addColorStop(0.55, rgba(mix(edge.from.color, edge.to.color, 0.6), 0.55 * travelAlpha));
    grad.addColorStop(1, rgba(headColor, 0.95 * travelAlpha));
    ctx.beginPath();
    ctx.moveTo(a0.x, a0.y);
    ctx.lineTo(a1.x, a1.y);
    ctx.strokeStyle = grad;
    ctx.lineWidth = 3;
    ctx.stroke();

    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const halo = ctx.createRadialGradient(a1.x, a1.y, 0, a1.x, a1.y, 13);
    halo.addColorStop(0, rgba(headColor, 0.85 * travelAlpha));
    halo.addColorStop(0.4, rgba(edge.to.color, 0.45 * travelAlpha));
    halo.addColorStop(1, rgba(edge.to.color, 0));
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(a1.x, a1.y, 13, 0, TAU);
    ctx.fill();
    ctx.restore();
  }
}

function drawNeurons(t) {
  for (const node of nodes) {
    const fire = fireAmount(node.phase, t);
    const dt = mod(t - node.phase, LOOP);
    const ringT = dt < 1350 ? dt / 1350 : 1;
    const breathe = 0.5 + 0.5 * Math.sin(TAU * (t / LOOP) * 2 + node.index * 1.7);
    const r = node.radius * (1 + fire * 0.45);

    const color = node.color;
    const bright = mix(color, ICE, 0.35 + fire * 0.55);

    // Soft colored halo.
    ctx.save();
    ctx.globalCompositeOperation = "lighter";
    const haloR = r + 11 + fire * 19;
    const halo = ctx.createRadialGradient(node.x, node.y, 0, node.x, node.y, haloR);
    halo.addColorStop(0, rgba(bright, 0.42 + fire * 0.53));
    halo.addColorStop(0.34, rgba(color, 0.26 + fire * 0.45));
    halo.addColorStop(1, rgba(color, 0));
    ctx.fillStyle = halo;
    ctx.beginPath();
    ctx.arc(node.x, node.y, haloR, 0, TAU);
    ctx.fill();
    ctx.restore();

    // Firing ring expands and fades in the neuron's color.
    if (ringT < 1) {
      const ringR = r + 4 + ringT * 24;
      ctx.beginPath();
      ctx.arc(node.x, node.y, ringR, 0, TAU);
      ctx.strokeStyle = rgba(mix(color, ICE, 0.25), (1 - ringT) ** 2 * (0.8 + fire * 0.15));
      ctx.lineWidth = 2;
      ctx.stroke();
    }

    // Firing flare: short rays while the neuron peaks.
    if (fire > 0.06) {
      const spark = mix(color, ICE, 0.4);
      ctx.strokeStyle = rgba(spark, Math.min(1, fire * 1.2) * 0.75);
      ctx.lineWidth = 1.5;
      for (let ray = 0; ray < 4; ray += 1) {
        const angle = Math.PI / 4 + (ray * Math.PI) / 2;
        const inner = r + 2.5;
        const outer = inner + 4 + fire * 9;
        ctx.beginPath();
        ctx.moveTo(node.x + Math.cos(angle) * inner, node.y + Math.sin(angle) * inner);
        ctx.lineTo(node.x + Math.cos(angle) * outer, node.y + Math.sin(angle) * outer);
        ctx.stroke();
      }
    }

    // Core: colored at rest, white-hot when firing.
    ctx.beginPath();
    ctx.arc(node.x, node.y, r, 0, TAU);
    ctx.fillStyle = rgba(bright, 0.9 + fire * 0.1 + breathe * 0.03);
    ctx.fill();
    ctx.strokeStyle = rgba(mix(color, ICE, 0.2 + fire * 0.6), 0.88);
    ctx.lineWidth = 1.5;
    ctx.stroke();
  }
}

window.drawFrame = (t) => {
  const k = SIZE / W;
  ctx.setTransform(k, 0, 0, k, 0, 0);
  ctx.clearRect(0, 0, W, W);
  drawBackground();
  // Fit the brain and its network inside the card so nothing is clipped.
  const fit = 0.9;
  ctx.setTransform(
    k * fit, 0, 0, k * fit,
    k * W * (1 - fit) / 2, k * W * (1 - fit) / 2,
  );
  drawBrain();
  drawEdges(t);
  drawNeurons(t);
};

const ready = new Promise((resolve) => {
  brainArt.onload = () => {
    buildBrain();
    resolve();
  };
});
window.ready = ready;
</script>
</body>
</html>`;

const browser = await chromium.launch({ headless: true });
const context = await browser.newContext({
  viewport: { width: SIZE, height: SIZE },
  deviceScaleFactor: 1,
});
const page = await context.newPage();
await page.setContent(html, { waitUntil: "load" });
await page.evaluate(() => window.ready);
for (let index = 0; index < FRAMES; index += 1) {
  await page.evaluate((t) => window.drawFrame(t), index * FRAME_DELAY_MS);
  await page.screenshot({
    path: join(FRAME_DIR, `frame-${String(index).padStart(3, "0")}.png`),
    omitBackground: true,
  });
}
await browser.close();

const convert = spawnSync(
  "convert",
  [
    "-delay", String(FRAME_DELAY_MS / 10),
    "-loop", "0",
    "-dispose", "background",
    "-background", "none",
    join(FRAME_DIR, "frame-*.png"),
    "-dither", "None",
    "-colors", "64",
    "-layers", "OptimizeTransparency",
    "-strip",
    join(ROOT, "assets", "memory-bank-brain-neurons.gif"),
  ],
  { encoding: "utf8" },
);
if (convert.status !== 0) {
  console.error(convert.stderr);
  process.exit(convert.status ?? 1);
}
rmSync(FRAME_DIR, { recursive: true, force: true });
console.log("wrote assets/memory-bank-brain-neurons.gif");
