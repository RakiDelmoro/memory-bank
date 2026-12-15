/**
 * Capture the live brain logo animation into a transparent animated GIF for
 * the README. GitHub does not run CSS/SMIL animations in README SVGs, but it
 * does play animated GIFs.
 *
 * Run: bun scripts/make-logo-gif.mjs
 * Requires Playwright Chromium and ImageMagick (`convert`).
 */
import { chromium } from "playwright";
import { mkdirSync, readFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { spawnSync } from "node:child_process";

const ROOT = process.cwd();
const FRAME_DIR = join(ROOT, ".tmp-logo-frames");
const FRAMES = 50;
const FRAME_DELAY_MS = 80;

rmSync(FRAME_DIR, { recursive: true, force: true });
mkdirSync(FRAME_DIR, { recursive: true });

const svg = readFileSync(join(ROOT, "assets", "logo.svg"), "utf8");
const animation = `
  html, body { margin: 0; width: 100%; height: 100%; overflow: hidden; background: transparent; }
  svg { display: block; width: 640px; height: 640px; overflow: visible; animation: mascot-float 4s ease-in-out infinite; }
  .brain-dendrite { animation: dendrite-flow 4s linear infinite; }
  .brain-cortex-fold { animation: sulcus-shimmer 4s ease-in-out infinite; animation-delay: -2s; }
  .brain-cortex-fold-fine { animation: sulcus-shimmer 4s ease-in-out infinite; animation-delay: -1s; }
  .synapse { transform-box: fill-box; transform-origin: center; animation: synapse-pulse 2s ease-in-out infinite; }
  .neuron { transform-box: fill-box; transform-origin: center; animation: neuron-pulse 2s ease-in-out infinite; }
  .neuron.d1 { animation-delay: -0.1s; }
  .neuron.d2 { animation-delay: -0.45s; }
  .neuron.d3 { animation-delay: -0.8s; }
  .neuron.d4 { animation-delay: -1.15s; }
  .neuron.d5 { animation-delay: -1.5s; }
  .neuron.d6 { animation-delay: -1.85s; }
  @keyframes mascot-float { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-2.5px); } }
  @keyframes neuron-pulse { 0%, 100% { opacity: .35; transform: scale(.8); } 50% { opacity: 1; transform: scale(1.25); } }
  @keyframes dendrite-flow { from { stroke-dashoffset: 0; } to { stroke-dashoffset: -24; } }
  @keyframes sulcus-shimmer { 0%, 100% { opacity: .5; } 50% { opacity: .8; } }
  @keyframes synapse-pulse { 0%, 100% { opacity: .2; transform: scale(.8); } 50% { opacity: .7; transform: scale(1.15); } }
`;
const html = `<!doctype html><html><head><style>${animation}</style></head><body>${svg}</body></html>`;

const browser = await chromium.launch({ headless: true });
const context = await browser.newContext({
  viewport: { width: 640, height: 640 },
  deviceScaleFactor: 1,
  reducedMotion: "no-preference",
});
const page = await context.newPage();
await page.setContent(html, { waitUntil: "load" });
await page.waitForTimeout(100);

for (let index = 0; index < FRAMES; index += 1) {
  await page.evaluate((ms) => {
    for (const animation of document.getAnimations()) {
      animation.pause();
      animation.currentTime = ms;
    }
  }, index * FRAME_DELAY_MS);
  await page.evaluate(
    () => new Promise((resolve) => requestAnimationFrame(() => requestAnimationFrame(resolve))),
  );
  await page.screenshot({
    path: join(FRAME_DIR, `frame-${String(index).padStart(3, "0")}.png`),
    omitBackground: true,
  });
}
await browser.close();

const convert = spawnSync(
  "convert",
  [
    "-delay", "8",
    "-loop", "0",
    "-dispose", "background",
    "-background", "none",
    join(FRAME_DIR, "frame-*.png"),
    "-layers", "OptimizeTransparency",
    join(ROOT, "assets", "memory-bank-brain.gif"),
  ],
  { encoding: "utf8" },
);
if (convert.status !== 0) {
  console.error(convert.stderr);
  process.exit(convert.status ?? 1);
}
rmSync(FRAME_DIR, { recursive: true, force: true });
console.log("wrote assets/memory-bank-brain.gif");
