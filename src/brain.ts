/**
 * Brain geometry in normalised 0..1 world coordinates.
 *
 * The viewer draws `web/brain-cc0.png` into the rectangle derived from
 * VIEW_BRAIN_OUTLINE (expanded 3.5% on every side). Layout uses the same
 * mapping: the two hemisphere outlines below are traced from that artwork's
 * filled silhouette, then inset by 0.085 world units so neurons sit well
 * inside the cortex, clear of the central fissure, outer rim, and stem.
 *
 * If the artwork or the draw rectangle in web/src/main.ts changes, retrace
 * these outlines from the new silhouette with the same 0.085 inset.
 */

export interface BrainPoint {
  x: number;
  y: number;
}

/** Left and right hemisphere interiors, in world-normalised coordinates. */
export const HEMISPHERE_OUTLINES: readonly (readonly BrainPoint[])[] = [
  // Left hemisphere.
  [
    { x: 0.3919, y: 0.1195 },
    { x: 0.4063, y: 0.1762 },
    { x: 0.4009, y: 0.2706 },
    { x: 0.3883, y: 0.3012 },
    { x: 0.4081, y: 0.3564 },
    { x: 0.3955, y: 0.3985 },
    { x: 0.4226, y: 0.4625 },
    { x: 0.4153, y: 0.5308 },
    { x: 0.4352, y: 0.5904 },
    { x: 0.4153, y: 0.6485 },
    { x: 0.4153, y: 0.8041 },
    { x: 0.3684, y: 0.791 },
    { x: 0.3432, y: 0.7605 },
    { x: 0.289, y: 0.7256 },
    { x: 0.2656, y: 0.7009 },
    { x: 0.2493, y: 0.6514 },
    { x: 0.1916, y: 0.6209 },
    { x: 0.1645, y: 0.5642 },
    { x: 0.1898, y: 0.493 },
    { x: 0.1753, y: 0.4436 },
    { x: 0.1753, y: 0.3767 },
    { x: 0.2006, y: 0.3433 },
    { x: 0.215, y: 0.2721 },
    { x: 0.2836, y: 0.1675 },
    { x: 0.354, y: 0.1239 },
  ],
  // Right hemisphere.
  [
    { x: 0.6193, y: 0.1195 },
    { x: 0.6644, y: 0.1239 },
    { x: 0.7402, y: 0.1718 },
    { x: 0.8052, y: 0.2721 },
    { x: 0.8196, y: 0.3419 },
    { x: 0.8449, y: 0.3709 },
    { x: 0.8467, y: 0.4407 },
    { x: 0.834, y: 0.4945 },
    { x: 0.8593, y: 0.5584 },
    { x: 0.8413, y: 0.6093 },
    { x: 0.8178, y: 0.6325 },
    { x: 0.7745, y: 0.6514 },
    { x: 0.742, y: 0.7198 },
    { x: 0.6824, y: 0.7605 },
    { x: 0.659, y: 0.791 },
    { x: 0.6121, y: 0.8041 },
    { x: 0.6103, y: 0.6573 },
    { x: 0.5886, y: 0.5904 },
    { x: 0.6067, y: 0.5337 },
    { x: 0.5994, y: 0.464 },
    { x: 0.6265, y: 0.3985 },
    { x: 0.6121, y: 0.3608 },
    { x: 0.6319, y: 0.307 },
    { x: 0.6139, y: 0.2154 },
  ],
];

function pointInPolygon(polygon: readonly BrainPoint[], x: number, y: number): boolean {
  let inside = false;
  for (let index = 0; index < polygon.length; index += 1) {
    const left = polygon[index]!;
    const right = polygon[(index + 1) % polygon.length]!;
    if (
      left.y > y !== right.y > y &&
      x < ((right.x - left.x) * (y - left.y)) / (right.y - left.y) + left.x
    ) {
      inside = !inside;
    }
  }
  return inside;
}

/** True when the point is inside either hemisphere's safe interior. */
export function pointInBrain(x: number, y: number): boolean {
  return HEMISPHERE_OUTLINES.some((polygon) => pointInPolygon(polygon, x, y));
}

let interiorSamples: BrainPoint[] | null = null;

/**
 * Nearest point inside the safe interior, used when a group's sector misses
 * the silhouette (for example, the sector points at the central fissure).
 */
export function nearestBrainPoint(x: number, y: number): BrainPoint {
  if (pointInBrain(x, y)) return { x, y };
  if (!interiorSamples) {
    const points: BrainPoint[] = [];
    const step = 0.02;
    for (let sampleY = step / 2; sampleY < 1; sampleY += step) {
      for (let sampleX = step / 2; sampleX < 1; sampleX += step) {
        if (pointInBrain(sampleX, sampleY)) points.push({ x: sampleX, y: sampleY });
      }
    }
    interiorSamples = points;
  }
  let best = interiorSamples[0]!;
  let bestDistance = Infinity;
  for (const point of interiorSamples) {
    const distance = (point.x - x) ** 2 + (point.y - y) ** 2;
    if (distance < bestDistance) {
      bestDistance = distance;
      best = point;
    }
  }
  return best;
}

/**
 * Presentation-only lateral (side) brain silhouette. The viewer uses its
 * bounding box to place the brain artwork, so changing it moves the drawn
 * brain and requires retracing HEMISPHERE_OUTLINES above.
 */
export const VIEW_BRAIN_OUTLINE: BrainPoint[] = [
  { x: 0.08, y: 0.43 },
  { x: 0.09, y: 0.32 },
  { x: 0.13, y: 0.22 },
  { x: 0.2, y: 0.14 },
  { x: 0.29, y: 0.09 },
  { x: 0.4, y: 0.06 },
  { x: 0.52, y: 0.055 },
  { x: 0.64, y: 0.065 },
  { x: 0.75, y: 0.09 },
  { x: 0.84, y: 0.14 },
  { x: 0.91, y: 0.22 },
  { x: 0.95, y: 0.32 },
  { x: 0.97, y: 0.43 },
  { x: 0.96, y: 0.53 },
  { x: 0.93, y: 0.62 },
  { x: 0.89, y: 0.7 },
  { x: 0.86, y: 0.78 },
  { x: 0.82, y: 0.84 },
  { x: 0.75, y: 0.87 },
  { x: 0.67, y: 0.86 },
  { x: 0.61, y: 0.82 },
  { x: 0.58, y: 0.76 },
  { x: 0.52, y: 0.74 },
  { x: 0.46, y: 0.76 },
  { x: 0.4, y: 0.8 },
  { x: 0.33, y: 0.84 },
  { x: 0.25, y: 0.84 },
  { x: 0.17, y: 0.8 },
  { x: 0.11, y: 0.74 },
  { x: 0.07, y: 0.65 },
  { x: 0.05, y: 0.55 },
  { x: 0.06, y: 0.48 },
].map((point): BrainPoint => ({
  x: 0.5 + (point.x - 0.5) * 1.1,
  y: point.y,
}));
