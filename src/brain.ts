/**
 * Brain geometry in normalised 0..1 world coordinates.
 *
 * The viewer draws `web/brain-cc0.png` into the rectangle derived from
 * VIEW_BRAIN_OUTLINE (expanded 3.5% on every side). Layout uses the same
 * mapping: the two hemisphere outlines below are traced from that artwork's
 * filled silhouette, then inset by 0.045 world units so nodes stay inside the
 * drawn brain, clear of the central fissure and well away from its edge.
 *
 * If the artwork or the draw rectangle in web/src/main.ts changes, retrace
 * these outlines from the new silhouette with the same 0.045 inset.
 */

export interface BrainPoint {
  x: number;
  y: number;
}

/** Left and right hemisphere interiors, in world-normalised coordinates. */
const HEMISPHERE_OUTLINES: readonly (readonly BrainPoint[])[] = [
  // Left hemisphere.
  [
    { x: 0.419, y: 0.0759 },
    { x: 0.4478, y: 0.0773 },
    { x: 0.4424, y: 0.2721 },
    { x: 0.4298, y: 0.3099 },
    { x: 0.4496, y: 0.339 },
    { x: 0.437, y: 0.4029 },
    { x: 0.4641, y: 0.4669 },
    { x: 0.4569, y: 0.5352 },
    { x: 0.4749, y: 0.5889 },
    { x: 0.4569, y: 0.6442 },
    { x: 0.4587, y: 0.8026 },
    { x: 0.4424, y: 0.8389 },
    { x: 0.4262, y: 0.8462 },
    { x: 0.3468, y: 0.8244 },
    { x: 0.3125, y: 0.7866 },
    { x: 0.2493, y: 0.743 },
    { x: 0.2277, y: 0.7154 },
    { x: 0.2186, y: 0.6776 },
    { x: 0.1771, y: 0.6602 },
    { x: 0.1482, y: 0.6311 },
    { x: 0.1212, y: 0.5468 },
    { x: 0.1482, y: 0.4974 },
    { x: 0.132, y: 0.4218 },
    { x: 0.1374, y: 0.3637 },
    { x: 0.1681, y: 0.3215 },
    { x: 0.1735, y: 0.259 },
    { x: 0.2132, y: 0.1951 },
    { x: 0.2529, y: 0.1413 },
    { x: 0.3432, y: 0.0846 },
  ],
  // Right hemisphere.
  [
    { x: 0.5706, y: 0.0773 },
    { x: 0.6734, y: 0.0846 },
    { x: 0.7799, y: 0.1558 },
    { x: 0.8467, y: 0.259 },
    { x: 0.8521, y: 0.3201 },
    { x: 0.8828, y: 0.3593 },
    { x: 0.8882, y: 0.4363 },
    { x: 0.8756, y: 0.4988 },
    { x: 0.9008, y: 0.5395 },
    { x: 0.8828, y: 0.618 },
    { x: 0.8467, y: 0.6602 },
    { x: 0.8052, y: 0.6776 },
    { x: 0.7961, y: 0.7168 },
    { x: 0.7727, y: 0.7459 },
    { x: 0.7131, y: 0.7866 },
    { x: 0.6843, y: 0.8215 },
    { x: 0.6085, y: 0.8462 },
    { x: 0.5868, y: 0.8433 },
    { x: 0.5688, y: 0.8055 },
    { x: 0.5688, y: 0.6529 },
    { x: 0.5489, y: 0.5962 },
    { x: 0.5651, y: 0.5381 },
    { x: 0.5579, y: 0.4683 },
    { x: 0.585, y: 0.4029 },
    { x: 0.5706, y: 0.3404 },
    { x: 0.5904, y: 0.3113 },
    { x: 0.5724, y: 0.2111 },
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
