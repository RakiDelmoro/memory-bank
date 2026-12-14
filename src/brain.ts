/**
 * Hand-drawn brain geometry in normalised 0..1 coordinates.
 *
 * The silhouette is a closed polygon with two frontal poles, a longitudinal
 * fissure, temporal/occipital mass, a cerebellum lobe and a short brainstem.
 * The same points are used by the server-side packing layout and by the canvas
 * outline, so every node is constrained by the shape the user sees.
 */

export interface BrainPoint {
  x: number;
  y: number;
}

const BRAIN_OUTLINE: BrainPoint[] = [
  { x: 0.5, y: 0.075 },
  { x: 0.47, y: 0.075 },
  { x: 0.43, y: 0.07 },
  { x: 0.39, y: 0.065 },
  { x: 0.35, y: 0.07 },
  { x: 0.31, y: 0.085 },
  { x: 0.27, y: 0.11 },
  { x: 0.23, y: 0.145 },
  { x: 0.19, y: 0.19 },
  { x: 0.15, y: 0.24 },
  { x: 0.12, y: 0.3 },
  { x: 0.1, y: 0.37 },
  { x: 0.095, y: 0.44 },
  { x: 0.1, y: 0.51 },
  { x: 0.12, y: 0.58 },
  { x: 0.145, y: 0.64 },
  { x: 0.16, y: 0.69 },
  { x: 0.2, y: 0.735 },
  { x: 0.25, y: 0.77 },
  { x: 0.31, y: 0.795 },
  { x: 0.38, y: 0.81 },
  { x: 0.45, y: 0.82 },
  { x: 0.52, y: 0.82 },
  { x: 0.59, y: 0.815 },
  { x: 0.65, y: 0.8 },
  { x: 0.7, y: 0.78 },
  { x: 0.74, y: 0.76 },
  { x: 0.77, y: 0.79 },
  { x: 0.81, y: 0.8 },
  { x: 0.85, y: 0.77 },
  { x: 0.87, y: 0.72 },
  { x: 0.89, y: 0.66 },
  { x: 0.91, y: 0.6 },
  { x: 0.93, y: 0.53 },
  { x: 0.94, y: 0.46 },
  { x: 0.93, y: 0.39 },
  { x: 0.91, y: 0.32 },
  { x: 0.88, y: 0.26 },
  { x: 0.84, y: 0.2 },
  { x: 0.79, y: 0.15 },
  { x: 0.73, y: 0.115 },
  { x: 0.67, y: 0.09 },
  { x: 0.61, y: 0.075 },
  { x: 0.56, y: 0.075 },
  { x: 0.53, y: 0.09 },
];

function segmentDistance(
  px: number,
  py: number,
  ax: number,
  ay: number,
  bx: number,
  by: number,
): number {
  const dx = bx - ax;
  const dy = by - ay;
  const lengthSquared = dx * dx + dy * dy;
  if (lengthSquared < 1e-12) return Math.hypot(px - ax, py - ay);
  const t = Math.max(
    0,
    Math.min(1, ((px - ax) * dx + (py - ay) * dy) / lengthSquared),
  );
  return Math.hypot(px - (ax + dx * t), py - (ay + dy * t));
}

/** Inside the polygon, optionally at least `margin` from every edge. */
export function pointInBrain(x: number, y: number, margin = 0): boolean {
  let inside = false;
  let edgeDistance = Infinity;
  for (let index = 0; index < BRAIN_OUTLINE.length; index += 1) {
    const left = BRAIN_OUTLINE[index]!;
    const right = BRAIN_OUTLINE[(index + 1) % BRAIN_OUTLINE.length]!;
    if (
      left.y > y !== right.y > y &&
      x < ((right.x - left.x) * (y - left.y)) / (right.y - left.y) + left.x
    ) {
      inside = !inside;
    }
    edgeDistance = Math.min(
      edgeDistance,
      segmentDistance(x, y, left.x, left.y, right.x, right.y),
    );
  }
  return inside && edgeDistance >= margin;
}

/**
 * Presentation-only lateral (side) brain silhouette.
 *
 * The accepted node packing uses BRAIN_OUTLINE above and is intentionally not
 * changed. This larger outline is what the viewer draws, so a lateral brain can
 * be introduced without moving any node. It is wide enough to contain the
 * accepted packing's bounding box.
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
