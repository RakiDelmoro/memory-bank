/*
 * Default-zoom graph audit.
 *
 * Run on the live page (browser console, or Playwright `page.evaluate`).
 * The page exposes `window.__brainDebug()` from web/src/main.ts; this script
 * reports node-pair and label-pair overlaps plus label containment/leaders.
 */
(() => {
  const data = window.__brainDebug?.();
  if (!data) throw new Error("__brainDebug() is unavailable; open the graph page first");

  const overlaps = (a, b) =>
    a.x < b.x + b.w && a.x + a.w > b.x && a.y < b.y + b.h && a.y + a.h > b.y;

  const nodeOverlaps = [];
  for (let i = 0; i < data.nodes.length; i += 1) {
    for (let j = i + 1; j < data.nodes.length; j += 1) {
      const a = data.nodes[i];
      const b = data.nodes[j];
      const distance = Math.hypot(a.x - b.x, a.y - b.y);
      if (distance < a.r + b.r) {
        nodeOverlaps.push({
          a: a.id,
          b: b.id,
          distance: Number(distance.toFixed(2)),
          required: Number((a.r + b.r).toFixed(2)),
        });
      }
    }
  }

  const labelOverlaps = [];
  for (let i = 0; i < data.labels.length; i += 1) {
    for (let j = i + 1; j < data.labels.length; j += 1) {
      if (overlaps(data.labels[i], data.labels[j])) {
        labelOverlaps.push([data.labels[i].id, data.labels[j].id]);
      }
    }
  }

  const labelNodeOverlaps = [];
  for (const label of data.labels) {
    for (const node of data.nodes) {
      if (overlaps(label, { x: node.x - node.r, y: node.y - node.r, w: node.r * 2, h: node.r * 2 })) {
        labelNodeOverlaps.push([label.id, node.id]);
      }
    }
  }

  const labelLinkOverlaps = [];
  for (const label of data.labels) {
    for (const link of data.links.filter((item) => item.defaultVisible)) {
      if (link.points.some((p) => p.x >= label.x && p.x <= label.x + label.w && p.y >= label.y && p.y <= label.y + label.h)) {
        labelLinkOverlaps.push([label.id, link.a, link.b]);
      }
    }
  }

  const outside = data.labels.filter((label) => !label.inside).map((label) => label.id);
  const farWithoutLeader = data.labels
    .filter((label) => !label.leader && label.distance > 24)
    .map((label) => label.id);

  return {
    viewport: [data.width, data.height],
    scale: Number(data.scale.toFixed(4)),
    nodes: data.nodes.length,
    labels: data.labels.length,
    nodeOverlapPairs: nodeOverlaps,
    labelOverlapPairs: labelOverlaps,
    labelNodeOverlapPairs: labelNodeOverlaps,
    labelDefaultLinkOverlapPairs: labelLinkOverlaps,
    labelsOutsideBrain: outside,
    farLabelsWithoutLeader: farWithoutLeader,
    leaders: data.labels.filter((label) => label.leader).length,
  };
})();
