# Scaling the brain

## Budgets

Defined in `src/brain-layout.ts`:

- `MAX_NODES_DRAWN = 3000`
- `MAX_LABELS = 10`
- `MAX_LINKS_DRAWN = 900`
- `MIN_NODE_RADIUS = 3`
- `MIN_GAP = 2`
- `LAYOUT_TIME_BUDGET_MS = 1200`
- `FRAME_BUDGET_MS = 16`

## Degrade order

1. Keep only the strongest links, capped at `MAX_LINKS_DRAWN`.
2. Keep only the top hub labels, capped at `MAX_LABELS`; others on hover/zoom.
3. Shrink node radius by `sqrt(brain area / node count)`, never below `MIN_NODE_RADIUS`.
4. Above `MAX_NODES_DRAWN`, collapse clusters into member-sized aggregate nodes; click/zoom expands.
5. A query working set is top-ranked and capped at `MAX_NODES_DRAWN`; the stats line retains totals.

## Stability

Stable node IDs and a fixed hash seed define anchors. New nodes receive deterministic slots; adding data must not move existing nodes. A cluster change moves only the changed node.

## Running the harness

```sh
bun run dev
bun scripts/stress-brain.mjs
```

The harness intercepts `/api/neural` with deterministic synthetic banks at 1x, 3x, 10x, 30x and 100x, plus cluster/hub/zero-link/long-label/duplicate/non-Latin edge cases. It writes `stress-report.md` and screenshots in `stress-shots/`.

Latest report: `stress-report.md`.

## Current status (partial run)

The 600-second Playwright run timed out. It completed 1x/3x/10x/30x at 1366 and 3840, and 100x at 1366; 1920 rows aborted in the add-100 comparison, and edge cases did not run. `stress-report.md` is the raw partial table.

Failures are real and not weakened:

- Node overlaps appear from 3x onward; 10x has 1,211 overlapping pairs, 30x 2,337, 100x 1,705 in the completed rows.
- 100px density reaches 22 at 1x/1366, 78 at 3x, 262 at 10x, 362 at 30x and 402 at 100x.
- p95 frame time is above 16ms even at 1x/1366 (84.5ms) and grows to 15.1s at 100x/1366.
- First paint exceeds 1.5s from 30x onward (2.0s at 30x, 11.6s at 100x).
- The add-100 stability check and all edge cases did not complete.
- Aggregation, query working-set capping, and incremental stable layout are not implemented yet; the current budget path caps drawn nodes but does not collapse clusters.
