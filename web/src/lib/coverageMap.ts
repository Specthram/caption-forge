/**
 * The geometry behind the Studio's coverage map: the payload flattened into
 * columns, the density heatmap and the hit test. Pure functions — a library
 * holds tens of thousands of points, so everything here is a plain loop over
 * arrays, cheap enough to run on each pointer move.
 */

import type { AutobuildStudioPreview } from "../api/types";

export type CoverageMapPayload = AutobuildStudioPreview["map"];

/** One row per point, plain candidates first, then the picks and seeds. */
export interface MapPoints {
  count: number;
  /** Rows below this are plain candidates. */
  candidates: number;
  ids: Int32Array;
  xs: Float32Array;
  ys: Float32Array;
  /** The described points (picks and seeds), from row `candidates` on. */
  described: CoverageMapPayload["points"];
  rowOf: Map<number, number>;
}

export function flattenPoints(map: CoverageMapPayload): MapPoints {
  const { candidates } = map;
  const described = map.points.filter((point) => point.xy);
  const base = candidates.ids.length;
  const count = base + described.length;
  const ids = new Int32Array(count);
  const xs = new Float32Array(count);
  const ys = new Float32Array(count);
  ids.set(candidates.ids);
  xs.set(candidates.x);
  ys.set(candidates.y);
  described.forEach((point, index) => {
    ids[base + index] = point.id;
    xs[base + index] = point.xy![0];
    ys[base + index] = point.xy![1];
  });
  const rowOf = new Map<number, number>();
  ids.forEach((id, row) => rowOf.set(id, row));
  return { count, candidates: base, ids, xs, ys, described, rowOf };
}

/** Point counts of a `columns × rows` grid over the map, row by row. */
export function densityGrid(
  points: MapPoints,
  width: number,
  height: number,
  columns: number,
  rows: number,
): number[] {
  const grid = new Array<number>(columns * rows).fill(0);
  for (let i = 0; i < points.count; i += 1) {
    const column = Math.floor((points.xs[i] / width) * columns);
    const row = Math.floor((points.ys[i] / height) * rows);
    grid[
      Math.min(rows - 1, row) * columns + Math.min(columns - 1, column)
    ] += 1;
  }
  return grid;
}

/**
 * The row of the point nearest to a map position within `radius`, or -1.
 * On a tie the later row wins: a pick sits on top of a candidate.
 */
export function nearestPoint(
  points: MapPoints,
  x: number,
  y: number,
  radius: number,
): number {
  let best = -1;
  let bestDistance = radius * radius;
  for (let i = 0; i < points.count; i += 1) {
    const dx = points.xs[i] - x;
    const dy = points.ys[i] - y;
    const distance = dx * dx + dy * dy;
    if (distance <= bestDistance) {
      bestDistance = distance;
      best = i;
    }
  }
  return best;
}
