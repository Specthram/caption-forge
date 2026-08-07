/**
 * Geometry and colours of the Balance donut.
 *
 * Colours are assigned here, not by the server: a bucket's colour follows
 * the *order* of the user's groups (and of the mixed combinations), so the
 * legend, the slices and the tile chips agree without the backend knowing
 * anything about the palette.
 */

import type { BalanceBucket, BalanceGroup } from "../api/types";
import {
  balanceGroupColor,
  balanceMixedColor,
  colors,
} from "../design/tokens";

/** Colour of the "no match" slice — a border grey, never a group accent. */
export const NO_MATCH_COLOR = colors.borderHover;

/** The gap between two slices, as a fraction of the whole circle, per side. */
const GAP = 0.004;

export const DONUT = {
  size: 240,
  center: 120,
  outer: 106,
  inner: 64,
} as const;

/** Return `{groupId: colour}` in the order the user arranged the groups. */
export function groupColorMap(groups: BalanceGroup[]): Record<string, string> {
  const map: Record<string, string> = {};
  groups.forEach((group, index) => {
    map[group.id] = balanceGroupColor(index);
  });
  return map;
}

/**
 * Return `{bucketKey: colour}`: a single-group bucket takes its group's
 * colour, a mixed one the next violet, the rest the "no match" grey.
 */
export function bucketColorMap(
  buckets: BalanceBucket[],
  groups: BalanceGroup[],
): Record<string, string> {
  const byGroup = groupColorMap(groups);
  const map: Record<string, string> = {};
  let mixedIndex = 0;
  for (const bucket of buckets) {
    if (bucket.kind === "group") {
      map[bucket.key] = byGroup[bucket.group_ids[0]] ?? NO_MATCH_COLOR;
    } else if (bucket.kind === "mixed") {
      map[bucket.key] = balanceMixedColor(mixedIndex++);
    } else {
      map[bucket.key] = NO_MATCH_COLOR;
    }
  }
  return map;
}

export interface DonutSlice {
  key: string;
  label: string;
  count: number;
  /** Share of the total, 0–1. */
  fraction: number;
  color: string;
  /** The annular sector's `d` attribute. */
  path: string;
}

/**
 * Return one annular sector per non-empty bucket, starting at 12 o'clock and
 * running clockwise. Each side of a slice is inset by {@link GAP} (capped at
 * a quarter of the slice, so a thin slice never inverts).
 */
export function donutSlices(
  buckets: BalanceBucket[],
  total: number,
  colorByKey: Record<string, string>,
): DonutSlice[] {
  if (total <= 0) return [];
  const slices: DonutSlice[] = [];
  let cursor = 0;
  for (const bucket of buckets) {
    if (bucket.count <= 0) continue;
    const fraction = bucket.count / total;
    const gap = Math.min(GAP, fraction / 4);
    const start = (cursor + gap) * 2 * Math.PI;
    const end = (cursor + fraction - gap) * 2 * Math.PI;
    cursor += fraction;
    slices.push({
      key: bucket.key,
      label: bucket.label,
      count: bucket.count,
      fraction,
      color: colorByKey[bucket.key] ?? NO_MATCH_COLOR,
      path: annularSector(start, end),
    });
  }
  return slices;
}

/** Return the `d` of an annular sector between two angles (radians). */
export function annularSector(start: number, end: number): string {
  const large = end - start > Math.PI ? 1 : 0;
  const [ox0, oy0] = point(DONUT.outer, start);
  const [ox1, oy1] = point(DONUT.outer, end);
  const [ix1, iy1] = point(DONUT.inner, end);
  const [ix0, iy0] = point(DONUT.inner, start);
  return [
    `M ${ox0} ${oy0}`,
    `A ${DONUT.outer} ${DONUT.outer} 0 ${large} 1 ${ox1} ${oy1}`,
    `L ${ix1} ${iy1}`,
    `A ${DONUT.inner} ${DONUT.inner} 0 ${large} 0 ${ix0} ${iy0}`,
    "Z",
  ].join(" ");
}

/** Return a point on a circle, angles running clockwise from 12 o'clock. */
function point(radius: number, angle: number): [number, number] {
  return [
    round(DONUT.center + radius * Math.sin(angle)),
    round(DONUT.center - radius * Math.cos(angle)),
  ];
}

function round(value: number): number {
  return Math.round(value * 100) / 100;
}

/** Return a bucket's share as the legend's right-aligned percentage. */
export function sharePercent(count: number, total: number): string {
  if (total <= 0) return "0%";
  return `${Math.round((count / total) * 100)}%`;
}
