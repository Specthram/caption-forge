/**
 * Geometry and colours of the Balance sunburst.
 *
 * Colours are assigned here, not by the server: a family's colour follows its
 * *position* in the tree (root hue by order, descendants a lighter shade of
 * their branch), so the rings, the legend and the tile chips agree without
 * the backend knowing anything about the palette.
 *
 * The rings are drawn in **exposure**, not in headcount: a slice is as wide
 * as the repeats behind it, so the wheel shows what training will actually
 * see. A child sits inside its parent's arc, which is the intersection rule
 * made visible. Siblings may overlap (a media can match two of them, and is
 * shown fully in each), so when their exposures sum past the parent's the
 * spans are scaled down to fit rather than spilling over.
 */

import type { BalanceNode, BalanceRow } from "../api/types";

/** Root hues, cycled in the order the user created the families. */
export const ROOT_HUES = [25, 210, 130, 45, 185, 320, 355] as const;

/** Colour of the "no match" slice and legend row. */
export const NO_MATCH_COLOR = "#33363e";

/** Selection key of the "no match" rest (mirrors the backend constant). */
export const NO_MATCH_KEY = "none";

/** What a detached family is flagged with, on its slice and its row. */
export const DETACHED_MARK = "⚠";

export const SUNBURST = {
  size: 240,
  center: 120,
  hole: 46,
  radius: 117,
  /** Radial gap between two rings. */
  ringGap: 2.5,
  /** Angular gap on each side of a slice, as a fraction of the circle. */
  gap: 0.002,
  /** Slices thinner than this fraction are not drawn. */
  minSpan: 0.004,
} as const;

export interface SunburstSlice {
  key: string;
  label: string;
  /** The exposure behind the slice — what the centre reads while hovered. */
  count: number;
  color: string;
  path: string;
  /** Share of the parent, 0-100 — what the in-slice label reads. */
  percent: number;
  /** Where that label sits: mid-angle, mid-ring. */
  labelX: number;
  labelY: number;
  /** Whether the slice is wide enough to carry its label at all. */
  labelled: boolean;
  /** What the centre readout says under "of …" while hovered. */
  of: string;
  /** Detached families carry a mark: they left their parent's pool. */
  detached: boolean;
}

/** A slice narrower than this share of the circle carries no label. */
const LABEL_MIN_SPAN = 0.05;

/** One family plus everything the legend and the sunburst need of it. */
export interface BalanceTreeRow extends BalanceRow {
  color: string;
  children: BalanceTreeRow[];
}

/**
 * Rebuild the parent/child structure of the flattened rows the API returns,
 * and give every row its colour.
 */
export function buildRows(nodes: BalanceRow[]): {
  roots: BalanceTreeRow[];
  byId: Map<string, BalanceTreeRow>;
} {
  const byId = new Map<string, BalanceTreeRow>();
  const roots: BalanceTreeRow[] = [];
  for (const node of nodes) {
    const row: BalanceTreeRow = { ...node, color: "", children: [] };
    byId.set(row.id, row);
    const parent = row.parent_id ? byId.get(row.parent_id) : undefined;
    if (parent) parent.children.push(row);
    else roots.push(row);
  }
  for (const root of roots) paint(root, ROOT_HUES[0]);
  return { roots, byId };
}

/** Give a branch its colour: the root sets the hue, descendants shade it. */
function paint(row: BalanceTreeRow, inheritedHue: number): void {
  const hue =
    row.depth === 1
      ? ROOT_HUES[row.sibling_index % ROOT_HUES.length]
      : inheritedHue;
  row.color = nodeColor(hue, row.depth, row.sibling_index);
  for (const child of row.children) paint(child, hue);
}

/** The handoff's shade ramp: saturated at the root, lighter deeper down. */
export function nodeColor(
  hue: number,
  depth: number,
  siblingIndex: number,
): string {
  if (depth === 1) return `hsl(${hue} 52% 56%)`;
  const light = Math.max(
    30,
    Math.min(74, 38 + (siblingIndex % 4) * 13 + (depth - 2) * 4),
  );
  return `hsl(${hue} 40% ${light}%)`;
}

/**
 * Return one annular sector per drawable family, plus the "no match" rest.
 *
 * Rings start at 12 o'clock and run clockwise; ring 1 is the innermost
 * families, each deeper level a ring further out. `exposure` is the train
 * set the whole wheel stands for, `noMatch` the media count no root took.
 */
export function sunburstSlices(
  roots: BalanceTreeRow[],
  exposure: number,
  maxDepth: number,
  noMatch: number,
): SunburstSlice[] {
  const slices: SunburstSlice[] = [];
  if (exposure <= 0) return slices;
  const ringWidth =
    (SUNBURST.radius - SUNBURST.hole) / Math.max(2, maxDepth || 1);
  const end = layout(roots, 0, 1, exposure, 1, ringWidth, slices);
  if (1 - end > SUNBURST.minSpan) {
    slices.push(
      slice({
        key: NO_MATCH_KEY,
        label: "no match",
        count: noMatch,
        color: NO_MATCH_COLOR,
        from: end + SUNBURST.gap,
        to: 1 - SUNBURST.gap,
        depth: 1,
        ringWidth,
        percent: (1 - end) * 100,
        of: "train set",
      }),
    );
  }
  return slices;
}

/** Assemble one slice: its path, and where its % label sits inside it. */
function slice(spec: {
  key: string;
  label: string;
  count: number;
  color: string;
  from: number;
  to: number;
  depth: number;
  ringWidth: number;
  percent: number;
  of: string;
  detached?: boolean;
}): SunburstSlice {
  const mid = (spec.from + spec.to) / 2;
  const angle = mid * 2 * Math.PI - Math.PI / 2;
  const radius =
    SUNBURST.hole +
    (spec.depth - 0.5) * spec.ringWidth -
    SUNBURST.ringGap / 2;
  return {
    key: spec.key,
    label: spec.label,
    count: spec.count,
    color: spec.color,
    path: ringPath(spec.from, spec.to, spec.depth, spec.ringWidth),
    percent: Math.round(spec.percent),
    labelX: round(SUNBURST.center + radius * Math.cos(angle)),
    labelY: round(SUNBURST.center + radius * Math.sin(angle)),
    labelled: spec.to - spec.from >= LABEL_MIN_SPAN,
    of: spec.of,
    detached: spec.detached ?? false,
  };
}

function layout(
  rows: BalanceTreeRow[],
  from: number,
  to: number,
  parentExposure: number,
  depth: number,
  ringWidth: number,
  out: SunburstSlice[],
): number {
  if (!parentExposure || rows.length === 0) return from;
  const span = to - from;
  const sum = rows.reduce((acc, row) => acc + row.exposure, 0);
  // Siblings overlap: squeeze them back inside their parent's arc.
  const scale = sum > parentExposure ? parentExposure / sum : 1;
  let cursor = from;
  for (const row of rows) {
    const width = (span * (row.exposure * scale)) / parentExposure;
    if (width > SUNBURST.minSpan) {
      out.push(
        slice({
          key: row.id,
          label: row.label,
          count: row.exposure,
          color: row.color,
          from: cursor + SUNBURST.gap,
          to: cursor + width - SUNBURST.gap,
          depth,
          ringWidth,
          percent: ((row.exposure * scale) / parentExposure) * 100,
          of: row.parent_label ?? "dataset",
          detached: row.detached,
        }),
      );
    }
    layout(
      row.children,
      cursor,
      cursor + width,
      row.exposure,
      depth + 1,
      ringWidth,
      out,
    );
    cursor += width;
  }
  return cursor;
}

/** Return the `d` of one ring segment between two fractions of the circle. */
export function ringPath(
  from: number,
  to: number,
  depth: number,
  ringWidth: number,
): string {
  const end = to - from >= 0.9999 ? from + 0.9999 : to;
  const a0 = from * 2 * Math.PI - Math.PI / 2;
  const a1 = end * 2 * Math.PI - Math.PI / 2;
  const inner = SUNBURST.hole + (depth - 1) * ringWidth;
  const outer = SUNBURST.hole + depth * ringWidth - SUNBURST.ringGap;
  const large = a1 - a0 > Math.PI ? 1 : 0;
  return [
    `M ${point(outer, a0)}`,
    `A ${outer} ${outer} 0 ${large} 1 ${point(outer, a1)}`,
    `L ${point(inner, a1)}`,
    `A ${inner} ${inner} 0 ${large} 0 ${point(inner, a0)}`,
    "Z",
  ].join(" ");
}

function point(radius: number, angle: number): string {
  const x = SUNBURST.center + radius * Math.cos(angle);
  const y = SUNBURST.center + radius * Math.sin(angle);
  return `${round(x)} ${round(y)}`;
}

function round(value: number): number {
  return Math.round(value * 100) / 100;
}

/** Return a share as the legend's right-aligned percentage. */
export function share(count: number, of: number): string {
  if (!of) return "—";
  return `${Math.round((count / of) * 1000) / 10}%`;
}

/** Return a fresh node id — only has to be unique within the dataset. */
export function newNodeId(): string {
  return `n${Math.random().toString(36).slice(2, 10)}`;
}

/** Walk a stored tree depth-first, yielding `[node, depth]` pairs. */
export function flattenTree(
  tree: BalanceNode[],
  depth = 1,
): { node: BalanceNode; depth: number }[] {
  return tree.flatMap((node) => [
    { node, depth },
    ...flattenTree(node.children, depth + 1),
  ]);
}

/** Return a copy of `tree` with one node patched (by id). */
export function patchNode(
  tree: BalanceNode[],
  id: string,
  patch: Partial<BalanceNode>,
): BalanceNode[] {
  return tree.map((node) =>
    node.id === id
      ? { ...node, ...patch }
      : { ...node, children: patchNode(node.children, id, patch) },
  );
}

/** Return a copy of `tree` without one node — and without its subtree. */
export function removeNode(tree: BalanceNode[], id: string): BalanceNode[] {
  return tree
    .filter((node) => node.id !== id)
    .map((node) => ({ ...node, children: removeNode(node.children, id) }));
}

/** Return a copy of `tree` with an empty family appended under `parentId`. */
export function appendChild(
  tree: BalanceNode[],
  parentId: string,
  child: BalanceNode,
): BalanceNode[] {
  return tree.map((node) =>
    node.id === parentId
      ? { ...node, children: [...node.children, child] }
      : { ...node, children: appendChild(node.children, parentId, child) },
  );
}

/** Return an empty family, ready to be named. */
export function emptyNode(): BalanceNode {
  return {
    id: newNodeId(),
    label: "",
    words: [],
    mode: "any",
    neg: [],
    neg_mode: "any",
    inherit: true,
    target: null,
    children: [],
  };
}

/**
 * Return the rule a family really matches on — the front-end's mirror of
 * `src.balance.effective_node`, used to draw the inherited (ghost) chips a
 * card shows above its own.
 *
 * A sub-family's own tags *narrow* its parent, so they replace the inherited
 * ones rather than joining them; with none of its own, the inherited tags are
 * what it matches on, which is why the chips are drawn as active there.
 */
export function effectiveRule(
  node: BalanceNode,
  parent: BalanceNode | null,
): { words: string[]; mode: string; neg: string[]; neg_mode: string } {
  if (!parent) {
    return {
      words: node.words,
      mode: node.mode,
      neg: node.neg,
      neg_mode: node.neg_mode,
    };
  }
  const lowered = new Set(parent.neg.map((word) => word.toLowerCase()));
  return {
    words: node.words.length ? node.words : parent.words,
    mode: parent.mode,
    neg: [
      ...parent.neg,
      ...node.neg.filter((word) => !lowered.has(word.toLowerCase())),
    ],
    neg_mode: parent.neg_mode,
  };
}

/** Return a node's parent in the stored tree, or null for a root. */
export function parentOf(
  tree: BalanceNode[],
  id: string,
  parent: BalanceNode | null = null,
): BalanceNode | null {
  for (const node of tree) {
    if (node.id === id) return parent;
    const deeper = parentOf(node.children, id, node);
    if (deeper !== null) return deeper;
  }
  return null;
}
