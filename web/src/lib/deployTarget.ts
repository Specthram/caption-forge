/**
 * The Deploy target grammar, mirrored on the client.
 *
 * `src/deploy.py::resolve_target` is the authority — it is what actually
 * writes the folders — but the panel's preview has to answer on every
 * keystroke, and a round-trip per character is not that. So the same rule
 * lives here, in the same order: normalize `\` to `/`, drop `..` segments and
 * absolute paths (saying so), slugify what a filesystem refuses, and read the
 * last segment as the folder name with everything before it as the nesting.
 *
 * Keep the two in step: a divergence shows up as a preview that promises a
 * path the sync does not write.
 */

import type { DeployLayout } from "../api/types";

/** A typed target, split the way the writer reads it. */
export interface ResolvedTarget {
  /** Everything before the last segment, created under the root as typed. */
  parent: string;
  /** The last segment — it names the dataset's folder(s). */
  leaf: string;
  /** Whether `..` or an absolute path was dropped on the way here. */
  rejected: boolean;
}

/** Everything a path segment may not hold, slugified to `-`. */
const UNSAFE = /[^A-Za-z0-9._ -]+/g;

/** Resolve a typed target into its parent path and its folder name. */
export function resolveTarget(raw: string, fallback: string): ResolvedTarget {
  const source = String(raw ?? "").replace(/\\/g, "/");
  const rejected =
    /(^|\/)\.\.(\/|$)/.test(source) || /^([A-Za-z]:)?\//.test(source);
  const segments = source
    .split("/")
    .map((segment) => segment.trim())
    .filter((segment) => segment && segment !== "..")
    .map((segment) => trimEnds(segment.replace(UNSAFE, "-")))
    .filter(Boolean);
  if (segments.length === 0) {
    const clean = trimEnds(String(fallback ?? "").trim().replace(UNSAFE, "-"));
    return { parent: "", leaf: clean || "dataset", rejected };
  }
  return {
    parent: segments.slice(0, -1).join("/"),
    leaf: segments[segments.length - 1],
    rejected,
  };
}

/** Drop the trailing dots and spaces a folder name may not end on. */
function trimEnds(segment: string): string {
  return segment.replace(/[. ]+$/, "");
}

/** Return the target's parent path with its trailing slash, or "". */
export function parentPrefix(resolved: ResolvedTarget): string {
  return resolved.parent ? `${resolved.parent}/` : "";
}

/**
 * Return the full folder pattern a sync writes into.
 *
 * `{repeats}` stands in for the one folder per distinct repeat count in the
 * kohya layout — the panel shows the shape, the preview below it shows the
 * actual folders.
 */
export function fullPath(
  root: string,
  resolved: ResolvedTarget,
  layout: DeployLayout,
): string {
  const base = `${root.replace(/[\\/]+$/, "")}/${parentPrefix(resolved)}`;
  const leaf =
    layout === "folders" ? `{repeats}_${resolved.leaf}` : resolved.leaf;
  return `${base}${leaf}/`;
}

/** One repeat count and how many media carry it. */
export interface RepeatGroup {
  repeats: number;
  media: number;
}

/**
 * Return the preview block, one line per folder the sync would write.
 *
 * Repeat folders list themselves; flat copies are one folder and a count of
 * what lands in it. A rejected segment is called out on the first line — the
 * sync still runs, on the cleaned path, and the user should know which one.
 */
export function previewLines(
  resolved: ResolvedTarget,
  layout: DeployLayout,
  groups: RepeatGroup[],
): string[] {
  const lines: string[] = [];
  if (resolved.rejected) {
    lines.push('⚠ ".." and absolute paths are not allowed — segment ignored');
  }
  const prefix = parentPrefix(resolved);
  const kept = groups.filter((group) => group.repeats > 0);
  const excluded = groups.find((group) => group.repeats === 0)?.media ?? 0;
  if (layout === "folders") {
    for (const group of [...kept].sort((a, b) => b.repeats - a.repeats)) {
      lines.push(
        `${prefix}${group.repeats}_${resolved.leaf}/ · ${group.media} ` +
          `${group.media > 1 ? "imgs" : "img"}`,
      );
    }
    if (excluded > 0) lines.push(`excluded · ${excluded}`);
    if (kept.length === 0) lines.push("nothing to write");
    return lines;
  }
  const originals = kept.reduce((total, group) => total + group.media, 0);
  const files = kept.reduce(
    (total, group) => total + group.media * group.repeats,
    0,
  );
  lines.push(
    `${prefix}${resolved.leaf}/ · ${files} files — ${originals} originals + ` +
      `${files - originals} copies` +
      (excluded > 0 ? ` · ${excluded} excluded` : ""),
  );
  return lines;
}

/** Return a byte count the way a folder listing would show it. */
export function formatSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  if (bytes < 1024 * 1024 * 1024) {
    return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
  }
  return `${(bytes / 1024 / 1024 / 1024).toFixed(2)} GB`;
}
