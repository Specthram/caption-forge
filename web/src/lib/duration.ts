/**
 * Video-duration formatting shared by the three grids and their sort note.
 *
 * A duration reaches the front as the seconds `src.clips.probe` read out of
 * the container (null when the media is an image, or a video the Index chain
 * never probed). Everything user-facing goes through `formatDuration`, so a
 * badge, a tooltip and a sort summary can never disagree on how long a clip
 * is.
 */

/** Format seconds as `m:ss`, or `h:mm:ss` once past the hour. */
export function formatDuration(seconds: number): string {
  const total = Math.max(0, Math.round(seconds));
  const secs = total % 60;
  const mins = Math.floor(total / 60) % 60;
  const hours = Math.floor(total / 3600);
  const pad = (value: number) => String(value).padStart(2, "0");
  return hours > 0
    ? `${hours}:${pad(mins)}:${pad(secs)}`
    : `${mins}:${pad(secs)}`;
}

/** The duration badge's tooltip: the rounded label, then the raw probe. */
export function durationTooltip(
  seconds: number,
  sourceFps: number | null,
): string {
  const exact = `${seconds.toFixed(2)} s`;
  const fps = sourceFps ? ` · ${Math.round(sourceFps * 100) / 100} fps` : "";
  return `Video duration — ${formatDuration(seconds)} · ${exact}${fps} source`;
}

/** Whether a sort key ranks by duration (the summary note rides on these). */
export function isDurationSort(sort: string): boolean {
  return sort === "duration_desc" || sort === "duration_asc";
}

/**
 * The mono note beside the select while a duration sort is active.
 *
 * `durations` are the page's video lengths — the grids page in the database,
 * so this reports the span of what is on screen, not of the whole set.
 * `suffix` carries the dataset grid's "aliases count as their segment".
 */
export function durationNote(durations: number[], suffix = ""): string {
  if (durations.length === 0) return "▶ no videos in this view";
  const shortest = formatDuration(Math.min(...durations));
  const longest = formatDuration(Math.max(...durations));
  const span =
    shortest === longest ? shortest : `${shortest} → ${longest}`;
  const count = `${durations.length} video${durations.length > 1 ? "s" : ""}`;
  return `▶ ${count} · ${span} · images last${suffix}`;
}
