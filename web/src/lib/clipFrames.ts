/**
 * Frame math of the video-alias editor — the front mirror of `src.clips`.
 *
 * A video training sample is only valid at certain frame counts —
 * `mod * n + base`: `4n+1` for Wan, `8n+1` for LTX, `17n+5` for a trainer
 * that asks for it — counted against a *target* fps that is usually not the
 * source fps. Every interaction in the editor — dragging a handle, typing
 * a timecode, stepping the frame counter, changing the target rate — goes
 * through `snapRange` so the segment can never leave that grid, and the
 * backend re-snaps identically on save. Keep the two in step: the rules here
 * are the same arithmetic as `src/clips.py`, not an approximation of it.
 *
 * Timecodes are `h:mm:ss.ff` where `ff` counts *target* frames, not
 * hundredths: at 16 fps the frame after `0:00:01.15` is `0:00:02.00`.
 */

import type { ClipInfo, ClipRange } from "../api/types";
import type { ZoomClip } from "../store/uiStore";

/** Shortest segment, in seconds (mirrors src.clips.MIN_DURATION). */
export const MIN_DURATION = 0.04;

/** A frame rule: the valid frame counts are `mod * n + base`. */
export interface FrameRule {
  mod: number;
  base: number;
}

/** Largest term of a rule (mirrors src.clips.MAX_RULE_TERM). */
export const MAX_RULE_TERM = 4096;

/** A rule term as the whole number ≥ 1 the backend stores. */
export function ruleTerm(value: number, fallback = 1): number {
  const term = Math.round(value);
  if (!Number.isFinite(term)) return fallback;
  return Math.min(MAX_RULE_TERM, Math.max(1, term));
}

/** `4n+1`, `17n+5` — a rule as it is written. */
export function ruleLabel(rule: FrameRule): string {
  return `${rule.mod}n+${rule.base}`;
}

const clamp = (value: number, lo: number, hi: number) =>
  Math.max(lo, Math.min(hi, value));

/** Round to milliseconds, the precision a range is stored at. */
const ms = (value: number) => Math.round(value * 1000) / 1000;

/**
 * The valid frame count nearest to `count` for a `mod * n + base` rule.
 * Never below `base`, the first valid count.
 */
export function validFrames(count: number, rule: FrameRule): number {
  const step = ruleTerm(rule.mod);
  const base = ruleTerm(rule.base);
  const steps = Math.max(0, Math.round((count - base) / step));
  return steps * step + base;
}

/** How many target-fps frames a time range spans (at least one). */
export function framesBetween(
  start: number,
  end: number,
  fps: number,
): number {
  return Math.max(1, Math.round((end - start) * fps));
}

/** The seconds a frame count occupies at a target fps. */
export function durationFor(frames: number, fps: number): number {
  return Math.max(1, frames) / fps;
}

/** The largest valid frame count fitting in `span` seconds. */
function fitFrames(span: number, fps: number, rule: FrameRule): number {
  const step = ruleTerm(rule.mod);
  const base = ruleTerm(rule.base);
  const steps = Math.floor((span * fps - base) / step);
  return Math.max(0, steps) * step + base;
}

/**
 * Whether a frame count lands on a whole number of seconds plus one.
 *
 * The editor paints the counter green on `fps * n + 1` and red otherwise.
 * Purely informational: an off-second count is still valid as long as it sits
 * on the `mod` grid.
 */
export function isWholeSecond(frames: number, fps: number): boolean {
  const rate = Math.round(fps);
  return rate > 0 && (frames - 1) % rate === 0;
}

/**
 * Snap a range onto the valid frame grid, holding one bound fixed.
 *
 * `anchor` names the bound that is allowed to *move*, and the held one is
 * placed on the exact frame it was given rather than sliding to the grid — a
 * segment only holds `mod * n + base` frames, so a held bound free to slide
 * could only ever land on every `mod`-th frame.
 *
 * The editor always passes `"end"`: the in point is what the user aims at,
 * and the out point is what absorbs the frame rule, whichever handle is being
 * dragged. `"start"` holds the tail instead, for a caller that has to keep an
 * out point exact.
 */
export function snapRange(
  start: number,
  end: number,
  fps: number,
  rule: FrameRule,
  anchor: "start" | "end" = "end",
  duration?: number,
): ClipRange {
  const limit = duration && duration > 0 ? duration : null;
  let begin = Math.max(0, Math.min(start, end));
  let finish = Math.max(begin + MIN_DURATION, Math.max(start, end));
  if (limit != null) {
    begin = Math.min(begin, Math.max(0, limit - MIN_DURATION));
    finish = Math.min(finish, limit);
  }
  // The held bound is the one the user is pointing at, so it lands on a whole
  // target frame; the moving bound is then derived from it.
  if (anchor === "start") {
    const snapped = Math.round(finish * fps) / fps;
    finish = limit != null ? Math.min(snapped, limit) : snapped;
  } else {
    begin = Math.max(0, Math.round(begin * fps) / fps);
  }
  let frames = validFrames(framesBetween(begin, finish, fps), rule);
  if (anchor === "start") {
    begin = finish - durationFor(frames, fps);
    if (begin < 0) {
      frames = fitFrames(finish, fps, rule);
      begin = Math.max(0, finish - durationFor(frames, fps));
    }
  } else {
    finish = begin + durationFor(frames, fps);
    if (limit != null && finish > limit) {
      frames = fitFrames(limit - begin, fps, rule);
      const span = durationFor(frames, fps);
      // The shortest count of a `17n+5` rule may not fit after the in point:
      // slide back, and only cut when the source itself is too short.
      if (begin + span > limit) {
        begin = Math.max(0, Math.floor((limit - span) * fps + 1e-6) / fps);
      }
      finish = Math.min(begin + span, limit);
    }
  }
  return { start: ms(Math.max(0, begin)), end: ms(finish) };
}

/**
 * Move a range to an exact frame count, keeping the in point when possible.
 *
 * Used by the frame stepper and the one-second batch stepper. When the wanted
 * count would run past the end of the video the segment slides backwards
 * instead of being truncated — the user asked for a length, not a bound.
 */
export function rangeOfFrames(
  range: ClipRange,
  frames: number,
  fps: number,
  rule: FrameRule,
  duration?: number,
): ClipRange {
  const limit = duration && duration > 0 ? duration : null;
  let span = durationFor(Math.max(1, validFrames(frames, rule)), fps);
  if (limit != null && span > limit) {
    span = Math.min(limit, durationFor(fitFrames(limit, fps, rule), fps));
  }
  let start = range.start;
  if (limit != null && start + span > limit) start = Math.max(0, limit - span);
  return { start: ms(start), end: ms(start + span) };
}

/** Shift a whole segment along the timeline, keeping its length. */
export function shiftRange(
  range: ClipRange,
  delta: number,
  duration?: number,
): ClipRange {
  const span = range.end - range.start;
  const limit = duration && duration > 0 ? duration : null;
  let start = Math.max(0, range.start + delta);
  if (limit != null) start = Math.min(start, Math.max(0, limit - span));
  return { start: ms(start), end: ms(start + span) };
}

/** Snap a playhead time onto the target-fps frame grid. */
export function snapTime(
  time: number,
  fps: number,
  duration?: number,
): number {
  const limit = duration && duration > 0 ? duration : null;
  const snapped = Math.round(time * fps) / fps;
  return ms(clamp(snapped, 0, limit ?? snapped));
}

/**
 * Format a time as `h:mm:ss.ff`, `ff` being the frame inside its second.
 *
 * The frame digits count on the *target* grid, so the editor's timecode and
 * its frame counter can never disagree.
 */
export function timecode(time: number, fps: number): string {
  const total = Math.max(0, time);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = Math.floor(total % 60);
  const frame = Math.min(
    Math.max(0, Math.round(fps) - 1),
    Math.floor((total % 1) * fps),
  );
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${hours}:${pad(minutes)}:${pad(seconds)}.${pad(frame)}`;
}

/** Short `m:ss` / `h:mm:ss` label for badges and overview ends. */
export function shortTime(time: number): string {
  const total = Math.max(0, Math.round(time));
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const seconds = total % 60;
  const pad = (value: number) => String(value).padStart(2, "0");
  return hours > 0
    ? `${hours}:${pad(minutes)}:${pad(seconds)}`
    : `${minutes}:${pad(seconds)}`;
}

/**
 * Parse an `h:mm:ss.ff` timecode back to seconds, or null when unreadable.
 *
 * Accepts the loose forms a user actually types: `12`, `1:05`, `2:03.08`,
 * `0:01:30.04`. The frame part is read on the target grid.
 */
export function parseTimecode(text: string, fps: number): number | null {
  const trimmed = text.trim();
  if (!trimmed) return null;
  const [clock, frameText] = trimmed.split(".");
  const parts = clock.split(":").map((part) => Number(part));
  if (parts.some((part) => Number.isNaN(part))) return null;
  let seconds = 0;
  for (const part of parts) seconds = seconds * 60 + part;
  const frames = frameText ? Number(frameText) : 0;
  if (Number.isNaN(frames)) return null;
  return seconds + frames / fps;
}

/** The `(width, height)` a cropped segment deploys at, both sides even. */
export function deploySize(
  width: number,
  height: number,
  shortSide: number,
): [number, number] {
  let w = Math.max(1, width);
  let h = Math.max(1, height);
  if (shortSide > 0) {
    const scale = shortSide / Math.min(w, h);
    w = Math.round(w * scale);
    h = Math.round(h * scale);
  }
  const even = (value: number) => Math.max(2, value - (value % 2));
  return [even(w), even(h)];
}

/**
 * Round the way Python does — halves to the nearest *even* integer.
 *
 * `Math.round` sends halves up, so a rectangle landing exactly on a half
 * pixel (a 31.64% crop of a 640px frame is 202.5) would make the editor
 * promise one width and ffmpeg cut another. The readouts feed a decision —
 * which ratio to pick — so they must be the backend's arithmetic, not an
 * approximation of it.
 */
function roundHalfEven(value: number): number {
  const floor = Math.floor(value);
  const rest = value - floor;
  if (Math.abs(rest - 0.5) > Number.EPSILON) return Math.round(value);
  return floor % 2 === 0 ? floor : floor + 1;
}

/**
 * The pixel box of a rectangle on a source frame.
 *
 * The sides are the *difference of the rounded edges*, exactly how the
 * backend resolves it (`src.crops.pixel_rect`) — rounding the width directly
 * would read a pixel off what actually gets rendered.
 */
export function pixelRect(
  rect: { x: number; y: number; w: number; h: number },
  srcW: number,
  srcH: number,
): { left: number; top: number; width: number; height: number } {
  const left = roundHalfEven((rect.x / 100) * srcW);
  const top = roundHalfEven((rect.y / 100) * srcH);
  return {
    left,
    top,
    width: Math.max(
      1,
      roundHalfEven(((rect.x + rect.w) / 100) * srcW) - left,
    ),
    height: Math.max(
      1,
      roundHalfEven(((rect.y + rect.h) / 100) * srcH) - top,
    ),
  };
}

/**
 * Return what a zoom player needs to show a media *as the alias it is*.
 *
 * A video alias owns no file: every player streams its whole source video,
 * so the in/out points and the rectangle have to travel with the URL or the
 * preview shows footage the alias does not contain. Null on anything that is
 * not an alias — an ordinary media plays as itself.
 */
export function zoomClip(clip: ClipInfo | null | undefined): ZoomClip | null {
  if (!clip) return null;
  return {
    range: clip.range,
    rect: clip.rect ?? null,
    width: clip.width ?? null,
    height: clip.height ?? null,
  };
}
