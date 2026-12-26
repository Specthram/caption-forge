/**
 * Timeline of the video-alias editor: an absolute overview plus a zoomable
 * strip, the two navigation surfaces a multi-hour source needs.
 *
 * The **overview** always spans the whole video: it shows where the segment
 * sits, where the video's other aliases are, and which slice the strip below
 * is currently magnifying. Dragging it re-centres that window.
 *
 * The **strip** only ever renders the window (`win.start` → `win.start+dur`),
 * so the cost of painting is independent of the source's length. Wheel zooms
 * it around the cursor, shift+wheel pans, dragging the background scrubs and
 * dragging a handle trims — every time value snapping to the *target* fps
 * grid, and every trim landing on a valid frame count.
 *
 * The static layers are memoised apart from the playhead: playback moves the
 * playhead ~60 times a second, and re-painting 220 waveform bars and ten
 * thumbnails at that rate would make the editor stutter.
 */

import { memo, useRef } from "react";
import type { ClipRange } from "../../api/types";
import { colors, font } from "../../design/tokens";
import { shortTime, snapRange, snapTime, timecode } from "../../lib/clipFrames";
import type { FrameRule } from "../../lib/clipFrames";

/** Height of the two bars, and how many thumbnail cells the strip shows. */
const OVERVIEW_H = 20;
const STRIP_H = 70;
const THUMBS = 10;

/** Width of a trim handle, in pixels. */
const HANDLE_W = 9;

/** Shortest window the strip can zoom into, in seconds. */
const MIN_WINDOW = 0.4;

/** Frame ticks are only drawn once the window holds few enough frames. */
const MAX_TICKS = 110;

/** Thumbnail timestamps are quantised so panning reuses cached frames. */
const THUMB_STEP = 0.5;

export interface TimelineWindow {
  start: number;
  dur: number;
}

/** One other alias of the same video, drawn as a marker on both bars. */
export interface AliasMark {
  id: number;
  start: number;
  end: number;
}

interface TimelineProps {
  mediaId: number;
  duration: number;
  fps: number;
  rule: FrameRule;
  range: ClipRange;
  playhead: number;
  win: TimelineWindow;
  bars: number[];
  muted: boolean;
  aliases: AliasMark[];
  onScrub: (time: number) => void;
  onRange: (range: ClipRange) => void;
  onWindow: (win: TimelineWindow) => void;
}

const clamp = (value: number, lo: number, hi: number) =>
  Math.max(lo, Math.min(hi, value));

/** Clamp a window so it always stays inside the source. */
function fitWindow(start: number, dur: number, duration: number) {
  const span = clamp(dur, MIN_WINDOW, Math.max(MIN_WINDOW, duration));
  return { start: clamp(start, 0, Math.max(0, duration - span)), dur: span };
}

/** Where a time sits inside a span, as a CSS percentage. */
function pct(time: number, start: number, span: number) {
  return ((time - start) / span) * 100;
}

export function ClipTimeline(props: TimelineProps) {
  const { duration, fps, rule, range, playhead, win, onScrub, onRange } = props;
  const overviewRef = useRef<HTMLDivElement>(null);
  const stripRef = useRef<HTMLDivElement>(null);

  /** The fraction of a bar's width a pointer sits at. */
  const fraction = (element: HTMLDivElement | null, clientX: number) => {
    const box = element?.getBoundingClientRect();
    if (!box || box.width <= 0) return 0;
    return clamp((clientX - box.left) / box.width, 0, 1);
  };

  // -- Overview: dragging anywhere centres the magnified window on it. -------
  const centreWindow = (clientX: number) => {
    const time = fraction(overviewRef.current, clientX) * duration;
    props.onWindow(fitWindow(time - win.dur / 2, win.dur, duration));
  };

  const onOverviewDown = (event: React.MouseEvent) => {
    event.preventDefault();
    centreWindow(event.clientX);
    const move = (moveEvent: MouseEvent) => centreWindow(moveEvent.clientX);
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };

  // -- Strip: wheel zooms around the cursor, shift+wheel pans. ---------------
  const onWheel = (event: React.WheelEvent) => {
    const frac = fraction(stripRef.current, event.clientX);
    if (event.shiftKey) {
      const step = win.dur * 0.25 * (event.deltaY > 0 ? 1 : -1);
      props.onWindow(fitWindow(win.start + step, win.dur, duration));
      return;
    }
    const anchor = win.start + frac * win.dur;
    const dur = clamp(
      win.dur * (event.deltaY > 0 ? 1.25 : 0.8),
      MIN_WINDOW,
      duration,
    );
    props.onWindow(fitWindow(anchor - frac * dur, dur, duration));
  };

  const timeAt = (clientX: number) =>
    snapTime(
      win.start + fraction(stripRef.current, clientX) * win.dur,
      fps,
      duration,
    );

  /** Drag the background: scrub, snapped to the target-fps grid. */
  const onStripDown = (event: React.MouseEvent) => {
    event.preventDefault();
    onScrub(timeAt(event.clientX));
    const move = (moveEvent: MouseEvent) => onScrub(timeAt(moveEvent.clientX));
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };

  /**
   * Drag a handle: trim, keeping the in point where the user put it.
   *
   * A segment only holds `mod * n + base` frames, so one of the two bounds has
   * to absorb that rule — and it is always the out point, whichever handle is
   * in hand. Dragging OUT therefore never touches the in frame: it lands on
   * the valid count nearest the cursor. Dragging IN pins it under the cursor
   * and re-derives the out point. A start frame chosen deliberately is what
   * the whole edit hangs on; it may only move when it is the one being
   * dragged.
   */
  const onHandleDown = (event: React.MouseEvent, edge: "in" | "out") => {
    event.preventDefault();
    event.stopPropagation();
    const frame = 1 / fps;
    const trim = (clientX: number) => {
      // Clamped so a handle dragged past its opposite shrinks the segment to
      // one frame instead of flipping the range inside out.
      const time = timeAt(clientX);
      const next =
        edge === "in"
          ? snapRange(
              Math.min(time, range.end - frame),
              range.end,
              fps,
              rule,
              "end",
              duration,
            )
          : snapRange(
              range.start,
              Math.max(time, range.start + frame),
              fps,
              rule,
              "end",
              duration,
            );
      onRange(next);
    };
    trim(event.clientX);
    const move = (moveEvent: MouseEvent) => trim(moveEvent.clientX);
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };

  const inPct = pct(range.start, win.start, win.dur);
  const outPct = pct(range.end, win.start, win.dur);

  return (
    <>
      <div
        ref={overviewRef}
        onMouseDown={onOverviewDown}
        title="Drag to move the magnified window"
        style={{
          position: "relative",
          height: OVERVIEW_H,
          width: "100%",
          borderRadius: 4,
          overflow: "hidden",
          cursor: "ew-resize",
          userSelect: "none",
          background: colors.clipTrack,
          border: `1px solid ${colors.border}`,
        }}
      >
        <OverviewLayers
          duration={duration}
          range={range}
          win={win}
          aliases={props.aliases}
        />
        <Playhead time={playhead} start={0} span={duration} />
      </div>

      <div
        ref={stripRef}
        onWheel={onWheel}
        onMouseDown={onStripDown}
        style={{
          position: "relative",
          height: STRIP_H,
          width: "100%",
          borderRadius: 5,
          overflow: "hidden",
          cursor: "text",
          userSelect: "none",
          background: colors.clipTrack,
          border: `1px solid ${colors.border}`,
        }}
      >
        <StripLayers
          mediaId={props.mediaId}
          duration={duration}
          fps={fps}
          range={range}
          win={win}
          bars={props.bars}
          muted={props.muted}
          aliases={props.aliases}
        />
        <Handle pctLeft={inPct} edge="in" onDown={onHandleDown} />
        <Handle pctLeft={outPct} edge="out" onDown={onHandleDown} />
        <Playhead time={playhead} start={win.start} span={win.dur} />
      </div>
    </>
  );
}

/** The ember scrub line, the one thing that moves during playback. */
function Playhead({
  time,
  start,
  span,
}: {
  time: number;
  start: number;
  span: number;
}) {
  const left = pct(time, start, span);
  if (left < -1 || left > 101) return null;
  return (
    <span
      style={{
        position: "absolute",
        top: 0,
        bottom: 0,
        left: `${left}%`,
        width: 1.5,
        background: colors.accent,
        pointerEvents: "none",
      }}
    />
  );
}

/**
 * IN / OUT grab handle of the segment.
 *
 * Each handle sits *outside* its bound so it never covers the segment, which
 * would put it out of reach at either end of the strip — the in point of a
 * segment starting at 00:00 is exactly the case the editor has to support.
 * The offsets are therefore clamped to the strip, so a handle pinned to an
 * edge folds inwards and stays grabbable.
 */
function Handle({
  pctLeft,
  edge,
  onDown,
}: {
  pctLeft: number;
  edge: "in" | "out";
  onDown: (event: React.MouseEvent, edge: "in" | "out") => void;
}) {
  if (pctLeft < -2 || pctLeft > 102) return null;
  return (
    <span
      onMouseDown={(event) => onDown(event, edge)}
      title={edge === "in" ? "Trim the in point" : "Trim the out point"}
      style={{
        position: "absolute",
        top: 0,
        bottom: 0,
        left:
          edge === "in"
            ? `max(0px, calc(${pctLeft}% - ${HANDLE_W}px))`
            : `min(calc(100% - ${HANDLE_W}px), ${pctLeft}%)`,
        width: HANDLE_W,
        background: colors.clip,
        color: colors.onClip,
        fontSize: 8,
        lineHeight: `${STRIP_H}px`,
        textAlign: "center",
        cursor: "ew-resize",
      }}
    >
      {edge === "in" ? "❮" : "❯"}
    </span>
  );
}

/**
 * The overview's static content: the video's other aliases, the segment and
 * the box showing which slice the strip magnifies.
 */
const OverviewLayers = memo(function OverviewLayers({
  duration,
  range,
  win,
  aliases,
}: {
  duration: number;
  range: ClipRange;
  win: TimelineWindow;
  aliases: AliasMark[];
}) {
  const band = (
    start: number,
    end: number,
    background: string,
    key: string,
  ) => (
    <span
      key={key}
      style={{
        position: "absolute",
        top: 0,
        bottom: 0,
        left: `${pct(start, 0, duration)}%`,
        width: `${((end - start) / duration) * 100}%`,
        background,
        pointerEvents: "none",
      }}
    />
  );
  const label = (text: string, side: "left" | "right") => (
    <span
      style={{
        position: "absolute",
        top: 3,
        [side]: 5,
        fontFamily: font.mono,
        fontSize: 8.5,
        color: colors.textFaint,
        pointerEvents: "none",
      }}
    >
      {text}
    </span>
  );
  return (
    <>
      {aliases.map((alias) =>
        band(
          alias.start,
          alias.end,
          "rgba(111,168,220,0.35)",
          `alias-${alias.id}`,
        ),
      )}
      {band(range.start, range.end, "rgba(111,168,220,0.55)", "segment")}
      <span
        style={{
          position: "absolute",
          top: 0,
          bottom: 0,
          left: `${pct(win.start, 0, duration)}%`,
          width: `${(win.dur / duration) * 100}%`,
          border: `1px solid ${colors.textMuted}`,
          background: "rgba(255,255,255,0.07)",
          boxSizing: "border-box",
          pointerEvents: "none",
        }}
      />
      {label("0:00", "left")}
      {label(shortTime(duration), "right")}
    </>
  );
});

/**
 * The strip's static content, bottom-up: thumbnails, waveform, frame ticks,
 * alias markers, the shades outside the segment and the segment's own edges.
 */
const StripLayers = memo(function StripLayers({
  mediaId,
  duration,
  fps,
  range,
  win,
  bars,
  muted,
  aliases,
}: {
  mediaId: number;
  duration: number;
  fps: number;
  range: ClipRange;
  win: TimelineWindow;
  bars: number[];
  muted: boolean;
  aliases: AliasMark[];
}) {
  const cells = Array.from({ length: THUMBS }, (_, index) => {
    const time = win.start + (index + 0.5) * (win.dur / THUMBS);
    return {
      index,
      time,
      // Quantised so panning by a few pixels reuses the cached frame.
      key: Math.round(time / THUMB_STEP) * THUMB_STEP,
    };
  });
  const ticks =
    win.dur * fps <= MAX_TICKS
      ? Array.from(
          { length: Math.floor(win.dur * fps) + 1 },
          (_, index) => Math.ceil(win.start * fps) / fps + index / fps,
        )
      : [];
  const barCount = bars.length;

  return (
    <>
      <div style={{ position: "absolute", inset: 0, display: "flex" }}>
        {cells.map((cell) => (
          <div
            key={cell.index}
            style={{
              flex: 1,
              position: "relative",
              overflow: "hidden",
              borderRight: `1px solid ${colors.app}`,
            }}
          >
            {/* Eager on purpose: the strip is always on screen while the
                editor is open, and a lazily-loaded cell would leave the
                timeline blank exactly when it is being read. */}
            <img
              src={`/api/clips/frame/${mediaId}?t=${cell.key}&width=160`}
              alt=""
              draggable={false}
              style={{
                width: "100%",
                height: "100%",
                objectFit: "cover",
                opacity: 0.5,
              }}
            />
            <span
              style={{
                position: "absolute",
                bottom: 1,
                left: 2,
                fontFamily: font.mono,
                fontSize: 8,
                color: "rgba(255,255,255,0.62)",
              }}
            >
              {shortTime(cell.time)}
            </span>
          </div>
        ))}
      </div>

      {barCount > 0 && (
        <div
          style={{
            position: "absolute",
            left: 0,
            right: 0,
            bottom: 0,
            height: "56%",
            display: "flex",
            alignItems: "flex-end",
            gap: 1,
            pointerEvents: "none",
          }}
        >
          {Array.from({ length: 110 }, (_, index) => {
            const time = win.start + ((index + 0.5) / 110) * win.dur;
            const bar =
              bars[
                Math.min(
                  barCount - 1,
                  Math.max(0, Math.round((time / duration) * barCount)),
                )
              ] ?? 0;
            const inside = time >= range.start && time <= range.end;
            return (
              <span
                key={index}
                style={{
                  flex: 1,
                  height: `${Math.max(4, bar * 100)}%`,
                  background: muted
                    ? "rgba(224,179,86,0.4)"
                    : inside
                      ? "rgba(111,168,220,0.6)"
                      : "rgba(255,255,255,0.16)",
                }}
              />
            );
          })}
        </div>
      )}

      {ticks.map((tick) => (
        <span
          key={tick}
          style={{
            position: "absolute",
            top: 0,
            height: 6,
            left: `${pct(tick, win.start, win.dur)}%`,
            width: 1,
            background: "rgba(255,255,255,0.22)",
            pointerEvents: "none",
          }}
        />
      ))}

      {aliases.map((alias) => (
        <span
          key={alias.id}
          title="Another alias of this video"
          style={{
            position: "absolute",
            top: 0,
            height: 4,
            left: `${pct(alias.start, win.start, win.dur)}%`,
            width: `${((alias.end - alias.start) / win.dur) * 100}%`,
            background: colors.clip,
            pointerEvents: "none",
          }}
        />
      ))}

      <span
        style={{
          position: "absolute",
          top: 0,
          bottom: 0,
          left: 0,
          width: `${Math.max(0, pct(range.start, win.start, win.dur))}%`,
          background: "rgba(8,9,11,0.62)",
          pointerEvents: "none",
        }}
      />
      <span
        style={{
          position: "absolute",
          top: 0,
          bottom: 0,
          left: `${Math.min(100, pct(range.end, win.start, win.dur))}%`,
          right: 0,
          background: "rgba(8,9,11,0.62)",
          pointerEvents: "none",
        }}
      />
      <span
        style={{
          position: "absolute",
          top: 0,
          bottom: 0,
          left: `${pct(range.start, win.start, win.dur)}%`,
          width: `${((range.end - range.start) / win.dur) * 100}%`,
          borderTop: `2px solid ${colors.clip}`,
          borderBottom: `2px solid ${colors.clip}`,
          boxSizing: "border-box",
          pointerEvents: "none",
        }}
      />
      <span
        style={{
          position: "absolute",
          top: 3,
          right: 6,
          fontFamily: font.mono,
          fontSize: 8.5,
          color: colors.textFaint,
          pointerEvents: "none",
        }}
      >
        {timecode(win.start, fps)} → {timecode(win.start + win.dur, fps)}
      </span>
    </>
  );
});
