/**
 * Video-alias editor — cut a trimmed, cropped segment out of a source video.
 *
 * A video alias is the moving-image twin of a crop: nothing is written, the
 * database only records the in/out points, the rectangle, a target frame rate
 * and an audio flag, and ffmpeg renders the segment when the dataset is
 * deployed. The editor therefore has to be exact about two things at once —
 * *where* the rectangle sits (identical mechanics to the crop overlay: wheel
 * zooms the viewport, drags are divided by the zoom, affordances are
 * counter-scaled) and *how many frames* the segment holds.
 *
 * The frame count is the load-bearing constraint. A trainer only accepts
 * `4n+1` frames (Wan) or `8n+1` (LTX), counted at a target fps that is
 * usually not the source's, so every mutation of the range goes through
 * `snapRange` and the counter is never allowed to show an invalid value. The
 * backend re-snaps identically on save, so the two can never disagree.
 *
 * Everything the user edits lives in local state, not the UI store: playback
 * moves the playhead sixty times a second, and the timeline's heavy layers
 * are memoised apart from it (see `ClipTimeline`).
 */

import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  useClipSource,
  useClipWaveform,
  useClips,
  useCreateClip,
  useDatasets,
  useSetVideoConfig,
  useUpdateClip,
} from "../../api/hooks";
import type {
  ClipInfo,
  ClipMode,
  ClipRange,
  CropRatio,
  CropRect,
} from "../../api/types";
import { colors, font } from "../../design/tokens";
import { bucketOf } from "../../lib/aspectBuckets";
import {
  deploySize,
  durationFor,
  framesBetween,
  isWholeSecond,
  parseTimecode,
  pixelRect,
  rangeOfFrames,
  ruleLabel,
  shiftRange,
  snapRange,
  snapTime,
  timecode,
  validFrames,
} from "../../lib/clipFrames";
import type { FrameRule } from "../../lib/clipFrames";
import { useUiStore } from "../../store/uiStore";
import { ClipTimeline } from "../molecules/ClipTimeline";
import type { TimelineWindow } from "../molecules/ClipTimeline";
import { FrameRuleInput } from "../molecules/FrameRuleInput";

/** Smallest crop side, in percent of the source (mirrors the crop overlay). */
const MIN_SIDE = 8;

/** How much of the source the window shows around a fresh segment. */
const WINDOW_PADDING = 4;
const WINDOW_MIN = 12;

const RATIOS: CropRatio[] = [
  "free",
  "1:1",
  "16:9",
  "9:16",
  "4:3",
  "3:4",
  "3:2",
  "2:3",
];

type Handle = "nw" | "ne" | "se" | "sw" | "n" | "s" | "e" | "w";

const CORNERS: Handle[] = ["nw", "ne", "se", "sw"];
const EDGES: Handle[] = ["n", "s", "e", "w"];

const HANDLE_POS: Record<
  Handle,
  { top: string; left: string; cursor: string }
> = {
  nw: { top: "0%", left: "0%", cursor: "nwse-resize" },
  ne: { top: "0%", left: "100%", cursor: "nesw-resize" },
  se: { top: "100%", left: "100%", cursor: "nwse-resize" },
  sw: { top: "100%", left: "0%", cursor: "nesw-resize" },
  n: { top: "0%", left: "50%", cursor: "ns-resize" },
  s: { top: "100%", left: "50%", cursor: "ns-resize" },
  e: { top: "50%", left: "100%", cursor: "ew-resize" },
  w: { top: "50%", left: "0%", cursor: "ew-resize" },
};

const DEFAULT_RECT: CropRect = { x: 0, y: 0, w: 100, h: 100 };

const clamp = (value: number, lo: number, hi: number) =>
  Math.max(lo, Math.min(hi, value));

/** The numeric aspect ratio of a lock, or null when the frame is free. */
function ratioNum(ratio: CropRatio): number | null {
  if (ratio === "free") return null;
  const [w, h] = ratio.split(":").map(Number);
  return w / h;
}

/** Re-derive the height from the width under a lock, keeping it in frame. */
function applyRatio(rect: CropRect, ratio: CropRatio, aspect: number) {
  const target = ratioNum(ratio);
  if (!target) return rect;
  const next = { ...rect };
  let height = (next.w * aspect) / target;
  if (next.y + height > 100) {
    height = 100 - next.y;
    next.w = (height * target) / aspect;
  }
  next.h = height;
  return next;
}

/**
 * The largest box of `ratio` that fits inside a `width x height` stage.
 *
 * Sized here rather than left to `aspect-ratio` + `max-width` on purpose: a
 * CSS box with a definite height keeps that height when the max-width clamps
 * it, so a wide source in a tall stage is drawn squeezed — which is exactly
 * what a framing tool must never do. Both bounds have to be applied at once,
 * and only the measured stage can say which one bites.
 */
function fitBox(width: number, height: number, ratio: number) {
  if (!(width > 0 && height > 0 && ratio > 0)) return { w: 0, h: 0 };
  const w = Math.min(width, height * ratio);
  return { w, h: w / ratio };
}

interface DragState {
  handle: Handle | "move" | "pan";
  sx: number;
  sy: number;
  rect: CropRect;
  bw: number;
  bh: number;
  z: number;
  tx: number;
  ty: number;
}

/**
 * Mount point: keeps the editor unmounted until it is opened, and gives each
 * opening a fresh instance (its whole state is derived from the source it
 * opens on, so re-deriving it in place would be more code than remounting).
 */
export function VideoAliasOverlay() {
  const state = useUiStore((store) => store.videoAlias);
  const datasetId = useUiStore((store) => store.datasetId);
  const close = useUiStore((store) => store.closeVideoAlias);
  if (!state.open || state.mediaId == null) return null;
  return (
    <VideoAliasEditor
      key={`${state.mediaId}:${state.editId ?? "new"}`}
      mediaId={state.mediaId}
      editId={state.editId}
      seed={state.seed}
      datasetId={datasetId}
      onClose={close}
    />
  );
}

function VideoAliasEditor({
  mediaId,
  editId,
  seed,
  datasetId,
  onClose,
}: {
  mediaId: number;
  editId: number | null;
  seed: ClipInfo | null;
  datasetId: number | null;
  onClose: () => void;
}) {
  const source = useClipSource(mediaId);
  const waveform = useClipWaveform(mediaId);
  const siblings = useClips(mediaId, datasetId);
  const datasets = useDatasets();
  const createClip = useCreateClip();
  const updateClip = useUpdateClip();
  const setConfig = useSetVideoConfig();

  const videoRef = useRef<HTMLVideoElement>(null);
  const boxRef = useRef<HTMLDivElement>(null);
  const stageBox = useRef<ResizeObserver | null>(null);
  const drag = useRef<DragState | null>(null);
  const [stage, setStage] = useState({ w: 0, h: 0 });

  const [range, setRange] = useState<ClipRange | null>(null);
  const [win, setWin] = useState<TimelineWindow | null>(null);
  const [rect, setRect] = useState<CropRect>(seed?.rect ?? DEFAULT_RECT);
  const [ratio, setRatio] = useState<CropRatio>(seed?.ratio ?? "free");
  const [mode, setMode] = useState<ClipMode>("wan");
  const [rule, setRule] = useState<FrameRule>({ mod: 4, base: 1 });
  const [fps, setFps] = useState(seed?.fps ?? 16);
  const [mute, setMute] = useState(seed?.mute ?? false);
  const [playhead, setPlayhead] = useState(seed?.range.start ?? 0);
  const [playing, setPlaying] = useState(false);
  const [preview, setPreview] = useState(false);
  const [confirm, setConfirm] = useState(false);
  const [view, setView] = useState({ z: 1, tx: 0, ty: 0 });

  const data = source.data;
  const duration = data?.duration ?? 0;

  // First paint with a resolved source: adopt the video's own profile, and
  // seat a fresh segment at the profile's canonical length.
  //
  // A clip cut at the video's current rate follows the video's own rule —
  // that is what the backend re-snaps it against on save, and a custom
  // `17n+5` at 24 fps must not be read back as LTX's 8n+1 just because the
  // rate matches. Only a clip cut at another rate is placed by its rate.
  useEffect(() => {
    if (!data || range) return;
    const config = data.config;
    const sameRate = !seed || Math.abs(seed.fps - config.fps) < 0.01;
    const startMode = sameRate ? config.mode : modeOfFps(data, seed.fps);
    const startFps = seed?.fps ?? config.fps;
    const preset = data.profiles[startMode];
    const startRule = sameRate
      ? { mod: config.mod, base: config.base }
      : { mod: preset.mod, base: preset.base };
    const initial =
      seed?.range ??
      snapRange(
        0,
        durationFor(preset.frames ?? 81, startFps),
        startFps,
        startRule,
        "end",
        data.duration,
      );
    const span = Math.max(
      WINDOW_MIN,
      (initial.end - initial.start) * WINDOW_PADDING,
    );
    setMode(startMode);
    setRule(startRule);
    setFps(startFps);
    setRange(initial);
    setPlayhead(initial.start);
    setWin({
      start: clamp(
        (initial.start + initial.end) / 2 - span / 2,
        0,
        Math.max(0, data.duration - span),
      ),
      dur: Math.min(span, Math.max(1, data.duration)),
    });
  }, [data, range, seed]);

  // The stage is what bounds the framing box, and it changes with the window,
  // so it is measured rather than guessed. Observing the stage — never the box
  // it sizes — keeps the loop open. A ref callback rather than an effect: the
  // stage only exists once the source has resolved.
  const stageRef = useCallback((node: HTMLDivElement | null) => {
    stageBox.current?.disconnect();
    if (!node) return;
    stageBox.current = new ResizeObserver(([entry]) => {
      const size = entry.contentRect;
      setStage({ w: size.width, h: size.height });
    });
    stageBox.current.observe(node);
  }, []);

  /** Move the playhead, seeking the element and stopping playback. */
  const seek = useCallback(
    (time: number, keepPlaying = false) => {
      const snapped = snapTime(time, fps, duration);
      setPlayhead(snapped);
      const video = videoRef.current;
      if (video) video.currentTime = snapped;
      if (!keepPlaying) {
        setPlaying(false);
        video?.pause();
      }
    },
    [duration, fps],
  );

  // Playback is a segment loop: the element runs freely and is snapped back
  // to the in point whenever it runs past the out point.
  //
  // Driven by a timer rather than by animation frames on purpose. The loop is
  // not decoration — it is what keeps playback inside the segment — and a
  // renderer that is throttled, offscreen or simply not compositing stops
  // serving frame callbacks, which would let the video run past the out point
  // unchecked. Twenty-five ticks a second is smooth for a scrub line and
  // cheap, since the timeline's heavy layers are memoised apart from it.
  useEffect(() => {
    const video = videoRef.current;
    if (!playing || !video || !range) return undefined;
    const tick = () => {
      if (video.currentTime >= range.end - 0.001) {
        video.currentTime = range.start;
      }
      setPlayhead(video.currentTime);
    };
    const timer = window.setInterval(tick, 40);
    return () => window.clearInterval(timer);
  }, [playing, range]);

  const togglePlay = useCallback(() => {
    const video = videoRef.current;
    if (!video || !range) return;
    if (playing) {
      video.pause();
      setPlaying(false);
      return;
    }
    if (video.currentTime < range.start || video.currentTime >= range.end) {
      video.currentTime = range.start;
    }
    void video.play();
    setPlaying(true);
  }, [playing, range]);

  /** Step the playhead by whole target-fps frames. */
  const step = useCallback(
    (frames: number) => seek(playhead + frames / fps),
    [fps, playhead, seek],
  );

  /**
   * Set one bound on the playhead's frame, re-snapping the out point.
   *
   * The out point is always the one that absorbs the frame rule: setting IN
   * pins it exactly under the playhead, and setting OUT leaves the in frame
   * untouched, landing on the valid count nearest the playhead. An in point
   * placed on purpose is never allowed to drift.
   *
   * Setting a bound *past* the opposite one would collapse the segment to a
   * single frame — technically valid, never what was meant. The segment is
   * then slid instead: it keeps its length and starts (or ends) where the
   * playhead is, which is how a razor behaves.
   */
  const setBound = useCallback(
    (edge: "in" | "out") => {
      if (!range) return;
      const frames = framesBetween(range.start, range.end, fps);
      const crossed =
        edge === "in" ? playhead >= range.end : playhead <= range.start;
      if (crossed) {
        const span = durationFor(frames, fps);
        setRange(
          shiftRange(
            range,
            (edge === "in" ? playhead : playhead - span) - range.start,
            duration,
          ),
        );
        return;
      }
      setRange(
        edge === "in"
          ? snapRange(playhead, range.end, fps, rule, "end", duration)
          : snapRange(range.start, playhead, fps, rule, "end", duration),
      );
    },
    [duration, fps, playhead, range, rule],
  );

  // Keyboard: the shortcuts of a cutting tool. Escape steps back through the
  // confirm dialog and the preview before closing the editor.
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement | null;
      if (target && /^(INPUT|TEXTAREA)$/.test(target.tagName)) return;
      switch (event.key) {
        case "Escape":
          if (confirm) setConfirm(false);
          else if (preview) setPreview(false);
          else onClose();
          break;
        case " ":
          event.preventDefault();
          togglePlay();
          break;
        case "ArrowLeft":
          event.preventDefault();
          step(-1);
          break;
        case "ArrowRight":
          event.preventDefault();
          step(1);
          break;
        case "i":
        case "I":
          setBound("in");
          break;
        case "o":
        case "O":
          setBound("out");
          break;
        default:
          break;
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [confirm, onClose, preview, setBound, step, togglePlay]);

  const aspect = data && data.height ? data.width / data.height : 16 / 9;
  const box = data ? pixelRect(rect, data.width, data.height) : null;
  const frames = range ? framesBetween(range.start, range.end, fps) : 0;
  // The deploy resolution follows the profile the *frame rate* belongs to,
  // not the mode chip that is lit: the renderer resolves it the same way
  // (see src.sqlite_store.clips.clip_spec), and picking the "16 · 1:2"
  // decimation of a 32 fps source must deploy at Wan's 480 like the Wan chip
  // would. The mode still owns the frame rule, which fps alone cannot say.
  const shortSide = data
    ? (data.profiles[modeOfFps(data, fps)]?.short_side ?? 480)
    : 480;
  const [deployW, deployH] = box
    ? deploySize(box.width, box.height, shortSide)
    : [0, 0];
  const bucket = bucketOf(deployW || 1, deployH || 1);
  const aliases = useMemo(
    () =>
      (siblings.data?.clips ?? [])
        .filter((clip) => clip.id !== editId)
        .map((clip) => ({
          id: clip.id,
          start: clip.range.start,
          end: clip.range.end,
        })),
    [siblings.data, editId],
  );
  const dataset = datasets.data?.datasets.find((row) => row.id === datasetId);

  // -- Crop mechanics (identical to the image overlay) -----------------------
  const onDown = (event: React.MouseEvent, handle: Handle | "move" | "pan") => {
    event.preventDefault();
    event.stopPropagation();
    const bounds = boxRef.current?.getBoundingClientRect();
    if (!bounds) return;
    drag.current = {
      handle,
      sx: event.clientX,
      sy: event.clientY,
      rect: { ...rect },
      bw: bounds.width,
      bh: bounds.height,
      ...view,
    };
    const move = (moveEvent: MouseEvent) => onDrag(moveEvent);
    const up = () => {
      window.removeEventListener("mousemove", move);
      window.removeEventListener("mouseup", up);
      drag.current = null;
    };
    window.addEventListener("mousemove", move);
    window.addEventListener("mouseup", up);
  };

  const onDrag = (event: MouseEvent) => {
    const drift = drag.current;
    if (!drift) return;
    if (drift.handle === "pan") {
      setView({
        z: drift.z,
        tx: clamp(
          drift.tx + (event.clientX - drift.sx),
          drift.bw * (1 - drift.z),
          0,
        ),
        ty: clamp(
          drift.ty + (event.clientY - drift.sy),
          drift.bh * (1 - drift.z),
          0,
        ),
      });
      return;
    }
    // Deltas are in source percent: divide by the viewport zoom so the
    // rectangle tracks the cursor 1:1 whatever the magnification.
    const dx = ((event.clientX - drift.sx) / (drift.bw * drift.z)) * 100;
    const dy = ((event.clientY - drift.sy) / (drift.bh * drift.z)) * 100;
    const { x, y, w, h } = drift.rect;

    if (drift.handle === "move") {
      setRect({
        x: clamp(x + dx, 0, 100 - w),
        y: clamp(y + dy, 0, 100 - h),
        w,
        h,
      });
      return;
    }
    setRect(resize(drift.handle, drift.rect, dx, dy, ratioNum(ratio), aspect));
  };

  const onWheel = (event: React.WheelEvent) => {
    const bounds = boxRef.current?.getBoundingClientRect();
    if (!bounds) return;
    const sx = event.clientX - bounds.left;
    const sy = event.clientY - bounds.top;
    const next = clamp(view.z * (event.deltaY > 0 ? 0.9 : 1.1), 1, 10);
    setView({
      z: next,
      tx: clamp(
        sx - ((sx - view.tx) / view.z) * next,
        bounds.width * (1 - next),
        0,
      ),
      ty: clamp(
        sy - ((sy - view.ty) / view.z) * next,
        bounds.height * (1 - next),
        0,
      ),
    });
  };

  const setPixel = (field: "x" | "y" | "w" | "h", raw: string) => {
    const value = parseInt(raw, 10);
    if (Number.isNaN(value) || !data) return;
    const lock = ratioNum(ratio);
    let { x, y, w, h } = rect;
    if (field === "w") {
      w = clamp((value / data.width) * 100, MIN_SIDE, 100);
      if (lock) h = (w * aspect) / lock;
    } else if (field === "h") {
      h = clamp((value / data.height) * 100, MIN_SIDE, 100);
      if (lock) w = (h * lock) / aspect;
    } else if (field === "x") {
      x = clamp((value / data.width) * 100, 0, 100);
    } else {
      y = clamp((value / data.height) * 100, 0, 100);
    }
    if (x + w > 100) x = Math.max(0, 100 - w);
    if (y + h > 100) y = Math.max(0, 100 - h);
    setRect({ x, y, w, h });
  };

  // -- Target fps ------------------------------------------------------------
  /**
   * Adopt a target rate, re-snapping the open segment onto its new grid.
   *
   * Wan and LTX bring their own frame rule; custom keeps the one in force
   * (or takes `nextRule`, typed in the rule boxes) so nudging the rate never
   * silently drops a `17n+5` back to "any count".
   */
  const applyFps = (
    nextFps: number,
    nextMode: ClipMode,
    nextRule?: FrameRule,
  ) => {
    if (!range || !data) return;
    const preset = data.profiles[nextMode];
    const resolved =
      nextMode === "custom"
        ? (nextRule ?? rule)
        : { mod: preset.mod, base: preset.base };
    setFps(nextFps);
    setMode(nextMode);
    setRule(resolved);
    setRange(
      snapRange(range.start, range.end, nextFps, resolved, "end", duration),
    );
    setConfig.mutate({
      media_id: mediaId,
      mode: nextMode,
      fps: nextFps,
      // Only custom owns its rule; the presets must not overwrite it.
      ...(nextMode === "custom" ? resolved : {}),
    });
  };

  const setFrames = (count: number) => {
    if (!range) return;
    setRange(rangeOfFrames(range, count, fps, rule, duration));
  };

  const save = () => {
    if (!range) return;
    if (editId != null) {
      updateClip.mutate(
        { id: editId, range, rect, ratio, fps, mute },
        { onSuccess: onClose },
      );
      return;
    }
    setConfirm(true);
  };

  const place = (placement: "replace" | "beside") => {
    if (!range || datasetId == null) return;
    createClip.mutate(
      {
        media_id: mediaId,
        range,
        rect,
        ratio,
        fps,
        mute,
        dataset_id: datasetId,
        mode: placement,
      },
      { onSuccess: onClose },
    );
  };

  const scrim: React.CSSProperties = {
    position: "fixed",
    inset: 0,
    zIndex: 78,
    background: "rgba(8,9,11,0.92)",
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
    padding: 20,
    gap: 10,
  };

  if (source.isError) {
    return (
      <div style={scrim}>
        <Notice
          title="This video cannot be aliased"
          body={String(
            (source.error as { message?: string })?.message ??
              "The source could not be read.",
          )}
          onClose={onClose}
        />
      </div>
    );
  }
  if (!data || !range || !win) {
    return (
      <div style={scrim}>
        <span style={{ color: colors.textMuted, fontFamily: font.mono }}>
          Reading the source…
        </span>
      </div>
    );
  }
  if (!data.ffmpeg) {
    return (
      <div style={scrim}>
        <Notice
          title="ffmpeg is required"
          body="A video alias is rendered by ffmpeg at deploy time. Install it, or point Settings → ffmpeg folder at a build, then reopen this editor."
          onClose={onClose}
        />
      </div>
    );
  }

  const band: React.CSSProperties = { width: "100%", maxWidth: 1240 };
  const previewAspect = box ? box.width / box.height : aspect;
  const frame = fitBox(stage.w, stage.h, preview ? previewAspect : aspect);

  return (
    <div style={scrim}>
      <header style={{ ...band, display: "flex", alignItems: "center", gap: 10 }}>
        <span style={{ fontSize: 13.5, fontWeight: 700, color: colors.text }}>
          ✂ Video alias — {data.name}
        </span>
        <span
          style={{
            fontFamily: font.mono,
            fontSize: 10.5,
            color: colors.textMuted,
          }}
        >
          {editId != null
            ? "editing alias"
            : `new · ${dataset?.name ?? "no dataset"}`}
        </span>
        <span style={{ flex: 1 }} />
        <span
          title="Target frame rate, frame rule and source rate"
          style={{
            fontFamily: font.mono,
            fontSize: 10,
            color: colors.clip,
            background: colors.clipPill,
            border: `1px solid ${colors.clipBorder}`,
            borderRadius: 10,
            padding: "3px 9px",
          }}
        >
          {mode.toUpperCase()} · target {fps} fps · {ruleLabel(rule)} · src{" "}
          {data.fps || "?"} fps
        </span>
        <IconButton label="✕" title="Close" onClick={onClose} />
      </header>

      <div
        ref={stageRef}
        style={{
          ...band,
          flex: 1,
          minHeight: 0,
          height: "min(42vh, 100%)",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
        }}
      >
        <div
          ref={boxRef}
          onWheel={preview ? undefined : onWheel}
          onClick={preview ? () => setPreview(false) : undefined}
          style={{
            position: "relative",
            width: frame.w,
            height: frame.h,
            borderRadius: 5,
            overflow: "hidden",
            userSelect: "none",
            border: preview ? `1px solid ${colors.clipBorder}` : undefined,
            boxShadow: preview
              ? "0 0 40px rgba(111,168,220,0.16)"
              : undefined,
            cursor: preview ? "pointer" : undefined,
          }}
        >
          {/* One element for both modes: remounting it on a mode switch would
              drop the playback position mid-loop. In edit mode it sits under
              the pan/zoom layer; in preview it is blown up so only the
              rectangle's pixels are visible. */}
          <div
            onMouseDown={preview ? undefined : (event) => onDown(event, "pan")}
            style={
              preview
                ? {
                    position: "absolute",
                    width: `${(100 / rect.w) * 100}%`,
                    height: `${(100 / rect.h) * 100}%`,
                    left: `${(-rect.x / rect.w) * 100}%`,
                    top: `${(-rect.y / rect.h) * 100}%`,
                  }
                : {
                    position: "absolute",
                    inset: 0,
                    transformOrigin: "0 0",
                    transform: `translate(${view.tx}px, ${view.ty}px) scale(${view.z})`,
                    cursor: view.z > 1 ? "grab" : "default",
                  }
            }
          >
            <video
              ref={videoRef}
              src={data.file}
              muted={mute}
              playsInline
              preload="auto"
              onLoadedMetadata={() => {
                const video = videoRef.current;
                if (video) video.currentTime = range.start;
              }}
              style={{ width: "100%", height: "100%", objectFit: "fill" }}
            />
            {!preview && (
              <div
                onMouseDown={(event) => onDown(event, "move")}
                style={{
                  position: "absolute",
                  left: `${rect.x}%`,
                  top: `${rect.y}%`,
                  width: `${rect.w}%`,
                  height: `${rect.h}%`,
                  boxShadow: "0 0 0 9999px rgba(10,11,14,0.62)",
                  border: `${1.4 / view.z}px solid ${colors.clip}`,
                  cursor: "move",
                }}
              >
                <div
                  style={{
                    position: "absolute",
                    inset: 0,
                    pointerEvents: "none",
                    backgroundImage:
                      "linear-gradient(to right, rgba(111,168,220,0.32) 1px, transparent 1px)," +
                      "linear-gradient(to bottom, rgba(111,168,220,0.32) 1px, transparent 1px)",
                    backgroundSize: "33.333% 33.333%",
                  }}
                />
                <span
                  style={{
                    position: "absolute",
                    left: "50%",
                    top: "50%",
                    transform: `translate(-50%, -50%) scale(${1 / view.z})`,
                    pointerEvents: "none",
                    fontFamily: font.mono,
                    fontSize: 11.5,
                    color: "#fff",
                    background: "rgba(10,11,14,0.72)",
                    borderRadius: 5,
                    padding: "2px 6px",
                    whiteSpace: "nowrap",
                  }}
                >
                  {box?.width}×{box?.height} px
                </span>
                {[...CORNERS, ...(ratio === "free" ? EDGES : [])].map(
                  (handle) => (
                    <span
                      key={handle}
                      onMouseDown={(event) => onDown(event, handle)}
                      style={{
                        position: "absolute",
                        top: HANDLE_POS[handle].top,
                        left: HANDLE_POS[handle].left,
                        width: 12,
                        height: 12,
                        margin: -6,
                        borderRadius: 3,
                        background: colors.clip,
                        cursor: HANDLE_POS[handle].cursor,
                        transform: `scale(${1 / view.z})`,
                      }}
                    />
                  ),
                )}
              </div>
            )}
          </div>

          {preview ? (
            <>
              <span
                style={{
                  position: "absolute",
                  top: 6,
                  left: 8,
                  fontFamily: font.mono,
                  fontSize: 9.5,
                  color: "rgba(255,255,255,0.75)",
                }}
              >
                <span style={{ color: colors.danger }}>◉</span> LOOP — alias
                preview
              </span>
              <div
                style={{
                  position: "absolute",
                  left: 0,
                  right: 0,
                  bottom: 0,
                  padding: "14px 10px 6px",
                  display: "flex",
                  alignItems: "flex-end",
                  justifyContent: "space-between",
                  gap: 8,
                  fontFamily: font.mono,
                  background:
                    "linear-gradient(transparent, rgba(10,11,14,0.82))",
                  pointerEvents: "none",
                }}
              >
                <span style={{ fontSize: 10.5, color: "#fff" }}>
                  {timecode(playhead, fps)} · frame{" "}
                  {Math.max(
                    1,
                    Math.min(
                      frames,
                      framesBetween(range.start, playhead, fps),
                    ),
                  )}
                  /{frames}
                </span>
                <span
                  style={{
                    fontSize: 9.5,
                    color: "rgba(255,255,255,0.72)",
                    overflow: "hidden",
                    textOverflow: "ellipsis",
                    whiteSpace: "nowrap",
                  }}
                >
                  {deployW}×{deployH} @ {fps} fps · {mute ? "muted" : "♪"}
                </span>
              </div>
            </>
          ) : (
            <>
              <span
                style={{
                  position: "absolute",
                  top: 6,
                  left: 8,
                  fontFamily: font.mono,
                  fontSize: 10,
                  color: "rgba(255,255,255,0.5)",
                  pointerEvents: "none",
                }}
              >
                {data.name} · {data.width}×{data.height} · {data.fps || "?"} fps
                · zoom {Math.round(view.z * 100)}%
              </span>
              <span
                style={{
                  position: "absolute",
                  bottom: 6,
                  left: 8,
                  fontFamily: font.mono,
                  fontSize: 10.5,
                  color: "#fff",
                  background: "rgba(10,11,14,0.72)",
                  borderRadius: 5,
                  padding: "1px 6px",
                  pointerEvents: "none",
                }}
              >
                {timecode(playhead, fps)}
              </span>
              {view.z > 1.001 && (
                <button
                  type="button"
                  onClick={() => setView({ z: 1, tx: 0, ty: 0 })}
                  style={{
                    position: "absolute",
                    top: 6,
                    right: 8,
                    fontFamily: font.mono,
                    fontSize: 10,
                    color: colors.clip,
                    background: "rgba(20,21,25,0.92)",
                    border: `1px solid ${colors.borderControl}`,
                    borderRadius: 5,
                    padding: "2px 6px",
                    cursor: "pointer",
                  }}
                >
                  1:1 ⟲
                </button>
              )}
            </>
          )}
        </div>
      </div>

      <div style={{ ...band, display: "flex", flexDirection: "column", gap: 6 }}>
        <ClipTimeline
          mediaId={mediaId}
          duration={duration}
          fps={fps}
          rule={rule}
          range={range}
          playhead={playhead}
          win={win}
          bars={waveform.data?.bars ?? []}
          muted={mute}
          aliases={aliases}
          onScrub={seek}
          onRange={(next) => {
            setRange(next);
            seek(next.start);
          }}
          onWindow={setWin}
        />
        <span
          style={{
            fontFamily: font.mono,
            fontSize: 9.5,
            color: colors.textFaint,
          }}
        >
          wheel: zoom timeline · shift+wheel: pan · drag: scrub · handles snap
          to the {fps} fps grid | ←/→ frame step · I/O set in/out · space play
        </span>
      </div>

      <FpsRow
        band={band}
        data={data}
        fps={fps}
        mode={mode}
        frames={frames}
        rule={rule}
        onFps={applyFps}
        onFrames={setFrames}
      />

      <div style={{ ...band, display: "flex", alignItems: "center", gap: 8 }}>
        <ButtonGroup>
          <GroupButton
            title="Go to the in point"
            onClick={() => seek(range.start)}
          >
            ⏮
          </GroupButton>
          <GroupButton title="Previous frame" onClick={() => step(-1)}>
            ◂❙
          </GroupButton>
          <GroupButton
            title="Play or pause the segment loop"
            onClick={togglePlay}
            accent={playing}
          >
            {playing ? "⏸" : "▶"}
          </GroupButton>
          <GroupButton title="Next frame" onClick={() => step(1)}>
            ❙▸
          </GroupButton>
          <GroupButton
            title="Go to the out point"
            onClick={() => seek(range.end - 1 / fps)}
          >
            ⏭
          </GroupButton>
        </ButtonGroup>
        <span
          style={{ fontFamily: font.mono, fontSize: 12, color: colors.text }}
        >
          {timecode(playhead, fps)}
        </span>
        <TimecodeInput
          label="IN"
          value={range.start}
          fps={fps}
          onCommit={(time) =>
            setRange(
              snapRange(
                Math.min(time, range.end - 1 / fps),
                range.end,
                fps,
                rule,
                "end",
                duration,
              ),
            )
          }
        />
        <TimecodeInput
          label="OUT"
          value={range.end}
          fps={fps}
          onCommit={(time) =>
            setRange(
              snapRange(
                range.start,
                Math.max(time, range.start + 1 / fps),
                fps,
                rule,
                "end",
                duration,
              ),
            )
          }
        />
        <SmallButton label="Set IN · I" onClick={() => setBound("in")} />
        <SmallButton label="Set OUT · O" onClick={() => setBound("out")} />
        <span style={{ flex: 1 }} />
        <SmallButton
          label="◉ Loop preview"
          active={preview}
          onClick={() => setPreview((open) => !open)}
        />
        <SmallButton
          label={mute ? "⊘ audio muted" : "♪ audio kept"}
          warn={mute}
          disabled={!data.has_audio}
          title={
            data.has_audio
              ? "Drop the audio track at deploy"
              : "This video has no audio track"
          }
          onClick={() => setMute((value) => !value)}
        />
      </div>

      <SegmentRow
        band={band}
        range={range}
        fps={fps}
        rule={rule}
        frames={frames}
        duration={duration}
        box={box}
        source={{ width: data.width, height: data.height }}
        onRange={setRange}
        onFrames={setFrames}
        onPixel={setPixel}
      />

      <div style={{ ...band, display: "flex", alignItems: "center", gap: 10 }}>
        <Label>Ratio</Label>
        <ButtonGroup>
          {RATIOS.map((option) => (
            <GroupButton
              key={option}
              active={option === ratio}
              onClick={() => {
                setRatio(option);
                setRect(applyRatio(rect, option, aspect));
              }}
            >
              {option}
            </GroupButton>
          ))}
        </ButtonGroup>
        <span style={{ flex: 1 }} />
        <div style={{ textAlign: "right", fontFamily: font.mono }}>
          <div style={{ fontSize: 12, color: colors.text }}>
            crop {box?.width}×{box?.height}
          </div>
          <div style={{ fontSize: 10, color: colors.textMuted }}>
            → deploy {deployW}×{deployH} @ {fps} fps · {frames}f · bucket{" "}
            <span style={{ color: bucket.ok ? colors.ok : colors.warn }}>
              {bucket.label} {bucket.ok ? "✓" : "≈"}
            </span>
          </div>
        </div>
        <SmallButton label="Cancel" onClick={onClose} />
        <button
          type="button"
          onClick={save}
          disabled={
            updateClip.isPending || (editId == null && datasetId == null)
          }
          title={
            editId == null && datasetId == null
              ? "Select a dataset first — a video alias lives inside one"
              : undefined
          }
          style={{
            padding: "8px 18px",
            borderRadius: 7,
            border: "none",
            background: colors.clip,
            color: colors.onClip,
            fontSize: 12,
            fontWeight: 700,
            cursor: "pointer",
            opacity: editId == null && datasetId == null ? 0.5 : 1,
          }}
        >
          {editId != null ? "Save" : "Validate →"}
        </button>
      </div>

      {confirm && (
        <ConfirmDialog
          name={data.name}
          detail={`trim ${timecode(range.start, fps)} → ${timecode(
            range.end,
            fps,
          )}, crop to ${deployW}×${deployH}, ${fps} fps · ${frames} frames.`}
          pending={createClip.isPending}
          onBack={() => setConfirm(false)}
          onChoose={place}
        />
      )}
    </div>
  );
}

/** Which profile a stored rate belongs to, for reopening an existing clip. */
function modeOfFps(
  data: { profiles: Record<ClipMode, { fps: number }> },
  fps: number,
): ClipMode {
  const found = (Object.keys(data.profiles) as ClipMode[]).find(
    (key) => key !== "custom" && Math.abs(data.profiles[key].fps - fps) < 0.01,
  );
  return found ?? "custom";
}

/**
 * The rectangle a resize handle produces.
 *
 * Under a ratio lock only the corners are live: the height is derived from
 * the width, anchored to the opposite corner, and the width is re-derived
 * whenever the height would leave the frame.
 */
function resize(
  handle: Handle,
  start: CropRect,
  dx: number,
  dy: number,
  lock: number | null,
  aspect: number,
): CropRect {
  const ex = handle.includes("w") ? -1 : handle.includes("e") ? 1 : 0;
  const ey = handle.includes("n") ? -1 : handle.includes("s") ? 1 : 0;
  let left = start.x;
  let top = start.y;
  let right = start.x + start.w;
  let bottom = start.y + start.h;
  if (ex < 0) left = clamp(left + dx, 0, right - MIN_SIDE);
  if (ex > 0) right = clamp(right + dx, left + MIN_SIDE, 100);
  if (ey < 0) top = clamp(top + dy, 0, bottom - MIN_SIDE);
  if (ey > 0) bottom = clamp(bottom + dy, top + MIN_SIDE, 100);
  let width = right - left;

  if (lock && ex !== 0) {
    let height = (width * aspect) / lock;
    if (ey < 0) {
      top = bottom - height;
      if (top < 0) {
        top = 0;
        height = bottom;
        width = (height * lock) / aspect;
        left = right - width;
      }
    } else {
      bottom = top + height;
      if (bottom > 100) {
        bottom = 100;
        height = bottom - top;
        width = (height * lock) / aspect;
        left = right - width;
      }
    }
    if (left < 0) {
      left = 0;
      width = right - left;
      height = (width * aspect) / lock;
      if (ey < 0) top = bottom - height;
      else bottom = top + height;
    }
  }
  return { x: left, y: top, w: width, h: bottom - top };
}

/** Target-fps chips: the presets, the source's clean decimations, a free box. */
function FpsRow({
  band,
  data,
  fps,
  mode,
  frames,
  rule,
  onFps,
  onFrames,
}: {
  band: React.CSSProperties;
  data: {
    fps: number;
    profiles: Record<ClipMode, { fps: number }>;
    decimations: { fps: number; divisor: number }[];
    resample: string;
  };
  fps: number;
  mode: ClipMode;
  frames: number;
  rule: FrameRule;
  onFps: (fps: number, mode: ClipMode, rule?: FrameRule) => void;
  onFrames: (count: number) => void;
}) {
  const [custom, setCustom] = useState("");
  const note =
    data.resample === "exact"
      ? { text: "clean decimation ✓", color: colors.ok }
      : data.resample === "upsample"
        ? { text: `upsample from ${data.fps} fps ⚠`, color: colors.danger }
        : { text: `resample ${data.fps} → ${fps} fps ≈`, color: colors.warn };
  const decimation = data.decimations.find(
    (item) => Math.abs(item.fps - fps) < 0.01,
  );

  return (
    <div
      style={{
        ...band,
        display: "flex",
        alignItems: "center",
        flexWrap: "wrap",
        gap: 8,
      }}
    >
      <Label>Target fps</Label>
      {(["wan", "ltx"] as ClipMode[]).map((key) => {
        const preset = data.profiles[key];
        const over = data.fps > 0 && preset.fps > data.fps;
        return (
          <Chip
            key={key}
            active={mode === key}
            color={over ? colors.warn : undefined}
            title={
              over
                ? "Above the source rate — frames would be invented"
                : undefined
            }
            onClick={() => onFps(preset.fps, key)}
          >
            {key === "wan" ? "Wan" : "LTX"} · {preset.fps}
          </Chip>
        );
      })}
      {data.decimations.map((item) => (
        <Chip
          key={item.fps}
          active={mode === "custom" && decimation?.fps === item.fps}
          onClick={() => onFps(item.fps, "custom")}
        >
          {item.fps} · 1:{item.divisor}
        </Chip>
      ))}
      <input
        value={custom}
        placeholder="fps"
        onChange={(event) => setCustom(event.target.value)}
        onBlur={() => {
          const value = Number(custom);
          if (value > 0) onFps(value, "custom");
          setCustom("");
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter") event.currentTarget.blur();
        }}
        style={{
          width: 52,
          background: colors.input,
          border: `1px solid ${colors.borderControl}`,
          borderRadius: 5,
          color: colors.text,
          fontFamily: font.mono,
          fontSize: 11,
          padding: "4px 6px",
        }}
      />
      <span
        style={{ fontFamily: font.mono, fontSize: 10, color: note.color }}
      >
        {note.text}
      </span>
      <span style={{ flex: 1 }} />
      <Label>Frames</Label>
      <FrameRuleInput
        rule={rule}
        onCommit={(next) => onFps(fps, "custom", next)}
        title="Valid frame counts are n × step + offset. Typing a rule switches to Custom."
      />
      <Stepper
        value={frames}
        step={rule.mod}
        format={(value) => `${value}`}
        onStep={(delta) => onFrames(frames + delta)}
        onCommit={(raw) => onFrames(validFrames(Number(raw), rule))}
      />
    </div>
  );
}

/** Second-stepper, frame counter and the crop's pixel box. */
function SegmentRow({
  band,
  range,
  fps,
  rule,
  frames,
  duration,
  box,
  source,
  onRange,
  onFrames,
  onPixel,
}: {
  band: React.CSSProperties;
  range: ClipRange;
  fps: number;
  rule: FrameRule;
  frames: number;
  duration: number;
  box: { left: number; top: number; width: number; height: number } | null;
  source: { width: number; height: number };
  onRange: (range: ClipRange) => void;
  onFrames: (count: number) => void;
  onPixel: (field: "x" | "y" | "w" | "h", raw: string) => void;
}) {
  const rate = Math.round(fps);
  const seconds = (frames - 1) / fps;
  const whole = isWholeSecond(frames, fps);
  const numberInput = (
    field: "x" | "y" | "w" | "h",
    value: number,
    width: number,
  ) => (
    <input
      type="number"
      value={value}
      onChange={(event) => onPixel(field, event.target.value)}
      style={{
        width,
        background: colors.input,
        border: `1px solid ${colors.borderControl}`,
        borderRadius: 5,
        color: colors.text,
        fontFamily: font.mono,
        fontSize: 11,
        padding: "4px 6px",
      }}
    />
  );

  return (
    <div style={{ ...band, display: "flex", alignItems: "center", gap: 8 }}>
      <Label>Segment</Label>
      <Stepper
        value={frames}
        step={rate}
        format={() =>
          whole ? `${Math.round(seconds)}s` : `≈${seconds.toFixed(2)}s`
        }
        stepLabel={(delta) => `${delta > 0 ? "+" : "−"}${rate}f`}
        onStep={(delta) => onFrames(frames + delta)}
      />
      <span
        title={`Valid frame counts are ${ruleLabel(rule)}; green when the segment also lands on a whole second`}
        style={{
          fontFamily: font.mono,
          fontSize: 14,
          fontWeight: 700,
          color: whole ? colors.ok : colors.danger,
        }}
      >
        {frames}f
      </span>
      <span
        style={{
          fontFamily: font.mono,
          fontSize: 10,
          color: whole ? colors.ok : colors.danger,
        }}
      >
        {whole
          ? `= ${rate} × ${Math.round(seconds)} + 1`
          : `≠ ${rate}×n+1`}
      </span>
      <span
        style={{
          fontFamily: font.mono,
          fontSize: 9.5,
          color: colors.textFaint,
        }}
      >
        {(range.end - range.start).toFixed(2)}s @ {fps} fps ·{" "}
        {ruleLabel(rule)}
      </span>
      <SmallButton
        label="⟲ to 0:00"
        title="Move the segment back to the start of the video"
        onClick={() => onRange(shiftRange(range, -range.start, duration))}
      />
      <span style={{ flex: 1 }} />
      <Label>Crop px</Label>
      {numberInput("x", box?.left ?? 0, 62)}
      {numberInput("y", box?.top ?? 0, 62)}
      <span style={{ color: colors.textFaint }}>|</span>
      {numberInput("w", box?.width ?? source.width, 66)}
      {numberInput("h", box?.height ?? source.height, 66)}
    </div>
  );
}

/** An `h:mm:ss.ff` field that only commits a parseable value. */
function TimecodeInput({
  label,
  value,
  fps,
  onCommit,
}: {
  label: string;
  value: number;
  fps: number;
  onCommit: (time: number) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const shown = draft ?? timecode(value, fps);
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
      <span
        style={{
          fontSize: 9.5,
          fontWeight: 600,
          color: colors.textMuted,
        }}
      >
        {label}
      </span>
      <input
        value={shown}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={() => {
          if (draft != null) {
            const parsed = parseTimecode(draft, fps);
            if (parsed != null) onCommit(parsed);
          }
          setDraft(null);
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter") event.currentTarget.blur();
        }}
        style={{
          width: 86,
          background: colors.input,
          border: `1px solid ${colors.borderControl}`,
          borderRadius: 5,
          color: colors.text,
          fontFamily: font.mono,
          fontSize: 11,
          padding: "4px 6px",
        }}
      />
    </span>
  );
}

/** `− [ value ] +` control shared by the frame and second steppers. */
function Stepper({
  value,
  step,
  format,
  stepLabel,
  onStep,
  onCommit,
}: {
  value: number;
  step: number;
  format: (value: number) => string;
  stepLabel?: (delta: number) => string;
  onStep: (delta: number) => void;
  onCommit?: (raw: string) => void;
}) {
  const [draft, setDraft] = useState<string | null>(null);
  const button = (delta: number) => (
    <GroupButton
      title={`${delta > 0 ? "Add" : "Remove"} ${Math.abs(delta)} frames`}
      onClick={() => onStep(delta)}
    >
      {stepLabel ? stepLabel(delta) : delta > 0 ? "＋" : "−"}
    </GroupButton>
  );
  return (
    <span style={{ display: "inline-flex", alignItems: "center", gap: 4 }}>
      <ButtonGroup>
        {button(-step)}
        {button(step)}
      </ButtonGroup>
      <input
        value={draft ?? format(value)}
        readOnly={!onCommit}
        onChange={(event) => setDraft(event.target.value)}
        onBlur={() => {
          if (draft != null && onCommit) onCommit(draft);
          setDraft(null);
        }}
        onKeyDown={(event) => {
          if (event.key === "Enter") event.currentTarget.blur();
        }}
        style={{
          width: 62,
          textAlign: "center",
          background: colors.input,
          border: `1px solid ${colors.borderControl}`,
          borderRadius: 5,
          color: colors.text,
          fontFamily: font.mono,
          fontSize: 11,
          padding: "4px 6px",
          cursor: onCommit ? "text" : "default",
        }}
      />
    </span>
  );
}

function Label({ children }: { children: React.ReactNode }) {
  return (
    <span
      style={{
        fontSize: 10,
        fontWeight: 600,
        textTransform: "uppercase",
        color: colors.textMuted,
        whiteSpace: "nowrap",
      }}
    >
      {children}
    </span>
  );
}

function ButtonGroup({ children }: { children: React.ReactNode }) {
  return (
    <span
      style={{
        display: "inline-flex",
        border: `1px solid ${colors.borderControl}`,
        borderRadius: 6,
        overflow: "hidden",
      }}
    >
      {children}
    </span>
  );
}

function GroupButton({
  children,
  active,
  accent,
  title,
  onClick,
}: {
  children: React.ReactNode;
  active?: boolean;
  accent?: boolean;
  title?: string;
  onClick: () => void;
}) {
  const lit = active || accent;
  return (
    <button
      type="button"
      title={title}
      onClick={onClick}
      style={{
        padding: "5px 10px",
        border: "none",
        fontFamily: font.mono,
        fontSize: 10.5,
        cursor: "pointer",
        background: lit ? colors.clipTint : "transparent",
        color: lit ? colors.clip : colors.textMutedAlt,
      }}
    >
      {children}
    </button>
  );
}

function Chip({
  children,
  active,
  color,
  title,
  onClick,
}: {
  children: React.ReactNode;
  active?: boolean;
  color?: string;
  title?: string;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      title={title}
      onClick={onClick}
      style={{
        padding: "4px 9px",
        borderRadius: 10,
        border: `1px solid ${active ? colors.clipBorder : colors.borderControl}`,
        background: active ? colors.clipTint : "transparent",
        color: color ?? (active ? colors.clip : colors.textMutedAlt),
        fontFamily: font.mono,
        fontSize: 10.5,
        cursor: "pointer",
        whiteSpace: "nowrap",
      }}
    >
      {children}
    </button>
  );
}

function SmallButton({
  label,
  onClick,
  active,
  warn,
  disabled,
  title,
}: {
  label: string;
  onClick: () => void;
  active?: boolean;
  warn?: boolean;
  disabled?: boolean;
  title?: string;
}) {
  const tone = warn
    ? { fg: colors.warn, bg: "#2e2513", border: "#4a3a22" }
    : active
      ? { fg: colors.onClip, bg: colors.clip, border: colors.clip }
      : {
          fg: colors.textMutedAlt,
          bg: colors.card,
          border: colors.borderControl,
        };
  return (
    <button
      type="button"
      title={title}
      disabled={disabled}
      onClick={onClick}
      style={{
        padding: "6px 11px",
        borderRadius: 6,
        border: `1px solid ${tone.border}`,
        background: tone.bg,
        color: tone.fg,
        fontSize: 11,
        cursor: disabled ? "not-allowed" : "pointer",
        opacity: disabled ? 0.45 : 1,
        whiteSpace: "nowrap",
      }}
    >
      {label}
    </button>
  );
}

function IconButton({
  label,
  title,
  onClick,
}: {
  label: string;
  title: string;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      title={title}
      onClick={onClick}
      style={{
        width: 26,
        height: 26,
        borderRadius: 6,
        background: colors.card,
        border: `1px solid ${colors.borderControl}`,
        color: colors.textMutedAlt,
        cursor: "pointer",
      }}
    >
      {label}
    </button>
  );
}

/** Blocking message when the editor cannot run at all. */
function Notice({
  title,
  body,
  onClose,
}: {
  title: string;
  body: string;
  onClose: () => void;
}) {
  return (
    <div
      style={{
        width: 460,
        background: colors.card,
        border: `1px solid ${colors.borderHover}`,
        borderRadius: 12,
        padding: 18,
        display: "flex",
        flexDirection: "column",
        gap: 12,
      }}
    >
      <div style={{ fontSize: 14, fontWeight: 700, color: colors.text }}>
        {title}
      </div>
      <div style={{ fontSize: 11.5, color: colors.textMuted }}>{body}</div>
      <SmallButton label="Close" onClick={onClose} />
    </div>
  );
}

/** The replace/beside choice shown when a NEW segment is validated. */
function ConfirmDialog({
  name,
  detail,
  pending,
  onBack,
  onChoose,
}: {
  name: string;
  detail: string;
  pending: boolean;
  onBack: () => void;
  onChoose: (mode: "replace" | "beside") => void;
}) {
  const option = (
    mode: "replace" | "beside",
    title: string,
    body: string,
    accent: boolean,
  ) => (
    <button
      type="button"
      disabled={pending}
      onClick={() => onChoose(mode)}
      style={{
        display: "block",
        textAlign: "left",
        padding: "10px 12px",
        borderRadius: 8,
        cursor: pending ? "wait" : "pointer",
        border: `1px solid ${accent ? colors.clipBorder : colors.borderControl}`,
        background: accent ? colors.clipPanel : colors.input,
      }}
    >
      <div
        style={{
          fontSize: 12.5,
          fontWeight: 600,
          color: accent ? colors.clip : colors.text,
        }}
      >
        {title}
      </div>
      <div style={{ fontSize: 11, color: colors.textMuted, marginTop: 2 }}>
        {body}
      </div>
    </button>
  );

  return (
    <div
      style={{
        position: "fixed",
        inset: 0,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        background: "rgba(8,9,11,0.6)",
      }}
    >
      <div
        style={{
          width: 460,
          background: colors.card,
          border: `1px solid ${colors.borderHover}`,
          borderRadius: 12,
          padding: 18,
          display: "flex",
          flexDirection: "column",
          gap: 14,
          boxShadow: "0 24px 80px rgba(0,0,0,0.6)",
        }}
      >
        <div style={{ fontSize: 14.5, fontWeight: 700, color: colors.text }}>
          Add this video alias to the dataset
        </div>
        <div style={{ fontSize: 11.5, color: colors.textMuted }}>
          Virtual alias of {name} — no file is created. ffmpeg renders it at
          deploy: {detail}
        </div>
        {option(
          "replace",
          "Replace the original",
          "The segment takes the video's place in the dataset.",
          true,
        )}
        {option(
          "beside",
          "Place beside",
          "Keeps the whole video and adds the segment as a second sample.",
          false,
        )}
        <button
          type="button"
          onClick={onBack}
          style={{
            background: "none",
            border: "none",
            color: colors.textMuted,
            fontSize: 11,
            cursor: "pointer",
            alignSelf: "flex-start",
          }}
        >
          ← Back to editing
        </button>
      </div>
    </div>
  );
}
