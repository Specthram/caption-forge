/**
 * Full-screen zoom lightbox. Wheel zooms toward the cursor (factor 1.18,
 * clamp 0.4×–14×) with the transform ``translate(tx,ty) scale(s)`` about the
 * viewport centre; drag pans, and a drag over 3px suppresses click-to-close.
 *
 * A *video alias* streams its whole source file — a segment is virtual until
 * the dataset is deployed — so the player is bounded to the alias instead:
 * it starts on the in point, loops back there at the out point, and the frame
 * is masked to the alias's rectangle. What plays is what the captioner reads
 * and what the trainer will be given.
 */

import { useEffect, useRef } from "react";
import { colors, font } from "../../design/tokens";
import { useUiStore } from "../../store/uiStore";
import type { ZoomClip } from "../../store/uiStore";

/**
 * The zoomed video, bounded to its alias when there is one.
 *
 * The in/out points are enforced on the element itself (seek on load, seek
 * back at the out point) rather than through a `#t=` media fragment: a
 * fragment is applied once, so a single scrub past the out point would leave
 * the player in the rest of the source for good.
 *
 * The rectangle is a CSS mask: the video is blown up by `100 / w` and pushed
 * so the rectangle fills a window of the alias's own aspect ratio — the same
 * pixels ffmpeg will cut at deploy, without decoding anything.
 */
function ClipPlayer({
  src,
  clip,
  transform,
}: {
  src: string;
  clip: ZoomClip | null;
  transform: string;
}) {
  const video = useRef<HTMLVideoElement>(null);
  const start = clip?.range.start ?? 0;
  const end = clip?.range.end ?? 0;

  useEffect(() => {
    const element = video.current;
    if (!element || !clip) return;
    const toStart = () => {
      element.currentTime = start;
    };
    // Playback runs past the out point between two timeupdate frames, so the
    // bound is enforced on the way out, not waited for exactly.
    const bound = () => {
      if (element.currentTime >= end || element.currentTime < start - 0.05) {
        toStart();
      }
    };
    toStart();
    element.addEventListener("loadedmetadata", toStart);
    element.addEventListener("timeupdate", bound);
    return () => {
      element.removeEventListener("loadedmetadata", toStart);
      element.removeEventListener("timeupdate", bound);
    };
  }, [clip, start, end]);

  const player = (
    <video
      ref={video}
      src={src}
      loop={!clip}
      autoPlay
      muted
      controls
      playsInline
      draggable={false}
      // Stop the backdrop mousedown from starting a pan when the user
      // reaches for the scrubber / play controls.
      onMouseDown={(event) => event.stopPropagation()}
      style={
        clip?.rect
          ? {
              position: "absolute",
              width: `${(100 / clip.rect.w) * 100}%`,
              height: `${(100 / clip.rect.h) * 100}%`,
              left: `${(-clip.rect.x / clip.rect.w) * 100}%`,
              top: `${(-clip.rect.y / clip.rect.h) * 100}%`,
              userSelect: "none",
            }
          : {
              maxWidth: "72vmin",
              maxHeight: "72vmin",
              transform,
              transformOrigin: "center",
              userSelect: "none",
            }
      }
    />
  );

  if (!clip?.rect) return player;
  // The alias's own pixel size when it is known (the rectangle's percentages
  // alone would only give the right shape on a square source). The window is
  // sized on its longest side, like the plain player's max-width/height pair
  // — an aspect-ratio plus one clamp would square off a tall clip.
  const ratio =
    clip.width && clip.height
      ? clip.width / clip.height
      : clip.rect.w / clip.rect.h;
  return (
    <div
      style={{
        position: "relative",
        overflow: "hidden",
        width: ratio >= 1 ? "72vmin" : `calc(72vmin * ${ratio})`,
        height: ratio >= 1 ? `calc(72vmin / ${ratio})` : "72vmin",
        transform,
        transformOrigin: "center",
      }}
    >
      {player}
    </div>
  );
}

export function ZoomLightbox() {
  const zoom = useUiStore((state) => state.zoom);
  const setZoom = useUiStore((state) => state.setZoom);
  const close = useUiStore((state) => state.closeZoom);
  const drag = useRef<{ x: number; y: number; moved: number } | null>(null);

  if (!zoom.open || !zoom.src) return null;

  const onWheel = (event: React.WheelEvent) => {
    event.preventDefault();
    const factor = event.deltaY < 0 ? 1.18 : 1 / 1.18;
    const next = Math.min(14, Math.max(0.4, zoom.scale * factor));
    const rect = event.currentTarget.getBoundingClientRect();
    const cx = event.clientX - rect.left - rect.width / 2;
    const cy = event.clientY - rect.top - rect.height / 2;
    const ratio = next / zoom.scale;
    setZoom({
      scale: next,
      tx: cx - ratio * (cx - zoom.tx),
      ty: cy - ratio * (cy - zoom.ty),
    });
  };

  const onDown = (event: React.MouseEvent) => {
    drag.current = { x: event.clientX, y: event.clientY, moved: 0 };
  };
  const onMove = (event: React.MouseEvent) => {
    if (!drag.current) return;
    const dx = event.clientX - drag.current.x;
    const dy = event.clientY - drag.current.y;
    drag.current.moved += Math.abs(dx) + Math.abs(dy);
    drag.current.x = event.clientX;
    drag.current.y = event.clientY;
    setZoom({ tx: zoom.tx + dx, ty: zoom.ty + dy });
  };
  const onUp = (event: React.MouseEvent) => {
    const moved = drag.current?.moved ?? 0;
    drag.current = null;
    if (moved <= 3 && event.target === event.currentTarget) close();
  };

  return (
    <div
      onWheel={onWheel}
      onMouseDown={onDown}
      onMouseMove={onMove}
      onMouseUp={onUp}
      style={{
        position: "fixed",
        inset: 0,
        background: "rgba(8,9,11,0.9)",
        // Above the composer (66) and its own overlays: the media sheet now
        // opens inside the picker, and its zoom must not land behind it.
        zIndex: 100,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        overflow: "hidden",
        cursor: "grab",
      }}
    >
      {zoom.isVideo ? (
        <ClipPlayer
          src={zoom.src}
          clip={zoom.clip}
          transform={`translate(${zoom.tx}px, ${zoom.ty}px) scale(${zoom.scale})`}
        />
      ) : (
        <img
          src={zoom.src}
          alt={zoom.name}
          draggable={false}
          style={{
            maxWidth: "72vmin",
            maxHeight: "72vmin",
            transform: `translate(${zoom.tx}px, ${zoom.ty}px) scale(${zoom.scale})`,
            transformOrigin: "center",
            userSelect: "none",
          }}
        />
      )}
      <div
        style={{
          position: "fixed",
          top: 16,
          left: "50%",
          transform: "translateX(-50%)",
          display: "flex",
          gap: 12,
          alignItems: "center",
          fontFamily: font.mono,
          fontSize: 11,
          color: colors.textSecondary,
          background: "rgba(0,0,0,0.5)",
          padding: "6px 12px",
          borderRadius: 20,
        }}
      >
        <span>{zoom.name}</span>
        <span>{Math.round(zoom.scale * 100)}%</span>
        <span style={{ color: colors.textFaint }}>scroll to zoom · Esc</span>
      </div>
    </div>
  );
}
