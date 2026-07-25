/** Compact media card for the Datasets / picker grids. */

import type { MediaGridCard } from "../../api/types";
import { colors, font } from "../../design/tokens";
import { DurationBadge, QualityBadge } from "./index";

export function GridCard({
  card,
  selected,
  focused,
  onClick,
  onRemove,
  onCrop,
  onClip,
  onToggleHidden,
}: {
  card: MediaGridCard;
  selected?: boolean;
  focused?: boolean;
  onClick: () => void;
  /** When set, a ✕ appears on hover to unlink the media (the body click no
   *  longer removes — it inspects). */
  onRemove?: () => void;
  /** When set, a ⌗ opens the crop overlay — on a fresh frame, or on the
   *  card's own rectangle when it already is a crop. */
  onCrop?: () => void;
  /** The video counterpart: a ✂ opens the video-alias editor, on a fresh
   *  segment or on the card's own one when it already is a clip. */
  onClip?: () => void;
  /** When set, a 👁 toggles the media's per-dataset exclusion from deploy. */
  onToggleHidden?: () => void;
}) {
  const alias = onCrop ?? onClip;
  const outline = focused ? colors.info : selected ? colors.accent : colors.border;
  const hidden = !!card.hidden;
  return (
    <div
      onClick={onClick}
      className={onRemove ? "cf-card-removable" : undefined}
      style={{
        position: "relative",
        borderRadius: 8,
        overflow: "hidden",
        border: `1px solid ${hidden ? colors.borderControl : outline}`,
        boxShadow:
          focused || selected ? `0 0 0 1px ${outline}` : undefined,
        cursor: "pointer",
        background: colors.card,
      }}
    >
      <div style={{ aspectRatio: "1 / 1", background: colors.raised }}>
        <img
          src={card.thumb}
          alt={card.name}
          loading="lazy"
          style={{
            width: "100%",
            height: "100%",
            objectFit: "cover",
            // Excluded from deploy: read as inert without hiding the subject.
            filter: hidden ? "grayscale(1)" : undefined,
            opacity: hidden ? 0.4 : 1,
          }}
        />
      </div>
      {onToggleHidden && (
        <button
          type="button"
          title={
            hidden
              ? "Hidden — not copied on deploy. Click to include again."
              : "Hide from deploy (kept in the dataset)"
          }
          onClick={(event) => {
            event.stopPropagation();
            onToggleHidden();
          }}
          style={{
            position: "absolute",
            top: 5,
            left: onRemove ? 31 : 5,
            width: 22,
            height: 22,
            borderRadius: "50%",
            border: "none",
            background: hidden
              ? "rgba(0,0,0,0.68)"
              : "rgba(0,0,0,0.42)",
            color: hidden ? colors.textFaint : "#fff",
            fontSize: 11,
            lineHeight: 1,
            cursor: "pointer",
          }}
        >
          {hidden ? "🚫" : "👁"}
        </button>
      )}
      {hidden && (
        <span
          style={{
            position: "absolute",
            top: 5,
            right: 5,
            fontSize: 8.5,
            fontWeight: 600,
            fontFamily: font.mono,
            color: "#fff",
            background: "rgba(0,0,0,0.62)",
            padding: "1px 5px",
            borderRadius: 4,
          }}
        >
          NOT DEPLOYED
        </span>
      )}
      {onRemove && (
        <button
          type="button"
          className="cf-remove-x"
          title="Remove from dataset (unlinks only, file kept)"
          onClick={(event) => {
            event.stopPropagation();
            onRemove();
          }}
          style={{
            position: "absolute",
            top: 5,
            left: 5,
            width: 22,
            height: 22,
            borderRadius: "50%",
            border: "none",
            background: "rgba(224,108,92,0.92)",
            color: "#fff",
            fontSize: 12,
            lineHeight: 1,
            cursor: "pointer",
          }}
        >
          ✕
        </button>
      )}
      {/* Pushed down when the "NOT DEPLOYED" ribbon takes the corner. */}
      <span
        style={{ position: "absolute", top: hidden ? 24 : 5, right: 5 }}
      >
        <QualityBadge score={card.quality} />
      </span>
      {card.favorite && !onRemove && (
        <span
          style={{ position: "absolute", top: 5, left: 5, color: colors.fav }}
        >
          ♥
        </span>
      )}
      {card.width != null && (
        <span
          style={{
            position: "absolute",
            bottom: 5,
            right: alias ? 29 : 5,
            fontSize: 9.5,
            fontFamily: font.mono,
            color: "#fff",
            background: "rgba(0,0,0,0.5)",
            padding: "1px 4px",
            borderRadius: 4,
          }}
        >
          {card.width}×{card.height}
        </span>
      )}
      {/* One bottom-left column so the alias and duration badges stack
          instead of covering each other on a cropped video segment. */}
      <div
        style={{
          position: "absolute",
          bottom: 5,
          left: 5,
          display: "flex",
          flexDirection: "column",
          alignItems: "flex-start",
          gap: 3,
        }}
      >
        {card.crop && (
          <span
            title="Virtual crop — no file until deploy"
            style={{
              fontSize: 8.5,
              fontWeight: 600,
              fontFamily: font.mono,
              color: colors.onAccent,
              background: "rgba(232,147,90,0.92)",
              padding: "1px 4px",
              borderRadius: 4,
            }}
          >
            ⌗ {card.crop.width}×{card.crop.height}
          </span>
        )}
        {card.clip && (
          <span
            title="Virtual video alias — ffmpeg renders it at deploy"
            style={{
              fontSize: 8.5,
              fontWeight: 600,
              fontFamily: font.mono,
              color: colors.onClip,
              background: "rgba(111,168,220,0.92)",
              padding: "1px 4px",
              borderRadius: 4,
            }}
          >
            ✂ {card.clip.duration.toFixed(1)}s · {card.clip.frames}f
          </span>
        )}
        {/* An alias already states its own length; the source video's would
            read as the segment's. */}
        {card.is_video && !card.clip && (
          <DurationBadge
            seconds={card.duration}
            sourceFps={card.source_fps}
            dense
          />
        )}
      </div>
      {alias && (
        <button
          type="button"
          title={
            onClip
              ? card.clip
                ? "Edit this video alias"
                : "Cut a video alias out of this video"
              : card.crop
                ? "Edit this crop"
                : "Crop this image"
          }
          onClick={(event) => {
            event.stopPropagation();
            alias();
          }}
          style={{
            position: "absolute",
            bottom: 5,
            right: 5,
            width: 20,
            height: 20,
            borderRadius: 5,
            border: "none",
            background: "rgba(15,16,19,0.82)",
            color: onClip ? colors.clip : colors.accent,
            fontSize: 11,
            lineHeight: 1,
            cursor: "pointer",
          }}
        >
          {onClip ? "✂" : "⌗"}
        </button>
      )}
    </div>
  );
}
