/** Caption-grid media card: thumb, selection, badges, caption preview. */

import type { CaptionCard } from "../../api/types";
import { colors, deployColor, font } from "../../design/tokens";
import { captionSnippet } from "../../lib/captionSnippet";
import { Dot } from "../atoms";
import { DurationBadge, QualityBadge, ReviewBadge } from "./index";

export function MediaCard({
  card,
  selected,
  focused,
  locked,
  search,
  searchIgnoreCase,
  onSelect,
  onFocus,
}: {
  card: CaptionCard;
  selected: boolean;
  focused: boolean;
  locked?: boolean;
  /** Active Search & replace term — when set, the caption shows a highlighted
   *  excerpt centred on the match instead of the plain preview. */
  search?: string;
  searchIgnoreCase?: boolean;
  onSelect: () => void;
  onFocus: () => void;
}) {
  const snippet = search
    ? captionSnippet(card.caption, search, searchIgnoreCase ?? true)
    : null;
  const ring = selected
    ? colors.accent
    : focused
      ? colors.borderHover
      : colors.border;
  return (
    <div
      onClick={onFocus}
      style={{
        display: "flex",
        flexDirection: "column",
        borderRadius: 8,
        border: `1px solid ${ring}`,
        boxShadow: selected ? `0 0 0 1px ${colors.accent}` : undefined,
        background: colors.card,
        overflow: "hidden",
        cursor: "pointer",
      }}
    >
      <div
        style={{
          position: "relative",
          aspectRatio: "4 / 3",
          background: colors.raised,
        }}
      >
        <img
          src={card.thumb}
          alt={card.name}
          loading="lazy"
          style={{ width: "100%", height: "100%", objectFit: "cover" }}
        />
        <input
          type="checkbox"
          checked={selected}
          onChange={onSelect}
          onClick={(event) => event.stopPropagation()}
          style={{ position: "absolute", top: 6, left: 6, width: 17, height: 17 }}
        />
        <span style={{ position: "absolute", top: 6, right: 6 }}>
          <QualityBadge score={card.quality} />
        </span>
        {card.is_video && (
          // Stacked bottom-left, so an alias badge and a duration badge never
          // land on top of each other.
          <div
            style={{
              position: "absolute",
              bottom: 6,
              left: 6,
              display: "flex",
              flexDirection: "column",
              alignItems: "flex-start",
              gap: 3,
            }}
          >
            {card.clip && (
              <span
                title="Virtual video alias — ffmpeg renders it at deploy"
                style={{
                  fontSize: 8.5,
                  fontWeight: 600,
                  fontFamily: font.mono,
                  color: colors.onClip,
                  background: "rgba(111,168,220,0.92)",
                  padding: "1px 5px",
                  borderRadius: 4,
                }}
              >
                ✂ {card.clip.duration.toFixed(1)}s · {card.clip.frames}f
              </span>
            )}
            {/* An alias states its own length; the source video's would read
                as the segment's. A video with no probed duration keeps the
                bare ▶ marker, so it still reads as a video. */}
            {!card.clip &&
              (card.duration ? (
                <DurationBadge
                  seconds={card.duration}
                  sourceFps={card.source_fps}
                />
              ) : (
                <span
                  title="Video — run Index to read its duration"
                  style={{
                    fontSize: 10,
                    fontFamily: font.mono,
                    color: "#fff",
                    background: "rgba(0,0,0,0.5)",
                    padding: "1px 5px",
                    borderRadius: 4,
                  }}
                >
                  ▶
                </span>
              ))}
          </div>
        )}
        {locked && (
          <span
            title="Locked — excluded from generation"
            style={{
              position: "absolute",
              bottom: 6,
              right: 6,
              fontSize: 11,
              color: colors.warn,
            }}
          >
            🔒
          </span>
        )}
      </div>
      <div style={{ padding: "6px 8px" }}>
        {snippet ? (
          <div
            style={{
              fontSize: 11,
              lineHeight: 1.35,
              color: colors.textSecondary,
              display: "-webkit-box",
              WebkitLineClamp: 5,
              WebkitBoxOrient: "vertical",
              overflow: "hidden",
              minHeight: 30,
              wordBreak: "break-word",
            }}
          >
            {snippet.leadEllipsis && "… "}
            {snippet.segments.map((seg, index) =>
              seg.hit ? (
                <mark
                  key={index}
                  style={{
                    background: colors.warn,
                    color: colors.onAccent,
                    borderRadius: 2,
                    padding: "0 1px",
                  }}
                >
                  {seg.text}
                </mark>
              ) : (
                <span key={index}>{seg.text}</span>
              ),
            )}
            {snippet.trailEllipsis && " …"}
          </div>
        ) : (
          <div
            style={{
              fontSize: 11,
              lineHeight: 1.35,
              color: card.caption ? colors.textSecondary : colors.textFaint,
              fontStyle: card.caption ? "normal" : "italic",
              display: "-webkit-box",
              WebkitLineClamp: 2,
              WebkitBoxOrient: "vertical",
              overflow: "hidden",
              minHeight: 30,
            }}
          >
            {card.caption || "No caption yet"}
          </div>
        )}
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: 8,
            marginTop: 6,
            fontSize: 10,
            fontFamily: font.mono,
            color: colors.textFaint,
          }}
        >
          <ReviewBadge label={card.review} issues={card.review_issues} />
          <span>.{card.ext}</span>
          <span>r{card.revisions}</span>
          <span style={{ flex: 1 }} />
          <Dot color={deployColor(null)} size={7} />
        </div>
      </div>
    </div>
  );
}
