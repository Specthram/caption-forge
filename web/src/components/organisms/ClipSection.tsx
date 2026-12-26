/**
 * "Video alias" section of the Caption and Datasets detail panels.
 *
 * The moving-image counterpart of `CropSection`: a clip is a virtual alias of
 * a video — an in/out range plus a rectangle — and no file exists until the
 * dataset is deployed, when ffmpeg renders the segment.
 *
 * Focusing a clip swaps the header for its segment and offers Detach (the
 * entry reverts to the whole video) alongside Edit. Focusing a plain video
 * offers a new segment, plus the video's existing ones for reuse. Either way
 * the section carries the video's *target fps* profile, since that is what
 * every segment of it will be cut against.
 */

import {
  useClips,
  useClipSource,
  useDeleteClip,
  usePlaceClip,
  useSetVideoConfig,
} from "../../api/hooks";
import type { ClipInfo, ClipMode, VideoClip } from "../../api/types";
import { colors, font } from "../../design/tokens";
import { ruleLabel, shortTime, timecode } from "../../lib/clipFrames";
import { useUiStore } from "../../store/uiStore";
import { Label } from "../atoms";
import { FrameRuleInput } from "../molecules/FrameRuleInput";

const MODES: { key: ClipMode; label: string }[] = [
  { key: "wan", label: "Wan" },
  { key: "ltx", label: "LTX" },
  { key: "custom", label: "Custom" },
];

export function ClipSection({
  mediaKey,
  clip,
  isVideo,
  datasetId,
  datasetName,
  onFocusChange,
}: {
  /** The focused dataset entry: a plain video, or one of its aliases. */
  mediaKey: string;
  clip: ClipInfo | null;
  isVideo: boolean;
  datasetId: number;
  datasetName?: string;
  /** Called with the entry that should take the focus after a change. */
  onFocusChange?: (key: string | null) => void;
}) {
  const openVideoAlias = useUiStore((state) => state.openVideoAlias);
  const mediaId = Number(mediaKey);
  const sourceId = clip ? clip.parent_media_id : mediaId;

  const clips = useClips(mediaId, datasetId);
  const source = useClipSource(isVideo ? sourceId : null);
  const placeClip = usePlaceClip();
  const deleteClip = useDeleteClip();
  const setConfig = useSetVideoConfig();

  // An image has no segment to trim: that is what CropSection is for.
  if (!isVideo) return null;

  const rows = clips.data?.clips ?? [];
  const config = source.data?.config;
  const ffmpeg = source.data?.ffmpeg !== false;

  const edit = (id: number, info: ClipInfo) =>
    openVideoAlias(sourceId, { id, clip: info });

  return (
    <div
      style={{
        marginTop: 14,
        paddingTop: 10,
        borderTop: `1px solid ${colors.border}`,
      }}
    >
      <div style={{ display: "flex", alignItems: "baseline", gap: 8 }}>
        <Label>Video alias</Label>
        <span style={{ flex: 1 }} />
        <span
          style={{
            fontFamily: font.mono,
            fontSize: 9.5,
            color: colors.textFaint,
          }}
        >
          virtual · {datasetName ?? `dataset #${datasetId}`}
        </span>
      </div>

      {!ffmpeg && (
        <div
          style={{
            marginTop: 8,
            fontSize: 10.5,
            color: colors.warn,
          }}
        >
          ffmpeg was not found — a segment could be framed but never deployed.
          Set its folder in Settings.
        </div>
      )}

      {clip ? (
        <div
          style={{
            marginTop: 8,
            padding: 10,
            borderRadius: 8,
            border: `1px solid ${colors.clipBorder}`,
            background: colors.clipPanel,
          }}
        >
          <div
            style={{ fontFamily: font.mono, fontSize: 11, color: colors.clip }}
          >
            ✂ {timecode(clip.range.start, clip.fps)} →{" "}
            {timecode(clip.range.end, clip.fps)}
          </div>
          <div
            style={{
              fontFamily: font.mono,
              fontSize: 10,
              color: colors.textMutedAlt,
              marginTop: 3,
            }}
          >
            {clip.duration.toFixed(2)}s · {clip.frames}f @ {clip.fps} fps ·{" "}
            {clip.width}×{clip.height}
            {clip.mute ? " · ⊘ muted" : " · ♪ audio"}
          </div>
          <div style={{ fontSize: 9.5, color: colors.textFaint, marginTop: 3 }}>
            No file exists — ffmpeg trims and crops it at deploy time.
          </div>
          <div style={{ display: "flex", gap: 6, marginTop: 8 }}>
            <SmallButton
              accent
              onClick={() => edit(mediaId, clip)}
              label="Edit alias"
            />
            <SmallButton
              onClick={() =>
                deleteClip.mutate(mediaId, {
                  onSuccess: () =>
                    onFocusChange?.(String(clip.parent_media_id)),
                })
              }
              label="Detach"
              title="Delete the alias; the whole video takes its place back"
            />
          </div>
        </div>
      ) : (
        <SmallButton
          accent
          block
          style={{ marginTop: 8 }}
          onClick={() => openVideoAlias(mediaId)}
          label="✂ New video alias"
        />
      )}

      {rows.length > 0 && (
        <div style={{ marginTop: 10, display: "grid", gap: 5 }}>
          {rows.map((row) => (
            <ClipRow
              key={row.id}
              row={row}
              focused={row.id === mediaId}
              onEdit={() => edit(row.id, row)}
              onPlace={() =>
                placeClip.mutate({
                  id: row.id,
                  dataset_id: datasetId,
                  mode: "beside",
                })
              }
              onDelete={() =>
                deleteClip.mutate(row.id, {
                  onSuccess: () => {
                    if (row.id === mediaId) onFocusChange?.(String(sourceId));
                  },
                })
              }
            />
          ))}
        </div>
      )}

      {config && (
        <div style={{ marginTop: 12 }}>
          <Label>Target fps — this video</Label>
          <div
            style={{ display: "flex", gap: 5, marginTop: 6, flexWrap: "wrap" }}
          >
            {MODES.map((option) => {
              const active = config.mode === option.key;
              const preset = source.data?.profiles[option.key];
              return (
                <button
                  key={option.key}
                  type="button"
                  onClick={() =>
                    setConfig.mutate({
                      media_id: sourceId,
                      mode: option.key,
                      // Custom starts from the rule in force, not from
                      // "any count", so a preset is not dropped by a click.
                      ...(option.key === "custom"
                        ? { mod: config.mod, base: config.base }
                        : {}),
                    })
                  }
                  style={{
                    padding: "3px 8px",
                    borderRadius: 10,
                    fontFamily: font.mono,
                    fontSize: 10,
                    cursor: "pointer",
                    border: `1px solid ${
                      active ? colors.clipBorder : colors.borderControl
                    }`,
                    background: active ? colors.clipTint : "transparent",
                    color: active ? colors.clip : colors.textMutedAlt,
                  }}
                >
                  {option.label} ·{" "}
                  {active ? config.fps : (preset?.fps ?? "—")}
                </button>
              );
            })}
          </div>
          <div
            style={{
              fontFamily: font.mono,
              fontSize: 9.5,
              color: colors.textFaint,
              marginTop: 5,
            }}
          >
            src {source.data?.fps || "?"} fps → target {config.fps} fps ·{" "}
            {ruleLabel(config)} ·{" "}
            <span
              style={{
                color:
                  source.data?.resample === "exact"
                    ? colors.ok
                    : source.data?.resample === "upsample"
                      ? colors.danger
                      : colors.warn,
              }}
            >
              {source.data?.resample === "exact"
                ? "clean ✓"
                : source.data?.resample === "upsample"
                  ? "upsample ⚠"
                  : "resample ≈"}
            </span>
          </div>
          {config.mode === "custom" && (
            <div
              style={{
                display: "flex",
                alignItems: "center",
                gap: 6,
                marginTop: 6,
              }}
            >
              <span
                style={{
                  fontFamily: font.mono,
                  fontSize: 9.5,
                  color: colors.textFaint,
                }}
              >
                frames
              </span>
              <FrameRuleInput
                rule={{ mod: config.mod, base: config.base }}
                onCommit={(next) =>
                  setConfig.mutate({ media_id: sourceId, ...next })
                }
              />
            </div>
          )}
        </div>
      )}

      <div style={{ fontSize: 9.5, color: colors.textFaint, marginTop: 8 }}>
        Each alias is a captionable sample; the VLM reads frames from its
        segment.
      </div>
    </div>
  );
}

/** One reusable segment of the video: swatch, range, spec and its actions. */
function ClipRow({
  row,
  focused,
  onEdit,
  onPlace,
  onDelete,
}: {
  row: VideoClip;
  focused: boolean;
  onEdit: () => void;
  onPlace: () => void;
  onDelete: () => void;
}) {
  return (
    <div
      onClick={onEdit}
      style={{
        display: "flex",
        alignItems: "center",
        gap: 8,
        padding: "4px 6px",
        borderRadius: 6,
        cursor: "pointer",
        border: `1px solid ${focused ? colors.clipBorder : "transparent"}`,
        background: focused ? colors.clipTint : "transparent",
      }}
    >
      <img
        src={row.thumb}
        alt=""
        loading="lazy"
        style={{
          width: 36,
          height: 27,
          objectFit: "cover",
          borderRadius: 3,
          background: colors.raised,
        }}
      />
      <div style={{ flex: 1, minWidth: 0 }}>
        <div
          style={{ fontFamily: font.mono, fontSize: 10.5, color: colors.text }}
        >
          {shortTime(row.range.start)} → {shortTime(row.range.end)} ·{" "}
          {row.frames}f
        </div>
        <div
          style={{
            fontFamily: font.mono,
            fontSize: 9,
            color: colors.textFaint,
          }}
        >
          {row.duration.toFixed(1)}s @ {row.fps} fps
          {row.mute ? " · muted" : ""} ·{" "}
          {row.in_dataset ? "in this dataset" : "not placed"}
        </div>
      </div>
      {!row.in_dataset && (
        <IconAction
          title="Add this alias to the dataset, beside the video"
          color={colors.clip}
          onClick={onPlace}
        >
          ⊕
        </IconAction>
      )}
      <IconAction title="Delete this alias" color={colors.danger} onClick={onDelete}>
        ✕
      </IconAction>
    </div>
  );
}

function SmallButton({
  label,
  onClick,
  accent,
  block,
  title,
  style,
}: {
  label: string;
  onClick: () => void;
  accent?: boolean;
  block?: boolean;
  title?: string;
  style?: React.CSSProperties;
}) {
  return (
    <button
      type="button"
      title={title}
      onClick={onClick}
      style={{
        padding: "6px 10px",
        borderRadius: 6,
        fontSize: 11.5,
        fontWeight: 600,
        cursor: "pointer",
        width: block ? "100%" : undefined,
        border: `1px solid ${accent ? colors.clipBorder : colors.borderControl}`,
        background: accent ? colors.clipPanel : colors.card,
        color: accent ? colors.clip : colors.textMutedAlt,
        ...style,
      }}
    >
      {label}
    </button>
  );
}

function IconAction({
  children,
  title,
  color,
  onClick,
}: {
  children: React.ReactNode;
  title: string;
  color: string;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      title={title}
      onClick={(event) => {
        event.stopPropagation();
        onClick();
      }}
      style={{
        width: 20,
        height: 20,
        border: "none",
        borderRadius: 5,
        background: "transparent",
        color,
        fontSize: 11,
        lineHeight: 1,
        cursor: "pointer",
      }}
    >
      {children}
    </button>
  );
}
