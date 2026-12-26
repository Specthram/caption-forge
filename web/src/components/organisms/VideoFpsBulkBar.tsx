/**
 * "Target fps — all videos": the Datasets media tab's bulk profile bar.
 *
 * Setting the target framerate video by video is tedious when every clip in a
 * dataset trains the same model, so this writes one profile — Wan (16 fps),
 * LTX (24 fps) or a free rate — onto every video of the dataset at once. It
 * is the bulk form of the per-video control in the alias editor, and obeys
 * the same rule: existing aliases keep the fps they were cut at until they
 * are re-edited.
 *
 * It sits with the dataset's composition, not with captioning: the framerate
 * is a property of how the set deploys, and the Caption tab is about what the
 * VLM writes. Rendered only when the dataset holds at least one video.
 */

import { useEffect, useState } from "react";
import {
  useDatasetVideoConfig,
  useSetDatasetVideoConfig,
} from "../../api/hooks";
import type { ClipMode } from "../../api/types";
import { colors, font } from "../../design/tokens";
import { ruleLabel } from "../../lib/clipFrames";
import { FrameRuleInput } from "../molecules/FrameRuleInput";

const PRESETS: { mode: ClipMode; label: string; tip: string }[] = [
  { mode: "wan", label: "Wan · 16", tip: "Wan trains at 16 fps" },
  { mode: "ltx", label: "LTX · 24", tip: "LTX-Video trains at 24 fps" },
  { mode: "custom", label: "Custom", tip: "Free target framerate" },
];

export function VideoFpsBulkBar({ datasetId }: { datasetId: number | null }) {
  const config = useDatasetVideoConfig(datasetId);
  const apply = useSetDatasetVideoConfig();
  // The free-rate input is local while typing; it only reaches the API on
  // commit (blur or Enter), so a half-typed "1" never rewrites every video.
  const [customFps, setCustomFps] = useState("24");

  const data = config.data;
  const customOn = data?.mode === "custom";

  useEffect(() => {
    if (data?.mode === "custom" && data.fps) setCustomFps(String(data.fps));
  }, [data?.mode, data?.fps]);

  if (datasetId == null || !data || data.videos === 0) return null;

  // The rule the videos already agree on, or null when they diverge.
  const shared =
    data.mod != null && data.base != null
      ? { mod: data.mod, base: data.base }
      : null;

  const pick = (mode: ClipMode) => {
    if (apply.isPending) return;
    apply.mutate({
      dataset_id: datasetId,
      mode,
      // A preset carries its own rate and rule; only custom needs a rate,
      // and starts from the rule in force rather than from "any count".
      ...(mode === "custom"
        ? { fps: Number(customFps) || 24, ...shared }
        : {}),
    });
  };

  const commitCustom = () => {
    const fps = Number(customFps);
    if (!fps || fps === data.fps) return;
    apply.mutate({ dataset_id: datasetId, mode: "custom", fps });
  };

  const note =
    data.fps != null
      ? `${data.videos} video${data.videos === 1 ? "" : "s"} → ${data.fps} fps · ${
          shared ? ruleLabel(shared) : "mixed rules"
        }`
      : `${data.videos} videos · mixed targets`;

  return (
    <div
      style={{
        flex: "none",
        display: "flex",
        alignItems: "center",
        gap: 9,
        flexWrap: "wrap",
        padding: "7px 12px",
        borderBottom: `1px solid ${colors.clipBorder}`,
        background: colors.clipPanel,
      }}
    >
      <span style={{ color: colors.clip, fontSize: 11 }}>▶</span>
      <span
        style={{
          fontSize: 10,
          letterSpacing: "0.08em",
          textTransform: "uppercase",
          color: colors.textMuted,
          fontWeight: 600,
        }}
      >
        Target fps — all videos
      </span>
      <div style={{ display: "flex", gap: 4 }}>
        {PRESETS.map((preset) => {
          const on = data.mode === preset.mode;
          return (
            <span
              key={preset.mode}
              onClick={() => pick(preset.mode)}
              title={preset.tip}
              style={{
                padding: "3px 10px",
                border: `1px solid ${on ? colors.clipBorder : colors.borderControl}`,
                borderRadius: 10,
                fontSize: 9.5,
                fontFamily: font.mono,
                color: on ? colors.clip : colors.textMutedAlt,
                background: on ? colors.clipTint : "transparent",
                cursor: apply.isPending ? "wait" : "pointer",
              }}
            >
              {preset.mode === "custom" && customOn && data.fps
                ? `Custom · ${data.fps}`
                : preset.label}
            </span>
          );
        })}
      </div>
      {customOn && (
        <label
          style={{
            display: "flex",
            alignItems: "center",
            gap: 5,
            fontSize: 9.5,
            color: colors.textMuted,
            fontFamily: font.mono,
          }}
        >
          fps
          <input
            type="number"
            min={1}
            max={120}
            value={customFps}
            onChange={(event) => setCustomFps(event.target.value)}
            onBlur={commitCustom}
            onKeyDown={(event) => {
              if (event.key === "Enter") commitCustom();
            }}
            style={{
              width: 46,
              background: colors.input,
              border: `1px solid ${colors.borderControl}`,
              borderRadius: 5,
              color: colors.text,
              padding: "2px 5px",
              fontSize: 10,
              fontFamily: font.mono,
            }}
          />
        </label>
      )}
      {customOn && (
        <label
          style={{
            display: "flex",
            alignItems: "center",
            gap: 5,
            fontSize: 9.5,
            color: colors.textMuted,
            fontFamily: font.mono,
          }}
        >
          frames
          <FrameRuleInput
            rule={shared}
            onCommit={(next) =>
              apply.mutate({
                dataset_id: datasetId,
                mode: "custom",
                fps: data.fps ?? (Number(customFps) || 24),
                ...next,
              })
            }
          />
        </label>
      )}
      <span
        style={{
          fontSize: 9.5,
          fontFamily: font.mono,
          color: colors.textFaint,
        }}
      >
        {note}
      </span>
    </div>
  );
}
