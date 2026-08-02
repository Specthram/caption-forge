/** Caption tab right panel: focused-media preview, editor, tags, deploy. */

import { useEffect, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  useAddTag,
  useAutosaveEnabled,
  useGenerate,
  useGroundingEnabled,
  useIntegrityReview,
  useMediaDetail,
  useProfiles,
  useRemoveTag,
  useRunReview,
  useSaveCaption,
  useSelectRevision,
  useSetRepeats,
} from "../../api/hooks";
import { colors, deployColor, font } from "../../design/tokens";
import { zoomClip } from "../../lib/clipFrames";
import { highlightAll } from "../../lib/captionSnippet";
import { useUiStore } from "../../store/uiStore";
import { useCaptionStore } from "../../store/captionStore";
import { useJobsStore } from "../../store/jobsStore";
import { Button, Dot, IconButton, Label } from "../atoms";
import { QualityBadge, RepeatsStepper, TagChip } from "../molecules";
import { TagPicker } from "../molecules/TagPicker";
import { CaptionGroundingCard } from "./GroundingCard";
import { CaptionScoreCard } from "./CaptionScoreCard";
import { ClipSection } from "./ClipSection";
import { CropSection } from "./CropSection";

export function CaptionDetailPanel() {
  const datasetId = useUiStore((state) => state.datasetId);
  const captionType = useUiStore((state) => state.captionType);
  const qualityMetric = useUiStore((state) => state.qualityMetric);
  const focusKey = useUiStore((state) => state.focusKey);
  const search = useUiStore((state) => state.captionSearch);
  const searchIgnoreCase = useUiStore(
    (state) => state.captionSearchIgnoreCase,
  );
  const setFocus = useUiStore((state) => state.setFocus);
  const openZoom = useUiStore((state) => state.openZoom);
  const close = () => setFocus(null);

  const detail = useMediaDetail(
    focusKey,
    datasetId,
    captionType,
    qualityMetric,
  );
  const saveCaption = useSaveCaption();
  const selectRevision = useSelectRevision();
  const setRepeats = useSetRepeats();
  const addTag = useAddTag();
  const removeTag = useRemoveTag();
  const integrity = useIntegrityReview();
  const runReview = useRunReview();
  const profiles = useProfiles();
  const setCaptionTab = useUiStore((state) => state.setCaptionTab);
  const setPendingReviewJob = useUiStore((state) => state.setPendingReviewJob);
  const openCaptionEditor = useUiStore((state) => state.openCaptionEditor);
  const groundingEnabled = useGroundingEnabled();
  const autosaveEnabled = useAutosaveEnabled();
  const locked = useCaptionStore((state) => state.locked);
  const toggleLock = useCaptionStore((state) => state.toggleLock);

  const [draft, setDraft] = useState("");
  const editorRef = useRef<HTMLTextAreaElement>(null);
  const loadedRef = useRef<string | null>(null);

  const data = detail.data;
  // Load the server caption into the draft when a *different* caption comes
  // into view (another media, type or pinned revision), or whenever the
  // editor is not focused. While the user is actively typing, the autosave
  // refetch must not reassign the textarea value — doing so snapped the
  // caret to the end on every save. Their own text is what autosave persisted
  // anyway, so skipping the reset loses nothing.
  useEffect(() => {
    if (!data) return;
    const id = `${data.key}|${captionType}|${data.revision_value}`;
    const switched = loadedRef.current !== id;
    loadedRef.current = id;
    const editing = document.activeElement === editorRef.current;
    if (switched || !editing) setDraft(data.caption);
  }, [data, captionType]);

  // A focus restored from the last session can name a media that has since
  // been deleted: drop it rather than sit on "Loading…" forever.
  const stale = detail.isError;
  useEffect(() => {
    if (stale) setFocus(null);
  }, [stale, setFocus]);

  // Autosave: after a pause in typing, persist a dirty draft so the Save
  // button becomes optional (toggle in Settings → Captioning). Tags have no
  // free-text editor, so they never autosave.
  useEffect(() => {
    if (!autosaveEnabled || !data || datasetId == null) return;
    if (captionType === "tags") return;
    if (draft === data.caption || saveCaption.isPending) return;
    const timer = setTimeout(() => {
      saveCaption.mutate({
        key: data.key,
        dataset_id: datasetId,
        caption_type: captionType,
        content: draft,
        scope: "type",
        // Autosave overwrites the current revision in place — no new version
        // per pause in typing. The Save button still snapshots a version.
        amend: true,
      });
    }, 800);
    return () => clearTimeout(timer);
  }, [autosaveEnabled, data, datasetId, captionType, draft, saveCaption]);

  // Nothing selected → no panel, so the grid reclaims the width.
  if (focusKey == null || datasetId == null) return null;
  if (!data) {
    return (
      <Aside onClose={close}>
        <div style={{ padding: 16, color: colors.textMuted }}>Loading…</div>
      </Aside>
    );
  }

  const dirty = draft !== data.caption;
  const isTags = captionType === "tags";
  // While a live search is on, highlight its matches in the editor so the
  // term is easy to spot; the runs recompute from the draft, so editing the
  // match away drops the highlight on its own.
  const highlightSegments =
    !isTags && search ? highlightAll(draft, search, searchIgnoreCase) : null;

  const target = {
    key: data.key,
    dataset_id: datasetId,
    caption_type: captionType,
  };

  return (
    <Aside onClose={close}>
      <div style={{ padding: 14, overflowY: "auto" }}>
        <div style={{ position: "relative" }}>
          <img
            src={data.thumb}
            alt={data.name}
            onClick={() =>
              // A video alias streams its source: hand the segment over so
              // the player shows the alias, not the whole take.
              openZoom(
                data.file,
                data.name,
                data.is_video,
                zoomClip(data.clip),
              )
            }
            style={{
              width: "100%",
              borderRadius: 8,
              cursor: "zoom-in",
              display: "block",
            }}
          />
          <span style={{ position: "absolute", top: 8, right: 8 }}>
            <QualityBadge score={data.quality} />
          </span>
        </div>

        <div style={{ marginTop: 10, fontSize: 12, fontWeight: 600 }}>
          {data.name}
        </div>
        <div
          style={{
            fontFamily: font.mono,
            fontSize: 10.5,
            color: colors.textFaint,
            marginTop: 4,
          }}
        >
          {data.meta.width}×{data.meta.height} ·{" "}
          {(data.meta.size_bytes / 1024 / 1024).toFixed(2)} MB · in{" "}
          {data.meta.datasets} datasets
        </div>

        <div style={{ display: "flex", gap: 8, marginTop: 12 }}>
          <Button
            variant="ghost"
            block
            disabled={integrity.isPending || runReview.isPending || datasetId == null}
            title="Run the integrity heuristics and a rule-based review on this media"
            onClick={() => {
              if (datasetId == null) return;
              integrity.mutate(target);
              runReview.mutate(
                {
                  dataset_id: datasetId,
                  caption_type: captionType,
                  media_ids: [Number(data.key)],
                  judge_profile_id: profiles.data?.judge_id ?? null,
                  scope: "single",
                },
                { onSuccess: (res) => setPendingReviewJob(res.job_id) },
              );
              setCaptionTab("review");
            }}
          >
            Review
          </Button>
          <Button
            block
            style={
              locked.has(data.key)
                ? { color: colors.warn, borderColor: colors.warn }
                : undefined
            }
            onClick={() => toggleLock(data.key)}
          >
            {locked.has(data.key) ? "🔒 Locked" : "🔓 Lock"}
          </Button>
        </div>

        {data.review === "warn" && data.review_issues.length > 0 && (
          <Box color={colors.warn} tint="rgba(224,179,86,0.08)">
            <b>Integrity issues</b>
            <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 6 }}>
              {data.review_issues.map((code) => (
                <span
                  key={code}
                  style={{
                    fontFamily: font.mono,
                    fontSize: 10,
                    padding: "1px 6px",
                    borderRadius: 4,
                    background: "rgba(224,179,86,0.15)",
                    color: colors.warn,
                  }}
                >
                  {code}
                </span>
              ))}
            </div>
          </Box>
        )}

        {!isTags && groundingEnabled && (
          <CaptionGroundingCard
            mediaKey={data.key}
            name={data.name}
            datasetId={datasetId}
            captionType={captionType}
            summary={data.grounding}
            disabled={data.is_video || data.missing}
          />
        )}

        {!isTags && (
          <CaptionScoreCard
            mediaKey={data.key}
            datasetId={datasetId}
            captionType={captionType}
            lines={data.caption_score}
            disabled={data.is_video || data.missing}
          />
        )}

        {!isTags && (
          <div style={{ marginTop: 16 }}>
            <div
              style={{
                display: "flex",
                alignItems: "center",
                justifyContent: "space-between",
              }}
            >
              <Label>Caption · {captionType}</Label>
              <IconButton
                title="Full-screen editor"
                aria-label="Full-screen editor"
                onClick={() => openCaptionEditor(data.key)}
                style={{ width: 22, height: 22 }}
              >
                ⛶
              </IconButton>
            </div>
            {data.revisions.length > 0 && (
              <select
                value={String(data.revision_value ?? "follow")}
                onChange={(event) =>
                  selectRevision.mutate({
                    ...target,
                    revision_id:
                      event.target.value === "follow"
                        ? null
                        : Number(event.target.value),
                  })
                }
                style={{
                  width: "100%",
                  marginBottom: 8,
                  padding: "5px 8px",
                  borderRadius: 6,
                  border: `1px solid ${colors.borderControl}`,
                  background: colors.input,
                  color: colors.text,
                  fontSize: 12,
                }}
              >
                {data.revisions.map((rev) => (
                  <option key={String(rev.value)} value={String(rev.value)}>
                    {rev.label}
                  </option>
                ))}
              </select>
            )}
            {highlightSegments?.some((seg) => seg.hit) && (
              <div
                title="Search match in this caption"
                style={{
                  marginBottom: 8,
                  padding: 8,
                  borderRadius: 6,
                  border: `1px solid ${colors.borderControl}`,
                  background: colors.raised,
                  fontSize: 12,
                  lineHeight: 1.45,
                  fontFamily: font.sans,
                  color: colors.textSecondary,
                  whiteSpace: "pre-wrap",
                  wordBreak: "break-word",
                  maxHeight: 140,
                  overflowY: "auto",
                }}
              >
                {highlightSegments.map((seg, index) =>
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
              </div>
            )}
            <textarea
              ref={editorRef}
              value={draft}
              onChange={(event) => setDraft(event.target.value)}
              rows={6}
              style={{
                width: "100%",
                padding: 8,
                borderRadius: 6,
                border: `1px solid ${colors.borderControl}`,
                boxSizing: "border-box",
                background: colors.input,
                color: colors.text,
                fontSize: 12,
                lineHeight: 1.45,
                resize: "vertical",
                fontFamily: font.sans,
              }}
            />
            <div
              style={{
                display: "flex",
                alignItems: "center",
                marginTop: 6,
                fontSize: 10.5,
                color: colors.textFaint,
                fontFamily: font.mono,
              }}
            >
              {draft.length} chars · {draft.split(/\s+/).filter(Boolean).length}{" "}
              words
              <span style={{ flex: 1 }} />
              {autosaveEnabled && (
                <SaveState
                  saving={saveCaption.isPending}
                  dirty={dirty}
                />
              )}
              <span style={{ marginRight: 6 }}>
                <RegenerateButton
                  mediaKey={data.key}
                  datasetId={datasetId}
                  captionType={captionType}
                  disabled={data.is_video || data.missing}
                />
              </span>
              <Button
                variant="accent"
                disabled={
                  saveCaption.isPending ||
                  (autosaveEnabled ? !draft.trim() : !dirty)
                }
                onClick={() =>
                  saveCaption.mutate({
                    ...target,
                    content: draft,
                    scope: "type",
                    amend: false,
                  })
                }
              >
                {autosaveEnabled
                  ? "Save version"
                  : saveCaption.isPending
                    ? "Saving…"
                    : dirty
                      ? "Save"
                      : "Saved"}
              </Button>
            </div>
          </div>
        )}

        <div style={{ marginTop: 16 }}>
          <Label>Tags</Label>
          <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
            {data.tags.map((tag) => (
              <TagChip
                key={tag.id}
                name={tag.name}
                color={tag.color}
                onRemove={() =>
                  removeTag.mutate({ key: data.key, tag_id: tag.id })
                }
              />
            ))}
          </div>
          <div style={{ marginTop: 8 }}>
            <TagPicker
              placeholder="+ add tag"
              exclude={new Set(data.tags.map((tag) => tag.id))}
              onPick={(tag) =>
                addTag.mutate({ key: data.key, tag_id: tag.id })
              }
            />
          </div>
        </div>

        <CropSection
          mediaKey={data.key}
          crop={data.crop}
          isVideo={data.is_video}
          datasetId={datasetId}
          onFocusChange={setFocus}
        />

        <ClipSection
          mediaKey={data.key}
          clip={data.clip}
          isVideo={data.is_video}
          datasetId={datasetId}
          onFocusChange={setFocus}
        />

        <div
          style={{
            marginTop: 16,
            display: "flex",
            alignItems: "center",
            gap: 10,
          }}
        >
          <Dot color={deployColor(data.deploy)} />
          <span style={{ fontSize: 11.5, color: colors.textMuted, flex: 1 }}>
            Deploy repeats
          </span>
          <RepeatsStepper
            value={data.repeats}
            onChange={(value) =>
              setRepeats.mutate({
                key: data.key,
                dataset_id: datasetId,
                repeats: value,
              })
            }
          />
        </div>
      </div>
    </Aside>
  );
}

/** Track a generation job the panel submitted, to its end. */
function useGenerateJob(onDone: () => void) {
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const job = useJobsStore((state) => (jobId ? state.jobs[jobId] : undefined));
  const running = job?.state === "queued" || job?.state === "running";
  const doneRef = useRef(onDone);
  doneRef.current = onDone;

  useEffect(() => {
    if (!jobId || !job || running) return;
    if (job.state === "error") setError(job.error || "generation failed");
    else doneRef.current();
    setJobId(null);
  }, [jobId, job, running]);

  return {
    running,
    error,
    sub: job?.sub ?? "",
    start: (id: string) => {
      setError(null);
      setJobId(id);
    },
  };
}

/**
 * Regenerate the focused media's caption with the VLM, reusing the left
 * panel's live prompt (through the shared caption store) and the active
 * model profile's params — the job lazy-swaps the profile into VRAM.
 * Watches the streamed job to its end, then refetches the caption so the
 * new text lands in the editor.
 */
function RegenerateButton({
  mediaKey,
  datasetId,
  captionType,
  disabled,
}: {
  mediaKey: string;
  datasetId: number;
  captionType: string;
  disabled: boolean;
}) {
  const gen = useCaptionStore();
  const profiles = useProfiles();
  const generate = useGenerate();
  const client = useQueryClient();
  const job = useGenerateJob(() => {
    client.invalidateQueries({ queryKey: ["media-detail"] });
    client.invalidateQueries({ queryKey: ["caption-grid"] });
  });

  const active = profiles.data?.profiles.find(
    (p) => p.id === profiles.data.active_id,
  );
  const reason = disabled
    ? "Not available for this media"
    : !active?.file
      ? "Pick a model profile with weights in the left panel first"
      : !gen.prompt.trim()
        ? "Pick a prompt preset in the left panel first"
        : null;
  const busy = job.running || generate.isPending;

  const run = () =>
    generate.mutate(
      {
        dataset_id: datasetId,
        caption_type: captionType,
        media_ids: [Number(mediaKey)],
        exclude_ids: null,
        prompt: gen.prompt,
        video_prompt: gen.promptVid,
        profile_id: profiles.data?.active_id ?? null,
        seed: gen.seed ? Number(gen.seed) : null,
        review_after: gen.reviewAfter,
        review_judge_profile_id: gen.reviewAfter
          ? (profiles.data?.judge_id ?? null)
          : null,
        ground_after: gen.groundAfter,
        // An explicit per-media regenerate always rewrites, filled or not.
        recaption: true,
        unload_after: gen.unloadAfter,
      },
      { onSuccess: (data) => job.start(data.job_id) },
    );

  return (
    <Button
      disabled={!!reason || busy}
      title={reason ?? "Regenerate this caption with the current prompt"}
      onClick={run}
    >
      {busy ? job.sub || "Generating…" : "↻ Regenerate"}
    </Button>
  );
}

/** The small autosave status beside Save: green ✓ saved / saving / unsaved. */
function SaveState({ saving, dirty }: { saving: boolean; dirty: boolean }) {
  const state = saving
    ? { text: "saving…", color: colors.textFaint }
    : dirty
      ? { text: "● unsaved", color: colors.warn }
      : { text: "✓ saved", color: colors.ok };
  return (
    <span
      style={{
        fontFamily: font.mono,
        fontSize: 10.5,
        color: state.color,
        marginRight: 8,
        whiteSpace: "nowrap",
      }}
    >
      {state.text}
    </span>
  );
}

function Aside({
  children,
  onClose,
}: {
  children: React.ReactNode;
  onClose?: () => void;
}) {
  const panelWidth = useUiStore((state) => state.panelWidth);
  const setPanelWidth = useUiStore((state) => state.setPanelWidth);

  // Drag the 5px left-edge handle to resize (clamped 280–560 by the store).
  const startResize = (event: React.MouseEvent) => {
    event.preventDefault();
    const startX = event.clientX;
    const startWidth = panelWidth;
    const onMove = (move: MouseEvent) =>
      setPanelWidth(startWidth + (startX - move.clientX));
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  };

  return (
    <div
      style={{
        position: "relative",
        width: panelWidth,
        flex: "none",
        borderLeft: `1px solid ${colors.border}`,
        background: colors.panel,
        display: "flex",
        flexDirection: "column",
        minHeight: 0,
      }}
    >
      <div
        onMouseDown={startResize}
        title="Drag to resize"
        style={{
          position: "absolute",
          top: 0,
          left: -3,
          width: 6,
          height: "100%",
          cursor: "col-resize",
          zIndex: 3,
        }}
      />
      {onClose && (
        <IconButton
          onClick={onClose}
          title="Close panel"
          aria-label="Close panel"
          style={{
            position: "absolute",
            top: 8,
            right: 8,
            zIndex: 2,
            width: 22,
            height: 22,
            background: colors.raised,
          }}
        >
          ✕
        </IconButton>
      )}
      {children}
    </div>
  );
}

function Box({
  color,
  tint,
  children,
}: {
  color: string;
  tint: string;
  children: React.ReactNode;
}) {
  return (
    <div
      style={{
        marginTop: 12,
        padding: "10px 12px",
        borderRadius: 8,
        border: `1px solid ${color}55`,
        background: tint,
        fontSize: 11.5,
        color,
      }}
    >
      {children}
    </div>
  );
}
