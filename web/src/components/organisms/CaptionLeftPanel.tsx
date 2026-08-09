/**
 * Caption tab left panel: the captioner model profile (selector +
 * Load/Unload + status), the prompt preset (filtered by the profile's
 * family) with the seed dice, Generate-all (streamed job, skips locked
 * media) and deploy. Generation params (temperature, thinking, image res,
 * max tokens, n_ctx, video sampling) all live on the profile — edited in
 * its modal.
 *
 * A preset carries two prompts, image and video; the tab pair only picks
 * which one is edited, both are sent with every run and the backend applies
 * each file the one its media type calls for.
 */

import { useEffect, useMemo, useRef, useState } from "react";
import { useQueryClient } from "@tanstack/react-query";
import {
  useDatasetMediaCounts,
  useDatasets,
  useDeletePrompt,
  useDeploy,
  useDeployStatus,
  useGenerate,
  useGroundingEnabled,
  useLoadProfile,
  useModelStatus,
  useProfiles,
  usePrompts,
  useRememberPrompt,
  useReplaceAll,
  useReplacePreview,
  useSavePrompt,
  useScoreDataset,
  useUndeploy,
  useUpdateDataset,
} from "../../api/hooks";
import type { JobSnapshot } from "../../api/types";
import { colors, deployColor, font } from "../../design/tokens";
import { useUiStore } from "../../store/uiStore";
import { useCaptionStore } from "../../store/captionStore";
import { useJobList, useJobsStore } from "../../store/jobsStore";
import { api } from "../../api/client";
import { Button, Dot, Label, Spinner } from "../atoms";
import { ProfileSelector } from "./ProfileSelector";

/**
 * The prompt textarea's two faces. Switching only swaps which of the
 * preset's texts is edited: at run time every file is routed to the right
 * one by its media type, so there is nothing to flip per run. The badge
 * counts what each prompt will be applied to in the current dataset.
 */
const PROMPT_TABS = [
  {
    key: "img",
    icon: "▣",
    label: "Image",
    tip: "Applied automatically to photos",
  },
  {
    key: "vid",
    icon: "▶",
    label: "Video",
    tip: "Applied automatically to video clips and virtual aliases",
  },
] as const;

const selectStyle = {
  width: "100%",
  padding: "6px 8px",
  borderRadius: 6,
  border: `1px solid ${colors.borderControl}`,
  background: colors.input,
  color: colors.text,
  fontSize: 12,
} as const;

export function CaptionLeftPanel() {
  const datasetId = useUiStore((state) => state.datasetId);
  const captionType = useUiStore((state) => state.captionType);
  const setCaptionTab = useUiStore((state) => state.setCaptionTab);
  const find = useUiStore((state) => state.captionSearch);
  const ignoreCase = useUiStore((state) => state.captionSearchIgnoreCase);
  const setCaptionSearch = useUiStore((state) => state.setCaptionSearch);
  const gen = useCaptionStore();

  const profiles = useProfiles();
  const status = useModelStatus();
  const loadProfile = useLoadProfile();
  const generate = useGenerate();
  const groundingEnabled = useGroundingEnabled();
  const deploy = useDeploy();
  const undeploy = useUndeploy();
  const savePrompt = useSavePrompt();
  const deletePrompt = useDeletePrompt();
  const rememberPrompt = useRememberPrompt();
  const jobs = useJobList();
  const datasets = useDatasets();
  const updateDataset = useUpdateDataset();
  const splitAudio =
    datasets.data?.datasets.find((d) => d.id === datasetId)
      ?.deploy_split_audio ?? false;

  const data = profiles.data;
  const active = useMemo(
    () => data?.profiles.find((p) => p.id === data.active_id) ?? null,
    [data],
  );
  const loadedProfile = useMemo(
    () => data?.profiles.find((p) => p.id === data.loaded_id) ?? null,
    [data],
  );
  const judgeProfile = useMemo(
    () => data?.profiles.find((p) => p.id === data.judge_id) ?? null,
    [data],
  );
  const modelType = active?.type || null;

  const prompts = usePrompts(modelType);
  const counts = useDatasetMediaCounts(datasetId);
  const promptTabIsVideo = gen.promptTab === "vid";
  const [selectedTitle, setSelectedTitle] = useState("");
  // The `profile:remembered preset` pair the prompts were last synced from.
  const syncedRef = useRef<string | null>(null);
  const [reviewJobId, setReviewJobId] = useState<string | null>(null);
  const [scoreJobId, setScoreJobId] = useState<string | null>(null);
  const [replaceWith, setReplaceWith] = useState("");
  const replacePreview = useReplacePreview(
    datasetId,
    captionType,
    find,
    ignoreCase,
  );
  const replaceAll = useReplaceAll();
  const scoreDataset = useScoreDataset();
  const client = useQueryClient();
  // Editing the search clears the previous "Replaced N" result line.
  const editSearch = (apply: () => void) => {
    if (replaceAll.isSuccess) {
      replaceAll.reset();
    }
    apply();
  };
  const tagsType = captionType === "tags";
  const matches = replacePreview.data;
  const replaceReady =
    datasetId != null && !tagsType && find.length > 0 &&
    (matches?.captions ?? 0) > 0;
  const replaceHint = useMemo(() => {
    if (tagsType) {
      return { text: "Tags are edited from the card tag picker.", warn: true };
    }
    if (replaceAll.isSuccess && !replaceAll.isPending) {
      const done = replaceAll.data;
      return {
        text: `Replaced ${done.occurrences} in ${done.captions} caption${
          done.captions === 1 ? "" : "s"
        }.`,
        warn: false,
      };
    }
    if (!find) {
      return { text: "Whole dataset, current caption type.", warn: false };
    }
    if (!matches) {
      return { text: "Counting…", warn: false };
    }
    if (!matches.captions) {
      return { text: `No match in ${matches.media} captions.`, warn: false };
    }
    return {
      text: `${matches.occurrences} occurrence${
        matches.occurrences === 1 ? "" : "s"
      } in ${matches.captions} caption${matches.captions === 1 ? "" : "s"}.`,
      warn: true,
    };
  }, [tagsType, replaceAll.isSuccess, replaceAll.isPending, replaceAll.data, find, matches]);
  const reviewJob = useJobsStore((state) =>
    reviewJobId ? state.jobs[reviewJobId] : undefined,
  );
  // A dataset-wide caption scoring, from here or from the Datasets report —
  // the button reflects whichever is running, and its end refreshes the grid
  // (the caption-score sorts rank on what it just wrote).
  const scoreJob = jobs.find(
    (job) =>
      job.type === "caption-score" &&
      (job.state === "queued" || job.state === "running"),
  );
  const scoreDone = useJobsStore((state) =>
    scoreJobId ? state.jobs[scoreJobId]?.state : undefined,
  );
  useEffect(() => {
    if (!scoreJobId || scoreDone === "queued" || scoreDone === "running") {
      return;
    }
    if (scoreDone) {
      client.invalidateQueries({ queryKey: ["caption-grid"] });
      client.invalidateQueries({ queryKey: ["media-detail"] });
      client.invalidateQueries({ queryKey: ["caption-score-report"] });
      setScoreJobId(null);
    }
  }, [scoreJobId, scoreDone, client]);

  // A generate-with-review job just finished → jump the user to the Review
  // sub-tab where the pending findings are waiting.
  useEffect(() => {
    if (!reviewJobId || !reviewJob) return;
    if (reviewJob.state === "done") {
      setCaptionTab("review");
      setReviewJobId(null);
    } else if (reviewJob.state === "error" || reviewJob.state === "stopped") {
      setReviewJobId(null);
    }
  }, [reviewJob, reviewJobId, setCaptionTab]);

  // Selecting a profile applies the preset it last used (auto-remembered) as
  // the panel's current prompts — both texts — falling back to the first.
  useEffect(() => {
    if (!prompts.data) return;
    const list = prompts.data.prompts;
    const key = `${active?.id ?? ""}:${active?.prompt ?? ""}`;
    // The list re-fetches on every save or delete. Re-applying it then would
    // snap the select back to the profile's older preset (and overwrite the
    // texts with it), so only a profile — or the preset it remembers —
    // drives a re-sync; a live selection that still exists is kept.
    const stillThere = list.some((p) => p.title === selectedTitle);
    if (syncedRef.current === key && stillThere) return;
    syncedRef.current = key;
    const preset = list.find((p) => p.title === active?.prompt) ?? list[0];
    gen.set({
      prompt: preset?.prompt ?? "",
      promptVid: preset?.video_prompt ?? "",
    });
    setSelectedTitle(preset?.title ?? "");
    // Only re-sync when the presets or the active profile change.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [prompts.data, active?.id, active?.prompt]);

  const selectedPreset = prompts.data?.prompts.find(
    (p) => p.title === selectedTitle,
  );
  const genJob = jobs.find(
    (job) => job.type === "generate" && job.state === "running",
  );
  // A load/unload is a queued job; the button reflects it as busy until the
  // profiles poll confirms the new loaded state.
  const modelJob = jobs.find(
    (job) =>
      (job.type === "load-model" || job.type === "unload-model") &&
      (job.state === "queued" || job.state === "running"),
  );
  const loaded = status.data?.loaded ?? false;
  const activeLoaded = active != null && active.id === data?.loaded_id;
  const modelBusy = !!modelJob || loadProfile.isPending;
  // A profile is loadable once it has weights: a picked file (local) or a
  // valid owner/repo id (HF).
  const activeLoadable =
    active != null &&
    (active.source === "hf" ? active.repo.includes("/") : !!active.file);
  // While an HF download runs, the load job streams byte progress with a
  // "downloading …" subtitle — surfaced as the inline progress card.
  const downloadJob =
    modelJob && modelJob.sub.startsWith("downloading") ? modelJob : null;

  const startGenerate = () => {
    if (datasetId == null || !data) return;
    generate.mutate(
      {
        dataset_id: datasetId,
        caption_type: captionType,
        media_ids: null,
        exclude_ids: Array.from(gen.locked).map(Number),
        prompt: gen.prompt,
        video_prompt: gen.promptVid,
        profile_id: data.active_id,
        seed: gen.seed ? Number(gen.seed) : null,
        review_after: gen.reviewAfter,
        review_judge_profile_id: gen.reviewAfter ? data.judge_id : null,
        ground_after: gen.groundAfter,
        recaption: gen.recaption,
        unload_after: gen.unloadAfter,
      },
      {
        onSuccess: (result) => {
          if (gen.reviewAfter) setReviewJobId(result.job_id);
        },
      },
    );
  };

  // One preset holds both texts, so a copy saves the image *and* the video
  // prompt under the new name.
  const saveCopy = () => {
    if (!modelType) return;
    const title = window.prompt("Save prompt as:", `${selectedTitle} copy`);
    if (!title) return;
    savePrompt.mutate(
      {
        model_type: modelType,
        title,
        prompt: gen.prompt,
        video_prompt: gen.promptVid,
      },
      {
        // A saved preset becomes the selected one — and the profile's
        // remembered one, so it is still selected next session.
        onSuccess: () => {
          setSelectedTitle(title);
          if (active) rememberPrompt.mutate({ id: active.id, title });
        },
      },
    );
  };

  return (
    <div
      style={{
        width: 252,
        flex: "none",
        display: "flex",
        flexDirection: "column",
        minHeight: 0,
        height: "100%",
        borderRight: `1px solid ${colors.border}`,
        background: colors.panel,
      }}
    >
      <div style={{ flex: 1, overflowY: "auto", padding: 14 }}>
        <Section title="Model profile">
          <ProfileSelector role="caption" />
          <Button
            variant="accent"
            block
            style={{ marginTop: 8 }}
            disabled={modelBusy || !activeLoadable || activeLoaded}
            onClick={() => active && loadProfile.mutate(active.id)}
          >
            {modelBusy ? modelJob?.sub || "Working…" : "Load model"}
          </Button>
          {downloadJob && active && (
            <DownloadCard
              repo={active.repo}
              job={downloadJob}
              onCancel={() =>
                api.post(`/jobs/${downloadJob.id}/stop`).catch(() => {})
              }
            />
          )}
          <div
            style={{
              marginTop: 8,
              fontFamily: font.mono,
              fontSize: 10.5,
              color: activeLoaded
                ? colors.ok
                : loaded
                  ? colors.warn
                  : colors.textFaint,
              overflow: "hidden",
              textOverflow: "ellipsis",
              whiteSpace: "nowrap",
            }}
            title={status.data?.status ?? ""}
          >
            {activeLoaded
              ? "● loaded"
              : loaded
                ? `● ${loadedProfile?.name ?? status.data?.name ?? "?"} in ` +
                  "VRAM — swaps on load or run"
                : "○ unloaded — loads on demand"}
          </div>
        </Section>

        <Section title="Prompt">
        <select
          style={selectStyle}
          value={selectedTitle}
          onChange={(event) => {
            const preset = prompts.data?.prompts.find(
              (p) => p.title === event.target.value,
            );
            setSelectedTitle(event.target.value);
            // A preset carries both texts: selecting one loads them together.
            if (preset) {
              gen.set({
                prompt: preset.prompt,
                promptVid: preset.video_prompt,
              });
            }
            // Remember it as this profile's last-used preset.
            if (active) {
              rememberPrompt.mutate({ id: active.id, title: event.target.value });
            }
          }}
        >
          {prompts.data?.prompts.map((preset) => (
            <option key={preset.title} value={preset.title}>
              {preset.title}
              {preset.builtin ? "" : " · user"}
            </option>
          ))}
        </select>
        <div
          style={{
            display: "flex",
            marginTop: 8,
            border: `1px solid ${colors.borderControl}`,
            borderRadius: 6,
            overflow: "hidden",
          }}
        >
          {PROMPT_TABS.map((tab) => {
            const on = gen.promptTab === tab.key;
            return (
              <div
                key={tab.key}
                title={tab.tip}
                onClick={() => gen.set({ promptTab: tab.key })}
                style={{
                  flex: 1,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  gap: 6,
                  padding: "5px 0",
                  fontSize: 11,
                  fontWeight: 600,
                  cursor: "pointer",
                  color: on ? colors.text : colors.textMuted,
                  background: on ? colors.borderControl : "transparent",
                }}
              >
                <span style={{ fontSize: 9 }}>{tab.icon}</span>
                <span>{tab.label}</span>
                <span
                  style={{
                    fontSize: 9,
                    fontFamily: font.mono,
                    color: on ? colors.accent : colors.textFaint,
                  }}
                >
                  {tab.key === "img"
                    ? (counts.data?.images ?? 0)
                    : (counts.data?.videos ?? 0)}
                </span>
              </div>
            );
          })}
        </div>
        <textarea
          value={promptTabIsVideo ? gen.promptVid : gen.prompt}
          onChange={(event) =>
            gen.set(
              promptTabIsVideo
                ? { promptVid: event.target.value }
                : { prompt: event.target.value },
            )
          }
          rows={5}
          style={{
            ...selectStyle,
            marginTop: 8,
            resize: "vertical",
            fontFamily: font.sans,
            lineHeight: 1.4,
          }}
        />
        <div
          style={{
            marginTop: 6,
            fontSize: 10,
            color: colors.textFaint,
            lineHeight: 1.5,
          }}
        >
          Both prompts travel with the preset. Each file automatically gets
          the right one at run time —{" "}
          <span style={{ color: colors.textMuted }}>photos: image prompt</span>
          ,{" "}
          <span style={{ color: colors.textMuted }}>clips: video prompt</span>.
        </div>
        <div style={{ display: "flex", gap: 6, marginTop: 8 }}>
          <Button
            onClick={saveCopy}
            disabled={!modelType}
            title="Saves both the image and the video prompt"
          >
            Save a copy
          </Button>
          {selectedPreset && !selectedPreset.builtin && modelType && (
            <Button
              variant="danger"
              onClick={() =>
                deletePrompt.mutate({
                  model_type: modelType,
                  title: selectedTitle,
                })
              }
            >
              🗑 Delete
            </Button>
          )}
        </div>
        <div style={{ display: "flex", gap: 8, marginTop: 10 }}>
          <input
            value={gen.seed}
            onChange={(event) => gen.set({ seed: event.target.value })}
            placeholder="seed"
            style={{ ...selectStyle, width: 90 }}
          />
          <Button
            title="Random each run (-1)"
            onClick={() => gen.set({ seed: "-1" })}
            style={{ fontSize: 14, color: colors.textMuted }}
          >
            ⚄
          </Button>
        </div>
      </Section>

      <Section title="Generate">
        {genJob ? (
          <div>
            <div
              style={{ fontSize: 11, color: colors.textMuted, marginBottom: 6 }}
            >
              {genJob.sub}
            </div>
            <Button
              variant="danger"
              block
              onClick={() => api.post(`/jobs/${genJob.id}/stop`).catch(() => {})}
            >
              ■ Stop generation
            </Button>
          </div>
        ) : (
          <Button
            variant="accent"
            block
            disabled={datasetId == null || generate.isPending}
            onClick={startGenerate}
          >
            ✦ Generate all captions
          </Button>
        )}
        <label style={checkboxRow}>
          <input
            type="checkbox"
            checked={gen.recaption}
            onChange={(event) => gen.set({ recaption: event.target.checked })}
          />
          Re-caption existing captions
        </label>
        {!gen.recaption && (
          <div
            style={{
              margin: "0 0 6px 22px",
              fontSize: 10,
              color: colors.textFaint,
              lineHeight: 1.4,
            }}
          >
            Only media whose caption is still empty will be captioned.
          </div>
        )}
        <label style={checkboxRow}>
          <input
            type="checkbox"
            checked={gen.unloadAfter}
            onChange={(event) =>
              gen.set({ unloadAfter: event.target.checked })
            }
          />
          Unload the model after the job
        </label>
        <label style={checkboxRow}>
          <input
            type="checkbox"
            checked={gen.reviewAfter}
            onChange={(event) => gen.set({ reviewAfter: event.target.checked })}
          />
          Review after generation
        </label>
        {gen.reviewAfter && (
          <div
            style={{
              margin: "2px 0 6px 22px",
              fontSize: 10,
              color: colors.textFaint,
              lineHeight: 1.4,
            }}
          >
            After generating, the captioner is unloaded, the judge —{" "}
            <span style={{ color: colors.textSecondary }}>
              {judgeProfile?.name ?? "?"}
            </span>{" "}
            (Review tab) — reviews the new captions, and the app opens the
            Review tab. Fixes wait for you — nothing is applied automatically.
          </div>
        )}
        {groundingEnabled && (
          <label style={checkboxRow}>
            <input
              type="checkbox"
              checked={gen.groundAfter}
              onChange={(event) => gen.set({ groundAfter: event.target.checked })}
            />
            Ground after generation
          </label>
        )}
      </Section>

      <Section title="Caption score">
        <Button
          block
          disabled={datasetId == null || tagsType || !!scoreJob ||
            scoreDataset.isPending}
          title={
            tagsType
              ? "Tags are scored from the Media tab, not here"
              : "Score every caption of this dataset with the three encoders"
          }
          onClick={() => {
            if (datasetId == null) return;
            scoreDataset.mutate(
              { dataset_id: datasetId, caption_type: captionType },
              { onSuccess: (result) => setScoreJobId(result.job_id) },
            );
          }}
        >
          {scoreJob ? scoreJob.sub || "Scoring…" : "◎ Score all captions"}
        </Button>
        {scoreJob && (
          <Button
            variant="danger"
            block
            style={{ marginTop: 6 }}
            onClick={() =>
              api.post(`/jobs/${scoreJob.id}/stop`).catch(() => {})
            }
          >
            ■ Stop scoring
          </Button>
        )}
        <div
          style={{
            marginTop: 6,
            fontSize: 10,
            color: colors.textFaint,
            lineHeight: 1.5,
          }}
        >
          Reference-free, no LLM: every image caption of the current type is
          rated 0-100 by SigLIP2, CLIP and BLIP. Rank the grid on the result
          with the “caption score” sorts. Videos are skipped.
        </div>
      </Section>

      <Section title="Search & replace">
        <input
          value={find}
          placeholder="Find in captions"
          onChange={(event) =>
            editSearch(() =>
              setCaptionSearch({ search: event.target.value }),
            )
          }
          style={selectStyle}
        />
        <input
          value={replaceWith}
          placeholder="Replace with"
          onChange={(event) =>
            editSearch(() => setReplaceWith(event.target.value))
          }
          style={{ ...selectStyle, marginTop: 6 }}
        />
        <label style={checkboxRow}>
          <input
            type="checkbox"
            checked={ignoreCase}
            onChange={(event) =>
              editSearch(() =>
                setCaptionSearch({ ignoreCase: event.target.checked }),
              )
            }
          />
          Ignore case
        </label>
        <div
          style={{
            marginTop: 8,
            fontSize: 11,
            color: replaceHint.warn ? colors.warn : colors.textFaint,
          }}
        >
          {replaceHint.text}
        </div>
        <Button
          block
          disabled={!replaceReady || replaceAll.isPending}
          onClick={() =>
            datasetId != null &&
            replaceAll.mutate({
              dataset_id: datasetId,
              caption_type: captionType,
              find,
              replace: replaceWith,
              ignore_case: ignoreCase,
            })
          }
          style={{ marginTop: 8 }}
        >
          {replaceAll.isPending ? <Spinner size={12} /> : "Replace all"}
        </Button>
      </Section>

      <Section title="Deploy">
        <DeployShortcut datasetId={datasetId} captionType={captionType} />
        <div style={{ display: "flex", gap: 8 }}>
          <Button
            block
            disabled={datasetId == null || deploy.isPending}
            onClick={() =>
              datasetId != null &&
              deploy.mutate({ dataset_id: datasetId, caption_type: captionType })
            }
          >
            {deploy.isPending ? <Spinner size={12} /> : "⇪ Deploy"}
          </Button>
          <Button
            variant="ghost"
            block
            disabled={datasetId == null}
            onClick={() => datasetId != null && undeploy.mutate(datasetId)}
          >
            Undeploy
          </Button>
        </div>
        <label
          style={checkboxRow}
          title="Videos with no audio track deploy to a separate <name>_NOAUDIO folder."
        >
          <input
            type="checkbox"
            checked={splitAudio}
            disabled={datasetId == null || updateDataset.isPending}
            onChange={(event) =>
              datasetId != null &&
              updateDataset.mutate({
                id: datasetId,
                deploy_split_audio: event.target.checked,
              })
            }
          />
          Split silent videos into _NOAUDIO folder
        </label>
        {datasetId != null && (
          <a
            href={`/api/deploy/zip?dataset_id=${datasetId}`}
            style={{ display: "inline-block", marginTop: 10, fontSize: 12 }}
          >
            ↓ Download as .zip
          </a>
        )}
      </Section>
      </div>
    </div>
  );
}

/** Inline Hugging Face download progress + cancel, under the Load button. */
function DownloadCard({
  repo,
  job,
  onCancel,
}: {
  repo: string;
  job: JobSnapshot;
  onCancel: () => void;
}) {
  const gb = (bytes: number) => (bytes / 1e9).toFixed(1);
  const size =
    job.total > 0 ? `${gb(job.done)} / ${gb(job.total)} GB` : `${gb(job.done)} GB`;
  return (
    <div
      style={{
        marginTop: 8,
        display: "flex",
        flexDirection: "column",
        gap: 4,
        border: `1px solid ${colors.borderControl}`,
        background: colors.input,
        borderRadius: 6,
        padding: "7px 8px",
        fontFamily: font.mono,
      }}
    >
      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <span
          style={{
            flex: 1,
            minWidth: 0,
            fontSize: 10,
            color: colors.warn,
            overflow: "hidden",
            textOverflow: "ellipsis",
            whiteSpace: "nowrap",
          }}
        >
          downloading {repo}
        </span>
        <span style={{ fontSize: 10, color: colors.warn }}>{job.pct}%</span>
      </div>
      <div
        style={{
          height: 4,
          borderRadius: 2,
          background: "#24262d",
          overflow: "hidden",
        }}
      >
        <div
          style={{
            height: "100%",
            width: `${job.pct}%`,
            background: colors.warn,
            transition: "width 0.3s",
          }}
        />
      </div>
      <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
        <span style={{ flex: 1, fontSize: 9.5, color: colors.textFaint }}>
          {size} · huggingface.co
        </span>
        <span
          onClick={onCancel}
          style={{ fontSize: 9.5, color: colors.danger, cursor: "pointer" }}
          onMouseEnter={(event) => {
            event.currentTarget.style.color = "#f08a7a";
          }}
          onMouseLeave={(event) => {
            event.currentTarget.style.color = colors.danger;
          }}
        >
          cancel
        </span>
      </div>
    </div>
  );
}

const checkboxRow = {
  display: "flex",
  alignItems: "center",
  gap: 8,
  fontSize: 11.5,
  color: colors.textSecondary,
  marginTop: 8,
  cursor: "pointer",
} as const;

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <div style={{ marginBottom: 22 }}>
      <Label>{title}</Label>
      {children}
    </div>
  );
}

/**
 * Where this dataset stands with its folder, and how big the write is.
 *
 * The estimate is the Balance solver's answer, not a headcount: repeats are
 * what a deploy materialises, so "22 → 37 imgs" is the number that matters
 * — and the gap between the two is worth seeing before pressing Deploy.
 */
function DeployShortcut({
  datasetId,
  captionType,
}: {
  datasetId: number | null;
  captionType: string;
}) {
  const status = useDeployStatus(datasetId, captionType);
  const data = status.data;
  if (datasetId == null || !data) return null;
  return (
    <div
      style={{
        display: "flex",
        alignItems: "center",
        gap: 7,
        marginBottom: 8,
        fontSize: 10.5,
        color: colors.textMuted,
      }}
    >
      <Dot color={deployColor(data.status)} />
      <span
        title={data.folder ?? "No deploy folder configured"}
        style={{
          flex: 1,
          minWidth: 0,
          overflow: "hidden",
          textOverflow: "ellipsis",
          whiteSpace: "nowrap",
          fontFamily: font.mono,
          fontSize: 10,
          color: colors.textFaint,
        }}
      >
        {data.folder ?? "no folder"}
      </span>
      <span
        title={`${data.excluded} media left out — the Balance solver's repeats are applied`}
        style={{ fontFamily: font.mono, color: colors.text }}
      >
        {data.media} → {data.files} imgs
      </span>
    </div>
  );
}
